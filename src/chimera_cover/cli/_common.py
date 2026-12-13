"""Shared CLI flags, formatting helpers, and stage summary printers."""

from __future__ import annotations

import argparse
import math
import struct
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import soundfile as sf

from chimera_cover.align import AlignmentWindow, LyricsAlignment, align_lyrics
from chimera_cover.ingest import MediaInfo
from chimera_cover.ir import SongIR
from chimera_cover.models import DEFAULT_ALIGN_MODELS
from chimera_cover.separate import AudioStats, compute_audio_stats
from chimera_cover.ui import (
    ProgressBar,
    TerminalUI,
    format_bitrate,
    format_bytes,
    format_db,
    format_duration,
    format_hz,
    sanitize_text,
)


def common_flags_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Suppress progress bars and verbose metadata cards",
    )
    common.add_argument(
        "--no-color",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Disable ANSI color output",
    )
    return common


def channel_label(channels: int | None) -> str:
    if channels == 1:
        return "mono"
    if channels == 2:
        return "stereo"
    if channels is not None:
        return f"{channels}ch"
    return "unknown ch"


def format_audio_stream(info: MediaInfo) -> str:
    if not info.has_audio:
        return "none"
    parts = [info.audio_codec or "unknown"]
    if info.audio_sample_rate is not None:
        parts.append(format_hz(info.audio_sample_rate))
    parts.append(channel_label(info.audio_channels))
    if info.audio_bit_rate is not None:
        parts.append(format_bitrate(info.audio_bit_rate))
    return ", ".join(parts)


def format_video_stream(info: MediaInfo) -> str:
    if not info.has_video:
        return "none (audio only)"
    parts = [info.video_codec or "unknown"]
    if info.video_width is not None and info.video_height is not None:
        parts.append(f"{info.video_width}x{info.video_height}")
    if info.video_fps is not None:
        fps_str = f"{info.video_fps:.2f}".rstrip("0").rstrip(".")
        parts.append(f"{fps_str} fps")
    return ", ".join(parts)


def format_stats_summary(stats: AudioStats) -> str:
    parts: list[str] = []
    if stats.file_size_bytes is not None:
        parts.append(format_bytes(stats.file_size_bytes))
    parts.append(f"peak {format_db(stats.peak_dbfs)}")
    parts.append(f"rms {format_db(stats.rms_dbfs)}")
    parts.append(f"active {stats.active_ratio * 100.0:.0f}%")
    return " | ".join(parts)


def print_media_info(ui: TerminalUI, info: MediaInfo) -> None:
    if ui.quiet:
        return
    name = Path(info.source_path).name
    size_str = f" ({format_bytes(info.file_size_bytes)})" if info.file_size_bytes is not None else ""
    fmt_parts = [info.format_name or "unknown"]
    if info.bit_rate is not None:
        fmt_parts.append(format_bitrate(info.bit_rate))

    ui.section("Media Info")
    ui.kv_block(
        [
            ("File", f"{name}{size_str}"),
            ("Container", " | ".join(fmt_parts)),
            ("Duration", format_duration(info.duration_sec)),
            ("Audio", format_audio_stream(info)),
            ("Video", format_video_stream(info)),
        ]
    )


def print_song_ir_summary(ui: TerminalUI, ir: SongIR) -> None:
    if ui.quiet:
        return
    note_count = sum(len(p.notes) for p in ir.phrases)
    body_desc = f"female={ir.voice.body.female:.2f}, child={ir.voice.body.child:.2f}"
    if ir.voice.epilarynx is not None:
        body_desc += f", epilarynx={ir.voice.epilarynx:.2f}"

    rows: list[tuple[str, object]] = [
        ("Duration", f"{format_duration(ir.duration_sec)} @ {format_hz(ir.sample_rate)}"),
        ("Language", ir.language),
    ]
    if ir.bpm is not None:
        rows.append(("Tempo", f"{ir.bpm:.1f} BPM"))
    rows.extend(
        [
            ("Voice", body_desc),
            ("Content", f"{len(ir.phrases)} phrases, {note_count} notes, {len(ir.words)} words"),
        ]
    )
    if ir.frames is not None:
        hz_rate = ir.sample_rate / ir.frames.hop_samples
        f0_vals = [x for x in (ir.frames.f0_hz or []) if math.isfinite(x) and x > 0.0]
        if f0_vals:
            f0_desc = (
                f"{len(f0_vals)} frames @ {hz_rate:.1f} Hz "
                f"({min(f0_vals):.1f}-{max(f0_vals):.1f} Hz)"
            )
        else:
            f0_desc = f"hop={ir.frames.hop_samples} ({hz_rate:.1f} Hz)"
        rows.append(("Frames", f0_desc))

    ui.section("SongIR Summary")
    ui.kv_block(rows)


def print_render_output(
    ui: TerminalUI,
    *,
    out_wav: Path,
    tele_path: Path | None,
    elapsed_sec: float,
) -> None:
    if ui.quiet:
        return
    data, sr = sf.read(str(out_wav), dtype="float32", always_2d=True)
    file_size = out_wav.stat().st_size if out_wav.is_file() else None
    stats = compute_audio_stats(data.T, sr, file_size_bytes=file_size)
    rtf = stats.duration_sec / max(elapsed_sec, 1e-6)

    rows: list[tuple[str, object]] = [
        ("Output WAV", f"{out_wav} ({format_stats_summary(stats)})"),
        ("Elapsed", f"{format_duration(elapsed_sec)} ({rtf:.2f}x realtime)"),
    ]
    if tele_path is not None and tele_path.is_file():
        tele_bytes = tele_path.stat().st_size
        tele_desc = f"{tele_path} ({format_bytes(tele_bytes)})"
        with tele_path.open("rb") as fh:
            hdr = fh.read(24)
        if len(hdr) >= 24 and hdr[:4] == b"CHTL":
            (frames,) = struct.unpack("<I", hdr[16:20])
            tele_desc = f"{tele_path} ({frames} frames, CHTL v1, {format_bytes(tele_bytes)})"
        rows.append(("Telemetry", tele_desc))

    ui.section("Render Output")
    ui.kv_block(rows)


def format_bytes_pair(done: float, total: float | None) -> str:
    done_str = format_bytes(int(done))
    if total is not None and total > 0:
        return f"{done_str} / {format_bytes(int(total))}"
    return done_str


def format_bytes_rate(done: float, elapsed: float) -> str:
    if elapsed <= 0.05 or done <= 0.0:
        return ""
    mb_per_s = (done / 1_000_000.0) / elapsed
    return f"{mb_per_s:.1f} MB/s"


def format_sec_pair(done: float, total: float | None) -> str:
    if total is not None and total > 0.0:
        return f"{done:.1f}s / {total:.1f}s"
    return f"{done:.1f}s"


def format_realtime_rate(done_sec: float, elapsed: float) -> str:
    if elapsed <= 0.05 or done_sec <= 0.0:
        return ""
    return f"{done_sec / elapsed:.1f}x"


def format_sec_per_chunk(done: float, elapsed: float) -> str:
    if done <= 0.0:
        return ""
    return f"{elapsed / done:.2f}s/chunk"


@dataclass(frozen=True, slots=True)
class StageBarSpec:
    """Configuration for opening a stage-bound CLI progress bar."""

    label: str
    total: float | None = None
    unit: str = "chunks"
    format_amount: Callable[[float, float | None], str] | None = None
    format_rate: Callable[[float, float], str] | None = format_sec_per_chunk
    predicate: Callable[[str], bool] | None = None


class StageProgressController:
    """Manage a stage-driven ProgressBar lifecycle cleanly across CLI commands."""

    def __init__(
        self,
        ui: TerminalUI,
        stage_bars: Mapping[str, StageBarSpec] | None = None,
        *,
        auto_close: bool = True,
    ) -> None:
        self.ui = ui
        self.stage_bars = dict(stage_bars) if stage_bars is not None else {}
        self.auto_close = auto_close
        self._active_bar: ProgressBar | None = None
        self._active_stage: str | None = None

    @property
    def is_active(self) -> bool:
        return self._active_bar is not None

    def __enter__(self) -> StageProgressController:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        bar = self._active_bar
        if bar is None:
            return
        self._active_bar = None
        self._active_stage = None
        if exc_type is not None:
            bar.__exit__(exc_type, exc_val, exc_tb)
        else:
            bar.finish()

    def close(self) -> None:
        bar = self._active_bar
        if bar is not None:
            self._active_bar = None
            self._active_stage = None
            bar.finish()

    def open_bar(self, stage: str, spec: StageBarSpec) -> None:
        self.close()
        bar = self.ui.progress(
            spec.label,
            total=spec.total,
            unit=spec.unit,
            format_amount=spec.format_amount,
            format_rate=spec.format_rate,
        )
        bar.__enter__()
        self._active_bar = bar
        self._active_stage = stage

    def on_stage(self, stage: str, message: str) -> None:
        self.close()
        spec = self.stage_bars.get(stage)
        if spec is not None and (spec.predicate is None or spec.predicate(message)):
            self.open_bar(stage, spec)
        else:
            self.ui.step(message)

    def on_progress(self, stage: str, done: int | float, total: int | float) -> None:
        if self._active_bar is not None and self._active_stage == stage:
            self._active_bar.update(float(done), float(total))
            if self.auto_close and total > 0 and done >= total:
                self.close()

    def update(self, done: int | float, total: int | float) -> None:
        if self._active_bar is not None:
            self._active_bar.update(float(done), float(total))
            if self.auto_close and total > 0 and done >= total:
                self.close()


def print_alignment_summary(
    ui: TerminalUI,
    alignment: LyricsAlignment,
    out_json: Path | None = None,
) -> None:
    if ui.quiet:
        return
    n_lines = len({w.line_index for w in alignment.words})
    diag = alignment.diagnostics
    mode_label = "anchored" if (diag is not None and diag.windowed) else "global"
    rows: list[tuple[str, object]] = [
        ("Language", alignment.language),
        ("Model", alignment.model_id),
        ("Mode", mode_label),
        (
            "Duration",
            f"{format_duration(alignment.duration_sec)} ({alignment.frame_duration_sec * 1000.0:.1f} ms/frame)",
        ),
        ("Words", f"{len(alignment.words)} words across {n_lines} lines"),
        ("Mean conf", f"{alignment.mean_confidence * 100.0:.1f}%"),
    ]
    if diag is not None and diag.active_frame_coverage is not None:
        rows.append(("Coverage", f"{diag.active_frame_coverage * 100.0:.1f}% of active vocal frames"))
    if alignment.words:
        rows.append(("Span", f"{alignment.words[0].start_sec:.2f}s - {alignment.words[-1].end_sec:.2f}s"))
    if out_json is not None:
        json_size = out_json.stat().st_size if out_json.is_file() else 0
        rows.append(("Alignment", f"{out_json} ({format_bytes(json_size)})"))
    if alignment.elapsed_sec is not None:
        rtf = alignment.duration_sec / max(alignment.elapsed_sec, 1e-6)
        rows.append(("Elapsed", f"{format_duration(alignment.elapsed_sec)} ({rtf:.1f}x realtime)"))

    ui.section("Lyrics Alignment")
    ui.kv_block(rows)
    if diag is not None:
        for warning in diag.warnings:
            ui.warn(warning)


def run_align_step(
    ui: TerminalUI,
    *,
    input_wav: Path,
    lyrics_text: str,
    work_dir: Path,
    language: str,
    model_id: str | None,
    models_dir: Path | None,
    threads: int,
    windows: Sequence[AlignmentWindow] | None = None,
    emit_quiet: bool = True,
) -> tuple[LyricsAlignment, Path | None]:
    model_label = model_id or DEFAULT_ALIGN_MODELS[language]
    with StageProgressController(
        ui,
        {"score": StageBarSpec(f"Scoring CTC emissions ({model_label})")},
    ) as progress:
        alignment, out_json = align_lyrics(
            input_wav,
            lyrics_text,
            work_dir,
            language=language,
            model_id=model_id,
            models_dir=models_dir,
            windows=windows,
            num_threads=threads,
            on_stage=progress.on_stage,
            on_progress=progress.on_progress,
        )

    if ui.quiet:
        if emit_quiet and out_json is not None:
            print(f"alignment -> {sanitize_text(out_json)} ({len(alignment.words)} words)")
        return alignment, out_json

    print_alignment_summary(ui, alignment, out_json)
    return alignment, out_json
