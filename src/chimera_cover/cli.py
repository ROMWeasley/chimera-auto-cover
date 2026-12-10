"""Command-line entry point for chimera-auto-cover."""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import soundfile as sf

from chimera_cover import __version__
from chimera_cover.align import AlignmentError, AlignmentWindow, align_lyrics, load_lyrics_file
from chimera_cover.analyze import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_FMAX_HZ,
    DEFAULT_FMIN_HZ,
    AnalysisError,
    analyze_vocals,
    build_vocalise_song_ir,
    hz_to_midi,
    midi_to_note_name,
)
from chimera_cover.ingest import IngestError, MediaInfo, ingest_media, probe_media
from chimera_cover.ir import DEFAULT_SAMPLE_RATE, SongIR, load_song_ir, save_song_ir
from chimera_cover.models import (
    DEFAULT_ALIGN_MODELS,
    DEFAULT_ASR_MODEL,
    DEFAULT_DEREVERB_MODEL,
    DEFAULT_LEAD_MODEL,
    DEFAULT_VAD_MODEL,
    DEFAULT_VOCAL_MODEL,
    ModelError,
    default_models_dir,
    download_model,
    get_model_spec,
    list_models,
    model_local_status,
    verify_model,
)
from chimera_cover.phonetics import PhoneticsError
from chimera_cover.plan import (
    DEFAULT_EPILARYNX,
    DEFAULT_PHRASE_GAP_SEC,
    VOICE_PRESETS,
    PlanConfig,
    PlanError,
    plan_song_ir_files,
)
from chimera_cover.render import RenderError, find_renderer, render_request_file, render_song_ir
from chimera_cover.separate import (
    AudioStats,
    SeparationError,
    compute_audio_stats,
    resolve_dereverb_model,
    separate_audio,
)
from chimera_cover.transcribe import TranscribeError, transcribe_vocals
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


def _common_flags_parser() -> argparse.ArgumentParser:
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


def build_parser() -> argparse.ArgumentParser:
    common = _common_flags_parser()
    parser = argparse.ArgumentParser(prog="chimera-cover", parents=[common])
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("version", parents=[common], help="Print package version")

    probe_p = sub.add_parser("probe", parents=[common], help="Inspect local audio or video file metadata")
    probe_p.add_argument("input_media", type=Path, help="Input local audio or video file")

    ingest_p = sub.add_parser("ingest", parents=[common], help="Probe and extract normalized WAV audio into a work dir")
    ingest_p.add_argument("input_media", type=Path, help="Input local audio or video file")
    ingest_p.add_argument("work_dir", type=Path, help="Output directory for audio_48k.wav and media_info.json")
    ingest_p.add_argument("--sample-rate", type=int, default=DEFAULT_SAMPLE_RATE, help="Target sample rate (Hz)")
    ingest_p.add_argument("--channels", type=int, default=2, choices=(1, 2), help="Target channel count")

    models_p = sub.add_parser("models", parents=[common], help="List, download, or verify pinned ONNX models")
    models_sub = models_p.add_subparsers(dest="models_command", required=True)

    models_list_p = models_sub.add_parser(
        "list", parents=[common], help="List registered models and local cache status"
    )
    models_list_p.add_argument("--models-dir", type=Path, default=None, help="Override local model cache directory")

    models_dl_p = models_sub.add_parser(
        "download", parents=[common], help="Download and SHA-256-verify a pinned ONNX model"
    )
    models_dl_p.add_argument("model_id", help="Registered model ID (see: chimera-cover models list)")
    models_dl_p.add_argument("--models-dir", type=Path, default=None, help="Override local model cache directory")
    models_dl_p.add_argument("--force", action="store_true", help="Re-download even if a file already exists")

    models_ver_p = models_sub.add_parser(
        "verify", parents=[common], help="Verify locally cached model SHA-256 checksums"
    )
    models_ver_p.add_argument("model_id", nargs="?", default=None, help="Optional specific model ID to verify")
    models_ver_p.add_argument("--models-dir", type=Path, default=None, help="Override local model cache directory")

    sep_p = sub.add_parser(
        "separate", parents=[common], help="Separate WAV audio into vocals.wav and instrumental.wav offline"
    )
    sep_p.add_argument("input_wav", type=Path, help="Input mono or stereo WAV file")
    sep_p.add_argument("work_dir", type=Path, help="Output directory for vocals.wav and instrumental.wav")
    sep_p.add_argument("--model", default=DEFAULT_VOCAL_MODEL, help="Vocal separation model ID")
    sep_p.add_argument(
        "--lead-only",
        action="store_true",
        help=f"Run {DEFAULT_LEAD_MODEL} after separation to isolate centered lead vocals (auto-falls back if lead is stereo-doubled)",
    )
    derev_group = sep_p.add_mutually_exclusive_group()
    derev_group.add_argument(
        "--dereverb",
        default=None,
        help=f"De-reverb model ID (defaults automatically to {DEFAULT_DEREVERB_MODEL} when installed)",
    )
    derev_group.add_argument(
        "--no-dereverb",
        action="store_true",
        help="Disable automatic de-reverb even if installed locally",
    )
    sep_p.add_argument("--models-dir", type=Path, default=None, help="Override local model cache directory")
    sep_p.add_argument("--overlap", type=float, default=0.25, help="Chunk overlap ratio in [0.0, 0.75]")
    sep_p.add_argument("--threads", type=int, default=2, help="ONNX Runtime intra-op CPU threads (1-4)")

    analyze_p = sub.add_parser(
        "analyze", parents=[common], help="Extract 100 Hz F0, breath/expression controls, and notes"
    )
    analyze_p.add_argument("input_wav", type=Path, help="Input vocal WAV file (mono or stereo)")
    analyze_p.add_argument("work_dir", type=Path, help="Output directory for vocal_analysis.json")
    analyze_p.add_argument("--fmin", type=float, default=DEFAULT_FMIN_HZ, help="Minimum F0 search frequency (Hz)")
    analyze_p.add_argument("--fmax", type=float, default=DEFAULT_FMAX_HZ, help="Maximum F0 search frequency (Hz)")
    analyze_p.add_argument(
        "--confidence",
        type=float,
        default=DEFAULT_CONFIDENCE_THRESHOLD,
        help="Voicing confidence threshold in [0.0, 1.0]",
    )
    analyze_p.add_argument("--threads", type=int, default=2, help="ONNX Runtime intra-op CPU threads (1-4)")
    analyze_p.add_argument(
        "--vocalise-ir",
        type=Path,
        default=None,
        help="Optional output path for a vowel-vocalise SongIR v1 preview JSON",
    )
    analyze_p.add_argument("--vowel", default="ɑ", help="IPA vowel for --vocalise-ir preview")

    align_p = sub.add_parser(
        "align", parents=[common], help="Force-align EN/DE lyrics onto vocal WAV offline"
    )
    align_p.add_argument("input_wav", type=Path, help="Input vocal WAV file (mono or stereo)")
    align_p.add_argument("lyrics_file", type=Path, help="Path to UTF-8 lyrics text file")
    align_p.add_argument("work_dir", type=Path, help="Output directory for alignment.json")
    align_p.add_argument("--lang", default="en", choices=("en", "de"), help="Lyrics language (en or de)")
    align_p.add_argument("--model", default=None, help="Optional registered align model ID (defaults by --lang)")
    align_p.add_argument("--models-dir", type=Path, default=None, help="Override local model cache directory")
    align_p.add_argument("--threads", type=int, default=2, help="PyTorch CPU intra-op threads (1-4)")

    trans_p = sub.add_parser(
        "transcribe", parents=[common], help="Transcribe EN/DE vocals offline using Whisper"
    )
    trans_p.add_argument("input_wav", type=Path, help="Input vocal WAV file (mono or stereo)")
    trans_p.add_argument("work_dir", type=Path, help="Output directory for transcript.json and lyrics.txt")
    trans_p.add_argument(
        "--lang",
        default="en",
        choices=("en", "de", "auto"),
        help="Lyrics language hint (en, de, or auto)",
    )
    trans_p.add_argument(
        "--model",
        default=DEFAULT_ASR_MODEL,
        help=f"Registered Whisper ASR model ID (default: {DEFAULT_ASR_MODEL})",
    )
    trans_p.add_argument(
        "--vad-model",
        default=None,
        help=f"Optional VAD model ID for chunking (default: auto-use {DEFAULT_VAD_MODEL} if installed)",
    )
    trans_p.add_argument(
        "--no-vad",
        action="store_true",
        help="Disable Silero VAD chunking and fall back to RMS energy gating",
    )
    trans_p.add_argument("--models-dir", type=Path, default=None, help="Override local model cache directory")
    trans_p.add_argument("--threads", type=int, default=2, help="PyTorch CPU intra-op threads (1-4)")
    trans_p.add_argument(
        "--align",
        action="store_true",
        help="Also run CTC forced alignment after unloading Whisper",
    )
    trans_p.add_argument(
        "--align-model",
        default=None,
        help="Optional registered CTC align model ID when --align is set",
    )

    # Timeline planner combining vocal analysis, forced alignment, and EN/DE G2P.
    plan_p = sub.add_parser(
        "plan", parents=[common], help="Build SongIR v1 JSON from vocal analysis and aligned lyrics"
    )
    plan_p.add_argument("analysis_json", type=Path, help="Path to vocal_analysis.json")
    plan_p.add_argument("alignment_json", type=Path, help="Path to alignment.json")
    plan_p.add_argument("work_dir", type=Path, help="Output directory for song_ir.json")
    plan_p.add_argument("--out", type=Path, default=None, help="Override output SongIR JSON path")
    plan_p.add_argument("--lang", choices=("en", "de"), default=None, help="Override lyrics language (en or de)")
    plan_p.add_argument(
        "--voice",
        choices=("auto", *VOICE_PRESETS.keys()),
        default="auto",
        help="Neutral anatomical voice preset (default: auto from vocal analysis)",
    )
    plan_p.add_argument("--female", type=float, default=None, help="Override BodyMix female weight in [0.0, 1.0]")
    plan_p.add_argument("--child", type=float, default=None, help="Override BodyMix child weight in [0.0, 1.0]")
    plan_p.add_argument(
        "--epilarynx",
        type=float,
        default=DEFAULT_EPILARYNX,
        help=f"Epilarynx singer's formant constriction in [0.0, 1.0] (default: {DEFAULT_EPILARYNX})",
    )
    plan_p.add_argument("--semitones", type=float, default=0.0, help="Pitch transposition in semitones [-24, 24]")
    plan_p.add_argument("--bpm", type=float, default=None, help="Override estimated tempo (BPM)")
    plan_p.add_argument("--downbeat", type=float, default=None, help="Override downbeat timestamp (sec)")
    plan_p.add_argument(
        "--phrase-gap",
        type=float,
        default=DEFAULT_PHRASE_GAP_SEC,
        help=f"Minimum inter-word gap (sec) that starts a new phrase (default: {DEFAULT_PHRASE_GAP_SEC})",
    )
    plan_p.add_argument("--models-dir", type=Path, default=None, help="Override local model cache directory")
    plan_p.add_argument("--dict", type=Path, default=None, help="Optional local cmudict.dict path for English")
    plan_p.add_argument(
        "--require-dict",
        action="store_true",
        help="Fail instead of falling back to MIT rules if cmudict-en is not installed",
    )

    render_ir_p = sub.add_parser(
        "render-ir", parents=[common], help="Render a RenderRequest JSON via chimera-render"
    )
    render_ir_p.add_argument("request", type=Path, help="Path to RenderRequest JSON")
    render_ir_p.add_argument("out_wav", type=Path, help="Output WAV path")
    render_ir_p.add_argument("--tele", type=Path, default=None, help="Optional output .tele path")
    render_ir_p.add_argument("--float", dest="float_pcm", action="store_true", help="Write 32-bit float WAV")

    render_song_p = sub.add_parser(
        "render-song", parents=[common], help="Validate and render a SongIR JSON via chimera-render"
    )
    render_song_p.add_argument("song_ir", type=Path, help="Path to SongIR v1 JSON")
    render_song_p.add_argument("out_wav", type=Path, help="Output WAV path")
    render_song_p.add_argument("--tele", type=Path, default=None, help="Optional output .tele path")
    render_song_p.add_argument("--float", dest="float_pcm", action="store_true", help="Write 32-bit float WAV")
    render_song_p.add_argument("--keep-request", type=Path, default=None, help="Save exported RenderRequest JSON")
    return parser


def _channel_label(channels: int | None) -> str:
    if channels == 1:
        return "mono"
    if channels == 2:
        return "stereo"
    if channels is not None:
        return f"{channels}ch"
    return "unknown ch"


def _format_audio_stream(info: MediaInfo) -> str:
    if not info.has_audio:
        return "none"
    parts = [info.audio_codec or "unknown"]
    if info.audio_sample_rate is not None:
        parts.append(format_hz(info.audio_sample_rate))
    parts.append(_channel_label(info.audio_channels))
    if info.audio_bit_rate is not None:
        parts.append(format_bitrate(info.audio_bit_rate))
    return ", ".join(parts)


def _format_video_stream(info: MediaInfo) -> str:
    if not info.has_video:
        return "none (audio only)"
    parts = [info.video_codec or "unknown"]
    if info.video_width is not None and info.video_height is not None:
        parts.append(f"{info.video_width}x{info.video_height}")
    if info.video_fps is not None:
        fps_str = f"{info.video_fps:.2f}".rstrip("0").rstrip(".")
        parts.append(f"{fps_str} fps")
    return ", ".join(parts)


def _format_stats_summary(stats: AudioStats) -> str:
    parts: list[str] = []
    if stats.file_size_bytes is not None:
        parts.append(format_bytes(stats.file_size_bytes))
    parts.append(f"peak {format_db(stats.peak_dbfs)}")
    parts.append(f"rms {format_db(stats.rms_dbfs)}")
    parts.append(f"active {stats.active_ratio * 100.0:.0f}%")
    return " | ".join(parts)


def _print_media_info(ui: TerminalUI, info: MediaInfo) -> None:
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
            ("Audio", _format_audio_stream(info)),
            ("Video", _format_video_stream(info)),
        ]
    )


def _print_song_ir_summary(ui: TerminalUI, ir: SongIR) -> None:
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


def _format_bytes_pair(done: float, total: float | None) -> str:
    done_str = format_bytes(int(done))
    if total is not None and total > 0:
        return f"{done_str} / {format_bytes(int(total))}"
    return done_str


def _format_bytes_rate(done: float, elapsed: float) -> str:
    if elapsed <= 0.05 or done <= 0.0:
        return ""
    mb_per_s = (done / 1_000_000.0) / elapsed
    return f"{mb_per_s:.1f} MB/s"


def _format_sec_pair(done: float, total: float | None) -> str:
    if total is not None and total > 0.0:
        return f"{done:.1f}s / {total:.1f}s"
    return f"{done:.1f}s"


def _format_realtime_rate(done_sec: float, elapsed: float) -> str:
    if elapsed <= 0.05 or done_sec <= 0.0:
        return ""
    return f"{done_sec / elapsed:.1f}x"


def _handle_probe(args: argparse.Namespace, ui: TerminalUI) -> int:
    info = probe_media(args.input_media)
    if ui.quiet:
        size_part = f" | {format_bytes(info.file_size_bytes)}" if info.file_size_bytes is not None else ""
        print(
            sanitize_text(
                f"{Path(info.source_path).name}: {format_duration(info.duration_sec)}"
                f"{size_part} | audio={_format_audio_stream(info)} | video={_format_video_stream(info)}"
            )
        )
        return 0
    _print_media_info(ui, info)
    return 0


def _handle_ingest(args: argparse.Namespace, ui: TerminalUI) -> int:
    info = probe_media(args.input_media)
    _print_media_info(ui, info)

    t0 = time.monotonic()
    with ui.progress(
        "Extracting audio",
        total=info.duration_sec,
        format_amount=_format_sec_pair,
        format_rate=_format_realtime_rate,
    ) as bar:
        res = ingest_media(
            args.input_media,
            args.work_dir,
            sample_rate=args.sample_rate,
            channels=args.channels,
            on_progress=lambda done, total: bar.update(done, total),
        )
        bar.finish()

    if ui.quiet:
        print(f"ingested {res.info.duration_sec:.2f}s -> {sanitize_text(res.audio_wav_path)}")
        return 0

    elapsed = time.monotonic() - t0
    wav_size = res.audio_wav_path.stat().st_size if res.audio_wav_path.is_file() else 0
    ui.section("Ingest Output")
    ui.kv_block(
        [
            (
                "Audio WAV",
                f"{res.audio_wav_path} ({format_bytes(wav_size)}, "
                f"{format_hz(args.sample_rate)}, {_channel_label(args.channels)}, float32)",
            ),
            ("Media JSON", str(res.media_info_path)),
            ("Elapsed", format_duration(elapsed)),
        ]
    )
    return 0


def _handle_models(args: argparse.Namespace, ui: TerminalUI) -> int:
    if args.models_command == "list":
        cache_dir = default_models_dir(args.models_dir)
        if not ui.quiet:
            ui.section("Registered Models")
            ui.kv("Cache dir", str(cache_dir), label_width=13)
        for spec in list_models():
            status, path = model_local_status(spec.model_id, models_dir=args.models_dir)
            total_bytes = spec.total_size_bytes
            if ui.quiet:
                print(
                    sanitize_text(
                        f"{spec.model_id}\t{spec.stage}\t{format_bytes(total_bytes)}\t{status}\t{path}"
                    )
                )
                continue
            print()
            print(
                sanitize_text(f"{spec.model_id} ")
                + ui.badge(status)
                + sanitize_text(f"  ({spec.stage}, {format_bytes(total_bytes)})")
            )
            detail_rows: list[tuple[str, object]] = []
            if spec.mdx is not None:
                detail_rows.append(("File", spec.filename))
                detail_rows.append(
                    (
                        "MDX params",
                        f"{format_hz(spec.mdx.sample_rate)}, n_fft={spec.mdx.n_fft}, "
                        f"hop={spec.mdx.hop_length}, dim_f={spec.mdx.dim_f}, dim_t={spec.mdx.dim_t}",
                    )
                )
            elif spec.ctc is not None:
                detail_rows.append(("Bundle dir", spec.filename))
                detail_rows.append(
                    (
                        "CTC aligner",
                        f"lang={spec.ctc.language}, {format_hz(spec.ctc.sample_rate)}, "
                        f"{len(spec.files)} files (SafeTensors)",
                    )
                )
                if spec.ctc.repo_id:
                    rev_short = spec.ctc.revision[:12] if spec.ctc.revision else "pinned"
                    detail_rows.append(("Repo", f"{spec.ctc.repo_id} @ {rev_short}"))
            elif spec.asr is not None:
                detail_rows.append(("Bundle dir", spec.filename))
                mode_label = "multilingual" if spec.asr.multilingual else "monolingual"
                detail_rows.append(
                    (
                        "Whisper ASR",
                        f"{format_hz(spec.asr.sample_rate)}, {mode_label}, "
                        f"{len(spec.files)} files (SafeTensors)",
                    )
                )
                if spec.asr.repo_id:
                    rev_short = spec.asr.revision[:12] if spec.asr.revision else "pinned"
                    detail_rows.append(("Repo", f"{spec.asr.repo_id} @ {rev_short}"))
            elif spec.vad is not None:
                detail_rows.append(("File", spec.filename))
                detail_rows.append(
                    (
                        "VAD params",
                        f"{format_hz(spec.vad.sample_rate)}, window={spec.vad.window_samples} samples, ONNX",
                    )
                )
                if spec.vad.repo_id:
                    rev_short = spec.vad.revision[:12] if spec.vad.revision else "pinned"
                    detail_rows.append(("Repo", f"{spec.vad.repo_id} @ {rev_short}"))
            elif spec.lexicon is not None:
                # Plain text pronunciation lexicons are single verified files rather than bundles.
                detail_rows.append(("File", spec.filename))
                detail_rows.append(
                    (
                        "Lexicon",
                        f"lang={spec.lexicon.language}, format={spec.lexicon.format}",
                    )
                )
                if spec.lexicon.repo_id:
                    rev_short = spec.lexicon.revision[:12] if spec.lexicon.revision else "pinned"
                    detail_rows.append(("Repo", f"{spec.lexicon.repo_id} @ {rev_short}"))
            else:
                detail_rows.append(("Artifact", spec.filename))
            detail_rows.extend(
                [
                    ("Path", str(path)),
                    ("Attribution", spec.attribution),
                    ("Caveat", spec.usage_caveat),
                ]
            )
            ui.kv_block(detail_rows)
        return 0

    if args.models_command == "download":
        spec = get_model_spec(args.model_id)
        total_bytes = spec.total_size_bytes
        if not ui.quiet:
            ui.section("Model Download")
            ui.kv_block(
                [
                    ("Model ID", spec.model_id),
                    (
                        "Bundle" if spec.is_bundle else "File",
                        f"{spec.filename} ({format_bytes(total_bytes)})",
                    ),
                    ("Stage", spec.stage),
                    ("Attribution", spec.attribution),
                    ("License", spec.license_note),
                    ("Caveat", spec.usage_caveat),
                ]
            )

        t0 = time.monotonic()
        active_bar: ProgressBar | None = None

        def _on_status(status: str) -> None:
            nonlocal active_bar
            if active_bar is not None:
                active_bar.finish()
            label = (
                f"Verifying cached {spec.model_id}"
                if status == "verifying_cached"
                else f"Downloading {spec.model_id}"
            )
            active_bar = ui.progress(
                label,
                total=float(total_bytes),
                format_amount=_format_bytes_pair,
                format_rate=_format_bytes_rate,
            )
            active_bar.__enter__()

        def _on_progress(done: int, total: int) -> None:
            if active_bar is not None:
                active_bar.update(float(done), float(total))

        try:
            dest = download_model(
                args.model_id,
                models_dir=args.models_dir,
                force=args.force,
                on_status=_on_status,
                on_progress=_on_progress,
            )
            if active_bar is not None:
                active_bar.finish()
        except BaseException:
            if active_bar is not None:
                active_bar.__exit__(*sys.exc_info())
            raise

        elapsed = time.monotonic() - t0
        if ui.quiet:
            print(f"verified: {sanitize_text(dest)}")
            return 0
        ui.kv_block(
            [
                ("SHA-256", f"{spec.manifest_sha256[:16]}... (verified)"),
                ("Saved to", str(dest)),
                ("Elapsed", format_duration(elapsed)),
            ]
        )
        return 0

    if args.models_command == "verify":
        def _verify_with_bar(model_id: str) -> Path:
            spec = get_model_spec(model_id)
            with ui.progress(
                f"Verifying {model_id}",
                total=float(spec.total_size_bytes),
                format_amount=_format_bytes_pair,
                format_rate=_format_bytes_rate,
            ) as bar:
                dest = verify_model(
                    model_id,
                    models_dir=args.models_dir,
                    on_progress=lambda done, total: bar.update(float(done), float(total)),
                )
                bar.finish()
                return dest

        if args.model_id is not None:
            dest = _verify_with_bar(args.model_id)
            spec = get_model_spec(args.model_id)
            print(
                sanitize_text(
                    f"verified {args.model_id} (sha256:{spec.manifest_sha256[:12]}...): {dest}"
                )
            )
            return 0

        verified_any = False
        for spec in list_models():
            status, _ = model_local_status(spec.model_id, models_dir=args.models_dir)
            if status != "missing":
                dest = _verify_with_bar(spec.model_id)
                print(
                    sanitize_text(
                        f"verified {spec.model_id} (sha256:{spec.manifest_sha256[:12]}...): {dest}"
                    )
                )
                verified_any = True
        if not verified_any:
            cache_dir = default_models_dir(args.models_dir)
            print(sanitize_text(f"no models installed in {cache_dir}"))
        return 0

    return 1


def _handle_separate(args: argparse.Namespace, ui: TerminalUI) -> int:
    lead_model_id = DEFAULT_LEAD_MODEL if args.lead_only else None
    dereverb_req = None if args.no_dereverb else (args.dereverb if args.dereverb is not None else "auto")
    effective_dereverb = resolve_dereverb_model(dereverb_req, models_dir=args.models_dir)

    active_bar: ProgressBar | None = None
    active_stage: str | None = None

    def _close_bar() -> None:
        nonlocal active_bar, active_stage
        if active_bar is not None:
            active_bar.finish()
            active_bar = None
            active_stage = None

    def _on_stage(stage: str, message: str) -> None:
        nonlocal active_bar, active_stage
        _close_bar()
        if stage in ("separate", "lead", "dereverb"):
            if stage == "separate":
                label = f"Separating ({args.model})"
            elif stage == "lead":
                label = f"Isolating lead ({lead_model_id})"
            else:
                label = f"De-reverbing ({effective_dereverb})"
            active_stage = stage
            active_bar = ui.progress(
                label,
                unit="chunks",
                format_rate=lambda done, elapsed: f"{elapsed / done:.2f}s/chunk" if done > 0 else "",
            )
            active_bar.__enter__()
        else:
            ui.step(message)

    def _on_progress(stage: str, done: int, total: int) -> None:
        if active_bar is not None and active_stage == stage:
            active_bar.update(float(done), float(total))
            if total > 0 and done >= total:
                _close_bar()

    try:
        res = separate_audio(
            args.input_wav,
            args.work_dir,
            model_id=args.model,
            lead_model_id=lead_model_id,
            dereverb_model_id=effective_dereverb,
            models_dir=args.models_dir,
            overlap=args.overlap,
            num_threads=args.threads,
            on_stage=_on_stage,
            on_progress=_on_progress,
        )
        _close_bar()
    except BaseException:
        if active_bar is not None:
            active_bar.__exit__(*sys.exc_info())
        raise

    if ui.quiet:
        print(f"vocals -> {sanitize_text(res.vocals_path)}")
        print(f"instrumental -> {sanitize_text(res.instrumental_path)}")
        if res.vocals_backing_path is not None:
            print(f"vocals_backing -> {sanitize_text(res.vocals_backing_path)}")
        if res.vocals_wet_path is not None:
            print(f"vocals_wet -> {sanitize_text(res.vocals_wet_path)}")
        return 0

    duration_sec = res.num_samples / res.sample_rate
    model_chain = [res.model_id]
    if res.dereverb_model_id:
        model_chain.append(res.dereverb_model_id)
    if res.lead_model_id:
        model_chain.append(res.lead_model_id)

    rows: list[tuple[str, object]] = [
        ("Duration", f"{format_duration(duration_sec)} @ {format_hz(res.sample_rate)}"),
        ("Model", " + ".join(model_chain)),
    ]
    if res.chunks_processed is not None:
        chunk_parts = [f"{res.chunks_processed} separation"]
        if res.dereverb_chunks is not None:
            chunk_parts.append(f"{res.dereverb_chunks} dereverb")
        if res.lead_chunks is not None:
            chunk_parts.append(f"{res.lead_chunks} lead")
        rows.append(("Chunks", " + ".join(chunk_parts)))
    if res.input_stats is not None:
        rows.append(("Input", _format_stats_summary(res.input_stats)))
    if res.vocals_stats is not None:
        rows.append(("Vocals", f"{res.vocals_path} ({_format_stats_summary(res.vocals_stats)})"))
    else:
        rows.append(("Vocals", str(res.vocals_path)))
    if res.instrumental_stats is not None:
        rows.append(
            ("Instrumental", f"{res.instrumental_path} ({_format_stats_summary(res.instrumental_stats)})")
        )
    else:
        rows.append(("Instrumental", str(res.instrumental_path)))
    if res.vocals_backing_path is not None:
        if res.vocals_backing_stats is not None:
            rows.append(
                (
                    "Vocals (backing)",
                    f"{res.vocals_backing_path} ({_format_stats_summary(res.vocals_backing_stats)})",
                )
            )
        else:
            rows.append(("Vocals (backing)", str(res.vocals_backing_path)))
    if res.vocals_wet_path is not None:
        if res.vocals_wet_stats is not None:
            rows.append(
                ("Vocals (wet)", f"{res.vocals_wet_path} ({_format_stats_summary(res.vocals_wet_stats)})")
            )
        else:
            rows.append(("Vocals (wet)", str(res.vocals_wet_path)))
    if res.lead_fallback_reason is not None:
        rows.append(("Lead fallback", res.lead_fallback_reason))
    if res.elapsed_sec is not None:
        rtf = duration_sec / max(res.elapsed_sec, 1e-6)
        rows.append(("Elapsed", f"{format_duration(res.elapsed_sec)} ({rtf:.2f}x realtime)"))

    ui.section("Stem Separation")
    ui.kv_block(rows)
    return 0


def _handle_analyze(args: argparse.Namespace, ui: TerminalUI) -> int:
    active_bar: ProgressBar | None = None

    def _close_bar() -> None:
        nonlocal active_bar
        if active_bar is not None:
            active_bar.finish()
            active_bar = None

    def _on_stage(stage: str, message: str) -> None:
        nonlocal active_bar
        _close_bar()
        if stage == "f0":
            active_bar = ui.progress(
                "Detecting pitch (SwiftF0)",
                unit="chunks",
                format_rate=lambda done, elapsed: f"{elapsed / done:.2f}s/chunk" if done > 0 else "",
            )
            active_bar.__enter__()
        else:
            ui.step(message)

    def _on_progress(stage: str, done: int, total: int) -> None:
        if stage == "f0" and active_bar is not None:
            active_bar.update(float(done), float(total))
            if total > 0 and done >= total:
                _close_bar()

    try:
        analysis, out_json = analyze_vocals(
            args.input_wav,
            args.work_dir,
            fmin=args.fmin,
            fmax=args.fmax,
            confidence_threshold=args.confidence,
            num_threads=args.threads,
            on_stage=_on_stage,
            on_progress=_on_progress,
        )
        _close_bar()
    except BaseException:
        if active_bar is not None:
            active_bar.__exit__(*sys.exc_info())
        raise

    vocalise_path: Path | None = None
    if args.vocalise_ir is not None:
        ir = build_vocalise_song_ir(analysis, vowel=args.vowel)
        vocalise_path = save_song_ir(ir, args.vocalise_ir)

    if ui.quiet:
        if out_json is not None:
            print(f"analysis -> {sanitize_text(out_json)}")
        if vocalise_path is not None:
            print(f"vocalise_ir -> {sanitize_text(vocalise_path)}")
        return 0

    n_frames = len(analysis.frames.f0_hz or ())
    ctrl_hz = analysis.sample_rate / analysis.hop_samples
    if (
        analysis.f0_min_hz is not None
        and analysis.f0_max_hz is not None
        and analysis.f0_median_hz is not None
    ):
        lo_n = midi_to_note_name(hz_to_midi(analysis.f0_min_hz))
        hi_n = midi_to_note_name(hz_to_midi(analysis.f0_max_hz))
        med_n = midi_to_note_name(hz_to_midi(analysis.f0_median_hz))
        pitch_desc = (
            f"{lo_n} ({analysis.f0_min_hz:.1f} Hz) - {hi_n} ({analysis.f0_max_hz:.1f} Hz)"
            f" | median {med_n} ({analysis.f0_median_hz:.1f} Hz)"
        )
    else:
        pitch_desc = "none detected"

    if analysis.vibrato_rate_hz is not None and analysis.vibrato_depth_cents is not None:
        vib_desc = f"{analysis.vibrato_rate_hz:.2f} Hz, +/-{analysis.vibrato_depth_cents:.0f} cents"
    else:
        vib_desc = "none detected"

    pressures = analysis.frames.pressure_cmh2o or []
    active_p = [p for p in pressures if p > 0.5]
    if active_p:
        active_p_sorted = sorted(active_p)
        med_p = active_p_sorted[len(active_p_sorted) // 2]
        pressure_desc = f"{min(active_p):.1f}-{max(active_p):.1f} cmH2O (median {med_p:.1f})"
    else:
        pressure_desc = "0.0 cmH2O (silent)"

    rows: list[tuple[str, object]] = [
        ("Duration", f"{format_duration(analysis.duration_sec)} ({n_frames} frames @ {ctrl_hz:.1f} Hz)"),
        ("Voiced", f"{analysis.voiced_ratio * 100.0:.1f}% | {len(analysis.notes)} notes"),
        ("Pitch range", pitch_desc),
        ("Vibrato", vib_desc),
        ("Pressure", pressure_desc),
        (
            "Voice body",
            f"female={analysis.suggested_body.female:.2f}, child={analysis.suggested_body.child:.2f}",
        ),
    ]
    formant_parts: list[str] = []
    if analysis.formant_f3_hz is not None:
        formant_parts.append(f"F3 {analysis.formant_f3_hz:.0f} Hz")
    if analysis.formant_f4_hz is not None:
        formant_parts.append(f"F4 {analysis.formant_f4_hz:.0f} Hz")
    if formant_parts:
        rows.append(("Formants", ", ".join(formant_parts)))
    if out_json is not None:
        json_size = out_json.stat().st_size if out_json.is_file() else 0
        rows.append(("Analysis", f"{out_json} ({format_bytes(json_size)})"))
    if vocalise_path is not None:
        rows.append(("Vocalise IR", str(vocalise_path)))
    if analysis.elapsed_sec is not None:
        rtf = analysis.duration_sec / max(analysis.elapsed_sec, 1e-6)
        rows.append(("Elapsed", f"{format_duration(analysis.elapsed_sec)} ({rtf:.1f}x realtime)"))

    ui.section("Vocal Analysis")
    ui.kv_block(rows)
    return 0


def _run_align_step(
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
) -> int:
    model_label = model_id or DEFAULT_ALIGN_MODELS[language]
    active_bar: ProgressBar | None = None

    def _close_bar() -> None:
        nonlocal active_bar
        if active_bar is not None:
            active_bar.finish()
            active_bar = None

    def _on_stage(stage: str, message: str) -> None:
        nonlocal active_bar
        _close_bar()
        if stage == "score":
            active_bar = ui.progress(
                f"Scoring CTC emissions ({model_label})",
                unit="chunks",
                format_rate=lambda done, elapsed: f"{elapsed / done:.2f}s/chunk" if done > 0 else "",
            )
            active_bar.__enter__()
        else:
            ui.step(message)

    def _on_progress(stage: str, done: int, total: int) -> None:
        if stage == "score" and active_bar is not None:
            active_bar.update(float(done), float(total))
            if total > 0 and done >= total:
                _close_bar()

    try:
        alignment, out_json = align_lyrics(
            input_wav,
            lyrics_text,
            work_dir,
            language=language,
            model_id=model_id,
            models_dir=models_dir,
            windows=windows,
            num_threads=threads,
            on_stage=_on_stage,
            on_progress=_on_progress,
        )
        _close_bar()
    except BaseException:
        if active_bar is not None:
            active_bar.__exit__(*sys.exc_info())
        raise

    if ui.quiet:
        if out_json is not None:
            print(f"alignment -> {sanitize_text(out_json)} ({len(alignment.words)} words)")
        return 0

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
    return 0


def _handle_align(args: argparse.Namespace, ui: TerminalUI) -> int:
    lyrics_text = load_lyrics_file(args.lyrics_file)
    return _run_align_step(
        ui,
        input_wav=args.input_wav,
        lyrics_text=lyrics_text,
        work_dir=args.work_dir,
        language=args.lang,
        model_id=args.model,
        models_dir=args.models_dir,
        threads=args.threads,
    )


def _handle_transcribe(args: argparse.Namespace, ui: TerminalUI) -> int:
    active_bar: ProgressBar | None = None

    def _close_bar() -> None:
        nonlocal active_bar
        if active_bar is not None:
            active_bar.finish()
            active_bar = None

    def _on_stage(stage: str, message: str) -> None:
        nonlocal active_bar
        _close_bar()
        if stage == "transcribe" and not message.startswith("No active"):
            active_bar = ui.progress(
                f"Transcribing vocals ({args.model})",
                unit="chunks",
                format_rate=lambda done, elapsed: f"{elapsed / done:.2f}s/chunk" if done > 0 else "",
            )
            active_bar.__enter__()
        else:
            ui.step(message)

    def _on_progress(stage: str, done: int, total: int) -> None:
        if stage == "transcribe" and active_bar is not None:
            active_bar.update(float(done), float(total))
            if total > 0 and done >= total:
                _close_bar()

    try:
        vad_choice = None if args.no_vad else (args.vad_model or "auto")
        res = transcribe_vocals(
            args.input_wav,
            args.work_dir,
            language=args.lang,
            model_id=args.model,
            vad_model=vad_choice,
            models_dir=args.models_dir,
            num_threads=args.threads,
            on_stage=_on_stage,
            on_progress=_on_progress,
        )
        _close_bar()
    except BaseException:
        if active_bar is not None:
            active_bar.__exit__(*sys.exc_info())
        raise

    tr = res.transcript
    if ui.quiet:
        if res.transcript_path is not None:
            print(f"transcript -> {sanitize_text(res.transcript_path)} ({len(tr.segments)} segments)")
        if res.lyrics_path is not None:
            print(f"lyrics -> {sanitize_text(res.lyrics_path)}")
    else:
        lang_desc = tr.language
        if tr.language == "auto" and tr.detected_language:
            lang_desc = f"auto -> {tr.detected_language}"
        word_count = len(tr.text.split()) if tr.text else 0
        preview_raw = " / ".join(s.text for s in tr.segments)
        preview = preview_raw[:77] + "..." if len(preview_raw) > 80 else preview_raw

        rows: list[tuple[str, object]] = [
            ("Language", lang_desc),
            ("Model", tr.model_id),
            ("Duration", format_duration(tr.duration_sec)),
            ("Content", f"{len(tr.segments)} segments, {word_count} words"),
        ]
        if preview:
            rows.append(("Preview", preview))
        if res.transcript_path is not None:
            tr_size = res.transcript_path.stat().st_size if res.transcript_path.is_file() else 0
            rows.append(("Transcript", f"{res.transcript_path} ({format_bytes(tr_size)})"))
        if res.lyrics_path is not None:
            lyr_size = res.lyrics_path.stat().st_size if res.lyrics_path.is_file() else 0
            rows.append(("Lyrics TXT", f"{res.lyrics_path} ({format_bytes(lyr_size)})"))
        if tr.elapsed_sec is not None:
            rtf = tr.duration_sec / max(tr.elapsed_sec, 1e-6)
            rows.append(("Elapsed", f"{format_duration(tr.elapsed_sec)} ({rtf:.1f}x realtime)"))

        ui.section("Lyrics Transcript")
        ui.kv_block(rows)

    if args.align:
        if args.lang in ("en", "de"):
            align_lang = args.lang
        elif tr.detected_language in ("en", "de"):
            align_lang = tr.detected_language
        else:
            raise TranscribeError(
                "cannot auto-align: detected language is not 'en' or 'de'; pass --lang en|de"
            )
        if tr.text.strip():
            anchor_windows = (
                [AlignmentWindow(s.text, s.start_sec, s.end_sec) for s in tr.segments]
                if tr.segments
                else None
            )
            return _run_align_step(
                ui,
                input_wav=args.input_wav,
                lyrics_text=tr.to_lyrics_text(),
                work_dir=args.work_dir,
                language=align_lang,
                model_id=args.align_model,
                models_dir=args.models_dir,
                threads=args.threads,
                windows=anchor_windows,
            )
        ui.step("No transcribed lyrics to align; skipping alignment")

    return 0


def _handle_plan(args: argparse.Namespace, ui: TerminalUI) -> int:
    # Assemble SongIR from vocal analysis, aligned words, and EN/DE G2P syllables.
    config = PlanConfig(
        language=args.lang,
        voice_preset=args.voice,
        female=args.female,
        child=args.child,
        epilarynx=args.epilarynx,
        semitones=args.semitones,
        bpm=args.bpm,
        downbeat_sec=args.downbeat,
        phrase_gap_sec=args.phrase_gap,
        require_dict=bool(args.require_dict),
    )
    res = plan_song_ir_files(
        args.analysis_json,
        args.alignment_json,
        args.work_dir,
        output_path=args.out,
        config=config,
        models_dir=args.models_dir,
        dict_path=args.dict,
    )

    if ui.quiet:
        if res.song_ir_path is not None:
            print(
                f"song_ir -> {sanitize_text(res.song_ir_path)} "
                f"({res.phrase_count} phrases, {res.syllable_count} syllables)"
            )
        return 0

    _print_song_ir_summary(ui, res.song_ir)
    if res.song_ir.language == "de":
        g2p_source = "Hochdeutsch rules"
    elif res.used_lexicon:
        g2p_source = "cmudict-en"
    else:
        g2p_source = "MIT rules (OOV fallback)"

    rows: list[tuple[str, object]] = [("G2P source", g2p_source)]
    if abs(args.semitones) > 1e-9:
        rows.append(("Pitch shift", f"{args.semitones:+.1f} semitones"))
    if res.song_ir_path is not None:
        json_size = res.song_ir_path.stat().st_size if res.song_ir_path.is_file() else 0
        rows.append(("SongIR JSON", f"{res.song_ir_path} ({format_bytes(json_size)})"))
    if res.elapsed_sec is not None:
        rows.append(("Elapsed", format_duration(res.elapsed_sec)))

    ui.section("Plan Output")
    ui.kv_block(rows)
    return 0


def _print_render_output(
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
        ("Output WAV", f"{out_wav} ({_format_stats_summary(stats)})"),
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


def _handle_render_ir(args: argparse.Namespace, ui: TerminalUI) -> int:
    sample_rate = DEFAULT_SAMPLE_RATE
    duration_sec = 0.0
    try:
        payload = json.loads(Path(args.request).read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            sr_val = payload.get("sampleRate")
            dur_val = payload.get("durationSec")
            if isinstance(sr_val, int) and not isinstance(sr_val, bool) and sr_val > 0:
                sample_rate = sr_val
            if isinstance(dur_val, (int, float)) and not isinstance(dur_val, bool) and dur_val > 0:
                duration_sec = float(dur_val)
    except Exception:
        pass

    t0 = time.monotonic()
    with ui.progress(
        "Synthesizing vocals",
        total=duration_sec if duration_sec > 0.0 else None,
        format_amount=_format_sec_pair,
        format_rate=_format_realtime_rate,
    ) as bar:
        def _on_prog(done_samples: int, total_samples: int) -> None:
            done_s = done_samples / sample_rate
            total_s = total_samples / sample_rate
            bar.update(done_s, total_s)

        render_request_file(
            args.request,
            args.out_wav,
            tele_path=args.tele,
            float_pcm=args.float_pcm,
            on_progress=_on_prog,
        )
        bar.finish()

    _print_render_output(
        ui,
        out_wav=args.out_wav,
        tele_path=args.tele,
        elapsed_sec=time.monotonic() - t0,
    )
    return 0


def _handle_render_song(args: argparse.Namespace, ui: TerminalUI) -> int:
    ir = load_song_ir(args.song_ir)
    _print_song_ir_summary(ui, ir)

    t0 = time.monotonic()
    with ui.progress(
        "Synthesizing vocals",
        total=ir.duration_sec,
        format_amount=_format_sec_pair,
        format_rate=_format_realtime_rate,
    ) as bar:
        def _on_prog(done_samples: int, total_samples: int) -> None:
            done_s = done_samples / ir.sample_rate
            total_s = total_samples / ir.sample_rate
            bar.update(done_s, total_s)

        render_song_ir(
            ir,
            args.out_wav,
            tele_path=args.tele,
            float_pcm=args.float_pcm,
            keep_request_path=args.keep_request,
            on_progress=_on_prog,
        )
        bar.finish()

    _print_render_output(
        ui,
        out_wav=args.out_wav,
        tele_path=args.tele,
        elapsed_sec=time.monotonic() - t0,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    ui = TerminalUI(
        quiet=bool(getattr(args, "quiet", False)),
        no_color=bool(getattr(args, "no_color", False)),
    )

    try:
        if args.command == "version":
            print(f"chimera-auto-cover {__version__}")
            return 0
        if args.command == "probe":
            return _handle_probe(args, ui)
        if args.command == "ingest":
            return _handle_ingest(args, ui)
        if args.command == "models":
            return _handle_models(args, ui)
        if args.command == "separate":
            return _handle_separate(args, ui)
        if args.command == "analyze":
            return _handle_analyze(args, ui)
        if args.command == "align":
            return _handle_align(args, ui)
        if args.command == "transcribe":
            return _handle_transcribe(args, ui)
        if args.command == "plan":
            return _handle_plan(args, ui)
        if args.command == "render-ir":
            return _handle_render_ir(args, ui)
        if args.command == "render-song":
            return _handle_render_song(args, ui)
    except (
        IngestError,
        ModelError,
        SeparationError,
        AnalysisError,
        AlignmentError,
        TranscribeError,
        PhoneticsError,
        PlanError,
        RenderError,
        ValueError,
        FileNotFoundError,
    ) as exc:
        print(f"error: {sanitize_text(exc)}", file=sys.stderr)
        return 1

    return 1


__all__ = ["build_parser", "find_renderer", "main"]

if __name__ == "__main__":
    sys.exit(main())
