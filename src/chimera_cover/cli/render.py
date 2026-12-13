"""Synthesis rendering and post-DSP cover mixing CLI commands."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from chimera_cover.cli._common import (
    StageBarSpec,
    StageProgressController,
    format_realtime_rate,
    format_sec_pair,
    format_stats_summary,
    print_render_output,
    print_song_ir_summary,
)
from chimera_cover.ingest import MediaInfo, probe_media, remux_audio_into_video
from chimera_cover.ir import DEFAULT_SAMPLE_RATE, load_song_ir
from chimera_cover.mix import MixConfig, MixResult, mix_cover
from chimera_cover.render import render_request_file, render_song_ir
from chimera_cover.ui import TerminalUI, format_bytes, format_db, format_duration, sanitize_text


def add_mix_options(parser: argparse.ArgumentParser) -> None:
    """Register shared post-DSP mix tuning options for both `mix` and `cover`."""
    parser.add_argument("--vocal-gain-db", type=float, default=0.0, help="Vocal level offset (dB)")
    parser.add_argument(
        "--reverb-mix",
        type=float,
        default=0.14,
        help="Stereo room reverb wet mix in [0.0, 1.0] (0 disables)",
    )
    parser.add_argument(
        "--backing-mix",
        type=float,
        default=0.0,
        help="Backing-vocal stem blend in [0.0, 1.0] when vocals_backing.wav exists (default: 0.0)",
    )
    parser.add_argument(
        "--duck-db",
        type=float,
        default=-2.5,
        help="Instrumental vocal-pocket ducking depth in [-24.0, 0.0] dB (0 disables)",
    )
    master_group = parser.add_mutually_exclusive_group()
    master_group.add_argument(
        "--target-lufs",
        type=float,
        default=-14.0,
        help="Target integrated master loudness in LUFS (default: -14.0)",
    )
    master_group.add_argument(
        "--no-master-norm",
        action="store_true",
        help="Disable master LUFS loudness normalization",
    )
    parser.add_argument(
        "--ceiling-dbfs",
        type=float,
        default=-1.0,
        help="Lookahead peak limiter ceiling in [-12.0, -0.1] dBFS",
    )


def mix_config_from_args(args: argparse.Namespace) -> MixConfig:
    return MixConfig(
        vocal_gain_db=args.vocal_gain_db,
        reverb_mix=args.reverb_mix,
        backing_mix=args.backing_mix,
        duck_depth_db=args.duck_db,
        target_lufs=None if args.no_master_norm else args.target_lufs,
        limiter_ceiling_dbfs=args.ceiling_dbfs,
    )


def register_render_subparsers(
    sub: argparse._SubParsersAction[argparse.ArgumentParser],
    common: argparse.ArgumentParser,
) -> None:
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

    mix_p = sub.add_parser(
        "mix",
        parents=[common],
        help="Apply post-DSP polish, LUFS matching, vocal-pocket ducking, and optional video remux",
    )
    mix_p.add_argument("vocal_wav", type=Path, help="Input dry synthesized vocal WAV")
    mix_p.add_argument("-o", "--out", dest="out_wav", type=Path, required=True, help="Output mastered WAV path")
    mix_p.add_argument("--instrumental", type=Path, default=None, help="Optional instrumental stem WAV")
    mix_p.add_argument(
        "--reference-vocals",
        type=Path,
        default=None,
        help="Optional separated vocal stem WAV for LUFS loudness matching",
    )
    mix_p.add_argument(
        "--backing-vocals",
        type=Path,
        default=None,
        help="Optional backing vocal stem WAV to blend in when --backing-mix > 0",
    )
    mix_p.add_argument("--remux-video", type=Path, default=None, help="Optional source video to remux cover audio into")
    mix_p.add_argument("--video-out", type=Path, default=None, help="Output MP4 path when --remux-video is set")
    mix_p.add_argument("--audio-bitrate", default="192k", help="AAC audio bitrate for video remux (default: 192k)")
    add_mix_options(mix_p)


def handle_render_ir(args: argparse.Namespace, ui: TerminalUI) -> int:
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
        format_amount=format_sec_pair,
        format_rate=format_realtime_rate,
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

    print_render_output(
        ui,
        out_wav=args.out_wav,
        tele_path=args.tele,
        elapsed_sec=time.monotonic() - t0,
    )
    return 0


def handle_render_song(args: argparse.Namespace, ui: TerminalUI) -> int:
    ir = load_song_ir(args.song_ir)
    print_song_ir_summary(ui, ir)

    t0 = time.monotonic()
    with ui.progress(
        "Synthesizing vocals",
        total=ir.duration_sec,
        format_amount=format_sec_pair,
        format_rate=format_realtime_rate,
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

    print_render_output(
        ui,
        out_wav=args.out_wav,
        tele_path=args.tele,
        elapsed_sec=time.monotonic() - t0,
    )
    return 0


def print_mix_summary(ui: TerminalUI, res: MixResult) -> None:
    if ui.quiet:
        return
    lufs_str = f"{res.master_lufs:.1f} LUFS" if res.master_lufs is not None else "silent"
    ref_str = f"{res.reference_lufs:.1f} LUFS" if res.reference_lufs is not None else "auto"
    rows: list[tuple[str, object]] = [
        ("Output WAV", f"{res.output_path} ({format_stats_summary(res.stats)})"),
        ("Loudness", f"{lufs_str} (master {res.master_gain_applied_db:+.1f} dB, peak {format_db(res.peak_dbfs)})"),
        ("Vocal match", f"ref {ref_str}, applied {res.vocal_gain_applied_db:+.1f} dB"),
        ("Elapsed", format_duration(res.elapsed_sec)),
    ]
    ui.section("Mix Output")
    ui.kv_block(rows)


def run_mix_step(
    ui: TerminalUI,
    *,
    vocal_wav: Path,
    out_wav: Path,
    instrumental_wav: Path | None,
    reference_vocals_wav: Path | None,
    backing_vocals_wav: Path | None = None,
    config: MixConfig,
    emit_quiet: bool = True,
) -> MixResult:
    mix_bar = StageBarSpec("Mixing cover audio", total=5.0, unit="steps", format_rate=None)
    with StageProgressController(ui) as progress:
        def _on_stage(_stage: str, message: str) -> None:
            if not progress.is_active:
                progress.open_bar("mix", mix_bar)
            ui.step(message)

        res = mix_cover(
            vocal_wav,
            out_wav,
            instrumental_path=instrumental_wav,
            reference_vocal_path=reference_vocals_wav,
            backing_vocal_path=backing_vocals_wav,
            config=config,
            on_stage=_on_stage,
            on_progress=progress.update,
        )

    if ui.quiet:
        if emit_quiet:
            print(f"cover -> {sanitize_text(res.output_path)}")
        return res

    print_mix_summary(ui, res)
    return res


def print_remux_summary(
    ui: TerminalUI,
    out: Path,
    audio_bitrate: str,
    elapsed_sec: float,
) -> None:
    if ui.quiet:
        return
    size_bytes = out.stat().st_size if out.is_file() else 0
    ui.section("Video Remux")
    ui.kv_block(
        [
            ("Output MP4", f"{out} ({format_bytes(size_bytes)}, aac {audio_bitrate})"),
            ("Elapsed", format_duration(elapsed_sec)),
        ]
    )


def run_remux_step(
    ui: TerminalUI,
    *,
    source_video: Path,
    audio_wav: Path,
    video_out: Path,
    audio_bitrate: str,
    duration_sec: float | None = None,
    media_info: MediaInfo | None = None,
    emit_quiet: bool = True,
) -> Path:
    total = duration_sec if duration_sec is not None else (media_info.duration_sec if media_info is not None else None)
    if total is None:
        media_info = probe_media(source_video)
        total = media_info.duration_sec

    t0 = time.monotonic()
    with ui.progress(
        "Remuxing video",
        total=total,
        format_amount=format_sec_pair,
        format_rate=format_realtime_rate,
    ) as bar:
        out = remux_audio_into_video(
            source_video,
            audio_wav,
            video_out,
            audio_bitrate=audio_bitrate,
            media_info=media_info,
            on_progress=lambda done, tot: bar.update(done, tot),
        )
        bar.finish()

    if ui.quiet:
        if emit_quiet:
            print(f"video -> {sanitize_text(out)}")
        return out

    print_remux_summary(ui, out, audio_bitrate, time.monotonic() - t0)
    return out


def handle_mix(args: argparse.Namespace, ui: TerminalUI) -> int:
    cfg = mix_config_from_args(args)
    res = run_mix_step(
        ui,
        vocal_wav=args.vocal_wav,
        out_wav=args.out_wav,
        instrumental_wav=args.instrumental,
        reference_vocals_wav=args.reference_vocals,
        backing_vocals_wav=args.backing_vocals,
        config=cfg,
    )
    if args.remux_video is not None:
        video_out = args.video_out or res.output_path.with_suffix(".mp4")
        run_remux_step(
            ui,
            source_video=args.remux_video,
            audio_wav=res.output_path,
            video_out=video_out,
            audio_bitrate=args.audio_bitrate,
            duration_sec=res.duration_sec,
        )
    return 0
