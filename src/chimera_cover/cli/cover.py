"""End-to-end `chimera-cover cover` pipeline orchestrator."""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

from chimera_cover.align import AlignmentWindow, load_lyrics_file
from chimera_cover.cli._common import (
    format_realtime_rate,
    format_sec_pair,
    format_stats_summary,
    print_media_info,
    print_render_output,
    print_song_ir_summary,
    run_align_step,
)
from chimera_cover.cli.render import add_mix_options, mix_config_from_args, run_mix_step, run_remux_step
from chimera_cover.cli.stages import run_analyze_step, run_separate_step, run_transcribe_step
from chimera_cover.ingest import ingest_media, probe_media
from chimera_cover.ir import save_song_ir
from chimera_cover.models import (
    DEFAULT_ALIGN_MODELS,
    DEFAULT_ASR_MODEL,
    DEFAULT_LEAD_MODEL,
    DEFAULT_VAD_MODEL,
    DEFAULT_VOCAL_MODEL,
    ModelError,
    model_local_status,
)
from chimera_cover.plan import DEFAULT_EPILARYNX, VOICE_PRESETS, PlanConfig, PlanError, build_song_ir
from chimera_cover.render import render_song_ir
from chimera_cover.transcribe import TranscribeError
from chimera_cover.ui import TerminalUI, format_bytes, format_db, format_duration, sanitize_text


def register_cover_subparser(
    sub: argparse._SubParsersAction[argparse.ArgumentParser],
    common: argparse.ArgumentParser,
) -> None:
    cover_p = sub.add_parser(
        "cover",
        parents=[common],
        help="Run the full audio/video-to-CHIMERA cover pipeline end to end",
    )
    cover_p.add_argument("input_media", type=Path, help="Input local audio or video file")
    cover_p.add_argument("-w", "--work-dir", type=Path, required=True, help="Working directory for stage artifacts")
    cover_p.add_argument("-o", "--out", dest="out_wav", type=Path, default=None, help="Output cover WAV path")
    cover_p.add_argument("--video-out", type=Path, default=None, help="Output remuxed MP4 path")
    cover_p.add_argument("--no-video", action="store_true", help="Skip video remuxing even if input has video")
    cover_p.add_argument("--audio-bitrate", default="192k", help="AAC bitrate for remuxed video (default: 192k)")
    cover_p.add_argument("--lang", default="en", choices=("en", "de", "auto"), help="Lyrics language (en, de, or auto)")
    cover_p.add_argument("--lyrics", type=Path, default=None, help="Optional UTF-8 lyrics file (skips Whisper ASR)")
    cover_p.add_argument(
        "--voice",
        choices=("auto", *VOICE_PRESETS.keys()),
        default="auto",
        help="Neutral anatomical voice preset (default: auto)",
    )
    cover_p.add_argument("--female", type=float, default=None, help="Override BodyMix female weight in [0.0, 1.0]")
    cover_p.add_argument("--child", type=float, default=None, help="Override BodyMix child weight in [0.0, 1.0]")
    cover_p.add_argument(
        "--epilarynx",
        type=float,
        default=DEFAULT_EPILARYNX,
        help=f"Epilarynx constriction in [0.0, 1.0] (default: {DEFAULT_EPILARYNX})",
    )
    cover_p.add_argument("--semitones", type=float, default=0.0, help="Pitch transposition in semitones [-24, 24]")
    cover_p.add_argument("--lead-only", action="store_true", help="Run centered lead-vocal isolation after separation")
    cover_p.add_argument("--no-dereverb", action="store_true", help="Disable automatic de-reverb")
    cover_p.add_argument("--vocal-model", default=DEFAULT_VOCAL_MODEL, help="Vocal separation model ID")
    cover_p.add_argument("--asr-model", default=DEFAULT_ASR_MODEL, help="Whisper ASR model ID when --lyrics is omitted")
    cover_p.add_argument("--align-model", default=None, help="Optional CTC forced aligner model ID")
    cover_p.add_argument(
        "--vad-model",
        default="auto",
        help=f"VAD model ID for ASR chunking ('auto' uses {DEFAULT_VAD_MODEL} if installed, 'none' disables)",
    )
    cover_p.add_argument("--models-dir", type=Path, default=None, help="Override local model cache directory")
    cover_p.add_argument("--tele", action="store_true", help="Also export CHIMERA .tele motion telemetry")
    cover_p.add_argument("--threads", type=int, default=2, help="CPU intra-op threads (1-4)")
    add_mix_options(cover_p)


def _preflight_required_models(args: argparse.Namespace) -> None:
    """Fail fast before heavy audio/ML work if required local models are missing or corrupt."""
    required: list[str] = [args.vocal_model]
    if args.lead_only:
        required.append(DEFAULT_LEAD_MODEL)
    if args.lyrics is None:
        required.append(args.asr_model)
    if args.align_model is not None:
        required.append(args.align_model)
    elif args.lang in DEFAULT_ALIGN_MODELS:
        required.append(DEFAULT_ALIGN_MODELS[args.lang])

    missing: list[str] = []
    for model_id in dict.fromkeys(required):
        status, _ = model_local_status(model_id, models_dir=args.models_dir)
        if status != "installed":
            missing.append(f"{model_id} ({status})")

    if missing:
        cmds = " && ".join(f"chimera-cover models download {m.split(' ', 1)[0]}" for m in missing)
        raise ModelError(
            f"required local model(s) not installed: {', '.join(missing)}; run: {cmds}"
        )


def handle_cover(args: argparse.Namespace, ui: TerminalUI) -> int:
    t_total = time.monotonic()
    if args.lyrics is not None and args.lang == "auto":
        raise PlanError("--lang auto cannot be used with --lyrics; pass --lang en or --lang de")

    mix_cfg = mix_config_from_args(args)
    mix_cfg.validate()
    _preflight_required_models(args)

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    out_wav = Path(args.out_wav) if args.out_wav is not None else work_dir / "cover.wav"
    lyrics_text = load_lyrics_file(args.lyrics) if args.lyrics is not None else None

    # 1. Probe & Ingest
    info = probe_media(args.input_media)
    print_media_info(ui, info)
    with ui.progress(
        "Extracting audio",
        total=info.duration_sec,
        format_amount=format_sec_pair,
        format_rate=format_realtime_rate,
    ) as bar:
        ingest_res = ingest_media(
            args.input_media,
            work_dir,
            media_info=info,
            on_progress=lambda done, total: bar.update(done, total),
        )
        bar.finish()

    # 2. Stem Separation (+ auto dereverb / optional lead isolation)
    dereverb_req = None if args.no_dereverb else "auto"
    sep_res = run_separate_step(
        ui,
        input_wav=ingest_res.audio_wav_path,
        work_dir=work_dir,
        model_id=args.vocal_model,
        lead_only=bool(args.lead_only),
        dereverb_req=dereverb_req,
        models_dir=args.models_dir,
        overlap=0.25,
        threads=args.threads,
        emit_quiet=False,
    )
    vocals_wav = sep_res.vocals_path
    instrumental_wav = sep_res.instrumental_path
    del sep_res
    gc.collect()

    # 3. Vocal Analysis
    analysis, _ = run_analyze_step(
        ui,
        input_wav=vocals_wav,
        work_dir=work_dir,
        threads=args.threads,
        emit_quiet=False,
    )

    # 4. Lyrics Transcription (if needed) & Forced Alignment
    align_lang = args.lang
    anchor_windows: list[AlignmentWindow] | None = None
    if lyrics_text is None:
        vad_choice = None if str(args.vad_model).lower() in ("none", "off", "false") else args.vad_model
        tr_res = run_transcribe_step(
            ui,
            input_wav=vocals_wav,
            work_dir=work_dir,
            language=args.lang,
            model_id=args.asr_model,
            vad_choice=vad_choice,
            models_dir=args.models_dir,
            threads=args.threads,
            emit_quiet=False,
        )
        tr = tr_res.transcript
        if args.lang == "auto":
            if tr.detected_language in ("en", "de"):
                align_lang = tr.detected_language
            else:
                raise TranscribeError(
                    "cannot auto-align: detected language is not 'en' or 'de'; pass --lang en|de"
                )
        lyrics_text = tr.to_lyrics_text()
        if not lyrics_text.strip():
            raise TranscribeError("Whisper returned empty lyrics; provide --lyrics manually")
        if tr.segments:
            anchor_windows = [AlignmentWindow(s.text, s.start_sec, s.end_sec) for s in tr.segments]
        del tr_res, tr
        gc.collect()

    alignment, _ = run_align_step(
        ui,
        input_wav=vocals_wav,
        lyrics_text=lyrics_text,
        work_dir=work_dir,
        language=align_lang,
        model_id=args.align_model,
        models_dir=args.models_dir,
        threads=args.threads,
        windows=anchor_windows,
        emit_quiet=False,
    )
    gc.collect()

    # 5. SongIR Planning
    plan_cfg = PlanConfig(
        language=align_lang,
        voice_preset=args.voice,
        female=args.female,
        child=args.child,
        epilarynx=args.epilarynx,
        semitones=args.semitones,
    )
    plan_res = build_song_ir(
        analysis,
        alignment,
        config=plan_cfg,
        models_dir=args.models_dir,
    )
    song_ir = plan_res.song_ir
    save_song_ir(song_ir, work_dir / "song_ir.json")
    print_song_ir_summary(ui, song_ir)
    del analysis, alignment, plan_res
    gc.collect()

    # 6. Physical Vocal-Tract Synthesis
    dry_wav = work_dir / "chimera_dry.wav"
    tele_path = work_dir / "chimera.tele" if args.tele else None
    t_render = time.monotonic()
    with ui.progress(
        "Synthesizing vocals",
        total=song_ir.duration_sec,
        format_amount=format_sec_pair,
        format_rate=format_realtime_rate,
    ) as bar:
        render_song_ir(
            song_ir,
            dry_wav,
            tele_path=tele_path,
            on_progress=lambda done, total: bar.update(done / song_ir.sample_rate, total / song_ir.sample_rate),
        )
        bar.finish()
    print_render_output(
        ui,
        out_wav=dry_wav,
        tele_path=tele_path,
        elapsed_sec=time.monotonic() - t_render,
    )
    del song_ir
    gc.collect()

    # 7. Post-DSP Mixing & Mastering
    mix_res = run_mix_step(
        ui,
        vocal_wav=dry_wav,
        out_wav=out_wav,
        instrumental_wav=instrumental_wav,
        reference_vocals_wav=vocals_wav,
        config=mix_cfg,
        emit_quiet=False,
    )

    # 8. Optional Video Remux
    remuxed_mp4: Path | None = None
    should_remux = not args.no_video and (info.has_video or args.video_out is not None)
    if should_remux:
        if not info.has_video:
            raise PlanError("--video-out requires an input file with a video stream")
        video_out = args.video_out or out_wav.with_suffix(".mp4")
        remuxed_mp4 = run_remux_step(
            ui,
            source_video=Path(info.source_path),
            audio_wav=mix_res.output_path,
            video_out=video_out,
            audio_bitrate=args.audio_bitrate,
            duration_sec=info.duration_sec,
            media_info=info,
            emit_quiet=False,
        )

    total_elapsed = time.monotonic() - t_total
    if ui.quiet:
        print(f"cover -> {sanitize_text(mix_res.output_path)}")
        if remuxed_mp4 is not None:
            print(f"video -> {sanitize_text(remuxed_mp4)}")
        return 0

    lufs_str = f"{mix_res.master_lufs:.1f} LUFS" if mix_res.master_lufs is not None else "silent"
    summary_rows: list[tuple[str, object]] = [
        ("Cover WAV", f"{mix_res.output_path} ({format_stats_summary(mix_res.stats)})"),
        ("Loudness", f"{lufs_str}, peak {format_db(mix_res.peak_dbfs)}"),
    ]
    if remuxed_mp4 is not None:
        mp4_size = remuxed_mp4.stat().st_size if remuxed_mp4.is_file() else 0
        summary_rows.append(("Cover MP4", f"{remuxed_mp4} ({format_bytes(mp4_size)})"))
    summary_rows.append(("Total time", format_duration(total_elapsed)))

    ui.section("Cover Complete")
    ui.kv_block(summary_rows)
    return 0
