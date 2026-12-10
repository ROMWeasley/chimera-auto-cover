"""Separation, vocal analysis, alignment, transcription, and SongIR planning CLI commands."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from chimera_cover.align import AlignmentWindow, load_lyrics_file
from chimera_cover.analyze import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_FMAX_HZ,
    DEFAULT_FMIN_HZ,
    VocalAnalysis,
    analyze_vocals,
    build_vocalise_song_ir,
    hz_to_midi,
    midi_to_note_name,
)
from chimera_cover.cli._common import (
    format_stats_summary,
    print_song_ir_summary,
    run_align_step,
)
from chimera_cover.ir import save_song_ir
from chimera_cover.models import (
    DEFAULT_ASR_MODEL,
    DEFAULT_DEREVERB_MODEL,
    DEFAULT_LEAD_MODEL,
    DEFAULT_VAD_MODEL,
    DEFAULT_VOCAL_MODEL,
)
from chimera_cover.plan import (
    DEFAULT_EPILARYNX,
    DEFAULT_PHRASE_GAP_SEC,
    VOICE_PRESETS,
    PlanConfig,
    plan_song_ir_files,
)
from chimera_cover.separate import SeparationResult, resolve_dereverb_model, separate_audio
from chimera_cover.transcribe import TranscribeError, TranscribeResult, transcribe_vocals
from chimera_cover.ui import ProgressBar, TerminalUI, format_bytes, format_duration, format_hz, sanitize_text


def register_stage_subparsers(
    sub: argparse._SubParsersAction[argparse.ArgumentParser],
    common: argparse.ArgumentParser,
) -> None:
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


def run_separate_step(
    ui: TerminalUI,
    *,
    input_wav: Path,
    work_dir: Path,
    model_id: str,
    lead_only: bool,
    dereverb_req: str | None,
    models_dir: Path | None,
    overlap: float,
    threads: int,
    emit_quiet: bool = True,
) -> SeparationResult:
    lead_model_id = DEFAULT_LEAD_MODEL if lead_only else None
    effective_dereverb = resolve_dereverb_model(dereverb_req, models_dir=models_dir)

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
                label = f"Separating ({model_id})"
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
            input_wav,
            work_dir,
            model_id=model_id,
            lead_model_id=lead_model_id,
            dereverb_model_id=effective_dereverb,
            models_dir=models_dir,
            overlap=overlap,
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
        if emit_quiet:
            print(f"vocals -> {sanitize_text(res.vocals_path)}")
            print(f"instrumental -> {sanitize_text(res.instrumental_path)}")
            if res.vocals_backing_path is not None:
                print(f"vocals_backing -> {sanitize_text(res.vocals_backing_path)}")
            if res.vocals_wet_path is not None:
                print(f"vocals_wet -> {sanitize_text(res.vocals_wet_path)}")
        return res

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
        rows.append(("Input", format_stats_summary(res.input_stats)))
    if res.vocals_stats is not None:
        rows.append(("Vocals", f"{res.vocals_path} ({format_stats_summary(res.vocals_stats)})"))
    else:
        rows.append(("Vocals", str(res.vocals_path)))
    if res.instrumental_stats is not None:
        rows.append(
            ("Instrumental", f"{res.instrumental_path} ({format_stats_summary(res.instrumental_stats)})")
        )
    else:
        rows.append(("Instrumental", str(res.instrumental_path)))
    if res.vocals_backing_path is not None:
        if res.vocals_backing_stats is not None:
            rows.append(
                (
                    "Vocals (backing)",
                    f"{res.vocals_backing_path} ({format_stats_summary(res.vocals_backing_stats)})",
                )
            )
        else:
            rows.append(("Vocals (backing)", str(res.vocals_backing_path)))
    if res.vocals_wet_path is not None:
        if res.vocals_wet_stats is not None:
            rows.append(
                ("Vocals (wet)", f"{res.vocals_wet_path} ({format_stats_summary(res.vocals_wet_stats)})")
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
    return res


def handle_separate(args: argparse.Namespace, ui: TerminalUI) -> int:
    dereverb_req = None if args.no_dereverb else (args.dereverb if args.dereverb is not None else "auto")
    run_separate_step(
        ui,
        input_wav=args.input_wav,
        work_dir=args.work_dir,
        model_id=args.model,
        lead_only=bool(args.lead_only),
        dereverb_req=dereverb_req,
        models_dir=args.models_dir,
        overlap=args.overlap,
        threads=args.threads,
    )
    return 0


def run_analyze_step(
    ui: TerminalUI,
    *,
    input_wav: Path,
    work_dir: Path,
    fmin: float = DEFAULT_FMIN_HZ,
    fmax: float = DEFAULT_FMAX_HZ,
    confidence: float = DEFAULT_CONFIDENCE_THRESHOLD,
    threads: int = 2,
    vocalise_ir: Path | None = None,
    vowel: str = "ɑ",
    emit_quiet: bool = True,
) -> tuple[VocalAnalysis, Path | None]:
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
            input_wav,
            work_dir,
            fmin=fmin,
            fmax=fmax,
            confidence_threshold=confidence,
            num_threads=threads,
            on_stage=_on_stage,
            on_progress=_on_progress,
        )
        _close_bar()
    except BaseException:
        if active_bar is not None:
            active_bar.__exit__(*sys.exc_info())
        raise

    vocalise_path: Path | None = None
    if vocalise_ir is not None:
        ir = build_vocalise_song_ir(analysis, vowel=vowel)
        vocalise_path = save_song_ir(ir, vocalise_ir)

    if ui.quiet:
        if emit_quiet:
            if out_json is not None:
                print(f"analysis -> {sanitize_text(out_json)}")
            if vocalise_path is not None:
                print(f"vocalise_ir -> {sanitize_text(vocalise_path)}")
        return analysis, out_json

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
    return analysis, out_json


def handle_analyze(args: argparse.Namespace, ui: TerminalUI) -> int:
    run_analyze_step(
        ui,
        input_wav=args.input_wav,
        work_dir=args.work_dir,
        fmin=args.fmin,
        fmax=args.fmax,
        confidence=args.confidence,
        threads=args.threads,
        vocalise_ir=args.vocalise_ir,
        vowel=args.vowel,
    )
    return 0


def handle_align(args: argparse.Namespace, ui: TerminalUI) -> int:
    lyrics_text = load_lyrics_file(args.lyrics_file)
    run_align_step(
        ui,
        input_wav=args.input_wav,
        lyrics_text=lyrics_text,
        work_dir=args.work_dir,
        language=args.lang,
        model_id=args.model,
        models_dir=args.models_dir,
        threads=args.threads,
    )
    return 0


def run_transcribe_step(
    ui: TerminalUI,
    *,
    input_wav: Path,
    work_dir: Path,
    language: str,
    model_id: str,
    vad_choice: str | None,
    models_dir: Path | None,
    threads: int,
    emit_quiet: bool = True,
) -> TranscribeResult:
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
                f"Transcribing vocals ({model_id})",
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
        res = transcribe_vocals(
            input_wav,
            work_dir,
            language=language,
            model_id=model_id,
            vad_model=vad_choice,
            models_dir=models_dir,
            num_threads=threads,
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
        if emit_quiet:
            if res.transcript_path is not None:
                print(f"transcript -> {sanitize_text(res.transcript_path)} ({len(tr.segments)} segments)")
            if res.lyrics_path is not None:
                print(f"lyrics -> {sanitize_text(res.lyrics_path)}")
        return res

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
    return res


def handle_transcribe(args: argparse.Namespace, ui: TerminalUI) -> int:
    vad_choice = None if args.no_vad else (args.vad_model or "auto")
    res = run_transcribe_step(
        ui,
        input_wav=args.input_wav,
        work_dir=args.work_dir,
        language=args.lang,
        model_id=args.model,
        vad_choice=vad_choice,
        models_dir=args.models_dir,
        threads=args.threads,
    )
    tr = res.transcript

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
            run_align_step(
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
        else:
            ui.step("No transcribed lyrics to align; skipping alignment")

    return 0


def handle_plan(args: argparse.Namespace, ui: TerminalUI) -> int:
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

    print_song_ir_summary(ui, res.song_ir)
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
