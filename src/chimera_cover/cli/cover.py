"""Thin CLI adapter for the end-to-end `chimera-cover cover` pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

from chimera_cover.cli._common import (
    StageBarSpec,
    StageProgressController,
    format_realtime_rate,
    format_sec_pair,
    format_stats_summary,
    print_alignment_summary,
    print_media_info,
    print_render_output,
    print_song_ir_summary,
)
from chimera_cover.cli.render import (
    add_mix_options,
    mix_config_from_args,
    print_mix_summary,
    print_remux_summary,
)
from chimera_cover.cli.stages import (
    print_analysis_summary,
    print_separation_summary,
    print_transcript_summary,
)
from chimera_cover.models import (
    DEFAULT_ASR_MODEL,
    DEFAULT_DEREVERB_MODEL,
    DEFAULT_LEAD_MODEL,
    DEFAULT_VAD_MODEL,
    DEFAULT_VOCAL_MODEL,
)
from chimera_cover.pipeline import (
    CoverConfig,
    PipelineEvent,
    PrepareConfig,
    RemixConfig,
    SynthesizeConfig,
    run_cover_pipeline,
)
from chimera_cover.plan import DEFAULT_EPILARYNX, VOICE_PRESETS, PlanConfig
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
    cover_p.add_argument("--no-tele", action="store_true", help="Disable CHIMERA .tele motion telemetry export")
    cover_p.add_argument(
        "--fill-vocalizations",
        action="store_true",
        help="Auto-fill unaligned wordless melodic hooks via LPC F1/F2 vowel estimation",
    )
    cover_p.add_argument("--threads", type=int, default=2, help="CPU intra-op threads (1-4)")
    cover_p.add_argument("--no-cache", action="store_true", help="Ignore cached stage artifacts and re-run all stages")
    cover_p.add_argument(
        "--in-process",
        action="store_true",
        help="Run stages in-process instead of isolated worker subprocesses",
    )
    add_mix_options(cover_p)


class _CliPipelineObserver:
    """Translate UI-agnostic PipelineEvent notifications into TerminalUI bars and cards."""

    def __init__(self, ui: TerminalUI, cfg: CoverConfig) -> None:
        self.ui = ui
        self.cfg = cfg
        self._controller: StageProgressController | None = None
        self._direct_stage: str | None = None

    def _close(self) -> None:
        if self._controller is not None:
            self._controller.close()
            self._controller = None
        self._direct_stage = None

    def __call__(self, event: PipelineEvent) -> None:
        kind = event.kind
        stage = event.stage

        if kind == "warning":
            self.ui.warn(event.message)
            return

        if kind == "stage_cached":
            self._close()
            if not self.ui.quiet:
                self.ui.step(event.message)
            return

        if kind == "stage_start":
            self._close()
            if stage == "ingest":
                ctrl = StageProgressController(self.ui, auto_close=False)
                ctrl.open_bar(
                    "ingest",
                    StageBarSpec(
                        "Extracting audio",
                        total=event.total,
                        format_amount=format_sec_pair,
                        format_rate=format_realtime_rate,
                    ),
                )
                self._controller = ctrl
                self._direct_stage = "ingest"
            elif stage == "separate":
                dereverb_label = (
                    self.cfg.prepare.dereverb
                    if self.cfg.prepare.dereverb not in (None, "auto")
                    else DEFAULT_DEREVERB_MODEL
                )
                self._controller = StageProgressController(
                    self.ui,
                    {
                        "separate": StageBarSpec(f"Separating ({self.cfg.prepare.vocal_model})"),
                        "lead": StageBarSpec(f"Isolating lead ({DEFAULT_LEAD_MODEL})"),
                        "dereverb": StageBarSpec(f"De-reverbing ({dereverb_label})"),
                    },
                )
            elif stage == "analyze":
                self._controller = StageProgressController(
                    self.ui,
                    {"f0": StageBarSpec("Detecting pitch (SwiftF0)")},
                )
            elif stage == "transcribe":
                self._controller = StageProgressController(
                    self.ui,
                    {
                        "transcribe": StageBarSpec(
                            f"Transcribing vocals ({self.cfg.prepare.asr_model})",
                            predicate=lambda msg: not msg.startswith("No active"),
                        )
                    },
                )
            elif stage == "align":
                self._controller = StageProgressController(
                    self.ui,
                    {"score": StageBarSpec(event.message or "Scoring CTC emissions")},
                )
            elif stage == "render":
                ctrl = StageProgressController(self.ui, auto_close=False)
                ctrl.open_bar(
                    "render",
                    StageBarSpec(
                        "Synthesizing vocals",
                        total=event.total,
                        format_amount=format_sec_pair,
                        format_rate=format_realtime_rate,
                    ),
                )
                self._controller = ctrl
                self._direct_stage = "render"
            elif stage == "mix":
                ctrl = StageProgressController(self.ui, auto_close=False)
                ctrl.open_bar(
                    "mix",
                    StageBarSpec("Mixing cover audio", total=5.0, unit="steps", format_rate=None),
                )
                self._controller = ctrl
                self._direct_stage = "mix"
            elif stage == "remux":
                ctrl = StageProgressController(self.ui, auto_close=False)
                ctrl.open_bar(
                    "remux",
                    StageBarSpec(
                        "Remuxing video",
                        total=event.total,
                        format_amount=format_sec_pair,
                        format_rate=format_realtime_rate,
                    ),
                )
                self._controller = ctrl
                self._direct_stage = "remux"
            return

        if kind == "step":
            if self._direct_stage == "mix":
                self.ui.step(event.message)
            elif self._controller is not None:
                self._controller.on_stage(stage, event.message)
            return

        if kind == "progress":
            if self._controller is not None and event.done is not None and event.total is not None:
                if self._direct_stage is not None:
                    self._controller.update(event.done, event.total)
                else:
                    self._controller.on_progress(stage, event.done, event.total)
            return

        if kind == "stage_done":
            self._close()
            payload = event.payload
            if stage == "probe" and payload is not None:
                print_media_info(self.ui, payload)
            elif stage == "separate" and payload is not None:
                print_separation_summary(self.ui, payload)
            elif stage == "analyze" and isinstance(payload, tuple):
                print_analysis_summary(self.ui, payload[0], payload[1])
            elif stage == "transcribe" and isinstance(payload, tuple):
                from chimera_cover.transcribe import TranscribeResult

                print_transcript_summary(
                    self.ui,
                    TranscribeResult(
                        transcript=payload[0],
                        transcript_path=payload[1],
                        lyrics_path=payload[2],
                    ),
                )
            elif stage == "align" and isinstance(payload, tuple):
                print_alignment_summary(self.ui, payload[0], payload[1])
            elif stage == "plan" and payload is not None:
                print_song_ir_summary(self.ui, payload)
            elif stage == "render" and isinstance(payload, tuple):
                print_render_output(
                    self.ui,
                    out_wav=payload[0],
                    tele_path=payload[1],
                    elapsed_sec=float(payload[2]),
                )
            elif stage == "mix" and payload is not None:
                print_mix_summary(self.ui, payload)
            elif stage == "remux" and isinstance(payload, tuple):
                print_remux_summary(
                    self.ui,
                    out=payload[0],
                    audio_bitrate=str(payload[1]),
                    elapsed_sec=float(payload[2]),
                )


def cover_config_from_args(args: argparse.Namespace) -> CoverConfig:
    mix_cfg = mix_config_from_args(args)
    prep_cfg = PrepareConfig(
        language=args.lang,
        lyrics_path=args.lyrics,
        lead_only=bool(args.lead_only),
        dereverb=None if args.no_dereverb else "auto",
        vocal_model=args.vocal_model,
        asr_model=args.asr_model,
        align_model=args.align_model,
        vad_model=args.vad_model,
        models_dir=args.models_dir,
        overlap=0.25,
        threads=args.threads,
    )
    plan_cfg = PlanConfig(
        language=None if args.lang == "auto" else args.lang,
        voice_preset=args.voice,
        female=args.female,
        child=args.child,
        epilarynx=args.epilarynx,
        semitones=args.semitones,
        fill_vocalizations=bool(getattr(args, "fill_vocalizations", False)),
    )
    remix_cfg = RemixConfig(
        mix=mix_cfg,
        out_wav=args.out_wav,
        video_out=args.video_out,
        remux_video=not bool(args.no_video),
        audio_bitrate=args.audio_bitrate,
    )
    synth_cfg = SynthesizeConfig(
        plan=plan_cfg,
        remix=remix_cfg,
        models_dir=args.models_dir,
        tele=not bool(args.no_tele),
    )
    return CoverConfig(prepare=prep_cfg, synthesize=synth_cfg)


def handle_cover(args: argparse.Namespace, ui: TerminalUI) -> int:
    cfg = cover_config_from_args(args)
    observer = _CliPipelineObserver(ui, cfg)
    res = run_cover_pipeline(
        args.input_media,
        args.work_dir,
        config=cfg,
        isolate_stages=not bool(getattr(args, "in_process", False)),
        use_cache=not bool(getattr(args, "no_cache", False)),
        on_event=observer,
    )

    if ui.quiet:
        print(f"cover -> {sanitize_text(res.cover_wav_path)}")
        if res.remuxed_mp4_path is not None:
            print(f"video -> {sanitize_text(res.remuxed_mp4_path)}")
        return 0

    mix_res = res.synthesize.remix.mix
    lufs_str = f"{mix_res.master_lufs:.1f} LUFS" if mix_res.master_lufs is not None else "silent"
    summary_rows: list[tuple[str, object]] = [
        ("Cover WAV", f"{res.cover_wav_path} ({format_stats_summary(mix_res.stats)})"),
        ("Loudness", f"{lufs_str}, peak {format_db(mix_res.peak_dbfs)}"),
    ]
    if res.remuxed_mp4_path is not None:
        mp4_size = res.remuxed_mp4_path.stat().st_size if res.remuxed_mp4_path.is_file() else 0
        summary_rows.append(("Cover MP4", f"{res.remuxed_mp4_path} ({format_bytes(mp4_size)})"))
    if res.cached_stages:
        summary_rows.append(("Cached stages", ", ".join(res.cached_stages)))
    summary_rows.append(("Total time", format_duration(res.elapsed_sec)))

    ui.section("Cover Complete")
    ui.kv_block(summary_rows)
    return 0
