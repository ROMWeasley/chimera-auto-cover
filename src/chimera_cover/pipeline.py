"""UI-agnostic pipeline orchestration with SHA-256 stage caching and subprocess isolation."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

from chimera_cover._worker import (
    CACHE_FILENAME,
    CACHE_SCHEMA_VERSION,
    DEFAULT_WORKER_TIMEOUT_SEC,
    WORKER_LRU_CACHE_CAPACITY,
    WORKER_MALLOC_ARENA_MAX,
    PipelineCancelledError,
    PipelineError,
    _build_worker_env,
    _hash_file_sha256,
    _json_sha256,
    _run_worker_stage,
    _StageCache,
    trim_process_memory,
)
from chimera_cover.align import (
    AlignmentError,
    AlignmentWindow,
    LyricsAlignment,
    align_lyrics,
    load_alignment,
    load_lyrics_file,
)
from chimera_cover.analyze import VocalAnalysis, analyze_vocals, load_vocal_analysis
from chimera_cover.ingest import (
    IngestError,
    MediaInfo,
    ingest_media,
    probe_media,
    remux_audio_into_video,
)
from chimera_cover.ir import load_song_ir, save_song_ir
from chimera_cover.mix import MixConfig, MixError, MixResult, mix_cover
from chimera_cover.models import (
    DEFAULT_ALIGN_MODELS,
    DEFAULT_ASR_MODEL,
    DEFAULT_DEREVERB_MODEL,
    DEFAULT_LEAD_MODEL,
    DEFAULT_LEXICON_MODELS,
    DEFAULT_VAD_MODEL,
    DEFAULT_VOCAL_MODEL,
    ModelError,
    get_model_spec,
    model_local_status,
)
from chimera_cover.plan import PlanConfig, PlanError, PlanResult, build_song_ir
from chimera_cover.render import RenderError, find_renderer, render_song_ir
from chimera_cover.separate import (
    DereverbResult,
    LeadIsolationResult,
    SeparationResult,
    dereverb_vocals,
    isolate_lead_vocals,
    separate_audio,
)
from chimera_cover.transcribe import (
    TranscribeError,
    Transcript,
    load_transcript,
    transcribe_vocals,
)

_SUPPORTED_COVER_LANGUAGES = frozenset({"en", "de", "auto"})
PIPELINE_STAGES = ("ingest", "separate", "analyze", "transcribe", "align", "plan", "render", "mix", "remux")
_PREPARE_STAGE_INDEX = {name: i for i, name in enumerate(PIPELINE_STAGES[:5])}

__all__ = [
    "CACHE_FILENAME",
    "CACHE_SCHEMA_VERSION",
    "CoverConfig",
    "CoverResult",
    "DEFAULT_WORKER_TIMEOUT_SEC",
    "PIPELINE_STAGES",
    "PipelineCancelledError",
    "PipelineError",
    "PipelineEvent",
    "PreflightReport",
    "PrepareConfig",
    "PrepareResult",
    "RemixConfig",
    "RemixResult",
    "StageRunResult",
    "SynthesizeConfig",
    "SynthesizeResult",
    "WORKER_LRU_CACHE_CAPACITY",
    "WORKER_MALLOC_ARENA_MAX",
    "preflight_cover",
    "preflight_prepare",
    "preflight_synthesize",
    "prepare_cover",
    "remix_cover",
    "run_cover_pipeline",
    "run_stage",
    "synthesize_cover",
    "trim_process_memory",
]

EventKind = Literal["stage_start", "stage_cached", "stage_done", "step", "progress", "warning"]


@dataclass(frozen=True, slots=True)
class PipelineEvent:
    """UI-agnostic progress and stage lifecycle notification."""

    kind: EventKind
    stage: str
    message: str = ""
    done: float | None = None
    total: float | None = None
    payload: Any = None


@dataclass(frozen=True, slots=True)
class PrepareConfig:
    """Configuration for media ingest, separation, analysis, ASR, and alignment."""

    language: str = "en"
    lyrics_path: Path | None = None
    lyrics_text: str | None = None
    lead_only: bool = False
    dereverb: str | None = "auto"
    vocal_model: str = DEFAULT_VOCAL_MODEL
    asr_model: str = DEFAULT_ASR_MODEL
    align_model: str | None = None
    vad_model: str | None = "auto"
    models_dir: Path | None = None
    overlap: float = 0.25
    threads: int = 2

    def validate(self) -> None:
        if self.language not in _SUPPORTED_COVER_LANGUAGES:
            allowed = ", ".join(sorted(_SUPPORTED_COVER_LANGUAGES))
            raise ValueError(f"language must be one of ({allowed}), got {self.language!r}")
        if self.lyrics_path is not None and self.lyrics_text is not None:
            raise PlanError("pass at most one of lyrics_path or lyrics_text")
        if (self.lyrics_path is not None or self.lyrics_text is not None) and self.language == "auto":
            raise PlanError("--lang auto cannot be used with --lyrics; pass --lang en or --lang de")
        if isinstance(self.threads, bool) or not isinstance(self.threads, int) or not (1 <= self.threads <= 4):
            raise ValueError(f"threads must be an integer in 1..4, got {self.threads!r}")
        if (
            isinstance(self.overlap, bool)
            or not isinstance(self.overlap, (int, float))
            or not math.isfinite(float(self.overlap))
            or not (0.0 <= float(self.overlap) <= 0.75)
        ):
            raise ValueError(f"overlap must be in [0.0, 0.75], got {self.overlap!r}")


@dataclass(frozen=True, slots=True)
class RemixConfig:
    """Configuration for post-DSP cover mixing and optional video remuxing."""

    mix: MixConfig = field(default_factory=MixConfig)
    out_wav: Path | None = None
    video_out: Path | None = None
    remux_video: bool = True
    audio_bitrate: str = "192k"

    def validate(self) -> None:
        self.mix.validate()
        if not isinstance(self.audio_bitrate, str) or not self.audio_bitrate.strip():
            raise ValueError(f"audio_bitrate must be a non-empty string, got {self.audio_bitrate!r}")


@dataclass(frozen=True, slots=True)
class SynthesizeConfig:
    """Configuration for SongIR planning, Chimera synthesis, and post-DSP mixing."""

    plan: PlanConfig = field(default_factory=PlanConfig)
    remix: RemixConfig = field(default_factory=RemixConfig)
    models_dir: Path | None = None
    dict_path: Path | None = None
    tele: bool = True
    float_pcm: bool = False

    def validate(self) -> None:
        self.plan.validate()
        self.remix.validate()


@dataclass(frozen=True, slots=True)
class CoverConfig:
    """Combined configuration for the full end-to-end cover pipeline."""

    prepare: PrepareConfig = field(default_factory=PrepareConfig)
    synthesize: SynthesizeConfig = field(default_factory=SynthesizeConfig)

    def validate(self) -> None:
        self.prepare.validate()
        self.synthesize.validate()


@dataclass(frozen=True, slots=True)
class PreflightReport:
    """Summary of validated models and non-fatal preflight warnings."""

    required_models: tuple[str, ...]
    warnings: tuple[str, ...] = ()
    missing_models: tuple[str, ...] = ()


@dataclass(slots=True)
class PrepareResult:
    """Outputs from media ingest, separation, analysis, ASR, and alignment."""

    work_dir: Path
    media_info: MediaInfo
    audio_wav_path: Path
    separation: SeparationResult
    analysis: VocalAnalysis
    analysis_path: Path
    transcript: Transcript | None
    transcript_path: Path | None
    lyrics_path: Path | None
    alignment: LyricsAlignment
    alignment_path: Path
    resolved_language: str
    cached_stages: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    elapsed_sec: float = 0.0


@dataclass(slots=True)
class RemixResult:
    """Outputs from post-DSP cover mixing and optional video remux."""

    work_dir: Path
    mix: MixResult
    cover_wav_path: Path
    remuxed_mp4_path: Path | None = None
    cached_stages: tuple[str, ...] = ()
    elapsed_sec: float = 0.0


@dataclass(slots=True)
class SynthesizeResult:
    """Outputs from SongIR planning, Chimera rendering, and cover remixing."""

    work_dir: Path
    plan: PlanResult
    song_ir_path: Path
    dry_wav_path: Path
    tele_path: Path | None
    remix: RemixResult
    cached_stages: tuple[str, ...] = ()
    elapsed_sec: float = 0.0


@dataclass(slots=True)
class CoverResult:
    """Combined outputs from the full end-to-end cover pipeline."""

    work_dir: Path
    prepare: PrepareResult
    synthesize: SynthesizeResult
    cover_wav_path: Path
    remuxed_mp4_path: Path | None
    cached_stages: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    elapsed_sec: float = 0.0


@dataclass(slots=True)
class StageRunResult:
    """Summary returned after running the pipeline up through a single target stage."""

    work_dir: Path
    target_stage: str
    cached_stages: tuple[str, ...] = ()
    resolved_language: str | None = None
    warnings: tuple[str, ...] = ()
    elapsed_sec: float = 0.0


class _StageStopReached(Exception):
    """Internal control-flow signal when a stage-limited run finishes its target stage."""

    def __init__(
        self,
        stage: str,
        cached_stages: list[str],
        *,
        resolved_language: str | None = None,
        warnings: tuple[str, ...] = (),
    ) -> None:
        super().__init__(stage)
        self.stage = stage
        self.cached_stages = tuple(cached_stages)
        self.resolved_language = resolved_language
        self.warnings = warnings


def _emit(
    on_event: Callable[[PipelineEvent], None] | None,
    kind: EventKind,
    stage: str,
    message: str = "",
    *,
    done: float | None = None,
    total: float | None = None,
    payload: Any = None,
) -> None:
    if on_event is not None:
        on_event(PipelineEvent(kind=kind, stage=stage, message=message, done=done, total=total, payload=payload))


def _check_cancelled(should_cancel: Callable[[], bool] | None) -> None:
    if should_cancel is not None and should_cancel():
        raise PipelineCancelledError("pipeline cancelled")


def _model_manifest_sha256(model_id: str | None) -> str | None:
    if model_id is None:
        return None
    try:
        return get_model_spec(model_id).manifest_sha256
    except ModelError:
        return model_id


def _resolve_vad_choice(vad_model: str | None) -> str | None:
    if vad_model is None or str(vad_model).strip().lower() in ("none", "off", "false"):
        return None
    return str(vad_model)


def _resolve_align_model_id(language: str, align_model: str | None) -> str:
    if align_model is not None:
        return align_model
    if language in DEFAULT_ALIGN_MODELS:
        return DEFAULT_ALIGN_MODELS[language]
    raise AlignmentError(f"unsupported alignment language: {language!r}")


def _collect_model_statuses(
    model_ids: Sequence[str],
    *,
    models_dir: Path | None,
) -> tuple[tuple[str, ...], tuple[str, ...], list[str]]:
    checked: list[str] = []
    missing_ids: list[str] = []
    missing_labels: list[str] = []
    for model_id in dict.fromkeys(model_ids):
        checked.append(model_id)
        status, _ = model_local_status(model_id, models_dir=models_dir)
        if status != "installed":
            missing_ids.append(model_id)
            missing_labels.append(f"{model_id} ({status})")
    return tuple(checked), tuple(missing_ids), missing_labels


def _check_required_models(model_ids: Sequence[str], *, models_dir: Path | None) -> tuple[str, ...]:
    checked, _missing_ids, missing_labels = _collect_model_statuses(model_ids, models_dir=models_dir)
    if missing_labels:
        cmds = " && ".join(f"chimera-cover models download {m.split(' ', 1)[0]}" for m in missing_labels)
        raise ModelError(f"required local model(s) not installed: {', '.join(missing_labels)}; run: {cmds}")
    return checked


def _validate_stage_model_id(model_id: str, expected_stage: str) -> None:
    spec = get_model_spec(model_id)
    if spec.stage != expected_stage:
        raise ModelError(f"model {model_id!r} has stage {spec.stage!r}, expected {expected_stage!r}")


def _resolve_effective_dereverb(dereverb_req: str | None, *, models_dir: Path | None) -> str | None:
    if dereverb_req is None:
        return None
    if dereverb_req != "auto":
        _validate_stage_model_id(dereverb_req, "dereverb")
        return dereverb_req
    status, dest = model_local_status(DEFAULT_DEREVERB_MODEL, models_dir=models_dir)
    if status == "installed":
        return DEFAULT_DEREVERB_MODEL
    if status == "missing":
        return None
    raise ModelError(
        f"installed de-reverb model {DEFAULT_DEREVERB_MODEL!r} at {dest} is corrupt; "
        f"run: chimera-cover models download {DEFAULT_DEREVERB_MODEL} --force"
    )


def preflight_prepare(
    config: PrepareConfig | None = None,
    *,
    check_tools: bool = True,
    stop_after: str | None = None,
    raise_on_missing: bool = True,
) -> PreflightReport:
    """Validate prepare options, required ffmpeg tools, and locally cached ML models."""
    cfg = config or PrepareConfig()
    cfg.validate()
    if stop_after is not None and stop_after not in _PREPARE_STAGE_INDEX:
        raise ValueError(f"unknown prepare stage {stop_after!r}")
    max_stage_idx = _PREPARE_STAGE_INDEX[stop_after] if stop_after is not None else 4

    required: list[str] = []
    if max_stage_idx >= 1:
        _validate_stage_model_id(cfg.vocal_model, "separate")
        required.append(cfg.vocal_model)
        if cfg.lead_only:
            _validate_stage_model_id(DEFAULT_LEAD_MODEL, "lead")
            required.append(DEFAULT_LEAD_MODEL)
        if cfg.dereverb is not None and cfg.dereverb != "auto":
            _validate_stage_model_id(cfg.dereverb, "dereverb")
            required.append(cfg.dereverb)
        elif cfg.dereverb == "auto":
            _resolve_effective_dereverb("auto", models_dir=cfg.models_dir)

    if max_stage_idx >= 3 and cfg.lyrics_path is None and cfg.lyrics_text is None:
        _validate_stage_model_id(cfg.asr_model, "transcribe")
        required.append(cfg.asr_model)
        vad_choice = _resolve_vad_choice(cfg.vad_model)
        if vad_choice is not None and vad_choice != "auto":
            _validate_stage_model_id(vad_choice, "vad")
            required.append(vad_choice)

    warnings: list[str] = []
    if max_stage_idx >= 4:
        if cfg.align_model is not None:
            _validate_stage_model_id(cfg.align_model, "align")
            required.append(cfg.align_model)
        elif cfg.language in DEFAULT_ALIGN_MODELS:
            required.append(DEFAULT_ALIGN_MODELS[cfg.language])
        else:
            # --lang auto: require at least one default aligner and warn on partial installs.
            installed = [
                aid
                for aid in DEFAULT_ALIGN_MODELS.values()
                if model_local_status(aid, models_dir=cfg.models_dir)[0] == "installed"
            ]
            missing_langs = [lc for lc, aid in DEFAULT_ALIGN_MODELS.items() if aid not in installed]
            if not installed:
                required.extend(DEFAULT_ALIGN_MODELS.values())
            else:
                required.extend(installed)
                if missing_langs:
                    cmds = " && ".join(
                        f"chimera-cover models download {DEFAULT_ALIGN_MODELS[lc]}" for lc in missing_langs
                    )
                    warnings.append(
                        f"--lang auto: aligner missing for {', '.join(missing_langs)}; "
                        f"cover will fail if Whisper detects that language ({cmds})"
                    )

    if raise_on_missing:
        checked = _check_required_models(required, models_dir=cfg.models_dir)
        missing_ids: tuple[str, ...] = ()
    else:
        checked, missing_ids, _ = _collect_model_statuses(required, models_dir=cfg.models_dir)
    if check_tools:
        for tool in ("ffprobe", "ffmpeg"):
            if not shutil.which(tool):
                raise IngestError(f"required tool not found on PATH: {tool}")
    return PreflightReport(required_models=checked, warnings=tuple(warnings), missing_models=missing_ids)


def preflight_synthesize(
    config: SynthesizeConfig | None = None,
    *,
    check_tools: bool = True,
    stop_after: str | None = None,
) -> PreflightReport:
    """Validate synthesis options and verify chimera-render and ffmpeg availability."""
    cfg = config or SynthesizeConfig()
    cfg.validate()
    if check_tools:
        if stop_after != "plan":
            try:
                find_renderer()
            except FileNotFoundError as exc:
                raise RenderError(str(exc)) from exc
        if stop_after not in ("plan", "render") and cfg.remix.remux_video and not shutil.which("ffmpeg"):
            raise IngestError("required tool not found on PATH: ffmpeg")
    return PreflightReport(required_models=())


def preflight_cover(
    config: CoverConfig | None = None,
    *,
    check_tools: bool = True,
    raise_on_missing: bool = True,
) -> PreflightReport:
    """Fail fast before heavy work by validating all config, models, and external binaries."""
    cfg = config or CoverConfig()
    cfg.validate()
    prep = preflight_prepare(cfg.prepare, check_tools=check_tools, raise_on_missing=raise_on_missing)
    synth = preflight_synthesize(cfg.synthesize, check_tools=check_tools)
    return PreflightReport(
        required_models=prep.required_models,
        warnings=prep.warnings + synth.warnings,
        missing_models=prep.missing_models,
    )


def _execute_stage_local(
    stage: str,
    payload: dict[str, Any],
    *,
    on_stage: Callable[[str, str], None] | None,
    on_progress: Callable[[str, int | float, int | float], None] | None,
) -> dict[str, Any]:
    """Execute one heavy stage in-process using module-level bindings (supports test monkeypatching)."""
    kw = dict(models_dir=payload.get("models_dir"), num_threads=int(payload.get("threads", 2)), on_stage=on_stage, on_progress=on_progress)
    if stage == "separate":
        return separate_audio(Path(payload["audio_wav"]), Path(payload["work_dir"]), model_id=str(payload["model_id"]), lead_model_id=None, dereverb_model_id=None, overlap=float(payload["overlap"]), **kw).to_dict()
    if stage == "dereverb":
        return dereverb_vocals(Path(payload["vocals_wav"]), Path(payload["work_dir"]), model_id=str(payload["model_id"]), overlap=float(payload["overlap"]), **kw).to_dict()
    if stage == "lead":
        return isolate_lead_vocals(Path(payload["vocals_wav"]), Path(payload["work_dir"]), model_id=str(payload["model_id"]), overlap=float(payload["overlap"]), **kw).to_dict()
    if stage == "analyze":
        _, out_json = analyze_vocals(Path(payload["vocals_wav"]), Path(payload["work_dir"]), num_threads=int(payload["threads"]), on_stage=on_stage, on_progress=on_progress)
        return {"analysis_path": str(out_json)}
    if stage == "transcribe":
        tr_res = transcribe_vocals(Path(payload["vocals_wav"]), Path(payload["work_dir"]), language=str(payload["language"]), model_id=str(payload["model_id"]), vad_model=payload.get("vad_choice"), **kw)
        return {"transcript_path": str(tr_res.transcript_path) if tr_res.transcript_path else None, "lyrics_path": str(tr_res.lyrics_path) if tr_res.lyrics_path else None, "detected_language": tr_res.transcript.detected_language}
    if stage == "align":
        raw_w = payload.get("windows")
        windows = [AlignmentWindow(str(w["text"]), float(w["start_sec"]), float(w["end_sec"])) for w in raw_w] if isinstance(raw_w, list) else None
        _, out_json = align_lyrics(Path(payload["vocals_wav"]), str(payload["lyrics_text"]), Path(payload["work_dir"]), language=str(payload["language"]), model_id=payload.get("model_id"), windows=windows, **kw)
        return {"alignment_path": str(out_json)}
    if stage == "mix":
        mix_prog = (lambda d, t: on_progress("mix", d, t)) if on_progress is not None else None
        return mix_cover(
            Path(payload["vocal_wav"]),
            Path(payload["out_wav"]),
            instrumental_path=Path(payload["instrumental_wav"]) if payload.get("instrumental_wav") else None,
            reference_vocal_path=Path(payload["reference_vocals_wav"]) if payload.get("reference_vocals_wav") else None,
            backing_vocal_path=Path(payload["backing_vocals_wav"]) if payload.get("backing_vocals_wav") else None,
            config=MixConfig(**dict(payload["config"])),
            on_stage=on_stage,
            on_progress=mix_prog,
        ).to_dict()
    raise PipelineError(f"unsupported worker stage: {stage!r}")


def _dispatch_stage(
    stage: str,
    payload: dict[str, Any],
    work_dir: Path,
    *,
    isolate_stages: bool,
    threads: int,
    timeout_sec: float,
    on_event: Callable[[PipelineEvent], None] | None,
    should_cancel: Callable[[], bool] | None,
) -> dict[str, Any]:
    _check_cancelled(should_cancel)
    on_stage = lambda s, msg: _emit(on_event, "step", s, msg)
    on_progress = lambda s, d, t: _emit(on_event, "progress", s, done=float(d), total=float(t))
    if isolate_stages:
        return _run_worker_stage(
            stage, payload, work_dir, threads=threads, timeout_sec=timeout_sec,
            on_stage=on_stage, on_progress=on_progress, should_cancel=should_cancel,
        )
    try:
        return _execute_stage_local(stage, payload, on_stage=on_stage, on_progress=on_progress)
    finally:
        trim_process_memory()


def _load_media_info_if_present(work_dir: Path) -> MediaInfo | None:
    info_path = work_dir / "media_info.json"
    if not info_path.is_file():
        return None
    try:
        raw = json.loads(info_path.read_text(encoding="utf-8"))
        return MediaInfo.from_dict(raw) if isinstance(raw, dict) else None
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None


def _run_separate_cached(
    cache: _StageCache,
    *,
    audio_wav: Path,
    work_dir: Path,
    cfg: PrepareConfig,
    isolate_stages: bool,
    use_cache: bool,
    stage_timeout_sec: float,
    on_event: Callable[[PipelineEvent], None] | None,
    should_cancel: Callable[[], bool] | None,
    cached_stages: list[str],
) -> SeparationResult:
    dereverb_id = _resolve_effective_dereverb(cfg.dereverb, models_dir=cfg.models_dir)
    lead_id = DEFAULT_LEAD_MODEL if cfg.lead_only else None
    sep_key = _json_sha256({
        "v": CACHE_SCHEMA_VERSION, "stage": "separate", "audio_wav": _hash_file_sha256(audio_wav),
        "vocal_model": _model_manifest_sha256(cfg.vocal_model),
        "dereverb_model": _model_manifest_sha256(dereverb_id),
        "lead_model": _model_manifest_sha256(lead_id), "overlap": round(float(cfg.overlap), 6),
    })

    if use_cache and (hit := cache.lookup("separate", sep_key)) is not None:
        sep_res = SeparationResult.from_dict(hit)
        cached_stages.append("separate")
        _emit(on_event, "stage_cached", "separate", "Using cached stem separation", payload=sep_res)
        return sep_res

    _emit(on_event, "stage_start", "separate", f"Separating ({cfg.vocal_model})")
    if dereverb_id is None:
        (work_dir / "vocals_wet.wav").unlink(missing_ok=True)
    if lead_id is None:
        (work_dir / "vocals_backing.wav").unlink(missing_ok=True)

    t0 = time.monotonic()
    models_dir_str = str(cfg.models_dir) if cfg.models_dir is not None else None
    dispatch_kw = dict(
        isolate_stages=isolate_stages, threads=cfg.threads, timeout_sec=stage_timeout_sec,
        on_event=on_event, should_cancel=should_cancel,
    )
    sep_res = SeparationResult.from_dict(
        _dispatch_stage(
            "separate",
            {"audio_wav": str(audio_wav), "work_dir": str(work_dir), "model_id": cfg.vocal_model,
             "models_dir": models_dir_str, "overlap": float(cfg.overlap), "threads": cfg.threads},
            work_dir, **dispatch_kw,
        )
    )
    if dereverb_id is not None:
        derev_res = DereverbResult.from_dict(
            _dispatch_stage(
                "dereverb",
                {"vocals_wav": str(sep_res.vocals_path), "work_dir": str(work_dir), "model_id": dereverb_id,
                 "models_dir": models_dir_str, "overlap": float(cfg.overlap), "threads": cfg.threads},
                work_dir, **dispatch_kw,
            )
        )
        sep_res.dereverb_model_id = derev_res.model_id
        sep_res.vocals_wet_path = derev_res.vocals_wet_path
        sep_res.vocals_wet_stats = derev_res.vocals_wet_stats
        sep_res.vocals_stats = derev_res.vocals_stats
        sep_res.dereverb_chunks = derev_res.chunks

    if lead_id is not None:
        lead_res = LeadIsolationResult.from_dict(
            _dispatch_stage(
                "lead",
                {"vocals_wav": str(sep_res.vocals_path), "work_dir": str(work_dir), "model_id": lead_id,
                 "models_dir": models_dir_str, "overlap": float(cfg.overlap), "threads": cfg.threads},
                work_dir, **dispatch_kw,
            )
        )
        sep_res.lead_model_id = lead_res.model_id
        sep_res.vocals_backing_path = lead_res.vocals_backing_path
        sep_res.vocals_backing_stats = lead_res.vocals_backing_stats
        sep_res.vocals_stats = lead_res.vocals_stats
        sep_res.lead_chunks = lead_res.chunks
        sep_res.lead_fallback_reason = lead_res.fallback_reason

    sep_res.elapsed_sec = time.monotonic() - t0
    out_files = [sep_res.vocals_path, sep_res.instrumental_path]
    if sep_res.vocals_wet_path is not None:
        out_files.append(sep_res.vocals_wet_path)
    if sep_res.vocals_backing_path is not None:
        out_files.append(sep_res.vocals_backing_path)
    cache.record("separate", sep_key, out_files, sep_res.to_dict())
    _emit(on_event, "stage_done", "separate", "Stem separation complete", payload=sep_res)
    return sep_res


def prepare_cover(
    input_media: str | Path,
    work_dir: str | Path,
    config: PrepareConfig | None = None,
    *,
    isolate_stages: bool = True,
    use_cache: bool = True,
    stage_timeout_sec: float = DEFAULT_WORKER_TIMEOUT_SEC,
    on_event: Callable[[PipelineEvent], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
    _skip_preflight: bool = False,
    _stop_after: str | None = None,
) -> PrepareResult:
    """Run ingest, stem separation, F0 analysis, optional ASR, and CTC alignment."""
    t_total = time.monotonic()
    cfg = config or PrepareConfig()
    report = (
        preflight_prepare(cfg, stop_after=_stop_after)
        if not _skip_preflight
        else PreflightReport(required_models=())
    )
    for warn in report.warnings:
        _emit(on_event, "warning", "preflight", warn)

    work_path = Path(work_dir)
    work_path.mkdir(parents=True, exist_ok=True)
    cache = _StageCache(work_path)
    cached_stages: list[str] = []
    lyrics_text = load_lyrics_file(cfg.lyrics_path) if cfg.lyrics_path is not None else cfg.lyrics_text
    dispatch_kw = dict(
        isolate_stages=isolate_stages, threads=cfg.threads, timeout_sec=stage_timeout_sec,
        on_event=on_event, should_cancel=should_cancel,
    )

    # 1. Probe & Ingest
    _check_cancelled(should_cancel)
    info = probe_media(input_media)
    _emit(on_event, "stage_done", "probe", "Media probed", payload=info)

    audio_wav = work_path / "audio_48k.wav"
    ingest_key = _json_sha256(
        {"v": CACHE_SCHEMA_VERSION, "stage": "ingest", "input_sha256": _hash_file_sha256(Path(info.source_path))}
    )
    if use_cache and (ingest_hit := cache.lookup("ingest", ingest_key)) is not None:
        if isinstance(ingest_hit.get("media_info"), dict):
            info = MediaInfo.from_dict(ingest_hit["media_info"])
        cached_stages.append("ingest")
        _emit(on_event, "stage_cached", "ingest", "Using cached extracted audio", payload=info)
    else:
        _emit(on_event, "stage_start", "ingest", "Extracting audio", total=info.duration_sec)
        ingest_res = ingest_media(
            input_media, work_path, media_info=info,
            on_progress=lambda d, t: _emit(on_event, "progress", "ingest", done=d, total=t),
        )
        info, audio_wav = ingest_res.info, ingest_res.audio_wav_path
        cache.record("ingest", ingest_key, [audio_wav, ingest_res.media_info_path], {"media_info": info.to_dict()})
        _emit(on_event, "stage_done", "ingest", "Audio extraction complete", payload=ingest_res)
    if _stop_after == "ingest":
        raise _StageStopReached("ingest", cached_stages, warnings=report.warnings)

    # 2. Stem Separation (+ dereverb / lead isolation in isolated workers)
    sep_res = _run_separate_cached(
        cache, audio_wav=audio_wav, work_dir=work_path, cfg=cfg,
        isolate_stages=isolate_stages, use_cache=use_cache, stage_timeout_sec=stage_timeout_sec,
        on_event=on_event, should_cancel=should_cancel, cached_stages=cached_stages,
    )
    vocals_wav = sep_res.vocals_path
    if _stop_after == "separate":
        raise _StageStopReached("separate", cached_stages, warnings=report.warnings)

    # 3. Vocal Analysis
    _check_cancelled(should_cancel)
    analysis_path = work_path / "vocal_analysis.json"
    analyze_key = _json_sha256({"v": CACHE_SCHEMA_VERSION, "stage": "analyze", "vocals_wav": _hash_file_sha256(vocals_wav)})
    if use_cache and cache.lookup("analyze", analyze_key) is not None:
        analysis = load_vocal_analysis(analysis_path)
        cached_stages.append("analyze")
        _emit(on_event, "stage_cached", "analyze", "Using cached vocal analysis", payload=(analysis, analysis_path))
    else:
        _emit(on_event, "stage_start", "analyze", "Detecting pitch (SwiftF0)")
        analyze_out = _dispatch_stage("analyze", {"vocals_wav": str(vocals_wav), "work_dir": str(work_path), "threads": cfg.threads}, work_path, **dispatch_kw)
        analysis_path = Path(analyze_out["analysis_path"])
        analysis = load_vocal_analysis(analysis_path)
        cache.record("analyze", analyze_key, [analysis_path])
        _emit(on_event, "stage_done", "analyze", "Vocal analysis complete", payload=(analysis, analysis_path))
    if _stop_after == "analyze":
        raise _StageStopReached("analyze", cached_stages, warnings=report.warnings)

    # 4. Lyrics Transcription (when no external lyrics provided)
    align_lang = cfg.language
    anchor_windows: list[AlignmentWindow] | None = None
    transcript: Transcript | None = None
    transcript_path: Path | None = None
    out_lyrics_path: Path | None = None
    models_dir_str = str(cfg.models_dir) if cfg.models_dir is not None else None

    if lyrics_text is None:
        _check_cancelled(should_cancel)
        vad_choice = _resolve_vad_choice(cfg.vad_model)
        vad_manifest = _model_manifest_sha256(DEFAULT_VAD_MODEL if vad_choice == "auto" else vad_choice) if vad_choice is not None else None
        transcript_path, out_lyrics_path = work_path / "transcript.json", work_path / "lyrics.txt"
        transcribe_key = _json_sha256({
            "v": CACHE_SCHEMA_VERSION, "stage": "transcribe", "vocals_wav": _hash_file_sha256(vocals_wav),
            "language": cfg.language, "asr_model": _model_manifest_sha256(cfg.asr_model),
            "vad_choice": vad_choice, "vad_model": vad_manifest,
        })
        if use_cache and cache.lookup("transcribe", transcribe_key) is not None:
            transcript = load_transcript(transcript_path)
            cached_stages.append("transcribe")
            _emit(on_event, "stage_cached", "transcribe", "Using cached lyrics transcript", payload=(transcript, transcript_path, out_lyrics_path))
        else:
            _emit(on_event, "stage_start", "transcribe", f"Transcribing vocals ({cfg.asr_model})")
            tr_out = _dispatch_stage(
                "transcribe",
                {"vocals_wav": str(vocals_wav), "work_dir": str(work_path), "language": cfg.language,
                 "model_id": cfg.asr_model, "vad_choice": vad_choice, "models_dir": models_dir_str, "threads": cfg.threads},
                work_path, **dispatch_kw,
            )
            transcript_path, out_lyrics_path = Path(tr_out["transcript_path"]), Path(tr_out["lyrics_path"])
            transcript = load_transcript(transcript_path)
            cache.record("transcribe", transcribe_key, [transcript_path, out_lyrics_path])
            _emit(on_event, "stage_done", "transcribe", "Transcription complete", payload=(transcript, transcript_path, out_lyrics_path))

        if cfg.language == "auto":
            if transcript.detected_language not in ("en", "de"):
                raise TranscribeError("cannot auto-align: detected language is not 'en' or 'de'; pass --lang en|de")
            align_lang = transcript.detected_language
            if cfg.align_model is None:
                _check_required_models([DEFAULT_ALIGN_MODELS[align_lang]], models_dir=cfg.models_dir)

        lyrics_text = transcript.to_lyrics_text()
        if not lyrics_text.strip():
            raise TranscribeError("Whisper returned empty lyrics; provide --lyrics manually")
        if transcript.segments:
            anchor_windows = [AlignmentWindow(s.text, s.start_sec, s.end_sec) for s in transcript.segments]
    if _stop_after == "transcribe":
        raise _StageStopReached(
            "transcribe",
            cached_stages,
            resolved_language=align_lang if align_lang != "auto" else None,
            warnings=report.warnings,
        )

    # 5. Forced CTC Alignment
    _check_cancelled(should_cancel)
    effective_align_model = _resolve_align_model_id(align_lang, cfg.align_model)
    alignment_path = work_path / "alignment.json"
    align_key = _json_sha256({
        "v": CACHE_SCHEMA_VERSION, "stage": "align", "vocals_wav": _hash_file_sha256(vocals_wav),
        "lyrics_sha256": hashlib.sha256(lyrics_text.encode("utf-8")).hexdigest(),
        "language": align_lang, "align_model": _model_manifest_sha256(effective_align_model),
        "windows": [(w.text, round(w.start_sec, 4), round(w.end_sec, 4)) for w in anchor_windows] if anchor_windows else None,
    })
    if use_cache and cache.lookup("align", align_key) is not None:
        alignment = load_alignment(alignment_path)
        cached_stages.append("align")
        _emit(on_event, "stage_cached", "align", "Using cached lyrics alignment", payload=(alignment, alignment_path))
    else:
        _emit(on_event, "stage_start", "align", f"Aligning lyrics ({effective_align_model})")
        align_out = _dispatch_stage(
            "align",
            {"vocals_wav": str(vocals_wav), "lyrics_text": lyrics_text, "work_dir": str(work_path),
             "language": align_lang, "model_id": cfg.align_model, "models_dir": models_dir_str,
             "windows": [{"text": w.text, "start_sec": w.start_sec, "end_sec": w.end_sec} for w in anchor_windows] if anchor_windows else None,
             "threads": cfg.threads},
            work_path, **dispatch_kw,
        )
        alignment_path = Path(align_out["alignment_path"])
        alignment = load_alignment(alignment_path)
        cache.record("align", align_key, [alignment_path])
        _emit(on_event, "stage_done", "align", "Alignment complete", payload=(alignment, alignment_path))

    return PrepareResult(
        work_dir=work_path, media_info=info, audio_wav_path=audio_wav, separation=sep_res,
        analysis=analysis, analysis_path=analysis_path, transcript=transcript,
        transcript_path=transcript_path, lyrics_path=out_lyrics_path, alignment=alignment,
        alignment_path=alignment_path, resolved_language=align_lang,
        cached_stages=tuple(cached_stages), warnings=report.warnings, elapsed_sec=time.monotonic() - t_total,
    )


def remix_cover(
    work_dir: str | Path,
    config: RemixConfig | None = None,
    *,
    isolate_stages: bool = True,
    use_cache: bool = True,
    stage_timeout_sec: float = DEFAULT_WORKER_TIMEOUT_SEC,
    on_event: Callable[[PipelineEvent], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
    _media_info: MediaInfo | None = None,
) -> RemixResult:
    """Run post-DSP cover mixing and optional video remuxing on an existing work_dir."""
    t_total = time.monotonic()
    cfg = config or RemixConfig()
    cfg.validate()

    work_path = Path(work_dir)
    work_path.mkdir(parents=True, exist_ok=True)
    cache = _StageCache(work_path)
    cached_stages: list[str] = []

    dry_wav = work_path / "chimera_dry.wav"
    if not dry_wav.is_file():
        raise MixError(f"missing dry synthesized vocal WAV: {dry_wav}")

    inst_wav = p if (p := work_path / "instrumental.wav").is_file() else None
    ref_vocals_wav = p if (p := work_path / "vocals.wav").is_file() else None
    backing_vocals_wav = p if (p := work_path / "vocals_backing.wav").is_file() else None
    out_wav = Path(cfg.out_wav) if cfg.out_wav is not None else work_path / "cover.wav"

    # 1. Post-DSP Mix & Mastering
    _check_cancelled(should_cancel)
    mix_key = _json_sha256({
        "v": CACHE_SCHEMA_VERSION, "stage": "mix", "dry_wav": _hash_file_sha256(dry_wav),
        "instrumental_wav": _hash_file_sha256(inst_wav) if inst_wav else None,
        "reference_vocals_wav": _hash_file_sha256(ref_vocals_wav) if ref_vocals_wav else None,
        "backing_vocals_wav": _hash_file_sha256(backing_vocals_wav) if backing_vocals_wav else None,
        "out_wav": str(out_wav.resolve()), "config": asdict(cfg.mix),
    })
    if use_cache and (mix_hit := cache.lookup("mix", mix_key)) is not None:
        mix_res = MixResult.from_dict(mix_hit)
        cached_stages.append("mix")
        _emit(on_event, "stage_cached", "mix", "Using cached cover mix", payload=mix_res)
    else:
        _emit(on_event, "stage_start", "mix", "Mixing cover audio", total=5.0)
        mix_dict = _dispatch_stage(
            "mix",
            {"vocal_wav": str(dry_wav), "out_wav": str(out_wav),
             "instrumental_wav": str(inst_wav) if inst_wav else None,
             "reference_vocals_wav": str(ref_vocals_wav) if ref_vocals_wav else None,
             "backing_vocals_wav": str(backing_vocals_wav) if backing_vocals_wav else None,
             "config": asdict(cfg.mix)},
            work_path, isolate_stages=isolate_stages, threads=1, timeout_sec=stage_timeout_sec,
            on_event=on_event, should_cancel=should_cancel,
        )
        mix_res = MixResult.from_dict(mix_dict)
        cache.record("mix", mix_key, [mix_res.output_path], mix_res.to_dict())
        _emit(on_event, "stage_done", "mix", "Mix complete", payload=mix_res)

    # 2. Optional Video Remux
    remuxed_mp4: Path | None = None
    info = _media_info if _media_info is not None else _load_media_info_if_present(work_path)
    if cfg.remux_video and ((info is not None and info.has_video) or cfg.video_out is not None):
        _check_cancelled(should_cancel)
        if info is None or not info.has_video:
            raise PlanError("--video-out requires an input file with a video stream")
        video_out = Path(cfg.video_out) if cfg.video_out is not None else mix_res.output_path.with_suffix(".mp4")
        remux_key = _json_sha256({
            "v": CACHE_SCHEMA_VERSION, "stage": "remux",
            "source_video": str(Path(info.source_path).resolve()),
            "source_sha256": _hash_file_sha256(Path(info.source_path)),
            "audio_wav": _hash_file_sha256(mix_res.output_path),
            "video_out": str(video_out.resolve()), "audio_bitrate": cfg.audio_bitrate,
        })
        if use_cache and cache.lookup("remux", remux_key) is not None:
            remuxed_mp4 = video_out
            cached_stages.append("remux")
            _emit(on_event, "stage_cached", "remux", "Using cached remuxed video", payload=(remuxed_mp4, cfg.audio_bitrate, 0.0))
        else:
            t_remux = time.monotonic()
            _emit(on_event, "stage_start", "remux", "Remuxing video", total=info.duration_sec)
            remuxed_mp4 = remux_audio_into_video(
                Path(info.source_path), mix_res.output_path, video_out,
                audio_bitrate=cfg.audio_bitrate, media_info=info,
                on_progress=lambda d, t: _emit(on_event, "progress", "remux", done=d, total=t),
            )
            cache.record("remux", remux_key, [remuxed_mp4])
            _emit(on_event, "stage_done", "remux", "Video remux complete", payload=(remuxed_mp4, cfg.audio_bitrate, time.monotonic() - t_remux))

    return RemixResult(
        work_dir=work_path, mix=mix_res, cover_wav_path=mix_res.output_path,
        remuxed_mp4_path=remuxed_mp4, cached_stages=tuple(cached_stages), elapsed_sec=time.monotonic() - t_total,
    )


def synthesize_cover(
    work_dir: str | Path,
    config: SynthesizeConfig | None = None,
    *,
    isolate_stages: bool = True,
    use_cache: bool = True,
    stage_timeout_sec: float = DEFAULT_WORKER_TIMEOUT_SEC,
    on_event: Callable[[PipelineEvent], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
    _media_info: MediaInfo | None = None,
    _skip_preflight: bool = False,
    _stop_after: str | None = None,
) -> SynthesizeResult:
    """Run SongIR planning, Chimera synthesis, and post-DSP cover mixing."""
    t_total = time.monotonic()
    cfg = config or SynthesizeConfig()
    if not _skip_preflight:
        preflight_synthesize(cfg, stop_after=_stop_after)
    else:
        cfg.validate()

    work_path = Path(work_dir)
    work_path.mkdir(parents=True, exist_ok=True)
    cache = _StageCache(work_path)
    cached_stages: list[str] = []

    analysis_path, alignment_path = work_path / "vocal_analysis.json", work_path / "alignment.json"
    if not analysis_path.is_file():
        raise PlanError(f"missing vocal analysis JSON: {analysis_path}")
    if not alignment_path.is_file():
        raise PlanError(f"missing lyrics alignment JSON: {alignment_path}")

    # 1. SongIR Planning
    _check_cancelled(should_cancel)
    song_ir_path = work_path / "song_ir.json"
    lexicon_sha: str | None = None
    if cfg.dict_path is not None and cfg.dict_path.is_file():
        lexicon_sha = _hash_file_sha256(cfg.dict_path)
    elif (en_lex_id := DEFAULT_LEXICON_MODELS.get("en")) is not None:
        status, lex_path = model_local_status(en_lex_id, models_dir=cfg.models_dir, verify_hashes=False)
        if status == "installed" and lex_path.is_file():
            lexicon_sha = _hash_file_sha256(lex_path)

    plan_key = _json_sha256({
        "v": CACHE_SCHEMA_VERSION, "stage": "plan",
        "analysis_json": _hash_file_sha256(analysis_path),
        "alignment_json": _hash_file_sha256(alignment_path),
        "config": asdict(cfg.plan), "lexicon_sha256": lexicon_sha,
    })
    if use_cache and (plan_hit := cache.lookup("plan", plan_key)) is not None:
        song_ir = load_song_ir(song_ir_path)
        plan_res = PlanResult(
            song_ir=song_ir, song_ir_path=song_ir_path,
            word_count=int(plan_hit.get("word_count", len(song_ir.words))),
            syllable_count=int(plan_hit.get("syllable_count", 0)),
            phrase_count=int(plan_hit.get("phrase_count", len(song_ir.phrases))),
            used_lexicon=bool(plan_hit.get("used_lexicon", False)), elapsed_sec=0.0,
        )
        cached_stages.append("plan")
        _emit(on_event, "stage_cached", "plan", "Using cached SongIR", payload=song_ir)
    else:
        _emit(on_event, "stage_start", "plan", "Planning SongIR")
        analysis, alignment = load_vocal_analysis(analysis_path), load_alignment(alignment_path)
        plan_res = build_song_ir(analysis, alignment, config=cfg.plan, models_dir=cfg.models_dir, dict_path=cfg.dict_path)
        song_ir_path = save_song_ir(plan_res.song_ir, song_ir_path)
        plan_res.song_ir_path = song_ir_path
        cache.record("plan", plan_key, [song_ir_path], {
            "word_count": plan_res.word_count, "syllable_count": plan_res.syllable_count,
            "phrase_count": plan_res.phrase_count, "used_lexicon": plan_res.used_lexicon,
        })
        _emit(on_event, "stage_done", "plan", "SongIR complete", payload=plan_res.song_ir)
        del analysis, alignment
        trim_process_memory()
    if _stop_after == "plan":
        raise _StageStopReached("plan", cached_stages)

    # 2. Physical Vocal-Tract Synthesis
    _check_cancelled(should_cancel)
    dry_wav = work_path / "chimera_dry.wav"
    tele_path = work_path / "chimera.tele" if cfg.tele else None
    try:
        renderer_sha = _hash_file_sha256(find_renderer())
    except FileNotFoundError:
        renderer_sha = None
    render_key = _json_sha256({
        "v": CACHE_SCHEMA_VERSION, "stage": "render", "song_ir": _hash_file_sha256(song_ir_path),
        "tele": bool(cfg.tele), "float_pcm": bool(cfg.float_pcm), "renderer_sha256": renderer_sha,
    })
    if use_cache and cache.lookup("render", render_key) is not None:
        cached_stages.append("render")
        _emit(on_event, "stage_cached", "render", "Using cached Chimera synthesis", payload=(dry_wav, tele_path, 0.0))
    else:
        t_render = time.monotonic()
        _emit(on_event, "stage_start", "render", "Synthesizing vocals", total=plan_res.song_ir.duration_sec)
        sr = plan_res.song_ir.sample_rate
        render_song_ir(
            plan_res.song_ir, dry_wav, tele_path=tele_path, float_pcm=cfg.float_pcm,
            on_progress=lambda d, t: _emit(on_event, "progress", "render", done=d / sr, total=t / sr),
        )
        render_outs = [dry_wav] + ([tele_path] if tele_path is not None else [])
        cache.record("render", render_key, render_outs)
        _emit(on_event, "stage_done", "render", "Synthesis complete", payload=(dry_wav, tele_path, time.monotonic() - t_render))
    if _stop_after == "render":
        raise _StageStopReached("render", cached_stages)

    # 3. Mix & Optional Remux
    remix_res = remix_cover(
        work_path, config=cfg.remix, isolate_stages=isolate_stages, use_cache=use_cache,
        stage_timeout_sec=stage_timeout_sec, on_event=on_event, should_cancel=should_cancel, _media_info=_media_info,
    )
    cached_stages.extend(remix_res.cached_stages)

    return SynthesizeResult(
        work_dir=work_path, plan=plan_res, song_ir_path=song_ir_path, dry_wav_path=dry_wav,
        tele_path=tele_path, remix=remix_res, cached_stages=tuple(cached_stages), elapsed_sec=time.monotonic() - t_total,
    )


def run_cover_pipeline(
    input_media: str | Path,
    work_dir: str | Path,
    config: CoverConfig | None = None,
    *,
    isolate_stages: bool = True,
    use_cache: bool = True,
    stage_timeout_sec: float = DEFAULT_WORKER_TIMEOUT_SEC,
    on_event: Callable[[PipelineEvent], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> CoverResult:
    """Execute the full audio/video-to-CHIMERA cover pipeline end to end."""
    t_total = time.monotonic()
    cfg = config or CoverConfig()
    report = preflight_cover(cfg)
    for warn in report.warnings:
        _emit(on_event, "warning", "preflight", warn)

    prep = prepare_cover(
        input_media, work_dir, config=cfg.prepare, isolate_stages=isolate_stages, use_cache=use_cache,
        stage_timeout_sec=stage_timeout_sec, on_event=on_event, should_cancel=should_cancel, _skip_preflight=True,
    )

    synth_cfg = cfg.synthesize
    if synth_cfg.plan.language is None:
        synth_cfg = replace(synth_cfg, plan=replace(synth_cfg.plan, language=prep.resolved_language))
    if synth_cfg.models_dir is None and cfg.prepare.models_dir is not None:
        synth_cfg = replace(synth_cfg, models_dir=cfg.prepare.models_dir)

    synth = synthesize_cover(
        work_dir, config=synth_cfg, isolate_stages=isolate_stages, use_cache=use_cache,
        stage_timeout_sec=stage_timeout_sec, on_event=on_event, should_cancel=should_cancel,
        _media_info=prep.media_info, _skip_preflight=True,
    )

    return CoverResult(
        work_dir=Path(work_dir), prepare=prep, synthesize=synth,
        cover_wav_path=synth.remix.cover_wav_path, remuxed_mp4_path=synth.remix.remuxed_mp4_path,
        cached_stages=prep.cached_stages + synth.cached_stages, warnings=report.warnings, elapsed_sec=time.monotonic() - t_total,
    )


def run_stage(
    input_media: str | Path | None,
    work_dir: str | Path,
    target_stage: str,
    config: CoverConfig | None = None,
    *,
    isolate_stages: bool = True,
    use_cache: bool = True,
    stage_timeout_sec: float = DEFAULT_WORKER_TIMEOUT_SEC,
    on_event: Callable[[PipelineEvent], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> StageRunResult:
    """Execute cached pipeline stages up through a single target stage."""
    if target_stage not in PIPELINE_STAGES:
        raise PipelineError(f"unknown target_stage {target_stage!r}; expected one of ({', '.join(PIPELINE_STAGES)})")

    t0 = time.monotonic()
    cfg = config or CoverConfig()
    cfg.validate()
    work_path = Path(work_dir)
    common = dict(
        isolate_stages=isolate_stages, use_cache=use_cache, stage_timeout_sec=stage_timeout_sec,
        on_event=on_event, should_cancel=should_cancel,
    )

    cached: tuple[str, ...] = ()
    resolved_lang: str | None = None
    warnings: tuple[str, ...] = ()
    try:
        if target_stage in _PREPARE_STAGE_INDEX:
            if input_media is None:
                raise PipelineError(f"stage {target_stage!r} requires input_media")
            prep = prepare_cover(input_media, work_path, config=cfg.prepare, _stop_after=target_stage, **common)
            cached, resolved_lang, warnings = prep.cached_stages, prep.resolved_language, prep.warnings
        elif target_stage in ("plan", "render"):
            synth_cfg = cfg.synthesize
            if synth_cfg.models_dir is None and cfg.prepare.models_dir is not None:
                synth_cfg = replace(synth_cfg, models_dir=cfg.prepare.models_dir)
            synth = synthesize_cover(work_path, config=synth_cfg, _stop_after=target_stage, **common)
            cached = synth.cached_stages
        else:
            remix_cfg = replace(cfg.synthesize.remix, remux_video=(target_stage == "remux"))
            cached = remix_cover(work_path, config=remix_cfg, **common).cached_stages
    except _StageStopReached as stop:
        cached, resolved_lang, warnings = stop.cached_stages, stop.resolved_language, stop.warnings

    return StageRunResult(
        work_dir=work_path,
        target_stage=target_stage,
        cached_stages=cached,
        resolved_language=resolved_lang,
        warnings=warnings,
        elapsed_sec=time.monotonic() - t0,
    )
