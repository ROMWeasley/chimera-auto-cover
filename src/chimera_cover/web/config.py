"""Schema-safe JSON-to-dataclass config parsing for Web Studio requests."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path
from typing import Any, TypeVar

from chimera_cover.mix import MixConfig
from chimera_cover.pipeline import CoverConfig, PrepareConfig, RemixConfig, SynthesizeConfig
from chimera_cover.plan import PlanConfig

_T = TypeVar("_T")

# Explicitly exclude host-filesystem path fields so Web UI JSON cannot inject arbitrary host paths.
_PREPARE_ALLOWED = frozenset({
    "language",
    "lyrics_text",
    "lead_only",
    "dereverb",
    "vocal_model",
    "asr_model",
    "align_model",
    "vad_model",
    "overlap",
    "threads",
})
_PLAN_ALLOWED = frozenset({
    "language",
    "voice_preset",
    "female",
    "child",
    "epilarynx",
    "semitones",
    "bpm",
    "downbeat_sec",
    "phrase_gap_sec",
    "line_break_gap_sec",
    "require_dict",
    "fill_vocalizations",
})
_MIX_ALLOWED = frozenset(f.name for f in fields(MixConfig))
_REMIX_ALLOWED = frozenset({"mix", "remux_video", "audio_bitrate"})
_SYNTH_ALLOWED = frozenset({"plan", "remix", "tele", "float_pcm"})


def _parse_dataclass(
    cls: type[_T],
    raw: Any,
    *,
    allowed: frozenset[str],
    overrides: dict[str, Any] | None = None,
) -> _T:
    if raw is None:
        data: dict[str, Any] = {}
    elif isinstance(raw, dict):
        data = dict(raw)
    else:
        raise ValueError(f"{cls.__name__} config must be a JSON object")

    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ValueError(f"unknown or disallowed {cls.__name__} field(s): {', '.join(unknown)}")

    if overrides:
        data.update(overrides)
    try:
        return cls(**data)
    except TypeError as exc:
        raise ValueError(f"invalid {cls.__name__} payload: {exc}") from exc


def parse_prepare_config(raw: Any, models_dir: Path | None = None) -> PrepareConfig:
    overrides: dict[str, Any] = {"models_dir": models_dir}
    if isinstance(raw, dict) and "lyrics_text" in raw:
        val = raw["lyrics_text"]
        if val is not None and not isinstance(val, str):
            raise ValueError("PrepareConfig.lyrics_text must be a string or null")
        overrides["lyrics_text"] = val if (isinstance(val, str) and val.strip()) else None
    cfg = _parse_dataclass(PrepareConfig, raw, allowed=_PREPARE_ALLOWED, overrides=overrides)
    cfg.validate()
    return cfg


def parse_plan_config(raw: Any) -> PlanConfig:
    cfg = _parse_dataclass(PlanConfig, raw, allowed=_PLAN_ALLOWED)
    cfg.validate()
    return cfg


def parse_mix_config(raw: Any) -> MixConfig:
    cfg = _parse_dataclass(MixConfig, raw, allowed=_MIX_ALLOWED)
    cfg.validate()
    return cfg


def parse_remix_config(raw: Any, *, force_remux: bool | None = None) -> RemixConfig:
    data = raw if isinstance(raw, dict) else ({} if raw is None else None)
    if data is None:
        raise ValueError("RemixConfig config must be a JSON object")
    overrides: dict[str, Any] = {"mix": parse_mix_config(data.get("mix"))}
    if force_remux is not None:
        overrides["remux_video"] = force_remux
    cfg = _parse_dataclass(RemixConfig, data, allowed=_REMIX_ALLOWED, overrides=overrides)
    cfg.validate()
    return cfg


def parse_synthesize_config(raw: Any, models_dir: Path | None = None) -> SynthesizeConfig:
    data = raw if isinstance(raw, dict) else ({} if raw is None else None)
    if data is None:
        raise ValueError("SynthesizeConfig config must be a JSON object")
    overrides: dict[str, Any] = {
        "plan": parse_plan_config(data.get("plan")),
        "remix": parse_remix_config(data.get("remix")),
        "models_dir": models_dir,
    }
    cfg = _parse_dataclass(SynthesizeConfig, data, allowed=_SYNTH_ALLOWED, overrides=overrides)
    cfg.validate()
    return cfg


def parse_cover_config(
    prepare_raw: Any,
    synthesize_raw: Any,
    models_dir: Path | None = None,
) -> CoverConfig:
    cfg = CoverConfig(
        prepare=parse_prepare_config(prepare_raw, models_dir),
        synthesize=parse_synthesize_config(synthesize_raw, models_dir),
    )
    cfg.validate()
    return cfg
