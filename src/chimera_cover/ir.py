"""Versioned SongIR v1 intermediate representation and RenderRequest export."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
DEFAULT_SAMPLE_RATE = 48_000
MIN_SAMPLE_RATE = 8_000
MAX_SAMPLE_RATE = 192_000
MAX_DURATION_SEC = 3_600.0
DEFAULT_FRAME_HOP = 480
DEFAULT_F0_GLIDE = 0.015


def _require_finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _require_unit(value: Any, name: str) -> float:
    out = _require_finite(value, name)
    if not (0.0 <= out <= 1.0):
        raise ValueError(f"{name} must be in [0.0, 1.0], got {out}")
    return out


def _require_nonneg(value: Any, name: str) -> float:
    out = _require_finite(value, name)
    if out < 0.0:
        raise ValueError(f"{name} must be >= 0.0, got {out}")
    return out


def _require_pos(value: Any, name: str) -> float:
    out = _require_finite(value, name)
    if out <= 0.0:
        raise ValueError(f"{name} must be > 0.0, got {out}")
    return out


def _drop_none(mapping: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in mapping.items() if v is not None}


@dataclass(slots=True)
class BodyMix:
    female: float = 0.0
    child: float = 0.0

    def validate(self, prefix: str = "voice.body") -> None:
        _require_unit(self.female, f"{prefix}.female")
        _require_unit(self.child, f"{prefix}.child")

    def to_dict(self) -> dict[str, float]:
        return {"female": float(self.female), "child": float(self.child)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BodyMix:
        return cls(
            female=float(data.get("female", 0.0)),
            child=float(data.get("child", 0.0)),
        )


@dataclass(slots=True)
class VoiceConfig:
    body: BodyMix = field(default_factory=BodyMix)
    epilarynx: float | None = None
    pressure: float = 9.0
    tension: float = 0.55
    brightness: float = 0.25
    breathiness: float = 0.15
    roughness: float = 0.1
    fry: float = 0.0
    vibrato_rate: float = 6.0
    f0_glide: float = DEFAULT_F0_GLIDE

    def validate(self) -> None:
        self.body.validate()
        if self.epilarynx is not None:
            _require_unit(self.epilarynx, "voice.epilarynx")
        _require_nonneg(self.pressure, "voice.pressure")
        _require_unit(self.tension, "voice.tension")
        _require_unit(self.brightness, "voice.brightness")
        _require_unit(self.breathiness, "voice.breathiness")
        _require_unit(self.roughness, "voice.roughness")
        _require_unit(self.fry, "voice.fry")
        _require_nonneg(self.vibrato_rate, "voice.vibrato_rate")
        _require_pos(self.f0_glide, "voice.f0_glide")

    def to_dict(self) -> dict[str, Any]:
        return {
            "body": self.body.to_dict(),
            "epilarynx": self.epilarynx,
            "pressure": self.pressure,
            "tension": self.tension,
            "brightness": self.brightness,
            "breathiness": self.breathiness,
            "roughness": self.roughness,
            "fry": self.fry,
            "vibrato_rate": self.vibrato_rate,
            "f0_glide": self.f0_glide,
        }

    def to_render_dict(self) -> dict[str, Any]:
        return _drop_none(
            {
                "body": self.body.to_dict(),
                "epilarynx": self.epilarynx,
                "pressure": self.pressure,
                "tension": self.tension,
                "brightness": self.brightness,
                "breathiness": self.breathiness,
                "roughness": self.roughness,
                "fry": self.fry,
                "vibratoRate": self.vibrato_rate,
                "f0Glide": self.f0_glide,
            }
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VoiceConfig:
        raw_body = data.get("body")
        body = BodyMix.from_dict(raw_body) if isinstance(raw_body, dict) else BodyMix()
        return cls(
            body=body,
            epilarynx=data.get("epilarynx"),
            pressure=float(data.get("pressure", 9.0)),
            tension=float(data.get("tension", 0.55)),
            brightness=float(data.get("brightness", 0.25)),
            breathiness=float(data.get("breathiness", 0.15)),
            roughness=float(data.get("roughness", 0.1)),
            fry=float(data.get("fry", 0.0)),
            vibrato_rate=float(data.get("vibrato_rate", 6.0)),
            f0_glide=float(data.get("f0_glide", DEFAULT_F0_GLIDE)),
        )


@dataclass(slots=True)
class Segment:
    ipa: str
    dur: float | None = None
    stress: int | None = None
    f0: float | None = None
    word_end: bool | None = None
    aspirated: bool | None = None
    vot: float | None = None
    short_ramp: bool | None = None
    nasalized: bool | None = None
    palatalized: bool | None = None
    breathy: bool | None = None
    glide: float | None = None
    length: float | None = None

    def validate(self, prefix: str, *, allow_empty_ipa: bool = False) -> None:
        if not isinstance(self.ipa, str):
            raise ValueError(f"{prefix}.ipa must be a string")
        if not allow_empty_ipa and not self.ipa.strip():
            raise ValueError(f"{prefix}.ipa must be non-empty")
        if self.dur is not None:
            _require_pos(self.dur, f"{prefix}.dur")
        if self.stress is not None:
            if isinstance(self.stress, bool) or not isinstance(self.stress, int) or not (0 <= self.stress <= 2):
                raise ValueError(f"{prefix}.stress must be 0, 1, or 2")
        if self.f0 is not None:
            _require_pos(self.f0, f"{prefix}.f0")
        if self.vot is not None:
            _require_nonneg(self.vot, f"{prefix}.vot")
        if self.glide is not None:
            _require_pos(self.glide, f"{prefix}.glide")
        if self.length is not None:
            _require_pos(self.length, f"{prefix}.length")

    def to_dict(self) -> dict[str, Any]:
        return _drop_none(
            {
                "ipa": self.ipa,
                "dur": self.dur,
                "stress": self.stress,
                "f0": self.f0,
                "word_end": self.word_end,
                "aspirated": self.aspirated,
                "vot": self.vot,
                "short_ramp": self.short_ramp,
                "nasalized": self.nasalized,
                "palatalized": self.palatalized,
                "breathy": self.breathy,
                "glide": self.glide,
                "length": self.length,
            }
        )

    def to_render_dict(self) -> dict[str, Any]:
        return _drop_none(
            {
                "ipa": self.ipa,
                "dur": self.dur,
                "stress": self.stress,
                "f0": self.f0,
                "wordEnd": self.word_end,
                "aspirated": self.aspirated,
                "vot": self.vot,
                "shortRamp": self.short_ramp,
                "nasalized": self.nasalized,
                "palatalized": self.palatalized,
                "breathy": self.breathy,
                "glide": self.glide,
                "length": self.length,
            }
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Segment:
        return cls(
            ipa=str(data["ipa"]),
            dur=data.get("dur"),
            stress=data.get("stress"),
            f0=data.get("f0"),
            word_end=data.get("word_end"),
            aspirated=data.get("aspirated"),
            vot=data.get("vot"),
            short_ramp=data.get("short_ramp"),
            nasalized=data.get("nasalized"),
            palatalized=data.get("palatalized"),
            breathy=data.get("breathy"),
            glide=data.get("glide"),
            length=data.get("length"),
        )


@dataclass(slots=True)
class Syllable:
    text: str
    nucleus: Segment
    onset: list[Segment] = field(default_factory=list)
    coda: list[Segment] = field(default_factory=list)
    melisma: bool | None = None
    word_end: bool = False
    phrase_end: bool = False
    nasal_lead: float | None = None
    closing: float | None = None
    voice_lag: float | None = None
    onset_share: float | None = None

    def validate(self, prefix: str) -> None:
        if not isinstance(self.text, str):
            raise ValueError(f"{prefix}.text must be a string")
        for i, seg in enumerate(self.onset):
            seg.validate(f"{prefix}.onset[{i}]")
        self.nucleus.validate(f"{prefix}.nucleus", allow_empty_ipa=self.melisma is True)
        for i, seg in enumerate(self.coda):
            seg.validate(f"{prefix}.coda[{i}]")
        if self.nasal_lead is not None:
            _require_nonneg(self.nasal_lead, f"{prefix}.nasal_lead")
        if self.closing is not None:
            _require_pos(self.closing, f"{prefix}.closing")
        if self.voice_lag is not None:
            _require_nonneg(self.voice_lag, f"{prefix}.voice_lag")
        if self.onset_share is not None:
            _require_unit(self.onset_share, f"{prefix}.onset_share")

    def to_dict(self) -> dict[str, Any]:
        return _drop_none(
            {
                "text": self.text,
                "onset": [s.to_dict() for s in self.onset],
                "nucleus": self.nucleus.to_dict(),
                "coda": [s.to_dict() for s in self.coda],
                "melisma": self.melisma,
                "word_end": self.word_end,
                "phrase_end": self.phrase_end,
                "nasal_lead": self.nasal_lead,
                "closing": self.closing,
                "voice_lag": self.voice_lag,
                "onset_share": self.onset_share,
            }
        )

    def to_render_dict(self) -> dict[str, Any]:
        return _drop_none(
            {
                "text": self.text,
                "onset": [s.to_render_dict() for s in self.onset],
                "nucleus": self.nucleus.to_render_dict(),
                "coda": [s.to_render_dict() for s in self.coda],
                "melisma": self.melisma,
                "wordEnd": self.word_end,
                "phraseEnd": self.phrase_end,
                "nasalLead": self.nasal_lead,
                "closing": self.closing,
                "voiceLag": self.voice_lag,
                "onsetShare": self.onset_share,
            }
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Syllable:
        return cls(
            text=str(data["text"]),
            onset=[Segment.from_dict(s) for s in data.get("onset", [])],
            nucleus=Segment.from_dict(data["nucleus"]),
            coda=[Segment.from_dict(s) for s in data.get("coda", [])],
            melisma=data.get("melisma"),
            word_end=bool(data.get("word_end", False)),
            phrase_end=bool(data.get("phrase_end", False)),
            nasal_lead=data.get("nasal_lead"),
            closing=data.get("closing"),
            voice_lag=data.get("voice_lag"),
            onset_share=data.get("onset_share"),
        )


@dataclass(slots=True)
class SungNote:
    midi: float
    beats: float
    syl: Syllable

    def validate(self, prefix: str) -> None:
        midi = _require_finite(self.midi, f"{prefix}.midi")
        if not (0.0 <= midi <= 127.0):
            raise ValueError(f"{prefix}.midi must be in [0, 127], got {midi}")
        _require_pos(self.beats, f"{prefix}.beats")
        self.syl.validate(f"{prefix}.syl")

    def to_dict(self) -> dict[str, Any]:
        return {"midi": self.midi, "beats": self.beats, "syl": self.syl.to_dict()}

    def to_render_dict(self) -> dict[str, Any]:
        return {"midi": self.midi, "beats": self.beats, "syl": self.syl.to_render_dict()}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SungNote:
        return cls(
            midi=float(data["midi"]),
            beats=float(data["beats"]),
            syl=Syllable.from_dict(data["syl"]),
        )


@dataclass(slots=True)
class Phrase:
    t0_sec: float
    notes: list[SungNote] = field(default_factory=list)
    vibrato_cents: float = 0.0

    def validate(self, prefix: str) -> None:
        _require_nonneg(self.t0_sec, f"{prefix}.t0_sec")
        _require_nonneg(self.vibrato_cents, f"{prefix}.vibrato_cents")
        for i, note in enumerate(self.notes):
            note.validate(f"{prefix}.notes[{i}]")

    def to_dict(self) -> dict[str, Any]:
        return {
            "t0_sec": self.t0_sec,
            "vibrato_cents": self.vibrato_cents,
            "notes": [n.to_dict() for n in self.notes],
        }

    def to_render_dict(self) -> dict[str, Any]:
        return {
            "t0Sec": self.t0_sec,
            "vibratoCents": self.vibrato_cents,
            "notes": [n.to_render_dict() for n in self.notes],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Phrase:
        return cls(
            t0_sec=float(data["t0_sec"]),
            vibrato_cents=float(data.get("vibrato_cents", 0.0)),
            notes=[SungNote.from_dict(n) for n in data.get("notes", [])],
        )


@dataclass(slots=True)
class WordSpan:
    text: str
    start_sec: float
    end_sec: float

    def validate(self, prefix: str) -> None:
        if not isinstance(self.text, str):
            raise ValueError(f"{prefix}.text must be a string")
        start = _require_nonneg(self.start_sec, f"{prefix}.start_sec")
        end = _require_nonneg(self.end_sec, f"{prefix}.end_sec")
        if end < start:
            raise ValueError(f"{prefix}.end_sec ({end}) must be >= start_sec ({start})")

    def to_dict(self) -> dict[str, Any]:
        return {"text": self.text, "start_sec": self.start_sec, "end_sec": self.end_sec}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WordSpan:
        return cls(
            text=str(data["text"]),
            start_sec=float(data["start_sec"]),
            end_sec=float(data["end_sec"]),
        )


@dataclass(slots=True)
class FrameTracks:
    hop_samples: int = DEFAULT_FRAME_HOP
    f0_hz: list[float] | None = None
    pressure_cmh2o: list[float] | None = None
    tension: list[float] | None = None
    brightness: list[float] | None = None
    breathiness: list[float] | None = None

    def validate(self) -> None:
        if isinstance(self.hop_samples, bool) or not isinstance(self.hop_samples, int) or self.hop_samples <= 0:
            raise ValueError(f"frames.hop_samples must be an int > 0, got {self.hop_samples!r}")
        for name, track in (
            ("f0_hz", self.f0_hz),
            ("pressure_cmh2o", self.pressure_cmh2o),
            ("tension", self.tension),
            ("brightness", self.brightness),
            ("breathiness", self.breathiness),
        ):
            if track is None:
                continue
            for i, val in enumerate(track):
                _require_finite(val, f"frames.{name}[{i}]")

    def to_dict(self) -> dict[str, Any]:
        return _drop_none(
            {
                "hop_samples": self.hop_samples,
                "f0_hz": self.f0_hz,
                "pressure_cmh2o": self.pressure_cmh2o,
                "tension": self.tension,
                "brightness": self.brightness,
                "breathiness": self.breathiness,
            }
        )

    def to_render_dict(self) -> dict[str, Any]:
        return _drop_none(
            {
                "hopSamples": self.hop_samples,
                "f0Hz": self.f0_hz,
                "pressureCmh2o": self.pressure_cmh2o,
                "tension": self.tension,
                "brightness": self.brightness,
                "breathiness": self.breathiness,
            }
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FrameTracks:
        return cls(
            hop_samples=int(data.get("hop_samples", DEFAULT_FRAME_HOP)),
            f0_hz=data.get("f0_hz"),
            pressure_cmh2o=data.get("pressure_cmh2o"),
            tension=data.get("tension"),
            brightness=data.get("brightness"),
            breathiness=data.get("breathiness"),
        )


@dataclass(slots=True)
class SongIR:
    duration_sec: float
    sample_rate: int = DEFAULT_SAMPLE_RATE
    schema_version: int = SCHEMA_VERSION
    language: str = "en"
    bpm: float | None = None
    downbeat_sec: float | None = None
    voice: VoiceConfig = field(default_factory=VoiceConfig)
    phrases: list[Phrase] = field(default_factory=list)
    words: list[WordSpan] = field(default_factory=list)
    frames: FrameTracks | None = None

    def validate(self) -> None:
        if isinstance(self.schema_version, bool) or self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"unsupported schema_version: {self.schema_version!r} (expected {SCHEMA_VERSION})")
        if isinstance(self.sample_rate, bool) or not isinstance(self.sample_rate, int):
            raise ValueError(f"sample_rate must be an int, got {self.sample_rate!r}")
        if not (MIN_SAMPLE_RATE <= self.sample_rate <= MAX_SAMPLE_RATE):
            raise ValueError(
                f"sample_rate must be within {MIN_SAMPLE_RATE}..{MAX_SAMPLE_RATE}, got {self.sample_rate}"
            )
        dur = _require_pos(self.duration_sec, "duration_sec")
        if dur > MAX_DURATION_SEC:
            raise ValueError(f"duration_sec must be <= {MAX_DURATION_SEC}, got {dur}")
        if not isinstance(self.language, str) or not self.language.strip():
            raise ValueError("language must be a non-empty string")
        if self.bpm is not None:
            _require_pos(self.bpm, "bpm")
        if self.downbeat_sec is not None:
            _require_nonneg(self.downbeat_sec, "downbeat_sec")

        self.voice.validate()
        for i, phrase in enumerate(self.phrases):
            phrase.validate(f"phrases[{i}]")
        for i, word in enumerate(self.words):
            word.validate(f"words[{i}]")
        if self.frames is not None:
            self.frames.validate()

    def to_dict(self) -> dict[str, Any]:
        return _drop_none(
            {
                "schema_version": self.schema_version,
                "sample_rate": self.sample_rate,
                "duration_sec": self.duration_sec,
                "language": self.language,
                "bpm": self.bpm,
                "downbeat_sec": self.downbeat_sec,
                "voice": self.voice.to_dict(),
                "phrases": [p.to_dict() for p in self.phrases],
                "words": [w.to_dict() for w in self.words],
                "frames": self.frames.to_dict() if self.frames is not None else None,
            }
        )

    def to_render_request(self) -> dict[str, Any]:
        self.validate()
        return _drop_none(
            {
                "sampleRate": self.sample_rate,
                "durationSec": self.duration_sec,
                "voice": self.voice.to_render_dict(),
                "phrases": [p.to_render_dict() for p in self.phrases],
                "frames": self.frames.to_render_dict() if self.frames is not None else None,
            }
        )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SongIR:
        raw_voice = data.get("voice")
        voice = VoiceConfig.from_dict(raw_voice) if isinstance(raw_voice, dict) else VoiceConfig()
        raw_frames = data.get("frames")
        frames = FrameTracks.from_dict(raw_frames) if isinstance(raw_frames, dict) else None
        return cls(
            schema_version=data.get("schema_version", SCHEMA_VERSION),
            sample_rate=data.get("sample_rate", DEFAULT_SAMPLE_RATE),
            duration_sec=data["duration_sec"],
            language=data.get("language", "en"),
            bpm=data.get("bpm"),
            downbeat_sec=data.get("downbeat_sec"),
            voice=voice,
            phrases=[Phrase.from_dict(p) for p in data.get("phrases", [])],
            words=[WordSpan.from_dict(w) for w in data.get("words", [])],
            frames=frames,
        )


def save_song_ir(ir: SongIR, path: str | Path) -> Path:
    ir.validate()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(ir.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def load_song_ir(path: str | Path) -> SongIR:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("SongIR JSON root must be an object")
    ir = SongIR.from_dict(data)
    ir.validate()
    return ir
