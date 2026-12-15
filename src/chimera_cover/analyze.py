"""Offline continuous F0 detection, breath/expression tracking, and note analysis."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import scipy.linalg
import scipy.signal
from swift_f0 import (
    FMAX as SWIFT_F0_MAX,
    FMIN as SWIFT_F0_MIN,
    FRAME_PERIOD as SWIFT_F0_FRAME_PERIOD,
    SAMPLE_RATE as SWIFT_F0_SR,
    PitchResult,
    SwiftF0,
    concat as concat_pitch_results,
    segment_notes,
)

from chimera_cover._audio import (
    inspect_wav_file,
    read_wav_mono,
    resample_mono as _resample_mono,
)
from chimera_cover.ir import (
    DEFAULT_FRAME_HOP,
    DEFAULT_SAMPLE_RATE,
    MAX_DURATION_SEC,
    MAX_SAMPLE_RATE,
    MIN_SAMPLE_RATE,
    BodyMix,
    FrameTracks,
    Phrase,
    Segment,
    SongIR,
    SungNote,
    Syllable,
    VoiceConfig,
    WordSpan,
    _require_finite,
    _require_pos,
    _require_unit,
)

from chimera_cover.pitch import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_FMAX_HZ,
    DEFAULT_FMIN_HZ,
    LPC_MAX_BW_HZ,
    LPC_PRE_EMPHASIS,
    LPC_SAMPLE_RATE_HZ,
    LPC_WINDOW_SEC,
    MICRO_GAP_MAX_SEC,
    clean_raw_f0_track,
    compute_frame_rms_dbfs,
    estimate_body_mix,
    estimate_noise_gate_dbfs,
    estimate_vibrato,
    estimate_vocal_formants,
    hz_to_midi,
    median_filter_voiced_f0,
    midi_to_note_name,
    repair_octave_glitches,
    resample_f0_to_grid,
)

ANALYSIS_SCHEMA_VERSION = 1
STREAM_CHUNK_SEC = 10.0

ACTIVE_PRESSURE_MIN_CMH2O = 5.2
ACTIVE_PRESSURE_SPAN_CMH2O = 5.0
PRESSURE_CURVE_GAMMA = 1.2
PRESSURE_CLIP_MAX_CMH2O = 10.5
ABS_RMS_LO_DBFS = -46.0
ABS_RMS_HI_DBFS = -6.0
DYNAMIC_MIN_SPAN_DB = 6.0
PRESSURE_ABS_WEIGHT = 0.35
PRESSURE_REL_WEIGHT = 0.65
ENV_ATTACK_TAU_SEC = 0.020
ENV_RELEASE_TAU_SEC = 0.070
DEFAULT_TENSION = 0.55
DEFAULT_BRIGHTNESS = 0.25
DEFAULT_BREATHINESS = 0.15

# Order-10 LPC at 10 kHz avoids F1 harmonic splitting across higher singing pitches.
LPC_F1_F2_ORDER = 10
LPC_F1_F2_HOP_SAMPLES = 100
LPC_F1_F2_MIN_VALID_FRAMES = 2
LPC_F1_F2_MERGE_SEP_HZ = 150.0
LPC_F1_MIN_HZ = 230.0
LPC_F1_MAX_HZ = 1_150.0
LPC_F2_MIN_HZ = 600.0
LPC_F2_MAX_HZ = 3_100.0
LPC_F1_F2_MIN_SEP_HZ = 220.0
LPC_F1_F2_POLE_MAX_HZ = 3_400.0
DEFAULT_VOCALIZATION_VOWEL_IPA = "ɑ"

# Calibrated (F1, F2) Hz anchors (male, female, child) from CHIMERA `vowel_data.rs`.
VOCALIZATION_MONOPHTHONG_REFS: dict[
    str, tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
] = {
    "i": ((342.0, 2322.0), (437.0, 2761.0), (452.0, 3081.0)),
    "e": ((476.0, 2089.0), (536.0, 2530.0), (564.0, 2656.0)),
    "ɛ": ((580.0, 1799.0), (731.0, 2058.0), (749.0, 2267.0)),
    "a": ((780.0, 1450.0), (912.6, 1740.0), (1014.0, 1928.5)),
    "ɑ": ((768.0, 1333.0), (936.0, 1551.0), (1002.0, 1688.0)),
    "ɔ": ((652.0, 997.0), (781.0, 1136.0), (803.0, 1210.0)),
    "o": ((497.0, 910.0), (555.0, 1035.0), (597.0, 1137.0)),
    "u̝": ((345.0, 749.0), (385.0, 860.0), (448.5, 996.2)),
}


class AnalysisError(RuntimeError):
    """Raised when vocal analysis input validation, F0 detection, or I/O fails."""


@dataclass(frozen=True, slots=True)
class DetectedNote:
    """Time-aligned musical note segmented from the continuous F0 contour."""

    start_sec: float
    end_sec: float
    pitch_hz: float
    midi: float

    def validate(self, prefix: str = "notes") -> None:
        start = _require_finite(self.start_sec, f"{prefix}.start_sec")
        end = _require_finite(self.end_sec, f"{prefix}.end_sec")
        if start < 0.0 or end <= start:
            raise ValueError(f"{prefix} must satisfy 0 <= start_sec < end_sec, got {start}..{end}")
        _require_pos(self.pitch_hz, f"{prefix}.pitch_hz")
        midi = _require_finite(self.midi, f"{prefix}.midi")
        if not (0.0 <= midi <= 127.0):
            raise ValueError(f"{prefix}.midi must be in [0, 127], got {midi}")

    def to_dict(self) -> dict[str, float]:
        return {
            "start_sec": round(float(self.start_sec), 4),
            "end_sec": round(float(self.end_sec), 4),
            "pitch_hz": round(float(self.pitch_hz), 2),
            "midi": round(float(self.midi), 3),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DetectedNote:
        return cls(
            start_sec=float(data["start_sec"]),
            end_sec=float(data["end_sec"]),
            pitch_hz=float(data["pitch_hz"]),
            midi=float(data["midi"]),
        )


def _round_track(values: list[float] | None, decimals: int) -> list[float] | None:
    if values is None:
        return None
    return [round(float(v), decimals) for v in values]


@dataclass(slots=True)
class VocalAnalysis:
    """Versioned vocal pitch, expression, and note analysis artifact."""

    source_path: str
    duration_sec: float
    sample_rate: int = DEFAULT_SAMPLE_RATE
    hop_samples: int = DEFAULT_FRAME_HOP
    schema_version: int = ANALYSIS_SCHEMA_VERSION
    voiced_ratio: float = 0.0
    f0_min_hz: float | None = None
    f0_max_hz: float | None = None
    f0_median_hz: float | None = None
    f0_p10_hz: float | None = None
    f0_p90_hz: float | None = None
    vibrato_rate_hz: float | None = None
    vibrato_depth_cents: float | None = None
    formant_f3_hz: float | None = None
    formant_f4_hz: float | None = None
    suggested_body: BodyMix = field(default_factory=BodyMix)
    notes: list[DetectedNote] = field(default_factory=list)
    frames: FrameTracks = field(default_factory=FrameTracks)
    voicing_confidence: list[float] = field(default_factory=list)
    rms_dbfs: list[float] = field(default_factory=list)
    elapsed_sec: float | None = None

    def validate(self) -> None:
        if isinstance(self.schema_version, bool) or self.schema_version != ANALYSIS_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported analysis schema_version: {self.schema_version!r} (expected {ANALYSIS_SCHEMA_VERSION})"
            )
        if not isinstance(self.source_path, str) or not self.source_path:
            raise ValueError("source_path must be a non-empty string")
        if isinstance(self.sample_rate, bool) or not isinstance(self.sample_rate, int):
            raise ValueError(f"sample_rate must be an int, got {self.sample_rate!r}")
        if not (MIN_SAMPLE_RATE <= self.sample_rate <= MAX_SAMPLE_RATE):
            raise ValueError(f"sample_rate out of bounds: {self.sample_rate}")
        dur = _require_pos(self.duration_sec, "duration_sec")
        if dur > MAX_DURATION_SEC:
            raise ValueError(f"duration_sec exceeds {MAX_DURATION_SEC}: {dur}")
        if isinstance(self.hop_samples, bool) or not isinstance(self.hop_samples, int) or self.hop_samples <= 0:
            raise ValueError(f"hop_samples must be an int > 0, got {self.hop_samples!r}")
        _require_unit(self.voiced_ratio, "voiced_ratio")

        for name, val in (
            ("f0_min_hz", self.f0_min_hz),
            ("f0_max_hz", self.f0_max_hz),
            ("f0_median_hz", self.f0_median_hz),
            ("f0_p10_hz", self.f0_p10_hz),
            ("f0_p90_hz", self.f0_p90_hz),
            ("vibrato_rate_hz", self.vibrato_rate_hz),
            ("vibrato_depth_cents", self.vibrato_depth_cents),
            ("formant_f3_hz", self.formant_f3_hz),
            ("formant_f4_hz", self.formant_f4_hz),
        ):
            if val is not None:
                _require_pos(val, name)

        self.suggested_body.validate("suggested_body")
        for i, note in enumerate(self.notes):
            note.validate(f"notes[{i}]")
        self.frames.validate()

        for i, val in enumerate(self.voicing_confidence):
            _require_unit(val, f"voicing_confidence[{i}]")
        for i, val in enumerate(self.rms_dbfs):
            _require_finite(val, f"rms_dbfs[{i}]")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        frames_dict = {
            "hop_samples": self.frames.hop_samples,
            "f0_hz": _round_track(self.frames.f0_hz, 2),
            "pressure_cmh2o": _round_track(self.frames.pressure_cmh2o, 2),
            "tension": _round_track(self.frames.tension, 3),
            "brightness": _round_track(self.frames.brightness, 3),
            "breathiness": _round_track(self.frames.breathiness, 3),
        }
        out: dict[str, Any] = {
            "schema_version": self.schema_version,
            "source_path": self.source_path,
            "sample_rate": self.sample_rate,
            "duration_sec": round(float(self.duration_sec), 4),
            "hop_samples": self.hop_samples,
            "voiced_ratio": round(float(self.voiced_ratio), 4),
            "f0_min_hz": round(self.f0_min_hz, 2) if self.f0_min_hz is not None else None,
            "f0_max_hz": round(self.f0_max_hz, 2) if self.f0_max_hz is not None else None,
            "f0_median_hz": round(self.f0_median_hz, 2) if self.f0_median_hz is not None else None,
            "f0_p10_hz": round(self.f0_p10_hz, 2) if self.f0_p10_hz is not None else None,
            "f0_p90_hz": round(self.f0_p90_hz, 2) if self.f0_p90_hz is not None else None,
            "vibrato_rate_hz": round(self.vibrato_rate_hz, 2) if self.vibrato_rate_hz is not None else None,
            "vibrato_depth_cents": (
                round(self.vibrato_depth_cents, 1) if self.vibrato_depth_cents is not None else None
            ),
            "formant_f3_hz": round(self.formant_f3_hz, 1) if self.formant_f3_hz is not None else None,
            "formant_f4_hz": round(self.formant_f4_hz, 1) if self.formant_f4_hz is not None else None,
            "suggested_body": self.suggested_body.to_dict(),
            "notes": [n.to_dict() for n in self.notes],
            "frames": {k: v for k, v in frames_dict.items() if v is not None},
            "voicing_confidence": _round_track(self.voicing_confidence, 3) or [],
            "rms_dbfs": _round_track(self.rms_dbfs, 2) or [],
        }
        return {k: v for k, v in out.items() if v is not None}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> VocalAnalysis:
        raw_body = data.get("suggested_body")
        suggested_body = BodyMix.from_dict(raw_body) if isinstance(raw_body, dict) else BodyMix()
        raw_frames = data.get("frames")
        frames = FrameTracks.from_dict(raw_frames) if isinstance(raw_frames, dict) else FrameTracks()
        return cls(
            schema_version=int(data.get("schema_version", ANALYSIS_SCHEMA_VERSION)),
            source_path=str(data["source_path"]),
            sample_rate=int(data.get("sample_rate", DEFAULT_SAMPLE_RATE)),
            duration_sec=float(data["duration_sec"]),
            hop_samples=int(data.get("hop_samples", DEFAULT_FRAME_HOP)),
            voiced_ratio=float(data.get("voiced_ratio", 0.0)),
            f0_min_hz=data.get("f0_min_hz"),
            f0_max_hz=data.get("f0_max_hz"),
            f0_median_hz=data.get("f0_median_hz"),
            f0_p10_hz=data.get("f0_p10_hz"),
            f0_p90_hz=data.get("f0_p90_hz"),
            vibrato_rate_hz=data.get("vibrato_rate_hz"),
            vibrato_depth_cents=data.get("vibrato_depth_cents"),
            formant_f3_hz=data.get("formant_f3_hz"),
            formant_f4_hz=data.get("formant_f4_hz"),
            suggested_body=suggested_body,
            notes=[DetectedNote.from_dict(n) for n in data.get("notes", [])],
            frames=frames,
            voicing_confidence=[float(x) for x in data.get("voicing_confidence", [])],
            rms_dbfs=[float(x) for x in data.get("rms_dbfs", [])],
        )


def save_vocal_analysis(analysis: VocalAnalysis, path: str | Path) -> Path:
    """Validate and write a VocalAnalysis JSON file."""
    payload = analysis.to_dict()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def load_vocal_analysis(path: str | Path) -> VocalAnalysis:
    """Load and validate a VocalAnalysis JSON file."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("VocalAnalysis JSON root must be an object")
    analysis = VocalAnalysis.from_dict(data)
    analysis.validate()
    return analysis


def resample_mono(mono: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Polyphase-resample 1-D float32 audio between sample rates."""
    return _resample_mono(mono, src_sr, dst_sr, error_cls=AnalysisError)


def detect_f0_streamed(
    mono_16k: np.ndarray,
    *,
    fmin: float = DEFAULT_FMIN_HZ,
    fmax: float = DEFAULT_FMAX_HZ,
    num_threads: int = 2,
    on_progress: Callable[[int, int], None] | None = None,
) -> PitchResult:
    """Run SwiftF0 in bounded 10 s streaming chunks on 16 kHz mono audio."""
    if mono_16k.ndim != 1 or mono_16k.size == 0:
        raise AnalysisError(f"expected non-empty 1-D 16 kHz audio, got shape {mono_16k.shape}")
    if isinstance(num_threads, bool) or not isinstance(num_threads, int) or not (1 <= num_threads <= 4):
        raise ValueError(f"num_threads must be an integer in 1..4, got {num_threads!r}")

    chunk_samples = max(256, int(round(STREAM_CHUNK_SEC * SWIFT_F0_SR)))
    total_chunks = max(1, (mono_16k.size + chunk_samples - 1) // chunk_samples)

    detector = SwiftF0(threads=num_threads, spin=False)
    try:
        stream = detector.stream(fmin=fmin, fmax=fmax)
        parts: list[PitchResult] = []
        if on_progress is not None:
            on_progress(0, total_chunks)

        for idx in range(total_chunks):
            start = idx * chunk_samples
            end = min(mono_16k.size, start + chunk_samples)
            part = stream.push(mono_16k[start:end], SWIFT_F0_SR)
            if len(part.timestamps) > 0:
                parts.append(part)
            if on_progress is not None:
                on_progress(idx + 1, total_chunks)

        tail = stream.flush()
        if len(tail.timestamps) > 0:
            parts.append(tail)
    finally:
        del detector

    if not parts:
        return PitchResult(
            timestamps=np.zeros(0, dtype=np.float64),
            pitch_hz=np.zeros(0, dtype=np.float64),
            confidence=np.zeros(0, dtype=np.float64),
            loudness_db=np.zeros(0, dtype=np.float64),
        )
    if len(parts) == 1:
        return parts[0]
    return concat_pitch_results(parts)


def _asymmetric_smooth(values: np.ndarray, hop_sec: float, attack_tau: float, release_tau: float) -> np.ndarray:
    out = np.empty_like(values, dtype=np.float64)
    if values.size == 0:
        return out
    alpha_atk = 1.0 - math.exp(-hop_sec / max(attack_tau, 1e-4))
    alpha_rel = 1.0 - math.exp(-hop_sec / max(release_tau, 1e-4))
    cur = float(values[0])
    out[0] = cur
    for i in range(1, values.size):
        target = float(values[i])
        alpha = alpha_atk if target >= cur else alpha_rel
        cur += alpha * (target - cur)
        out[i] = cur
    return out


def extract_acoustic_controls(
    mono: np.ndarray,
    sample_rate: int,
    t_grid: np.ndarray,
    f0_grid: np.ndarray,
    voiced_grid: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute CHIMERA-calibrated 100 Hz RMS, pressure, tension, brightness, and breathiness."""
    n_grid = len(t_grid)
    if n_grid == 0:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty, empty, empty, empty

    hop_sec = float(t_grid[1] - t_grid[0]) if n_grid > 1 else 0.01
    n_fft = 1 << max(8, int(round(math.log2(max(256, round(0.025 * sample_rate))))))
    half = n_fft // 2

    padded = np.pad(mono.astype(np.float32, copy=False), (half, half), mode="constant")
    centers = np.clip(np.rint(t_grid * sample_rate).astype(np.int64), 0, max(0, mono.size - 1))
    win = scipy.signal.windows.hann(n_fft, sym=False).astype(np.float32)
    win_rms_norm = float(np.sqrt(np.mean(win.astype(np.float64) ** 2)))
    win_offsets = np.arange(n_fft, dtype=np.int64)

    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    lo_mask = (freqs >= 100.0) & (freqs <= 1_200.0)
    hi_bright_mask = (freqs >= 2_000.0) & (freqs <= 6_000.0)
    hi_flat_mask = (freqs >= 2_500.0) & (freqs <= 7_000.0)

    rms_lin = np.zeros(n_grid, dtype=np.float64)
    bright_raw = np.full(n_grid, 0.25, dtype=np.float64)
    flat_raw = np.zeros(n_grid, dtype=np.float64)

    batch_size = 512
    for start in range(0, n_grid, batch_size):
        end = min(n_grid, start + batch_size)
        idx = centers[start:end, None] + win_offsets[None, :]
        segs = padded[idx] * win[None, :]
        rms_lin[start:end] = np.sqrt(np.mean(segs.astype(np.float64) ** 2, axis=1)) / max(win_rms_norm, 1e-8)

        power = np.abs(np.fft.rfft(segs, axis=1)).astype(np.float64) ** 2
        total_p = np.mean(power, axis=1)

        if np.any(lo_mask) and np.any(hi_bright_mask):
            lo_e = np.sum(power[:, lo_mask], axis=1)
            hi_e = np.sum(power[:, hi_bright_mask], axis=1)
            ratio = np.clip(hi_e / (lo_e + hi_e + 1e-12), 0.0, 1.0)
            bright_raw[start:end] = 0.15 + 0.40 * np.power(ratio, 0.35)

        if np.any(hi_flat_mask):
            hi_p = power[:, hi_flat_mask]
            arith = np.mean(hi_p, axis=1)
            geo = np.exp(np.mean(np.log(np.maximum(hi_p, 1e-18)), axis=1))
            wiener = np.clip(geo / np.maximum(arith, 1e-18), 0.0, 1.0)
            has_hi = arith > (1e-10 * np.maximum(total_p, 1e-18))
            flat_raw[start:end] = np.where(has_hi, wiener, 0.0)

    rms_dbfs = np.maximum(-120.0, 20.0 * np.log10(np.maximum(rms_lin, 1e-6)))
    gate_dbfs = estimate_noise_gate_dbfs(rms_dbfs)
    unvoiced_active_dbfs = max(gate_dbfs + 10.0, -42.0)
    active = (rms_dbfs > gate_dbfs) & (voiced_grid | (rms_dbfs > unvoiced_active_dbfs))

    if not np.any(active):
        pressure_cmh2o = np.zeros(n_grid, dtype=np.float64)
        tension = np.full(n_grid, DEFAULT_TENSION, dtype=np.float64)
        brightness = np.full(n_grid, DEFAULT_BRIGHTNESS, dtype=np.float64)
        breathiness = np.full(n_grid, DEFAULT_BREATHINESS, dtype=np.float64)
        return rms_dbfs, pressure_cmh2o, tension, brightness, breathiness

    # Calibrate active pressure around CHIMERA's ~7.2 cmH2O vocal-fold sweet spot without
    # slamming the internal -2.5 dBFS limiter while keeping soft/loud dynamic expression.
    abs_norm = np.clip((rms_dbfs - ABS_RMS_LO_DBFS) / (ABS_RMS_HI_DBFS - ABS_RMS_LO_DBFS), 0.0, 1.0)
    db_lo = float(np.percentile(rms_dbfs[active], 10))
    db_hi = float(np.percentile(rms_dbfs[active], 95))
    if (db_hi - db_lo) >= DYNAMIC_MIN_SPAN_DB:
        rel_norm = np.clip((rms_dbfs - db_lo) / max(db_hi - db_lo, DYNAMIC_MIN_SPAN_DB), 0.0, 1.0)
        env_raw = PRESSURE_ABS_WEIGHT * abs_norm + PRESSURE_REL_WEIGHT * rel_norm
    else:
        env_raw = abs_norm

    env_smooth = _asymmetric_smooth(env_raw, hop_sec, attack_tau=ENV_ATTACK_TAU_SEC, release_tau=ENV_RELEASE_TAU_SEC)
    # Apply single-pass envelope smoothing to gated pressure so fast 20–40 ms word bursts retain full drive.
    pressure_curve = ACTIVE_PRESSURE_MIN_CMH2O + ACTIVE_PRESSURE_SPAN_CMH2O * np.power(
        np.clip(env_raw, 0.0, 1.0),
        PRESSURE_CURVE_GAMMA,
    )
    pressure_target = np.where(rms_dbfs > gate_dbfs, pressure_curve, 0.0)
    pressure_cmh2o = np.clip(
        _asymmetric_smooth(pressure_target, hop_sec, attack_tau=ENV_ATTACK_TAU_SEC, release_tau=ENV_RELEASE_TAU_SEC),
        0.0,
        PRESSURE_CLIP_MAX_CMH2O,
    )

    # Pitch height normalized on voiced frames for vocal tension modulation.
    pitch_norm = np.full(n_grid, 0.5, dtype=np.float64)
    if np.any(voiced_grid):
        log_v = np.log2(f0_grid[voiced_grid])
        p10 = float(np.percentile(log_v, 10))
        p90 = float(np.percentile(log_v, 90))
        if (p90 - p10) < 0.5:
            mid = 0.5 * (p10 + p90)
            p10, p90 = mid - 0.5, mid + 0.5
        pitch_norm[voiced_grid] = np.clip((np.log2(f0_grid[voiced_grid]) - p10) / (p90 - p10), 0.0, 1.0)

    tension_raw = 0.42 + 0.30 * (0.65 * env_smooth + 0.35 * pitch_norm)
    tension = np.clip(_asymmetric_smooth(tension_raw, hop_sec, attack_tau=0.060, release_tau=0.060), 0.42, 0.72)

    brightness_raw = np.where(rms_dbfs > gate_dbfs, bright_raw, DEFAULT_BRIGHTNESS)
    brightness = np.clip(_asymmetric_smooth(brightness_raw, hop_sec, attack_tau=0.050, release_tau=0.050), 0.15, 0.55)

    soft_factor = np.where(rms_dbfs > gate_dbfs, 1.0 - env_smooth, 0.0)
    breath_raw = 0.08 + 0.30 * (0.70 * flat_raw + 0.30 * soft_factor)
    breathiness = np.clip(_asymmetric_smooth(breath_raw, hop_sec, attack_tau=0.060, release_tau=0.060), 0.08, 0.38)

    return rms_dbfs, pressure_cmh2o, tension, brightness, breathiness


def build_vocalise_song_ir(
    analysis: VocalAnalysis,
    *,
    vowel: str = "ɑ",
    body: BodyMix | None = None,
    epilarynx: float | None = 0.45,
) -> SongIR:
    """Build a renderable vowel-vocalise SongIR preview from vocal analysis."""
    analysis.validate()
    if not isinstance(vowel, str) or not vowel.strip():
        raise ValueError("vowel must be a non-empty IPA string")
    clean_vowel = vowel.strip()

    phrases: list[Phrase] = []
    words: list[WordSpan] = []

    if analysis.notes:
        groups: list[list[DetectedNote]] = [[analysis.notes[0]]]
        for note in analysis.notes[1:]:
            if (note.start_sec - groups[-1][-1].end_sec) > 0.35:
                groups.append([note])
            else:
                groups[-1].append(note)

        for grp in groups:
            sung_notes: list[SungNote] = []
            for idx, note in enumerate(grp):
                dur = max(0.04, note.end_sec - note.start_sec)
                sung_notes.append(
                    SungNote(
                        midi=note.midi,
                        beats=dur,
                        syl=Syllable(
                            text=clean_vowel,
                            nucleus=Segment(ipa=clean_vowel),
                            word_end=True,
                            phrase_end=(idx == len(grp) - 1),
                        ),
                    )
                )
                words.append(WordSpan(text=clean_vowel, start_sec=note.start_sec, end_sec=note.end_sec))
            phrases.append(
                Phrase(
                    t0_sec=max(0.0, grp[0].start_sec),
                    vibrato_cents=0.0,
                    notes=sung_notes,
                )
            )

    ir = SongIR(
        duration_sec=analysis.duration_sec,
        sample_rate=analysis.sample_rate,
        language="vocalise",
        voice=VoiceConfig(
            body=body if body is not None else BodyMix(
                female=analysis.suggested_body.female,
                child=analysis.suggested_body.child,
            ),
            epilarynx=epilarynx,
            vibrato_rate=analysis.vibrato_rate_hz or 6.0,
        ),
        phrases=phrases,
        words=words,
        frames=analysis.frames,
    )
    ir.validate()
    return ir


def estimate_span_formants_f1_f2(
    mono: np.ndarray,
    sample_rate: int,
    start_sec: float,
    end_sec: float,
) -> tuple[float | None, float | None]:
    """Estimate median lower vocal-tract formants (F1, F2 in Hz) on [start_sec, end_sec] via 10 kHz LPC."""
    if mono.ndim != 1 or mono.size == 0 or sample_rate <= 0 or end_sec <= start_sec:
        return None, None

    lo = max(0, int(math.floor(start_sec * sample_rate)))
    hi = min(mono.size, int(math.ceil(end_sec * sample_rate)))
    min_in_samples = max(16, int(round(LPC_WINDOW_SEC * sample_rate)))
    if hi - lo < min_in_samples:
        return None, None

    g = math.gcd(sample_rate, LPC_SAMPLE_RATE_HZ)
    up = LPC_SAMPLE_RATE_HZ // g
    down = sample_rate // g
    seg_10k = scipy.signal.resample_poly(
        mono[lo:hi].astype(np.float64, copy=False),
        up,
        down,
    )
    win_len = int(round(LPC_WINDOW_SEC * LPC_SAMPLE_RATE_HZ))
    if seg_10k.size < win_len:
        return None, None

    win = scipy.signal.windows.hann(win_len, sym=False)
    f1_vals: list[float] = []
    f2_vals: list[float] = []

    for offset in range(0, seg_10k.size - win_len + 1, LPC_F1_F2_HOP_SAMPLES):
        seg = seg_10k[offset : offset + win_len]
        frame = np.empty_like(seg)
        frame[0] = seg[0]
        frame[1:] = seg[1:] - LPC_PRE_EMPHASIS * seg[:-1]
        frame *= win

        r = np.correlate(frame, frame, mode="full")[win_len - 1 : win_len + LPC_F1_F2_ORDER]
        if r[0] <= 1e-12:
            continue
        r0 = r.copy()
        r0[0] *= 1.0 + 1e-6
        try:
            a_rest = scipy.linalg.solve_toeplitz(r0[:LPC_F1_F2_ORDER], -r0[1 : LPC_F1_F2_ORDER + 1])
        except (np.linalg.LinAlgError, ValueError):
            continue

        coeffs = np.concatenate(([1.0], a_rest))
        if not np.all(np.isfinite(coeffs)):
            continue
        roots = np.roots(coeffs)
        roots = roots[np.imag(roots) > 0.0]
        if roots.size == 0:
            continue

        mags = np.abs(roots)
        angs = np.arctan2(np.imag(roots), np.real(roots))
        freqs = angs * (LPC_SAMPLE_RATE_HZ / (2.0 * math.pi))
        bws = -(LPC_SAMPLE_RATE_HZ / math.pi) * np.log(np.clip(mags, 1e-9, 0.999999))
        keep = (
            (mags > 0.5)
            & (mags < 1.0)
            & (bws <= LPC_MAX_BW_HZ)
            & (freqs >= LPC_F1_MIN_HZ - 10.0)
            & (freqs <= LPC_F1_F2_POLE_MAX_HZ)
        )
        if not np.any(keep):
            continue

        merged: list[tuple[float, float]] = []
        for freq, bw in sorted(zip(freqs[keep].tolist(), bws[keep].tolist())):
            if merged and (freq - merged[-1][0]) < LPC_F1_F2_MERGE_SEP_HZ:
                if bw < merged[-1][1]:
                    merged[-1] = (freq, bw)
            else:
                merged.append((freq, bw))

        cand = [f for f, _ in merged if LPC_F1_MIN_HZ <= f <= LPC_F2_MAX_HZ]
        if (
            len(cand) >= 2
            and LPC_F1_MIN_HZ <= cand[0] <= LPC_F1_MAX_HZ
            and LPC_F2_MIN_HZ <= cand[1] <= LPC_F2_MAX_HZ
            and (cand[1] - cand[0]) >= LPC_F1_F2_MIN_SEP_HZ
        ):
            f1_vals.append(cand[0])
            f2_vals.append(cand[1])

    if len(f1_vals) < LPC_F1_F2_MIN_VALID_FRAMES:
        return None, None
    return float(np.median(f1_vals)), float(np.median(f2_vals))


def map_formants_to_monophthong(
    f1_hz: float | None,
    f2_hz: float | None,
    *,
    body: BodyMix | None = None,
    default_ipa: str = DEFAULT_VOCALIZATION_VOWEL_IPA,
) -> str:
    """Map (F1, F2) Hz to the nearest calibrated CHIMERA monophthong in log-formant space."""
    if (
        f1_hz is None
        or f2_hz is None
        or not math.isfinite(f1_hz)
        or not math.isfinite(f2_hz)
        or f1_hz <= 0.0
        or f2_hz <= 0.0
    ):
        return default_ipa

    b = body if body is not None else BodyMix()
    male_w = (1.0 - b.child) * (1.0 - b.female)
    female_w = (1.0 - b.child) * b.female
    child_w = b.child

    best_ipa = default_ipa
    best_dist = math.inf
    for ipa, (male_f, female_f, child_f) in VOCALIZATION_MONOPHTHONG_REFS.items():
        ref_f1 = male_w * male_f[0] + female_w * female_f[0] + child_w * child_f[0]
        ref_f2 = male_w * male_f[1] + female_w * female_f[1] + child_w * child_f[1]
        dist = math.log2(f1_hz / ref_f1) ** 2 + math.log2(f2_hz / ref_f2) ** 2
        if dist < best_dist:
            best_dist = dist
            best_ipa = ipa
    return best_ipa


def analyze_vocals(
    audio_path: str | Path,
    work_dir: str | Path | None = None,
    *,
    fmin: float = DEFAULT_FMIN_HZ,
    fmax: float = DEFAULT_FMAX_HZ,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    target_sample_rate: int = DEFAULT_SAMPLE_RATE,
    hop_samples: int = DEFAULT_FRAME_HOP,
    num_threads: int = 2,
    max_duration_sec: float = MAX_DURATION_SEC,
    on_stage: Callable[[str, str], None] | None = None,
    on_progress: Callable[[str, int, int], None] | None = None,
) -> tuple[VocalAnalysis, Path | None]:
    """Analyze a local vocal WAV file for 100 Hz F0, expression controls, and notes."""
    t0 = time.monotonic()

    if isinstance(fmin, bool) or not isinstance(fmin, (int, float)) or not math.isfinite(fmin):
        raise ValueError(f"fmin must be finite, got {fmin!r}")
    if isinstance(fmax, bool) or not isinstance(fmax, (int, float)) or not math.isfinite(fmax):
        raise ValueError(f"fmax must be finite, got {fmax!r}")
    if fmin < SWIFT_F0_MIN or fmax > SWIFT_F0_MAX or fmin >= fmax:
        raise ValueError(
            f"require {SWIFT_F0_MIN} <= fmin < fmax <= {SWIFT_F0_MAX}, got fmin={fmin}, fmax={fmax}"
        )
    if isinstance(confidence_threshold, bool) or not (0.0 <= float(confidence_threshold) <= 1.0):
        raise ValueError(f"confidence_threshold must be in [0.0, 1.0], got {confidence_threshold!r}")
    if isinstance(target_sample_rate, bool) or not (MIN_SAMPLE_RATE <= target_sample_rate <= MAX_SAMPLE_RATE):
        raise ValueError(f"target_sample_rate out of bounds: {target_sample_rate!r}")
    if isinstance(hop_samples, bool) or not isinstance(hop_samples, int) or hop_samples <= 0:
        raise ValueError(f"hop_samples must be an int > 0, got {hop_samples!r}")
    if isinstance(num_threads, bool) or not isinstance(num_threads, int) or not (1 <= num_threads <= 4):
        raise ValueError(f"num_threads must be an integer in 1..4, got {num_threads!r}")
    if isinstance(max_duration_sec, bool) or not math.isfinite(max_duration_sec) or max_duration_sec <= 0.0:
        raise ValueError(f"max_duration_sec must be positive and finite, got {max_duration_sec!r}")

    def _emit_stage(stage: str, msg: str) -> None:
        if on_stage is not None:
            on_stage(stage, msg)

    meta = inspect_wav_file(audio_path, max_duration_sec=max_duration_sec, error_cls=AnalysisError)
    resolved = meta.path
    duration_sec = meta.duration_sec

    _emit_stage("load", f"Loading audio ({duration_sec:.1f}s @ {meta.sample_rate} Hz)")
    mono, orig_sr = read_wav_mono(resolved, error_cls=AnalysisError)

    mono_16k = resample_mono(mono, orig_sr, SWIFT_F0_SR)

    _emit_stage("f0", f"Detecting continuous pitch via SwiftF0 ({num_threads} threads)")
    pitch_res = detect_f0_streamed(
        mono_16k,
        fmin=float(fmin),
        fmax=float(fmax),
        num_threads=num_threads,
        on_progress=(lambda d, t: on_progress("f0", d, t)) if on_progress is not None else None,
    )
    del mono_16k

    _emit_stage("controls", "Resampling 100 Hz F0 and extracting breath/expression controls")
    total_target_samples = max(1, round(duration_sec * target_sample_rate))
    n_grid = max(1, (total_target_samples + hop_samples - 1) // hop_samples)
    hop_sec = hop_samples / target_sample_rate
    t_grid = np.arange(n_grid, dtype=np.float64) * hop_sec

    raw_rms_dbfs = compute_frame_rms_dbfs(mono, orig_sr, pitch_res.timestamps)
    noise_gate_dbfs = estimate_noise_gate_dbfs(raw_rms_dbfs)
    cleaned_raw_pitch, gated_raw_conf, raw_voiced = clean_raw_f0_track(
        pitch_res.timestamps,
        pitch_res.pitch_hz,
        pitch_res.confidence,
        fmin=float(fmin),
        fmax=float(fmax),
        confidence_threshold=float(confidence_threshold),
        raw_rms_dbfs=raw_rms_dbfs,
        noise_gate_dbfs=noise_gate_dbfs,
    )

    f0_grid, conf_grid, voiced_grid = resample_f0_to_grid(
        pitch_res.timestamps,
        pitch_res.pitch_hz,
        pitch_res.confidence,
        t_grid,
        fmin=float(fmin),
        fmax=float(fmax),
        confidence_threshold=float(confidence_threshold),
        cleaned=(cleaned_raw_pitch, gated_raw_conf, raw_voiced),
    )

    rms_dbfs, pressure_cmh2o, tension, brightness, breathiness = extract_acoustic_controls(
        mono, orig_sr, t_grid, f0_grid, voiced_grid
    )
    formant_f3, formant_f4 = estimate_vocal_formants(
        mono,
        orig_sr,
        t_grid,
        f0_grid,
        voiced_grid,
        confidence=conf_grid,
        rms_dbfs=rms_dbfs,
    )
    del mono

    _emit_stage("notes", "Segmenting musical notes and estimating vibrato")
    detected_notes: list[DetectedNote] = []
    if len(pitch_res.timestamps) > 0:
        cleaned_pitch_res = PitchResult(
            timestamps=pitch_res.timestamps,
            pitch_hz=cleaned_raw_pitch,
            confidence=gated_raw_conf,
            loudness_db=pitch_res.loudness_db,
        )
        for raw_note in segment_notes(cleaned_pitch_res, pitch_hold_ms=80.0):
            if raw_note.end > raw_note.start + 0.03 and raw_note.pitch_hz > 0.0:
                detected_notes.append(
                    DetectedNote(
                        start_sec=float(raw_note.start),
                        end_sec=min(duration_sec, float(raw_note.end)),
                        pitch_hz=float(raw_note.pitch_hz),
                        midi=hz_to_midi(float(raw_note.pitch_hz)),
                    )
                )

    vib_rate, vib_depth = estimate_vibrato(f0_grid, voiced_grid, hop_sec)

    voiced_f0 = f0_grid[voiced_grid]
    voiced_ratio = float(np.mean(voiced_grid)) if voiced_grid.size > 0 else 0.0
    if voiced_f0.size > 0:
        f0_min = float(np.min(voiced_f0))
        f0_max = float(np.max(voiced_f0))
        f0_median = float(np.median(voiced_f0))
        f0_p10 = float(np.percentile(voiced_f0, 10))
        f0_p90 = float(np.percentile(voiced_f0, 90))
    else:
        f0_min = f0_max = f0_median = f0_p10 = f0_p90 = None

    analysis = VocalAnalysis(
        source_path=str(resolved),
        duration_sec=duration_sec,
        sample_rate=target_sample_rate,
        hop_samples=hop_samples,
        voiced_ratio=voiced_ratio,
        f0_min_hz=f0_min,
        f0_max_hz=f0_max,
        f0_median_hz=f0_median,
        f0_p10_hz=f0_p10,
        f0_p90_hz=f0_p90,
        vibrato_rate_hz=vib_rate,
        vibrato_depth_cents=vib_depth,
        formant_f3_hz=formant_f3,
        formant_f4_hz=formant_f4,
        suggested_body=estimate_body_mix(
            f0_median,
            f0_hz=f0_grid,
            f3_hz=formant_f3,
            f4_hz=formant_f4,
        ),
        notes=detected_notes,
        frames=FrameTracks(
            hop_samples=hop_samples,
            f0_hz=f0_grid.tolist(),
            pressure_cmh2o=pressure_cmh2o.tolist(),
            tension=tension.tolist(),
            brightness=brightness.tolist(),
            breathiness=breathiness.tolist(),
        ),
        voicing_confidence=conf_grid.tolist(),
        rms_dbfs=rms_dbfs.tolist(),
        elapsed_sec=time.monotonic() - t0,
    )
    analysis.validate()

    out_json_path: Path | None = None
    if work_dir is not None:
        _emit_stage("write", "Writing vocal_analysis.json")
        out_json_path = save_vocal_analysis(analysis, Path(work_dir) / "vocal_analysis.json")

    return analysis, out_json_path
