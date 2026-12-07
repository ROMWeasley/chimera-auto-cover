"""Stage 2 offline continuous F0 detection, breath/expression tracking, and note analysis."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import scipy.signal
import soundfile as sf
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

from chimera_cover.ingest import IngestError, _validate_input_file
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

ANALYSIS_SCHEMA_VERSION = 1
DEFAULT_FMIN_HZ = 65.0
DEFAULT_FMAX_HZ = 1_100.0
DEFAULT_CONFIDENCE_THRESHOLD = 0.5
MICRO_GAP_MAX_SEC = 0.06
STREAM_CHUNK_SEC = 10.0

_NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


class AnalysisError(RuntimeError):
    """Raised when vocal analysis input validation, F0 detection, or I/O fails."""


def hz_to_midi(hz: float) -> float:
    """Convert frequency in Hz to fractional MIDI note number."""
    val = _require_pos(hz, "hz")
    return 69.0 + 12.0 * math.log2(val / 440.0)


def midi_to_note_name(midi: float) -> str:
    """Format a MIDI note number as the nearest pitch name (e.g. A4, C#3)."""
    val = _require_finite(midi, "midi")
    nearest = round(val)
    octave = nearest // 12 - 1
    return f"{_NOTE_NAMES[nearest % 12]}{octave}"


def estimate_body_mix(median_f0_hz: float | None) -> BodyMix:
    """Estimate neutral anatomical BodyMix from median singing F0."""
    if median_f0_hz is None or not math.isfinite(median_f0_hz) or median_f0_hz <= 0.0:
        return BodyMix(female=0.0, child=0.0)
    female = max(0.0, min(1.0, (median_f0_hz - 155.0) / (235.0 - 155.0)))
    return BodyMix(female=round(female, 3), child=0.0)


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
    """Versioned Stage 2 vocal pitch, expression, and note analysis artifact."""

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
    if mono.ndim != 1 or mono.size == 0:
        raise AnalysisError(f"expected non-empty 1-D mono array, got shape {mono.shape}")
    if src_sr <= 0 or dst_sr <= 0:
        raise ValueError(f"sample rates must be positive, got {src_sr} -> {dst_sr}")
    if src_sr == dst_sr:
        return np.ascontiguousarray(mono, dtype=np.float32)
    g = math.gcd(src_sr, dst_sr)
    out = scipy.signal.resample_poly(mono, dst_sr // g, src_sr // g)
    return np.ascontiguousarray(out, dtype=np.float32)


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


def repair_octave_glitches(pitch_hz: np.ndarray, voiced: np.ndarray) -> np.ndarray:
    """Repair isolated single-frame octave jumps when neighbors agree within 3 semitones."""
    repaired = np.array(pitch_hz, dtype=np.float64, copy=True)
    n = len(repaired)
    if n < 3:
        return repaired

    safe = np.where(voiced & np.isfinite(repaired) & (repaired > 0.0), repaired, 1.0)
    log2_f0 = np.log2(safe)
    for i in range(1, n - 1):
        if not (voiced[i - 1] and voiced[i] and voiced[i + 1]):
            continue
        nbr_diff = abs(log2_f0[i - 1] - log2_f0[i + 1])
        nbr_mean = 0.5 * (log2_f0[i - 1] + log2_f0[i + 1])
        if nbr_diff <= 0.25 and abs(log2_f0[i] - nbr_mean) > 0.75:
            repaired[i] = 2.0 ** nbr_mean
    return repaired


def resample_f0_to_grid(
    raw_ts: np.ndarray,
    raw_pitch: np.ndarray,
    raw_conf: np.ndarray,
    t_grid: np.ndarray,
    *,
    fmin: float,
    fmax: float,
    confidence_threshold: float,
    max_gap_sec: float = MICRO_GAP_MAX_SEC,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Interpolate raw SwiftF0 detections onto a uniform control grid in log2-F0 space."""
    n_grid = len(t_grid)
    if n_grid == 0 or len(raw_ts) == 0:
        return (
            np.zeros(n_grid, dtype=np.float64),
            np.zeros(n_grid, dtype=np.float64),
            np.zeros(n_grid, dtype=bool),
        )

    conf_clamped = np.clip(np.asarray(raw_conf, dtype=np.float64), 0.0, 1.0)
    conf_grid = np.clip(np.interp(t_grid, raw_ts, conf_clamped, left=0.0, right=0.0), 0.0, 1.0)

    raw_voiced = (
        (conf_clamped >= confidence_threshold)
        & np.isfinite(raw_pitch)
        & (raw_pitch >= fmin)
        & (raw_pitch <= fmax)
    )
    if not np.any(raw_voiced):
        return np.zeros(n_grid, dtype=np.float64), conf_grid, np.zeros(n_grid, dtype=bool)

    repaired_raw = repair_octave_glitches(raw_pitch, raw_voiced)
    voiced_ts = raw_ts[raw_voiced]
    voiced_log2 = np.log2(repaired_raw[raw_voiced])

    first_t = voiced_ts[0] - 0.5 * SWIFT_F0_FRAME_PERIOD
    last_t = voiced_ts[-1] + 0.5 * SWIFT_F0_FRAME_PERIOD
    voiced_grid = (conf_grid >= confidence_threshold) & (t_grid >= first_t) & (t_grid <= last_t)

    # Bridge brief unvoiced interior gaps (e.g. unvoiced plosive closures <= 60 ms).
    if n_grid >= 3 and max_gap_sec > 0.0:
        hop_sec = float(t_grid[1] - t_grid[0]) if n_grid > 1 else 0.01
        true_idx = np.flatnonzero(voiced_grid)
        if len(true_idx) >= 2:
            for a, b in zip(true_idx[:-1], true_idx[1:]):
                gap_frames = b - a - 1
                if 0 < gap_frames and (gap_frames * hop_sec) <= max_gap_sec + 1e-9:
                    voiced_grid[a + 1 : b] = True

    f0_grid = np.zeros(n_grid, dtype=np.float64)
    if np.any(voiced_grid):
        interp_log2 = np.interp(t_grid[voiced_grid], voiced_ts, voiced_log2)
        f0_vals = np.power(2.0, interp_log2)
        f0_grid[voiced_grid] = np.clip(f0_vals, fmin, fmax)

    return f0_grid, conf_grid, voiced_grid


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
    active = (rms_dbfs > -55.0) & (voiced_grid | (rms_dbfs > -42.0))

    if not np.any(active):
        pressure_cmh2o = np.zeros(n_grid, dtype=np.float64)
        tension = np.full(n_grid, 0.55, dtype=np.float64)
        brightness = np.full(n_grid, 0.25, dtype=np.float64)
        breathiness = np.full(n_grid, 0.15, dtype=np.float64)
        return rms_dbfs, pressure_cmh2o, tension, brightness, breathiness

    # Hybrid absolute + adaptive dynamic range keeps steady tones near ~9 cmH2O
    # while preserving relative loudness differences across soft and loud passages.
    abs_norm = np.clip((rms_dbfs - (-45.0)) / ((-6.0) - (-45.0)), 0.0, 1.0)
    db_lo = float(np.percentile(rms_dbfs[active], 10))
    db_hi = float(np.percentile(rms_dbfs[active], 95))
    if (db_hi - db_lo) >= 6.0:
        rel_floor = db_lo - 3.0
        rel_norm = np.clip((rms_dbfs - rel_floor) / max(db_hi - rel_floor, 6.0), 0.0, 1.0)
        env_raw = 0.55 * abs_norm + 0.45 * rel_norm
    else:
        env_raw = abs_norm

    env_smooth = _asymmetric_smooth(env_raw, hop_sec, attack_tau=0.020, release_tau=0.070)
    pressure_target = np.where(rms_dbfs > -55.0, 4.5 + 8.5 * env_smooth, 0.0)
    pressure_cmh2o = np.clip(_asymmetric_smooth(pressure_target, hop_sec, attack_tau=0.020, release_tau=0.070), 0.0, 15.0)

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

    brightness_raw = np.where(rms_dbfs > -55.0, bright_raw, 0.25)
    brightness = np.clip(_asymmetric_smooth(brightness_raw, hop_sec, attack_tau=0.050, release_tau=0.050), 0.15, 0.55)

    soft_factor = np.where(rms_dbfs > -55.0, 1.0 - env_smooth, 0.0)
    breath_raw = 0.08 + 0.30 * (0.70 * flat_raw + 0.30 * soft_factor)
    breathiness = np.clip(_asymmetric_smooth(breath_raw, hop_sec, attack_tau=0.060, release_tau=0.060), 0.08, 0.38)

    return rms_dbfs, pressure_cmh2o, tension, brightness, breathiness


def estimate_vibrato(
    f0_grid: np.ndarray,
    voiced_grid: np.ndarray,
    hop_sec: float,
) -> tuple[float | None, float | None]:
    """Detect sustained singing vibrato rate (4-8 Hz) and peak deviation (cents)."""
    if len(f0_grid) == 0 or not np.any(voiced_grid) or hop_sec <= 0.0:
        return None, None

    min_frames = max(32, int(round(0.45 / hop_sec)))
    fs_ctrl = 1.0 / hop_sec

    # Find contiguous voiced segments.
    padded = np.concatenate(([False], voiced_grid, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)

    rates: list[float] = []
    depths: list[float] = []
    weights: list[float] = []

    for start, end in zip(starts, ends):
        start_i = int(start)
        end_i = int(end)
        length = end_i - start_i
        if length < min_frames:
            continue
        f0_seg = f0_grid[start_i:end_i]
        if np.any(f0_seg <= 0.0):
            continue

        cents = 1_200.0 * np.log2(f0_seg / np.median(f0_seg))
        t_seg = np.arange(length, dtype=np.float64) * hop_sec
        slope, intercept = np.polyfit(t_seg, cents, 1)
        detrended = cents - (slope * t_seg + intercept)

        # Skip fast melodic passages or glissandi that exceed plausible vibrato excursion.
        if float(np.std(detrended)) > 120.0:
            continue

        win = scipy.signal.windows.hann(length, sym=False)
        win_sum = float(np.sum(win))
        if win_sum <= 0.0:
            continue
        n_fft = max(256, 1 << (length - 1).bit_length() + 2)
        spec = np.abs(np.fft.rfft(detrended * win, n=n_fft))
        freqs = np.fft.rfftfreq(n_fft, d=hop_sec)

        vib_mask = (freqs >= 4.0) & (freqs <= 8.0)
        bg_mask = ((freqs >= 1.5) & (freqs < 4.0)) | ((freqs > 8.0) & (freqs <= 12.0))
        if not np.any(vib_mask) or not np.any(bg_mask):
            continue

        vib_mags = spec[vib_mask]
        vib_freqs = freqs[vib_mask]
        peak_i = int(np.argmax(vib_mags))
        peak_mag = float(vib_mags[peak_i])
        peak_freq = float(vib_freqs[peak_i])
        amp_cents = 2.0 * peak_mag / win_sum

        bg_power = float(np.median(spec[bg_mask] ** 2)) + 1e-12
        peak_power = peak_mag ** 2
        if 10.0 <= amp_cents <= 150.0 and peak_power > 4.0 * bg_power and 4.0 <= peak_freq <= 8.0 and peak_freq < 0.45 * fs_ctrl:
            rates.append(peak_freq)
            depths.append(amp_cents)
            weights.append(float(length))

    if not rates:
        return None, None

    w_arr = np.asarray(weights, dtype=np.float64)
    total_w = float(np.sum(w_arr))
    rate_hz = float(np.sum(np.asarray(rates) * w_arr) / total_w)
    depth_cents = float(np.sum(np.asarray(depths) * w_arr) / total_w)
    return rate_hz, depth_cents


def build_vocalise_song_ir(
    analysis: VocalAnalysis,
    *,
    vowel: str = "ɑ",
    body: BodyMix | None = None,
    epilarynx: float | None = 0.45,
) -> SongIR:
    """Build a renderable vowel-vocalise SongIR preview from Stage 2 analysis."""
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

    try:
        resolved = _validate_input_file(audio_path)
    except IngestError as exc:
        raise AnalysisError(str(exc)) from exc

    try:
        info = sf.info(str(resolved))
    except Exception as exc:
        raise AnalysisError(f"failed to read audio header for {resolved}: {exc}") from exc

    if not (MIN_SAMPLE_RATE <= info.samplerate <= MAX_SAMPLE_RATE):
        raise AnalysisError(
            f"sample rate {info.samplerate} Hz outside supported range {MIN_SAMPLE_RATE}..{MAX_SAMPLE_RATE}"
        )
    if info.frames <= 0:
        raise AnalysisError(f"input audio contains zero frames: {resolved}")
    duration_sec = info.frames / info.samplerate
    if duration_sec > max_duration_sec:
        raise AnalysisError(
            f"audio duration {duration_sec:.2f}s exceeds limit of {max_duration_sec:.2f}s"
        )
    if info.channels not in (1, 2):
        raise AnalysisError(
            f"expected mono or stereo WAV, got {info.channels} channels; run chimera-cover ingest first"
        )

    _emit_stage("load", f"Loading audio ({duration_sec:.1f}s @ {info.samplerate} Hz)")
    raw, orig_sr = sf.read(str(resolved), dtype="float32", always_2d=True)
    if raw.ndim != 2 or raw.shape[0] == 0 or raw.shape[1] not in (1, 2):
        raise AnalysisError(f"unexpected audio array shape: {raw.shape}")
    if not np.all(np.isfinite(raw)):
        raise AnalysisError("input audio contains non-finite (NaN/Inf) samples")
    mono = raw[:, 0] if raw.shape[1] == 1 else np.mean(raw, axis=1, dtype=np.float32)
    del raw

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

    f0_grid, conf_grid, voiced_grid = resample_f0_to_grid(
        pitch_res.timestamps,
        pitch_res.pitch_hz,
        pitch_res.confidence,
        t_grid,
        fmin=float(fmin),
        fmax=float(fmax),
        confidence_threshold=float(confidence_threshold),
    )

    rms_dbfs, pressure_cmh2o, tension, brightness, breathiness = extract_acoustic_controls(
        mono, orig_sr, t_grid, f0_grid, voiced_grid
    )
    del mono

    _emit_stage("notes", "Segmenting musical notes and estimating vibrato")
    detected_notes: list[DetectedNote] = []
    if len(pitch_res.timestamps) > 0:
        for raw_note in segment_notes(pitch_res, pitch_hold_ms=80.0):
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
        suggested_body=estimate_body_mix(f0_median),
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
