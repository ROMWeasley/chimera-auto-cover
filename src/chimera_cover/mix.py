"""Post-synthesis vocal DSP, loudness matching, vocal-pocket ducking, and mastering."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyloudnorm as pyln
import scipy.ndimage
import scipy.signal
import soundfile as sf

from chimera_cover.ingest import IngestError, _validate_input_file
from chimera_cover.ir import DEFAULT_SAMPLE_RATE, MAX_DURATION_SEC, MAX_SAMPLE_RATE, MIN_SAMPLE_RATE
from chimera_cover.separate import AudioStats, compute_audio_stats, resample_stereo

__all__ = [
    "MixError",
    "MixConfig",
    "MixResult",
    "apply_vocal_eq",
    "compress_vocal",
    "apply_stereo_room_reverb",
    "measure_lufs",
    "duck_instrumental",
    "apply_peak_limiter",
    "mix_cover",
]

# Vocal EQ & ducking acoustic defaults
VOCAL_HPF_HZ = 80.0
PROXIMITY_SHELF_HZ = 120.0
PROXIMITY_Q = 0.707
PRESENCE_BELL_HZ = 3500.0
PRESENCE_Q = 1.1
HARSHNESS_SHELF_HZ = 5500.0
HARSHNESS_Q = 0.707

# Room reverb procedural IR defaults
REVERB_RNG_SEED = 20260410
REVERB_PREDELAY_L_SEC = 0.012
REVERB_PREDELAY_R_SEC = 0.015
REVERB_TAIL_ONSET_SEC = 0.018
REVERB_IR_MAX_SEC = 2.0
REVERB_TAIL_HPF_HZ = 180.0
REVERB_TAIL_LPF_HZ = 4500.0

# Envelope & loudness control constants
COMP_FRAME_SEC = 0.001
LIMITER_FRAME_SEC = 0.001
LIMITER_LOOKAHEAD_MS = 5.0
LIMITER_RELEASE_MS = 80.0
DUCK_FRAME_SEC = 0.010
DUCK_ATTACK_MS = 20.0
DUCK_RELEASE_MS = 180.0
DUCK_FLOOR_DBFS = -45.0
DUCK_CEIL_DBFS = -24.0
DUCK_SIDECHAIN_REF_LUFS = -18.0
DUCK_SHORT_SIGNAL_MIN_SAMPLES = 32

LUFS_BLOCK_SEC = 0.400
LUFS_MIN_BLOCK_SEC = 0.050
LUFS_SHORT_FALLBACK_SEC = 0.060
SILENCE_PEAK_EPS = 1e-7
VOCAL_HEADROOM_OVER_INST_LU = 1.5
VOCAL_GAIN_MIN_DB = -30.0
VOCAL_GAIN_MAX_DB = 24.0
MASTER_GAIN_MIN_DB = -24.0
MASTER_GAIN_MAX_DB = 30.0


class MixError(RuntimeError):
    """Raised when mix configuration, input validation, or DSP processing fails."""


def _check_finite(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    return float(value)


@dataclass(slots=True)
class MixConfig:
    """Configuration for CloseMic-inspired post-DSP vocal polish and cover mastering."""

    proximity_db: float = 2.0
    presence_db: float = 2.5
    harshness_cut_db: float = -2.0
    comp_threshold_dbfs: float = -18.0
    comp_ratio: float = 3.5
    comp_attack_ms: float = 8.0
    comp_release_ms: float = 70.0
    comp_knee_db: float = 6.0
    reverb_mix: float = 0.14
    reverb_rt60_sec: float = 0.75
    vocal_gain_db: float = 0.0
    duck_depth_db: float = -2.5
    duck_low_hz: float = 300.0
    duck_high_hz: float = 3500.0
    target_lufs: float | None = -14.0
    limiter_ceiling_dbfs: float = -1.0

    def validate(self) -> None:
        """Validate all acoustic and numeric bounds."""
        for name in (
            "proximity_db",
            "presence_db",
            "harshness_cut_db",
            "comp_threshold_dbfs",
            "vocal_gain_db",
        ):
            _check_finite(name, getattr(self, name))

        ratio = _check_finite("comp_ratio", self.comp_ratio)
        if ratio < 1.0:
            raise ValueError(f"comp_ratio must be >= 1.0, got {ratio}")

        attack = _check_finite("comp_attack_ms", self.comp_attack_ms)
        release = _check_finite("comp_release_ms", self.comp_release_ms)
        if attack <= 0.0 or release <= 0.0:
            raise ValueError("comp_attack_ms and comp_release_ms must be > 0")

        knee = _check_finite("comp_knee_db", self.comp_knee_db)
        if knee < 0.0:
            raise ValueError(f"comp_knee_db must be >= 0, got {knee}")

        wet = _check_finite("reverb_mix", self.reverb_mix)
        if not (0.0 <= wet <= 1.0):
            raise ValueError(f"reverb_mix must be in [0.0, 1.0], got {wet}")

        rt60 = _check_finite("reverb_rt60_sec", self.reverb_rt60_sec)
        if rt60 <= 0.0:
            raise ValueError(f"reverb_rt60_sec must be > 0, got {rt60}")

        duck_depth = _check_finite("duck_depth_db", self.duck_depth_db)
        if duck_depth > 0.0 or duck_depth < -24.0:
            raise ValueError(f"duck_depth_db must be in [-24.0, 0.0], got {duck_depth}")

        low_hz = _check_finite("duck_low_hz", self.duck_low_hz)
        high_hz = _check_finite("duck_high_hz", self.duck_high_hz)
        if low_hz <= 0.0 or low_hz >= high_hz:
            raise ValueError(f"duck band requires 0 < duck_low_hz < duck_high_hz, got {low_hz}..{high_hz}")

        if self.target_lufs is not None:
            lufs = _check_finite("target_lufs", self.target_lufs)
            if not (-60.0 <= lufs <= -3.0):
                raise ValueError(f"target_lufs must be in [-60.0, -3.0], got {lufs}")

        ceiling = _check_finite("limiter_ceiling_dbfs", self.limiter_ceiling_dbfs)
        if not (-12.0 <= ceiling <= -0.1):
            raise ValueError(f"limiter_ceiling_dbfs must be in [-12.0, -0.1], got {ceiling}")


@dataclass(slots=True)
class MixResult:
    """Outputs and acoustic telemetry from post-DSP cover mixing."""

    output_path: Path
    sample_rate: int
    num_samples: int
    duration_sec: float
    vocal_lufs_before: float | None
    vocal_lufs_after: float | None
    reference_lufs: float | None
    vocal_gain_applied_db: float
    master_lufs: float | None
    master_gain_applied_db: float
    peak_dbfs: float
    rms_dbfs: float
    stats: AudioStats
    elapsed_sec: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "output_path": str(self.output_path),
            "sample_rate": self.sample_rate,
            "num_samples": self.num_samples,
            "duration_sec": self.duration_sec,
            "vocal_lufs_before": self.vocal_lufs_before,
            "vocal_lufs_after": self.vocal_lufs_after,
            "reference_lufs": self.reference_lufs,
            "vocal_gain_applied_db": self.vocal_gain_applied_db,
            "master_lufs": self.master_lufs,
            "master_gain_applied_db": self.master_gain_applied_db,
            "peak_dbfs": self.peak_dbfs,
            "rms_dbfs": self.rms_dbfs,
            "elapsed_sec": self.elapsed_sec,
        }


def _rbj_biquad_sos(
    kind: str,
    freq_hz: float,
    sample_rate: int,
    *,
    q: float,
    gain_db: float,
) -> np.ndarray:
    """Compute a normalized Audio EQ Cookbook biquad SOS row in float64."""
    w0 = 2.0 * math.pi * freq_hz / float(sample_rate)
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / (2.0 * q)
    amp = 10.0 ** (gain_db / 40.0)

    if kind == "low_shelf":
        two_sqrt_a_alpha = 2.0 * math.sqrt(amp) * alpha
        b0 = amp * ((amp + 1.0) - (amp - 1.0) * cos_w0 + two_sqrt_a_alpha)
        b1 = 2.0 * amp * ((amp - 1.0) - (amp + 1.0) * cos_w0)
        b2 = amp * ((amp + 1.0) - (amp - 1.0) * cos_w0 - two_sqrt_a_alpha)
        a0 = (amp + 1.0) + (amp - 1.0) * cos_w0 + two_sqrt_a_alpha
        a1 = -2.0 * ((amp - 1.0) + (amp + 1.0) * cos_w0)
        a2 = (amp + 1.0) + (amp - 1.0) * cos_w0 - two_sqrt_a_alpha
    elif kind == "high_shelf":
        two_sqrt_a_alpha = 2.0 * math.sqrt(amp) * alpha
        b0 = amp * ((amp + 1.0) + (amp - 1.0) * cos_w0 + two_sqrt_a_alpha)
        b1 = -2.0 * amp * ((amp - 1.0) + (amp + 1.0) * cos_w0)
        b2 = amp * ((amp + 1.0) + (amp - 1.0) * cos_w0 - two_sqrt_a_alpha)
        a0 = (amp + 1.0) - (amp - 1.0) * cos_w0 + two_sqrt_a_alpha
        a1 = 2.0 * ((amp - 1.0) - (amp + 1.0) * cos_w0)
        a2 = (amp + 1.0) - (amp - 1.0) * cos_w0 - two_sqrt_a_alpha
    elif kind == "peaking":
        b0 = 1.0 + alpha * amp
        b1 = -2.0 * cos_w0
        b2 = 1.0 - alpha * amp
        a0 = 1.0 + alpha / amp
        a1 = -2.0 * cos_w0
        a2 = 1.0 - alpha / amp
    else:
        raise ValueError(f"unsupported biquad kind: {kind!r}")

    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _smooth_asymmetric_envelope(
    values: np.ndarray,
    attack_coeff: float,
    release_coeff: float,
    *,
    initial: float = 0.0,
) -> np.ndarray:
    """One-pole attack/release follower over compact control frames."""
    items = values.tolist()
    out = [0.0] * len(items)
    state = float(initial)
    one_minus_att = 1.0 - attack_coeff
    one_minus_rel = 1.0 - release_coeff
    for idx, target in enumerate(items):
        if target > state:
            state = attack_coeff * state + one_minus_att * target
        else:
            state = release_coeff * state + one_minus_rel * target
        out[idx] = state
    return np.asarray(out, dtype=np.float64)


def _smooth_release_gain(gain_frames: np.ndarray, release_coeff: float) -> np.ndarray:
    """Instant-attack, exponential-release gain follower in [0, 1]."""
    items = gain_frames.tolist()
    out = [1.0] * len(items)
    state = 1.0
    one_minus_rel = 1.0 - release_coeff
    for idx, target in enumerate(items):
        if target < state:
            state = target
        else:
            state = release_coeff * state + one_minus_rel * target
        out[idx] = state
    return np.asarray(out, dtype=np.float64)


def _frame_rms(mono: np.ndarray, hop: int) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-frame RMS and frame center sample indices for 1D audio."""
    n = len(mono)
    n_frames = max(1, (n + hop - 1) // hop)
    padded_len = n_frames * hop
    x = mono.astype(np.float64, copy=False)
    if padded_len > n:
        x = np.pad(x, (0, padded_len - n), mode="constant")
    frames = x.reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-24)
    centers = np.arange(n_frames, dtype=np.float64) * hop + 0.5 * hop
    return rms, centers


def apply_vocal_eq(
    mono: np.ndarray,
    sample_rate: int,
    config: MixConfig | None = None,
) -> np.ndarray:
    """Apply CloseMic-style vocal EQ (HPF, 120 Hz proximity, 3.5 kHz presence, 5.5 kHz shelf)."""
    if mono.ndim != 1:
        raise ValueError(f"apply_vocal_eq expects 1D mono array, got shape {mono.shape}")
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be > 0, got {sample_rate}")
    if len(mono) == 0:
        return np.zeros(0, dtype=np.float32)

    cfg = config or MixConfig()
    cfg.validate()

    nyquist = 0.5 * float(sample_rate)
    sos_sections: list[np.ndarray] = []

    if VOCAL_HPF_HZ < nyquist * 0.96:
        sos_sections.append(
            scipy.signal.butter(2, VOCAL_HPF_HZ / nyquist, btype="highpass", output="sos")
        )

    bands = (
        ("low_shelf", PROXIMITY_SHELF_HZ, PROXIMITY_Q, cfg.proximity_db),
        ("peaking", PRESENCE_BELL_HZ, PRESENCE_Q, cfg.presence_db),
        ("high_shelf", HARSHNESS_SHELF_HZ, HARSHNESS_Q, cfg.harshness_cut_db),
    )
    for kind, freq_hz, q, gain_db in bands:
        if abs(gain_db) >= 1e-6 and freq_hz < nyquist * 0.96:
            sos_sections.append(_rbj_biquad_sos(kind, freq_hz, sample_rate, q=q, gain_db=gain_db))

    if not sos_sections:
        return mono.astype(np.float32, copy=True)

    sos = np.vstack(sos_sections)
    filtered = scipy.signal.sosfilt(sos, mono.astype(np.float64, copy=False))
    return filtered.astype(np.float32, copy=False)


def compress_vocal(
    mono: np.ndarray,
    sample_rate: int,
    *,
    threshold_dbfs: float = -18.0,
    ratio: float = 3.5,
    attack_ms: float = 8.0,
    release_ms: float = 70.0,
    knee_db: float = 6.0,
) -> np.ndarray:
    """Apply soft-knee feed-forward vocal compression on 1 ms envelope frames."""
    if mono.ndim != 1:
        raise ValueError(f"compress_vocal expects 1D mono array, got shape {mono.shape}")
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be > 0, got {sample_rate}")
    if ratio < 1.0:
        raise ValueError(f"ratio must be >= 1.0, got {ratio}")
    if attack_ms <= 0.0 or release_ms <= 0.0:
        raise ValueError("attack_ms and release_ms must be > 0")
    if knee_db < 0.0:
        raise ValueError(f"knee_db must be >= 0, got {knee_db}")

    if len(mono) == 0 or ratio <= 1.0:
        return mono.astype(np.float32, copy=True)

    hop = max(1, int(round(sample_rate * COMP_FRAME_SEC)))
    frame_dt = hop / float(sample_rate)
    rms, centers = _frame_rms(mono, hop)
    level_db = 20.0 * np.log10(np.maximum(rms, 1e-12))

    attack_coeff = math.exp(-frame_dt / (attack_ms * 0.001))
    release_coeff = math.exp(-frame_dt / (release_ms * 0.001))
    env_db = _smooth_asymmetric_envelope(
        level_db, attack_coeff, release_coeff, initial=float(level_db[0])
    )

    slope = 1.0 - 1.0 / ratio
    over_db = env_db - threshold_dbfs
    if knee_db > 0.0:
        half_knee = 0.5 * knee_db
        gain_reduction_db = np.where(
            over_db <= -half_knee,
            0.0,
            np.where(
                over_db >= half_knee,
                -slope * over_db,
                -slope * ((over_db + half_knee) ** 2) / (2.0 * knee_db),
            ),
        )
    else:
        gain_reduction_db = np.where(over_db > 0.0, -slope * over_db, 0.0)

    gain_frames = np.power(10.0, gain_reduction_db / 20.0)
    sample_idx = np.arange(len(mono), dtype=np.float64)
    gain = np.interp(sample_idx, centers, gain_frames, left=gain_frames[0], right=gain_frames[-1])
    return (mono.astype(np.float64, copy=False) * gain).astype(np.float32, copy=False)


def _build_room_ir(sample_rate: int, rt60_sec: float) -> np.ndarray:
    """Build a deterministic stereo early-reflection + damped-tail room impulse response."""
    ir_sec = min(max(rt60_sec * 1.4, 0.15), REVERB_IR_MAX_SEC)
    ir_len = max(16, int(round(sample_rate * ir_sec)))
    ir = np.zeros((ir_len, 2), dtype=np.float64)

    # Subtle asymmetric early reflections create stereo width without chorus-like smear.
    early_taps = (
        (REVERB_PREDELAY_L_SEC, 0, 0.55),
        (REVERB_PREDELAY_R_SEC, 1, 0.52),
        (0.019, 1, 0.40),
        (0.023, 0, 0.36),
        (0.028, 0, 0.30),
        (0.032, 1, 0.28),
        (0.038, 1, 0.22),
        (0.044, 0, 0.18),
    )
    for delay_sec, ch, amp in early_taps:
        idx = int(round(delay_sec * sample_rate))
        if 0 <= idx < ir_len:
            ir[idx, ch] += amp

    rng = np.random.default_rng(REVERB_RNG_SEED)
    t = np.arange(ir_len, dtype=np.float64) / float(sample_rate)
    tail_onset_idx = min(ir_len, int(round(REVERB_TAIL_ONSET_SEC * sample_rate)))
    decay = np.exp(-math.log(1000.0) * np.maximum(0.0, t - REVERB_TAIL_ONSET_SEC) / rt60_sec)
    tail = rng.standard_normal((ir_len, 2)) * decay[:, None] * 0.22
    tail[:tail_onset_idx, :] = 0.0

    nyquist = 0.5 * float(sample_rate)
    sos_parts: list[np.ndarray] = []
    if REVERB_TAIL_HPF_HZ < nyquist * 0.96:
        sos_parts.append(
            scipy.signal.butter(2, REVERB_TAIL_HPF_HZ / nyquist, btype="highpass", output="sos")
        )
    if REVERB_TAIL_LPF_HZ < nyquist * 0.96:
        sos_parts.append(
            scipy.signal.butter(2, REVERB_TAIL_LPF_HZ / nyquist, btype="lowpass", output="sos")
        )
    if sos_parts:
        tail = scipy.signal.sosfilt(np.vstack(sos_parts), tail, axis=0)

    ir += tail
    for ch in range(2):
        norm = float(np.sqrt(np.sum(ir[:, ch] * ir[:, ch])))
        if norm > 1e-12:
            ir[:, ch] /= norm
    return ir


def apply_stereo_room_reverb(
    mono: np.ndarray,
    sample_rate: int,
    *,
    wet_mix: float = 0.14,
    rt60_sec: float = 0.75,
) -> np.ndarray:
    """Add subtle stereo room ambience to dry mono vocals, returning (N, 2) float32."""
    if mono.ndim != 1:
        raise ValueError(f"apply_stereo_room_reverb expects 1D mono array, got shape {mono.shape}")
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be > 0, got {sample_rate}")
    if not (0.0 <= wet_mix <= 1.0):
        raise ValueError(f"wet_mix must be in [0.0, 1.0], got {wet_mix}")
    if rt60_sec <= 0.0:
        raise ValueError(f"rt60_sec must be > 0, got {rt60_sec}")

    n = len(mono)
    if n == 0:
        return np.zeros((0, 2), dtype=np.float32)

    dry = mono.astype(np.float32, copy=False)
    if wet_mix <= 0.0:
        return np.stack([dry, dry], axis=1).astype(np.float32, copy=False)

    ir = _build_room_ir(sample_rate, rt60_sec)
    dry_f64 = mono.astype(np.float64, copy=False)
    wet_l = scipy.signal.fftconvolve(dry_f64, ir[:, 0], mode="full")[:n]
    wet_r = scipy.signal.fftconvolve(dry_f64, ir[:, 1], mode="full")[:n]
    out = np.empty((n, 2), dtype=np.float32)
    out[:, 0] = (dry_f64 + wet_mix * wet_l).astype(np.float32, copy=False)
    out[:, 1] = (dry_f64 + wet_mix * wet_r).astype(np.float32, copy=False)
    return out


def measure_lufs(audio: np.ndarray, sample_rate: int) -> float | None:
    """Measure ITU-R BS.1770-4 integrated loudness (LUFS), returning None for silence."""
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be > 0, got {sample_rate}")
    if audio.size == 0:
        return None
    if audio.ndim not in (1, 2):
        raise ValueError(f"measure_lufs expects 1D or 2D audio, got shape {audio.shape}")

    data = audio.astype(np.float64, copy=False)
    if float(np.max(np.abs(data))) < SILENCE_PEAK_EPS:
        return None

    duration_sec = data.shape[0] / float(sample_rate)
    if duration_sec < LUFS_SHORT_FALLBACK_SEC:
        rms = float(np.sqrt(np.mean(data * data)))
        return 20.0 * math.log10(rms) if rms > SILENCE_PEAK_EPS else None

    block_sec = LUFS_BLOCK_SEC if duration_sec >= LUFS_BLOCK_SEC else max(LUFS_MIN_BLOCK_SEC, duration_sec * 0.8)
    meter = pyln.Meter(sample_rate, block_size=block_sec)
    loudness = float(meter.integrated_loudness(data))
    if not math.isfinite(loudness):
        return None
    return loudness


def duck_instrumental(
    instrumental_stereo: np.ndarray,
    vocal_mono: np.ndarray,
    sample_rate: int,
    *,
    depth_db: float = -2.5,
    low_hz: float = 300.0,
    high_hz: float = 3500.0,
) -> np.ndarray:
    """Gently dip the instrumental vocal pocket (low_hz..high_hz) when lead vocals are active."""
    if instrumental_stereo.ndim != 2 or instrumental_stereo.shape[1] != 2:
        raise ValueError(
            f"duck_instrumental expects (N, 2) stereo array, got shape {instrumental_stereo.shape}"
        )
    if vocal_mono.ndim != 1 or len(vocal_mono) != instrumental_stereo.shape[0]:
        raise ValueError(
            f"vocal_mono length {len(vocal_mono)} must match instrumental length {instrumental_stereo.shape[0]}"
        )
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be > 0, got {sample_rate}")
    if depth_db > 0.0:
        raise ValueError(f"depth_db must be <= 0.0, got {depth_db}")
    if low_hz <= 0.0 or low_hz >= high_hz:
        raise ValueError(f"duck band requires 0 < low_hz < high_hz, got {low_hz}..{high_hz}")

    n = instrumental_stereo.shape[0]
    if n == 0 or depth_db >= 0.0 or float(np.max(np.abs(vocal_mono))) < SILENCE_PEAK_EPS:
        return instrumental_stereo.astype(np.float32, copy=True)

    hop = max(1, int(round(sample_rate * DUCK_FRAME_SEC)))
    frame_dt = hop / float(sample_rate)
    rms, centers = _frame_rms(vocal_mono, hop)
    level_db = 20.0 * np.log10(np.maximum(rms, 1e-12))
    raw_activity = np.clip((level_db - DUCK_FLOOR_DBFS) / (DUCK_CEIL_DBFS - DUCK_FLOOR_DBFS), 0.0, 1.0)

    attack_coeff = math.exp(-frame_dt / (DUCK_ATTACK_MS * 0.001))
    release_coeff = math.exp(-frame_dt / (DUCK_RELEASE_MS * 0.001))
    activity = _smooth_asymmetric_envelope(raw_activity, attack_coeff, release_coeff, initial=0.0)

    gain_frames = np.power(10.0, (depth_db * activity) / 20.0)
    sample_idx = np.arange(n, dtype=np.float64)
    gain = np.interp(sample_idx, centers, gain_frames, left=gain_frames[0], right=gain_frames[-1])

    inst_f64 = instrumental_stereo.astype(np.float64, copy=False)
    nyquist = 0.5 * float(sample_rate)
    hi_clamped = min(high_hz, nyquist * 0.96)
    if n < DUCK_SHORT_SIGNAL_MIN_SAMPLES or low_hz >= hi_clamped:
        return (inst_f64 * gain[:, None]).astype(np.float32, copy=False)

    # Zero-phase sosfiltfilt preserves rest + band == inst_f64 exactly outside vocal activity.
    sos = scipy.signal.butter(2, [low_hz / nyquist, hi_clamped / nyquist], btype="bandpass", output="sos")
    band = scipy.signal.sosfiltfilt(sos, inst_f64, axis=0)
    rest = inst_f64 - band
    return (rest + band * gain[:, None]).astype(np.float32, copy=False)


def apply_peak_limiter(
    stereo: np.ndarray,
    sample_rate: int,
    *,
    ceiling_dbfs: float = -1.0,
    lookahead_ms: float = LIMITER_LOOKAHEAD_MS,
    release_ms: float = LIMITER_RELEASE_MS,
) -> np.ndarray:
    """Apply lookahead peak limiting and strictly bound output below ceiling_dbfs."""
    if stereo.ndim != 2 or stereo.shape[1] != 2:
        raise ValueError(f"apply_peak_limiter expects (N, 2) stereo array, got shape {stereo.shape}")
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be > 0, got {sample_rate}")
    if ceiling_dbfs >= 0.0:
        raise ValueError(f"ceiling_dbfs must be < 0.0, got {ceiling_dbfs}")
    if lookahead_ms <= 0.0 or release_ms <= 0.0:
        raise ValueError("lookahead_ms and release_ms must be > 0")

    n = stereo.shape[0]
    if n == 0:
        return np.zeros((0, 2), dtype=np.float32)

    ceiling = 10.0 ** (ceiling_dbfs / 20.0)
    data = stereo.astype(np.float64, copy=False)
    abs_peak = np.max(np.abs(data), axis=1)

    lookahead_samples = max(1, int(round(sample_rate * lookahead_ms * 0.001)))
    env_peak = scipy.ndimage.maximum_filter1d(abs_peak, size=lookahead_samples, mode="nearest")

    hop = max(1, int(round(sample_rate * LIMITER_FRAME_SEC)))
    frame_dt = hop / float(sample_rate)
    n_frames = max(1, (n + hop - 1) // hop)
    padded_len = n_frames * hop
    env_padded = np.pad(env_peak, (0, padded_len - n), mode="edge") if padded_len > n else env_peak
    frame_peaks = np.max(env_padded.reshape(n_frames, hop), axis=1)
    req_gain = np.minimum(1.0, ceiling / np.maximum(frame_peaks, 1e-12))

    release_coeff = math.exp(-frame_dt / (release_ms * 0.001))
    smoothed_gain = _smooth_release_gain(req_gain, release_coeff)
    centers = np.arange(n_frames, dtype=np.float64) * hop + 0.5 * hop
    sample_idx = np.arange(n, dtype=np.float64)
    gain = np.interp(sample_idx, centers, smoothed_gain, left=smoothed_gain[0], right=smoothed_gain[-1])

    limited = data * gain[:, None]
    np.clip(limited, -ceiling, ceiling, out=limited)
    return limited.astype(np.float32, copy=False)


def _read_and_prepare_audio(
    path: str | Path,
    *,
    label: str,
    target_sr: int,
    max_duration_sec: float,
) -> tuple[np.ndarray, int]:
    """Validate, inspect header, load, and resample an audio file to (N, C) float32."""
    try:
        resolved = _validate_input_file(path)
    except IngestError as exc:
        raise MixError(f"{label}: {exc}") from exc

    try:
        info = sf.info(str(resolved))
    except Exception as exc:
        raise MixError(f"{label}: failed to read audio header for {resolved}: {exc}") from exc

    if not (MIN_SAMPLE_RATE <= info.samplerate <= MAX_SAMPLE_RATE):
        raise MixError(
            f"{label}: sample rate {info.samplerate} Hz outside supported range "
            f"{MIN_SAMPLE_RATE}..{MAX_SAMPLE_RATE}"
        )
    if info.frames <= 0:
        raise MixError(f"{label}: audio file contains zero frames: {resolved}")
    duration_sec = info.frames / float(info.samplerate)
    if duration_sec > max_duration_sec:
        raise MixError(
            f"{label}: duration {duration_sec:.2f}s exceeds limit {max_duration_sec:.2f}s"
        )
    if info.channels not in (1, 2):
        raise MixError(f"{label}: expected mono or stereo audio, got {info.channels} channels")

    data, sr = sf.read(str(resolved), dtype="float32", always_2d=True)
    if not np.all(np.isfinite(data)):
        raise MixError(f"{label}: audio contains non-finite (NaN/Inf) samples")

    if sr != target_sr:
        stereo_2n = data.T if data.shape[1] == 2 else np.vstack([data[:, 0], data[:, 0]])
        resampled_2n = resample_stereo(stereo_2n, sr, target_sr)
        out = resampled_2n[:, : data.shape[0] * target_sr // sr + 8].T
        if data.shape[1] == 1:
            return out[:, :1], target_sr
        return out, target_sr
    return data, sr


def _match_length_mono(audio: np.ndarray, target_len: int) -> np.ndarray:
    if len(audio) == target_len:
        return audio
    if len(audio) > target_len:
        return audio[:target_len]
    return np.pad(audio, (0, target_len - len(audio)), mode="constant")


def _match_length_stereo(audio: np.ndarray, target_len: int) -> np.ndarray:
    if audio.shape[0] == target_len:
        return audio
    if audio.shape[0] > target_len:
        return audio[:target_len, :]
    return np.pad(audio, ((0, target_len - audio.shape[0]), (0, 0)), mode="constant")


def _to_stereo(audio: np.ndarray) -> np.ndarray:
    if audio.shape[1] == 2:
        return audio
    return np.stack([audio[:, 0], audio[:, 0]], axis=1)


def _to_mono(audio: np.ndarray) -> np.ndarray:
    if audio.shape[1] == 1:
        return audio[:, 0]
    return np.mean(audio, axis=1, dtype=np.float32)


def mix_cover(
    vocal_path: str | Path,
    output_path: str | Path,
    *,
    instrumental_path: str | Path | None = None,
    reference_vocal_path: str | Path | None = None,
    config: MixConfig | None = None,
    max_duration_sec: float = MAX_DURATION_SEC,
    on_stage: Callable[[str, str], None] | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> MixResult:
    """Run full post-DSP vocal chain, loudness matching, ducking, and cover mastering."""
    t0 = time.monotonic()
    if isinstance(max_duration_sec, bool) or not math.isfinite(max_duration_sec) or max_duration_sec <= 0.0:
        raise ValueError(f"max_duration_sec must be positive and finite, got {max_duration_sec!r}")

    cfg = config or MixConfig()
    cfg.validate()

    def _emit_stage(stage: str, message: str) -> None:
        if on_stage is not None:
            on_stage(stage, message)

    def _emit_progress(done: int, total: int) -> None:
        if on_progress is not None:
            on_progress(done, total)

    total_steps = 5
    _emit_stage("load", "Loading stems and verifying headers")
    _emit_progress(0, total_steps)

    vocal_raw, sample_rate = _read_and_prepare_audio(
        vocal_path,
        label="vocal_path",
        target_sr=DEFAULT_SAMPLE_RATE,
        max_duration_sec=max_duration_sec,
    )
    vocal_mono = _to_mono(vocal_raw)

    inst_stereo: np.ndarray | None = None
    if instrumental_path is not None:
        inst_raw, _ = _read_and_prepare_audio(
            instrumental_path,
            label="instrumental_path",
            target_sr=sample_rate,
            max_duration_sec=max_duration_sec,
        )
        inst_stereo = _to_stereo(inst_raw)

    ref_mono: np.ndarray | None = None
    if reference_vocal_path is not None:
        ref_raw, _ = _read_and_prepare_audio(
            reference_vocal_path,
            label="reference_vocal_path",
            target_sr=sample_rate,
            max_duration_sec=max_duration_sec,
        )
        ref_mono = _to_mono(ref_raw)

    target_len = inst_stereo.shape[0] if inst_stereo is not None else len(vocal_mono)
    vocal_mono = _match_length_mono(vocal_mono, target_len)
    if ref_mono is not None:
        ref_mono = _match_length_mono(ref_mono, target_len)
    _emit_progress(1, total_steps)

    _emit_stage("vocal_dsp", "Applying CloseMic vocal EQ, compression, and room reverb")
    vocal_lufs_before = measure_lufs(vocal_mono, sample_rate)
    vocal_eq = apply_vocal_eq(vocal_mono, sample_rate, cfg)
    vocal_comp = compress_vocal(
        vocal_eq,
        sample_rate,
        threshold_dbfs=cfg.comp_threshold_dbfs,
        ratio=cfg.comp_ratio,
        attack_ms=cfg.comp_attack_ms,
        release_ms=cfg.comp_release_ms,
        knee_db=cfg.comp_knee_db,
    )
    vocal_wet = apply_stereo_room_reverb(
        vocal_comp,
        sample_rate,
        wet_mix=cfg.reverb_mix,
        rt60_sec=cfg.reverb_rt60_sec,
    )
    vocal_lufs_after = measure_lufs(vocal_wet, sample_rate)
    _emit_progress(2, total_steps)

    _emit_stage("loudness", "Matching vocal loudness and ducking instrumental pocket")
    reference_lufs = measure_lufs(ref_mono, sample_rate) if ref_mono is not None else None
    inst_lufs = measure_lufs(inst_stereo, sample_rate) if inst_stereo is not None else None

    vocal_gain_applied_db = cfg.vocal_gain_db
    if vocal_lufs_after is not None:
        if reference_lufs is not None:
            target_vocal_lufs = reference_lufs + cfg.vocal_gain_db
            vocal_gain_applied_db = target_vocal_lufs - vocal_lufs_after
        elif inst_lufs is not None:
            target_vocal_lufs = inst_lufs + VOCAL_HEADROOM_OVER_INST_LU + cfg.vocal_gain_db
            vocal_gain_applied_db = target_vocal_lufs - vocal_lufs_after

    vocal_gain_applied_db = max(VOCAL_GAIN_MIN_DB, min(VOCAL_GAIN_MAX_DB, vocal_gain_applied_db))
    vocal_scaled = vocal_wet * float(10.0 ** (vocal_gain_applied_db / 20.0))

    if inst_stereo is not None:
        # Normalize the mono ducking sidechain to a nominal -18 LUFS active level so
        # pocket ducking behaves consistently even when reference stems are very quiet.
        if vocal_lufs_after is not None:
            sidechain_gain_db = DUCK_SIDECHAIN_REF_LUFS - vocal_lufs_after
            vocal_sidechain = vocal_comp * float(10.0 ** (sidechain_gain_db / 20.0))
        else:
            vocal_sidechain = vocal_comp * float(10.0 ** (vocal_gain_applied_db / 20.0))
        inst_ducked = duck_instrumental(
            inst_stereo,
            vocal_sidechain,
            sample_rate,
            depth_db=cfg.duck_depth_db,
            low_hz=cfg.duck_low_hz,
            high_hz=cfg.duck_high_hz,
        )
        mix_stereo = _match_length_stereo(inst_ducked, target_len) + vocal_scaled
    else:
        mix_stereo = vocal_scaled
    _emit_progress(3, total_steps)

    _emit_stage("master", "Normalizing master LUFS and applying peak limiter")
    master_gain_applied_db = 0.0
    if cfg.target_lufs is not None:
        pre_master_lufs = measure_lufs(mix_stereo, sample_rate)
        if pre_master_lufs is not None:
            delta_db = max(MASTER_GAIN_MIN_DB, min(MASTER_GAIN_MAX_DB, cfg.target_lufs - pre_master_lufs))
            master_gain_applied_db = delta_db
            mix_stereo = mix_stereo * float(10.0 ** (delta_db / 20.0))

    final_stereo = apply_peak_limiter(mix_stereo, sample_rate, ceiling_dbfs=cfg.limiter_ceiling_dbfs)
    _emit_progress(4, total_steps)

    _emit_stage("write", "Writing mastered 24-bit WAV")
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), final_stereo, sample_rate, subtype="PCM_24")

    file_size = out_path.stat().st_size
    stats = compute_audio_stats(final_stereo.T, sample_rate, file_size_bytes=file_size)
    master_lufs = measure_lufs(final_stereo, sample_rate)
    _emit_progress(5, total_steps)

    return MixResult(
        output_path=out_path,
        sample_rate=sample_rate,
        num_samples=target_len,
        duration_sec=target_len / float(sample_rate),
        vocal_lufs_before=vocal_lufs_before,
        vocal_lufs_after=vocal_lufs_after,
        reference_lufs=reference_lufs,
        vocal_gain_applied_db=vocal_gain_applied_db,
        master_lufs=master_lufs,
        master_gain_applied_db=master_gain_applied_db,
        peak_dbfs=stats.peak_dbfs,
        rms_dbfs=stats.rms_dbfs,
        stats=stats,
        elapsed_sec=time.monotonic() - t0,
    )
