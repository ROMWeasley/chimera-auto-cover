"""Pure pitch tracking helpers, Viterbi octave repair, LPC formants, and BodyMix."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import scipy.linalg
import scipy.signal
from swift_f0 import FRAME_PERIOD as SWIFT_F0_FRAME_PERIOD

from chimera_cover.ir import BodyMix, _require_finite, _require_pos

DEFAULT_FMIN_HZ = 65.0
DEFAULT_FMAX_HZ = 1_100.0
DEFAULT_CONFIDENCE_THRESHOLD = 0.5
MICRO_GAP_MAX_SEC = 0.06
DEFAULT_MEDIAN_FILTER_FRAMES = 5
HAMPEL_TOL_OCT = 0.125  # 1.5 semitones preserves vibrato while catching non-octave spikes.
RMS_WINDOW_SEC = 0.025

MIN_NOISE_GATE_DBFS = -62.0
MAX_NOISE_GATE_DBFS = -42.0
DEFAULT_NOISE_GATE_DBFS = -55.0
SILENCE_CEIL_DBFS = -80.0
NOISE_FLOOR_HEADROOM_DB = 6.0
ACTIVE_DYNAMIC_SPAN_DB = 32.0
MIN_ACTIVE_HEADROOM_DB = 18.0
MIN_FLOOR_CONTRAST_DB = 12.0

VITERBI_OCTAVE_SHIFT_COST = 0.16
VITERBI_CONT_WEIGHT = 2.0
VITERBI_LEAP_WEIGHT = 12.0
VITERBI_LEAP_FREE_OCT = 0.35
VITERBI_REG_WEIGHT = 0.60
VITERBI_REG_BAND_OCT = 0.55
VITERBI_FULL_CONT_GAP_SEC = 0.05
VITERBI_GAP_DECAY_SEC = 0.25
VITERBI_OOB_PENALTY = 1e6

LPC_SAMPLE_RATE_HZ = 10_000
LPC_ORDER = 12
LPC_WINDOW_SEC = 0.030
LPC_PRE_EMPHASIS = 0.97
LPC_MAX_BW_HZ = 550.0
LPC_MERGE_SEP_HZ = 180.0
LPC_MIN_HI_LO_RATIO = 1e-3
LPC_MIN_VALID_FRAMES = 8
LPC_MAX_SAMPLE_FRAMES = 200
LPC_MAX_RELIABLE_F0_HZ = 350.0

BODY_F0_MALE_HZ = 155.0
BODY_F0_FEMALE_HZ = 235.0
BODY_F3_MALE_HZ = 2_550.0
BODY_F3_FEMALE_HZ = 2_980.0
BODY_F4_MALE_HZ = 3_550.0
BODY_F4_FEMALE_HZ = 4_080.0
BODY_F0_BLEND_WEIGHT = 0.55
BODY_FORMANT_BLEND_WEIGHT = 0.45
BODY_HIGH_F0_LPC_START_HZ = 350.0
BODY_HIGH_F0_LPC_END_HZ = 500.0
BODY_HIGH_F0_FORMANT_MIN_WEIGHT = 0.10
FORMANT_SEMITONE_SCALE_EXP = 0.022

_NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_OCTAVE_SHIFTS = np.array([-1.0, 0.0, 1.0], dtype=np.float64)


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


def compute_frame_rms_dbfs(
    mono: np.ndarray,
    sample_rate: int,
    timestamps: np.ndarray,
    *,
    window_sec: float = RMS_WINDOW_SEC,
) -> np.ndarray:
    """Compute Hann-windowed RMS dBFS centered at each timestamp on 1-D audio."""
    ts = np.asarray(timestamps, dtype=np.float64)
    if ts.size == 0:
        return np.zeros(0, dtype=np.float64)
    if mono.ndim != 1 or mono.size == 0:
        return np.full(ts.shape, -120.0, dtype=np.float64)
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    if window_sec <= 0.0:
        raise ValueError(f"window_sec must be positive, got {window_sec}")

    n_win = max(64, int(round(window_sec * sample_rate)))
    if n_win % 2:
        n_win += 1
    half = n_win // 2

    padded = np.pad(mono.astype(np.float32, copy=False), (half, half), mode="constant")
    centers = np.clip(np.rint(ts * sample_rate).astype(np.int64), 0, max(0, mono.size - 1))
    win = scipy.signal.windows.hann(n_win, sym=False).astype(np.float32)
    win_rms_norm = max(float(np.sqrt(np.mean(win.astype(np.float64) ** 2))), 1e-8)
    offsets = np.arange(n_win, dtype=np.int64)

    rms_lin = np.zeros(ts.size, dtype=np.float64)
    batch_size = 512
    for start in range(0, ts.size, batch_size):
        end = min(ts.size, start + batch_size)
        segs = padded[centers[start:end, None] + offsets[None, :]] * win[None, :]
        rms_lin[start:end] = np.sqrt(np.mean(segs.astype(np.float64) ** 2, axis=1)) / win_rms_norm

    return np.maximum(-120.0, 20.0 * np.log10(np.maximum(rms_lin, 1e-6)))


def estimate_noise_gate_dbfs(rms_dbfs: np.ndarray) -> float:
    """Estimate an adaptive RMS noise-floor gate (dBFS) separating bleed from active vocals."""
    vals = np.asarray(rms_dbfs, dtype=np.float64)
    finite = vals[np.isfinite(vals)]
    if finite.size == 0:
        return DEFAULT_NOISE_GATE_DBFS

    p5 = float(np.percentile(finite, 5))
    p95 = float(np.percentile(finite, 95))
    if p95 <= SILENCE_CEIL_DBFS:
        return DEFAULT_NOISE_GATE_DBFS
    if (p95 - p5) < MIN_FLOOR_CONTRAST_DB:
        # Steady tones without silent pauses: keep gate well below signal level.
        return max(MIN_NOISE_GATE_DBFS, min(DEFAULT_NOISE_GATE_DBFS, p95 - 24.0))

    floor_gate = max(p5 + NOISE_FLOOR_HEADROOM_DB, p95 - ACTIVE_DYNAMIC_SPAN_DB)
    upper_cap = min(MAX_NOISE_GATE_DBFS, p95 - MIN_ACTIVE_HEADROOM_DB)
    return max(MIN_NOISE_GATE_DBFS, min(upper_cap, floor_gate))


def estimate_register_log2(
    log2_f0: np.ndarray,
    *,
    fmin_hz: float = DEFAULT_FMIN_HZ,
) -> float:
    """Estimate the lead track's fundamental register in log2(Hz) via smoothed mode detection."""
    vals = np.asarray(log2_f0, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return math.log2(220.0)
    if vals.size < 4:
        return float(np.median(vals))

    lo = float(np.min(vals)) - 0.25
    hi = float(np.max(vals)) + 0.25
    step = 1.0 / 6.0  # 2-semitone histogram bins
    edges = np.arange(lo, hi + step, step)
    if edges.size < 3:
        return float(np.median(vals))

    hist, _ = np.histogram(vals, bins=edges)
    smooth = np.convolve(hist.astype(np.float64), np.array([0.25, 0.5, 0.25]), mode="same")
    centers = 0.5 * (edges[:-1] + edges[1:])
    mode_log2 = float(centers[int(np.argmax(smooth))])

    # Prefer a well-supported lower octave when 2nd-harmonic flips inflate the upper peak.
    lower = mode_log2 - 1.0
    if lower >= math.log2(max(fmin_hz, 1.0)):
        mode_support = float(np.mean(np.abs(vals - mode_log2) <= 0.35))
        lower_support = float(np.mean(np.abs(vals - lower) <= 0.35))
        if lower_support >= 0.22 and lower_support >= 0.45 * mode_support:
            return lower
    return mode_log2


def repair_octave_glitches(
    pitch_hz: np.ndarray,
    voiced: np.ndarray,
    *,
    fmin: float = DEFAULT_FMIN_HZ,
    fmax: float = DEFAULT_FMAX_HZ,
    frame_period_sec: float = SWIFT_F0_FRAME_PERIOD,
) -> np.ndarray:
    """Repair single- and multi-frame octave flips using Viterbi DP in log2-F0 space."""
    repaired = np.array(pitch_hz, dtype=np.float64, copy=True)
    voiced_arr = np.asarray(voiced, dtype=bool)
    if repaired.shape != voiced_arr.shape:
        raise ValueError(f"pitch_hz shape {repaired.shape} != voiced shape {voiced_arr.shape}")

    valid = voiced_arr & np.isfinite(repaired) & (repaired > 0.0)
    v_idx = np.flatnonzero(valid)
    m = len(v_idx)
    if m < 3:
        return repaired

    raw_log2 = np.log2(repaired[v_idx])
    fmin_log2 = math.log2(max(fmin, 1.0))
    fmax_log2 = math.log2(max(fmax, fmin + 1.0))
    ref_log2 = estimate_register_log2(raw_log2, fmin_hz=fmin)

    cands = raw_log2[:, None] + _OCTAVE_SHIFTS[None, :]  # (m, 3)

    emit = np.zeros((m, 3), dtype=np.float64)
    emit[:, 0] = VITERBI_OCTAVE_SHIFT_COST
    emit[:, 2] = VITERBI_OCTAVE_SHIFT_COST

    oob = (cands < fmin_log2) | (cands > fmax_log2)
    oob[:, 1] = False
    emit[oob] += VITERBI_OOB_PENALTY

    # Gentle prior outside +/-0.55 oct: weak enough that sustained high hooks stay unshifted.
    reg_excess = np.maximum(0.0, np.abs(cands - ref_log2) - VITERBI_REG_BAND_OCT)
    emit += VITERBI_REG_WEIGHT * (reg_excess ** 2)

    dp = np.zeros((m, 3), dtype=np.float64)
    back = np.zeros((m, 3), dtype=np.int32)
    dp[0] = emit[0]
    cols = np.arange(3)

    for t in range(1, m):
        dt = float(v_idx[t] - v_idx[t - 1]) * frame_period_sec
        decay = (
            1.0
            if dt <= VITERBI_FULL_CONT_GAP_SEC
            else math.exp(-(dt - VITERBI_FULL_CONT_GAP_SEC) / VITERBI_GAP_DECAY_SEC)
        )
        delta = np.abs(cands[t][None, :] - cands[t - 1][:, None])
        leap = np.maximum(0.0, delta - VITERBI_LEAP_FREE_OCT)
        trans = decay * (VITERBI_CONT_WEIGHT * delta + VITERBI_LEAP_WEIGHT * (leap ** 2))
        scores = dp[t - 1][:, None] + trans
        best_prev = np.argmin(scores, axis=0)
        back[t] = best_prev
        dp[t] = scores[best_prev, cols] + emit[t]

    states = np.empty(m, dtype=np.int32)
    states[-1] = int(np.argmin(dp[-1]))
    for t in range(m - 2, -1, -1):
        states[t] = back[t + 1, states[t + 1]]

    repaired[v_idx] = np.power(2.0, cands[np.arange(m), states])
    return repaired


def median_filter_voiced_f0(
    pitch_hz: np.ndarray,
    voiced: np.ndarray,
    *,
    kernel_size: int = DEFAULT_MEDIAN_FILTER_FRAMES,
    outlier_tol_oct: float = HAMPEL_TOL_OCT,
) -> np.ndarray:
    """Apply an outlier-gated (Hampel) median filter within contiguous voiced runs."""
    out = np.array(pitch_hz, dtype=np.float64, copy=True)
    if kernel_size <= 1 or out.size < 3:
        return out

    half = kernel_size // 2
    valid = np.asarray(voiced, dtype=bool) & np.isfinite(out) & (out > 0.0)
    padded = np.concatenate(([False], valid, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)

    for start_i, end_i in zip(starts, ends):
        seg = np.log2(out[start_i:end_i])
        n = seg.size
        if n < 3:
            continue
        cleaned = seg.copy()
        for i in range(n):
            lo = max(0, i - half)
            hi = min(n, i + half + 1)
            med = float(np.median(seg[lo:hi]))
            if abs(seg[i] - med) > outlier_tol_oct:
                cleaned[i] = med
        out[start_i:end_i] = np.power(2.0, cleaned)
    return out


def clean_raw_f0_track(
    raw_ts: np.ndarray,
    raw_pitch: np.ndarray,
    raw_conf: np.ndarray,
    *,
    fmin: float,
    fmax: float,
    confidence_threshold: float,
    raw_rms_dbfs: np.ndarray | None = None,
    noise_gate_dbfs: float | None = None,
    median_frames: int = DEFAULT_MEDIAN_FILTER_FRAMES,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gate raw SwiftF0 detections by confidence/RMS and repair octave and spike glitches."""
    ts_arr = np.asarray(raw_ts, dtype=np.float64)
    pitch_arr = np.asarray(raw_pitch, dtype=np.float64)
    conf_clamped = np.clip(np.asarray(raw_conf, dtype=np.float64), 0.0, 1.0)

    if raw_rms_dbfs is not None:
        rms_arr = np.asarray(raw_rms_dbfs, dtype=np.float64)
        if rms_arr.shape != pitch_arr.shape:
            raise ValueError(f"raw_rms_dbfs shape {rms_arr.shape} != raw_pitch shape {pitch_arr.shape}")
        gate = estimate_noise_gate_dbfs(rms_arr) if noise_gate_dbfs is None else float(noise_gate_dbfs)
        rms_ok = np.isfinite(rms_arr) & (rms_arr > gate)
        conf_clamped = np.where(rms_ok, conf_clamped, 0.0)
    else:
        rms_ok = np.ones(pitch_arr.shape, dtype=bool)

    raw_voiced = (
        (conf_clamped >= confidence_threshold)
        & np.isfinite(pitch_arr)
        & (pitch_arr >= fmin)
        & (pitch_arr <= fmax)
        & rms_ok
    )
    if not np.any(raw_voiced):
        return np.zeros_like(pitch_arr, dtype=np.float64), conf_clamped, raw_voiced

    frame_period = (
        float(np.median(np.diff(ts_arr)))
        if ts_arr.size >= 2 and np.all(np.diff(ts_arr) > 0.0)
        else SWIFT_F0_FRAME_PERIOD
    )
    repaired = repair_octave_glitches(
        pitch_arr,
        raw_voiced,
        fmin=fmin,
        fmax=fmax,
        frame_period_sec=frame_period,
    )
    if median_frames > 1:
        repaired = median_filter_voiced_f0(repaired, raw_voiced, kernel_size=median_frames)
    repaired = np.where(raw_voiced, np.clip(repaired, fmin, fmax), 0.0)
    return repaired, conf_clamped, raw_voiced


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
    raw_rms_dbfs: np.ndarray | None = None,
    noise_gate_dbfs: float | None = None,
    median_frames: int = DEFAULT_MEDIAN_FILTER_FRAMES,
    cleaned: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Interpolate cleaned SwiftF0 detections onto a uniform control grid in log2-F0 space."""
    n_grid = len(t_grid)
    if n_grid == 0 or len(raw_ts) == 0:
        return (
            np.zeros(n_grid, dtype=np.float64),
            np.zeros(n_grid, dtype=np.float64),
            np.zeros(n_grid, dtype=bool),
        )

    if cleaned is not None:
        cleaned_raw, conf_clamped, raw_voiced = cleaned
        if (
            cleaned_raw.shape != raw_ts.shape
            or conf_clamped.shape != raw_ts.shape
            or raw_voiced.shape != raw_ts.shape
        ):
            raise ValueError(
                f"cleaned F0 tuple shapes {(cleaned_raw.shape, conf_clamped.shape, raw_voiced.shape)} "
                f"do not match raw_ts shape {raw_ts.shape}"
            )
    else:
        cleaned_raw, conf_clamped, raw_voiced = clean_raw_f0_track(
            raw_ts,
            raw_pitch,
            raw_conf,
            fmin=fmin,
            fmax=fmax,
            confidence_threshold=confidence_threshold,
            raw_rms_dbfs=raw_rms_dbfs,
            noise_gate_dbfs=noise_gate_dbfs,
            median_frames=median_frames,
        )
    conf_grid = np.clip(np.interp(t_grid, raw_ts, conf_clamped, left=0.0, right=0.0), 0.0, 1.0)
    if not np.any(raw_voiced):
        return np.zeros(n_grid, dtype=np.float64), conf_grid, np.zeros(n_grid, dtype=bool)

    voiced_ts = raw_ts[raw_voiced]
    voiced_log2 = np.log2(cleaned_raw[raw_voiced])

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


def estimate_vocal_formants(
    mono: np.ndarray,
    sample_rate: int,
    timestamps: np.ndarray,
    f0_hz: np.ndarray,
    voiced: np.ndarray,
    *,
    confidence: np.ndarray | None = None,
    rms_dbfs: np.ndarray | None = None,
) -> tuple[float | None, float | None]:
    """Estimate median upper vocal-tract formants (F3, F4 in Hz) via 10 kHz LPC."""
    if mono.ndim != 1 or mono.size == 0 or sample_rate <= 0:
        return None, None

    ts_arr = np.asarray(timestamps, dtype=np.float64)
    f0_arr = np.asarray(f0_hz, dtype=np.float64)
    mask = np.asarray(voiced, dtype=bool) & np.isfinite(f0_arr) & (f0_arr > 0.0)
    if confidence is not None:
        mask = mask & (np.asarray(confidence, dtype=np.float64) >= 0.70)
    if rms_dbfs is not None and np.any(mask):
        rms_arr = np.asarray(rms_dbfs, dtype=np.float64)
        rms_thr = float(np.percentile(rms_arr[mask], 25))
        mask = mask & (rms_arr >= rms_thr)

    low_f0_mask = mask & (f0_arr <= LPC_MAX_RELIABLE_F0_HZ)
    if np.count_nonzero(low_f0_mask) >= LPC_MIN_VALID_FRAMES:
        # Avoid sparse-harmonic LPC formant underestimation on soprano/high-register frames (> 350 Hz).
        mask = low_f0_mask

    idxs = np.flatnonzero(mask)
    if idxs.size < LPC_MIN_VALID_FRAMES:
        return None, None
    if idxs.size > LPC_MAX_SAMPLE_FRAMES:
        idxs = idxs[np.linspace(0, idxs.size - 1, LPC_MAX_SAMPLE_FRAMES, dtype=int)]

    g = math.gcd(sample_rate, LPC_SAMPLE_RATE_HZ)
    up = LPC_SAMPLE_RATE_HZ // g
    down = sample_rate // g
    total_10k = (mono.size * up + down - 1) // down
    win_len = int(round(LPC_WINDOW_SEC * LPC_SAMPLE_RATE_HZ))
    if total_10k < win_len + 16:
        return None, None

    pad_out = max(20, int(math.ceil(10.0 * max(up, down) / down)) + 4)
    phase_aligned = down <= max(1, sample_rate // 4)
    half = win_len // 2
    win = scipy.signal.windows.hann(win_len, sym=False)

    n_spec = 512
    freqs_fft = np.fft.rfftfreq(n_spec, d=1.0 / LPC_SAMPLE_RATE_HZ)
    lo_mask = (freqs_fft >= 100.0) & (freqs_fft <= 1_800.0)
    hi_mask = (freqs_fft >= 1_800.0) & (freqs_fft <= 4_600.0)

    f3_vals: list[float] = []
    f4_vals: list[float] = []

    for idx in idxs:
        center = int(round(float(ts_arr[idx]) * LPC_SAMPLE_RATE_HZ))
        start = center - half
        if start < 0 or start + win_len > total_10k:
            continue

        if phase_aligned:
            need_out_start = max(0, start - 1 - pad_out)
            need_out_end = min(total_10k, start + win_len + pad_out)
            q_start = need_out_start // up
            in_start = q_start * down
            out_offset = q_start * up
            in_end = min(mono.size, int(math.ceil(need_out_end * down / up)) + down)
        else:
            pad_in = max(32, int(round(0.025 * sample_rate)))
            in_center = int(round(float(ts_arr[idx]) * sample_rate))
            half_in = int(round(0.5 * LPC_WINDOW_SEC * sample_rate))
            in_start = max(0, in_center - half_in - pad_in)
            in_end = min(mono.size, in_center + half_in + pad_in)
            out_offset = int(round(in_start * up / down))

        if in_end <= in_start:
            continue
        seg_10k = scipy.signal.resample_poly(
            mono[in_start:in_end].astype(np.float64, copy=False),
            up,
            down,
        )
        loc_start = start - out_offset
        if loc_start < 0 or loc_start + win_len > seg_10k.size:
            continue

        seg_pre = np.empty_like(seg_10k)
        seg_pre[0] = seg_10k[0]
        seg_pre[1:] = seg_10k[1:] - LPC_PRE_EMPHASIS * seg_10k[:-1]

        frame = seg_pre[loc_start : loc_start + win_len] * win
        spec = np.abs(np.fft.rfft(frame, n=n_spec)) ** 2
        lo_e = float(np.sum(spec[lo_mask]))
        hi_e = float(np.sum(spec[hi_mask]))
        if lo_e <= 1e-12 or (hi_e / lo_e) < LPC_MIN_HI_LO_RATIO:
            continue

        r = np.correlate(frame, frame, mode="full")[win_len - 1 : win_len + LPC_ORDER]
        if r[0] <= 1e-12:
            continue
        r0 = r.copy()
        r0[0] *= 1.0 + 1e-6
        try:
            a_rest = scipy.linalg.solve_toeplitz(r0[:LPC_ORDER], -r0[1 : LPC_ORDER + 1])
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
            & (freqs >= 180.0)
            & (freqs <= 4_600.0)
        )
        if not np.any(keep):
            continue

        # Merge split poles within LPC_MERGE_SEP_HZ, retaining the sharper resonance.
        merged: list[tuple[float, float]] = []
        for freq, bw in sorted(zip(freqs[keep].tolist(), bws[keep].tolist())):
            if merged and (freq - merged[-1][0]) < LPC_MERGE_SEP_HZ:
                if bw < merged[-1][1]:
                    merged[-1] = (freq, bw)
            else:
                merged.append((freq, bw))

        poles = [f for f, _ in merged]
        low_poles = [f for f in poles if f < 1_950.0]
        if not low_poles or low_poles[0] > 1_250.0:
            continue
        if len(low_poles) >= 2:
            # Non-front vowel: F1 and F2 both lie below 1950 Hz even if F1 splits across harmonics.
            upper = [f for f in poles if f >= 2_050.0]
            if len(upper) < 2:
                continue
            f3_cand, f4_cand = upper[0], upper[1]
        else:
            # Front vowel (/i/, /e/): single low F1 followed by F2, F3, F4.
            if len(poles) < 4 or poles[1] > 3_000.0:
                continue
            f3_cand, f4_cand = poles[2], poles[3]

        if 2_050.0 <= f3_cand <= 3_500.0 and 3_050.0 <= f4_cand <= 4_600.0 and (f4_cand - f3_cand) >= 400.0:
            f3_vals.append(f3_cand)
            f4_vals.append(f4_cand)

    f3_med = float(np.median(f3_vals)) if len(f3_vals) >= LPC_MIN_VALID_FRAMES else None
    f4_med = float(np.median(f4_vals)) if len(f4_vals) >= LPC_MIN_VALID_FRAMES else None
    return f3_med, f4_med


def estimate_body_mix(
    median_f0_hz: float | None,
    *,
    f0_hz: np.ndarray | Sequence[float] | None = None,
    f3_hz: float | None = None,
    f4_hz: float | None = None,
) -> BodyMix:
    """Estimate neutral anatomical BodyMix from lower-register F0 and LPC F3/F4 cues."""
    anchor_f0: float | None = None
    if f0_hz is not None:
        arr = np.asarray(f0_hz, dtype=np.float64)
        voiced = arr[np.isfinite(arr) & (arr > 0.0)]
        if voiced.size > 0:
            # Lower-register summary resists upper-register chorus/hook contamination.
            anchor_f0 = 0.5 * (float(np.percentile(voiced, 20)) + float(np.percentile(voiced, 35)))

    if anchor_f0 is None and median_f0_hz is not None and math.isfinite(median_f0_hz) and median_f0_hz > 0.0:
        anchor_f0 = float(median_f0_hz)

    if anchor_f0 is None:
        return BodyMix(female=0.0, child=0.0)

    female_f0 = max(0.0, min(1.0, (anchor_f0 - BODY_F0_MALE_HZ) / (BODY_F0_FEMALE_HZ - BODY_F0_MALE_HZ)))

    formant_scores: list[float] = []
    if f3_hz is not None and math.isfinite(f3_hz) and f3_hz > 0.0:
        formant_scores.append(
            max(0.0, min(1.0, (float(f3_hz) - BODY_F3_MALE_HZ) / (BODY_F3_FEMALE_HZ - BODY_F3_MALE_HZ)))
        )
    if f4_hz is not None and math.isfinite(f4_hz) and f4_hz > 0.0:
        formant_scores.append(
            max(0.0, min(1.0, (float(f4_hz) - BODY_F4_MALE_HZ) / (BODY_F4_FEMALE_HZ - BODY_F4_MALE_HZ)))
        )

    if formant_scores:
        female_formant = sum(formant_scores) / len(formant_scores)
        if anchor_f0 > BODY_HIGH_F0_LPC_START_HZ:
            hi_t = min(
                1.0,
                (anchor_f0 - BODY_HIGH_F0_LPC_START_HZ)
                / (BODY_HIGH_F0_LPC_END_HZ - BODY_HIGH_F0_LPC_START_HZ),
            )
            formant_weight = BODY_FORMANT_BLEND_WEIGHT + (
                BODY_HIGH_F0_FORMANT_MIN_WEIGHT - BODY_FORMANT_BLEND_WEIGHT
            ) * hi_t
            f0_weight = 1.0 - formant_weight
        else:
            f0_weight = BODY_F0_BLEND_WEIGHT
            formant_weight = BODY_FORMANT_BLEND_WEIGHT
        female = f0_weight * female_f0 + formant_weight * female_formant
    else:
        female = female_f0

    return BodyMix(female=round(max(0.0, min(1.0, female)), 3), child=0.0)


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
        if (
            10.0 <= amp_cents <= 150.0
            and peak_power > 4.0 * bg_power
            and 4.0 <= peak_freq <= 8.0
            and peak_freq < 0.45 * fs_ctrl
        ):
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
