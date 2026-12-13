"""Offline 8-stage anonymized diagnostic scorecard (audio/DSP/telemetry stages & orchestrator)."""

from __future__ import annotations

import gc
import json
import math
import struct
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import scipy.signal
import soundfile as sf

from chimera_cover._audio import (
    inspect_wav_file,
    read_wav_frames,
    read_wav_mono,
    resample_mono,
    resample_stereo,
)
from chimera_cover.align import (
    DEFAULT_CHUNK_SEC,
    DEFAULT_OVERLAP_SEC,
    AlignmentWindow,
    LyricsAlignment,
    _load_bundle_metadata,
    ctc_forced_align_windowed,
    load_alignment,
    score_ctc_emissions,
)
from chimera_cover.align_text import TargetWord, _normalize_word_chars
from chimera_cover.analyze import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_FMAX_HZ,
    DEFAULT_FMIN_HZ,
    SWIFT_F0_SR,
    VocalAnalysis,
    detect_f0_streamed,
    load_vocal_analysis,
)
from chimera_cover.diagnose_metrics import (
    DIAGNOSE_SCHEMA_VERSION,
    STAGE_ORDER,
    DiagnoseError,
    DiagnoseReport,
    SimulatedNote,
    StageScore,
    _rms_db,
    _round_opt,
    _skipped_stage,
    _worst_status,
    diagnose_alignment,
    diagnose_asr,
    diagnose_g2p,
    diagnose_planner,
    save_diagnosis,
    simulate_phrase_post_fit,
)
from chimera_cover.ingest import IngestError, _validate_input_file
from chimera_cover.ir import SongIR, load_song_ir
from chimera_cover.mix import measure_lufs
from chimera_cover.models import DEFAULT_ALIGN_MODELS, ModelError, verify_model
from chimera_cover.phonetics import SUPPORTED_G2P_LANGUAGES
from chimera_cover.pitch import (
    BODY_F3_FEMALE_HZ,
    BODY_F3_MALE_HZ,
    BODY_F4_FEMALE_HZ,
    BODY_F4_MALE_HZ,
    clean_raw_f0_track,
    estimate_body_mix,
    resample_f0_to_grid,
)
from chimera_cover.transcribe import load_transcript

__all__ = [
    "DIAGNOSE_SCHEMA_VERSION",
    "STAGE_ORDER",
    "DiagnoseError",
    "DiagnoseReport",
    "StageScore",
    "SimulatedNote",
    "diagnose_alignment",
    "diagnose_asr",
    "diagnose_f0_body",
    "diagnose_g2p",
    "diagnose_mix",
    "diagnose_planner",
    "diagnose_separation",
    "diagnose_synthesis",
    "diagnose_work_dir",
    "parse_tele_file",
    "save_diagnosis",
    "simulate_phrase_post_fit",
]

_STREAM_BLOCK_FRAMES = 65_536
_STATS_FRAME_HZ = 10
_ACTIVE_VOCAL_DBFS = -45.0
_BASS_BLEED_CUTOFF_HZ = 200.0
_SILENCE_EPS = 1e-12

_SUBHARMONIC_WIN_SEC = 0.060
_SUBHARMONIC_MIN_F0_HZ = 90.0
_SUBHARMONIC_MAX_FRAMES = 200
_SUBHARMONIC_FLAG_RATIO = 0.85
_OCTAVE_JUMP_MIN_OCT = 0.75
_OCTAVE_JUMP_MAX_GAP_SEC = 0.15

_SWALLOWED_WORD_DBFS = -28.0
_AIRWAY_SEALED_AREA_CM2 = 0.05
_ENV_HOP_SEC = 0.010
_RT_GROUP_GAP_SEC = 0.35
_RT_LINE_GAP_SEC = 0.20
_RT_MAX_WINDOW_SEC = 18.0
_RT_WINDOW_PAD_SEC = 0.50
_CHTL_HEADER_BYTES = 48
_CHTL_MAGIC = b"CHTL"
_CHTL_VERSION = 1

_MIX_BAND_LOW_HZ = 300.0
_MIX_BAND_HIGH_HZ = 3500.0
_MIX_PROJ_BLOCK_FRAMES = 96_000
_MIX_PROJ_MAX_HALO_SAMPLES = 16_384
_MIX_PROJ_MAX_GAIN = 20.0

_MAX_STORED_ITEMS = 50
_MAX_WORST_WORDS = 15


def _stream_side_mid_reverb_ratio(wav_path: Path) -> tuple[float | None, bool]:
    """Stream a WAV file and return (active_side_mid_ratio, is_mono)."""
    meta = inspect_wav_file(wav_path, error_cls=DiagnoseError, label=wav_path.name)
    if meta.channels == 1:
        return 0.0, True

    hop = max(1, meta.sample_rate // _STATS_FRAME_HZ)
    block_frames = max(hop, (_STREAM_BLOCK_FRAMES // hop) * hop)
    e_mid = 0.0
    e_side = 0.0
    with sf.SoundFile(str(meta.path), "r") as fh:
        for blk in fh.blocks(blocksize=block_frames, dtype="float32", always_2d=True):
            n = blk.shape[0]
            if n == 0:
                continue
            blk64 = blk.astype(np.float64, copy=False)
            mid = 0.5 * (blk64[:, 0] + blk64[:, 1])
            side = 0.5 * (blk64[:, 0] - blk64[:, 1])
            n_full = n // hop
            for k in range(n_full):
                s0, s1 = k * hop, (k + 1) * hop
                m_seg = mid[s0:s1]
                if _rms_db(float(np.mean(m_seg * m_seg))) > _ACTIVE_VOCAL_DBFS:
                    e_mid += float(np.sum(m_seg * m_seg))
                    sd = side[s0:s1]
                    e_side += float(np.sum(sd * sd))
            if n_full * hop < n:
                m_seg = mid[n_full * hop :]
                if _rms_db(float(np.mean(m_seg * m_seg))) > _ACTIVE_VOCAL_DBFS:
                    e_mid += float(np.sum(m_seg * m_seg))
                    sd = side[n_full * hop :]
                    e_side += float(np.sum(sd * sd))
    if e_mid <= _SILENCE_EPS:
        return 0.0, False
    return math.sqrt(e_side / e_mid), False


def diagnose_separation(
    vocals_path: Path | None,
    instrumental_path: Path | None = None,
    vocals_wet_path: Path | None = None,
) -> StageScore:
    """Stage 1: Measure vocal/instrumental SNR, side/mid reverb ratio, and < 200 Hz bass bleed."""
    if vocals_path is None or not vocals_path.is_file():
        return _skipped_stage("separation", "missing vocals.wav")

    v_meta = inspect_wav_file(vocals_path, error_cls=DiagnoseError, label="vocals.wav")
    v_sr = v_meta.sample_rate
    hop = max(1, v_sr // _STATS_FRAME_HZ)
    block_frames = max(hop, (_STREAM_BLOCK_FRAMES // hop) * hop)

    has_inst = instrumental_path is not None and instrumental_path.is_file()
    i_meta = (
        inspect_wav_file(instrumental_path, error_cls=DiagnoseError, label="instrumental.wav")
        if has_inst and instrumental_path is not None
        else None
    )

    cutoff_norm = min(_BASS_BLEED_CUTOFF_HZ, 0.45 * v_sr) / (0.5 * v_sr)
    bass_sos = scipy.signal.butter(2, cutoff_norm, btype="lowpass", output="sos")
    bass_zi = np.zeros((bass_sos.shape[0], 2), dtype=np.float64)

    v_sq_sum = 0.0
    v_samples = 0
    i_sq_sum = 0.0
    i_samples = 0
    active_frames = 0
    total_frames = 0
    e_voc_active = 0.0
    e_inst_active = 0.0
    e_low_active = 0.0
    e_mid_active = 0.0
    e_side_active = 0.0

    with sf.SoundFile(str(v_meta.path), "r") as v_fh:
        i_fh = sf.SoundFile(str(i_meta.path), "r") if i_meta is not None else None
        try:
            for v_blk in v_fh.blocks(blocksize=block_frames, dtype="float32", always_2d=True):
                n = v_blk.shape[0]
                if n == 0:
                    continue
                v_64 = v_blk.astype(np.float64, copy=False)
                v_sq_sum += float(np.sum(v_64 * v_64))
                v_samples += n * v_meta.channels

                if v_meta.channels == 1:
                    v_mono = v_64[:, 0]
                    v_mid = v_mono
                    v_side = None
                else:
                    v_mid = 0.5 * (v_64[:, 0] + v_64[:, 1])
                    v_side = 0.5 * (v_64[:, 0] - v_64[:, 1])
                    v_mono = v_mid

                v_low, bass_zi = scipy.signal.sosfilt(bass_sos, v_mono, zi=bass_zi)

                i_mono: np.ndarray | None = None
                if i_fh is not None and i_meta is not None:
                    need_i = n if i_meta.sample_rate == v_sr else max(1, round(n * i_meta.sample_rate / v_sr))
                    i_raw = i_fh.read(need_i, dtype="float32", always_2d=True)
                    if i_raw.shape[0] > 0:
                        i_sq_sum += float(np.sum(i_raw.astype(np.float64, copy=False) ** 2))
                        i_samples += i_raw.shape[0] * i_meta.channels
                        if i_meta.sample_rate != v_sr:
                            if i_raw.shape[1] == 1:
                                i_m = np.ascontiguousarray(i_raw[:, 0], dtype=np.float32)
                                i_2n = np.vstack([i_m, i_m])
                            else:
                                i_2n = np.ascontiguousarray(i_raw.T, dtype=np.float32)
                            res = resample_stereo(i_2n, i_meta.sample_rate, v_sr, target_len=n, error_cls=DiagnoseError)
                            i_mono = np.mean(res.astype(np.float64, copy=False), axis=0)
                        else:
                            i_mono = np.mean(i_raw.astype(np.float64, copy=False), axis=1)
                            if i_mono.size < n:
                                i_mono = np.pad(i_mono, (0, n - i_mono.size), mode="constant")
                    else:
                        i_mono = np.zeros(n, dtype=np.float64)

                frame_bounds: list[tuple[int, int]] = [(k * hop, (k + 1) * hop) for k in range(n // hop)]
                if (n % hop) > 0:
                    frame_bounds.append((n - (n % hop), n))

                for s0, s1 in frame_bounds:
                    total_frames += 1
                    seg_m = v_mono[s0:s1]
                    seg_e = float(np.sum(seg_m * seg_m))
                    if _rms_db(seg_e / max(1, s1 - s0)) > _ACTIVE_VOCAL_DBFS:
                        active_frames += 1
                        e_voc_active += seg_e
                        seg_low = v_low[s0:s1]
                        e_low_active += float(np.sum(seg_low * seg_low))
                        if v_side is not None:
                            seg_mid = v_mid[s0:s1]
                            seg_side = v_side[s0:s1]
                            e_mid_active += float(np.sum(seg_mid * seg_mid))
                            e_side_active += float(np.sum(seg_side * seg_side))
                        if i_mono is not None:
                            seg_i = i_mono[s0:s1]
                            e_inst_active += float(np.sum(seg_i * seg_i))
        finally:
            if i_fh is not None:
                i_fh.close()

    vocal_rms_dbfs = _rms_db(v_sq_sum / max(1, v_samples))
    inst_rms_dbfs = _rms_db(i_sq_sum / max(1, i_samples)) if i_samples > 0 else None
    active_ratio = active_frames / max(1, total_frames)

    snr_db: float | None = None
    if i_meta is not None and e_voc_active > _SILENCE_EPS:
        snr_db = 10.0 * math.log10(e_voc_active / max(e_inst_active, _SILENCE_EPS))

    is_mono = v_meta.channels == 1
    side_mid_ratio = 0.0 if (is_mono or e_mid_active <= _SILENCE_EPS) else math.sqrt(e_side_active / e_mid_active)
    side_mid_db = 20.0 * math.log10(max(side_mid_ratio, 1e-6)) if not is_mono else None

    bass_bleed_ratio = (e_low_active / e_voc_active) if e_voc_active > _SILENCE_EPS else 0.0
    bass_bleed_db = 10.0 * math.log10(max(bass_bleed_ratio, _SILENCE_EPS))

    wet_side_mid_ratio: float | None = None
    if vocals_wet_path is not None and vocals_wet_path.is_file():
        wet_side_mid_ratio, _ = _stream_side_mid_reverb_ratio(vocals_wet_path)

    flags: list[str] = []
    status = "ok"
    if active_ratio < 0.05:
        status = "fail"
        flags.append(f"near-silent vocal stem (active_ratio={active_ratio:.3f})")
    if snr_db is not None:
        if snr_db < -12.0:
            status = "fail"
            flags.append(f"very low vocal/instrumental SNR ({snr_db:.2f} dB)")
        elif snr_db < -3.0:
            status = _worst_status([status, "warn"])
            flags.append(f"low vocal/instrumental SNR ({snr_db:.2f} dB)")
    if not is_mono:
        if side_mid_ratio > 0.50:
            status = "fail"
            flags.append(f"heavy stereo reverb/width in vocals.wav (side/mid={side_mid_ratio:.3f})")
        elif side_mid_ratio > 0.28:
            status = _worst_status([status, "warn"])
            flags.append(f"elevated stereo reverb in vocals.wav (side/mid={side_mid_ratio:.3f})")
    if bass_bleed_ratio > 0.40:
        status = "fail"
        flags.append(f"severe <200 Hz bass bleed ({bass_bleed_ratio:.3f})")
    elif bass_bleed_ratio > 0.20:
        status = _worst_status([status, "warn"])
        flags.append(f"moderate <200 Hz bass bleed ({bass_bleed_ratio:.3f})")

    metrics: dict[str, Any] = {
        "duration_sec": _round_opt(v_meta.duration_sec, 3),
        "sample_rate": v_sr,
        "is_mono": is_mono,
        "vocal_rms_dbfs": _round_opt(vocal_rms_dbfs, 2),
        "vocal_active_ratio": _round_opt(active_ratio, 4),
        "instrumental_rms_dbfs": _round_opt(inst_rms_dbfs, 2),
        "vocal_instrumental_snr_db": _round_opt(snr_db, 2),
        "side_mid_reverb_ratio": _round_opt(side_mid_ratio, 4),
        "side_mid_reverb_db": _round_opt(side_mid_db, 2),
        "wet_side_mid_reverb_ratio": _round_opt(wet_side_mid_ratio, 4),
        "bass_bleed_ratio": _round_opt(bass_bleed_ratio, 4),
        "bass_bleed_db": _round_opt(bass_bleed_db, 2),
    }
    return StageScore(name="separation", index=1, status=status, metrics=metrics, flags=flags)


def _compute_subharmonic_ratios(
    vocals_path: Path,
    f0_track: list[float],
    hop_sec: float,
    voiced_indices: list[int],
) -> list[float]:
    """Measure narrowband E(f0/2)/E(f0) over <= 200 evenly spaced voiced frames via SoundFile seek."""
    cand = [i for i in voiced_indices if f0_track[i] >= _SUBHARMONIC_MIN_F0_HZ]
    if not cand:
        return []
    if len(cand) > _SUBHARMONIC_MAX_FRAMES:
        sel_pos = np.linspace(0, len(cand) - 1, _SUBHARMONIC_MAX_FRAMES, dtype=int)
        cand = [cand[int(p)] for p in sel_pos]

    meta = inspect_wav_file(vocals_path, error_cls=DiagnoseError, label="vocals.wav")
    sr = meta.sample_rate
    n_win = max(64, int(round(_SUBHARMONIC_WIN_SEC * sr)))
    if n_win % 2:
        n_win += 1
    half = n_win // 2
    win = scipy.signal.windows.hann(n_win, sym=False)
    n_idx = np.arange(n_win, dtype=np.float64)
    detune_factors = (0.97, 1.0, 1.03)

    ratios: list[float] = []
    with sf.SoundFile(str(meta.path), "r") as fh:
        for frame_i in cand:
            center = int(round(frame_i * hop_sec * sr))
            start = center - half
            end = center + half
            read_start = max(0, start)
            read_end = min(fh.frames, end)
            if read_end - read_start < 16:
                continue
            fh.seek(read_start)
            seg = fh.read(read_end - read_start, dtype="float32", always_2d=True)
            mono_seg = np.mean(seg, axis=1, dtype=np.float64)
            if mono_seg.size < n_win:
                pad_l = max(0, -start)
                pad_r = max(0, n_win - pad_l - mono_seg.size)
                mono_seg = np.pad(mono_seg, (pad_l, pad_r), mode="constant")[:n_win]

            xw = mono_seg * win
            if float(np.sum(xw * xw)) <= _SILENCE_EPS:
                continue
            f0_hz = float(f0_track[frame_i])

            e_f0 = 0.0
            e_half = 0.0
            for k in detune_factors:
                w_f0 = 2.0 * math.pi * (k * f0_hz) / sr
                w_half = 2.0 * math.pi * (k * 0.5 * f0_hz) / sr
                c_f0 = np.sum(xw * np.exp(-1j * w_f0 * n_idx))
                c_half = np.sum(xw * np.exp(-1j * w_half * n_idx))
                e_f0 = max(e_f0, float((c_f0.real * c_f0.real) + (c_f0.imag * c_f0.imag)))
                e_half = max(e_half, float((c_half.real * c_half.real) + (c_half.imag * c_half.imag)))

            ratios.append(e_half / max(e_f0, _SILENCE_EPS))
    return ratios


def diagnose_f0_body(
    analysis: VocalAnalysis | None,
    vocals_path: Path | None = None,
) -> StageScore:
    """Stage 2: Measure subharmonic ratio E(f0/2)/E(f0), octave jumps, and F0 vs LPC body agreement."""
    if analysis is None:
        return _skipped_stage("f0_body", "missing vocal_analysis.json")

    f0_track = analysis.frames.f0_hz or []
    hop_sec = analysis.frames.hop_samples / analysis.sample_rate
    voiced_indices = [i for i, f in enumerate(f0_track) if math.isfinite(f) and f > 0.0]

    octave_jumps = 0
    for a, b in zip(voiced_indices, voiced_indices[1:]):
        if (b - a) * hop_sec <= _OCTAVE_JUMP_MAX_GAP_SEC:
            if abs(math.log2(f0_track[b] / f0_track[a])) >= _OCTAVE_JUMP_MIN_OCT:
                octave_jumps += 1

    voiced_dur_min = (len(voiced_indices) * hop_sec) / 60.0
    jump_rate_per_min = (octave_jumps / voiced_dur_min) if voiced_dur_min > 1e-6 else 0.0

    sub_ratios: list[float] = []
    if vocals_path is not None and vocals_path.is_file() and voiced_indices:
        sub_ratios = _compute_subharmonic_ratios(vocals_path, f0_track, hop_sec, voiced_indices)

    sub_med = float(np.median(sub_ratios)) if sub_ratios else None
    sub_p90 = float(np.percentile(sub_ratios, 90)) if sub_ratios else None
    sub_flagged = (
        sum(1 for r in sub_ratios if r > _SUBHARMONIC_FLAG_RATIO) / len(sub_ratios)
        if sub_ratios
        else None
    )

    f0_body_female = estimate_body_mix(analysis.f0_median_hz, f0_hz=f0_track).female
    formant_scores: list[float] = []
    if analysis.formant_f3_hz is not None and analysis.formant_f3_hz > 0.0:
        formant_scores.append(
            max(0.0, min(1.0, (analysis.formant_f3_hz - BODY_F3_MALE_HZ) / (BODY_F3_FEMALE_HZ - BODY_F3_MALE_HZ)))
        )
    if analysis.formant_f4_hz is not None and analysis.formant_f4_hz > 0.0:
        formant_scores.append(
            max(0.0, min(1.0, (analysis.formant_f4_hz - BODY_F4_MALE_HZ) / (BODY_F4_FEMALE_HZ - BODY_F4_MALE_HZ)))
        )
    formant_body_female = (sum(formant_scores) / len(formant_scores)) if formant_scores else None
    body_diff = abs(f0_body_female - formant_body_female) if formant_body_female is not None else None

    flags: list[str] = []
    status = "ok"
    if analysis.voiced_ratio < 0.02:
        status = "fail"
        flags.append(f"near-zero voiced_ratio ({analysis.voiced_ratio:.3f})")
    elif analysis.voiced_ratio < 0.10:
        status = _worst_status([status, "warn"])
        flags.append(f"low voiced_ratio ({analysis.voiced_ratio:.3f})")

    if sub_flagged is not None:
        if sub_flagged > 0.40:
            status = "fail"
            flags.append(f"widespread subharmonic energy E(f0/2)>0.85*E(f0) ({sub_flagged * 100:.1f}%)")
        elif sub_flagged > 0.15:
            status = _worst_status([status, "warn"])
            flags.append(f"elevated subharmonic energy ({sub_flagged * 100:.1f}%)")

    if octave_jumps >= 25:
        status = "fail"
        flags.append(f"frequent octave jumps ({octave_jumps})")
    elif octave_jumps >= 5:
        status = _worst_status([status, "warn"])
        flags.append(f"residual octave jumps ({octave_jumps})")

    if body_diff is not None and body_diff > 0.35:
        status = _worst_status([status, "warn"])
        flags.append(
            f"F0/formant body disagreement (f0_female={f0_body_female:.2f}, formant_female={formant_body_female:.2f})"
        )

    metrics: dict[str, Any] = {
        "voiced_ratio": _round_opt(analysis.voiced_ratio, 4),
        "f0_min_hz": _round_opt(analysis.f0_min_hz, 2),
        "f0_median_hz": _round_opt(analysis.f0_median_hz, 2),
        "f0_p10_hz": _round_opt(analysis.f0_p10_hz, 2),
        "f0_p90_hz": _round_opt(analysis.f0_p90_hz, 2),
        "f0_max_hz": _round_opt(analysis.f0_max_hz, 2),
        "vibrato_rate_hz": _round_opt(analysis.vibrato_rate_hz, 2),
        "vibrato_depth_cents": _round_opt(analysis.vibrato_depth_cents, 1),
        "formant_f3_hz": _round_opt(analysis.formant_f3_hz, 1),
        "formant_f4_hz": _round_opt(analysis.formant_f4_hz, 1),
        "suggested_body_female": _round_opt(analysis.suggested_body.female, 3),
        "f0_body_female": _round_opt(f0_body_female, 3),
        "formant_body_female": _round_opt(formant_body_female, 3),
        "body_agreement_diff": _round_opt(body_diff, 3),
        "octave_jump_count": octave_jumps,
        "octave_jump_rate_per_min": _round_opt(jump_rate_per_min, 2),
        "subharmonic_sampled_frames": len(sub_ratios),
        "subharmonic_ratio_median": _round_opt(sub_med, 4),
        "subharmonic_ratio_p90": _round_opt(sub_p90, 4),
        "subharmonic_flagged_ratio": _round_opt(sub_flagged, 4),
    }
    return StageScore(name="f0_body", index=2, status=status, metrics=metrics, flags=flags)


def parse_tele_file(tele_path: Path) -> tuple[int, int, int, int, int, np.ndarray]:
    """Parse a CHTL v1 telemetry file and return (sr, hop, n_artic, n_ph, n_or, or_areas)."""
    resolved = _validate_input_file(tele_path)
    raw = resolved.read_bytes()
    if len(raw) < _CHTL_HEADER_BYTES:
        raise DiagnoseError(f"telemetry file too small ({len(raw)} bytes): {tele_path}")
    if raw[:4] != _CHTL_MAGIC:
        raise DiagnoseError(f"invalid .tele magic {raw[:4]!r} in {tele_path}")

    version, sr, hop, frame_count, floats_per_frame, n_artic, n_ph, n_or, _n_scope = struct.unpack(
        "<9I", raw[4:40]
    )
    if version != _CHTL_VERSION:
        raise DiagnoseError(f"unsupported CHTL version {version} in {tele_path}")
    if sr <= 0 or hop <= 0 or floats_per_frame <= 0:
        raise DiagnoseError(f"invalid CHTL header dimensions in {tele_path}")

    expected_bytes = _CHTL_HEADER_BYTES + frame_count * floats_per_frame * 4
    if len(raw) != expected_bytes:
        raise DiagnoseError(
            f"telemetry payload size mismatch in {tele_path}: expected {expected_bytes} bytes, got {len(raw)}"
        )

    if frame_count == 0 or n_or == 0:
        return sr, hop, n_artic, n_ph, n_or, np.zeros((0, n_or), dtype=np.float32)

    data = np.frombuffer(raw, dtype="<f4", offset=_CHTL_HEADER_BYTES).reshape(frame_count, floats_per_frame)
    or_start = 11 + n_artic + n_ph
    or_end = or_start + n_or
    if or_end > floats_per_frame:
        raise DiagnoseError(f"CHTL or_areas slice [{or_start}:{or_end}] exceeds floats_per_frame={floats_per_frame}")
    or_areas = np.array(data[:, or_start:or_end], dtype=np.float32, copy=True)
    return sr, hop, n_artic, n_ph, n_or, or_areas


def _compute_streamed_rms_envelope(wav_path: Path, hop_sec: float = _ENV_HOP_SEC) -> tuple[np.ndarray, int]:
    """Stream a WAV file into a 1-D linear RMS envelope at hop_sec resolution."""
    meta = inspect_wav_file(wav_path, error_cls=DiagnoseError, label=wav_path.name)
    hop = max(1, int(round(hop_sec * meta.sample_rate)))
    block_frames = max(hop, (_STREAM_BLOCK_FRAMES // hop) * hop)
    chunks: list[np.ndarray] = []
    with sf.SoundFile(str(meta.path), "r") as fh:
        for blk in fh.blocks(blocksize=block_frames, dtype="float32", always_2d=True):
            mono = np.mean(blk.astype(np.float64, copy=False), axis=1)
            n_full = mono.size // hop
            if n_full > 0:
                rms = np.sqrt(np.mean(mono[: n_full * hop].reshape(n_full, hop) ** 2, axis=1))
                chunks.append(rms)
            rem = mono.size - n_full * hop
            if rem > 0:
                chunks.append(np.array([float(np.sqrt(np.mean(mono[n_full * hop :] ** 2)))], dtype=np.float64))
    env = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float64)
    return env, meta.sample_rate


def _roundtrip_dry_ctc_confidences(
    dry_mono: np.ndarray,
    dry_sr: int,
    alignment: LyricsAlignment,
    *,
    models_dir: str | Path | None,
    num_threads: int,
) -> tuple[list[float] | None, str | None]:
    """Run windowed Wav2Vec2 CTC alignment on chimera_dry.wav and return per-word dry_conf."""
    lang = alignment.language
    if lang not in DEFAULT_ALIGN_MODELS or not alignment.words:
        return None, None
    model_id = DEFAULT_ALIGN_MODELS[lang]
    try:
        model_dir = verify_model(model_id, models_dir=models_dir, verify_hashes=False)
    except ModelError as exc:
        return None, f"round-trip CTC skipped: {exc}"

    vocab, blank_id, word_delim_id, model_sr, do_normalize = _load_bundle_metadata(model_dir)
    is_upper = ("A" in vocab) and ("a" not in vocab)
    dry_model = resample_mono(dry_mono, dry_sr, model_sr, error_cls=DiagnoseError)
    dry_dur = dry_mono.size / float(dry_sr)

    log_probs = score_ctc_emissions(
        dry_model,
        model_dir,
        do_normalize=do_normalize,
        num_threads=num_threads,
        chunk_sec=DEFAULT_CHUNK_SEC,
        overlap_sec=DEFAULT_OVERLAP_SEC,
    )
    del dry_model

    frame_dur = dry_dur / log_probs.shape[0]
    groups: list[list[tuple[int, Any]]] = []
    for idx, word in enumerate(alignment.words):
        if word.start_sec >= dry_dur:
            continue
        if not groups:
            groups.append([(idx, word)])
            continue
        prev = groups[-1][-1][1]
        first = groups[-1][0][1]
        gap = max(0.0, word.start_sec - prev.end_sec)
        span = word.end_sec - first.start_sec
        if gap > _RT_GROUP_GAP_SEC or (word.line_index != prev.line_index and gap >= _RT_LINE_GAP_SEC) or span > _RT_MAX_WINDOW_SEC:
            groups.append([(idx, word)])
        else:
            groups[-1].append((idx, word))

    window_targets: list[tuple[AlignmentWindow, list[TargetWord]]] = []
    matched_indices: list[int] = []
    for grp in groups:
        t_list: list[TargetWord] = []
        for orig_idx, w in grp:
            norm, tids = _normalize_word_chars(w.text, vocab, is_upper=is_upper)
            if not tids:
                norm, tids = _normalize_word_chars(w.normalized, vocab, is_upper=is_upper)
            if tids:
                t_list.append(TargetWord(text=w.text, normalized=norm, token_ids=tids, line_index=w.line_index))
                matched_indices.append(orig_idx)
        if t_list:
            w_start = max(0.0, grp[0][1].start_sec)
            w_end = min(dry_dur, max(w_start, grp[-1][1].end_sec))
            window_targets.append((AlignmentWindow(text="", start_sec=w_start, end_sec=w_end), t_list))

    if not window_targets:
        del log_probs
        gc.collect()
        return None, "round-trip CTC skipped: no alignable tokens"

    try:
        dry_aligned = ctc_forced_align_windowed(
            log_probs,
            window_targets,
            blank_id=blank_id,
            frame_duration_sec=frame_dur,
            duration_sec=dry_dur,
            word_delim_id=word_delim_id,
            window_pad_sec=_RT_WINDOW_PAD_SEC,
        )
    except Exception as exc:
        del log_probs
        gc.collect()
        return None, f"round-trip CTC alignment failed: {exc}"

    del log_probs
    gc.collect()

    out_confs: list[float] = [0.0] * len(alignment.words)
    for orig_idx, dw in zip(matched_indices, dry_aligned, strict=True):
        out_confs[orig_idx] = float(dw.confidence)
    return out_confs, None


def diagnose_synthesis(
    dry_path: Path | None,
    *,
    vocals_path: Path | None = None,
    alignment: LyricsAlignment | None = None,
    analysis: VocalAnalysis | None = None,
    song_ir: SongIR | None = None,
    tele_path: Path | None = None,
    vowel_spans: list[tuple[float, float]] | None = None,
    models_dir: str | Path | None = None,
    num_threads: int = 2,
    skip_ctc: bool = False,
    skip_f0: bool = False,
) -> StageScore:
    """Stage 7: Measure dry round-trip CTC confidence, swallowed words, .tele seal %, env r(0), and F0 RMSE."""
    if dry_path is None or not dry_path.is_file():
        return _skipped_stage("synthesis", "missing chimera_dry.wav")

    dry_meta = inspect_wav_file(dry_path, error_cls=DiagnoseError, label="chimera_dry.wav")
    dry_mono, dry_sr = read_wav_mono(dry_meta.path, error_cls=DiagnoseError, label="chimera_dry.wav")
    flags: list[str] = []

    words_src: list[Any] = (
        list(alignment.words)
        if alignment is not None
        else (list(song_ir.words) if song_ir is not None else [])
    )
    dry_rms_per_word: list[float] = []
    swallowed_indices: list[int] = []
    for idx, w in enumerate(words_src):
        s_i = max(0, min(dry_mono.size - 1, int(math.floor(w.start_sec * dry_sr))))
        e_i = min(dry_mono.size, max(s_i + 1, int(math.ceil(w.end_sec * dry_sr))))
        seg = dry_mono[s_i:e_i].astype(np.float64, copy=False)
        w_db = _rms_db(float(np.mean(seg * seg)))
        dry_rms_per_word.append(w_db)
        if w_db < _SWALLOWED_WORD_DBFS:
            swallowed_indices.append(idx)

    swallowed_count = len(swallowed_indices) if words_src else None
    swallowed_rate = (swallowed_count / len(words_src)) if (swallowed_count is not None and words_src) else None

    dry_confs: list[float] | None = None
    if not skip_ctc and alignment is not None:
        dry_confs, ctc_flag = _roundtrip_dry_ctc_confidences(
            dry_mono,
            dry_sr,
            alignment,
            models_dir=models_dir,
            num_threads=num_threads,
        )
        if ctc_flag:
            flags.append(ctc_flag)

    mean_voc_conf: float | None = None
    mean_dry_conf: float | None = None
    dry_to_voc_ratio: float | None = None
    dry_p10: float | None = None
    dry_p50: float | None = None
    dry_p90: float | None = None
    worst_words: list[dict[str, Any]] = []
    if dry_confs is not None and alignment is not None and alignment.words:
        voc_confs = [w.confidence for w in alignment.words]
        mean_voc_conf = float(np.mean(voc_confs))
        mean_dry_conf = float(np.mean(dry_confs))
        dry_to_voc_ratio = mean_dry_conf / max(mean_voc_conf, 1e-6)
        dry_p10, dry_p50, dry_p90 = (float(x) for x in np.percentile(dry_confs, [10, 50, 90]))
        rows = [
            {
                "index": idx,
                "start_sec": round(w.start_sec, 3),
                "end_sec": round(w.end_sec, 3),
                "char_len": sum(1 for ch in w.normalized if ch.isalpha()) or len(w.normalized),
                "voc_conf": round(w.confidence, 4),
                "dry_conf": round(dry_confs[idx], 4),
                "dry_rms_dbfs": round(dry_rms_per_word[idx], 2),
            }
            for idx, w in enumerate(alignment.words)
        ]
        worst_words = sorted(rows, key=lambda r: (r["dry_conf"], r["dry_rms_dbfs"]))[:_MAX_WORST_WORDS]

    tele_present = tele_path is not None and tele_path.is_file()
    airway_sealed_pct: float | None = None
    airway_sealed_frames: int | None = None
    total_vowel_frames: int | None = None
    tele_frames: int | None = None
    if tele_present and tele_path is not None:
        t_sr, t_hop, _n_a, _n_p, _n_o, or_areas = parse_tele_file(tele_path)
        tele_frames = int(or_areas.shape[0])
        if vowel_spans and tele_frames > 0:
            t_times = np.arange(tele_frames, dtype=np.float64) * (t_hop / float(t_sr))
            in_vowel = np.zeros(tele_frames, dtype=bool)
            for vs, ve in vowel_spans:
                lo = int(np.searchsorted(t_times, vs, side="left"))
                hi = int(np.searchsorted(t_times, ve, side="right"))
                if hi > lo:
                    in_vowel[lo:hi] = True
            total_vowel_frames = int(np.sum(in_vowel))
            if total_vowel_frames > 0:
                min_area = np.min(or_areas[in_vowel], axis=1)
                airway_sealed_frames = int(np.sum(min_area < _AIRWAY_SEALED_AREA_CM2))
                airway_sealed_pct = (airway_sealed_frames / total_vowel_frames) * 100.0
            else:
                airway_sealed_frames = 0
                airway_sealed_pct = 0.0

    envelope_r0: float | None = None
    if vocals_path is not None and vocals_path.is_file():
        voc_env, _ = _compute_streamed_rms_envelope(vocals_path, hop_sec=_ENV_HOP_SEC)
        hop_dry = max(1, int(round(_ENV_HOP_SEC * dry_sr)))
        n_full_d = dry_mono.size // hop_dry
        if n_full_d > 0:
            dry_env = np.sqrt(np.mean(dry_mono[: n_full_d * hop_dry].astype(np.float64).reshape(n_full_d, hop_dry) ** 2, axis=1))
        else:
            dry_env = np.zeros(0, dtype=np.float64)
        n_env = min(voc_env.size, dry_env.size)
        if n_env >= 2:
            v_e = voc_env[:n_env] - float(np.mean(voc_env[:n_env]))
            d_e = dry_env[:n_env] - float(np.mean(dry_env[:n_env]))
            denom = math.sqrt(float(np.sum(v_e * v_e)) * float(np.sum(d_e * d_e)))
            envelope_r0 = (float(np.sum(v_e * d_e)) / denom) if denom > _SILENCE_EPS else 0.0

    f0_rmse_cents: float | None = None
    f0_median_abs_cents: float | None = None
    f0_rmse_hz: float | None = None
    f0_compared_frames: int | None = None
    ref_tracks = song_ir.frames if (song_ir is not None and song_ir.frames is not None and song_ir.frames.f0_hz) else (
        analysis.frames if (analysis is not None and analysis.frames.f0_hz) else None
    )
    if not skip_f0 and ref_tracks is not None and ref_tracks.f0_hz:
        ref_sr = song_ir.sample_rate if (song_ir is not None and song_ir.frames is ref_tracks) else analysis.sample_rate  # type: ignore[union-attr]
        ref_f0 = np.asarray(ref_tracks.f0_hz, dtype=np.float64)
        hop_sec = ref_tracks.hop_samples / float(ref_sr)
        t_grid = np.arange(ref_f0.size, dtype=np.float64) * hop_sec

        dry_16k = resample_mono(dry_mono, dry_sr, SWIFT_F0_SR, error_cls=DiagnoseError)
        pitch_res = detect_f0_streamed(dry_16k, fmin=DEFAULT_FMIN_HZ, fmax=DEFAULT_FMAX_HZ, num_threads=num_threads)
        del dry_16k
        if len(pitch_res.timestamps) > 0:
            cleaned = clean_raw_f0_track(
                pitch_res.timestamps,
                pitch_res.pitch_hz,
                pitch_res.confidence,
                fmin=DEFAULT_FMIN_HZ,
                fmax=DEFAULT_FMAX_HZ,
                confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
            )
            dry_f0_grid, _, dry_voiced_grid = resample_f0_to_grid(
                pitch_res.timestamps,
                pitch_res.pitch_hz,
                pitch_res.confidence,
                t_grid,
                fmin=DEFAULT_FMIN_HZ,
                fmax=DEFAULT_FMAX_HZ,
                confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
                cleaned=cleaned,
            )
            both = dry_voiced_grid & np.isfinite(ref_f0) & (ref_f0 > 0.0) & (dry_f0_grid > 0.0)
            f0_compared_frames = int(np.sum(both))
            if f0_compared_frames > 0:
                err_cents = 1200.0 * np.log2(dry_f0_grid[both] / ref_f0[both])
                err_hz = dry_f0_grid[both] - ref_f0[both]
                f0_rmse_cents = float(np.sqrt(np.mean(err_cents * err_cents)))
                f0_median_abs_cents = float(np.median(np.abs(err_cents)))
                f0_rmse_hz = float(np.sqrt(np.mean(err_hz * err_hz)))

    del dry_mono
    gc.collect()

    status = "ok"
    if swallowed_rate is not None:
        if swallowed_rate > 0.25:
            status = "fail"
            flags.append(f"high swallowed-word rate ({swallowed_count}/{len(words_src)} < {_SWALLOWED_WORD_DBFS:.0f} dBFS)")
        elif swallowed_rate > 0.08:
            status = _worst_status([status, "warn"])
            flags.append(f"swallowed words ({swallowed_count}/{len(words_src)} < {_SWALLOWED_WORD_DBFS:.0f} dBFS)")

    if dry_to_voc_ratio is not None:
        if dry_to_voc_ratio < 0.40:
            status = "fail"
            flags.append(f"severe round-trip CTC drop (dry/voc={dry_to_voc_ratio:.3f})")
        elif dry_to_voc_ratio < 0.65:
            status = _worst_status([status, "warn"])
            flags.append(f"low round-trip CTC ratio (dry/voc={dry_to_voc_ratio:.3f})")

    if airway_sealed_pct is not None and airway_sealed_pct > 15.0:
        status = _worst_status([status, "warn"])
        flags.append(f"airway sealed during {airway_sealed_pct:.1f}% of vowel frames")

    if envelope_r0 is not None:
        if envelope_r0 < 0.30:
            status = "fail"
            flags.append(f"very low envelope correlation r(0)={envelope_r0:.3f}")
        elif envelope_r0 < 0.55:
            status = _worst_status([status, "warn"])
            flags.append(f"weak envelope correlation r(0)={envelope_r0:.3f}")

    if f0_rmse_cents is not None and f0_rmse_cents > 150.0:
        status = _worst_status([status, "warn"])
        flags.append(f"high F0 tracking RMSE ({f0_rmse_cents:.1f} cents)")

    metrics: dict[str, Any] = {
        "duration_sec": _round_opt(dry_meta.duration_sec, 3),
        "word_count": len(words_src) if words_src else None,
        "swallowed_word_count": swallowed_count,
        "swallowed_word_rate": _round_opt(swallowed_rate, 4),
        "swallowed_word_indices": swallowed_indices[:_MAX_STORED_ITEMS] if words_src else None,
        "mean_voc_conf": _round_opt(mean_voc_conf, 4),
        "mean_dry_conf": _round_opt(mean_dry_conf, 4),
        "dry_to_voc_conf_ratio": _round_opt(dry_to_voc_ratio, 4),
        "dry_conf_p10": _round_opt(dry_p10, 4),
        "dry_conf_p50": _round_opt(dry_p50, 4),
        "dry_conf_p90": _round_opt(dry_p90, 4),
        "worst_words": worst_words if worst_words else None,
        "tele_present": tele_present,
        "tele_frame_count": tele_frames,
        "total_vowel_frames": total_vowel_frames,
        "airway_sealed_vowel_frames": airway_sealed_frames,
        "airway_sealed_vowel_pct": _round_opt(airway_sealed_pct, 2),
        "envelope_r0": _round_opt(envelope_r0, 4),
        "f0_compared_frames": f0_compared_frames,
        "f0_rmse_cents": _round_opt(f0_rmse_cents, 2),
        "f0_median_abs_cents": _round_opt(f0_median_abs_cents, 2),
        "f0_rmse_hz": _round_opt(f0_rmse_hz, 2),
    }
    return StageScore(name="synthesis", index=7, status=status, metrics=metrics, flags=flags)


def _read_stereo_matched(path: Path, target_sr: int, target_len: int | None = None) -> tuple[np.ndarray, int]:
    """Read a WAV as (N, 2) float32 stereo, optionally matching sample rate and frame count."""
    meta = inspect_wav_file(path, error_cls=DiagnoseError, label=path.name)
    raw, sr = read_wav_frames(meta.path, error_cls=DiagnoseError, label=path.name)
    if raw.shape[1] == 1:
        stereo_2n = np.vstack([raw[:, 0], raw[:, 0]])
    else:
        stereo_2n = np.ascontiguousarray(raw.T, dtype=np.float32)
    del raw
    if sr != target_sr or (target_len is not None and stereo_2n.shape[1] != target_len):
        if sr != target_sr:
            stereo_2n = resample_stereo(stereo_2n, sr, target_sr, target_len=target_len, error_cls=DiagnoseError)
            sr = target_sr
        elif target_len is not None:
            if stereo_2n.shape[1] > target_len:
                stereo_2n = stereo_2n[:, :target_len]
            else:
                stereo_2n = np.pad(stereo_2n, ((0, 0), (0, target_len - stereo_2n.shape[1])), mode="constant")
    out = np.ascontiguousarray(stereo_2n.T, dtype=np.float32)
    del stereo_2n
    return out, sr


def _project_instrumental_inplace(cover_stereo: np.ndarray, inst_stereo: np.ndarray, sample_rate: int) -> None:
    """In-place 2-band zero-phase instrumental projection: inst<-inst_est, cover<-vocal_est."""
    n = cover_stereo.shape[0]
    nyq = 0.5 * float(sample_rate)
    hi = min(_MIX_BAND_HIGH_HZ, nyq * 0.95)
    use_two_band = n >= 32 and _MIX_BAND_LOW_HZ < hi

    if not use_two_band:
        for pos in range(0, n, _MIX_PROJ_BLOCK_FRAMES):
            end = min(n, pos + _MIX_PROJ_BLOCK_FRAMES)
            c = cover_stereo[pos:end].astype(np.float64, copy=False)
            x = inst_stereo[pos:end].astype(np.float64, copy=False)
            xx = float(np.sum(x * x))
            alpha = max(0.0, min(_MIX_PROJ_MAX_GAIN, float(np.sum(c * x)) / xx)) if xx > 1e-10 else 0.0
            est = alpha * x
            inst_stereo[pos:end] = est.astype(np.float32, copy=False)
            cover_stereo[pos:end] = (c - est).astype(np.float32, copy=False)
        return

    sos = scipy.signal.butter(2, [_MIX_BAND_LOW_HZ / nyq, hi / nyq], btype="bandpass", output="sos")
    r_max = max(float(np.max(np.abs(np.roots(row[3:6])))) for row in sos)
    pad = min(
        n,
        _MIX_PROJ_MAX_HALO_SAMPLES,
        max(256, int(math.ceil(math.log(1e-9) / math.log(max(min(r_max, 0.99999), 1e-9))))),
    )

    prev_halo: np.ndarray | None = None
    for pos in range(0, n, _MIX_PROJ_BLOCK_FRAMES):
        end = min(n, pos + _MIX_PROJ_BLOCK_FRAMES)
        hi_idx = min(n, end + pad)
        curr_and_post = inst_stereo[pos:hi_idx]
        if prev_halo is not None and prev_halo.shape[0] > 0:
            ext = np.concatenate((prev_halo, curr_and_post), axis=0)
            inner_off = prev_halo.shape[0]
        else:
            ext = curr_and_post
            inner_off = 0

        next_halo = inst_stereo[max(0, end - pad) : end].copy()
        blk_len = end - pos
        x_blk = ext[inner_off : inner_off + blk_len].astype(np.float64, copy=False)
        m_blk = scipy.signal.sosfiltfilt(sos, ext.astype(np.float64, copy=False), axis=0)[
            inner_off : inner_off + blk_len
        ]
        r_blk = x_blk - m_blk
        c_blk = cover_stereo[pos:end].astype(np.float64, copy=False)

        rr = float(np.sum(r_blk * r_blk))
        mm = float(np.sum(m_blk * m_blk))
        rm = float(np.sum(r_blk * m_blk))
        cr = float(np.sum(c_blk * r_blk))
        cm = float(np.sum(c_blk * m_blk))
        det = rr * mm - rm * rm

        if (rr + mm) <= 1e-10:
            alpha_r = alpha_m = 0.0
        elif min(rr, mm) < 1e-6 * (rr + mm) or abs(det) <= 1e-9 * rr * mm:
            xx = rr + mm + 2.0 * rm
            alpha = max(0.0, min(_MIX_PROJ_MAX_GAIN, (cr + cm) / max(xx, 1e-12))) if xx > 1e-10 else 0.0
            alpha_r = alpha_m = alpha
        else:
            alpha_r = max(0.0, min(_MIX_PROJ_MAX_GAIN, (cr * mm - cm * rm) / det))
            alpha_m = max(0.0, min(_MIX_PROJ_MAX_GAIN, (cm * rr - cr * rm) / det))

        est = alpha_r * r_blk + alpha_m * m_blk
        inst_stereo[pos:end] = est.astype(np.float32, copy=False)
        cover_stereo[pos:end] = (c_blk - est).astype(np.float32, copy=False)
        prev_halo = next_halo


def diagnose_mix(
    cover_path: Path | None,
    vocals_path: Path | None = None,
    instrumental_path: Path | None = None,
) -> StageScore:
    """Stage 8: Measure stereo-vs-stereo vocal-to-instrumental LUFS delta vs original stems."""
    if cover_path is None or not cover_path.is_file():
        return _skipped_stage("mix", "missing cover.wav")

    cover_meta = inspect_wav_file(cover_path, error_cls=DiagnoseError, label="cover.wav")
    cover_stereo, sr = _read_stereo_matched(cover_meta.path, cover_meta.sample_rate)
    cover_lufs = measure_lufs(cover_stereo, sr)
    cover_peak = float(np.max(np.abs(cover_stereo))) if cover_stereo.size > 0 else 0.0
    cover_peak_dbfs = 20.0 * math.log10(max(cover_peak, 1e-6))

    orig_vocal_lufs: float | None = None
    orig_inst_lufs: float | None = None
    orig_delta: float | None = None
    cover_vocal_lufs_est: float | None = None
    cover_inst_lufs_est: float | None = None
    cover_delta: float | None = None
    delta_error: float | None = None

    has_voc = vocals_path is not None and vocals_path.is_file()
    has_inst = instrumental_path is not None and instrumental_path.is_file()
    if has_voc and has_inst and vocals_path is not None and instrumental_path is not None:
        voc_stereo, _ = _read_stereo_matched(vocals_path, sr, target_len=cover_stereo.shape[0])
        orig_vocal_lufs = measure_lufs(voc_stereo, sr)
        del voc_stereo

        inst_stereo, _ = _read_stereo_matched(instrumental_path, sr, target_len=cover_stereo.shape[0])
        orig_inst_lufs = measure_lufs(inst_stereo, sr)
        if orig_vocal_lufs is not None and orig_inst_lufs is not None:
            orig_delta = orig_vocal_lufs - orig_inst_lufs

        _project_instrumental_inplace(cover_stereo, inst_stereo, sr)
        cover_inst_lufs_est = measure_lufs(inst_stereo, sr)
        del inst_stereo
        cover_vocal_lufs_est = measure_lufs(cover_stereo, sr)
        if cover_vocal_lufs_est is not None and cover_inst_lufs_est is not None:
            cover_delta = cover_vocal_lufs_est - cover_inst_lufs_est
        if cover_delta is not None and orig_delta is not None:
            delta_error = cover_delta - orig_delta

    del cover_stereo
    gc.collect()

    flags: list[str] = []
    status = "ok"
    if cover_lufs is None:
        status = "fail"
        flags.append("cover.wav is silent (no measurable LUFS)")
    if delta_error is not None:
        if abs(delta_error) > 5.0:
            status = "fail"
            flags.append(f"severe vocal/instrumental balance error ({delta_error:+.2f} LU)")
        elif abs(delta_error) > 2.0:
            status = _worst_status([status, "warn"])
            flags.append(f"vocal/instrumental balance offset ({delta_error:+.2f} LU)")
    if cover_peak_dbfs > -0.2:
        status = _worst_status([status, "warn"])
        flags.append(f"high cover peak ({cover_peak_dbfs:.2f} dBFS)")

    metrics: dict[str, Any] = {
        "cover_lufs": _round_opt(cover_lufs, 2),
        "cover_peak_dbfs": _round_opt(cover_peak_dbfs, 2),
        "orig_vocal_lufs": _round_opt(orig_vocal_lufs, 2),
        "orig_inst_lufs": _round_opt(orig_inst_lufs, 2),
        "orig_vocal_to_inst_lufs_delta": _round_opt(orig_delta, 2),
        "cover_vocal_lufs_est": _round_opt(cover_vocal_lufs_est, 2),
        "cover_inst_lufs_est": _round_opt(cover_inst_lufs_est, 2),
        "cover_vocal_to_inst_lufs_delta": _round_opt(cover_delta, 2),
        "vocal_to_inst_delta_error_lu": _round_opt(delta_error, 2),
    }
    return StageScore(name="mix", index=8, status=status, metrics=metrics, flags=flags)


def _load_optional_artifact(path: Path, loader: Callable[[Path], Any], label: str) -> Any | None:
    if not path.is_file():
        return None
    try:
        resolved = _validate_input_file(path)
        return loader(resolved)
    except (IngestError, OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError, KeyError) as exc:
        raise DiagnoseError(f"failed to load {label} ({path}): {exc}") from exc


def diagnose_work_dir(
    work_dir: str | Path,
    *,
    language: str | None = None,
    models_dir: str | Path | None = None,
    num_threads: int = 2,
    skip_ctc: bool = False,
    skip_f0: bool = False,
) -> DiagnoseReport:
    """Run the full 8-stage offline diagnostic scorecard over a pipeline work directory."""
    t0 = time.monotonic()
    if isinstance(num_threads, bool) or not isinstance(num_threads, int) or not (1 <= num_threads <= 4):
        raise ValueError(f"num_threads must be an integer in 1..4, got {num_threads!r}")

    if language is not None:
        norm_lang = language.strip().lower()
        if norm_lang not in SUPPORTED_G2P_LANGUAGES:
            raise ValueError(
                f"unsupported language {language!r}; expected one of: {', '.join(sorted(SUPPORTED_G2P_LANGUAGES))}"
            )
        language = norm_lang

    root = Path(work_dir).expanduser()
    if not root.exists() or not root.is_dir():
        raise DiagnoseError(f"work directory does not exist: {root}")
    root = root.resolve(strict=True)

    vocals_path = root / "vocals.wav"
    vocals_wet_path = root / "vocals_wet.wav"
    inst_path = root / "instrumental.wav"
    dry_path = root / "chimera_dry.wav"
    tele_path = root / "chimera.tele"
    cover_path = root / "cover.wav"

    analysis = _load_optional_artifact(root / "vocal_analysis.json", load_vocal_analysis, "vocal_analysis.json")
    transcript = _load_optional_artifact(root / "transcript.json", load_transcript, "transcript.json")
    alignment = _load_optional_artifact(root / "alignment.json", load_alignment, "alignment.json")
    song_ir = _load_optional_artifact(root / "song_ir.json", load_song_ir, "song_ir.json")

    resolved_lang: str | None = language
    if resolved_lang is None and alignment is not None and alignment.language in SUPPORTED_G2P_LANGUAGES:
        resolved_lang = alignment.language
    if resolved_lang is None and song_ir is not None and song_ir.language in SUPPORTED_G2P_LANGUAGES:
        resolved_lang = song_ir.language
    if resolved_lang is None and transcript is not None:
        cand = transcript.detected_language or transcript.language
        if cand in SUPPORTED_G2P_LANGUAGES:
            resolved_lang = cand

    s1 = diagnose_separation(
        vocals_path if vocals_path.is_file() else None,
        inst_path if inst_path.is_file() else None,
        vocals_wet_path if vocals_wet_path.is_file() else None,
    )
    s2 = diagnose_f0_body(analysis, vocals_path if vocals_path.is_file() else None)
    s3 = diagnose_asr(
        transcript,
        alignment,
        analysis,
        vocals_path if vocals_path.is_file() else None,
        language=resolved_lang,
        models_dir=models_dir,
        num_threads=num_threads,
        skip_ctc=skip_ctc,
    )
    s4 = diagnose_alignment(alignment, analysis)
    s5 = diagnose_g2p(
        alignment,
        song_ir,
        analysis,
        language=resolved_lang,
        models_dir=models_dir,
    )
    s6, vowel_spans = diagnose_planner(song_ir, analysis, alignment)
    s7 = diagnose_synthesis(
        dry_path if dry_path.is_file() else None,
        vocals_path=vocals_path if vocals_path.is_file() else None,
        alignment=alignment,
        analysis=analysis,
        song_ir=song_ir,
        tele_path=tele_path if tele_path.is_file() else None,
        vowel_spans=vowel_spans,
        models_dir=models_dir,
        num_threads=num_threads,
        skip_ctc=skip_ctc,
        skip_f0=skip_f0,
    )
    s8 = diagnose_mix(
        cover_path if cover_path.is_file() else None,
        vocals_path if vocals_path.is_file() else None,
        inst_path if inst_path.is_file() else None,
    )

    stages = {st.name: st for st in (s1, s2, s3, s4, s5, s6, s7, s8)}
    overall = _worst_status([st.status for st in stages.values()])
    report = DiagnoseReport(
        work_dir=str(root),
        language=resolved_lang,
        overall_status=overall,
        stages=stages,
        elapsed_sec=time.monotonic() - t0,
    )
    report.validate()
    return report
