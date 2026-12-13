"""Shared WAV header validation, frame loading, and polyphase resampling helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.signal
import soundfile as sf

from chimera_cover.ingest import IngestError, _validate_input_file
from chimera_cover.ir import MAX_DURATION_SEC, MAX_SAMPLE_RATE, MIN_SAMPLE_RATE


@dataclass(frozen=True, slots=True)
class WavMetadata:
    """Validated metadata from a local mono or stereo WAV header."""

    path: Path
    sample_rate: int
    channels: int
    frames: int
    duration_sec: float


def _format_audio_error(message: str, label: str | None) -> str:
    return f"{label}: {message}" if label else message


def inspect_wav_file(
    audio_path: str | Path,
    *,
    max_duration_sec: float = MAX_DURATION_SEC,
    error_cls: type[Exception] = ValueError,
    label: str | None = None,
) -> WavMetadata:
    """Validate path and WAV header metadata before loading frames or models."""
    if isinstance(max_duration_sec, bool) or not math.isfinite(max_duration_sec) or max_duration_sec <= 0.0:
        raise ValueError(f"max_duration_sec must be positive and finite, got {max_duration_sec!r}")

    try:
        resolved = _validate_input_file(audio_path)
    except IngestError as exc:
        raise error_cls(_format_audio_error(str(exc), label)) from exc

    try:
        info = sf.info(str(resolved))
    except Exception as exc:
        raise error_cls(_format_audio_error(f"failed to read audio header for {resolved}: {exc}", label)) from exc

    if not (MIN_SAMPLE_RATE <= info.samplerate <= MAX_SAMPLE_RATE):
        raise error_cls(
            _format_audio_error(
                f"sample rate {info.samplerate} Hz outside supported range {MIN_SAMPLE_RATE}..{MAX_SAMPLE_RATE}",
                label,
            )
        )
    if info.frames <= 0:
        raise error_cls(_format_audio_error(f"input audio contains zero frames: {resolved}", label))

    duration_sec = info.frames / float(info.samplerate)
    if duration_sec > max_duration_sec:
        raise error_cls(
            _format_audio_error(
                f"audio duration {duration_sec:.2f}s exceeds limit of {max_duration_sec:.2f}s",
                label,
            )
        )
    if info.channels not in (1, 2):
        raise error_cls(
            _format_audio_error(
                f"expected mono or stereo WAV, got {info.channels} channels; run chimera-cover ingest first",
                label,
            )
        )

    return WavMetadata(
        path=resolved,
        sample_rate=int(info.samplerate),
        channels=int(info.channels),
        frames=int(info.frames),
        duration_sec=duration_sec,
    )


def read_wav_frames(
    path: Path,
    *,
    error_cls: type[Exception] = ValueError,
    label: str | None = None,
) -> tuple[np.ndarray, int]:
    """Read validated mono or stereo PCM frames as (N, C) float32."""
    try:
        raw, sr = sf.read(str(path), dtype="float32", always_2d=True)
    except Exception as exc:
        raise error_cls(_format_audio_error(f"failed to read audio frames for {path}: {exc}", label)) from exc

    if raw.ndim != 2 or raw.shape[0] == 0 or raw.shape[1] not in (1, 2):
        raise error_cls(_format_audio_error(f"unexpected audio array shape: {raw.shape}", label))
    if not np.all(np.isfinite(raw)):
        raise error_cls(_format_audio_error("input audio contains non-finite (NaN/Inf) samples", label))
    return raw, int(sr)


def read_wav_mono(
    path: Path,
    *,
    error_cls: type[Exception] = ValueError,
    label: str | None = None,
) -> tuple[np.ndarray, int]:
    """Read a validated WAV file and downmix to contiguous 1-D float32 mono."""
    raw, sr = read_wav_frames(path, error_cls=error_cls, label=label)
    if raw.shape[1] == 1:
        mono = np.ascontiguousarray(raw.reshape(-1), dtype=np.float32)
    else:
        mono = np.mean(raw, axis=1, dtype=np.float32)
    return mono, sr


def read_wav_stereo_2n(
    path: Path,
    *,
    error_cls: type[Exception] = ValueError,
    label: str | None = None,
) -> tuple[np.ndarray, int]:
    """Read a validated WAV file as contiguous (2, N) float32 stereo."""
    raw, sr = read_wav_frames(path, error_cls=error_cls, label=label)
    if raw.shape[1] == 1:
        mono = raw.reshape(-1)
        stereo = np.ascontiguousarray(np.vstack([mono, mono]), dtype=np.float32)
    else:
        stereo = np.ascontiguousarray(raw.T, dtype=np.float32)
    return stereo, sr


def resample_mono(
    mono: np.ndarray,
    src_sr: int,
    dst_sr: int,
    *,
    error_cls: type[Exception] = ValueError,
) -> np.ndarray:
    """Polyphase-resample 1-D float32 audio between sample rates."""
    if mono.ndim != 1 or mono.size == 0:
        raise error_cls(f"expected non-empty 1-D mono array, got shape {mono.shape}")
    if src_sr <= 0 or dst_sr <= 0:
        raise ValueError(f"sample rates must be positive, got {src_sr} -> {dst_sr}")
    if src_sr == dst_sr:
        return np.ascontiguousarray(mono, dtype=np.float32)
    g = math.gcd(src_sr, dst_sr)
    out = scipy.signal.resample_poly(mono, dst_sr // g, src_sr // g)
    return np.ascontiguousarray(out, dtype=np.float32)


def resample_stereo(
    audio: np.ndarray,
    src_sr: int,
    dst_sr: int,
    *,
    target_len: int | None = None,
    error_cls: type[Exception] = ValueError,
) -> np.ndarray:
    """Polyphase-resample (2, N) float32 audio between sample rates."""
    if audio.ndim != 2 or audio.shape[0] != 2:
        raise error_cls(f"expected (2, N) stereo array, got shape {audio.shape}")
    if src_sr <= 0 or dst_sr <= 0:
        raise ValueError(f"sample rates must be positive, got {src_sr} -> {dst_sr}")

    if src_sr == dst_sr:
        out = audio.astype(np.float32, copy=False)
    else:
        g = math.gcd(src_sr, dst_sr)
        up = dst_sr // g
        down = src_sr // g
        out = scipy.signal.resample_poly(audio, up, down, axis=-1).astype(np.float32, copy=False)

    if target_len is not None:
        if target_len <= 0:
            raise ValueError(f"target_len must be positive, got {target_len}")
        if out.shape[1] > target_len:
            out = out[:, :target_len]
        elif out.shape[1] < target_len:
            pad_width = target_len - out.shape[1]
            out = np.pad(out, ((0, 0), (0, pad_width)), mode="constant")
    return np.ascontiguousarray(out, dtype=np.float32)
