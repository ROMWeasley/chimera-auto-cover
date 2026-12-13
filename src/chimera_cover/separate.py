"""Offline MDX-Net stem separation and de-reverb via onnxruntime."""

from __future__ import annotations

import gc
import math
import os
import shutil
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import scipy.signal
import soundfile as sf

from chimera_cover._audio import (
    inspect_wav_file,
    read_wav_stereo_2n,
    resample_stereo as _resample_stereo,
)
from chimera_cover.ir import MAX_DURATION_SEC
from chimera_cover.models import (
    DEFAULT_DEREVERB_MODEL,
    DEFAULT_LEAD_MODEL,
    DEFAULT_VOCAL_MODEL,
    MdxNetParams,
    ModelError,
    get_model_spec,
    model_local_status,
    verify_model,
)

LEAD_MIN_PRE_ACTIVE_RATIO = 0.10
LEAD_MIN_ACTIVE_RETENTION = 0.40
LEAD_MAX_RMS_DROP_DB = 7.0

_STATS_FRAME_HZ = 10
_STATS_ACTIVE_RMS_THRESHOLD = 0.01
_STATS_BLOCK_TARGET_SAMPLES = 65_536
_WAV_IO_BLOCK_FRAMES = 65_536
_RESAMPLE_BLOCK_TARGET_SAMPLES = 81_920


class SeparationError(RuntimeError):
    """Raised when input validation, ONNX session setup, or stem separation fails."""


@dataclass(frozen=True, slots=True)
class AudioStats:
    """Acoustic summary metrics for a PCM audio buffer."""

    duration_sec: float
    sample_rate: int
    channels: int
    peak_dbfs: float
    rms_dbfs: float
    active_ratio: float
    file_size_bytes: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "duration_sec": float(self.duration_sec),
            "sample_rate": int(self.sample_rate),
            "channels": int(self.channels),
            "peak_dbfs": float(self.peak_dbfs) if math.isfinite(self.peak_dbfs) else None,
            "rms_dbfs": float(self.rms_dbfs) if math.isfinite(self.rms_dbfs) else None,
            "active_ratio": float(self.active_ratio),
            "file_size_bytes": self.file_size_bytes,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AudioStats:
        raw_peak = data.get("peak_dbfs")
        raw_rms = data.get("rms_dbfs")
        raw_size = data.get("file_size_bytes")
        return cls(
            duration_sec=float(data["duration_sec"]),
            sample_rate=int(data["sample_rate"]),
            channels=int(data["channels"]),
            peak_dbfs=float("-inf") if raw_peak is None else float(raw_peak),
            rms_dbfs=float("-inf") if raw_rms is None else float(raw_rms),
            active_ratio=float(data["active_ratio"]),
            file_size_bytes=None if raw_size is None else int(raw_size),
        )


class _StatsAccumulator:
    """Streaming float64 accumulator for peak, RMS, and 100 ms active-frame ratio."""

    def __init__(self, sample_rate: int, channels: int) -> None:
        self.sample_rate = sample_rate
        self.channels = channels
        self.hop = max(1, sample_rate // _STATS_FRAME_HZ)
        self.n_samples = 0
        self.peak = 0.0
        self.total_sq_sum = 0.0
        self.active_count = 0
        self.total_frames = 0
        self._rem_sq: np.ndarray | None = None

    def update(self, block_cn: np.ndarray) -> None:
        if block_cn.shape[1] == 0:
            return
        blk_f64 = np.asarray(block_cn, dtype=np.float64)
        self.n_samples += blk_f64.shape[1]
        blk_peak = float(np.max(np.abs(blk_f64)))
        if blk_peak > self.peak:
            self.peak = blk_peak
        sq = blk_f64 * blk_f64
        self.total_sq_sum += float(np.sum(sq))
        mono_sq = np.mean(sq, axis=0)
        if self._rem_sq is not None:
            mono_sq = np.concatenate((self._rem_sq, mono_sq))
            self._rem_sq = None

        n_full = mono_sq.size // self.hop
        usable = n_full * self.hop
        if n_full > 0:
            frame_rms = np.sqrt(np.mean(mono_sq[:usable].reshape(n_full, self.hop), axis=1))
            self.active_count += int(np.sum(frame_rms > _STATS_ACTIVE_RMS_THRESHOLD))
            self.total_frames += n_full
        if usable < mono_sq.size:
            self._rem_sq = mono_sq[usable:].copy()

    def finish(self, *, file_size_bytes: int | None = None) -> AudioStats:
        if self._rem_sq is not None and self._rem_sq.size > 0:
            tail_rms = float(np.sqrt(np.mean(self._rem_sq)))
            if tail_rms > _STATS_ACTIVE_RMS_THRESHOLD:
                self.active_count += 1
            self.total_frames += 1
            self._rem_sq = None

        duration_sec = self.n_samples / self.sample_rate
        peak_dbfs = 20.0 * math.log10(self.peak) if self.peak > 1e-12 else float("-inf")
        rms = math.sqrt(self.total_sq_sum / max(1, self.channels * self.n_samples))
        rms_dbfs = 20.0 * math.log10(rms) if rms > 1e-12 else float("-inf")
        active_ratio = self.active_count / max(1, self.total_frames)
        return AudioStats(
            duration_sec=duration_sec,
            sample_rate=self.sample_rate,
            channels=self.channels,
            peak_dbfs=peak_dbfs,
            rms_dbfs=rms_dbfs,
            active_ratio=active_ratio,
            file_size_bytes=file_size_bytes,
        )


def compute_audio_stats(
    audio: np.ndarray,
    sample_rate: int,
    *,
    file_size_bytes: int | None = None,
) -> AudioStats:
    """Compute peak/RMS dBFS and active frame ratio for (C, N) audio in bounded blocks."""
    if audio.ndim != 2 or audio.shape[0] not in (1, 2) or audio.shape[1] == 0:
        raise SeparationError(f"expected non-empty (1|2, N) audio array, got shape {audio.shape}")
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be > 0, got {sample_rate}")

    channels, n_samples = audio.shape
    acc = _StatsAccumulator(sample_rate, channels)
    frames_per_block = max(1, _STATS_BLOCK_TARGET_SAMPLES // acc.hop)
    block_samples = frames_per_block * acc.hop
    for pos in range(0, n_samples, block_samples):
        acc.update(audio[:, pos : min(n_samples, pos + block_samples)])
    return acc.finish(file_size_bytes=file_size_bytes)


def compute_wav_audio_stats(
    wav_path: str | Path,
    *,
    file_size_bytes: int | None = None,
) -> AudioStats:
    """Stream a local mono or stereo WAV file to compute AudioStats with minimal RAM."""
    path = Path(wav_path)
    with sf.SoundFile(str(path), "r") as fh:
        if fh.channels not in (1, 2) or fh.frames <= 0 or fh.samplerate <= 0:
            raise SeparationError(
                f"invalid WAV for stats: channels={fh.channels}, frames={fh.frames}, sr={fh.samplerate}"
            )
        acc = _StatsAccumulator(fh.samplerate, fh.channels)
        frames_per_block = max(1, _STATS_BLOCK_TARGET_SAMPLES // acc.hop)
        block_samples = frames_per_block * acc.hop
        for blk in fh.blocks(blocksize=block_samples, dtype="float32", always_2d=True):
            acc.update(blk.T)
    if file_size_bytes is None:
        try:
            file_size_bytes = path.stat().st_size
        except OSError:
            file_size_bytes = None
    return acc.finish(file_size_bytes=file_size_bytes)


@dataclass(slots=True)
class SeparationResult:
    """Output paths and metadata produced by stem separation."""

    vocals_path: Path
    instrumental_path: Path
    model_id: str
    sample_rate: int
    num_samples: int
    lead_model_id: str | None = None
    dereverb_model_id: str | None = None
    vocals_backing_path: Path | None = None
    vocals_wet_path: Path | None = None
    lead_fallback_reason: str | None = None
    elapsed_sec: float | None = None
    chunks_processed: int | None = None
    lead_chunks: int | None = None
    dereverb_chunks: int | None = None
    input_stats: AudioStats | None = None
    vocals_stats: AudioStats | None = None
    instrumental_stats: AudioStats | None = None
    vocals_backing_stats: AudioStats | None = None
    vocals_wet_stats: AudioStats | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "vocals_path": str(self.vocals_path),
            "instrumental_path": str(self.instrumental_path),
            "model_id": self.model_id,
            "sample_rate": int(self.sample_rate),
            "num_samples": int(self.num_samples),
            "lead_model_id": self.lead_model_id,
            "dereverb_model_id": self.dereverb_model_id,
            "vocals_backing_path": str(self.vocals_backing_path) if self.vocals_backing_path is not None else None,
            "vocals_wet_path": str(self.vocals_wet_path) if self.vocals_wet_path is not None else None,
            "lead_fallback_reason": self.lead_fallback_reason,
            "elapsed_sec": self.elapsed_sec,
            "chunks_processed": self.chunks_processed,
            "lead_chunks": self.lead_chunks,
            "dereverb_chunks": self.dereverb_chunks,
            "input_stats": self.input_stats.to_dict() if self.input_stats is not None else None,
            "vocals_stats": self.vocals_stats.to_dict() if self.vocals_stats is not None else None,
            "instrumental_stats": (
                self.instrumental_stats.to_dict() if self.instrumental_stats is not None else None
            ),
            "vocals_backing_stats": (
                self.vocals_backing_stats.to_dict() if self.vocals_backing_stats is not None else None
            ),
            "vocals_wet_stats": self.vocals_wet_stats.to_dict() if self.vocals_wet_stats is not None else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SeparationResult:
        def _opt_path(key: str) -> Path | None:
            val = data.get(key)
            return None if val is None else Path(val)

        def _opt_stats(key: str) -> AudioStats | None:
            val = data.get(key)
            return None if val is None else AudioStats.from_dict(val)

        return cls(
            vocals_path=Path(data["vocals_path"]),
            instrumental_path=Path(data["instrumental_path"]),
            model_id=str(data["model_id"]),
            sample_rate=int(data["sample_rate"]),
            num_samples=int(data["num_samples"]),
            lead_model_id=data.get("lead_model_id"),
            dereverb_model_id=data.get("dereverb_model_id"),
            vocals_backing_path=_opt_path("vocals_backing_path"),
            vocals_wet_path=_opt_path("vocals_wet_path"),
            lead_fallback_reason=data.get("lead_fallback_reason"),
            elapsed_sec=data.get("elapsed_sec"),
            chunks_processed=data.get("chunks_processed"),
            lead_chunks=data.get("lead_chunks"),
            dereverb_chunks=data.get("dereverb_chunks"),
            input_stats=_opt_stats("input_stats"),
            vocals_stats=_opt_stats("vocals_stats"),
            instrumental_stats=_opt_stats("instrumental_stats"),
            vocals_backing_stats=_opt_stats("vocals_backing_stats"),
            vocals_wet_stats=_opt_stats("vocals_wet_stats"),
        )


@dataclass(frozen=True, slots=True)
class DereverbResult:
    """Output paths and metadata produced by standalone vocal de-reverb."""

    vocals_path: Path
    vocals_wet_path: Path
    model_id: str
    chunks: int | None = None
    vocals_stats: AudioStats | None = None
    vocals_wet_stats: AudioStats | None = None
    elapsed_sec: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "vocals_path": str(self.vocals_path),
            "vocals_wet_path": str(self.vocals_wet_path),
            "model_id": self.model_id,
            "chunks": self.chunks,
            "vocals_stats": self.vocals_stats.to_dict() if self.vocals_stats is not None else None,
            "vocals_wet_stats": self.vocals_wet_stats.to_dict() if self.vocals_wet_stats is not None else None,
            "elapsed_sec": self.elapsed_sec,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DereverbResult:
        vs = data.get("vocals_stats")
        vws = data.get("vocals_wet_stats")
        return cls(
            vocals_path=Path(data["vocals_path"]),
            vocals_wet_path=Path(data["vocals_wet_path"]),
            model_id=str(data["model_id"]),
            chunks=data.get("chunks"),
            vocals_stats=AudioStats.from_dict(vs) if vs is not None else None,
            vocals_wet_stats=AudioStats.from_dict(vws) if vws is not None else None,
            elapsed_sec=data.get("elapsed_sec"),
        )


@dataclass(frozen=True, slots=True)
class LeadIsolationResult:
    """Output paths and metadata produced by standalone centered-lead isolation."""

    vocals_path: Path
    vocals_backing_path: Path | None
    model_id: str
    chunks: int | None = None
    vocals_stats: AudioStats | None = None
    vocals_backing_stats: AudioStats | None = None
    fallback_reason: str | None = None
    elapsed_sec: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "vocals_path": str(self.vocals_path),
            "vocals_backing_path": (
                str(self.vocals_backing_path) if self.vocals_backing_path is not None else None
            ),
            "model_id": self.model_id,
            "chunks": self.chunks,
            "vocals_stats": self.vocals_stats.to_dict() if self.vocals_stats is not None else None,
            "vocals_backing_stats": (
                self.vocals_backing_stats.to_dict() if self.vocals_backing_stats is not None else None
            ),
            "fallback_reason": self.fallback_reason,
            "elapsed_sec": self.elapsed_sec,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LeadIsolationResult:
        vs = data.get("vocals_stats")
        vbs = data.get("vocals_backing_stats")
        vbp = data.get("vocals_backing_path")
        return cls(
            vocals_path=Path(data["vocals_path"]),
            vocals_backing_path=Path(vbp) if vbp is not None else None,
            model_id=str(data["model_id"]),
            chunks=data.get("chunks"),
            vocals_stats=AudioStats.from_dict(vs) if vs is not None else None,
            vocals_backing_stats=AudioStats.from_dict(vbs) if vbs is not None else None,
            fallback_reason=data.get("fallback_reason"),
            elapsed_sec=data.get("elapsed_sec"),
        )


def mdx_stft(
    wave: np.ndarray,
    *,
    n_fft: int,
    hop_length: int,
    dim_f: int,
) -> np.ndarray:
    """Compute centered Hann STFT packed as MDX-Net (1, 4, dim_f, n_frames) float32."""
    if wave.ndim != 2 or wave.shape[0] != 2 or wave.shape[1] == 0:
        raise SeparationError(f"expected non-empty (2, N) stereo array, got shape {wave.shape}")
    if n_fft <= 0 or n_fft % 2 != 0:
        raise ValueError(f"n_fft must be a positive even integer, got {n_fft}")
    if not (0 < hop_length <= n_fft):
        raise ValueError(f"hop_length must be in (0, {n_fft}], got {hop_length}")
    n_bins = n_fft // 2 + 1
    if not (0 < dim_f <= n_bins):
        raise ValueError(f"dim_f must be in (0, {n_bins}], got {dim_f}")

    pad = n_fft // 2
    if wave.shape[1] <= pad:
        raise SeparationError(
            f"STFT chunk length ({wave.shape[1]}) must exceed reflect pad ({pad})"
        )

    padded = np.pad(wave.astype(np.float32, copy=False), ((0, 0), (pad, pad)), mode="reflect")
    win = scipy.signal.windows.hann(n_fft, sym=False).astype(np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(padded, n_fft, axis=-1)[:, ::hop_length, :]
    spec = np.fft.rfft(frames * win, axis=-1).transpose(0, 2, 1)[:, :dim_f, :]

    n_frames = spec.shape[2]
    out = np.empty((1, 4, dim_f, n_frames), dtype=np.float32)
    out[0, 0] = spec[0].real
    out[0, 1] = spec[0].imag
    out[0, 2] = spec[1].real
    out[0, 3] = spec[1].imag
    return np.ascontiguousarray(out, dtype=np.float32)


def mdx_istft(
    spec_4ch: np.ndarray,
    *,
    n_fft: int,
    hop_length: int,
    length: int,
) -> np.ndarray:
    """Invert MDX-Net (1, 4, dim_f, n_frames) spectrogram back to (2, length) float32."""
    if spec_4ch.ndim != 4 or spec_4ch.shape[0] != 1 or spec_4ch.shape[1] != 4:
        raise SeparationError(f"expected spectrogram shape (1, 4, F, T), got {spec_4ch.shape}")
    if n_fft <= 0 or n_fft % 2 != 0:
        raise ValueError(f"n_fft must be a positive even integer, got {n_fft}")
    if not (0 < hop_length <= n_fft):
        raise ValueError(f"hop_length must be in (0, {n_fft}], got {hop_length}")
    if length <= 0:
        raise ValueError(f"length must be > 0, got {length}")

    n_bins = n_fft // 2 + 1
    dim_f = spec_4ch.shape[2]
    n_frames = spec_4ch.shape[3]
    if not (0 < dim_f <= n_bins) or n_frames <= 0:
        raise SeparationError(f"invalid spectrogram dimensions: dim_f={dim_f}, n_frames={n_frames}")

    full = np.zeros((2, n_bins, n_frames), dtype=np.complex64)
    full[0, :dim_f] = spec_4ch[0, 0] + 1j * spec_4ch[0, 1]
    full[1, :dim_f] = spec_4ch[0, 2] + 1j * spec_4ch[0, 3]

    win = scipy.signal.windows.hann(n_fft, sym=False).astype(np.float32)
    frames = np.fft.irfft(full, n=n_fft, axis=1).astype(np.float32, copy=False)

    total_len = (n_frames - 1) * hop_length + n_fft
    buf = np.zeros((2, total_len), dtype=np.float32)
    win_sq = np.zeros((total_len,), dtype=np.float32)
    win2 = win * win

    for t in range(n_frames):
        start = t * hop_length
        buf[:, start : start + n_fft] += frames[:, :, t] * win
        win_sq[start : start + n_fft] += win2

    buf /= np.maximum(win_sq, 1e-8)
    pad = n_fft // 2
    if buf.shape[1] < pad + length:
        raise SeparationError(
            f"iSTFT output ({buf.shape[1]} samples) shorter than required {pad + length}"
        )
    return np.ascontiguousarray(buf[:, pad : pad + length], dtype=np.float32)


def resample_stereo(
    audio: np.ndarray,
    src_sr: int,
    dst_sr: int,
    *,
    target_len: int | None = None,
) -> np.ndarray:
    """Polyphase-resample (2, N) audio between sample rates with optional exact length matching."""
    return _resample_stereo(
        audio,
        src_sr,
        dst_sr,
        target_len=target_len,
        error_cls=SeparationError,
    )


def _create_ort_session(model_path: Path, *, num_threads: int = 2) -> ort.InferenceSession:
    if isinstance(num_threads, bool) or not isinstance(num_threads, int) or not (1 <= num_threads <= 4):
        raise ValueError(f"num_threads must be an integer in 1..4, got {num_threads!r}")

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = num_threads
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.enable_mem_pattern = True
    # Disable CPU BFC arena power-of-2 doubling (cuts FoxJoy 512-frame RSS ~4.2 -> ~2.4 GiB).
    opts.enable_cpu_mem_arena = False
    opts.log_severity_level = 3

    try:
        return ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
    except Exception as exc:
        raise SeparationError(f"failed to load ONNX model {model_path}: {exc}") from exc


def _validate_mdx_session_io(
    session: ort.InferenceSession,
    params: MdxNetParams,
) -> tuple[str, str]:
    inputs = session.get_inputs()
    outputs = session.get_outputs()
    if len(inputs) != 1 or len(outputs) != 1:
        raise SeparationError(
            f"expected 1 ONNX input and 1 output, got {len(inputs)} and {len(outputs)}"
        )
    inp = inputs[0]
    out = outputs[0]
    if len(inp.shape) != 4:
        raise SeparationError(f"expected 4D ONNX input tensor, got rank {len(inp.shape)}: {inp.shape}")

    expected_tail = (4, params.dim_f, params.dim_t)
    for axis, exp in zip((1, 2, 3), expected_tail, strict=True):
        dim = inp.shape[axis]
        if isinstance(dim, int) and dim != exp:
            raise SeparationError(
                f"ONNX input axis {axis} mismatch: expected {exp}, got {dim} (shape {inp.shape})"
            )
    return inp.name, out.name


def _run_mdx_onnx_stream(
    n_samples: int,
    read_slice_fn: Callable[[int, int], np.ndarray],
    write_slice_fn: Callable[[int, int, np.ndarray], None],
    model_path: Path,
    params: MdxNetParams,
    *,
    peak: float,
    overlap: float,
    num_threads: int,
    on_progress: Callable[[int, int], None] | None,
) -> int:
    trim = params.n_fft // 2
    chunk_size = params.hop_length * (params.dim_t - 1)
    gen_size = chunk_size - 2 * trim
    if gen_size <= 0:
        raise SeparationError(
            f"invalid MDX-Net windowing: chunk_size={chunk_size} must exceed 2*trim={2 * trim}"
        )

    right_pad = max(trim, chunk_size - trim - n_samples)
    padded_len = trim + n_samples + right_pad

    step = gen_size if overlap == 0.0 else max(1, int(round((1.0 - overlap) * chunk_size)))
    starts = list(range(0, max(1, padded_len - chunk_size + 1), step))
    if starts[-1] + chunk_size < padded_len:
        starts.append(padded_len - chunk_size)

    chunk_win = (
        scipy.signal.windows.hann(chunk_size, sym=False).astype(np.float32)
        if overlap > 0.0
        else None
    )
    chunk_buf = np.zeros((2, chunk_size), dtype=np.float32)
    acc = np.zeros((2, chunk_size), dtype=np.float32)
    acc_div = np.zeros((chunk_size,), dtype=np.float32)
    buf_start = 0
    inv_peak = np.float32(1.0 / peak)
    out_scale = np.float32(peak * params.compensate)

    def _flush_up_to(limit_padded: int) -> None:
        nonlocal buf_start
        if limit_padded <= buf_start:
            return
        v0 = max(buf_start, trim)
        v1 = min(limit_padded, trim + n_samples)
        if v1 > v0:
            s0 = v0 - buf_start
            s1 = v1 - buf_start
            norm = (acc[:, s0:s1] / np.maximum(acc_div[s0:s1], 1e-8)) * out_scale
            write_slice_fn(v0 - trim, v1 - trim, norm)

        shift = limit_padded - buf_start
        if shift >= chunk_size:
            acc.fill(0.0)
            acc_div.fill(0.0)
        else:
            rem = chunk_size - shift
            acc[:, :rem] = acc[:, shift:]
            acc[:, rem:] = 0.0
            acc_div[:rem] = acc_div[shift:]
            acc_div[rem:] = 0.0
        buf_start = limit_padded

    session = _create_ort_session(model_path, num_threads=num_threads)
    try:
        in_name, out_name = _validate_mdx_session_io(session, params)
        total_chunks = len(starts)
        if on_progress is not None:
            on_progress(0, total_chunks)
        for idx, start in enumerate(starts):
            if start > buf_start:
                if start - buf_start >= chunk_size:
                    _flush_up_to(buf_start + chunk_size)
                    buf_start = start
                else:
                    _flush_up_to(start)

            chunk_buf.fill(0.0)
            pad_start = start - trim
            src0 = max(0, pad_start)
            src1 = min(n_samples, pad_start + chunk_size)
            if src1 > src0:
                dst0 = src0 - pad_start
                dst1 = dst0 + (src1 - src0)
                chunk_buf[:, dst0:dst1] = read_slice_fn(src0, src1) * inv_peak

            spec_in = mdx_stft(
                chunk_buf,
                n_fft=params.n_fft,
                hop_length=params.hop_length,
                dim_f=params.dim_f,
            )
            spec_out = session.run([out_name], {in_name: spec_in})[0]
            if not isinstance(spec_out, np.ndarray) or spec_out.shape != spec_in.shape:
                got = getattr(spec_out, "shape", type(spec_out).__name__)
                raise SeparationError(
                    f"ONNX output shape mismatch: expected {spec_in.shape}, got {got}"
                )
            if not np.all(np.isfinite(spec_out)):
                raise SeparationError("ONNX model produced non-finite spectrogram values")

            pred = mdx_istft(
                spec_out,
                n_fft=params.n_fft,
                hop_length=params.hop_length,
                length=chunk_size,
            )
            off = start - buf_start
            if chunk_win is not None:
                acc[:, off : off + chunk_size] += pred * chunk_win
                acc_div[off : off + chunk_size] += chunk_win
            else:
                acc[:, off + trim : off + chunk_size - trim] += pred[:, trim : chunk_size - trim]
                acc_div[off + trim : off + chunk_size - trim] += 1.0
            if on_progress is not None:
                on_progress(idx + 1, total_chunks)
    finally:
        del session
        gc.collect()

    _flush_up_to(buf_start + chunk_size)
    return len(starts)


def run_mdx_onnx(
    stereo: np.ndarray,
    model_path: Path,
    params: MdxNetParams,
    *,
    overlap: float = 0.25,
    num_threads: int = 2,
    on_progress: Callable[[int, int], None] | None = None,
) -> np.ndarray:
    """Run windowed overlap-add MDX-Net ONNX inference on (2, N) audio at params.sample_rate."""
    if stereo.ndim != 2 or stereo.shape[0] != 2 or stereo.shape[1] == 0:
        raise SeparationError(f"expected non-empty (2, N) stereo audio, got shape {stereo.shape}")
    if isinstance(overlap, bool) or not math.isfinite(overlap) or not (0.0 <= overlap <= 0.75):
        raise ValueError(f"overlap must be in [0.0, 0.75], got {overlap!r}")

    n_samples = stereo.shape[1]
    peak = 0.0
    for pos in range(0, n_samples, _WAV_IO_BLOCK_FRAMES):
        blk = stereo[:, pos : min(n_samples, pos + _WAV_IO_BLOCK_FRAMES)]
        if not np.all(np.isfinite(blk)):
            raise SeparationError("input audio contains non-finite (NaN/Inf) samples")
        blk_peak = float(np.max(np.abs(blk)))
        if blk_peak > peak:
            peak = blk_peak

    if peak <= 1e-8:
        if on_progress is not None:
            on_progress(1, 1)
        return np.zeros_like(stereo, dtype=np.float32)

    out = np.empty_like(stereo, dtype=np.float32)

    def _read_mem(src0: int, src1: int) -> np.ndarray:
        return stereo[:, src0:src1]

    def _write_mem(dst0: int, dst1: int, chunk: np.ndarray) -> None:
        out[:, dst0:dst1] = chunk

    _run_mdx_onnx_stream(
        n_samples,
        _read_mem,
        _write_mem,
        model_path,
        params,
        peak=peak,
        overlap=overlap,
        num_threads=num_threads,
        on_progress=on_progress,
    )
    return out


def resolve_dereverb_model(
    dereverb_model_id: str | None,
    *,
    models_dir: str | Path | None = None,
) -> str | None:
    """Resolve 'auto' dereverb selection to DEFAULT_DEREVERB_MODEL when installed locally."""
    if dereverb_model_id is None:
        return None
    if dereverb_model_id != "auto":
        return dereverb_model_id
    status, dest = model_local_status(DEFAULT_DEREVERB_MODEL, models_dir=models_dir)
    if status == "installed":
        return DEFAULT_DEREVERB_MODEL
    if status == "missing":
        return None
    raise ModelError(
        f"installed de-reverb model {DEFAULT_DEREVERB_MODEL!r} at {dest} is corrupt; "
        f"run: chimera-cover models download {DEFAULT_DEREVERB_MODEL} --force"
    )


def _write_wav_2n_streaming(
    path: Path,
    audio_2n: np.ndarray,
    sample_rate: int,
    *,
    subtype: str = "FLOAT",
) -> None:
    channels, n_samples = audio_2n.shape
    with sf.SoundFile(str(path), "w", samplerate=sample_rate, channels=channels, subtype=subtype) as fh:
        for pos in range(0, n_samples, _WAV_IO_BLOCK_FRAMES):
            end = min(n_samples, pos + _WAV_IO_BLOCK_FRAMES)
            fh.write(np.ascontiguousarray(audio_2n[:, pos:end].T, dtype=np.float32))


def _scan_wav_to_stereo_and_stats(
    src_wav: Path,
    dst_stereo_wav: Path,
    *,
    file_size_bytes: int | None,
) -> tuple[AudioStats, int, int, bool]:
    """Validate finiteness, compute AudioStats, and normalize mono inputs to 2ch stereo WAV."""
    with sf.SoundFile(str(src_wav), "r") as src_fh:
        orig_sr = src_fh.samplerate
        orig_n = src_fh.frames
        channels = src_fh.channels
        acc = _StatsAccumulator(orig_sr, channels)
        frames_per_block = max(1, _STATS_BLOCK_TARGET_SAMPLES // acc.hop)
        block_samples = frames_per_block * acc.hop

        if channels == 2:
            for blk in src_fh.blocks(blocksize=block_samples, dtype="float32", always_2d=True):
                if not np.all(np.isfinite(blk)):
                    raise SeparationError("input audio contains non-finite (NaN/Inf) samples")
                acc.update(blk.T)
            return acc.finish(file_size_bytes=file_size_bytes), orig_sr, orig_n, False

        with sf.SoundFile(
            str(dst_stereo_wav), "w", samplerate=orig_sr, channels=2, subtype="FLOAT"
        ) as dst_fh:
            for blk in src_fh.blocks(blocksize=block_samples, dtype="float32", always_2d=True):
                if not np.all(np.isfinite(blk)):
                    raise SeparationError("input audio contains non-finite (NaN/Inf) samples")
                acc.update(blk.T)
                mono = blk[:, 0]
                dst_fh.write(np.column_stack((mono, mono)).astype(np.float32, copy=False))
        return acc.finish(file_size_bytes=file_size_bytes), orig_sr, orig_n, True


def _copy_wav_streaming(src_wav: Path, dst_wav: Path, *, target_len: int | None = None) -> None:
    with sf.SoundFile(str(src_wav), "r") as src_fh:
        with sf.SoundFile(
            str(dst_wav),
            "w",
            samplerate=src_fh.samplerate,
            channels=src_fh.channels,
            subtype="FLOAT",
        ) as dst_fh:
            written = 0
            for blk in src_fh.blocks(blocksize=_WAV_IO_BLOCK_FRAMES, dtype="float32", always_2d=True):
                if target_len is not None:
                    rem = target_len - written
                    if rem <= 0:
                        break
                    if blk.shape[0] > rem:
                        blk = blk[:rem]
                dst_fh.write(blk)
                written += blk.shape[0]
            if target_len is not None and written < target_len:
                rem = target_len - written
                while rem > 0:
                    pad_n = min(_WAV_IO_BLOCK_FRAMES, rem)
                    dst_fh.write(np.zeros((pad_n, src_fh.channels), dtype=np.float32))
                    rem -= pad_n


def _resample_wav_stereo_streaming(
    src_wav: Path,
    dst_wav: Path,
    src_sr: int,
    dst_sr: int,
    *,
    target_len: int | None = None,
) -> int:
    """Stream-resample a 2-channel WAV file via phase-aligned polyphase blocks."""
    if src_sr <= 0 or dst_sr <= 0:
        raise ValueError(f"sample rates must be positive, got {src_sr} -> {dst_sr}")
    if target_len is not None and target_len <= 0:
        raise ValueError(f"target_len must be positive, got {target_len}")

    if src_sr == dst_sr:
        _copy_wav_streaming(src_wav, dst_wav, target_len=target_len)
        return sf.info(str(dst_wav)).frames

    g = math.gcd(src_sr, dst_sr)
    up = dst_sr // g
    down = src_sr // g
    if down > src_sr // 4:
        audio_2n, _ = read_wav_stereo_2n(src_wav, error_cls=SeparationError)
        resampled = resample_stereo(audio_2n, src_sr, dst_sr, target_len=target_len)
        del audio_2n
        _write_wav_2n_streaming(dst_wav, resampled, dst_sr)
        return resampled.shape[1]

    with sf.SoundFile(str(src_wav), "r") as src_fh:
        n_in = src_fh.frames
        natural_out = (n_in * up + down - 1) // down
        out_total = target_len if target_len is not None else natural_out
        k_block = max(1, _RESAMPLE_BLOCK_TARGET_SAMPLES // down)
        in_block = k_block * down
        out_block = k_block * up
        k_pad = max(1, int(math.ceil((10.0 * max(up, down) / down + 4.0) / up)))
        in_pad = k_pad * down

        with sf.SoundFile(str(dst_wav), "w", samplerate=dst_sr, channels=2, subtype="FLOAT") as dst_fh:
            written = 0
            q0 = 0
            while written < min(out_total, natural_out):
                in_start = q0 * down
                if in_start >= n_in:
                    break
                in_end = min(n_in, in_start + in_block)
                q_lo = max(0, q0 - k_pad)
                lo_in = q_lo * down
                hi_in = min(n_in, in_end + in_pad)

                src_fh.seek(lo_in)
                raw = src_fh.read(hi_in - lo_in, dtype="float32", always_2d=True)
                res = scipy.signal.resample_poly(raw.T, up, down, axis=-1).astype(np.float32, copy=False)

                trim_left = (q0 - q_lo) * up
                want = min(out_block, min(out_total, natural_out) - written)
                chunk_2n = res[:, trim_left : trim_left + want]
                dst_fh.write(np.ascontiguousarray(chunk_2n.T, dtype=np.float32))
                written += chunk_2n.shape[1]
                q0 += k_block

            while written < out_total:
                pad_n = min(_WAV_IO_BLOCK_FRAMES, out_total - written)
                dst_fh.write(np.zeros((pad_n, 2), dtype=np.float32))
                written += pad_n
    return out_total


def _subtract_wavs_streaming(
    minuend_wav: Path,
    subtrahend_wav: Path,
    out_wav: Path,
) -> AudioStats:
    """Compute minuend - subtrahend block-wise into out_wav and return its AudioStats."""
    with sf.SoundFile(str(minuend_wav), "r") as a_fh, sf.SoundFile(str(subtrahend_wav), "r") as b_fh:
        if a_fh.frames != b_fh.frames or a_fh.samplerate != b_fh.samplerate or a_fh.channels != b_fh.channels:
            raise SeparationError(
                f"stem shape mismatch for subtraction: ({a_fh.channels}, {a_fh.frames})@{a_fh.samplerate} "
                f"vs ({b_fh.channels}, {b_fh.frames})@{b_fh.samplerate}"
            )
        acc = _StatsAccumulator(a_fh.samplerate, a_fh.channels)
        frames_per_block = max(1, _STATS_BLOCK_TARGET_SAMPLES // acc.hop)
        block_samples = frames_per_block * acc.hop
        with sf.SoundFile(
            str(out_wav),
            "w",
            samplerate=a_fh.samplerate,
            channels=a_fh.channels,
            subtype="FLOAT",
        ) as out_fh:
            remaining = a_fh.frames
            while remaining > 0:
                n_read = min(block_samples, remaining)
                a_blk = a_fh.read(n_read, dtype="float32", always_2d=True)
                b_blk = b_fh.read(n_read, dtype="float32", always_2d=True)
                diff = a_blk - b_blk
                out_fh.write(diff)
                acc.update(diff.T)
                remaining -= n_read
    return acc.finish(file_size_bytes=out_wav.stat().st_size)


def _scan_wav_peak(wav_path: Path) -> float:
    peak = 0.0
    with sf.SoundFile(str(wav_path), "r") as fh:
        for blk in fh.blocks(blocksize=_WAV_IO_BLOCK_FRAMES, dtype="float32", always_2d=True):
            blk_peak = float(np.max(np.abs(blk)))
            if blk_peak > peak:
                peak = blk_peak
    return peak


def _run_mdx_pass_wav(
    in_wav: Path,
    out_wav: Path,
    orig_sr: int,
    orig_n: int,
    model_id: str,
    model_path: Path,
    params: MdxNetParams,
    *,
    tmp_dir: Path,
    stage_name: str,
    overlap: float,
    num_threads: int,
    on_stage: Callable[[str, str], None] | None,
    on_progress: Callable[[str, int, int], None] | None,
) -> int | None:
    """Stream-resample to model rate, run sliding OLA ONNX inference, and resample back."""
    if isinstance(overlap, bool) or not math.isfinite(overlap) or not (0.0 <= overlap <= 0.75):
        raise ValueError(f"overlap must be in [0.0, 0.75], got {overlap!r}")

    chunks_total: int | None = None

    def _progress(done: int, total: int) -> None:
        nonlocal chunks_total
        chunks_total = total
        if on_progress is not None:
            on_progress(stage_name, done, total)

    needs_resample = orig_sr != params.sample_rate
    model_in_wav = tmp_dir / f"{stage_name}_model_in.wav" if needs_resample else in_wav
    if needs_resample:
        if stage_name == "separate" and on_stage is not None:
            on_stage("resample_in", f"Resampling {orig_sr} Hz -> {params.sample_rate} Hz")
        model_n = _resample_wav_stereo_streaming(in_wav, model_in_wav, orig_sr, params.sample_rate)
    else:
        model_n = sf.info(str(model_in_wav)).frames

    if on_stage is not None:
        on_stage(stage_name, f"Running {model_id} on CPU ({num_threads} threads)")

    pred_model_wav = tmp_dir / f"{stage_name}_pred_model.wav" if needs_resample else out_wav
    peak = _scan_wav_peak(model_in_wav)
    if peak <= 1e-8:
        _progress(1, 1)
        with sf.SoundFile(
            str(pred_model_wav), "w", samplerate=params.sample_rate, channels=2, subtype="FLOAT"
        ) as dst_fh:
            rem = model_n
            while rem > 0:
                n_blk = min(_WAV_IO_BLOCK_FRAMES, rem)
                dst_fh.write(np.zeros((n_blk, 2), dtype=np.float32))
                rem -= n_blk
    else:
        with sf.SoundFile(str(model_in_wav), "r") as in_fh, sf.SoundFile(
            str(pred_model_wav), "w", samplerate=params.sample_rate, channels=2, subtype="FLOAT"
        ) as out_fh:
            def _read_wav(src0: int, src1: int) -> np.ndarray:
                in_fh.seek(src0)
                return np.ascontiguousarray(
                    in_fh.read(src1 - src0, dtype="float32", always_2d=True).T,
                    dtype=np.float32,
                )

            def _write_wav(_dst0: int, _dst1: int, chunk_2n: np.ndarray) -> None:
                out_fh.write(np.ascontiguousarray(chunk_2n.T, dtype=np.float32))

            _run_mdx_onnx_stream(
                model_n,
                _read_wav,
                _write_wav,
                model_path,
                params,
                peak=peak,
                overlap=overlap,
                num_threads=num_threads,
                on_progress=_progress,
            )

    if needs_resample:
        model_in_wav.unlink(missing_ok=True)
        if stage_name == "separate" and on_stage is not None:
            on_stage("resample_out", f"Resampling {params.sample_rate} Hz -> {orig_sr} Hz")
        _resample_wav_stereo_streaming(
            pred_model_wav,
            out_wav,
            params.sample_rate,
            orig_sr,
            target_len=orig_n,
        )
        pred_model_wav.unlink(missing_ok=True)

    return chunks_total


def separate_audio(
    audio_path: str | Path,
    work_dir: str | Path,
    *,
    model_id: str = DEFAULT_VOCAL_MODEL,
    lead_model_id: str | None = None,
    dereverb_model_id: str | None = None,
    lead_fallback: bool = True,
    models_dir: str | Path | None = None,
    overlap: float = 0.25,
    num_threads: int = 2,
    max_duration_sec: float = MAX_DURATION_SEC,
    on_stage: Callable[[str, str], None] | None = None,
    on_progress: Callable[[str, int, int], None] | None = None,
) -> SeparationResult:
    """Separate a local WAV file into vocals.wav and instrumental.wav strictly offline."""
    t0 = time.monotonic()
    if isinstance(max_duration_sec, bool) or not math.isfinite(max_duration_sec) or max_duration_sec <= 0.0:
        raise ValueError(f"max_duration_sec must be positive and finite, got {max_duration_sec!r}")

    def _emit_stage(stage: str, message: str) -> None:
        if on_stage is not None:
            on_stage(stage, message)

    meta = inspect_wav_file(audio_path, max_duration_sec=max_duration_sec, error_cls=SeparationError)
    resolved = meta.path

    _emit_stage("load", "Loading audio and verifying ONNX model(s)")
    spec = get_model_spec(model_id)
    if spec.stage != "separate" or spec.mdx is None:
        raise SeparationError(f"model {model_id!r} has stage {spec.stage!r}, expected 'separate'")
    model_path = verify_model(model_id, models_dir=models_dir)

    lead_spec = None
    lead_path: Path | None = None
    if lead_model_id is not None:
        lead_spec = get_model_spec(lead_model_id)
        if lead_spec.stage != "lead" or lead_spec.mdx is None:
            raise SeparationError(
                f"model {lead_model_id!r} has stage {lead_spec.stage!r}, expected 'lead'"
            )
        lead_path = verify_model(lead_model_id, models_dir=models_dir)

    resolved_dereverb_id = resolve_dereverb_model(dereverb_model_id, models_dir=models_dir)
    dereverb_spec = None
    dereverb_path: Path | None = None
    if resolved_dereverb_id is not None:
        dereverb_spec = get_model_spec(resolved_dereverb_id)
        if dereverb_spec.stage != "dereverb" or dereverb_spec.mdx is None:
            raise SeparationError(
                f"model {resolved_dereverb_id!r} has stage {dereverb_spec.stage!r}, expected 'dereverb'"
            )
        dereverb_path = verify_model(resolved_dereverb_id, models_dir=models_dir)

    input_file_size: int | None = None
    try:
        input_file_size = resolved.stat().st_size
    except OSError:
        input_file_size = None

    work_path = Path(work_dir)
    work_path.mkdir(parents=True, exist_ok=True)
    vocals_path = work_path / "vocals.wav"
    instrumental_path = work_path / "instrumental.wav"
    vocals_backing_path: Path | None = None
    vocals_backing_stats: AudioStats | None = None
    lead_chunks: int | None = None
    lead_fallback_reason: str | None = None
    vocals_wet_path: Path | None = None
    vocals_wet_stats: AudioStats | None = None
    dereverb_chunks: int | None = None

    with tempfile.TemporaryDirectory(dir=work_path, prefix=".sep_tmp_") as tmp_name:
        tmp_dir = Path(tmp_name)
        norm_in_wav = tmp_dir / "input_stereo.wav"
        input_stats, orig_sr, orig_n, created_norm = _scan_wav_to_stereo_and_stats(
            resolved,
            norm_in_wav,
            file_size_bytes=input_file_size,
        )
        orig_stereo_wav = norm_in_wav if created_norm else resolved

        primary_pred_wav = tmp_dir / "primary_pred.wav"
        chunks_processed = _run_mdx_pass_wav(
            orig_stereo_wav,
            primary_pred_wav,
            orig_sr,
            orig_n,
            model_id,
            model_path,
            spec.mdx,
            tmp_dir=tmp_dir,
            stage_name="separate",
            overlap=overlap,
            num_threads=num_threads,
            on_stage=on_stage,
            on_progress=on_progress,
        )

        # Write instrumental.wav immediately after Pass 1 so it stays off RAM during dereverb/lead.
        vocals_cur_wav = tmp_dir / "vocals_cur.wav"
        if spec.mdx.primary_stem == "vocals":
            os.replace(primary_pred_wav, vocals_cur_wav)
            instrumental_stats = _subtract_wavs_streaming(
                orig_stereo_wav, vocals_cur_wav, instrumental_path
            )
        else:
            os.replace(primary_pred_wav, instrumental_path)
            instrumental_stats = compute_wav_audio_stats(
                instrumental_path, file_size_bytes=instrumental_path.stat().st_size
            )
            _subtract_wavs_streaming(orig_stereo_wav, instrumental_path, vocals_cur_wav)
        if created_norm:
            norm_in_wav.unlink(missing_ok=True)
        gc.collect()

        # De-reverb before lead isolation so stereo reverb doesn't look like backing harmonies.
        if dereverb_spec is not None and dereverb_path is not None and resolved_dereverb_id is not None:
            assert dereverb_spec.mdx is not None
            vocals_wet_path = work_path / "vocals_wet.wav"
            vocals_wet_stats, dereverb_chunks = _run_dereverb_step(
                vocals_cur_wav,
                vocals_cur_wav,
                vocals_wet_path,
                orig_sr=orig_sr,
                orig_n=orig_n,
                model_id=resolved_dereverb_id,
                model_path=dereverb_path,
                params=dereverb_spec.mdx,
                tmp_dir=tmp_dir,
                overlap=overlap,
                num_threads=num_threads,
                remove_src=True,
                on_stage=on_stage,
                on_progress=on_progress,
            )
            gc.collect()

        if lead_spec is not None and lead_path is not None and lead_model_id is not None:
            assert lead_spec.mdx is not None
            (
                lead_chunks,
                lead_fallback_reason,
                vocals_backing_path,
                vocals_backing_stats,
                _,
            ) = _run_lead_step(
                vocals_cur_wav,
                vocals_cur_wav,
                work_path / "vocals_backing.wav",
                orig_sr=orig_sr,
                orig_n=orig_n,
                model_id=lead_model_id,
                model_path=lead_path,
                params=lead_spec.mdx,
                tmp_dir=tmp_dir,
                lead_fallback=lead_fallback,
                overlap=overlap,
                num_threads=num_threads,
                on_stage=on_stage,
                on_progress=on_progress,
            )
            gc.collect()

        _emit_stage("write", "Writing 32-bit float WAV stems")
        os.replace(vocals_cur_wav, vocals_path)
        vocals_stats = compute_wav_audio_stats(
            vocals_path, file_size_bytes=vocals_path.stat().st_size
        )

    return SeparationResult(
        vocals_path=vocals_path,
        instrumental_path=instrumental_path,
        model_id=model_id,
        sample_rate=orig_sr,
        num_samples=orig_n,
        lead_model_id=lead_model_id,
        dereverb_model_id=resolved_dereverb_id,
        vocals_backing_path=vocals_backing_path,
        vocals_wet_path=vocals_wet_path,
        lead_fallback_reason=lead_fallback_reason,
        elapsed_sec=time.monotonic() - t0,
        chunks_processed=chunks_processed,
        lead_chunks=lead_chunks,
        dereverb_chunks=dereverb_chunks,
        input_stats=input_stats,
        vocals_stats=vocals_stats,
        instrumental_stats=instrumental_stats,
        vocals_backing_stats=vocals_backing_stats,
        vocals_wet_stats=vocals_wet_stats,
    )


def _run_dereverb_step(
    src_wav: Path,
    dst_wav: Path,
    wet_backup_wav: Path,
    *,
    orig_sr: int,
    orig_n: int,
    model_id: str,
    model_path: Path,
    params: MdxNetParams,
    tmp_dir: Path,
    overlap: float,
    num_threads: int,
    remove_src: bool,
    on_stage: Callable[[str, str], None] | None,
    on_progress: Callable[[str, int, int], None] | None,
) -> tuple[AudioStats, int | None]:
    shutil.copyfile(src_wav, wet_backup_wav)
    wet_stats = compute_wav_audio_stats(
        wet_backup_wav, file_size_bytes=wet_backup_wav.stat().st_size
    )
    if remove_src and src_wav != wet_backup_wav:
        src_wav.unlink(missing_ok=True)

    derev_pred_wav = tmp_dir / "derev_pred.wav"
    dereverb_chunks = _run_mdx_pass_wav(
        wet_backup_wav,
        derev_pred_wav,
        orig_sr,
        orig_n,
        model_id,
        model_path,
        params,
        tmp_dir=tmp_dir,
        stage_name="dereverb",
        overlap=overlap,
        num_threads=num_threads,
        on_stage=on_stage,
        on_progress=on_progress,
    )
    if params.primary_stem == "reverb":
        _subtract_wavs_streaming(wet_backup_wav, derev_pred_wav, dst_wav)
        derev_pred_wav.unlink(missing_ok=True)
    else:
        os.replace(derev_pred_wav, dst_wav)
    return wet_stats, dereverb_chunks


def _run_lead_step(
    src_wav: Path,
    dst_wav: Path,
    backing_out_wav: Path,
    *,
    orig_sr: int,
    orig_n: int,
    model_id: str,
    model_path: Path,
    params: MdxNetParams,
    tmp_dir: Path,
    lead_fallback: bool,
    overlap: float,
    num_threads: int,
    on_stage: Callable[[str, str], None] | None,
    on_progress: Callable[[str, int, int], None] | None,
) -> tuple[int | None, str | None, Path | None, AudioStats | None, bool]:
    pre_lead_stats = compute_wav_audio_stats(src_wav)
    lead_pred_wav = tmp_dir / "lead_pred.wav"
    lead_chunks = _run_mdx_pass_wav(
        src_wav,
        lead_pred_wav,
        orig_sr,
        orig_n,
        model_id,
        model_path,
        params,
        tmp_dir=tmp_dir,
        stage_name="lead",
        overlap=overlap,
        num_threads=num_threads,
        on_stage=on_stage,
        on_progress=on_progress,
    )
    lead_cand_wav = tmp_dir / "lead_cand.wav"
    if params.primary_stem in ("vocals", "lead_vocals"):
        os.replace(lead_pred_wav, lead_cand_wav)
        post_lead_stats = compute_wav_audio_stats(lead_cand_wav)
        backing_is_lead_pred = False
    else:
        post_lead_stats = _subtract_wavs_streaming(src_wav, lead_pred_wav, lead_cand_wav)
        backing_is_lead_pred = True

    lead_collapsed = (
        lead_fallback
        and pre_lead_stats.active_ratio >= LEAD_MIN_PRE_ACTIVE_RATIO
        and (
            post_lead_stats.active_ratio < LEAD_MIN_ACTIVE_RETENTION * pre_lead_stats.active_ratio
            or post_lead_stats.rms_dbfs < pre_lead_stats.rms_dbfs - LEAD_MAX_RMS_DROP_DB
        )
    )
    if lead_collapsed:
        fallback_reason = (
            f"active vocals dropped {pre_lead_stats.active_ratio * 100.0:.0f}% -> "
            f"{post_lead_stats.active_ratio * 100.0:.0f}% "
            f"({post_lead_stats.rms_dbfs - pre_lead_stats.rms_dbfs:+.1f} dB); "
            "kept full vocals (likely stereo-doubled lead)"
        )
        if on_stage is not None:
            on_stage("lead_fallback", f"Lead isolation skipped: {fallback_reason}")
        lead_cand_wav.unlink(missing_ok=True)
        lead_pred_wav.unlink(missing_ok=True)
        return lead_chunks, fallback_reason, None, None, False

    if backing_is_lead_pred:
        os.replace(lead_pred_wav, backing_out_wav)
        backing_stats = compute_wav_audio_stats(
            backing_out_wav, file_size_bytes=backing_out_wav.stat().st_size
        )
    else:
        backing_stats = _subtract_wavs_streaming(src_wav, lead_cand_wav, backing_out_wav)
    os.replace(lead_cand_wav, dst_wav)
    return lead_chunks, None, backing_out_wav, backing_stats, True


def dereverb_vocals(
    vocals_wav: str | Path,
    work_dir: str | Path,
    *,
    model_id: str = DEFAULT_DEREVERB_MODEL,
    models_dir: str | Path | None = None,
    overlap: float = 0.25,
    num_threads: int = 2,
    max_duration_sec: float = MAX_DURATION_SEC,
    on_stage: Callable[[str, str], None] | None = None,
    on_progress: Callable[[str, int, int], None] | None = None,
) -> DereverbResult:
    """Apply MDX de-reverb to a vocal stem, saving vocals_wet.wav and updating vocals.wav."""
    t0 = time.monotonic()
    if isinstance(max_duration_sec, bool) or not math.isfinite(max_duration_sec) or max_duration_sec <= 0.0:
        raise ValueError(f"max_duration_sec must be positive and finite, got {max_duration_sec!r}")

    meta = inspect_wav_file(vocals_wav, max_duration_sec=max_duration_sec, error_cls=SeparationError)
    resolved = meta.path

    spec = get_model_spec(model_id)
    if spec.stage != "dereverb" or spec.mdx is None:
        raise SeparationError(f"model {model_id!r} has stage {spec.stage!r}, expected 'dereverb'")
    model_path = verify_model(model_id, models_dir=models_dir)

    work_path = Path(work_dir)
    work_path.mkdir(parents=True, exist_ok=True)
    vocals_out_path = work_path / "vocals.wav"
    vocals_wet_path = work_path / "vocals_wet.wav"

    with tempfile.TemporaryDirectory(dir=work_path, prefix=".derev_tmp_") as tmp_name:
        tmp_dir = Path(tmp_name)
        norm_in_wav = tmp_dir / "input_stereo.wav"
        _, orig_sr, orig_n, created_norm = _scan_wav_to_stereo_and_stats(
            resolved, norm_in_wav, file_size_bytes=None
        )
        src_stereo_wav = norm_in_wav if created_norm else resolved

        dry_tmp_wav = tmp_dir / "vocals_dry.wav"
        vocals_wet_stats, dereverb_chunks = _run_dereverb_step(
            src_stereo_wav,
            dry_tmp_wav,
            vocals_wet_path,
            orig_sr=orig_sr,
            orig_n=orig_n,
            model_id=model_id,
            model_path=model_path,
            params=spec.mdx,
            tmp_dir=tmp_dir,
            overlap=overlap,
            num_threads=num_threads,
            remove_src=created_norm,
            on_stage=on_stage,
            on_progress=on_progress,
        )
        os.replace(dry_tmp_wav, vocals_out_path)
        vocals_stats = compute_wav_audio_stats(
            vocals_out_path, file_size_bytes=vocals_out_path.stat().st_size
        )

    return DereverbResult(
        vocals_path=vocals_out_path,
        vocals_wet_path=vocals_wet_path,
        model_id=model_id,
        chunks=dereverb_chunks,
        vocals_stats=vocals_stats,
        vocals_wet_stats=vocals_wet_stats,
        elapsed_sec=time.monotonic() - t0,
    )


def isolate_lead_vocals(
    vocals_wav: str | Path,
    work_dir: str | Path,
    *,
    model_id: str = DEFAULT_LEAD_MODEL,
    lead_fallback: bool = True,
    models_dir: str | Path | None = None,
    overlap: float = 0.25,
    num_threads: int = 2,
    max_duration_sec: float = MAX_DURATION_SEC,
    on_stage: Callable[[str, str], None] | None = None,
    on_progress: Callable[[str, int, int], None] | None = None,
) -> LeadIsolationResult:
    """Isolate centered lead vocals, writing vocals_backing.wav and updating vocals.wav."""
    t0 = time.monotonic()
    if isinstance(max_duration_sec, bool) or not math.isfinite(max_duration_sec) or max_duration_sec <= 0.0:
        raise ValueError(f"max_duration_sec must be positive and finite, got {max_duration_sec!r}")

    meta = inspect_wav_file(vocals_wav, max_duration_sec=max_duration_sec, error_cls=SeparationError)
    resolved = meta.path

    spec = get_model_spec(model_id)
    if spec.stage != "lead" or spec.mdx is None:
        raise SeparationError(f"model {model_id!r} has stage {spec.stage!r}, expected 'lead'")
    model_path = verify_model(model_id, models_dir=models_dir)

    work_path = Path(work_dir)
    work_path.mkdir(parents=True, exist_ok=True)
    vocals_out_path = work_path / "vocals.wav"
    backing_target_path = work_path / "vocals_backing.wav"

    with tempfile.TemporaryDirectory(dir=work_path, prefix=".lead_tmp_") as tmp_name:
        tmp_dir = Path(tmp_name)
        norm_in_wav = tmp_dir / "input_stereo.wav"
        _, orig_sr, orig_n, created_norm = _scan_wav_to_stereo_and_stats(
            resolved, norm_in_wav, file_size_bytes=None
        )
        src_stereo_wav = norm_in_wav if created_norm else resolved

        lead_tmp_wav = tmp_dir / "vocals_lead.wav"
        (
            lead_chunks,
            fallback_reason,
            vocals_backing_path,
            vocals_backing_stats,
            replaced,
        ) = _run_lead_step(
            src_stereo_wav,
            lead_tmp_wav,
            backing_target_path,
            orig_sr=orig_sr,
            orig_n=orig_n,
            model_id=model_id,
            model_path=model_path,
            params=spec.mdx,
            tmp_dir=tmp_dir,
            lead_fallback=lead_fallback,
            overlap=overlap,
            num_threads=num_threads,
            on_stage=on_stage,
            on_progress=on_progress,
        )
        if replaced:
            os.replace(lead_tmp_wav, vocals_out_path)
        elif resolved.resolve() != vocals_out_path.resolve():
            shutil.copyfile(src_stereo_wav, vocals_out_path)

        vocals_stats = compute_wav_audio_stats(
            vocals_out_path, file_size_bytes=vocals_out_path.stat().st_size
        )

    return LeadIsolationResult(
        vocals_path=vocals_out_path,
        vocals_backing_path=vocals_backing_path,
        model_id=model_id,
        chunks=lead_chunks,
        vocals_stats=vocals_stats,
        vocals_backing_stats=vocals_backing_stats,
        fallback_reason=fallback_reason,
        elapsed_sec=time.monotonic() - t0,
    )
