"""Stage 1 offline MDX-Net stem separation and de-reverb via onnxruntime."""

from __future__ import annotations

import gc
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
import scipy.signal
import soundfile as sf

from chimera_cover.ingest import IngestError, _validate_input_file
from chimera_cover.ir import MAX_DURATION_SEC, MAX_SAMPLE_RATE, MIN_SAMPLE_RATE
from chimera_cover.models import (
    DEFAULT_VOCAL_MODEL,
    MdxNetParams,
    get_model_spec,
    verify_model,
)


class SeparationError(RuntimeError):
    """Raised when input validation, ONNX session setup, or stem separation fails."""


@dataclass(slots=True)
class SeparationResult:
    """Output paths and metadata produced by Stage 1 stem separation."""

    vocals_path: Path
    instrumental_path: Path
    model_id: str
    sample_rate: int
    num_samples: int
    dereverb_model_id: str | None = None
    vocals_wet_path: Path | None = None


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
    if audio.ndim != 2 or audio.shape[0] != 2:
        raise SeparationError(f"expected (2, N) stereo array, got shape {audio.shape}")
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


def _create_ort_session(model_path: Path, *, num_threads: int = 2) -> ort.InferenceSession:
    if isinstance(num_threads, bool) or not isinstance(num_threads, int) or not (1 <= num_threads <= 4):
        raise ValueError(f"num_threads must be an integer in 1..4, got {num_threads!r}")

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = num_threads
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.enable_mem_pattern = True
    opts.enable_cpu_mem_arena = True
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


def run_mdx_onnx(
    stereo: np.ndarray,
    model_path: Path,
    params: MdxNetParams,
    *,
    overlap: float = 0.25,
    num_threads: int = 2,
) -> np.ndarray:
    """Run windowed overlap-add MDX-Net ONNX inference on (2, N) audio at params.sample_rate."""
    if stereo.ndim != 2 or stereo.shape[0] != 2 or stereo.shape[1] == 0:
        raise SeparationError(f"expected non-empty (2, N) stereo audio, got shape {stereo.shape}")
    if isinstance(overlap, bool) or not math.isfinite(overlap) or not (0.0 <= overlap <= 0.75):
        raise ValueError(f"overlap must be in [0.0, 0.75], got {overlap!r}")
    if not np.all(np.isfinite(stereo)):
        raise SeparationError("input audio contains non-finite (NaN/Inf) samples")

    peak = float(np.max(np.abs(stereo)))
    if peak <= 1e-8:
        return np.zeros_like(stereo, dtype=np.float32)

    mix = (stereo / peak).astype(np.float32, copy=False)
    trim = params.n_fft // 2
    chunk_size = params.hop_length * (params.dim_t - 1)
    gen_size = chunk_size - 2 * trim
    if gen_size <= 0:
        raise SeparationError(
            f"invalid MDX-Net windowing: chunk_size={chunk_size} must exceed 2*trim={2 * trim}"
        )

    n_samples = mix.shape[1]
    right_pad = max(trim, chunk_size - trim - n_samples)
    padded = np.concatenate(
        [np.zeros((2, trim), dtype=np.float32), mix, np.zeros((2, right_pad), dtype=np.float32)],
        axis=1,
    )
    padded_len = padded.shape[1]

    step = gen_size if overlap == 0.0 else max(1, int(round((1.0 - overlap) * chunk_size)))
    starts = list(range(0, max(1, padded_len - chunk_size + 1), step))
    if starts[-1] + chunk_size < padded_len:
        starts.append(padded_len - chunk_size)

    result = np.zeros((2, padded_len), dtype=np.float32)
    divider = np.zeros((padded_len,), dtype=np.float32)
    chunk_win = (
        scipy.signal.windows.hann(chunk_size, sym=False).astype(np.float32)
        if overlap > 0.0
        else None
    )

    session = _create_ort_session(model_path, num_threads=num_threads)
    try:
        in_name, out_name = _validate_mdx_session_io(session, params)
        for start in starts:
            chunk = padded[:, start : start + chunk_size]
            spec_in = mdx_stft(
                chunk,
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
            if chunk_win is not None:
                result[:, start : start + chunk_size] += pred * chunk_win
                divider[start : start + chunk_size] += chunk_win
            else:
                result[:, start + trim : start + chunk_size - trim] += pred[:, trim : chunk_size - trim]
                divider[start + trim : start + chunk_size - trim] += 1.0
    finally:
        del session

    out = result / np.maximum(divider, 1e-8)
    out = out[:, trim : trim + n_samples] * (peak * params.compensate)
    return np.ascontiguousarray(out, dtype=np.float32)


def _to_stereo_2n(data: np.ndarray) -> np.ndarray:
    if data.ndim != 2 or data.shape[0] == 0:
        raise SeparationError(f"expected non-empty audio frames, got shape {data.shape}")
    if data.shape[1] == 1:
        mono = data[:, 0]
        return np.ascontiguousarray(np.vstack([mono, mono]), dtype=np.float32)
    if data.shape[1] == 2:
        return np.ascontiguousarray(data.T, dtype=np.float32)
    raise SeparationError(
        f"expected mono or stereo WAV, got {data.shape[1]} channels; run chimera-cover ingest first"
    )


def separate_audio(
    audio_path: str | Path,
    work_dir: str | Path,
    *,
    model_id: str = DEFAULT_VOCAL_MODEL,
    dereverb_model_id: str | None = None,
    models_dir: str | Path | None = None,
    overlap: float = 0.25,
    num_threads: int = 2,
    max_duration_sec: float = MAX_DURATION_SEC,
) -> SeparationResult:
    """Separate a local WAV file into vocals.wav and instrumental.wav strictly offline."""
    if isinstance(max_duration_sec, bool) or not math.isfinite(max_duration_sec) or max_duration_sec <= 0.0:
        raise ValueError(f"max_duration_sec must be positive and finite, got {max_duration_sec!r}")

    try:
        resolved = _validate_input_file(audio_path)
    except IngestError as exc:
        raise SeparationError(str(exc)) from exc

    try:
        info = sf.info(str(resolved))
    except Exception as exc:
        raise SeparationError(f"failed to read audio header for {resolved}: {exc}") from exc

    if not (MIN_SAMPLE_RATE <= info.samplerate <= MAX_SAMPLE_RATE):
        raise SeparationError(
            f"sample rate {info.samplerate} Hz outside supported range {MIN_SAMPLE_RATE}..{MAX_SAMPLE_RATE}"
        )
    if info.frames <= 0:
        raise SeparationError(f"input audio contains zero frames: {resolved}")
    duration_sec = info.frames / info.samplerate
    if duration_sec > max_duration_sec:
        raise SeparationError(
            f"audio duration {duration_sec:.2f}s exceeds limit of {max_duration_sec:.2f}s"
        )
    if info.channels not in (1, 2):
        raise SeparationError(
            f"expected mono or stereo WAV, got {info.channels} channels; run chimera-cover ingest first"
        )

    spec = get_model_spec(model_id)
    if spec.stage != "separate":
        raise SeparationError(f"model {model_id!r} has stage {spec.stage!r}, expected 'separate'")
    model_path = verify_model(model_id, models_dir=models_dir)

    dereverb_spec = None
    dereverb_path: Path | None = None
    if dereverb_model_id is not None:
        dereverb_spec = get_model_spec(dereverb_model_id)
        if dereverb_spec.stage != "dereverb":
            raise SeparationError(
                f"model {dereverb_model_id!r} has stage {dereverb_spec.stage!r}, expected 'dereverb'"
            )
        dereverb_path = verify_model(dereverb_model_id, models_dir=models_dir)

    raw_audio, orig_sr = sf.read(str(resolved), dtype="float32", always_2d=True)
    orig_stereo = _to_stereo_2n(raw_audio)
    del raw_audio
    if not np.all(np.isfinite(orig_stereo)):
        raise SeparationError("input audio contains non-finite (NaN/Inf) samples")
    orig_n = orig_stereo.shape[1]

    model_in = resample_stereo(orig_stereo, orig_sr, spec.mdx.sample_rate)
    primary_model_sr = run_mdx_onnx(
        model_in,
        model_path,
        spec.mdx,
        overlap=overlap,
        num_threads=num_threads,
    )
    del model_in
    primary_orig = resample_stereo(
        primary_model_sr,
        spec.mdx.sample_rate,
        orig_sr,
        target_len=orig_n,
    )
    del primary_model_sr

    if spec.mdx.primary_stem == "vocals":
        vocals = primary_orig
        instrumental = np.ascontiguousarray(orig_stereo - vocals, dtype=np.float32)
    else:
        instrumental = primary_orig
        vocals = np.ascontiguousarray(orig_stereo - instrumental, dtype=np.float32)
    del orig_stereo, primary_orig
    gc.collect()

    work_path = Path(work_dir)
    work_path.mkdir(parents=True, exist_ok=True)
    vocals_path = work_path / "vocals.wav"
    instrumental_path = work_path / "instrumental.wav"
    vocals_wet_path: Path | None = None

    if dereverb_spec is not None and dereverb_path is not None:
        vocals_wet_path = work_path / "vocals_wet.wav"
        sf.write(str(vocals_wet_path), vocals.T, orig_sr, subtype="FLOAT")

        wet_in = resample_stereo(vocals, orig_sr, dereverb_spec.mdx.sample_rate)
        pred_model_sr = run_mdx_onnx(
            wet_in,
            dereverb_path,
            dereverb_spec.mdx,
            overlap=overlap,
            num_threads=num_threads,
        )
        del wet_in
        pred_orig = resample_stereo(
            pred_model_sr,
            dereverb_spec.mdx.sample_rate,
            orig_sr,
            target_len=orig_n,
        )
        del pred_model_sr

        if dereverb_spec.mdx.primary_stem == "reverb":
            vocals = np.ascontiguousarray(vocals - pred_orig, dtype=np.float32)
        else:
            vocals = pred_orig
        del pred_orig
        gc.collect()

    sf.write(str(vocals_path), vocals.T, orig_sr, subtype="FLOAT")
    sf.write(str(instrumental_path), instrumental.T, orig_sr, subtype="FLOAT")

    return SeparationResult(
        vocals_path=vocals_path,
        instrumental_path=instrumental_path,
        model_id=model_id,
        sample_rate=orig_sr,
        num_samples=orig_n,
        dereverb_model_id=dereverb_model_id,
        vocals_wet_path=vocals_wet_path,
    )
