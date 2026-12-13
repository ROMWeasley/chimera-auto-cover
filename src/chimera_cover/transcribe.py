"""Offline CPU Whisper speech recognition and Silero VAD chunking for EN/DE vocals."""

from __future__ import annotations

import gc
import json
import math
import os
import re
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from chimera_cover._audio import inspect_wav_file, read_wav_mono, resample_mono
from chimera_cover.ir import (
    MAX_DURATION_SEC,
    MAX_SAMPLE_RATE,
    MIN_SAMPLE_RATE,
    _require_nonneg,
    _require_pos,
)
from chimera_cover.models import (
    DEFAULT_ASR_MODEL,
    DEFAULT_VAD_MODEL,
    ModelError,
    get_model_spec,
    model_local_status,
    verify_model,
)

TRANSCRIPT_SCHEMA_VERSION = 1
WHISPER_SAMPLE_RATE = 16_000
DEFAULT_MAX_CHUNK_SEC = 12.0
DEFAULT_ACTIVITY_DBFS = -45.0
DEFAULT_MIN_SILENCE_SEC = 0.5
DEFAULT_PAD_SEC = 0.35
SUPPORTED_ASR_LANGUAGES = frozenset({"en", "de", "auto"})

ASR_TARGET_PEAK_DBFS = -1.0
ASR_MAX_GAIN_DB = 30.0
ASR_MIN_SIGNAL_PEAK = 1e-4

DEFAULT_VAD_THRESHOLD = 0.35
DEFAULT_VAD_NEG_THRESHOLD = 0.20
DEFAULT_VAD_MIN_SPEECH_SEC = 0.15
DEFAULT_VAD_MIN_SILENCE_SEC = 0.35
DEFAULT_VAD_PAD_SEC = 0.25

DEFAULT_NUM_BEAMS = 5
DEFAULT_TEMPERATURES: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6)
DEFAULT_COMPRESSION_RATIO_THRESHOLD = 2.0
DEFAULT_LOGPROB_THRESHOLD = -1.0
DEFAULT_NO_SPEECH_THRESHOLD = 0.6

_MUSIC_SYMBOLS_RE = re.compile(r"[♪♫🎵🎶]+")
_NON_SPEECH_TAG_RE = re.compile(
    r"[\[(]\s*(?:music|musik|singing|gesang|instrumental|applause|applaus|"
    r"laughter|lachen|silence|stille|blank_audio|noise|inhale|exhale)\s*[\])]",
    flags=re.IGNORECASE,
)
_REPEAT_WORD_RE = re.compile(r"\b([^\W\d_]+)(?:[\s,]+\1){7,}\b", flags=re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")
_LANG_TOKEN_RE = re.compile(r"^<\|([a-z]{2,3})\|>$")


class TranscribeError(RuntimeError):
    """Raised when audio validation, VAD/Whisper execution, or transcript I/O fails."""


@dataclass(frozen=True, slots=True)
class TranscriptSegment:
    """Time-bounded transcribed lyric line or phrase segment."""

    text: str
    start_sec: float
    end_sec: float

    def validate(self, prefix: str = "segments") -> None:
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError(f"{prefix}.text must be a non-empty string")
        start = _require_nonneg(self.start_sec, f"{prefix}.start_sec")
        end = _require_nonneg(self.end_sec, f"{prefix}.end_sec")
        if end < start:
            raise ValueError(f"{prefix} must satisfy end_sec >= start_sec, got {start}..{end}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "start_sec": round(float(self.start_sec), 4),
            "end_sec": round(float(self.end_sec), 4),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TranscriptSegment:
        return cls(
            text=str(data["text"]),
            start_sec=float(data["start_sec"]),
            end_sec=float(data["end_sec"]),
        )


@dataclass(slots=True)
class Transcript:
    """Versioned Whisper vocal transcription artifact."""

    source_path: str
    language: str
    model_id: str
    duration_sec: float
    sample_rate: int = WHISPER_SAMPLE_RATE
    schema_version: int = TRANSCRIPT_SCHEMA_VERSION
    segments: list[TranscriptSegment] = field(default_factory=list)
    text: str = ""
    detected_language: str | None = None
    elapsed_sec: float | None = None

    def validate(self) -> None:
        if isinstance(self.schema_version, bool) or self.schema_version != TRANSCRIPT_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported transcript schema_version: {self.schema_version!r} "
                f"(expected {TRANSCRIPT_SCHEMA_VERSION})"
            )
        for name, val in (
            ("source_path", self.source_path),
            ("language", self.language),
            ("model_id", self.model_id),
        ):
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if self.detected_language is not None and (
            not isinstance(self.detected_language, str) or not self.detected_language.strip()
        ):
            raise ValueError("detected_language must be a non-empty string when provided")
        if isinstance(self.sample_rate, bool) or not isinstance(self.sample_rate, int):
            raise ValueError(f"sample_rate must be an int, got {self.sample_rate!r}")
        if not (MIN_SAMPLE_RATE <= self.sample_rate <= MAX_SAMPLE_RATE):
            raise ValueError(f"sample_rate out of bounds: {self.sample_rate}")
        dur = _require_pos(self.duration_sec, "duration_sec")
        if dur > MAX_DURATION_SEC:
            raise ValueError(f"duration_sec exceeds {MAX_DURATION_SEC}: {dur}")
        if not isinstance(self.text, str):
            raise ValueError("text must be a string")

        prev_end = 0.0
        for idx, seg in enumerate(self.segments):
            seg.validate(f"segments[{idx}]")
            if seg.start_sec + 1e-6 < prev_end:
                raise ValueError(
                    f"segments[{idx}] overlaps previous segment ({seg.start_sec} < {prev_end})"
                )
            if seg.end_sec > dur + 1e-4:
                raise ValueError(
                    f"segments[{idx}].end_sec ({seg.end_sec}) exceeds duration_sec ({dur})"
                )
            prev_end = seg.end_sec

    def to_lyrics_text(self) -> str:
        lines = [seg.text.strip() for seg in self.segments if seg.text.strip()]
        if not lines:
            return ""
        return "\n".join(lines) + "\n"

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        out: dict[str, Any] = {
            "schema_version": self.schema_version,
            "source_path": self.source_path,
            "language": self.language,
            "model_id": self.model_id,
            "sample_rate": self.sample_rate,
            "duration_sec": round(float(self.duration_sec), 4),
            "detected_language": self.detected_language,
            "text": self.text,
            "segments": [s.to_dict() for s in self.segments],
        }
        return {k: v for k, v in out.items() if v is not None}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Transcript:
        return cls(
            schema_version=int(data.get("schema_version", TRANSCRIPT_SCHEMA_VERSION)),
            source_path=str(data["source_path"]),
            language=str(data["language"]),
            model_id=str(data["model_id"]),
            sample_rate=int(data.get("sample_rate", WHISPER_SAMPLE_RATE)),
            duration_sec=float(data["duration_sec"]),
            detected_language=data.get("detected_language"),
            text=str(data.get("text", "")),
            segments=[TranscriptSegment.from_dict(s) for s in data.get("segments", [])],
        )


@dataclass(slots=True)
class TranscribeResult:
    """Outputs produced by Whisper vocal transcription."""

    transcript: Transcript
    transcript_path: Path | None = None
    lyrics_path: Path | None = None


def save_transcript(transcript: Transcript, path: str | Path) -> Path:
    """Validate and write a Transcript JSON artifact."""
    payload = transcript.to_dict()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def load_transcript(path: str | Path) -> Transcript:
    """Load and validate a Transcript JSON artifact."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Transcript JSON root must be an object")
    transcript = Transcript.from_dict(data)
    transcript.validate()
    return transcript


def clean_transcript_text(raw_text: str) -> str:
    """Remove Whisper non-speech artifacts and collapse repetition loops."""
    if not isinstance(raw_text, str):
        return ""
    cleaned = _MUSIC_SYMBOLS_RE.sub(" ", raw_text)
    cleaned = _NON_SPEECH_TAG_RE.sub(" ", cleaned)
    cleaned = _REPEAT_WORD_RE.sub(r"\1 \1", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def normalize_asr_audio(
    mono_audio: np.ndarray,
    *,
    target_peak_dbfs: float = ASR_TARGET_PEAK_DBFS,
    max_gain_db: float = ASR_MAX_GAIN_DB,
    min_signal_peak: float = ASR_MIN_SIGNAL_PEAK,
) -> np.ndarray:
    """Peak-normalize quiet separated vocals while leaving near-digital silence untouched."""
    if mono_audio.ndim != 1 or mono_audio.size == 0:
        raise TranscribeError(f"expected non-empty 1-D audio array, got shape {mono_audio.shape}")
    arr = np.ascontiguousarray(mono_audio, dtype=np.float32)
    peak = float(np.max(np.abs(arr)))
    if not math.isfinite(peak) or peak < min_signal_peak:
        return arr.copy()
    target_amp = 10.0 ** (target_peak_dbfs / 20.0)
    max_gain = 10.0 ** (max_gain_db / 20.0)
    gain = min(target_amp / peak, max_gain)
    return np.ascontiguousarray(arr * np.float32(gain), dtype=np.float32)


def resolve_vad_model(
    vad_model: str | None,
    *,
    models_dir: str | Path | None = None,
) -> str | None:
    """Resolve optional VAD model ID ('auto' selects installed default or None)."""
    if vad_model is None or not str(vad_model).strip():
        return None
    req = str(vad_model).strip()
    if req == "auto":
        try:
            status, _ = model_local_status(DEFAULT_VAD_MODEL, models_dir=models_dir)
        except ModelError:
            return None
        return DEFAULT_VAD_MODEL if status == "installed" else None

    try:
        spec = get_model_spec(req)
    except ModelError as exc:
        raise TranscribeError(str(exc)) from exc
    if spec.stage != "vad" or spec.vad is None:
        raise TranscribeError(f"model {req!r} has stage {spec.stage!r}, expected 'vad'")
    return req


def detect_speech_probs_silero(
    mono_16k: np.ndarray,
    model_path: str | Path,
    *,
    sample_rate: int = WHISPER_SAMPLE_RATE,
    window_samples: int = 512,
    context_samples: int = 64,
    num_threads: int = 1,
) -> np.ndarray:
    """Run Silero VAD v6.3 ONNX frame-by-frame and return speech probabilities."""
    if mono_16k.ndim != 1 or mono_16k.size == 0:
        raise TranscribeError(f"expected non-empty 1-D audio array, got shape {mono_16k.shape}")
    if sample_rate != WHISPER_SAMPLE_RATE:
        raise ValueError(f"Silero VAD expects {WHISPER_SAMPLE_RATE} Hz audio, got {sample_rate}")
    if window_samples <= 0 or context_samples < 0:
        raise ValueError("window_samples must be positive and context_samples >= 0")

    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, min(4, int(num_threads)))
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.enable_mem_pattern = True
    opts.enable_cpu_mem_arena = False
    opts.log_severity_level = 3

    session = ort.InferenceSession(
        str(model_path),
        providers=["CPUExecutionProvider"],
        sess_options=opts,
    )
    try:
        arr = np.ascontiguousarray(mono_16k, dtype=np.float32)
        rem = arr.size % window_samples
        if rem:
            arr = np.pad(arr, (0, window_samples - rem))
        n_frames = arr.size // window_samples
        probs = np.empty(n_frames, dtype=np.float32)

        state = np.zeros((2, 1, 128), dtype=np.float32)
        context = np.zeros((1, context_samples), dtype=np.float32)
        inp = np.empty((1, context_samples + window_samples), dtype=np.float32)
        sr_arr = np.array(sample_rate, dtype=np.int64)

        for idx in range(n_frames):
            frame = arr[idx * window_samples : (idx + 1) * window_samples]
            # Silero v5/v6 expects [context (64), frame (512)] = 576 samples at 16 kHz.
            if context_samples > 0:
                inp[:, :context_samples] = context
            inp[0, context_samples:] = frame
            out, state = session.run(None, {"input": inp, "state": state, "sr": sr_arr})
            probs[idx] = float(out[0, 0])
            if context_samples > 0:
                np.copyto(context, inp[:, -context_samples:])
        return probs
    finally:
        del session
        gc.collect()


def plan_vad_chunks(
    probs: np.ndarray,
    n_samples: int,
    *,
    sample_rate: int = WHISPER_SAMPLE_RATE,
    window_samples: int = 512,
    threshold: float = DEFAULT_VAD_THRESHOLD,
    neg_threshold: float = DEFAULT_VAD_NEG_THRESHOLD,
    min_speech_sec: float = DEFAULT_VAD_MIN_SPEECH_SEC,
    min_silence_sec: float = DEFAULT_VAD_MIN_SILENCE_SEC,
    pad_sec: float = DEFAULT_VAD_PAD_SEC,
    max_chunk_sec: float = DEFAULT_MAX_CHUNK_SEC,
) -> list[tuple[int, int]]:
    """Plan <=30 s vocal chunks from VAD probabilities using hysteresis and bounded merging."""
    if probs.ndim != 1 or probs.size == 0 or n_samples <= 0:
        return []
    if isinstance(max_chunk_sec, bool) or not math.isfinite(max_chunk_sec) or not (1.0 < max_chunk_sec <= 30.0):
        raise ValueError(f"max_chunk_sec must be in (1.0, 30.0], got {max_chunk_sec!r}")

    min_speech_samples = max(window_samples, int(round(min_speech_sec * sample_rate)))
    min_silence_samples = max(0, int(round(min_silence_sec * sample_rate)))
    pad_samples = max(0, int(round(pad_sec * sample_rate)))
    max_chunk_samples = max(window_samples, int(round(max_chunk_sec * sample_rate)))
    min_split_samples = max(window_samples, int(round(0.55 * max_chunk_sec * sample_rate)))

    raw_spans: list[tuple[int, int]] = []
    in_speech = False
    start_f = 0
    for f_idx, prob in enumerate(probs):
        p = float(prob)
        if not in_speech and p >= threshold:
            in_speech = True
            start_f = f_idx
        elif in_speech and p < neg_threshold:
            in_speech = False
            s = start_f * window_samples
            e = min(n_samples, f_idx * window_samples)
            if (e - s) >= min_speech_samples:
                raw_spans.append((s, e))
    if in_speech:
        s = start_f * window_samples
        e = min(n_samples, int(probs.size) * window_samples)
        if (e - s) >= min_speech_samples:
            raw_spans.append((s, e))

    if not raw_spans:
        return []

    padded_spans = [
        (max(0, s - pad_samples), min(n_samples, e + pad_samples))
        for s, e in raw_spans
    ]

    # Merge short pauses only while the combined chunk fits under max_chunk_samples.
    merged: list[list[int]] = []
    for s, e in padded_spans:
        if (
            merged
            and (s - merged[-1][1]) < min_silence_samples
            and (max(merged[-1][1], e) - merged[-1][0]) <= max_chunk_samples
        ):
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])

    chunks: list[tuple[int, int]] = []
    for s, e in merged:
        cur = s
        while (e - cur) > max_chunk_samples:
            win_lo = cur + min_split_samples
            win_hi = min(e, cur + max_chunk_samples)
            fa = max(0, win_lo // window_samples)
            fb = min(int(probs.size), max(fa + 1, win_hi // window_samples + 1))
            best_f = fa + int(np.argmin(probs[fa:fb]))
            split_at = min(win_hi, max(cur + window_samples, best_f * window_samples + window_samples // 2))
            chunks.append((cur, split_at))
            cur = split_at
        if e > cur:
            chunks.append((cur, e))
    return chunks


def plan_vocal_chunks(
    mono_audio: np.ndarray,
    *,
    sample_rate: int = WHISPER_SAMPLE_RATE,
    max_chunk_sec: float = DEFAULT_MAX_CHUNK_SEC,
    activity_dbfs: float = DEFAULT_ACTIVITY_DBFS,
    min_silence_sec: float = DEFAULT_MIN_SILENCE_SEC,
    pad_sec: float = DEFAULT_PAD_SEC,
) -> list[tuple[int, int]]:
    """Plan energy-gated <=30 s vocal chunks, breaking long spans at quiet dips."""
    if mono_audio.ndim != 1 or mono_audio.size == 0:
        raise TranscribeError(f"expected non-empty 1-D audio array, got shape {mono_audio.shape}")
    if isinstance(sample_rate, bool) or sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate!r}")
    if isinstance(max_chunk_sec, bool) or not math.isfinite(max_chunk_sec) or not (1.0 < max_chunk_sec <= 30.0):
        raise ValueError(f"max_chunk_sec must be in (1.0, 30.0], got {max_chunk_sec!r}")

    n_samples = mono_audio.size
    hop = max(1, int(round(0.1 * sample_rate)))
    n_full = n_samples // hop
    has_tail = n_samples > n_full * hop
    frame_sq = np.empty(n_full + (1 if has_tail else 0), dtype=np.float64)

    frames_per_block = max(1, 65_536 // hop)
    f_pos = 0
    while f_pos < n_full:
        f_end = min(n_full, f_pos + frames_per_block)
        blk = mono_audio[f_pos * hop : f_end * hop].astype(np.float64, copy=False)
        frame_sq[f_pos:f_end] = np.mean((blk * blk).reshape(f_end - f_pos, hop), axis=1)
        f_pos = f_end
    if has_tail:
        tail = mono_audio[n_full * hop :].astype(np.float64, copy=False)
        frame_sq[n_full] = float(np.mean(tail * tail))
    frame_dbfs = 10.0 * np.log10(np.maximum(frame_sq, 1e-12))
    active = frame_dbfs > activity_dbfs
    if not np.any(active):
        return []

    pad_samples = max(0, int(round(pad_sec * sample_rate)))
    min_silence_samples = max(0, int(round(min_silence_sec * sample_rate)))
    max_chunk_samples = max(hop, int(round(max_chunk_sec * sample_rate)))
    min_split_samples = max(hop, int(round(0.65 * max_chunk_sec * sample_rate)))

    padded_active = np.concatenate(([False], active, [False]))
    diff = np.diff(padded_active.astype(np.int8))
    starts_f = np.flatnonzero(diff == 1)
    ends_f = np.flatnonzero(diff == -1)

    merged: list[list[int]] = []
    for fs, fe in zip(starts_f, ends_f):
        s = max(0, int(fs) * hop - pad_samples)
        e = min(n_samples, int(fe) * hop + pad_samples)
        if merged and (s - merged[-1][1]) < min_silence_samples:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])

    chunks: list[tuple[int, int]] = []
    for s, e in merged:
        cur = s
        while (e - cur) > max_chunk_samples:
            win_lo = cur + min_split_samples
            win_hi = min(e, cur + max_chunk_samples)
            fa = max(0, win_lo // hop)
            fb = min(len(frame_dbfs), max(fa + 1, win_hi // hop + 1))
            best_f = fa + int(np.argmin(frame_dbfs[fa:fb]))
            split_at = min(win_hi, max(cur + hop, best_f * hop + hop // 2))
            chunks.append((cur, split_at))
            cur = split_at
        if e > cur:
            chunks.append((cur, e))
    return chunks


def _to_token_ids(obj: Any) -> list[int]:
    """Extract a flat 1-D list of integer token IDs from a tensor, list, or ModelOutput dict."""
    if obj is None:
        return []
    if isinstance(obj, dict):
        obj = obj.get("sequences")
    elif hasattr(obj, "sequences"):
        obj = obj.sequences
    if obj is None:
        return []
    raw = obj.tolist() if hasattr(obj, "tolist") else list(obj)
    if raw and hasattr(raw[0], "tolist"):
        raw = raw[0].tolist()
    elif raw and isinstance(raw[0], (list, tuple)):
        raw = raw[0]
    return [int(t) for t in raw]


def _extract_language_code(token_ids: list[int], tokenizer: Any) -> str | None:
    for tid in token_ids[:4]:
        tok = tokenizer.convert_ids_to_tokens(int(tid))
        if not isinstance(tok, str):
            continue
        match = _LANG_TOKEN_RE.match(tok)
        if match is not None:
            return match.group(1)
    return None


def _select_whisper_dtype(torch_mod: Any) -> Any:
    """Use bfloat16 on CPU when matmul works (keeps large-v3-turbo under ~2.5 GB RSS)."""
    try:
        probe = torch_mod.zeros((4, 4), dtype=torch_mod.bfloat16)
        _ = probe @ probe
        return torch_mod.bfloat16
    except Exception:
        return torch_mod.float32


def _extract_whisper_segments(
    generate_out: Any,
    tokenizer: Any,
    *,
    chunk_start_sec: float,
    chunk_end_sec: float,
    duration_sec: float,
    prev_end_sec: float,
    detect_lang: bool,
    detected_votes: Counter[str],
) -> list[TranscriptSegment]:
    """Convert Whisper generate() output (with or without timestamped segments) into TranscriptSegments."""
    if isinstance(generate_out, dict) and "segments" in generate_out:
        sequences = generate_out.get("sequences")
        lang_detected = False
        if detect_lang and sequences is not None and len(sequences) > 0:
            seq_ids = _to_token_ids(sequences)
            det = _extract_language_code(seq_ids, tokenizer)
            if det is not None:
                detected_votes[det] += 1
                lang_detected = True

        raw_segs = generate_out["segments"][0] if generate_out["segments"] else []
        out_segs: list[TranscriptSegment] = []
        cursor = max(chunk_start_sec, prev_end_sec)
        max_end = min(duration_sec, max(cursor, chunk_end_sec))

        for seg in raw_segs:
            toks = seg.get("tokens")
            if toks is None:
                continue
            seq_ids = _to_token_ids(toks)
            if detect_lang and not lang_detected:
                # Transformers >=5.x strips BOS/lang tokens from `sequences` and `seg["tokens"]`
                # when `return_segments=True`, keeping the full token sequence in `seg["result"]`.
                res_ids = _to_token_ids(seg.get("result"))
                det = _extract_language_code(res_ids, tokenizer) if res_ids else None
                if det is None:
                    det = _extract_language_code(seq_ids, tokenizer)
                if det is not None:
                    detected_votes[det] += 1
                    lang_detected = True
            cleaned = clean_transcript_text(tokenizer.decode(seq_ids, skip_special_tokens=True))
            if not cleaned:
                continue
            rel_start = float(seg.get("start", 0.0))
            rel_end = float(seg.get("end", max_end - chunk_start_sec))
            abs_start = min(max_end, max(cursor, chunk_start_sec + rel_start))
            abs_end = min(max_end, max(abs_start, chunk_start_sec + rel_end))
            out_segs.append(TranscriptSegment(text=cleaned, start_sec=abs_start, end_sec=abs_end))
            cursor = abs_end
        return out_segs

    seq_tensor = generate_out.sequences[0] if hasattr(generate_out, "sequences") else generate_out[0]
    seq = [int(t) for t in seq_tensor.tolist()]
    if detect_lang:
        det = _extract_language_code(seq, tokenizer)
        if det is not None:
            detected_votes[det] += 1
    cleaned = clean_transcript_text(tokenizer.decode(seq, skip_special_tokens=True))
    if not cleaned:
        return []
    abs_start = max(chunk_start_sec, prev_end_sec)
    abs_end = min(duration_sec, max(abs_start, chunk_end_sec))
    return [TranscriptSegment(text=cleaned, start_sec=abs_start, end_sec=abs_end)]


def transcribe_vocals(
    audio_path: str | Path,
    work_dir: str | Path | None = None,
    *,
    language: str = "en",
    model_id: str = DEFAULT_ASR_MODEL,
    vad_model: str | None = "auto",
    models_dir: str | Path | None = None,
    max_chunk_sec: float = DEFAULT_MAX_CHUNK_SEC,
    activity_dbfs: float = DEFAULT_ACTIVITY_DBFS,
    num_beams: int = DEFAULT_NUM_BEAMS,
    num_threads: int = 2,
    max_duration_sec: float = MAX_DURATION_SEC,
    on_stage: Callable[[str, str], None] | None = None,
    on_progress: Callable[[str, int, int], None] | None = None,
) -> TranscribeResult:
    """Transcribe English or German vocals offline using a pinned SafeTensors Whisper bundle."""
    t0 = time.monotonic()

    lang = language.strip().lower() if isinstance(language, str) else ""
    if lang not in SUPPORTED_ASR_LANGUAGES:
        supported = ", ".join(sorted(SUPPORTED_ASR_LANGUAGES))
        raise ValueError(f"unsupported language {language!r}; expected one of: {supported}")
    if isinstance(num_threads, bool) or not isinstance(num_threads, int) or not (1 <= num_threads <= 4):
        raise ValueError(f"num_threads must be an integer in 1..4, got {num_threads!r}")
    if isinstance(num_beams, bool) or not isinstance(num_beams, int) or not (1 <= num_beams <= 10):
        raise ValueError(f"num_beams must be an integer in 1..10, got {num_beams!r}")
    if isinstance(max_chunk_sec, bool) or not math.isfinite(max_chunk_sec) or not (1.0 < max_chunk_sec <= 30.0):
        raise ValueError(f"max_chunk_sec must be in (1.0, 30.0], got {max_chunk_sec!r}")
    if isinstance(activity_dbfs, bool) or not math.isfinite(activity_dbfs):
        raise ValueError(f"activity_dbfs must be finite, got {activity_dbfs!r}")
    if isinstance(max_duration_sec, bool) or not math.isfinite(max_duration_sec) or max_duration_sec <= 0.0:
        raise ValueError(f"max_duration_sec must be positive and finite, got {max_duration_sec!r}")

    def _emit_stage(stage: str, msg: str) -> None:
        if on_stage is not None:
            on_stage(stage, msg)

    try:
        spec = get_model_spec(model_id)
    except ModelError as exc:
        raise TranscribeError(str(exc)) from exc
    if spec.stage != "transcribe" or spec.asr is None:
        raise TranscribeError(f"model {model_id!r} has stage {spec.stage!r}, expected 'transcribe'")

    resolved_vad = resolve_vad_model(vad_model, models_dir=models_dir)

    meta = inspect_wav_file(audio_path, max_duration_sec=max_duration_sec, error_cls=TranscribeError)
    resolved = meta.path
    duration_sec = meta.duration_sec

    _emit_stage("load", f"Verifying SafeTensors bundle ({model_id}) and loading audio")
    try:
        model_dir = verify_model(model_id, models_dir=models_dir)
    except ModelError as exc:
        raise TranscribeError(str(exc)) from exc

    mono, orig_sr = read_wav_mono(resolved, error_cls=TranscribeError)

    target_sr = spec.asr.sample_rate
    mono_16k = normalize_asr_audio(resample_mono(mono, orig_sr, target_sr, error_cls=TranscribeError))
    del mono

    if resolved_vad is not None:
        vad_spec = get_model_spec(resolved_vad)
        assert vad_spec.vad is not None
        _emit_stage("vad", f"Running voice activity detection ({resolved_vad})")
        try:
            vad_path = verify_model(resolved_vad, models_dir=models_dir)
        except ModelError as exc:
            raise TranscribeError(str(exc)) from exc
        probs = detect_speech_probs_silero(
            mono_16k,
            vad_path,
            sample_rate=vad_spec.vad.sample_rate,
            window_samples=vad_spec.vad.window_samples,
            context_samples=vad_spec.vad.context_samples,
            num_threads=num_threads,
        )
        chunks = plan_vad_chunks(
            probs,
            mono_16k.size,
            sample_rate=target_sr,
            window_samples=vad_spec.vad.window_samples,
            max_chunk_sec=max_chunk_sec,
        )
    else:
        chunks = plan_vocal_chunks(
            mono_16k,
            sample_rate=target_sr,
            max_chunk_sec=max_chunk_sec,
            activity_dbfs=activity_dbfs,
        )

    segments: list[TranscriptSegment] = []
    detected_votes: Counter[str] = Counter()

    if chunks:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

        import torch
        from transformers import (
            WhisperFeatureExtractor,
            WhisperForConditionalGeneration,
            WhisperTokenizer,
            WhisperTokenizerFast,
        )
        from transformers.utils import logging as hf_logging

        hf_logging.disable_progress_bar()
        hf_logging.set_verbosity_error()
        torch.set_num_threads(num_threads)

        load_dtype = _select_whisper_dtype(torch)
        dtype_label = str(load_dtype).split(".")[-1]
        _emit_stage("load_model", f"Loading Whisper model ({model_id}, {dtype_label})")
        feature_extractor = WhisperFeatureExtractor.from_pretrained(str(model_dir), local_files_only=True)
        if (model_dir / "tokenizer.json").is_file():
            try:
                tokenizer = WhisperTokenizerFast.from_pretrained(str(model_dir), local_files_only=True)
            except Exception:
                tokenizer = WhisperTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        else:
            tokenizer = WhisperTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        model_kwargs: dict[str, Any] = {
            "local_files_only": True,
            "use_safetensors": True,
            "dtype": load_dtype,
        }
        if load_dtype == torch.bfloat16:
            # PyTorch aarch64 CPU bfloat16 SDPA falls back to an unaccelerated scalar path (~370x slower).
            model_kwargs["attn_implementation"] = "eager"
        model = WhisperForConditionalGeneration.from_pretrained(str(model_dir), **model_kwargs)
        model.eval()
        _emit_stage(
            "transcribe",
            f"Transcribing {len(chunks)} vocal chunks ({model_id}, {dtype_label}, {num_threads} threads)",
        )

        try:
            total_chunks = len(chunks)
            if on_progress is not None:
                on_progress("transcribe", 0, total_chunks)

            if hasattr(model.generation_config, "max_length"):
                model.generation_config.max_length = None

            has_lang_map = bool(getattr(model.generation_config, "lang_to_id", None))
            has_timestamps = getattr(model.generation_config, "no_timestamps_token_id", None) is not None
            max_target_pos = int(getattr(model.config, "max_target_positions", 448) or 448)
            max_new_tokens = max(1, min(224, max_target_pos - 8))

            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "num_beams": num_beams,
                "temperature": DEFAULT_TEMPERATURES,
                "compression_ratio_threshold": DEFAULT_COMPRESSION_RATIO_THRESHOLD,
                "logprob_threshold": DEFAULT_LOGPROB_THRESHOLD,
                "condition_on_prev_tokens": False,
            }
            if has_timestamps:
                gen_kwargs["return_timestamps"] = True
                gen_kwargs["return_segments"] = True
                gen_kwargs["no_speech_threshold"] = DEFAULT_NO_SPEECH_THRESHOLD
            else:
                gen_kwargs["return_timestamps"] = False
            if has_lang_map:
                gen_kwargs["task"] = "transcribe"
                if lang != "auto":
                    gen_kwargs["language"] = lang

            prev_end_sec = 0.0
            with torch.inference_mode():
                for idx, (start_s, end_s) in enumerate(chunks):
                    seg_audio = np.ascontiguousarray(mono_16k[start_s:end_s], dtype=np.float32)
                    feats = feature_extractor(
                        seg_audio,
                        sampling_rate=target_sr,
                        return_tensors="pt",
                    )["input_features"].to(dtype=model.dtype)
                    generate_out = model.generate(feats, **gen_kwargs)
                    chunk_segs = _extract_whisper_segments(
                        generate_out,
                        tokenizer,
                        chunk_start_sec=start_s / target_sr,
                        chunk_end_sec=end_s / target_sr,
                        duration_sec=duration_sec,
                        prev_end_sec=prev_end_sec,
                        detect_lang=(lang == "auto"),
                        detected_votes=detected_votes,
                    )
                    if chunk_segs:
                        segments.extend(chunk_segs)
                        prev_end_sec = chunk_segs[-1].end_sec
                    if on_progress is not None:
                        on_progress("transcribe", idx + 1, total_chunks)
        finally:
            del model, feature_extractor, tokenizer
            gc.collect()
    else:
        _emit_stage("transcribe", "No active vocal frames detected; skipping ASR")

    del mono_16k

    detected_language = (
        detected_votes.most_common(1)[0][0]
        if lang == "auto" and detected_votes
        else (None if lang == "auto" else lang)
    )
    full_text = "\n".join(seg.text for seg in segments)

    transcript = Transcript(
        source_path=str(resolved),
        language=lang,
        model_id=model_id,
        duration_sec=duration_sec,
        sample_rate=target_sr,
        segments=segments,
        text=full_text,
        detected_language=detected_language,
        elapsed_sec=time.monotonic() - t0,
    )
    transcript.validate()

    transcript_path: Path | None = None
    lyrics_path: Path | None = None
    if work_dir is not None:
        _emit_stage("write", "Writing transcript.json and lyrics.txt")
        out_dir = Path(work_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        transcript_path = save_transcript(transcript, out_dir / "transcript.json")
        lyrics_path = out_dir / "lyrics.txt"
        lyrics_path.write_text(transcript.to_lyrics_text(), encoding="utf-8")

    return TranscribeResult(
        transcript=transcript,
        transcript_path=transcript_path,
        lyrics_path=lyrics_path,
    )
