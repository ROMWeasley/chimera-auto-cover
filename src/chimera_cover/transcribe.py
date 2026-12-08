"""Stage 3b offline CPU Whisper speech recognition for English and German vocals."""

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
import soundfile as sf

from chimera_cover.analyze import resample_mono
from chimera_cover.ingest import IngestError, _validate_input_file
from chimera_cover.ir import (
    MAX_DURATION_SEC,
    MAX_SAMPLE_RATE,
    MIN_SAMPLE_RATE,
    _require_nonneg,
    _require_pos,
)
from chimera_cover.models import DEFAULT_ASR_MODEL, ModelError, get_model_spec, verify_model

TRANSCRIPT_SCHEMA_VERSION = 1
WHISPER_SAMPLE_RATE = 16_000
DEFAULT_MAX_CHUNK_SEC = 28.0
DEFAULT_ACTIVITY_DBFS = -45.0
DEFAULT_MIN_SILENCE_SEC = 1.0
DEFAULT_PAD_SEC = 0.35
SUPPORTED_ASR_LANGUAGES = frozenset({"en", "de", "auto"})

_MUSIC_SYMBOLS_RE = re.compile(r"[♪♫🎵🎶]+")
_NON_SPEECH_TAG_RE = re.compile(
    r"[\[(]\s*(?:music|musik|singing|gesang|instrumental|applause|applaus|"
    r"laughter|lachen|silence|stille|blank_audio|noise|inhale|exhale)\s*[\])]",
    flags=re.IGNORECASE,
)
_REPEAT_WORD_RE = re.compile(r"\b([^\W\d_]+)(?:[\s,]+\1){3,}\b", flags=re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")
_LANG_TOKEN_RE = re.compile(r"^<\|([a-z]{2,3})\|>$")


class TranscribeError(RuntimeError):
    """Raised when audio validation, Whisper ASR execution, or transcript I/O fails."""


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
    """Versioned Stage 3b Whisper vocal transcription artifact."""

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
    """Outputs produced by Stage 3b Whisper vocal transcription."""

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
    sq = mono_audio.astype(np.float64, copy=False) ** 2

    frame_sq_parts: list[np.ndarray] = []
    if n_full > 0:
        frame_sq_parts.append(np.mean(sq[: n_full * hop].reshape(n_full, hop), axis=1))
    if n_samples > n_full * hop:
        frame_sq_parts.append(np.array([float(np.mean(sq[n_full * hop :]))], dtype=np.float64))

    frame_sq = frame_sq_parts[0] if len(frame_sq_parts) == 1 else np.concatenate(frame_sq_parts)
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


def _extract_language_code(token_ids: list[int], tokenizer: Any) -> str | None:
    for tid in token_ids[:4]:
        tok = tokenizer.convert_ids_to_tokens(int(tid))
        if not isinstance(tok, str):
            continue
        match = _LANG_TOKEN_RE.match(tok)
        if match is not None:
            return match.group(1)
    return None


def transcribe_vocals(
    audio_path: str | Path,
    work_dir: str | Path | None = None,
    *,
    language: str = "en",
    model_id: str = DEFAULT_ASR_MODEL,
    models_dir: str | Path | None = None,
    max_chunk_sec: float = DEFAULT_MAX_CHUNK_SEC,
    activity_dbfs: float = DEFAULT_ACTIVITY_DBFS,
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

    try:
        resolved = _validate_input_file(audio_path)
    except IngestError as exc:
        raise TranscribeError(str(exc)) from exc

    try:
        info = sf.info(str(resolved))
    except Exception as exc:
        raise TranscribeError(f"failed to read audio header for {resolved}: {exc}") from exc

    if not (MIN_SAMPLE_RATE <= info.samplerate <= MAX_SAMPLE_RATE):
        raise TranscribeError(
            f"sample rate {info.samplerate} Hz outside supported range {MIN_SAMPLE_RATE}..{MAX_SAMPLE_RATE}"
        )
    if info.frames <= 0:
        raise TranscribeError(f"input audio contains zero frames: {resolved}")
    duration_sec = info.frames / info.samplerate
    if duration_sec > max_duration_sec:
        raise TranscribeError(
            f"audio duration {duration_sec:.2f}s exceeds limit of {max_duration_sec:.2f}s"
        )
    if info.channels not in (1, 2):
        raise TranscribeError(
            f"expected mono or stereo WAV, got {info.channels} channels; run chimera-cover ingest first"
        )

    _emit_stage("load", f"Verifying SafeTensors bundle ({model_id}) and loading audio")
    try:
        model_dir = verify_model(model_id, models_dir=models_dir)
    except ModelError as exc:
        raise TranscribeError(str(exc)) from exc

    raw, orig_sr = sf.read(str(resolved), dtype="float32", always_2d=True)
    if raw.ndim != 2 or raw.shape[0] == 0 or raw.shape[1] not in (1, 2):
        raise TranscribeError(f"unexpected audio array shape: {raw.shape}")
    if not np.all(np.isfinite(raw)):
        raise TranscribeError("input audio contains non-finite (NaN/Inf) samples")
    mono = raw[:, 0] if raw.shape[1] == 1 else np.mean(raw, axis=1, dtype=np.float32)
    del raw

    target_sr = spec.asr.sample_rate
    mono_16k = resample_mono(mono, orig_sr, target_sr)
    del mono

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

        _emit_stage("transcribe", f"Transcribing {len(chunks)} vocal chunks ({model_id}, {num_threads} threads)")
        feature_extractor = WhisperFeatureExtractor.from_pretrained(str(model_dir), local_files_only=True)
        if (model_dir / "tokenizer.json").is_file():
            try:
                tokenizer = WhisperTokenizerFast.from_pretrained(str(model_dir), local_files_only=True)
            except Exception:
                tokenizer = WhisperTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        else:
            tokenizer = WhisperTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        model = WhisperForConditionalGeneration.from_pretrained(
            str(model_dir),
            local_files_only=True,
            use_safetensors=True,
        )
        model.eval()

        try:
            total_chunks = len(chunks)
            if on_progress is not None:
                on_progress("transcribe", 0, total_chunks)

            has_lang_map = bool(getattr(model.generation_config, "lang_to_id", None))
            max_target_pos = int(getattr(model.config, "max_target_positions", 448) or 448)
            max_new_tokens = max(1, min(224, max_target_pos - 8))
            gen_kwargs: dict[str, Any] = {"max_new_tokens": max_new_tokens, "do_sample": False}
            if has_lang_map:
                gen_kwargs["task"] = "transcribe"
                if lang != "auto":
                    gen_kwargs["language"] = lang

            with torch.inference_mode():
                for idx, (start_s, end_s) in enumerate(chunks):
                    seg_audio = np.ascontiguousarray(mono_16k[start_s:end_s], dtype=np.float32)
                    feats = feature_extractor(
                        seg_audio,
                        sampling_rate=target_sr,
                        return_tensors="pt",
                    )["input_features"]
                    out_ids = model.generate(feats, **gen_kwargs)
                    seq = [int(t) for t in out_ids[0].tolist()]
                    if lang == "auto":
                        det = _extract_language_code(seq, tokenizer)
                        if det is not None:
                            detected_votes[det] += 1

                    raw_text = tokenizer.decode(seq, skip_special_tokens=True)
                    cleaned = clean_transcript_text(raw_text)
                    if cleaned:
                        start_sec = start_s / target_sr
                        end_sec = min(duration_sec, max(start_sec, end_s / target_sr))
                        segments.append(
                            TranscriptSegment(
                                text=cleaned,
                                start_sec=start_sec,
                                end_sec=end_sec,
                            )
                        )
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
