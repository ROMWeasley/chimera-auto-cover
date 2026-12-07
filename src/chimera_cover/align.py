"""Stage 3a offline Wav2Vec2 CTC forced alignment for English and German lyrics."""

from __future__ import annotations

import gc
import json
import math
import os
import re
import time
import unicodedata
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
    WordSpan,
    _require_nonneg,
    _require_pos,
    _require_unit,
)
from chimera_cover.models import DEFAULT_ALIGN_MODELS, ModelError, get_model_spec, verify_model

ALIGNMENT_SCHEMA_VERSION = 1
ALIGN_SAMPLE_RATE = 16_000
DEFAULT_CHUNK_SEC = 20.0
DEFAULT_OVERLAP_SEC = 2.0
MAX_LYRICS_BYTES = 256 * 1024

_SECTION_HEADER_RE = re.compile(r"^\s*\[[^\]]+\]\s*$")
_TOKEN_SPLIT_RE = re.compile(r"[\s\u2010-\u2015-]+")
_OUTER_PUNCT = ",.!?;:\"()[]{}«»„“”‚…—–~*_/\\|'"
_APOSTROPHE_TRANS = str.maketrans({"\u2019": "'", "\u2018": "'", "`": "'"})


class AlignmentError(RuntimeError):
    """Raised when lyrics loading, CTC scoring, or forced alignment fails."""


@dataclass(frozen=True, slots=True)
class TargetWord:
    """Normalized lyric word and its CTC vocabulary token sequence."""

    text: str
    normalized: str
    token_ids: tuple[int, ...]
    line_index: int = 0


@dataclass(frozen=True, slots=True)
class AlignedWord:
    """Time-aligned lyric word produced by CTC Viterbi decoding."""

    text: str
    normalized: str
    start_sec: float
    end_sec: float
    confidence: float
    line_index: int = 0

    def validate(self, prefix: str = "words") -> None:
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError(f"{prefix}.text must be a non-empty string")
        if not isinstance(self.normalized, str) or not self.normalized.strip():
            raise ValueError(f"{prefix}.normalized must be a non-empty string")
        start = _require_nonneg(self.start_sec, f"{prefix}.start_sec")
        end = _require_nonneg(self.end_sec, f"{prefix}.end_sec")
        if end < start:
            raise ValueError(f"{prefix} must satisfy end_sec >= start_sec, got {start}..{end}")
        _require_unit(self.confidence, f"{prefix}.confidence")
        if isinstance(self.line_index, bool) or not isinstance(self.line_index, int) or self.line_index < 0:
            raise ValueError(f"{prefix}.line_index must be an int >= 0, got {self.line_index!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "normalized": self.normalized,
            "start_sec": round(float(self.start_sec), 4),
            "end_sec": round(float(self.end_sec), 4),
            "confidence": round(float(self.confidence), 4),
            "line_index": int(self.line_index),
        }

    def to_word_span(self) -> WordSpan:
        span = WordSpan(
            text=self.text,
            start_sec=float(self.start_sec),
            end_sec=float(self.end_sec),
        )
        span.validate("word_span")
        return span

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AlignedWord:
        return cls(
            text=str(data["text"]),
            normalized=str(data["normalized"]),
            start_sec=float(data["start_sec"]),
            end_sec=float(data["end_sec"]),
            confidence=float(data["confidence"]),
            line_index=int(data.get("line_index", 0)),
        )


@dataclass(slots=True)
class LyricsAlignment:
    """Versioned Stage 3a word-level forced alignment artifact."""

    source_path: str
    language: str
    model_id: str
    duration_sec: float
    sample_rate: int = ALIGN_SAMPLE_RATE
    frame_duration_sec: float = 0.02
    schema_version: int = ALIGNMENT_SCHEMA_VERSION
    words: list[AlignedWord] = field(default_factory=list)
    mean_confidence: float = 0.0
    elapsed_sec: float | None = None

    def validate(self) -> None:
        if isinstance(self.schema_version, bool) or self.schema_version != ALIGNMENT_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported alignment schema_version: {self.schema_version!r} "
                f"(expected {ALIGNMENT_SCHEMA_VERSION})"
            )
        for name, val in (
            ("source_path", self.source_path),
            ("language", self.language),
            ("model_id", self.model_id),
        ):
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if isinstance(self.sample_rate, bool) or not isinstance(self.sample_rate, int):
            raise ValueError(f"sample_rate must be an int, got {self.sample_rate!r}")
        if not (MIN_SAMPLE_RATE <= self.sample_rate <= MAX_SAMPLE_RATE):
            raise ValueError(f"sample_rate out of bounds: {self.sample_rate}")
        dur = _require_pos(self.duration_sec, "duration_sec")
        if dur > MAX_DURATION_SEC:
            raise ValueError(f"duration_sec exceeds {MAX_DURATION_SEC}: {dur}")
        _require_pos(self.frame_duration_sec, "frame_duration_sec")
        _require_unit(self.mean_confidence, "mean_confidence")

        prev_end = 0.0
        for idx, word in enumerate(self.words):
            word.validate(f"words[{idx}]")
            if word.start_sec + 1e-6 < prev_end:
                raise ValueError(
                    f"words[{idx}] overlaps previous word ({word.start_sec} < {prev_end})"
                )
            if word.end_sec > dur + 1e-4:
                raise ValueError(
                    f"words[{idx}].end_sec ({word.end_sec}) exceeds duration_sec ({dur})"
                )
            prev_end = word.end_sec

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "schema_version": self.schema_version,
            "source_path": self.source_path,
            "language": self.language,
            "model_id": self.model_id,
            "sample_rate": self.sample_rate,
            "duration_sec": round(float(self.duration_sec), 4),
            "frame_duration_sec": round(float(self.frame_duration_sec), 6),
            "mean_confidence": round(float(self.mean_confidence), 4),
            "words": [w.to_dict() for w in self.words],
        }

    def to_word_spans(self) -> list[WordSpan]:
        return [w.to_word_span() for w in self.words]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LyricsAlignment:
        return cls(
            schema_version=int(data.get("schema_version", ALIGNMENT_SCHEMA_VERSION)),
            source_path=str(data["source_path"]),
            language=str(data["language"]),
            model_id=str(data["model_id"]),
            sample_rate=int(data.get("sample_rate", ALIGN_SAMPLE_RATE)),
            duration_sec=float(data["duration_sec"]),
            frame_duration_sec=float(data.get("frame_duration_sec", 0.02)),
            mean_confidence=float(data.get("mean_confidence", 0.0)),
            words=[AlignedWord.from_dict(w) for w in data.get("words", [])],
        )


def save_alignment(alignment: LyricsAlignment, path: str | Path) -> Path:
    """Validate and write a LyricsAlignment JSON artifact."""
    payload = alignment.to_dict()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def load_alignment(path: str | Path) -> LyricsAlignment:
    """Load and validate a LyricsAlignment JSON artifact."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("LyricsAlignment JSON root must be an object")
    alignment = LyricsAlignment.from_dict(data)
    alignment.validate()
    return alignment


def load_lyrics_file(path: str | Path, *, max_bytes: int = MAX_LYRICS_BYTES) -> str:
    """Validate and read a bounded UTF-8 lyrics text file."""
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
        raise ValueError(f"max_bytes must be a positive int, got {max_bytes!r}")
    try:
        resolved = _validate_input_file(path)
    except IngestError as exc:
        raise AlignmentError(str(exc)) from exc

    size = resolved.stat().st_size
    if size > max_bytes:
        raise AlignmentError(
            f"lyrics file {resolved} is too large ({size} bytes; max {max_bytes} bytes)"
        )
    try:
        return resolved.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise AlignmentError(f"lyrics file {resolved} is not valid UTF-8: {exc}") from exc


def _normalize_word_chars(
    text: str,
    vocab: dict[str, int],
    *,
    is_upper: bool,
) -> tuple[str, tuple[int, ...]]:
    # Preserve German 'ß' by using .lower() instead of .casefold() for lowercase vocabs.
    folded = text.translate(_APOSTROPHE_TRANS)
    cased = folded.upper() if is_upper else folded.lower()

    norm_chars: list[str] = []
    token_ids: list[int] = []
    for ch in cased:
        if ch in vocab:
            norm_chars.append(ch)
            token_ids.append(vocab[ch])
            continue

        decomposed = unicodedata.normalize("NFKD", ch)
        for base in decomposed:
            if unicodedata.combining(base):
                continue
            base_cased = base.upper() if is_upper else base.lower()
            if base_cased in vocab:
                norm_chars.append(base_cased)
                token_ids.append(vocab[base_cased])
    return "".join(norm_chars), tuple(token_ids)


def prepare_lyric_targets(lyrics_text: str, vocab: dict[str, int]) -> list[TargetWord]:
    """Normalize lyrics into CTC target words mapped onto vocab token IDs."""
    if not isinstance(lyrics_text, str):
        raise AlignmentError("lyrics_text must be a string")
    if not isinstance(vocab, dict) or not vocab:
        raise AlignmentError("CTC vocabulary must be a non-empty mapping")

    is_upper = ("A" in vocab) and ("a" not in vocab)
    targets: list[TargetWord] = []
    line_idx = 0

    for raw_line in lyrics_text.splitlines():
        stripped = raw_line.strip()
        if not stripped or _SECTION_HEADER_RE.match(stripped):
            continue

        line_had_word = False
        for piece in _TOKEN_SPLIT_RE.split(stripped):
            clean = piece.strip(_OUTER_PUNCT)
            if not clean:
                continue
            normalized, token_ids = _normalize_word_chars(clean, vocab, is_upper=is_upper)
            if not token_ids:
                continue
            targets.append(
                TargetWord(
                    text=clean,
                    normalized=normalized,
                    token_ids=token_ids,
                    line_index=line_idx,
                )
            )
            line_had_word = True

        if line_had_word:
            line_idx += 1

    if not targets:
        raise AlignmentError("no alignable lyric tokens remained after normalization")
    return targets


def ctc_forced_align(
    log_probs: np.ndarray,
    targets: list[TargetWord],
    *,
    blank_id: int,
    frame_duration_sec: float,
    duration_sec: float,
    word_delim_id: int | None = None,
) -> list[AlignedWord]:
    """Run deterministic vectorized CTC Viterbi forced alignment over log-posteriors."""
    if log_probs.ndim != 2 or log_probs.shape[0] == 0 or log_probs.shape[1] == 0:
        raise AlignmentError(f"expected non-empty 2D log_probs (T, V), got shape {log_probs.shape}")
    if not np.all(np.isfinite(log_probs)):
        raise AlignmentError("log_probs contains non-finite (NaN/Inf) values")
    if not targets:
        raise AlignmentError("targets must not be empty")

    n_frames, vocab_size = log_probs.shape
    if isinstance(blank_id, bool) or not (0 <= blank_id < vocab_size):
        raise ValueError(f"blank_id {blank_id!r} out of range 0..{vocab_size - 1}")
    if word_delim_id is not None and (isinstance(word_delim_id, bool) or not (0 <= word_delim_id < vocab_size)):
        raise ValueError(f"word_delim_id {word_delim_id!r} out of range 0..{vocab_size - 1}")
    _require_pos(frame_duration_sec, "frame_duration_sec")
    _require_pos(duration_sec, "duration_sec")

    flat_tokens: list[int] = []
    char_word_idx: list[int] = []
    word_char_ranges: list[tuple[int, int]] = []

    for w_idx, target in enumerate(targets):
        if not target.token_ids:
            raise AlignmentError(f"target word {target.text!r} has empty token_ids")
        start_c = len(flat_tokens)
        for tid in target.token_ids:
            if not (0 <= tid < vocab_size):
                raise AlignmentError(f"token id {tid} out of vocabulary bounds 0..{vocab_size - 1}")
            if tid == blank_id:
                raise AlignmentError("target token_ids must not include blank_id")
            flat_tokens.append(tid)
            char_word_idx.append(w_idx)
        word_char_ranges.append((start_c, len(flat_tokens)))

    n_chars = len(flat_tokens)
    min_frames = n_chars + sum(1 for a, b in zip(flat_tokens, flat_tokens[1:]) if a == b)
    if n_frames < min_frames:
        raise AlignmentError(
            f"audio too short ({n_frames} frames) for {n_chars} target tokens "
            f"(minimum {min_frames} frames required)"
        )

    use_boundary_delim = word_delim_id is not None and word_delim_id != blank_id
    if use_boundary_delim:
        boundary_col = np.logaddexp(log_probs[:, blank_id], log_probs[:, word_delim_id])
        log_probs_ext = np.column_stack([log_probs.astype(np.float64, copy=False), boundary_col])
        boundary_token = vocab_size
    else:
        log_probs_ext = log_probs.astype(np.float64, copy=False)
        boundary_token = blank_id

    n_states = 2 * n_chars + 1
    state_tokens = np.full(n_states, blank_id, dtype=np.int64)
    state_tokens[0] = boundary_token
    state_tokens[-1] = boundary_token
    for i, tid in enumerate(flat_tokens):
        state_tokens[2 * i + 1] = tid
        if i > 0 and char_word_idx[i] != char_word_idx[i - 1]:
            state_tokens[2 * i] = boundary_token

    can_skip = np.zeros(n_states, dtype=bool)
    for i in range(1, n_chars):
        if flat_tokens[i] != flat_tokens[i - 1]:
            can_skip[2 * i + 1] = True

    dp = np.full(n_states, -np.inf, dtype=np.float64)
    dp[0] = float(log_probs_ext[0, state_tokens[0]])
    dp[1] = float(log_probs_ext[0, state_tokens[1]])

    backpointers = np.zeros((n_frames, n_states), dtype=np.uint8)
    for t in range(1, n_frames):
        prev_stay = dp
        prev_step1 = np.full(n_states, -np.inf, dtype=np.float64)
        prev_step1[1:] = dp[:-1]
        prev_step2 = np.full(n_states, -np.inf, dtype=np.float64)
        prev_step2[2:] = np.where(can_skip[2:], dp[:-2], -np.inf)

        best = prev_stay
        bp_t = np.zeros(n_states, dtype=np.uint8)

        mask1 = prev_step1 > best
        if np.any(mask1):
            best = np.where(mask1, prev_step1, best)
            bp_t[mask1] = 1

        mask2 = prev_step2 > best
        if np.any(mask2):
            best = np.where(mask2, prev_step2, best)
            bp_t[mask2] = 2

        dp = best + log_probs_ext[t, state_tokens]
        backpointers[t] = bp_t

    end_state = n_states - 1 if dp[n_states - 1] >= dp[n_states - 2] else n_states - 2
    best_score = float(dp[end_state])
    if not math.isfinite(best_score):
        raise AlignmentError("CTC Viterbi alignment failed to reach a valid terminal state")

    path = np.empty(n_frames, dtype=np.int64)
    state = end_state
    for t in range(n_frames - 1, -1, -1):
        path[t] = state
        if t > 0:
            state -= int(backpointers[t, state])

    char_start_frames = np.full(n_chars, -1, dtype=np.int64)
    char_end_frames = np.full(n_chars, -1, dtype=np.int64)
    char_lp_sum = np.zeros(n_chars, dtype=np.float64)
    char_lp_cnt = np.zeros(n_chars, dtype=np.int64)

    for t in range(n_frames):
        s = int(path[t])
        if s % 2 == 1:
            c_idx = (s - 1) // 2
            if char_start_frames[c_idx] == -1:
                char_start_frames[c_idx] = t
            char_end_frames[c_idx] = t + 1
            char_lp_sum[c_idx] += float(log_probs[t, flat_tokens[c_idx]])
            char_lp_cnt[c_idx] += 1

    aligned: list[AlignedWord] = []
    for target, (c_start, c_end) in zip(targets, word_char_ranges, strict=True):
        first_f = int(char_start_frames[c_start])
        last_f = int(char_end_frames[c_end - 1])
        if first_f < 0 or last_f <= first_f:
            raise AlignmentError(f"internal CTC backtrack missing span for word {target.text!r}")

        char_means = char_lp_sum[c_start:c_end] / np.maximum(char_lp_cnt[c_start:c_end], 1)
        mean_lp = float(np.mean(char_means))
        conf = float(min(1.0, max(0.0, math.exp(mean_lp))))

        start_sec = max(0.0, first_f * frame_duration_sec)
        end_sec = min(duration_sec, max(start_sec + 1e-4, last_f * frame_duration_sec))
        aligned.append(
            AlignedWord(
                text=target.text,
                normalized=target.normalized,
                start_sec=start_sec,
                end_sec=end_sec,
                confidence=conf,
                line_index=target.line_index,
            )
        )
    return aligned


def _load_bundle_metadata(model_dir: Path) -> tuple[dict[str, int], int, int | None, int, bool]:
    cfg_path = model_dir / "config.json"
    vocab_path = model_dir / "vocab.json"
    pre_path = model_dir / "preprocessor_config.json"

    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        vocab_raw = json.loads(vocab_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AlignmentError(f"failed to read CTC model metadata in {model_dir}: {exc}") from exc

    if not isinstance(cfg, dict) or not isinstance(vocab_raw, dict):
        raise AlignmentError(f"invalid metadata JSON structure in {model_dir}")

    pad_id = cfg.get("pad_token_id")
    if isinstance(pad_id, bool) or not isinstance(pad_id, int) or pad_id < 0:
        raise AlignmentError(f"invalid pad_token_id in {cfg_path}: {pad_id!r}")

    vocab: dict[str, int] = {}
    for k, v in vocab_raw.items():
        if isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool) and v >= 0:
            vocab[k] = v

    sample_rate = ALIGN_SAMPLE_RATE
    do_normalize = True
    if pre_path.is_file():
        try:
            pre_cfg = json.loads(pre_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise AlignmentError(f"failed to read {pre_path}: {exc}") from exc
        if isinstance(pre_cfg, dict):
            sr_val = pre_cfg.get("sampling_rate")
            if isinstance(sr_val, int) and not isinstance(sr_val, bool) and sr_val > 0:
                sample_rate = sr_val
            do_normalize = bool(pre_cfg.get("do_normalize", True))

    word_delim_id = vocab.get("|")
    return vocab, pad_id, word_delim_id, sample_rate, do_normalize


def score_ctc_emissions(
    mono_audio: np.ndarray,
    model_dir: Path,
    *,
    do_normalize: bool = True,
    num_threads: int = 2,
    chunk_sec: float = DEFAULT_CHUNK_SEC,
    overlap_sec: float = DEFAULT_OVERLAP_SEC,
    on_progress: Callable[[int, int], None] | None = None,
) -> np.ndarray:
    """Compute chunked offline Wav2Vec2 log-softmax emission probabilities on CPU."""
    if mono_audio.ndim != 1 or mono_audio.size == 0:
        raise AlignmentError(f"expected non-empty 1-D audio array, got shape {mono_audio.shape}")
    if isinstance(num_threads, bool) or not isinstance(num_threads, int) or not (1 <= num_threads <= 4):
        raise ValueError(f"num_threads must be an integer in 1..4, got {num_threads!r}")

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

    import torch
    from transformers import Wav2Vec2ForCTC
    from transformers.utils import logging as hf_logging

    hf_logging.disable_progress_bar()
    hf_logging.set_verbosity_error()
    torch.set_num_threads(num_threads)
    model = Wav2Vec2ForCTC.from_pretrained(
        str(model_dir),
        local_files_only=True,
        use_safetensors=True,
    )
    model.eval()

    try:
        conv_stride = getattr(model.config, "conv_stride", None) or [5, 2, 2, 2, 2, 2, 2]
        stride = max(1, int(math.prod(int(s) for s in conv_stride)))
        chunk_samples = max(stride, (int(round(chunk_sec * ALIGN_SAMPLE_RATE)) // stride) * stride)
        overlap_samples = max(0, (int(round(overlap_sec * ALIGN_SAMPLE_RATE)) // stride) * stride)

        n_samples = mono_audio.size
        total_chunks = max(1, (n_samples + chunk_samples - 1) // chunk_samples)
        if on_progress is not None:
            on_progress(0, total_chunks)

        chunks_lp: list[np.ndarray] = []
        with torch.inference_mode():
            for idx in range(total_chunks):
                start = idx * chunk_samples
                end = min(n_samples, start + chunk_samples)
                ctx_start = max(0, start - overlap_samples)
                ctx_end = min(n_samples, end + overlap_samples)
                left_pad = start - ctx_start
                right_pad = ctx_end - end

                seg = np.ascontiguousarray(mono_audio[ctx_start:ctx_end], dtype=np.float32)
                if do_normalize:
                    mean = float(np.mean(seg))
                    std = float(np.std(seg))
                    if std >= 1e-6:
                        seg = (seg - mean) / std
                    else:
                        seg = np.zeros_like(seg, dtype=np.float32)

                tensor = torch.from_numpy(seg).unsqueeze(0)
                logits = model(tensor).logits[0]
                lp = torch.log_softmax(logits, dim=-1).cpu().numpy().astype(np.float32, copy=False)

                n_frames = lp.shape[0]
                if n_frames > 0 and (left_pad > 0 or right_pad > 0):
                    trim_l = min(left_pad // stride, max(0, n_frames - 1))
                    trim_r = min(right_pad // stride, max(0, n_frames - trim_l - 1))
                    lp = lp[trim_l : n_frames - trim_r]

                if lp.shape[0] > 0:
                    chunks_lp.append(lp)
                if on_progress is not None:
                    on_progress(idx + 1, total_chunks)
    finally:
        del model
        gc.collect()

    if not chunks_lp:
        raise AlignmentError("Wav2Vec2 produced zero emission frames for the input audio")
    log_probs = chunks_lp[0] if len(chunks_lp) == 1 else np.concatenate(chunks_lp, axis=0)
    if not np.all(np.isfinite(log_probs)):
        raise AlignmentError("Wav2Vec2 produced non-finite emission probabilities")
    return np.ascontiguousarray(log_probs, dtype=np.float32)


def align_lyrics(
    audio_path: str | Path,
    lyrics_text: str,
    work_dir: str | Path | None = None,
    *,
    language: str = "en",
    model_id: str | None = None,
    models_dir: str | Path | None = None,
    num_threads: int = 2,
    max_duration_sec: float = MAX_DURATION_SEC,
    on_stage: Callable[[str, str], None] | None = None,
    on_progress: Callable[[str, int, int], None] | None = None,
) -> tuple[LyricsAlignment, Path | None]:
    """Force-align English or German lyrics onto a local vocal WAV file strictly offline."""
    t0 = time.monotonic()

    lang = language.strip().lower() if isinstance(language, str) else ""
    if lang not in DEFAULT_ALIGN_MODELS:
        supported = ", ".join(sorted(DEFAULT_ALIGN_MODELS))
        raise ValueError(f"unsupported language {language!r}; expected one of: {supported}")
    if isinstance(num_threads, bool) or not isinstance(num_threads, int) or not (1 <= num_threads <= 4):
        raise ValueError(f"num_threads must be an integer in 1..4, got {num_threads!r}")
    if isinstance(max_duration_sec, bool) or not math.isfinite(max_duration_sec) or max_duration_sec <= 0.0:
        raise ValueError(f"max_duration_sec must be positive and finite, got {max_duration_sec!r}")

    def _emit_stage(stage: str, msg: str) -> None:
        if on_stage is not None:
            on_stage(stage, msg)

    chosen_model_id = model_id or DEFAULT_ALIGN_MODELS[lang]
    spec = get_model_spec(chosen_model_id)
    if spec.stage != "align" or spec.ctc is None:
        raise AlignmentError(f"model {chosen_model_id!r} has stage {spec.stage!r}, expected 'align'")

    try:
        resolved = _validate_input_file(audio_path)
    except IngestError as exc:
        raise AlignmentError(str(exc)) from exc

    try:
        info = sf.info(str(resolved))
    except Exception as exc:
        raise AlignmentError(f"failed to read audio header for {resolved}: {exc}") from exc

    if not (MIN_SAMPLE_RATE <= info.samplerate <= MAX_SAMPLE_RATE):
        raise AlignmentError(
            f"sample rate {info.samplerate} Hz outside supported range {MIN_SAMPLE_RATE}..{MAX_SAMPLE_RATE}"
        )
    if info.frames <= 0:
        raise AlignmentError(f"input audio contains zero frames: {resolved}")
    duration_sec = info.frames / info.samplerate
    if duration_sec > max_duration_sec:
        raise AlignmentError(
            f"audio duration {duration_sec:.2f}s exceeds limit of {max_duration_sec:.2f}s"
        )
    if info.channels not in (1, 2):
        raise AlignmentError(
            f"expected mono or stereo WAV, got {info.channels} channels; run chimera-cover ingest first"
        )

    _emit_stage("load", f"Verifying SafeTensors bundle ({chosen_model_id}) and loading audio")
    try:
        model_dir = verify_model(chosen_model_id, models_dir=models_dir)
    except ModelError as exc:
        raise AlignmentError(str(exc)) from exc

    vocab, blank_id, word_delim_id, model_sr, do_normalize = _load_bundle_metadata(model_dir)
    targets = prepare_lyric_targets(lyrics_text, vocab)

    raw, orig_sr = sf.read(str(resolved), dtype="float32", always_2d=True)
    if raw.ndim != 2 or raw.shape[0] == 0 or raw.shape[1] not in (1, 2):
        raise AlignmentError(f"unexpected audio array shape: {raw.shape}")
    if not np.all(np.isfinite(raw)):
        raise AlignmentError("input audio contains non-finite (NaN/Inf) samples")
    mono = raw[:, 0] if raw.shape[1] == 1 else np.mean(raw, axis=1, dtype=np.float32)
    del raw

    mono_model = resample_mono(mono, orig_sr, model_sr)
    del mono

    _emit_stage("score", f"Scoring CTC emissions ({chosen_model_id}, {num_threads} threads)")
    log_probs = score_ctc_emissions(
        mono_model,
        model_dir,
        do_normalize=do_normalize,
        num_threads=num_threads,
        on_progress=(lambda d, t: on_progress("score", d, t)) if on_progress is not None else None,
    )
    del mono_model

    _emit_stage("align", f"Decoding CTC Viterbi alignment ({len(targets)} words)")
    frame_duration_sec = duration_sec / log_probs.shape[0]
    aligned_words = ctc_forced_align(
        log_probs,
        targets,
        blank_id=blank_id,
        frame_duration_sec=frame_duration_sec,
        duration_sec=duration_sec,
        word_delim_id=word_delim_id,
    )
    mean_conf = float(np.mean([w.confidence for w in aligned_words])) if aligned_words else 0.0

    alignment = LyricsAlignment(
        source_path=str(resolved),
        language=lang,
        model_id=chosen_model_id,
        duration_sec=duration_sec,
        sample_rate=model_sr,
        frame_duration_sec=frame_duration_sec,
        words=aligned_words,
        mean_confidence=mean_conf,
        elapsed_sec=time.monotonic() - t0,
    )
    alignment.validate()

    out_json_path: Path | None = None
    if work_dir is not None:
        _emit_stage("write", "Writing alignment.json")
        out_json_path = save_alignment(alignment, Path(work_dir) / "alignment.json")

    return alignment, out_json_path
