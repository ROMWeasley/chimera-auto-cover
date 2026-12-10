"""Pure lyrics normalization, EN/DE number expansion, and alignment diagnostics."""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

LOW_CONFIDENCE_WARN_THRESHOLD = 0.45
WORD_LOW_CONFIDENCE_THRESHOLD = 0.25
SHORT_WORD_SEC = 0.040
LOW_COVERAGE_WARN_THRESHOLD = 0.75
ACTIVE_FRAME_REL_DB = -25.0
ACTIVE_FRAME_MIN_DBFS = -55.0

_SECTION_HEADER_RE = re.compile(r"^\s*\[[^\]]+\]\s*$")
_TOKEN_SPLIT_RE = re.compile(r"[\s\u2010-\u2015-]+")
_OUTER_PUNCT = ",.!?;:\"()[]{}«»„“”‚…—–~*_/\\|"
_APOSTROPHE_TRANS = str.maketrans({"\u2019": "'", "\u2018": "'", "`": "'"})
_APOSTROPHES = frozenset({"'", "\u2019", "\u2018", "`"})

_EN_ONES = (
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
)
_EN_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
_DE_ONES = (
    "null", "eins", "zwei", "drei", "vier", "fünf", "sechs", "sieben", "acht", "neun",
    "zehn", "elf", "zwölf", "dreizehn", "vierzehn", "fünfzehn", "sechzehn",
    "siebzehn", "achtzehn", "neunzehn",
)
_DE_TENS = ("", "", "zwanzig", "dreißig", "vierzig", "fünfzig", "sechzig", "siebzig", "achtzig", "neunzig")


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
class AlignmentDiagnostics:
    """Quality summary and actionable warnings for a forced alignment run."""

    mean_confidence: float
    low_confidence_words: int
    short_words: int
    active_frame_coverage: float | None
    windowed: bool
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean_confidence": round(float(self.mean_confidence), 4),
            "low_confidence_words": int(self.low_confidence_words),
            "short_words": int(self.short_words),
            "active_frame_coverage": (
                None if self.active_frame_coverage is None else round(float(self.active_frame_coverage), 4)
            ),
            "windowed": bool(self.windowed),
            "warnings": list(self.warnings),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AlignmentDiagnostics:
        cov = data.get("active_frame_coverage")
        return cls(
            mean_confidence=float(data.get("mean_confidence", 0.0)),
            low_confidence_words=int(data.get("low_confidence_words", 0)),
            short_words=int(data.get("short_words", 0)),
            active_frame_coverage=None if cov is None else float(cov),
            windowed=bool(data.get("windowed", False)),
            warnings=tuple(str(w) for w in data.get("warnings", ())),
        )


def _strip_outer_punct(piece: str) -> str:
    """Strip outer punctuation while preserving contractions like 'em, watchin', and Don’t."""
    clean = piece.strip(_OUTER_PUNCT)
    while len(clean) >= 2 and clean[0] in _APOSTROPHES and clean[-1] in _APOSTROPHES:
        clean = clean[1:-1].strip(_OUTER_PUNCT)
    if not clean or all(ch in _APOSTROPHES for ch in clean):
        return ""
    return clean


def _expand_integer_words(value: int, language: str = "en") -> list[str]:
    """Expand a non-negative integer into pronounceable EN or DE words."""
    if value < 0:
        return []
    lang = language.strip().lower()
    if lang == "de":
        if value < 20:
            return [_DE_ONES[value]]
        if value < 100:
            tens, rem = divmod(value, 10)
            if rem == 0:
                return [_DE_TENS[tens]]
            unit = "ein" if rem == 1 else _DE_ONES[rem]
            return [f"{unit}und{_DE_TENS[tens]}"]
        if value < 1000:
            hundreds, rem = divmod(value, 100)
            prefix = "ein" if hundreds == 1 else _DE_ONES[hundreds]
            word = f"{prefix}hundert"
            return [word, *_expand_integer_words(rem, "de")] if rem else [word]
        if value < 10_000:
            thousands, rem = divmod(value, 1000)
            prefix = "ein" if thousands == 1 else _DE_ONES[thousands]
            word = f"{prefix}tausend"
            return [word, *_expand_integer_words(rem, "de")] if rem else [word]
        return [_DE_ONES[int(ch)] for ch in str(value)]

    if value < 20:
        return [_EN_ONES[value]]
    if value < 100:
        tens, rem = divmod(value, 10)
        return [_EN_TENS[tens]] + ([_EN_ONES[rem]] if rem else [])
    if value < 1000:
        hundreds, rem = divmod(value, 100)
        out = [_EN_ONES[hundreds], "hundred"]
        if rem:
            out.extend(_expand_integer_words(rem, "en"))
        return out
    if value < 10_000:
        thousands, rem = divmod(value, 1000)
        out = [_EN_ONES[thousands], "thousand"]
        if rem:
            out.extend(_expand_integer_words(rem, "en"))
        return out
    return [_EN_ONES[int(ch)] for ch in str(value)]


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


def _tokenize_lyrics_lines(
    lyrics_text: str,
    vocab: dict[str, int],
    *,
    language: str = "en",
    start_line_index: int = 0,
) -> tuple[list[TargetWord], int]:
    is_upper = ("A" in vocab) and ("a" not in vocab)
    targets: list[TargetWord] = []
    line_idx = start_line_index

    for raw_line in lyrics_text.splitlines():
        stripped = raw_line.strip()
        if not stripped or _SECTION_HEADER_RE.match(stripped):
            continue

        line_had_word = False
        for piece in _TOKEN_SPLIT_RE.split(stripped):
            clean = _strip_outer_punct(piece)
            if not clean:
                continue
            tokens_to_map = (
                _expand_integer_words(int(clean), language)
                if (clean.isascii() and clean.isdigit())
                else [clean]
            )
            for word_text in tokens_to_map:
                normalized, token_ids = _normalize_word_chars(word_text, vocab, is_upper=is_upper)
                if not token_ids:
                    continue
                targets.append(
                    TargetWord(
                        text=word_text,
                        normalized=normalized,
                        token_ids=token_ids,
                        line_index=line_idx,
                    )
                )
                line_had_word = True

        if line_had_word:
            line_idx += 1

    return targets, line_idx


def prepare_lyric_targets(
    lyrics_text: str,
    vocab: dict[str, int],
    *,
    language: str = "en",
) -> list[TargetWord]:
    """Normalize lyrics into CTC target words mapped onto vocab token IDs."""
    if not isinstance(lyrics_text, str):
        raise AlignmentError("lyrics_text must be a string")
    if not isinstance(vocab, dict) or not vocab:
        raise AlignmentError("CTC vocabulary must be a non-empty mapping")

    targets, _ = _tokenize_lyrics_lines(lyrics_text, vocab, language=language, start_line_index=0)
    if not targets:
        raise AlignmentError("no alignable lyric tokens remained after normalization")
    return targets


def compute_active_frame_mask(
    mono_audio: np.ndarray,
    *,
    sample_rate: int,
    n_frames: int,
    frame_duration_sec: float,
    rel_db: float = ACTIVE_FRAME_REL_DB,
    min_dbfs: float = ACTIVE_FRAME_MIN_DBFS,
) -> np.ndarray:
    """Identify active vocal frames above an adaptive relative/absolute RMS dBFS gate."""
    if mono_audio.ndim != 1 or mono_audio.size == 0 or n_frames <= 0:
        return np.zeros(max(0, n_frames), dtype=bool)
    sq = mono_audio.astype(np.float64, copy=False) ** 2
    samples_per_frame = frame_duration_sec * sample_rate
    frame_dbfs = np.full(n_frames, -120.0, dtype=np.float64)
    for f_idx in range(n_frames):
        s = min(mono_audio.size - 1, max(0, int(round(f_idx * samples_per_frame))))
        e = min(mono_audio.size, max(s + 1, int(round((f_idx + 1) * samples_per_frame))))
        frame_dbfs[f_idx] = 10.0 * math.log10(max(float(np.mean(sq[s:e])), 1e-12))
    peak_dbfs = float(np.max(frame_dbfs))
    if peak_dbfs <= min_dbfs:
        return np.zeros(n_frames, dtype=bool)
    gate_dbfs = max(min_dbfs, peak_dbfs + rel_db)
    return frame_dbfs >= gate_dbfs


def diagnose_alignment(
    words: Sequence[Any],
    *,
    active_mask: np.ndarray | None = None,
    frame_duration_sec: float = 0.02,
    windowed: bool = False,
) -> AlignmentDiagnostics:
    """Compute alignment quality metrics and actionable user warnings."""
    mean_conf = float(np.mean([w.confidence for w in words])) if words else 0.0
    low_conf = sum(1 for w in words if w.confidence < WORD_LOW_CONFIDENCE_THRESHOLD)
    short_words = sum(1 for w in words if (w.end_sec - w.start_sec) < SHORT_WORD_SEC)

    coverage: float | None = None
    if active_mask is not None and active_mask.size > 0 and np.any(active_mask):
        covered = np.zeros(active_mask.size, dtype=bool)
        for word in words:
            f0 = max(0, int(math.floor(word.start_sec / frame_duration_sec)))
            f1 = min(active_mask.size, int(math.ceil(word.end_sec / frame_duration_sec)))
            if f1 > f0:
                covered[f0:f1] = True
        coverage = float(np.sum(covered & active_mask)) / float(np.sum(active_mask))

    warnings: list[str] = []
    if mean_conf < LOW_CONFIDENCE_WARN_THRESHOLD:
        warnings.append(
            f"Low mean alignment confidence ({mean_conf * 100.0:.1f}% < {LOW_CONFIDENCE_WARN_THRESHOLD * 100.0:.0f}%); "
            "verify or supply accurate custom lyrics."
        )
    if coverage is not None and coverage < LOW_COVERAGE_WARN_THRESHOLD:
        warnings.append(
            f"Only {coverage * 100.0:.1f}% of active vocal frames are covered by aligned words; "
            "check for omitted sung bars/hooks in lyrics."
        )
    if short_words >= 3 or (words and short_words / len(words) >= 0.10):
        warnings.append(
            f"{short_words} aligned words are shorter than {int(SHORT_WORD_SEC * 1000)} ms; "
            "this often indicates extra or mismatched words in lyrics."
        )

    return AlignmentDiagnostics(
        mean_confidence=mean_conf,
        low_confidence_words=low_conf,
        short_words=short_words,
        active_frame_coverage=coverage,
        windowed=windowed,
        warnings=tuple(warnings),
    )
