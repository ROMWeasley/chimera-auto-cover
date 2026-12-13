"""Anonymized scorecard schema and Stages 3-6 (ASR, Alignment, G2P, Planner)."""

from __future__ import annotations

import gc
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from chimera_cover._audio import inspect_wav_file, read_wav_mono, resample_mono
from chimera_cover.align import (
    DEFAULT_CHUNK_SEC,
    DEFAULT_OVERLAP_SEC,
    LyricsAlignment,
    _load_bundle_metadata,
    score_ctc_emissions,
)
from chimera_cover.analyze import VocalAnalysis
from chimera_cover.g2p_de import GermanG2P
from chimera_cover.g2p_en import _IRREGULAR_NT, EnglishG2P
from chimera_cover.ir import Phrase, SongIR
from chimera_cover.models import DEFAULT_ALIGN_MODELS, ModelError, verify_model
from chimera_cover.phonetics import (
    CHIMERA_VOWELS,
    SUPPORTED_G2P_LANGUAGES,
    is_vocalization_word,
    parse_vocalization_syllables,
)
from chimera_cover.plan import (
    _CHIMERA_CONSONANT_DUR_SEC,
    DEFAULT_CONSONANT_DUR_SEC,
    MELISMA_MIN_SYLLABLE_SEC,
    PHRASE_TAIL_CLEARANCE_SEC,
    SUNG_CONSONANT_SCALE,
    TAIL_MAX_UNVOICED_BRIDGE_FRAMES,
    TAIL_PRESSURE_THRESHOLD_CMH2O,
    TAIL_RMS_FLOOR_DBFS,
    split_melisma_notes,
)
from chimera_cover.transcribe import Transcript

__all__ = [
    "DIAGNOSE_SCHEMA_VERSION",
    "STAGE_ORDER",
    "DiagnoseError",
    "DiagnoseReport",
    "StageScore",
    "SimulatedNote",
    "diagnose_alignment",
    "diagnose_asr",
    "diagnose_g2p",
    "diagnose_planner",
    "save_diagnosis",
    "simulate_phrase_post_fit",
]

DIAGNOSE_SCHEMA_VERSION = 1
STAGE_ORDER: tuple[str, ...] = (
    "separation",
    "f0_body",
    "asr",
    "alignment",
    "g2p",
    "planner",
    "synthesis",
    "mix",
)

_VALID_STATUSES = frozenset({"ok", "warn", "fail", "skipped"})
_STATUS_RANK = {"ok": 0, "skipped": 0, "warn": 1, "fail": 2}
_SILENCE_EPS = 1e-12

# Stage 3 & 4: ASR & alignment constants.
_ASR_LONG_SEGMENT_SEC = 12.0
_VOICED_ISLAND_MIN_SEC = 0.50
_VOICED_ISLAND_BRIDGE_SEC = 0.15
_VOICED_ISLAND_PAD_SEC = 0.15
_SHORT_2CHAR_MAX_LEN = 2
_SHORT_2CHAR_COLLAPSE_SEC = 0.060

# Stage 5 & 6: G2P & sing.rs post-fit simulation constants.
_STRETCHED_CHAR_RE = re.compile(r"([a-zäöüß])\1{2,}")
_PURE_VOCAL_RE = re.compile(r"^[aeiouäöüh]+$")
_POST_FIT_MIN_VOWEL_SEC = 0.050
_POST_FIT_MIN_CONSONANT_SEC = 0.012
_POST_FIT_VOWEL_FLOOR_SEC = 0.020
_PHRASE_LEAD_SEC = 0.062
_FINAL_RESERVE_SEC = 0.050
_CLOSURE_RELEASE_HOLD_SEC = 0.045
_DEFAULT_VOT_SEC = 0.050
_TRUNCATED_TAIL_MIN_EXCESS_SEC = 0.10
_TAIL_CAP_HIT_SEC = 0.50
_ORAL_CLOSURE_IPAS = frozenset({"p", "b", "t", "t̪", "d", "k", "g", "m", "n", "ŋ", "tʃ", "dʒ", "ts", "pf"})
_ASPIRATED_STOP_IPAS = frozenset({"p", "t", "k", "t̪"})
_RISING_DIPHTHONG_IPAS = frozenset(
    {
        "ia",
        "iɛ",
        "iɑ",
        "iʊ",
        "ua",
        "uo",
        "uɑ",
        "uə",
        "yɛ",
        "uɔ",
        "u̠a",
        "u̠ɔ",
        "u̠ɑ",
        "u̠ə",
        "u̠aɪ",
        "u̠eɪ",
        "uaɪ",
        "ueɪ",
    }
)

_MAX_STORED_ITEMS = 50
_MAX_WORST_WORDS = 15
_MAX_VOICED_ISLANDS = 20


class DiagnoseError(RuntimeError):
    """Raised when diagnostic directory validation, artifact loading, or scoring fails."""


@dataclass(slots=True)
class StageScore:
    """Anonymized diagnostic metrics and status for one pipeline stage."""

    name: str
    index: int
    status: str
    metrics: dict[str, Any] = field(default_factory=dict)
    flags: list[str] = field(default_factory=list)
    skip_reason: str | None = None

    def validate(self) -> None:
        if not isinstance(self.name, str) or self.name not in STAGE_ORDER:
            raise ValueError(f"unknown diagnostic stage name: {self.name!r}")
        if isinstance(self.index, bool) or not isinstance(self.index, int) or not (1 <= self.index <= 8):
            raise ValueError(f"stage index must be 1..8, got {self.index!r}")
        if self.status not in _VALID_STATUSES:
            raise ValueError(f"invalid stage status {self.status!r}")
        if not isinstance(self.metrics, dict):
            raise ValueError("stage metrics must be a dict")
        if not isinstance(self.flags, list):
            raise ValueError("stage flags must be a list")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        out: dict[str, Any] = {
            "index": self.index,
            "name": self.name,
            "status": self.status,
            "metrics": self.metrics,
            "flags": list(self.flags),
        }
        if self.skip_reason is not None:
            out["skip_reason"] = self.skip_reason
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StageScore:
        return cls(
            name=str(data["name"]),
            index=int(data["index"]),
            status=str(data["status"]),
            metrics=dict(data.get("metrics", {})),
            flags=[str(f) for f in data.get("flags", [])],
            skip_reason=data.get("skip_reason"),
        )


@dataclass(slots=True)
class DiagnoseReport:
    """Versioned 8-stage offline diagnostic report (strictly zero lyrics)."""

    work_dir: str
    language: str | None
    overall_status: str
    stages: dict[str, StageScore]
    schema_version: int = DIAGNOSE_SCHEMA_VERSION
    elapsed_sec: float = 0.0

    def validate(self) -> None:
        if isinstance(self.schema_version, bool) or self.schema_version != DIAGNOSE_SCHEMA_VERSION:
            raise ValueError(f"unsupported diagnose schema_version: {self.schema_version!r}")
        if not isinstance(self.work_dir, str) or not self.work_dir:
            raise ValueError("work_dir must be a non-empty string")
        if self.overall_status not in _VALID_STATUSES:
            raise ValueError(f"invalid overall_status: {self.overall_status!r}")
        if not isinstance(self.stages, dict):
            raise ValueError("stages must be a dict")
        for stage in self.stages.values():
            stage.validate()

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "schema_version": self.schema_version,
            "work_dir": self.work_dir,
            "language": self.language,
            "overall_status": self.overall_status,
            "elapsed_sec": round(float(self.elapsed_sec), 3),
            "stages": {name: self.stages[name].to_dict() for name in STAGE_ORDER if name in self.stages},
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DiagnoseReport:
        stages_raw = data.get("stages", {})
        stages = {
            name: StageScore.from_dict(val)
            for name, val in stages_raw.items()
            if isinstance(val, dict)
        }
        return cls(
            schema_version=int(data.get("schema_version", DIAGNOSE_SCHEMA_VERSION)),
            work_dir=str(data["work_dir"]),
            language=data.get("language"),
            overall_status=str(data["overall_status"]),
            stages=stages,
            elapsed_sec=float(data.get("elapsed_sec", 0.0)),
        )


@dataclass(frozen=True, slots=True)
class SimulatedNote:
    """Post-fit vowel span and consonant squeeze details mirrored from sing.rs."""

    phrase_index: int
    note_index: int
    vowel_start_sec: float
    vowel_end_sec: float
    raw_vowel_dur_sec: float
    clamped_vowel_dur_sec: float
    squeezed_consonants: bool
    consonant_overlap: bool


def save_diagnosis(report: DiagnoseReport, path: str | Path) -> Path:
    """Validate and write an anonymized DiagnoseReport JSON file."""
    payload = report.to_dict()
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def _skipped_stage(name: str, reason: str) -> StageScore:
    return StageScore(
        name=name,
        index=STAGE_ORDER.index(name) + 1,
        status="skipped",
        metrics={},
        flags=[],
        skip_reason=reason,
    )


def _worst_status(statuses: list[str]) -> str:
    non_skip = [s for s in statuses if s != "skipped"]
    if not non_skip:
        return "skipped"
    return max(non_skip, key=lambda s: _STATUS_RANK.get(s, 0))


def _round_opt(val: float | None, decimals: int = 3) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(float(val), decimals)


def _rms_db(mean_sq: float) -> float:
    return 10.0 * math.log10(max(mean_sq, _SILENCE_EPS))


def _count_greedy_ctc_letters(
    log_probs: np.ndarray,
    vocab: dict[str, int],
    blank_id: int,
    word_delim_id: int | None,
) -> int:
    """Count collapsed alphabetic greedy-CTC tokens without storing any decoded text."""
    if log_probs.ndim != 2 or log_probs.shape[0] == 0:
        return 0
    ids = np.argmax(log_probs, axis=-1)
    id_to_tok = {v: k for k, v in vocab.items()}
    letter_count = 0
    prev_id = -1
    for raw_id in ids.tolist():
        if raw_id == prev_id:
            continue
        prev_id = raw_id
        if raw_id == blank_id or (word_delim_id is not None and raw_id == word_delim_id):
            continue
        tok = id_to_tok.get(raw_id, "")
        letter_count += sum(1 for ch in tok if ch.isalpha())
    return letter_count


def _find_unaligned_voiced_islands(
    analysis: VocalAnalysis,
    covered_intervals: list[tuple[float, float]],
) -> list[dict[str, float]]:
    """Find contiguous voiced spans >= 0.50 s outside covered_intervals (±0.15 s)."""
    f0_track = analysis.frames.f0_hz or []
    if not f0_track:
        return []
    hop_sec = analysis.frames.hop_samples / analysis.sample_rate
    voiced = np.array([math.isfinite(f) and f > 0.0 for f in f0_track], dtype=bool)
    if not np.any(voiced):
        return []

    bridge_frames = max(0, int(round(_VOICED_ISLAND_BRIDGE_SEC / hop_sec)))
    if bridge_frames > 0:
        true_idx = np.flatnonzero(voiced)
        for a, b in zip(true_idx[:-1], true_idx[1:]):
            if 1 < (b - a) <= bridge_frames + 1:
                voiced[a + 1 : b] = True

    n = voiced.size
    for start_sec, end_sec in covered_intervals:
        lo = max(0, int(math.floor(max(0.0, start_sec - _VOICED_ISLAND_PAD_SEC) / hop_sec)))
        hi = min(n, int(math.ceil((end_sec + _VOICED_ISLAND_PAD_SEC) / hop_sec)))
        if hi > lo:
            voiced[lo:hi] = False

    padded = np.concatenate(([False], voiced, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)

    islands: list[dict[str, float]] = []
    for s_i, e_i in zip(starts, ends):
        s_sec = float(s_i) * hop_sec
        e_sec = float(e_i) * hop_sec
        dur = e_sec - s_sec
        if dur >= _VOICED_ISLAND_MIN_SEC:
            islands.append(
                {
                    "start_sec": round(s_sec, 3),
                    "end_sec": round(e_sec, 3),
                    "duration_sec": round(dur, 3),
                }
            )
    return islands


def diagnose_asr(
    transcript: Transcript | None,
    alignment: LyricsAlignment | None,
    analysis: VocalAnalysis | None,
    vocals_path: Path | None,
    *,
    language: str | None = None,
    models_dir: str | Path | None = None,
    num_threads: int = 2,
    skip_ctc: bool = False,
) -> StageScore:
    """Stage 3: Measure greedy-CTC-vs-transcript letter ratio, >12s spans, and unaligned voiced islands."""
    if transcript is None and alignment is None and analysis is None:
        return _skipped_stage("asr", "missing transcript.json, alignment.json, and vocal_analysis.json")

    flags: list[str] = []
    transcript_present = transcript is not None
    if transcript is not None:
        segment_count: int | None = len(transcript.segments)
        word_count: int | None = sum(len(seg.text.split()) for seg in transcript.segments)
        ref_letters: int | None = sum(1 for seg in transcript.segments for ch in seg.text if ch.isalpha())
        spans = [max(0.0, seg.end_sec - seg.start_sec) for seg in transcript.segments]
        max_span_sec: float | None = max(spans) if spans else 0.0
        long_seg_count: int | None = sum(1 for s in spans if s > _ASR_LONG_SEGMENT_SEC)
        detected_lang = transcript.detected_language
        ref_intervals = [(seg.start_sec, seg.end_sec) for seg in transcript.segments]
    else:
        segment_count = None
        word_count = len(alignment.words) if alignment is not None else None
        ref_letters = (
            sum(1 for w in alignment.words for ch in w.normalized if ch.isalpha())
            if alignment is not None
            else None
        )
        max_span_sec = None
        long_seg_count = None
        detected_lang = None
        ref_intervals = [(w.start_sec, w.end_sec) for w in alignment.words] if alignment is not None else []

    greedy_ctc_letters: int | None = None
    letter_ratio: float | None = None
    ctc_lang = language or (alignment.language if alignment is not None else None)
    if ctc_lang is None and transcript is not None:
        cand_lang = transcript.detected_language or transcript.language
        if cand_lang in DEFAULT_ALIGN_MODELS:
            ctc_lang = cand_lang

    if not skip_ctc and vocals_path is not None and vocals_path.is_file() and ctc_lang in DEFAULT_ALIGN_MODELS:
        model_id = DEFAULT_ALIGN_MODELS[ctc_lang]
        try:
            model_dir = verify_model(model_id, models_dir=models_dir, verify_hashes=False)
            vocab, blank_id, word_delim_id, model_sr, do_normalize = _load_bundle_metadata(model_dir)
            meta = inspect_wav_file(vocals_path, error_cls=DiagnoseError, label="vocals.wav")
            mono, orig_sr = read_wav_mono(meta.path, error_cls=DiagnoseError, label="vocals.wav")
            mono_model = resample_mono(mono, orig_sr, model_sr, error_cls=DiagnoseError)
            del mono
            log_probs = score_ctc_emissions(
                mono_model,
                model_dir,
                do_normalize=do_normalize,
                num_threads=num_threads,
                chunk_sec=DEFAULT_CHUNK_SEC,
                overlap_sec=DEFAULT_OVERLAP_SEC,
            )
            del mono_model
            greedy_ctc_letters = _count_greedy_ctc_letters(log_probs, vocab, blank_id, word_delim_id)
            del log_probs
            gc.collect()
            if ref_letters is not None:
                letter_ratio = ref_letters / max(greedy_ctc_letters, 1)
        except ModelError as exc:
            flags.append(f"greedy CTC skipped: {exc}")

    islands: list[dict[str, float]] = []
    islands_total_sec: float | None = None
    island_count: int | None = None
    if analysis is not None and (alignment is not None or transcript is not None):
        cov_intervals = (
            [(w.start_sec, w.end_sec) for w in alignment.words]
            if alignment is not None
            else ref_intervals
        )
        islands = _find_unaligned_voiced_islands(analysis, cov_intervals)
        island_count = len(islands)
        islands_total_sec = sum(item["duration_sec"] for item in islands)

    status = "ok"
    if transcript_present and segment_count == 0:
        status = "fail"
        flags.append("transcript.json has zero segments")
    if long_seg_count is not None and long_seg_count > 0:
        status = _worst_status([status, "warn"])
        flags.append(f"{long_seg_count} transcript segment(s) exceed {_ASR_LONG_SEGMENT_SEC:.0f}s (max {max_span_sec:.2f}s)")
    if letter_ratio is not None:
        if letter_ratio < 0.45:
            status = "fail"
            flags.append(f"severe transcript under-capture vs greedy CTC (ratio={letter_ratio:.3f})")
        elif letter_ratio < 0.65 or letter_ratio > 1.60:
            status = _worst_status([status, "warn"])
            flags.append(f"transcript/greedy-CTC letter mismatch (ratio={letter_ratio:.3f})")
    if islands_total_sec is not None:
        if islands_total_sec > 15.0:
            status = "fail"
            flags.append(f"large unaligned voiced audio ({islands_total_sec:.2f}s across {island_count} islands)")
        elif islands_total_sec > 3.0:
            status = _worst_status([status, "warn"])
            flags.append(f"unaligned voiced islands ({islands_total_sec:.2f}s across {island_count} islands)")

    metrics: dict[str, Any] = {
        "transcript_present": transcript_present,
        "detected_language": detected_lang,
        "segment_count": segment_count,
        "transcript_word_count": word_count,
        "reference_letter_count": ref_letters,
        "max_segment_span_sec": _round_opt(max_span_sec, 3),
        "long_segment_count_gt_12s": long_seg_count,
        "greedy_ctc_letter_count": greedy_ctc_letters,
        "greedy_ctc_vs_transcript_letter_ratio": _round_opt(letter_ratio, 4),
        "unaligned_voiced_island_count": island_count,
        "unaligned_voiced_total_sec": _round_opt(islands_total_sec, 3),
        "unaligned_voiced_islands": islands[:_MAX_VOICED_ISLANDS],
    }
    return StageScore(name="asr", index=3, status=status, metrics=metrics, flags=flags)


def diagnose_alignment(
    alignment: LyricsAlignment | None,
    analysis: VocalAnalysis | None = None,
) -> StageScore:
    """Stage 4: Measure voiced-frame coverage, confidence quantiles, and <=2-char collapse rate."""
    if alignment is None:
        return _skipped_stage("alignment", "missing alignment.json")

    words = alignment.words
    word_count = len(words)
    confs = [w.confidence for w in words]
    if confs:
        p10, p50, p90 = (float(x) for x in np.percentile(confs, [10, 50, 90]))
        mean_conf = float(np.mean(confs))
    else:
        p10 = p50 = p90 = mean_conf = 0.0

    short_2char = 0
    collapsed_2char = 0
    words_lt_40ms = 0
    for w in words:
        dur = max(0.0, w.end_sec - w.start_sec)
        if dur < 0.040:
            words_lt_40ms += 1
        alpha_len = sum(1 for ch in w.normalized if ch.isalpha())
        eff_len = alpha_len if alpha_len > 0 else len(w.normalized)
        if eff_len <= _SHORT_2CHAR_MAX_LEN:
            short_2char += 1
            if dur < _SHORT_2CHAR_COLLAPSE_SEC:
                collapsed_2char += 1

    collapse_rate = (collapsed_2char / short_2char) if short_2char > 0 else 0.0

    voiced_coverage: float | None = None
    if analysis is not None and analysis.frames.f0_hz:
        f0_track = analysis.frames.f0_hz
        hop_sec = analysis.frames.hop_samples / analysis.sample_rate
        voiced_mask = np.array([math.isfinite(f) and f > 0.0 for f in f0_track], dtype=bool)
        if np.any(voiced_mask):
            covered = np.zeros(voiced_mask.size, dtype=bool)
            for w in words:
                f0 = max(0, int(math.floor(w.start_sec / hop_sec)))
                f1 = min(voiced_mask.size, int(math.ceil(w.end_sec / hop_sec)))
                if f1 > f0:
                    covered[f0:f1] = True
            voiced_coverage = float(np.sum(covered & voiced_mask)) / float(np.sum(voiced_mask))

    active_cov = alignment.diagnostics.active_frame_coverage if alignment.diagnostics is not None else None
    windowed = alignment.diagnostics.windowed if alignment.diagnostics is not None else False

    flags: list[str] = []
    status = "ok"
    if word_count == 0:
        status = "fail"
        flags.append("zero aligned words")
    else:
        if p50 < 0.30:
            status = "fail"
            flags.append(f"very low median alignment confidence (p50={p50:.3f})")
        elif p50 < 0.55 or p10 < 0.15:
            status = _worst_status([status, "warn"])
            flags.append(f"low alignment confidence tail (p10={p10:.3f}, p50={p50:.3f})")

        if voiced_coverage is not None:
            if voiced_coverage < 0.50:
                status = "fail"
                flags.append(f"low voiced-frame coverage ({voiced_coverage * 100:.1f}%)")
            elif voiced_coverage < 0.75:
                status = _worst_status([status, "warn"])
                flags.append(f"partial voiced-frame coverage ({voiced_coverage * 100:.1f}%)")

        if short_2char > 0 and collapse_rate > 0.35:
            status = _worst_status([status, "warn"])
            flags.append(
                f"high <=2-char <60ms collapse rate ({collapsed_2char}/{short_2char} = {collapse_rate * 100:.1f}%)"
            )

    metrics: dict[str, Any] = {
        "language": alignment.language,
        "windowed": windowed,
        "word_count": word_count,
        "voiced_frame_coverage": _round_opt(voiced_coverage, 4),
        "active_frame_coverage": _round_opt(active_cov, 4),
        "confidence_mean": _round_opt(mean_conf, 4),
        "confidence_p10": _round_opt(p10, 4),
        "confidence_p50": _round_opt(p50, 4),
        "confidence_p90": _round_opt(p90, 4),
        "short_2char_count": short_2char,
        "collapsed_2char_lt_60ms_count": collapsed_2char,
        "collapsed_2char_lt_60ms_rate": _round_opt(collapse_rate, 4),
        "words_lt_40ms_count": words_lt_40ms,
    }
    return StageScore(name="alignment", index=4, status=status, metrics=metrics, flags=flags)


def _is_english_oov(g2p: EnglishG2P, word: str) -> bool:
    """Return True if EnglishG2P.word_to_segments falls back to OOV rules for word."""
    lower = word.replace("\u2019", "'").replace("\u2018", "'").lower().strip()
    if not lower:
        return False
    if parse_vocalization_syllables(lower, language="en") is not None:
        return False
    if g2p._lookup_entry(lower) is not None:
        return False
    if lower.endswith("in'") and len(lower) >= 4 and g2p._lookup_ing_to_in(lower[:-3]) is not None:
        return False

    clean = lower.strip("'")
    if not clean or clean.isdigit():
        return False
    if g2p._lookup_entry(clean) is not None:
        return False
    if clean.endswith("in") and len(clean) >= 5 and g2p._lookup_ing_to_in(clean[:-2]) is not None:
        return False
    if "-" in clean:
        parts = [p for p in clean.split("-") if p]
        return any(_is_english_oov(g2p, p) for p in parts)

    stem: str | None = None
    if clean.endswith("'s"):
        stem = clean[:-2]
    elif not lower.startswith("'") and lower.endswith("s'") and not clean.endswith("ss"):
        stem = clean[:-1]
    if stem and len(stem) >= 2 and g2p._lookup_entry(stem) is not None:
        return False

    if "'" in clean:
        if clean in _IRREGULAR_NT:
            return False
        if clean.endswith("n't") and len(clean) > 3:
            return _is_english_oov(g2p, clean[:-3])
        for suffix in ("'ve", "'ll", "'d", "'re", "'m"):
            if clean.endswith(suffix) and len(clean) > len(suffix):
                return _is_english_oov(g2p, clean[: -len(suffix)])
        parts = [p for p in clean.split("'") if p]
        if len(parts) >= 2:
            for idx, part in enumerate(parts):
                if idx > 0 and part in ("em", "in", "n"):
                    continue
                if idx == 0 and g2p._lookup_entry(part) is None and g2p._lookup_entry(part + "e") is not None:
                    continue
                if _is_english_oov(g2p, part):
                    return True
            return False
    return True


def diagnose_g2p(
    alignment: LyricsAlignment | None,
    song_ir: SongIR | None,
    analysis: VocalAnalysis | None = None,
    *,
    language: str | None = None,
    models_dir: str | Path | None = None,
) -> StageScore:
    """Stage 5: Measure stretched-syllable explosions, OOV rate, and blocked long-note melismas."""
    if alignment is None and song_ir is None:
        return _skipped_stage("g2p", "missing alignment.json and song_ir.json")

    lang = (
        language
        or (alignment.language if alignment is not None else None)
        or (song_ir.language if song_ir is not None else None)
        or "en"
    ).strip().lower()
    if lang not in SUPPORTED_G2P_LANGUAGES:
        return _skipped_stage("g2p", f"unsupported G2P language {lang!r}")

    if lang == "de":
        g2p: GermanG2P | EnglishG2P = GermanG2P()
        lexicon_loaded = False
    else:
        g2p = EnglishG2P.from_models_dir(models_dir=models_dir, require_dict=False)
        lexicon_loaded = g2p.has_lexicon

    word_texts = (
        [w.text for w in alignment.words]
        if alignment is not None
        else [w.text for w in song_ir.words]  # type: ignore[union-attr]
    )

    explosions: list[dict[str, int]] = []
    stretched_count = 0
    mixed_voc_fallback_count = 0
    oov_indices: list[int] = []
    oov_count = 0

    for idx, w_text in enumerate(word_texts):
        lower = w_text.lower().strip()
        alpha_len = sum(1 for ch in w_text if ch.isalpha())
        syls = g2p.word_to_syllables(w_text)
        n_syl = len(syls)
        has_stretch = bool(_STRETCHED_CHAR_RE.search(lower))
        if has_stretch:
            stretched_count += 1
        if (has_stretch and n_syl >= 3) or (alpha_len > 0 and n_syl > max(4, alpha_len // 2)):
            explosions.append({"index": idx, "char_len": alpha_len, "syllable_count": n_syl})
        if alpha_len >= 4 and _PURE_VOCAL_RE.match(lower) and not is_vocalization_word(w_text, language=lang):
            mixed_voc_fallback_count += 1
        if isinstance(g2p, EnglishG2P) and lexicon_loaded and _is_english_oov(g2p, w_text):
            oov_count += 1
            if len(oov_indices) < _MAX_STORED_ITEMS:
                oov_indices.append(idx)

    oov_rate: float | None = (oov_count / len(word_texts)) if (lexicon_loaded and word_texts) else None

    blocked_melismas: list[dict[str, Any]] = []
    if song_ir is not None and analysis is not None:
        for p_idx, phrase in enumerate(song_ir.phrases):
            cursor = phrase.t0_sec
            for n_idx, note in enumerate(phrase.notes):
                next_is_mel = (n_idx + 1 < len(phrase.notes)) and (phrase.notes[n_idx + 1].syl.melisma is True)
                if note.syl.melisma is not True and not next_is_mel and note.beats >= MELISMA_MIN_SYLLABLE_SEC:
                    blocked_by_rule = bool(note.syl.coda) or (note.syl.nucleus.ipa not in CHIMERA_VOWELS)
                    if blocked_by_rule:
                        cand = split_melisma_notes(
                            note.syl,
                            cursor,
                            note.beats,
                            analysis,
                            semitones=0.0,
                            allow_melisma=True,
                        )
                        if len(cand) >= 2:
                            blocked_melismas.append(
                                {
                                    "phrase_index": p_idx,
                                    "note_index": n_idx,
                                    "start_sec": round(cursor, 4),
                                    "dur_sec": round(note.beats, 4),
                                    "candidate_notes": len(cand),
                                }
                            )
                cursor += note.beats

    flags: list[str] = []
    status = "ok"
    if len(explosions) >= 5:
        status = "fail"
        flags.append(f"{len(explosions)} stretched-syllable explosions")
    elif explosions:
        status = _worst_status([status, "warn"])
        flags.append(f"{len(explosions)} stretched-syllable explosion(s)")

    if oov_rate is not None:
        if oov_rate > 0.35:
            status = "fail"
            flags.append(f"high English OOV rate ({oov_count}/{len(word_texts)} = {oov_rate * 100:.1f}%)")
        elif oov_rate > 0.10:
            status = _worst_status([status, "warn"])
            flags.append(f"elevated English OOV rate ({oov_count}/{len(word_texts)} = {oov_rate * 100:.1f}%)")

    if len(blocked_melismas) >= 3:
        status = _worst_status([status, "warn"])
        flags.append(f"{len(blocked_melismas)} long-note melismas blocked on diphthongs/codas")

    metrics: dict[str, Any] = {
        "language": lang,
        "word_count": len(word_texts),
        "lexicon_loaded": lexicon_loaded,
        "oov_count": oov_count if lexicon_loaded else None,
        "oov_rate": _round_opt(oov_rate, 4),
        "oov_indices": oov_indices if lexicon_loaded else None,
        "stretched_word_count": stretched_count,
        "stretched_syllable_explosion_count": len(explosions),
        "stretched_syllable_explosions": explosions[:_MAX_WORST_WORDS],
        "mixed_vocalization_fallback_count": mixed_voc_fallback_count,
        "blocked_long_note_melisma_count": len(blocked_melismas) if (song_ir is not None and analysis is not None) else None,
        "blocked_melisma_spans": blocked_melismas[:_MAX_WORST_WORDS] if (song_ir is not None and analysis is not None) else None,
    }
    return StageScore(name="g2p", index=5, status=status, metrics=metrics, flags=flags)


def _cons_durs(segs: list[Any]) -> list[float]:
    return [
        float(seg.dur)
        if seg.dur is not None
        else _CHIMERA_CONSONANT_DUR_SEC.get(seg.ipa, DEFAULT_CONSONANT_DUR_SEC) * SUNG_CONSONANT_SCALE
        for seg in segs
    ]


def simulate_phrase_post_fit(
    phrase: Phrase,
    *,
    phrase_index: int = 0,
    pre_roll_sec: float = 0.0,
) -> list[SimulatedNote]:
    """Simulate sing.rs::plan_song consonant fit() and vowel durations for one Phrase (bpm=60)."""
    notes = phrase.notes
    n = len(notes)
    if n == 0:
        return []

    times: list[float] = []
    t = phrase.t0_sec + pre_roll_sec
    for note in notes:
        times.append(t)
        t += note.beats

    def _voice_lag(k: int) -> float:
        syl = notes[k].syl
        if syl.melisma is True or not syl.onset:
            return 0.0
        return max(0.0, float(syl.voice_lag or 0.0))

    def _vowel_lead(k: int) -> float:
        if notes[k].syl.nucleus.ipa in _RISING_DIPHTHONG_IPAS:
            return 0.0
        return _voice_lag(k)

    starts = [times[k] - _vowel_lead(k) for k in range(n)]
    onsets: list[list[float]] = [
        [] if notes[k].syl.melisma is True else _cons_durs(notes[k].syl.onset)
        for k in range(n)
    ]

    codas: list[list[float]] = []
    for k in range(n):
        if k < n - 1 and notes[k + 1].syl.melisma is True:
            codas.append([])
        else:
            last_idx = k
            while last_idx < n - 1 and notes[last_idx + 1].syl.melisma is True:
                last_idx += 1
            codas.append(_cons_durs(notes[last_idx].syl.coda))

    last_end = times[-1] + notes[-1].beats - min(_FINAL_RESERVE_SEC, 0.3 * notes[-1].beats)
    squeezed = [False] * n

    for k in range(n - 1):
        share = notes[k + 1].syl.onset_share
        if share is None or share <= 0.0:
            continue
        lead = times[k + 1] - starts[k + 1]
        cons = sum(codas[k]) + sum(onsets[k + 1]) + lead
        room = share * (times[k + 1] - times[k])
        if cons > room > 0.0:
            factor = room / cons
            codas[k] = [max(_POST_FIT_MIN_CONSONANT_SEC, d * factor) for d in codas[k]]
            onsets[k + 1] = [max(_POST_FIT_MIN_CONSONANT_SEC, d * factor) for d in onsets[k + 1]]
            starts[k + 1] = times[k + 1] - lead * factor
            squeezed[k] = True
            squeezed[k + 1] = True

    if _voice_lag(0) > 0.0:
        lead0 = times[0] - starts[0]
        cons0 = sum(onsets[0]) + lead0
        room0 = times[0] - _PHRASE_LEAD_SEC
        if cons0 > room0 > 0.0:
            factor = room0 / cons0
            onsets[0] = [max(_POST_FIT_MIN_CONSONANT_SEC, d * factor) for d in onsets[0]]
            starts[0] = times[0] - lead0 * factor
            squeezed[0] = True

    for k in range(n):
        span = (starts[k + 1] - starts[k]) if k < n - 1 else (last_end - starts[k])
        next_onset = onsets[k + 1] if k < n - 1 else []
        cons = sum(codas[k]) + sum(next_onset)
        room = span - _POST_FIT_MIN_VOWEL_SEC
        if cons > room and cons > 0.0:
            scale = max(0.0, room) / cons
            codas[k] = [max(_POST_FIT_MIN_CONSONANT_SEC, d * scale) for d in codas[k]]
            if k < n - 1:
                onsets[k + 1] = [max(_POST_FIT_MIN_CONSONANT_SEC, d * scale) for d in onsets[k + 1]]
                squeezed[k + 1] = True
            squeezed[k] = True

    out: list[SimulatedNote] = []
    for k in range(n):
        note_end = (starts[k + 1] - sum(onsets[k + 1])) if k < n - 1 else last_end
        vdur_raw = note_end - starts[k] - sum(codas[k])
        vdur = max(_POST_FIT_VOWEL_FLOOR_SEC, vdur_raw)

        syl = notes[k].syl
        has_closure_onset = any(s.ipa in _ORAL_CLOSURE_IPAS for s in syl.onset)
        has_closure_coda = any(s.ipa in _ORAL_CLOSURE_IPAS for s in syl.coda)
        next_closure_onset = k < n - 1 and any(s.ipa in _ORAL_CLOSURE_IPAS for s in notes[k + 1].syl.onset)
        closure_overlap = has_closure_onset and (has_closure_coda or next_closure_onset) and vdur < _CLOSURE_RELEASE_HOLD_SEC

        vot_overlap = False
        if syl.melisma is not True and syl.onset:
            last_on = syl.onset[-1]
            prev_ipa = syl.onset[-2].ipa if len(syl.onset) >= 2 else ""
            if last_on.ipa in _ASPIRATED_STOP_IPAS and last_on.aspirated is not False and prev_ipa not in ("s", "ʃ"):
                vot_sec = float(last_on.vot) if last_on.vot is not None else _DEFAULT_VOT_SEC
                eff_tail = vot_sec * (0.4 if last_on.short_ramp else 0.9)
                if eff_tail > vdur:
                    vot_overlap = True

        song_v_start = max(0.0, starts[k] - pre_roll_sec)
        song_v_end = max(song_v_start, song_v_start + vdur)
        out.append(
            SimulatedNote(
                phrase_index=phrase_index,
                note_index=k,
                vowel_start_sec=song_v_start,
                vowel_end_sec=song_v_end,
                raw_vowel_dur_sec=vdur_raw,
                clamped_vowel_dur_sec=vdur,
                squeezed_consonants=squeezed[k],
                consonant_overlap=closure_overlap or vot_overlap,
            )
        )
    return out


def diagnose_planner(
    song_ir: SongIR | None,
    analysis: VocalAnalysis | None = None,
    alignment: LyricsAlignment | None = None,
) -> tuple[StageScore, list[tuple[float, float]]]:
    """Stage 6: Simulate post-fit vowel durations, consonant overlaps, and truncated sustained tails."""
    if song_ir is None:
        return _skipped_stage("planner", "missing song_ir.json"), []

    phrases = [p for p in song_ir.phrases if p.notes]
    pre_roll_sec = 0.5 if any(p.t0_sec < 0.4 for p in phrases) else 0.0

    sim_notes: list[SimulatedNote] = []
    vowel_spans: list[tuple[float, float]] = []
    cross_phrase_overlaps = 0
    prev_phrase_end = 0.0

    for p_idx, phrase in enumerate(phrases):
        p_sim = simulate_phrase_post_fit(phrase, phrase_index=p_idx, pre_roll_sec=pre_roll_sec)
        sim_notes.extend(p_sim)
        for sn in p_sim:
            vowel_spans.append((sn.vowel_start_sec, sn.vowel_end_sec))
        first_onset_dur = sum(_cons_durs(phrase.notes[0].syl.onset)) if phrase.notes[0].syl.melisma is not True else 0.0
        first_start = (p_sim[0].vowel_start_sec - first_onset_dur) if p_sim else phrase.t0_sec
        if p_idx > 0 and first_start < prev_phrase_end - 1e-4:
            cross_phrase_overlaps += 1
        prev_phrase_end = phrase.t0_sec + sum(n.beats for n in phrase.notes)

    note_count = len(sim_notes)
    lt_50ms = sum(1 for sn in sim_notes if sn.raw_vowel_dur_sec < (_POST_FIT_MIN_VOWEL_SEC - 5e-4))
    lt_50ms_rate = (lt_50ms / note_count) if note_count > 0 else 0.0
    squeezed_count = sum(1 for sn in sim_notes if sn.squeezed_consonants)
    overlap_count = sum(1 for sn in sim_notes if sn.consonant_overlap) + cross_phrase_overlaps
    raw_ms = [sn.raw_vowel_dur_sec * 1000.0 for sn in sim_notes]
    min_vowel_ms = min(raw_ms) if raw_ms else None
    p10_vowel_ms = float(np.percentile(raw_ms, 10)) if raw_ms else None

    truncated_tails = 0
    max_excess_sec = 0.0
    tail_cap_hits = 0
    if analysis is not None and analysis.frames.f0_hz:
        f0_track = analysis.frames.f0_hz
        pressure = analysis.frames.pressure_cmh2o
        rms = analysis.rms_dbfs
        hop_sec = analysis.frames.hop_samples / analysis.sample_rate
        for p_idx, phrase in enumerate(phrases):
            phrase_end = phrase.t0_sec + sum(n.beats for n in phrase.notes)
            max_allowed = (
                phrases[p_idx + 1].t0_sec - PHRASE_TAIL_CLEARANCE_SEC
                if p_idx + 1 < len(phrases)
                else analysis.duration_sec
            )
            if max_allowed <= phrase_end + _TRUNCATED_TAIL_MIN_EXCESS_SEC:
                continue
            start_i = max(0, int(math.floor(phrase_end / hop_sec)))
            end_i = min(len(f0_track), int(math.floor(max_allowed / hop_sec)))
            last_active: int | None = None
            unvoiced_run = 0
            for idx in range(start_i, end_i):
                energetic = math.isfinite(f0_track[idx]) and f0_track[idx] > 0.0
                if energetic and pressure is not None and idx < len(pressure):
                    energetic = pressure[idx] > TAIL_PRESSURE_THRESHOLD_CMH2O
                if energetic and rms and idx < len(rms):
                    energetic = rms[idx] > TAIL_RMS_FLOOR_DBFS
                if energetic:
                    last_active = idx
                    unvoiced_run = 0
                else:
                    unvoiced_run += 1
                    if unvoiced_run > TAIL_MAX_UNVOICED_BRIDGE_FRAMES:
                        break
            if last_active is not None:
                excess = ((last_active + 1) * hop_sec) - phrase_end
                if excess >= _TRUNCATED_TAIL_MIN_EXCESS_SEC:
                    truncated_tails += 1
                    max_excess_sec = max(max_excess_sec, excess)

        if alignment is not None and len(alignment.words) == len(song_ir.words):
            for aw, ws in zip(alignment.words, song_ir.words):
                ext = ws.end_sec - aw.end_sec
                if ext >= _TAIL_CAP_HIT_SEC:
                    tail_cap_hits += 1

    flags: list[str] = []
    status = "ok"
    if len(phrases) == 0 or note_count == 0:
        status = "fail"
        flags.append("SongIR contains zero notes")
    else:
        if lt_50ms_rate > 0.15:
            status = "fail"
            flags.append(f"high post-fit vowel <50ms rate ({lt_50ms}/{note_count} = {lt_50ms_rate * 100:.1f}%)")
        elif lt_50ms > 0:
            status = _worst_status([status, "warn"])
            flags.append(f"{lt_50ms} note(s) have post-fit vowel <50ms")

        if (overlap_count / note_count) > 0.25:
            status = "fail"
            flags.append(f"widespread consonant/VOT overlap ({overlap_count}/{note_count})")
        elif overlap_count >= 3:
            status = _worst_status([status, "warn"])
            flags.append(f"{overlap_count} consonant/VOT overlap(s)")

        if truncated_tails > 0:
            status = _worst_status([status, "warn"])
            flags.append(f"{truncated_tails} truncated sustained tail(s) (max excess {max_excess_sec:.2f}s)")

    metrics: dict[str, Any] = {
        "phrase_count": len(phrases),
        "note_count": note_count,
        "post_fit_vowel_lt_50ms_count": lt_50ms,
        "post_fit_vowel_lt_50ms_rate": _round_opt(lt_50ms_rate, 4),
        "min_post_fit_vowel_ms": _round_opt(min_vowel_ms, 2),
        "p10_post_fit_vowel_ms": _round_opt(p10_vowel_ms, 2),
        "squeezed_consonant_note_count": squeezed_count,
        "consonant_overlap_count": overlap_count,
        "truncated_sustained_tail_count": truncated_tails if analysis is not None else None,
        "truncated_tail_max_excess_sec": _round_opt(max_excess_sec, 3) if analysis is not None else None,
        "tail_cap_hit_count": tail_cap_hits if (analysis is not None and alignment is not None) else None,
    }
    return StageScore(name="planner", index=6, status=status, metrics=metrics, flags=flags), vowel_spans
