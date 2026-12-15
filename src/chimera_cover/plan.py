"""SongIR timeline planner combining vocal analysis, lyrics alignment, and G2P."""

from __future__ import annotations

import json
import math
import statistics
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from chimera_cover._audio import read_wav_mono
from chimera_cover.align import AlignedWord, LyricsAlignment, load_alignment
from chimera_cover.analyze import (
    DEFAULT_VOCALIZATION_VOWEL_IPA,
    AnalysisError,
    VocalAnalysis,
    estimate_span_formants_f1_f2,
    hz_to_midi,
    load_vocal_analysis,
    map_formants_to_monophthong,
)
from chimera_cover.g2p_de import GermanG2P
from chimera_cover.g2p_en import EnglishG2P, load_cmudict
from chimera_cover.ingest import IngestError, _validate_input_file
from chimera_cover.ir import (
    BodyMix,
    FrameTracks,
    Phrase,
    Segment,
    SongIR,
    SungNote,
    Syllable,
    VoiceConfig,
    WordSpan,
    _require_finite,
    _require_nonneg,
    _require_pos,
    _require_unit,
    save_song_ir,
)
from chimera_cover.phonetics import (
    CHIMERA_DIPHTHONGS,
    CHIMERA_NUCLEI,
    CHIMERA_VOWELS,
    SUPPORTED_G2P_LANGUAGES,
    VOCALIZATION_GLOTTAL_FRICATIVE_DUR_SEC,
    VOCALIZATION_GLOTTAL_STOP_DUR_SEC,
    is_vocalization_word,
)
from chimera_cover.pitch import FORMANT_SEMITONE_SCALE_EXP, estimate_body_mix

# Neutral anatomical body presets kept constant per vocal stem to preserve .tele FDTD geometry.
VOICE_PRESETS: dict[str, BodyMix] = {
    "low": BodyMix(female=0.0, child=0.0),
    "mid": BodyMix(female=0.5, child=0.0),
    "high": BodyMix(female=1.0, child=0.0),
    "treble": BodyMix(female=0.3, child=0.7),
}

DEFAULT_EPILARYNX = 0.70
DEFAULT_PHRASE_GAP_SEC = 0.25
DEFAULT_LINE_BREAK_GAP_SEC = 0.18
SILENCE_GAP_MIN_SEC = 0.18
SILENCE_PRESSURE_THRESHOLD = 2.0
SILENCE_RMS_DBFS_THRESHOLD = -50.0
MIN_WORD_SLOT_SEC = 0.02
MIN_SYLLABLE_FLOOR_SEC = 0.020
SUNG_CONSONANT_SCALE = 0.8
DEFAULT_CONSONANT_DUR_SEC = 0.070
DEFAULT_ONSET_SHARE = 0.55
FAST_NOTE_ONSET_SHARE = 0.50
FAST_NOTE_THRESHOLD_SEC = 0.14
VOICE_LAG_ASPIRATED_STOP_SEC = 0.035
VOICE_LAG_AFFRICATE_SEC = 0.030
VOICE_LAG_VOICELESS_FRICATIVE_SEC = 0.025
FAST_VOT_SLOT_THRESHOLD_SEC = 0.25
FAST_VOT_SLOT_FRACTION = 0.18
MIN_FAST_VOT_SEC = 0.012
MAX_FAST_VOT_SEC = 0.045
SPIKY_SHORT_WORD_MAX_SEC = 0.06
SHORT_WORD_MAX_BRIDGE_GAP_SEC = 0.45
SHORT_WORD_SILENCE_SPLIT_MIN_SEC = 0.25
SHORT_VOICELESS_CODA_MIN_PHRASE_FINAL_SEC = 0.11
SHORT_OPEN_MIN_PHRASE_FINAL_SEC = 0.08
SHORT_VOICELESS_CODA_SLOT_SEC = 0.12
SHORT_VOICELESS_CODA_MAX_SHARE = 0.30
CHIMERA_MIN_CONSONANT_DUR_SEC = 0.025
MAX_TAIL_EXTENSION_SEC = 0.55
MAX_SUSTAINED_TAIL_EXTENSION_SEC = 10.0
PHRASE_TAIL_CLEARANCE_SEC = 0.12
TAIL_PRESSURE_THRESHOLD_CMH2O = 4.8
TAIL_RMS_FLOOR_DBFS = -42.0
TAIL_MAX_UNVOICED_BRIDGE_FRAMES = 2
MELISMA_MIN_SYLLABLE_SEC = 0.35
MELISMA_MIN_NOTE_SEC = 0.12
MELISMA_MIN_SEMITONE_STEP = 1.5
MAX_DURATION_MISMATCH_SEC = 2.0
MAX_SEMITONES_SHIFT = 24.0
MIN_MIDI = 24.0
MAX_MIDI = 108.0
DEFAULT_FALLBACK_MIDI = 60.0
MAX_ANALYSIS_JSON_BYTES = 64 * 1024 * 1024
MAX_ALIGNMENT_JSON_BYTES = 16 * 1024 * 1024

VOCALIZATION_MIN_SPAN_SEC = 0.45
VOCALIZATION_MIN_SUBSPAN_SEC = 0.14
VOCALIZATION_BOUNDARY_CLEARANCE_SEC = 0.12
VOCALIZATION_MIN_VOICED_FRAC = 0.70
VOCALIZATION_MIN_CONFIDENCE = 0.65
VOCALIZATION_MIN_RMS_DBFS = -46.0
VOCALIZATION_MIN_PRESSURE_CMH2O = 5.0
VOCALIZATION_MAX_BRIDGE_GAP_SEC = 0.05
VOCALIZATION_DIP_WINDOW_SEC = 0.40
VOCALIZATION_DIP_PROMINENCE_DB = 4.5
VOCALIZATION_PRESSURE_DIP_CMH2O = 1.2
VOCALIZATION_DIP_MIN_SEP_SEC = 0.16
VOCALIZATION_GLOTTAL_STOP_DROP_DB = 7.0
VOCALIZATION_GLOTTAL_STOP_PRESSURE_DROP_CMH2O = 2.2
VOCALIZATION_GLOTTAL_STOP_CONF_MAX = 0.45

# Baseline consonant durations (seconds) mirrored from CHIMERA `inventory.rs` before 0.8x sung scaling.
_CHIMERA_CONSONANT_DUR_SEC: dict[str, float] = {
    "p": 0.085,
    "b": 0.070,
    "t": 0.075,
    "t̪": 0.075,
    "d": 0.060,
    "k": 0.080,
    "g": 0.070,
    "ʔ": 0.060,
    "m": 0.075,
    "n": 0.070,
    "ŋ": 0.080,
    "f": 0.110,
    "θ": 0.110,
    "s": 0.120,
    "ʃ": 0.120,
    "ç": 0.120,
    "x": 0.120,
    "χ": 0.120,
    "h": 0.090,
    "v": 0.080,
    "ð": 0.070,
    "z": 0.090,
    "ʒ": 0.090,
    "ʁ": 0.090,
    "ɦ": 0.080,
    "ts": 0.140,
    "pf": 0.140,
    "dz": 0.120,
    "tʃ": 0.150,
    "dʒ": 0.130,
    "w": 0.060,
    "ɹ": 0.065,
    "l": 0.065,
    "l̪": 0.065,
    "j": 0.055,
    "ɫ": 0.075,
    "ɾ": 0.025,
    "r": 0.110,
    "ʀ": 0.110,
}
_ASPIRATED_STOP_IPAS = frozenset({"p", "t", "k", "t̪"})
_VOICELESS_AFFRICATE_IPAS = frozenset({"tʃ", "ts", "pf"})
_VOICELESS_FRICATIVE_IPAS = frozenset({"f", "θ", "s", "ʃ", "ç", "x", "χ", "h"})
_VOICELESS_CODA_IPAS = _ASPIRATED_STOP_IPAS | _VOICELESS_AFFRICATE_IPAS | _VOICELESS_FRICATIVE_IPAS


class PlanError(RuntimeError):
    """Raised when SongIR planning, input validation, or timeline assembly fails."""


@dataclass(frozen=True, slots=True)
class PlanConfig:
    """Configuration options for building a SongIR v1 from analysis and alignment."""

    language: str | None = None
    voice_preset: str = "auto"
    female: float | None = None
    child: float | None = None
    epilarynx: float | None = DEFAULT_EPILARYNX
    semitones: float = 0.0
    bpm: float | None = None
    downbeat_sec: float | None = None
    phrase_gap_sec: float = DEFAULT_PHRASE_GAP_SEC
    line_break_gap_sec: float = DEFAULT_LINE_BREAK_GAP_SEC
    require_dict: bool = False
    fill_vocalizations: bool = False

    def validate(self) -> None:
        if self.language is not None:
            if not isinstance(self.language, str) or self.language.strip().lower() not in SUPPORTED_G2P_LANGUAGES:
                supported = ", ".join(sorted(SUPPORTED_G2P_LANGUAGES))
                raise ValueError(f"language must be one of ({supported}), got {self.language!r}")
        if not isinstance(self.voice_preset, str) or (
            self.voice_preset != "auto" and self.voice_preset not in VOICE_PRESETS
        ):
            allowed = ", ".join(("auto", *VOICE_PRESETS))
            raise ValueError(f"voice_preset must be one of ({allowed}), got {self.voice_preset!r}")
        if self.female is not None:
            _require_unit(self.female, "female")
        if self.child is not None:
            _require_unit(self.child, "child")
        if self.epilarynx is not None:
            _require_unit(self.epilarynx, "epilarynx")
        shift = _require_finite(self.semitones, "semitones")
        if abs(shift) > MAX_SEMITONES_SHIFT:
            raise ValueError(f"semitones must be in [-{MAX_SEMITONES_SHIFT}, {MAX_SEMITONES_SHIFT}], got {shift}")
        if self.bpm is not None:
            _require_pos(self.bpm, "bpm")
        if self.downbeat_sec is not None:
            _require_nonneg(self.downbeat_sec, "downbeat_sec")
        _require_nonneg(self.phrase_gap_sec, "phrase_gap_sec")
        _require_nonneg(self.line_break_gap_sec, "line_break_gap_sec")
        if not isinstance(self.require_dict, bool):
            raise ValueError(f"require_dict must be a bool, got {type(self.require_dict).__name__}")
        if not isinstance(self.fill_vocalizations, bool):
            raise ValueError(
                f"fill_vocalizations must be a bool, got {type(self.fill_vocalizations).__name__}"
            )


@dataclass(slots=True)
class PlanResult:
    """Result returned by SongIR planning."""

    song_ir: SongIR
    song_ir_path: Path | None = None
    word_count: int = 0
    syllable_count: int = 0
    phrase_count: int = 0
    used_lexicon: bool = False
    elapsed_sec: float | None = None


def resolve_voice_body(
    suggested: BodyMix,
    *,
    preset: str = "auto",
    female: float | None = None,
    child: float | None = None,
) -> BodyMix:
    """Resolve the anatomical BodyMix from a preset or analysis estimate plus overrides."""
    if preset == "auto":
        base = suggested
    elif preset in VOICE_PRESETS:
        base = VOICE_PRESETS[preset]
    else:
        allowed = ", ".join(("auto", *VOICE_PRESETS))
        raise ValueError(f"unknown voice preset {preset!r}; expected one of: {allowed}")

    resolved = BodyMix(
        female=base.female if female is None else _require_unit(female, "female"),
        child=base.child if child is None else _require_unit(child, "child"),
    )
    resolved.validate()
    return resolved


def shift_frame_tracks(frames: FrameTracks, semitones: float) -> FrameTracks:
    """Return a copy of FrameTracks with positive F0 values shifted by semitones."""
    shift = _require_finite(semitones, "semitones")
    ratio = 2.0 ** (shift / 12.0)

    if frames.f0_hz is None:
        shifted_f0 = None
    elif shift == 0.0:
        shifted_f0 = [f0 if f0 > 0.0 else 0.0 for f0 in frames.f0_hz]
    else:
        # Preserve unvoiced 0.0 frames while clamping shifted F0 to plausible singing bounds.
        shifted_f0 = [
            round(min(2_000.0, max(40.0, f0 * ratio)), 2) if f0 > 0.0 else 0.0
            for f0 in frames.f0_hz
        ]

    return FrameTracks(
        hop_samples=frames.hop_samples,
        f0_hz=shifted_f0,
        pressure_cmh2o=list(frames.pressure_cmh2o) if frames.pressure_cmh2o is not None else None,
        tension=list(frames.tension) if frames.tension is not None else None,
        brightness=list(frames.brightness) if frames.brightness is not None else None,
        breathiness=list(frames.breathiness) if frames.breathiness is not None else None,
    )


def syllable_duration_weights(
    syllables: list[Syllable],
    *,
    is_phrase_final: bool = False,
) -> list[float]:
    """Compute positive phonological timing weights for syllables within one word slot."""
    if not syllables:
        return []

    weights: list[float] = []
    for syl in syllables:
        stress = syl.nucleus.stress
        ipa = syl.nucleus.ipa
        if stress == 1:
            weight = 1.35
        elif stress == 2:
            weight = 1.15
        elif ipa in ("ə", "ɐ", "ɚ"):
            weight = 0.70
        else:
            weight = 0.95

        if ipa in CHIMERA_DIPHTHONGS and ipa != "ɚ":
            weight += 0.20

        cluster_len = min(4, len(syl.onset) + len(syl.coda))
        weight += 0.08 * cluster_len
        weights.append(weight)

    if is_phrase_final:
        weights[-1] *= 1.25
    return weights


def _frame_hop_sec(analysis: VocalAnalysis) -> float:
    """Return frame hop duration in seconds matching FrameTracks indexing."""
    return analysis.frames.hop_samples / analysis.sample_rate


def sample_span_midi(
    analysis: VocalAnalysis,
    start_sec: float,
    end_sec: float,
    *,
    fallback_midi: float = DEFAULT_FALLBACK_MIDI,
) -> float:
    """Estimate a representative MIDI pitch anchor for [start_sec, end_sec]."""
    hop_sec = _frame_hop_sec(analysis)
    f0_track = analysis.frames.f0_hz

    if f0_track:
        lo = max(0, min(len(f0_track) - 1, int(math.floor(start_sec / hop_sec))))
        hi = max(lo + 1, min(len(f0_track), int(math.ceil(end_sec / hop_sec))))
        voiced = [hz for hz in f0_track[lo:hi] if math.isfinite(hz) and hz > 0.0]
        if voiced:
            midi = hz_to_midi(float(statistics.median(voiced)))
            return round(min(MAX_MIDI, max(MIN_MIDI, midi)), 3)

    # Fall back to overlapping segmented notes when a syllable falls inside an unvoiced gap.
    best_overlap = 0.0
    best_midi: float | None = None
    for note in analysis.notes:
        overlap = min(end_sec, note.end_sec) - max(start_sec, note.start_sec)
        if overlap > best_overlap:
            best_overlap = overlap
            best_midi = note.midi
    if best_midi is not None:
        return round(min(MAX_MIDI, max(MIN_MIDI, best_midi)), 3)

    if analysis.f0_median_hz is not None and analysis.f0_median_hz > 0.0:
        midi = hz_to_midi(analysis.f0_median_hz)
    else:
        midi = fallback_midi
    return round(min(MAX_MIDI, max(MIN_MIDI, midi)), 3)


def _gap_is_acoustically_silent(
    analysis: VocalAnalysis,
    gap_start_sec: float,
    gap_end_sec: float,
) -> bool:
    if gap_end_sec <= gap_start_sec:
        return False

    hop_sec = _frame_hop_sec(analysis)
    lo = max(0, int(math.ceil(gap_start_sec / hop_sec)))
    hi = int(math.floor(gap_end_sec / hop_sec))
    if hi <= lo:
        return False

    n_gap = hi - lo
    pressure = analysis.frames.pressure_cmh2o
    pressure_silent = False
    if pressure is not None and hi <= len(pressure):
        silent_count = sum(1 for p in pressure[lo:hi] if p <= SILENCE_PRESSURE_THRESHOLD)
        pressure_silent = (silent_count / n_gap) >= 0.75

    f0 = analysis.frames.f0_hz
    rms = analysis.rms_dbfs
    acoustic_silent = False
    if rms and hi <= len(rms):
        quiet_count = sum(
            1
            for i in range(lo, hi)
            if rms[i] <= SILENCE_RMS_DBFS_THRESHOLD
            and (f0 is None or i >= len(f0) or f0[i] <= 0.0)
        )
        acoustic_silent = (quiet_count / n_gap) >= 0.75

    return pressure_silent or acoustic_silent


def group_words_into_phrases(
    words: list[AlignedWord],
    analysis: VocalAnalysis,
    *,
    phrase_gap_sec: float = DEFAULT_PHRASE_GAP_SEC,
    line_break_gap_sec: float = DEFAULT_LINE_BREAK_GAP_SEC,
) -> list[list[AlignedWord]]:
    """Group aligned words into breath phrases by time gaps, line breaks, and silence dips."""
    if not words:
        return []

    phrases: list[list[AlignedWord]] = [[words[0]]]
    for curr in words[1:]:
        prev = phrases[-1][-1]
        gap = max(0.0, curr.start_sec - prev.end_sec)
        prev_is_spiky = (prev.end_sec - prev.start_sec) <= SPIKY_SHORT_WORD_MAX_SEC
        curr_is_spiky = (curr.end_sec - curr.start_sec) <= SPIKY_SHORT_WORD_MAX_SEC
        silent_gap = gap >= SILENCE_GAP_MIN_SEC and _gap_is_acoustically_silent(analysis, prev.end_sec, curr.start_sec)
        if (
            (prev_is_spiky or curr_is_spiky)
            and curr.line_index == prev.line_index
            and phrase_gap_sec >= SILENCE_GAP_MIN_SEC
        ):
            split = (
                gap > SHORT_WORD_MAX_BRIDGE_GAP_SEC
                or (silent_gap and gap >= SHORT_WORD_SILENCE_SPLIT_MIN_SEC)
                or (silent_gap and gap > phrase_gap_sec)
            )
        else:
            split = (
                gap > phrase_gap_sec
                or (curr.line_index != prev.line_index and gap >= line_break_gap_sec)
                or silent_gap
            )
        if split:
            phrases.append([curr])
        else:
            phrases[-1].append(curr)
    return phrases


def estimate_tempo(
    analysis: VocalAnalysis,
    alignment: LyricsAlignment,
) -> tuple[float | None, float | None]:
    """Estimate BPM and first-onset downbeat metadata from regular note/word IOIs."""
    if len(analysis.notes) >= 4:
        onsets = sorted(n.start_sec for n in analysis.notes)
    elif len(alignment.words) >= 4:
        onsets = sorted(w.start_sec for w in alignment.words)
    else:
        return None, None

    iois = [b - a for a, b in zip(onsets, onsets[1:]) if 0.15 <= (b - a) <= 2.0]
    # Four onsets yield three inter-onset intervals; require at least three valid IOIs.
    if len(iois) < 3:
        return None, None

    folded: list[float] = []
    for ioi in iois:
        bpm = 60.0 / ioi
        while bpm < 60.0:
            bpm *= 2.0
        while bpm > 180.0:
            bpm /= 2.0
        folded.append(bpm)

    best_cluster: list[float] = []
    for center in range(60, 181):
        cluster = [val for val in folded if abs(val - center) <= 2.0]
        if len(cluster) > len(best_cluster):
            best_cluster = cluster

    if (len(best_cluster) / len(iois)) < 0.35:
        return None, None

    return round(float(statistics.median(best_cluster)), 1), round(float(onsets[0]), 4)


def estimate_onset_duration_sec(syl: Syllable) -> float:
    """Estimate pre-vocalic onset consonant duration in seconds matching CHIMERA sung scaling."""
    total = 0.0
    for seg in syl.onset:
        if seg.dur is not None:
            total += seg.dur
        else:
            total += _CHIMERA_CONSONANT_DUR_SEC.get(seg.ipa, DEFAULT_CONSONANT_DUR_SEC) * SUNG_CONSONANT_SCALE
    return round(total, 4)


def _annotate_fast_stop_segments(segments: list[Segment], target_vot: float) -> list[Segment]:
    """Set compact VOT and short_ramp on aspirated stops unless preceded by /s/ or /ʃ/."""
    updated: list[Segment] = []
    for idx, seg in enumerate(segments):
        prev_ipa = segments[idx - 1].ipa if idx > 0 else ""
        if (
            seg.ipa in _ASPIRATED_STOP_IPAS
            and seg.aspirated is not False
            and seg.vot is None
            and prev_ipa not in ("s", "ʃ")
        ):
            updated.append(replace(seg, vot=target_vot, short_ramp=True))
        else:
            updated.append(seg)
    return updated


def configure_fast_consonant_vot(syl: Syllable, slot_dur_sec: float) -> None:
    """Populate Segment.vot and short_ramp=True on fast syllables so aspirated stops don't swallow vowels."""
    if syl.melisma is True or slot_dur_sec >= FAST_VOT_SLOT_THRESHOLD_SEC:
        return
    target_vot = round(
        min(MAX_FAST_VOT_SEC, max(MIN_FAST_VOT_SEC, FAST_VOT_SLOT_FRACTION * slot_dur_sec)),
        4,
    )
    if syl.onset:
        syl.onset = _annotate_fast_stop_segments(syl.onset, target_vot)
    if syl.coda:
        syl.coda = _annotate_fast_stop_segments(syl.coda, target_vot)


def protect_short_voiceless_coda(syl: Syllable, slot_dur_sec: float) -> None:
    """Cap voiceless coda consonant durations on short syllables so the vowel retains vocalized room."""
    if not syl.coda or slot_dur_sec >= SHORT_VOICELESS_CODA_SLOT_SEC:
        return
    if not any(seg.ipa in _VOICELESS_CODA_IPAS for seg in syl.coda):
        return

    base_durs = [
        seg.dur
        if seg.dur is not None
        else _CHIMERA_CONSONANT_DUR_SEC.get(seg.ipa, DEFAULT_CONSONANT_DUR_SEC) * SUNG_CONSONANT_SCALE
        for seg in syl.coda
    ]
    total_coda = sum(base_durs)
    budget = max(CHIMERA_MIN_CONSONANT_DUR_SEC * len(syl.coda), SHORT_VOICELESS_CODA_MAX_SHARE * slot_dur_sec)
    if total_coda <= budget or total_coda <= 0.0:
        return

    scale = budget / total_coda
    updated_coda: list[Segment] = []
    for seg, base_dur in zip(syl.coda, base_durs, strict=True):
        if seg.ipa in _VOICELESS_CODA_IPAS:
            scaled_dur = round(max(CHIMERA_MIN_CONSONANT_DUR_SEC, base_dur * scale), 4)
            updated_coda.append(replace(seg, dur=scaled_dur))
        else:
            updated_coda.append(seg)
    syl.coda = updated_coda


def compute_voice_lag_sec(syl: Syllable, slot_dur_sec: float) -> float | None:
    """Compute CHIMERA voice_lag for voiceless stops/affricates/fricatives so vowels hit the beat."""
    if syl.melisma is True or not syl.onset or slot_dur_sec <= MIN_SYLLABLE_FLOOR_SEC:
        return None
    last = syl.onset[-1]
    prev_ipa = syl.onset[-2].ipa if len(syl.onset) >= 2 else ""

    if last.ipa in _ASPIRATED_STOP_IPAS and last.aspirated is not False and prev_ipa not in ("s", "ʃ"):
        raw = VOICE_LAG_ASPIRATED_STOP_SEC
        if last.vot is not None:
            raw = min(raw, last.vot + 0.010)
        cap = 0.35 * slot_dur_sec
    elif last.ipa in _VOICELESS_AFFRICATE_IPAS:
        raw, cap = VOICE_LAG_AFFRICATE_SEC, 0.35 * slot_dur_sec
    elif last.ipa in _VOICELESS_FRICATIVE_IPAS:
        raw, cap = VOICE_LAG_VOICELESS_FRICATIVE_SEC, 0.30 * slot_dur_sec
    else:
        return None

    lag = round(min(raw, cap), 4)
    return lag if lag >= 0.005 else None


def extend_phrase_final_end_sec(
    analysis: VocalAnalysis,
    word_end_sec: float,
    *,
    max_end_sec: float,
) -> float:
    """Extend a phrase-final CTC word end into contiguous trailing voiced vocal frames."""
    if max_end_sec <= word_end_sec:
        return round(word_end_sec, 4)

    f0_track = analysis.frames.f0_hz
    if not f0_track:
        return round(word_end_sec, 4)

    hop_sec = _frame_hop_sec(analysis)
    soft_limit_sec = min(max_end_sec, word_end_sec + MAX_TAIL_EXTENSION_SEC)
    limit_sec = min(max_end_sec, word_end_sec + MAX_SUSTAINED_TAIL_EXTENSION_SEC)
    start_idx = max(0, int(math.floor(word_end_sec / hop_sec)))
    soft_end_idx = min(len(f0_track), int(math.floor(soft_limit_sec / hop_sec)))
    end_idx = min(len(f0_track), int(math.floor(limit_sec / hop_sec)))
    if end_idx <= start_idx:
        return round(word_end_sec, 4)

    pressure = analysis.frames.pressure_cmh2o
    rms = analysis.rms_dbfs
    last_active_idx: int | None = None
    unvoiced_run = 0

    for idx in range(start_idx, end_idx):
        energetic = math.isfinite(f0_track[idx]) and f0_track[idx] > 0.0
        if energetic and pressure is not None and idx < len(pressure):
            energetic = pressure[idx] > TAIL_PRESSURE_THRESHOLD_CMH2O
        if energetic and rms and idx < len(rms):
            energetic = rms[idx] > TAIL_RMS_FLOOR_DBFS

        if energetic:
            last_active_idx = idx
            unvoiced_run = 0
        else:
            # Beyond the 0.55 s soft cap, require contiguous voiced energy without bridging gaps.
            if idx >= soft_end_idx:
                break
            unvoiced_run += 1
            if unvoiced_run > TAIL_MAX_UNVOICED_BRIDGE_FRAMES:
                break

    if last_active_idx is None:
        return round(word_end_sec, 4)
    extended = min(limit_sec, (last_active_idx + 1) * hop_sec)
    return round(max(word_end_sec, extended), 4)


def _build_syllable_durations(
    slot_dur: float,
    weights: list[float],
) -> list[float]:
    """Split slot_dur across syllables proportionally while keeping physical vowel floors."""
    n = len(weights)
    if n == 1:
        return [round(max(MIN_SYLLABLE_FLOOR_SEC, slot_dur), 4)]

    # Use CHIMERA's 20 ms physical vowel floor when the slot fits; compress gracefully if tighter.
    if slot_dur >= n * MIN_SYLLABLE_FLOOR_SEC:
        min_floor = MIN_SYLLABLE_FLOOR_SEC
    else:
        min_floor = max(0.001, round(slot_dur / n, 4))
    effective_slot = max(slot_dur, n * min_floor)
    total_w = sum(weights)
    durs: list[float] = []
    for w in weights[:-1]:
        d = round(effective_slot * (w / total_w), 4)
        durs.append(max(min_floor, d))

    residual = round(effective_slot - sum(durs), 4)
    if residual >= min_floor:
        durs.append(residual)
    else:
        # Shrink the longest earlier syllable slightly to keep the total slot exact.
        deficit = round(min_floor - residual, 4)
        max_idx = max(range(len(durs)), key=lambda idx: durs[idx])
        if durs[max_idx] - deficit >= min_floor:
            durs[max_idx] = round(durs[max_idx] - deficit, 4)
        durs.append(min_floor)
    return durs


def split_melisma_notes(
    syl: Syllable,
    start_sec: float,
    dur_sec: float,
    analysis: VocalAnalysis,
    *,
    semitones: float,
    allow_melisma: bool,
) -> list[SungNote]:
    """Split a sustained open syllable across distinct DetectedNote pitches when present."""
    base_midi = sample_span_midi(analysis, start_sec, start_sec + dur_sec)
    base_shifted = round(min(MAX_MIDI, max(MIN_MIDI, base_midi + semitones)), 3)

    if not allow_melisma or dur_sec < MELISMA_MIN_SYLLABLE_SEC or not analysis.notes:
        return [SungNote(midi=base_shifted, beats=round(dur_sec, 4), syl=syl)]

    end_sec = start_sec + dur_sec
    clipped: list[tuple[float, float, float]] = []
    for note in sorted(analysis.notes, key=lambda n: n.start_sec):
        ov_start = max(start_sec, note.start_sec)
        ov_end = min(end_sec, note.end_sec)
        if clipped and ov_start < clipped[-1][1]:
            ov_start = clipped[-1][1]
        if (ov_end - ov_start) >= MELISMA_MIN_NOTE_SEC:
            clipped.append((ov_start, ov_end, note.midi))

    if len(clipped) < 2:
        return [SungNote(midi=base_shifted, beats=round(dur_sec, 4), syl=syl)]

    merged: list[tuple[float, float, float]] = [clipped[0]]
    for seg_start, seg_end, seg_midi in clipped[1:]:
        prev_start, prev_end, prev_midi = merged[-1]
        if abs(seg_midi - prev_midi) < MELISMA_MIN_SEMITONE_STEP:
            prev_w = prev_end - prev_start
            cur_w = seg_end - seg_start
            avg_midi = ((prev_midi * prev_w) + (seg_midi * cur_w)) / max(1e-6, prev_w + cur_w)
            merged[-1] = (prev_start, seg_end, avg_midi)
        else:
            merged.append((seg_start, seg_end, seg_midi))

    if len(merged) < 2:
        return [SungNote(midi=base_shifted, beats=round(dur_sec, 4), syl=syl)]

    # Partition [start_sec, end_sec] seamlessly across merged pitches with exact duration sum.
    boundaries: list[float] = [start_sec]
    for idx in range(len(merged) - 1):
        mid = 0.5 * (merged[idx][1] + merged[idx + 1][0])
        boundaries.append(mid)
    boundaries.append(end_sec)

    span_durs: list[float] = []
    for idx in range(len(merged) - 1):
        span_durs.append(max(MIN_SYLLABLE_FLOOR_SEC, round(boundaries[idx + 1] - boundaries[idx], 4)))
    residual = round(dur_sec - sum(span_durs), 4)
    if residual < MIN_SYLLABLE_FLOOR_SEC:
        return [SungNote(midi=base_shifted, beats=round(dur_sec, 4), syl=syl)]
    span_durs.append(residual)

    orig_word_end = syl.word_end
    orig_coda = list(syl.coda)
    notes_out: list[SungNote] = []
    for idx, ((_a, _b, midi), span_dur) in enumerate(zip(merged, span_durs, strict=True)):
        shifted_midi = round(min(MAX_MIDI, max(MIN_MIDI, midi + semitones)), 3)
        is_first = idx == 0
        is_last = idx == len(merged) - 1
        # CHIMERA `plan_song` reads `melisma` note's own `nucleus.ipa`, and `last_of_chain`
        # resolves coda/closing/nasal_lead from the parent (`melisma=None`) syllable.
        mel_syl = Syllable(
            text=syl.text if is_first else "~",
            onset=list(syl.onset) if is_first else [],
            nucleus=replace(syl.nucleus),
            coda=orig_coda if is_first else [],
            melisma=None if is_first else True,
            word_end=orig_word_end if is_last else False,
            phrase_end=False,
            nasal_lead=syl.nasal_lead if is_first else None,
            closing=syl.closing if is_first else None,
            voice_lag=syl.voice_lag if is_first else None,
            onset_share=syl.onset_share if is_first else None,
        )
        notes_out.append(SungNote(midi=shifted_midi, beats=span_dur, syl=mel_syl))
    return notes_out


def detect_unaligned_melodic_spans(
    analysis: VocalAnalysis,
    occupied_intervals: Sequence[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Detect sustained high-confidence voiced melodic spans outside occupied_intervals."""
    f0_track = analysis.frames.f0_hz
    if not f0_track:
        return []

    n = len(f0_track)
    hop_sec = _frame_hop_sec(analysis)
    f0 = np.asarray(f0_track, dtype=np.float64)
    voiced = np.isfinite(f0) & (f0 > 0.0)
    active = voiced.copy()

    conf_arr: np.ndarray | None = None
    if len(analysis.voicing_confidence) == n:
        conf_arr = np.asarray(analysis.voicing_confidence, dtype=np.float64)
        active &= conf_arr >= VOCALIZATION_MIN_CONFIDENCE
    if len(analysis.rms_dbfs) == n:
        rms_arr = np.asarray(analysis.rms_dbfs, dtype=np.float64)
        active &= rms_arr >= VOCALIZATION_MIN_RMS_DBFS
    if analysis.frames.pressure_cmh2o is not None and len(analysis.frames.pressure_cmh2o) == n:
        pres_arr = np.asarray(analysis.frames.pressure_cmh2o, dtype=np.float64)
        active &= pres_arr >= VOCALIZATION_MIN_PRESSURE_CMH2O

    for start_sec, end_sec in occupied_intervals:
        lo = max(0, int(math.floor(max(0.0, start_sec - VOCALIZATION_BOUNDARY_CLEARANCE_SEC) / hop_sec)))
        hi = min(n, int(math.ceil((end_sec + VOCALIZATION_BOUNDARY_CLEARANCE_SEC) / hop_sec)))
        if hi > lo:
            active[lo:hi] = False

    if not np.any(active):
        return []

    # Bridge brief <= 50 ms frame dropouts so dip segmentation handles intra-phrase pulses.
    bridge_frames = max(0, int(round(VOCALIZATION_MAX_BRIDGE_GAP_SEC / hop_sec)))
    if bridge_frames > 0:
        true_idx = np.flatnonzero(active)
        for a, b in zip(true_idx[:-1], true_idx[1:]):
            if 1 < (b - a) <= bridge_frames + 1:
                active[a + 1 : b] = True
        for start_sec, end_sec in occupied_intervals:
            lo = max(0, int(math.floor(max(0.0, start_sec - VOCALIZATION_BOUNDARY_CLEARANCE_SEC) / hop_sec)))
            hi = min(n, int(math.ceil((end_sec + VOCALIZATION_BOUNDARY_CLEARANCE_SEC) / hop_sec)))
            if hi > lo:
                active[lo:hi] = False

    padded = np.concatenate(([False], active, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.flatnonzero(diff == 1)
    ends = np.flatnonzero(diff == -1)

    spans: list[tuple[float, float]] = []
    for s_i, e_i in zip(starts, ends):
        s_sec = round(float(s_i) * hop_sec, 4)
        e_sec = round(min(analysis.duration_sec, float(e_i) * hop_sec), 4)
        if (e_sec - s_sec) < VOCALIZATION_MIN_SPAN_SEC:
            continue
        voiced_frac = float(np.mean(voiced[s_i:e_i]))
        if voiced_frac < VOCALIZATION_MIN_VOICED_FRAC:
            continue
        if conf_arr is not None and float(np.median(conf_arr[s_i:e_i])) < VOCALIZATION_MIN_CONFIDENCE:
            continue
        spans.append((s_sec, e_sec))
    return spans


def segment_vocalization_dips(
    analysis: VocalAnalysis,
    start_sec: float,
    end_sec: float,
) -> list[tuple[float, float, str | None]]:
    """Segment a melodic span at interior energy dips, tagging glottal stop 'ʔ' or breathy 'ɦ'."""
    if end_sec <= start_sec:
        return []
    f0_track = analysis.frames.f0_hz
    if not f0_track:
        return [(round(start_sec, 4), round(end_sec, 4), None)]

    n = len(f0_track)
    hop_sec = _frame_hop_sec(analysis)
    lo = max(0, int(round(start_sec / hop_sec)))
    hi = min(n, int(round(end_sec / hop_sec)))
    if (hi - lo) < 5:
        return [(round(start_sec, 4), round(end_sec, 4), None)]

    if len(analysis.rms_dbfs) == n:
        contour = np.asarray(analysis.rms_dbfs[lo:hi], dtype=np.float64)
        prominence = VOCALIZATION_DIP_PROMINENCE_DB
        stop_drop = VOCALIZATION_GLOTTAL_STOP_DROP_DB
    elif analysis.frames.pressure_cmh2o is not None and len(analysis.frames.pressure_cmh2o) == n:
        contour = np.asarray(analysis.frames.pressure_cmh2o[lo:hi], dtype=np.float64)
        prominence = VOCALIZATION_PRESSURE_DIP_CMH2O
        stop_drop = VOCALIZATION_GLOTTAL_STOP_PRESSURE_DROP_CMH2O
    else:
        return [(round(start_sec, 4), round(end_sec, 4), None)]

    smoothed = np.convolve(np.pad(contour, 1, mode="edge"), np.ones(3) / 3.0, mode="valid")
    half_win = max(3, int(round(VOCALIZATION_DIP_WINDOW_SEC / hop_sec)))
    conf_track = analysis.voicing_confidence if len(analysis.voicing_confidence) == n else None

    candidates: list[tuple[float, float, str]] = []
    for k in range(1, len(smoothed) - 1):
        if smoothed[k] <= smoothed[k - 1] and smoothed[k] <= smoothed[k + 1]:
            left_peak = float(np.max(smoothed[max(0, k - half_win) : k]))
            right_peak = float(np.max(smoothed[k + 1 : min(len(smoothed), k + half_win + 1)]))
            drop = min(left_peak, right_peak) - float(smoothed[k])
            t_cut = round(start_sec + k * hop_sec, 4)
            if (
                drop >= prominence
                and (t_cut - start_sec) >= VOCALIZATION_MIN_SUBSPAN_SEC
                and (end_sec - t_cut) >= VOCALIZATION_MIN_SUBSPAN_SEC
            ):
                abs_idx = lo + k
                dip_conf = conf_track[abs_idx] if conf_track is not None else 1.0
                dip_unvoiced = not math.isfinite(f0_track[abs_idx]) or f0_track[abs_idx] <= 0.0
                onset_ipa = (
                    "ʔ"
                    if (drop >= stop_drop or dip_conf < VOCALIZATION_GLOTTAL_STOP_CONF_MAX or dip_unvoiced)
                    else "ɦ"
                )
                candidates.append((drop, t_cut, onset_ipa))

    # Accept deepest dips first so shallow adjacent ripples cannot shadow a true glottal boundary.
    accepted: list[tuple[float, str]] = []
    for _drop, t_cut, onset_ipa in sorted(candidates, key=lambda item: (-item[0], item[1])):
        if all(abs(t_cut - prev_t) >= VOCALIZATION_DIP_MIN_SEP_SEC for prev_t, _ in accepted):
            accepted.append((t_cut, onset_ipa))
    accepted.sort(key=lambda item: item[0])

    bounds = [round(start_sec, 4), *(t_cut for t_cut, _ in accepted), round(end_sec, 4)]
    onsets: list[str | None] = [None, *(ipa for _, ipa in accepted)]
    return [
        (a, b, onset_ipa)
        for a, b, onset_ipa in zip(bounds[:-1], bounds[1:], onsets, strict=True)
        if (b - a) >= MIN_SYLLABLE_FLOOR_SEC
    ]


def _load_optional_vocals_mono(
    analysis: VocalAnalysis,
    vocals_path: str | Path | None,
) -> tuple[np.ndarray, int] | None:
    """Load vocal WAV audio when available on disk; return None for synthetic-only analyses."""
    candidates: list[Path] = []
    if vocals_path is not None:
        candidates.append(Path(vocals_path))
    if analysis.source_path:
        candidates.append(Path(analysis.source_path))

    for cand in candidates:
        try:
            resolved = _validate_input_file(cand)
        except IngestError:
            continue
        try:
            return read_wav_mono(resolved, error_cls=AnalysisError)
        except (AnalysisError, OSError):
            continue
    return None


def plan_unaligned_vocalization_phrases(
    analysis: VocalAnalysis,
    occupied_intervals: Sequence[tuple[float, float]],
    *,
    semitones: float = 0.0,
    vocals_path: str | Path | None = None,
) -> tuple[list[Phrase], int]:
    """Build melodic CHIMERA phrases for unaligned wordless vocal hooks via LPC F1/F2 vowels."""
    spans = detect_unaligned_melodic_spans(analysis, occupied_intervals)
    if not spans:
        return [], 0

    vocals_audio = _load_optional_vocals_mono(analysis, vocals_path)
    phrases: list[Phrase] = []
    added_syllables = 0

    for span_start, span_end in spans:
        sub_spans = segment_vocalization_dips(analysis, span_start, span_end)
        if not sub_spans:
            continue
        phrase_t0 = round(sub_spans[0][0], 4)
        cursor = phrase_t0
        notes: list[SungNote] = []

        for idx, (sub_start, sub_end, onset_ipa) in enumerate(sub_spans):
            sub_dur = round(max(MIN_SYLLABLE_FLOOR_SEC, sub_end - cursor), 4)
            if cursor + sub_dur > span_end + 1e-4:
                sub_dur = round(max(MIN_SYLLABLE_FLOOR_SEC, span_end - cursor), 4)
            if vocals_audio is not None:
                mono, sr = vocals_audio
                f1_hz, f2_hz = estimate_span_formants_f1_f2(mono, sr, sub_start, sub_end)
                vowel_ipa = map_formants_to_monophthong(
                    f1_hz,
                    f2_hz,
                    body=analysis.suggested_body,
                    default_ipa=DEFAULT_VOCALIZATION_VOWEL_IPA,
                )
            else:
                vowel_ipa = DEFAULT_VOCALIZATION_VOWEL_IPA

            if onset_ipa == "ʔ":
                onset = [Segment(ipa="ʔ", dur=VOCALIZATION_GLOTTAL_STOP_DUR_SEC)]
            elif onset_ipa == "ɦ":
                onset = [Segment(ipa="ɦ", dur=VOCALIZATION_GLOTTAL_FRICATIVE_DUR_SEC)]
            else:
                onset = []

            syl = Syllable(
                text="~",
                onset=onset,
                nucleus=Segment(ipa=vowel_ipa, stress=1 if idx == 0 else 0),
                coda=[],
                word_end=idx == len(sub_spans) - 1,
                phrase_end=False,
                onset_share=DEFAULT_ONSET_SHARE if (notes and onset) else None,
            )
            emitted = split_melisma_notes(
                syl,
                cursor,
                sub_dur,
                analysis,
                semitones=semitones,
                allow_melisma=True,
            )
            notes.extend(emitted)
            cursor = round(cursor + sum(n.beats for n in emitted), 4)
            added_syllables += len(emitted)

        if notes:
            notes[-1].syl.phrase_end = True
            phrases.append(Phrase(t0_sec=phrase_t0, vibrato_cents=0.0, notes=notes))

    return phrases, added_syllables


def build_song_ir(
    analysis: VocalAnalysis,
    alignment: LyricsAlignment,
    *,
    config: PlanConfig | None = None,
    models_dir: str | Path | None = None,
    dict_path: str | Path | None = None,
    vocals_path: str | Path | None = None,
) -> PlanResult:
    """Combine VocalAnalysis, LyricsAlignment, and EN/DE G2P into a validated SongIR v1."""
    t0 = time.monotonic()
    cfg = config or PlanConfig()
    cfg.validate()
    analysis.validate()
    alignment.validate()

    if abs(analysis.duration_sec - alignment.duration_sec) > MAX_DURATION_MISMATCH_SEC:
        raise PlanError(
            f"duration mismatch between analysis ({analysis.duration_sec:.2f}s) "
            f"and alignment ({alignment.duration_sec:.2f}s)"
        )

    lang = (cfg.language or alignment.language).strip().lower()
    if lang not in SUPPORTED_G2P_LANGUAGES:
        supported = ", ".join(sorted(SUPPORTED_G2P_LANGUAGES))
        raise PlanError(f"unsupported language {lang!r}; expected one of: {supported}")

    if lang == "de":
        g2p: GermanG2P | EnglishG2P = GermanG2P()
        used_lexicon = False
    else:
        if dict_path is not None:
            g2p = EnglishG2P(load_cmudict(dict_path))
        else:
            g2p = EnglishG2P.from_models_dir(models_dir=models_dir, require_dict=cfg.require_dict)
        used_lexicon = g2p.has_lexicon

    clamped_words: list[AlignedWord] = []
    clamped_syllables: list[list[Syllable]] = []
    for word in alignment.words:
        if word.start_sec >= analysis.duration_sec:
            continue
        syls = g2p.word_to_syllables(word.text)
        if not syls:
            continue
        start_c = max(0.0, word.start_sec)
        end_c = min(analysis.duration_sec, max(start_c, word.end_sec))
        clamped = AlignedWord(
            text=word.text,
            normalized=word.normalized,
            start_sec=start_c,
            end_sec=end_c,
            confidence=word.confidence,
            line_index=word.line_index,
        )
        clamped_words.append(clamped)
        clamped_syllables.append(syls)

    phrase_groups = group_words_into_phrases(
        clamped_words,
        analysis,
        phrase_gap_sec=cfg.phrase_gap_sec,
        line_break_gap_sec=cfg.line_break_gap_sec,
    )
    grouped_word_syllables: list[list[tuple[AlignedWord, list[Syllable]]]] = []
    word_offset = 0
    for group in phrase_groups:
        n_group = len(group)
        grouped_word_syllables.append(
            list(zip(group, clamped_syllables[word_offset : word_offset + n_group], strict=True))
        )
        word_offset += n_group

    phrases: list[Phrase] = []
    word_spans: list[WordSpan] = []
    total_syllables = 0
    prev_phrase_end = 0.0

    for g_idx, word_syllables in enumerate(grouped_word_syllables):
        if not word_syllables:
            continue

        # Lock t0_sec directly to aligned word.start_sec (CTC already lands ~20 ms late;
        # `voice_lag` on voiceless onsets compensates VOT without introducing global lag).
        t0_sec = round(max(prev_phrase_end, word_syllables[0][0].start_sec), 4)
        if t0_sec >= analysis.duration_sec:
            continue
        cursor = t0_sec
        notes: list[SungNote] = []

        if g_idx + 1 < len(grouped_word_syllables):
            next_first_word, next_first_syls = grouped_word_syllables[g_idx + 1][0]
            next_first_syl = next_first_syls[0]
            next_acoustic_start = next_first_word.start_sec
            tail_clearance = max(
                PHRASE_TAIL_CLEARANCE_SEC,
                estimate_onset_duration_sec(next_first_syl) + 0.04,
            )
        else:
            next_acoustic_start = analysis.duration_sec
            tail_clearance = 0.0

        phrase_word_ends: list[float] = []
        for w_idx, (word, syls) in enumerate(word_syllables):
            is_last_word = w_idx == len(word_syllables) - 1
            word_core_end = min(analysis.duration_sec, word.end_sec)
            if not is_last_word:
                next_start = word_syllables[w_idx + 1][0].start_sec
                total_slot_dur = next_start - cursor
                if total_slot_dur < MIN_WORD_SLOT_SEC:
                    total_slot_dur = max(MIN_WORD_SLOT_SEC, word_core_end - cursor)
                core_dur = min(total_slot_dur, max(MIN_WORD_SLOT_SEC, word_core_end - cursor))
                phrase_word_ends.append(word.end_sec)
            else:
                max_tail_end = (
                    analysis.duration_sec
                    if g_idx == len(phrase_groups) - 1
                    else max(word_core_end, next_acoustic_start - tail_clearance)
                )
                extended_end = extend_phrase_final_end_sec(
                    analysis,
                    word_core_end,
                    max_end_sec=max_tail_end,
                )
                core_dur = max(MIN_WORD_SLOT_SEC, word_core_end - cursor)
                total_slot_dur = max(core_dur, extended_end - cursor)
                has_voiceless_coda = any(seg.ipa in _VOICELESS_CODA_IPAS for seg in syls[-1].coda)
                min_final_dur = (
                    SHORT_VOICELESS_CODA_MIN_PHRASE_FINAL_SEC
                    if has_voiceless_coda
                    else SHORT_OPEN_MIN_PHRASE_FINAL_SEC
                )
                if total_slot_dur < min_final_dur and max_tail_end > cursor:
                    total_slot_dur = round(min(min_final_dur, max(total_slot_dur, max_tail_end - cursor)), 4)
                phrase_word_ends.append(max(word.end_sec, extended_end, round(cursor + total_slot_dur, 4)))

            # Allocate multi-syllable durations inside the aligned word core before appending any trailing gap.
            weights = syllable_duration_weights(syls, is_phrase_final=is_last_word)
            durs = _build_syllable_durations(core_dur, weights)
            trailing_ext = round(max(0.0, total_slot_dur - sum(durs)), 4)
            if trailing_ext > 0.0:
                durs[-1] = round(durs[-1] + trailing_ext, 4)

            is_voc = is_vocalization_word(word.text, language=lang)
            for s_idx, (syl, dur) in enumerate(zip(syls, durs, strict=True)):
                syl_start = cursor
                syl.word_end = s_idx == len(syls) - 1
                syl.phrase_end = False
                configure_fast_consonant_vot(syl, dur)
                protect_short_voiceless_coda(syl, dur)
                syl.voice_lag = compute_voice_lag_sec(syl, dur)

                if notes and (syl.onset or notes[-1].syl.coda):
                    syl.onset_share = (
                        FAST_NOTE_ONSET_SHARE
                        if notes[-1].beats < FAST_NOTE_THRESHOLD_SEC
                        else DEFAULT_ONSET_SHARE
                    )
                else:
                    syl.onset_share = None

                allow_melisma = is_voc or (syl.nucleus.ipa in CHIMERA_NUCLEI)
                emitted_notes = split_melisma_notes(
                    syl,
                    syl_start,
                    dur,
                    analysis,
                    semitones=cfg.semitones,
                    allow_melisma=allow_melisma,
                )
                notes.extend(emitted_notes)
                cursor = round(cursor + sum(n.beats for n in emitted_notes), 4)
                total_syllables += len(emitted_notes)

        if notes:
            notes[-1].syl.phrase_end = True
            phrases.append(Phrase(t0_sec=t0_sec, vibrato_cents=0.0, notes=notes))
            prev_phrase_end = cursor
            for (word, _), span_end_sec in zip(word_syllables, phrase_word_ends, strict=True):
                word_spans.append(
                    WordSpan(
                        text=word.text,
                        start_sec=round(word.start_sec, 4),
                        end_sec=round(span_end_sec, 4),
                    )
                )

    if cfg.fill_vocalizations:
        occupied = [
            (p.t0_sec, round(p.t0_sec + sum(n.beats for n in p.notes), 4))
            for p in phrases
        ]
        voc_phrases, voc_syllables = plan_unaligned_vocalization_phrases(
            analysis,
            occupied,
            semitones=cfg.semitones,
            vocals_path=vocals_path,
        )
        if voc_phrases:
            phrases.extend(voc_phrases)
            phrases.sort(key=lambda p: p.t0_sec)
            total_syllables += voc_syllables

    est_bpm, est_downbeat = estimate_tempo(analysis, alignment)
    bpm = cfg.bpm if cfg.bpm is not None else est_bpm
    downbeat_sec = cfg.downbeat_sec if cfg.downbeat_sec is not None else est_downbeat

    frames = shift_frame_tracks(analysis.frames, cfg.semitones)
    suggested_body = analysis.suggested_body
    if cfg.voice_preset == "auto" and abs(cfg.semitones) > 1e-9:
        pitch_ratio = 2.0 ** (cfg.semitones / 12.0)
        formant_ratio = 2.0 ** (cfg.semitones * FORMANT_SEMITONE_SCALE_EXP)
        shifted_median = (
            analysis.f0_median_hz * pitch_ratio
            if analysis.f0_median_hz is not None and analysis.f0_median_hz > 0.0
            else None
        )
        shifted_f3 = (
            analysis.formant_f3_hz * formant_ratio
            if analysis.formant_f3_hz is not None and analysis.formant_f3_hz > 0.0
            else None
        )
        shifted_f4 = (
            analysis.formant_f4_hz * formant_ratio
            if analysis.formant_f4_hz is not None and analysis.formant_f4_hz > 0.0
            else None
        )
        suggested_body = estimate_body_mix(
            shifted_median,
            f0_hz=frames.f0_hz,
            f3_hz=shifted_f3,
            f4_hz=shifted_f4,
        )

    body = resolve_voice_body(
        suggested_body,
        preset=cfg.voice_preset,
        female=cfg.female,
        child=cfg.child,
    )
    voice = VoiceConfig(
        body=body,
        epilarynx=cfg.epilarynx,
        vibrato_rate=analysis.vibrato_rate_hz or 6.0,
    )

    ir = SongIR(
        duration_sec=analysis.duration_sec,
        sample_rate=analysis.sample_rate,
        language=lang,
        bpm=bpm,
        downbeat_sec=downbeat_sec,
        voice=voice,
        phrases=phrases,
        words=word_spans,
        frames=frames,
    )
    ir.validate()

    return PlanResult(
        song_ir=ir,
        word_count=len(word_spans),
        syllable_count=total_syllables,
        phrase_count=len(phrases),
        used_lexicon=used_lexicon,
        elapsed_sec=time.monotonic() - t0,
    )


def _load_bounded_analysis(path: str | Path) -> VocalAnalysis:
    try:
        resolved = _validate_input_file(path)
    except IngestError as exc:
        raise PlanError(str(exc)) from exc
    size = resolved.stat().st_size
    if size > MAX_ANALYSIS_JSON_BYTES:
        raise PlanError(f"analysis JSON exceeds {MAX_ANALYSIS_JSON_BYTES} bytes: {resolved}")
    try:
        return load_vocal_analysis(resolved)
    except (OSError, json.JSONDecodeError, ValueError, KeyError) as exc:
        raise PlanError(f"failed to load vocal analysis {resolved}: {exc}") from exc


def _load_bounded_alignment(path: str | Path) -> LyricsAlignment:
    try:
        resolved = _validate_input_file(path)
    except IngestError as exc:
        raise PlanError(str(exc)) from exc
    size = resolved.stat().st_size
    if size > MAX_ALIGNMENT_JSON_BYTES:
        raise PlanError(f"alignment JSON exceeds {MAX_ALIGNMENT_JSON_BYTES} bytes: {resolved}")
    try:
        return load_alignment(resolved)
    except (OSError, json.JSONDecodeError, ValueError, KeyError) as exc:
        raise PlanError(f"failed to load lyrics alignment {resolved}: {exc}") from exc


def plan_song_ir_files(
    analysis_path: str | Path,
    alignment_path: str | Path,
    work_dir: str | Path | None = None,
    *,
    output_path: str | Path | None = None,
    config: PlanConfig | None = None,
    models_dir: str | Path | None = None,
    dict_path: str | Path | None = None,
    vocals_path: str | Path | None = None,
) -> PlanResult:
    """Load vocal_analysis.json + alignment.json, build SongIR v1, and optionally save it."""
    analysis = _load_bounded_analysis(analysis_path)
    alignment = _load_bounded_alignment(alignment_path)
    resolved_vocals: str | Path | None = vocals_path
    if resolved_vocals is None:
        search_dirs = [Path(work_dir)] if work_dir is not None else []
        search_dirs.append(Path(analysis_path).parent)
        for base_dir in search_dirs:
            cand = base_dir / "vocals.wav"
            if cand.is_file():
                resolved_vocals = cand
                break
    result = build_song_ir(
        analysis,
        alignment,
        config=config,
        models_dir=models_dir,
        dict_path=dict_path,
        vocals_path=resolved_vocals,
    )

    dest: Path | None = None
    if output_path is not None:
        dest = Path(output_path)
    elif work_dir is not None:
        dest = Path(work_dir) / "song_ir.json"

    if dest is not None:
        result.song_ir_path = save_song_ir(result.song_ir, dest)
    return result
