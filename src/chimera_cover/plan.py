"""SongIR timeline planner combining vocal analysis, lyrics alignment, and G2P."""

from __future__ import annotations

import json
import math
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

from chimera_cover.align import AlignedWord, LyricsAlignment, load_alignment
from chimera_cover.analyze import VocalAnalysis, hz_to_midi, load_vocal_analysis
from chimera_cover.g2p_de import GermanG2P
from chimera_cover.g2p_en import EnglishG2P, load_cmudict
from chimera_cover.ingest import IngestError, _validate_input_file
from chimera_cover.ir import (
    BodyMix,
    FrameTracks,
    Phrase,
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
from chimera_cover.phonetics import CHIMERA_DIPHTHONGS, SUPPORTED_G2P_LANGUAGES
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
MAX_DURATION_MISMATCH_SEC = 2.0
MAX_SEMITONES_SHIFT = 24.0
MIN_MIDI = 24.0
MAX_MIDI = 108.0
DEFAULT_FALLBACK_MIDI = 60.0
MAX_ANALYSIS_JSON_BYTES = 64 * 1024 * 1024
MAX_ALIGNMENT_JSON_BYTES = 16 * 1024 * 1024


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
        split = (
            gap > phrase_gap_sec
            or (curr.line_index != prev.line_index and gap >= line_break_gap_sec)
            or (gap >= SILENCE_GAP_MIN_SEC and _gap_is_acoustically_silent(analysis, prev.end_sec, curr.start_sec))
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


def _build_syllable_durations(
    slot_dur: float,
    weights: list[float],
) -> list[float]:
    """Split slot_dur across syllables proportionally while keeping exact slot sum."""
    n = len(weights)
    if n == 1:
        return [round(max(0.001, slot_dur), 4)]

    # Reserve at least 0.001 s per syllable so SungNote.beats always stays > 0.
    min_floor = 0.001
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


def build_song_ir(
    analysis: VocalAnalysis,
    alignment: LyricsAlignment,
    *,
    config: PlanConfig | None = None,
    models_dir: str | Path | None = None,
    dict_path: str | Path | None = None,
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
    syllables_by_word_id: dict[int, list[Syllable]] = {}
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
        syllables_by_word_id[id(clamped)] = syls

    phrase_groups = group_words_into_phrases(
        clamped_words,
        analysis,
        phrase_gap_sec=cfg.phrase_gap_sec,
        line_break_gap_sec=cfg.line_break_gap_sec,
    )

    phrases: list[Phrase] = []
    word_spans: list[WordSpan] = []
    total_syllables = 0
    prev_phrase_end = 0.0

    for group in phrase_groups:
        word_syllables = [(word, syllables_by_word_id[id(word)]) for word in group]
        if not word_syllables:
            continue

        # Lock phrase start to aligned start_sec while preventing overlap with the prior phrase.
        t0_sec = round(max(prev_phrase_end, word_syllables[0][0].start_sec), 4)
        if t0_sec >= analysis.duration_sec:
            continue
        cursor = t0_sec
        notes: list[SungNote] = []

        for w_idx, (word, syls) in enumerate(word_syllables):
            is_last_word = w_idx == len(word_syllables) - 1
            target_end = min(analysis.duration_sec, word.end_sec)
            if not is_last_word:
                next_start = word_syllables[w_idx + 1][0].start_sec
                slot_dur = next_start - cursor
                if slot_dur < MIN_WORD_SLOT_SEC:
                    slot_dur = max(MIN_WORD_SLOT_SEC, target_end - cursor)
            else:
                slot_dur = max(MIN_WORD_SLOT_SEC, target_end - cursor)

            weights = syllable_duration_weights(syls, is_phrase_final=is_last_word)
            durs = _build_syllable_durations(slot_dur, weights)

            for s_idx, (syl, dur) in enumerate(zip(syls, durs, strict=True)):
                syl_start = cursor
                syl_end = cursor + dur
                midi = sample_span_midi(analysis, syl_start, syl_end)
                shifted_midi = round(min(MAX_MIDI, max(MIN_MIDI, midi + cfg.semitones)), 3)

                syl.word_end = s_idx == len(syls) - 1
                syl.phrase_end = False
                notes.append(SungNote(midi=shifted_midi, beats=dur, syl=syl))
                cursor += dur
                total_syllables += 1

        if notes:
            notes[-1].syl.phrase_end = True
            phrases.append(Phrase(t0_sec=t0_sec, vibrato_cents=0.0, notes=notes))
            prev_phrase_end = cursor
            for word, _ in word_syllables:
                word_spans.append(
                    WordSpan(text=word.text, start_sec=round(word.start_sec, 4), end_sec=round(word.end_sec, 4))
                )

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
) -> PlanResult:
    """Load vocal_analysis.json + alignment.json, build SongIR v1, and optionally save it."""
    analysis = _load_bounded_analysis(analysis_path)
    alignment = _load_bounded_alignment(alignment_path)
    result = build_song_ir(
        analysis,
        alignment,
        config=config,
        models_dir=models_dir,
        dict_path=dict_path,
    )

    dest: Path | None = None
    if output_path is not None:
        dest = Path(output_path)
    elif work_dir is not None:
        dest = Path(work_dir) / "song_ir.json"

    if dest is not None:
        result.song_ir_path = save_song_ir(result.song_ir, dest)
    return result
