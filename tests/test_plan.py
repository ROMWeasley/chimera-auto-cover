"""Tests for SongIR timeline planning, phrase grouping, pitch shifting, and CLI rendering."""

from __future__ import annotations

import math
import struct
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from chimera_cover.align import AlignedWord, LyricsAlignment, save_alignment
from chimera_cover.analyze import DetectedNote, VocalAnalysis, hz_to_midi, save_vocal_analysis
from chimera_cover.cli import main as cli_main
from chimera_cover.ir import BodyMix, FrameTracks, Segment, Syllable, load_song_ir
from chimera_cover.phonetics import validate_chimera_syllable
from chimera_cover.plan import (
    PHRASE_TAIL_CLEARANCE_SEC,
    PlanConfig,
    PlanError,
    build_song_ir,
    compute_voice_lag_sec,
    configure_fast_consonant_vot,
    estimate_onset_duration_sec,
    extend_phrase_final_end_sec,
    group_words_into_phrases,
    protect_short_voiceless_coda,
    resolve_voice_body,
    sample_span_midi,
    shift_frame_tracks,
    syllable_duration_weights,
)


def _synthetic_analysis(
    *,
    duration_sec: float = 3.0,
    f0_hz: list[float] | None = None,
    pressure_cmh2o: list[float] | None = None,
    rms_dbfs: list[float] | None = None,
    notes: list[DetectedNote] | None = None,
    suggested_body: BodyMix | None = None,
) -> VocalAnalysis:
    n_frames = round(duration_sec * 100)
    if f0_hz is None:
        f0_hz = [
            261.63 * (2.0 ** ((14.0 * math.sin(2.0 * math.pi * 5.5 * (i * 0.01))) / 1200.0))
            for i in range(n_frames)
        ]
    if pressure_cmh2o is None:
        pressure_cmh2o = [9.2] * n_frames

    analysis = VocalAnalysis(
        source_path="synthetic_vocals.wav",
        duration_sec=duration_sec,
        sample_rate=48_000,
        hop_samples=480,
        voiced_ratio=0.85,
        f0_min_hz=240.0,
        f0_max_hz=350.0,
        f0_median_hz=261.63,
        vibrato_rate_hz=5.5,
        suggested_body=suggested_body or BodyMix(female=0.4, child=0.0),
        notes=notes or [],
        frames=FrameTracks(
            hop_samples=480,
            f0_hz=f0_hz,
            pressure_cmh2o=pressure_cmh2o,
            tension=[0.55] * n_frames,
            brightness=[0.28] * n_frames,
            breathiness=[0.14] * n_frames,
        ),
        rms_dbfs=rms_dbfs or [],
    )
    analysis.validate()
    return analysis


def _word(
    text: str,
    start_sec: float,
    end_sec: float,
    *,
    line_index: int = 0,
) -> AlignedWord:
    return AlignedWord(
        text=text,
        normalized=text.lower(),
        start_sec=start_sec,
        end_sec=end_sec,
        confidence=0.95,
        line_index=line_index,
    )


def test_resolve_voice_body_and_presets() -> None:
    suggested = BodyMix(female=0.42, child=0.0)
    assert resolve_voice_body(suggested, preset="auto") == suggested
    assert resolve_voice_body(suggested, preset="low") == BodyMix(female=0.0, child=0.0)
    assert resolve_voice_body(suggested, preset="mid") == BodyMix(female=0.5, child=0.0)
    assert resolve_voice_body(suggested, preset="high") == BodyMix(female=1.0, child=0.0)
    assert resolve_voice_body(suggested, preset="treble") == BodyMix(female=0.3, child=0.7)
    assert resolve_voice_body(suggested, preset="low", female=0.8, child=0.1) == BodyMix(
        female=0.8, child=0.1
    )

    with pytest.raises(ValueError, match="unknown voice preset"):
        resolve_voice_body(suggested, preset="soprano")
    with pytest.raises(ValueError):
        resolve_voice_body(suggested, female=1.5)


def test_group_words_into_phrases() -> None:
    n_frames = 500
    f0 = [261.63] * n_frames
    pressure = [9.0] * n_frames
    rms = [-25.0] * n_frames
    # Pressure silence dip across [1.80s, 2.00s] (0.20 s >= 0.18 s).
    for idx in range(180, 200):
        pressure[idx] = 0.0
    # Unvoiced low-RMS dip across [2.40s, 2.60s] while pressure release tail stays > 2.0.
    for idx in range(240, 260):
        f0[idx] = 0.0
        rms[idx] = -58.0
        pressure[idx] = 3.5
    analysis = _synthetic_analysis(duration_sec=5.0, f0_hz=f0, pressure_cmh2o=pressure, rms_dbfs=rms)

    words = [
        _word("hello", 0.20, 0.55, line_index=0),
        _word("world", 0.67, 1.00, line_index=0),  # 0.12 s gap -> kept legato (no exhale collision)
        _word("short", 1.12, 1.35, line_index=1),  # line break 0.12 s < 0.18 s -> kept together
        _word("bright", 1.55, 1.80, line_index=2),  # line break + gap 0.20 s >= 0.18 s -> split
        _word("moon", 2.00, 2.40, line_index=2),  # silent pressure dip 0.20 s >= 0.18 s -> split
        _word("quiet", 2.60, 2.90, line_index=2),  # unvoiced low-RMS dip 0.20 s >= 0.18 s -> split
        _word("shine", 3.30, 3.65, line_index=2),  # long gap 0.40 s > 0.25 s -> split
    ]

    groups = group_words_into_phrases(words, analysis)
    assert [[w.text for w in g] for g in groups] == [
        ["hello", "world", "short"],
        ["bright"],
        ["moon"],
        ["quiet"],
        ["shine"],
    ]
    assert group_words_into_phrases([], analysis) == []


def test_syllable_weights_and_zero_phrase_drift() -> None:
    syl_stressed = Syllable(
        text="mu",
        onset=[Segment(ipa="m")],
        nucleus=Segment(ipa="u", stress=1),
        coda=[],
    )
    syl_reduced = Syllable(
        text="ter",
        onset=[Segment(ipa="t")],
        nucleus=Segment(ipa="ə", stress=0),
        coda=[Segment(ipa="ɹ")],
    )
    syl_unstressed = Syllable(
        text="to",
        onset=[Segment(ipa="t")],
        nucleus=Segment(ipa="o", stress=0),
        coda=[],
    )
    weights = syllable_duration_weights([syl_stressed, syl_unstressed, syl_reduced], is_phrase_final=False)
    assert weights[0] > weights[1] > weights[2]

    weights_final = syllable_duration_weights([syl_stressed, syl_reduced], is_phrase_final=True)
    weights_mid = syllable_duration_weights([syl_stressed, syl_reduced], is_phrase_final=False)
    assert weights_final[-1] == pytest.approx(weights_mid[-1] * 1.25)

    # Multi-word phrase with irregular word start times must keep zero cumulative drift.
    analysis = _synthetic_analysis(duration_sec=3.0)
    words = [
        _word("shadow", 0.20, 0.55),
        _word("music", 0.59, 0.96),
        _word("wonder", 1.03, 1.48),
        _word("light", 1.51, 1.97),
    ]
    alignment = LyricsAlignment(
        source_path="synthetic_vocals.wav",
        language="en",
        model_id="wav2vec2-en",
        duration_sec=3.0,
        words=words,
        mean_confidence=0.95,
    )
    res = build_song_ir(analysis, alignment)
    assert res.phrase_count == 1
    phrase = res.song_ir.phrases[0]

    # Multi-word phrase with irregular word start times must keep zero cumulative drift.
    elapsed = 0.0
    note_idx = 0
    for word in words:
        assert abs((phrase.t0_sec + elapsed) - word.start_sec) < 1e-3
        while note_idx < len(phrase.notes):
            note = phrase.notes[note_idx]
            elapsed += note.beats
            note_idx += 1
            if note.syl.word_end:
                break


def test_sample_span_midi_and_pitch_shift() -> None:
    n_frames = 200
    f0 = [0.0] * n_frames
    # Voiced span over [0.20s, 0.60s] at A4 (440 Hz -> MIDI 69).
    for idx in range(20, 60):
        f0[idx] = 440.0

    analysis = _synthetic_analysis(
        duration_sec=2.0,
        f0_hz=f0,
        notes=[DetectedNote(start_sec=0.80, end_sec=1.20, pitch_hz=261.63, midi=60.0)],
    )
    assert sample_span_midi(analysis, 0.20, 0.60) == pytest.approx(69.0, abs=0.05)
    # Unvoiced span overlapping DetectedNote falls back to the note's MIDI.
    assert sample_span_midi(analysis, 0.85, 1.15) == pytest.approx(60.0, abs=0.05)
    # Unvoiced span with no overlapping note falls back to f0_median_hz (~261.63 Hz = MIDI 60).
    assert sample_span_midi(analysis, 1.40, 1.70) == pytest.approx(hz_to_midi(261.63), abs=0.05)

    shifted_up = shift_frame_tracks(analysis.frames, 12.0)
    assert shifted_up.f0_hz is not None
    assert shifted_up.f0_hz[0] == 0.0
    assert shifted_up.f0_hz[30] == pytest.approx(880.0, abs=0.05)
    # Zero-shift normalizes any negative F0 entries to 0.0 while keeping positive values exact.
    neg_frames = FrameTracks(hop_samples=480, f0_hz=[-5.0, 0.0, 261.637])
    zero_shifted = shift_frame_tracks(neg_frames, 0.0)
    assert zero_shifted.f0_hz == [0.0, 0.0, 261.637]
    # Input frames remain unmutated.
    assert analysis.frames.f0_hz is not None
    assert analysis.frames.f0_hz[30] == 440.0

    alignment = LyricsAlignment(
        source_path="synthetic_vocals.wav",
        language="en",
        model_id="wav2vec2-en",
        duration_sec=2.0,
        words=[_word("hello", 0.20, 0.60)],
        mean_confidence=0.95,
    )
    res = build_song_ir(analysis, alignment, config=PlanConfig(semitones=-5.0))
    assert res.song_ir.phrases[0].notes[0].midi == pytest.approx(64.0, abs=0.05)
    assert res.song_ir.frames is not None and res.song_ir.frames.f0_hz is not None
    assert res.song_ir.frames.f0_hz[30] == pytest.approx(440.0 * (2.0 ** (-5.0 / 12.0)), abs=0.1)


def test_build_song_ir_english_and_german(tmp_path: Path) -> None:
    dict_path = tmp_path / "cmudict.dict"
    dict_path.write_text(
        "HELLO HH AH0 L OW1\nWORLD W ER1 L D\n",
        encoding="utf-8",
    )

    notes = [
        DetectedNote(start_sec=0.20, end_sec=0.65, pitch_hz=293.66, midi=62.0),
        DetectedNote(start_sec=0.70, end_sec=1.15, pitch_hz=329.63, midi=64.0),
        DetectedNote(start_sec=1.20, end_sec=1.65, pitch_hz=349.23, midi=65.0),
        DetectedNote(start_sec=1.70, end_sec=2.15, pitch_hz=392.00, midi=67.0),
    ]
    analysis = _synthetic_analysis(duration_sec=3.0, notes=notes)

    en_align = LyricsAlignment(
        source_path="synthetic_vocals.wav",
        language="en",
        model_id="wav2vec2-en",
        duration_sec=3.0,
        words=[
            _word("hello", 0.20, 0.65),
            _word("world", 0.70, 1.15),
            _word("shadow", 1.70, 2.30),
        ],
        mean_confidence=0.92,
    )
    en_res = build_song_ir(analysis, en_align, dict_path=dict_path)
    assert PlanConfig().epilarynx == pytest.approx(0.70)
    assert en_res.song_ir.voice.epilarynx == pytest.approx(0.70)
    assert en_res.used_lexicon is True
    assert en_res.phrase_count == 2
    assert en_res.word_count == 3
    assert en_res.song_ir.bpm == pytest.approx(120.0, abs=1.0)
    assert en_res.song_ir.downbeat_sec == pytest.approx(0.20, abs=1e-4)
    assert [w.text for w in en_res.song_ir.words] == ["hello", "world", "shadow"]
    for phrase in en_res.song_ir.phrases:
        assert phrase.notes[-1].syl.phrase_end is True
        assert all(not n.syl.phrase_end for n in phrase.notes[:-1])
        for n in phrase.notes:
            validate_chimera_syllable(n.syl)

    # German words (`Glück`, `schön`, `hier`, `Stein`, `Wasser`).
    de_align = LyricsAlignment(
        source_path="synthetic_vocals.wav",
        language="de",
        model_id="wav2vec2-de",
        duration_sec=3.0,
        words=[
            _word("Glück", 0.20, 0.60),
            _word("schön", 0.65, 1.05),
            _word("hier", 1.50, 1.90),
            _word("Stein", 1.95, 2.35),
            _word("Wasser", 2.40, 2.85),
        ],
        mean_confidence=0.94,
    )
    de_res = build_song_ir(analysis, de_align)
    assert de_res.used_lexicon is False
    assert de_res.song_ir.language == "de"
    assert de_res.phrase_count == 2
    for phrase in de_res.song_ir.phrases:
        for n in phrase.notes:
            validate_chimera_syllable(n.syl)

    # Empty alignment yields a valid empty-phrase SongIR.
    empty_align = LyricsAlignment(
        source_path="synthetic_vocals.wav",
        language="en",
        model_id="wav2vec2-en",
        duration_sec=3.0,
        words=[],
        mean_confidence=0.0,
    )
    empty_res = build_song_ir(analysis, empty_align)
    assert empty_res.phrase_count == 0
    assert empty_res.syllable_count == 0

    # Duration mismatch above tolerance raises PlanError.
    bad_align = LyricsAlignment(
        source_path="synthetic_vocals.wav",
        language="en",
        model_id="wav2vec2-en",
        duration_sec=10.0,
        words=[],
        mean_confidence=0.0,
    )
    with pytest.raises(PlanError, match="duration mismatch"):
        build_song_ir(analysis, bad_align)

    # Punctuation-only tokens skipped by G2P stay excluded from word_spans/word_count,
    # and tiny slots with phrase_gap_sec=0.0 never cause adjacent phrases to overlap.
    edge_align = LyricsAlignment(
        source_path="synthetic_vocals.wav",
        language="en",
        model_id="wav2vec2-en",
        duration_sec=3.0,
        words=[
            _word("...", 0.10, 0.15),
            _word("go", 0.20, 0.205),
            _word("now", 0.21, 0.60),
        ],
        mean_confidence=0.9,
    )
    edge_res = build_song_ir(analysis, edge_align, config=PlanConfig(phrase_gap_sec=0.0))
    assert edge_res.word_count == 2
    assert [w.text for w in edge_res.song_ir.words] == ["go", "now"]
    assert edge_res.phrase_count == 2
    p0, p1 = edge_res.song_ir.phrases
    p0_end = p0.t0_sec + sum(n.beats for n in p0.notes)
    assert p1.t0_sec >= p0_end - 1e-4


@pytest.mark.parametrize(
    ("lang", "words"),
    [
        ("en", [("hello", 0.15, 0.70), ("world", 0.75, 1.35)]),
        ("de", [("Glück", 0.15, 0.65), ("schön", 0.70, 1.25), ("Stein", 1.30, 1.85)]),
    ],
)
def test_cli_plan_and_render_song_integration(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    lang: str,
    words: list[tuple[str, float, float]],
) -> None:
    work_dir = tmp_path / f"work_{lang}"
    work_dir.mkdir()
    analysis = _synthetic_analysis(duration_sec=2.2)
    alignment = LyricsAlignment(
        source_path="synthetic_vocals.wav",
        language=lang,
        model_id=f"wav2vec2-{lang}",
        duration_sec=2.2,
        words=[_word(text, start, end) for text, start, end in words],
        mean_confidence=0.93,
    )
    analysis_path = save_vocal_analysis(analysis, work_dir / "vocal_analysis.json")
    alignment_path = save_alignment(alignment, work_dir / "alignment.json")

    rc = cli_main(
        [
            "plan",
            str(analysis_path),
            str(alignment_path),
            str(work_dir),
            "--voice",
            "mid",
            "--models-dir",
            str(tmp_path / "no_models"),
        ]
    )
    assert rc == 0
    out_text = capsys.readouterr().out
    assert "Plan Output" in out_text

    song_ir_path = work_dir / "song_ir.json"
    assert song_ir_path.is_file()
    loaded = load_song_ir(song_ir_path)
    assert loaded.language == lang
    assert loaded.voice.body == BodyMix(female=0.5, child=0.0)

    # Render with chimera-render and verify 48 kHz audio + CHTL v1 telemetry.
    out_wav = work_dir / "chimera_dry.wav"
    out_tele = work_dir / "chimera.tele"
    rc_render = cli_main(
        [
            "render-song",
            str(song_ir_path),
            str(out_wav),
            "--tele",
            str(out_tele),
            "--quiet",
        ]
    )
    assert rc_render == 0

    samples, sr = sf.read(out_wav, dtype="float32")
    expected_samples = round(loaded.duration_sec * sr)
    assert sr == 48_000
    assert len(samples) == expected_samples
    assert np.all(np.isfinite(samples))
    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
    assert rms > 0.005

    tele = out_tele.read_bytes()
    assert tele[:4] == b"CHTL"
    frames, frame_len = struct.unpack("<II", tele[16:24])
    assert frames == 1 + expected_samples // 768
    assert len(tele) == 48 + 4 * frames * frame_len

    # Verify --quiet plan output and failure exit code on invalid input.
    rc_quiet = cli_main(
        [
            "plan",
            str(analysis_path),
            str(alignment_path),
            str(work_dir),
            "--quiet",
            "--models-dir",
            str(tmp_path / "no_models"),
        ]
    )
    assert rc_quiet == 0
    assert "song_ir ->" in capsys.readouterr().out

    rc_bad = cli_main(
        [
            "plan",
            str(analysis_path),
            str(alignment_path),
            str(work_dir),
            "--semitones",
            "40",
        ]
    )
    assert rc_bad == 1


def test_plan_reevaluates_auto_body_after_transposition() -> None:
    n_frames = 200
    low_analysis = _synthetic_analysis(
        duration_sec=2.0,
        f0_hz=[145.0] * n_frames,
        suggested_body=BodyMix(female=0.0, child=0.0),
    )
    low_analysis.f0_median_hz = 145.0
    low_analysis.formant_f3_hz = 2_450.0
    low_analysis.formant_f4_hz = 3_450.0
    alignment = LyricsAlignment(
        source_path="synthetic_vocals.wav",
        language="en",
        model_id="wav2vec2-en",
        duration_sec=2.0,
        words=[_word("hello", 0.20, 0.80)],
        mean_confidence=0.95,
    )

    # Zero transposition preserves analysis.suggested_body.
    res_zero = build_song_ir(low_analysis, alignment, config=PlanConfig(voice_preset="auto", semitones=0.0))
    assert res_zero.song_ir.voice.body == BodyMix(female=0.0, child=0.0)

    # +12 semitones shifts 145 Hz -> 290 Hz, moving auto body mix into female register.
    res_up = build_song_ir(low_analysis, alignment, config=PlanConfig(voice_preset="auto", semitones=12.0))
    assert res_up.song_ir.voice.body.female > 0.65

    # Explicit preset/override still wins over auto re-evaluation.
    res_fixed = build_song_ir(low_analysis, alignment, config=PlanConfig(voice_preset="low", semitones=12.0))
    assert res_fixed.song_ir.voice.body == BodyMix(female=0.0, child=0.0)


def test_articulation_voice_lag_onset_share_and_onset_clearance(tmp_path: Path) -> None:
    dict_path = tmp_path / "cmudict.dict"
    dict_path.write_text(
        "TIME T AY1 M\nEYE AY1\nSTAR S T AA1 R\nGO G OW1\n",
        encoding="utf-8",
    )
    analysis = _synthetic_analysis(duration_sec=3.0)

    # t0_sec locks directly to word.start_sec (no forward shift), while voice_lag handles VOT.
    align_cons = LyricsAlignment(
        source_path="synthetic_vocals.wav",
        language="en",
        model_id="wav2vec2-en",
        duration_sec=3.0,
        words=[
            _word("time", 0.20, 0.50),
            _word("star", 0.54, 0.80),
            _word("go", 0.84, 1.10),
        ],
        mean_confidence=0.95,
    )
    res_cons = build_song_ir(analysis, align_cons, dict_path=dict_path)
    p0 = res_cons.song_ir.phrases[0]
    assert p0.t0_sec == pytest.approx(0.20, abs=1e-4)
    assert p0.notes[0].syl.voice_lag is not None and p0.notes[0].syl.voice_lag > 0.0
    assert p0.notes[0].syl.onset_share is None
    # "star" has unaspirated /t/ after /s/, so no voice_lag, yet non-initial onset_share is set.
    assert p0.notes[1].syl.voice_lag is None
    assert p0.notes[1].syl.onset_share is not None
    # "go" has voiced stop /g/, so no voice_lag, with onset_share set.
    assert p0.notes[2].syl.voice_lag is None
    assert p0.notes[2].syl.onset_share is not None

    # Vowel-initial word has zero onset duration and zero voice_lag.
    align_vowel = LyricsAlignment(
        source_path="synthetic_vocals.wav",
        language="en",
        model_id="wav2vec2-en",
        duration_sec=3.0,
        words=[_word("eye", 0.20, 0.50)],
        mean_confidence=0.95,
    )
    res_vowel = build_song_ir(analysis, align_vowel, dict_path=dict_path)
    p_v = res_vowel.song_ir.phrases[0]
    assert p_v.t0_sec == pytest.approx(0.20, abs=1e-4)
    assert p_v.notes[0].syl.voice_lag is None
    assert estimate_onset_duration_sec(p_v.notes[0].syl) == 0.0

    # Pure helper bounds check for ultra-short slot and tight tail thresholds.
    short_syl = Syllable(text="ta", onset=[Segment(ipa="t")], nucleus=Segment(ipa="ɑ", stress=1))
    assert compute_voice_lag_sec(short_syl, 0.015) is None
    assert estimate_onset_duration_sec(short_syl) > 0.0

    low_press = _synthetic_analysis(
        duration_sec=1.5,
        f0_hz=[220.0] * 150,
        pressure_cmh2o=[3.5] * 150,
        rms_dbfs=[-30.0] * 150,
    )
    assert extend_phrase_final_end_sec(low_press, 0.50, max_end_sec=1.20) == pytest.approx(0.50, abs=1e-4)

    low_rms = _synthetic_analysis(
        duration_sec=1.5,
        f0_hz=[220.0] * 150,
        pressure_cmh2o=[7.0] * 150,
        rms_dbfs=[-45.0] * 150,
    )
    assert extend_phrase_final_end_sec(low_rms, 0.50, max_end_sec=1.20) == pytest.approx(0.50, abs=1e-4)


def test_pre_gap_multisyllable_splitting_and_voiced_tail_extension() -> None:
    # 300 frames = 3.0 s; phrase 0 ends acoustically at 0.50 s, followed by voiced tail to 0.90 s,
    # silence over [0.90, 1.50 s], and phrase 1 starting at 1.50 s.
    n_frames = 300
    f0 = [0.0] * n_frames
    pressure = [0.0] * n_frames
    for idx in range(15, 90):
        f0[idx] = 220.0
        pressure[idx] = 8.5
    for idx in range(150, 220):
        f0[idx] = 240.0
        pressure[idx] = 8.5

    analysis = _synthetic_analysis(duration_sec=3.0, f0_hz=f0, pressure_cmh2o=pressure)

    # Pure tail helper test: stops before silence and respects max_end_sec.
    assert extend_phrase_final_end_sec(analysis, 0.50, max_end_sec=1.38) == pytest.approx(0.90, abs=0.01)
    assert extend_phrase_final_end_sec(analysis, 0.50, max_end_sec=0.70) == pytest.approx(0.70, abs=0.01)

    # 2-syllable word ("water" 0.20..0.38) followed by 0.22 s intra-phrase gap before "now" (0.60..0.75)
    # and a trailing voiced tail past 0.75 s up to 0.90 s.
    alignment = LyricsAlignment(
        source_path="synthetic_vocals.wav",
        language="en",
        model_id="wav2vec2-en",
        duration_sec=3.0,
        words=[
            _word("water", 0.20, 0.38),
            _word("now", 0.60, 0.75),
            _word("shine", 1.50, 1.90),
        ],
        mean_confidence=0.95,
    )
    res = build_song_ir(analysis, alignment)
    assert res.phrase_count == 2
    p0, p1 = res.song_ir.phrases
    assert len(p0.notes) == 3  # wa + ter + now

    # Syllable 1 ("wa") stays inside the word core [0.20, 0.38] without absorbing the 0.22 s pause.
    assert p0.notes[0].beats < 0.14
    # Syllable 2 ("ter") absorbs the gap so "now" still lands on its vowel beat.
    assert p0.notes[1].beats > 0.20

    # Phrase-final "now" extends into the voiced tail [0.75, 0.90] while preserving clearance before phrase 1.
    p0_end = p0.t0_sec + sum(n.beats for n in p0.notes)
    assert p0_end > 0.85
    assert p0_end <= 1.50 - PHRASE_TAIL_CLEARANCE_SEC + 1e-3
    assert p1.t0_sec >= p0_end
    assert res.song_ir.words[1].end_sec == pytest.approx(p0_end, abs=1e-3)
    assert res.song_ir.words[1].end_sec > 0.85


def test_melisma_splitting_on_sustained_vocalization_and_render(tmp_path: Path) -> None:
    analysis = _synthetic_analysis(
        duration_sec=2.0,
        f0_hz=[261.63] * 80 + [329.63] * 60 + [0.0] * 60,
        notes=[
            DetectedNote(start_sec=0.20, end_sec=0.60, pitch_hz=261.63, midi=60.0),
            DetectedNote(start_sec=0.60, end_sec=1.05, pitch_hz=329.63, midi=64.0),
            DetectedNote(start_sec=1.05, end_sec=1.45, pitch_hz=392.00, midi=67.0),
        ],
    )
    alignment = LyricsAlignment(
        source_path="synthetic_vocals.wav",
        language="en",
        model_id="wav2vec2-en",
        duration_sec=2.0,
        words=[_word("ooooh", 0.20, 1.40)],
        mean_confidence=0.95,
    )
    res = build_song_ir(analysis, alignment)
    assert res.phrase_count == 1
    notes = res.song_ir.phrases[0].notes
    assert len(notes) == 3
    assert notes[0].syl.melisma is None
    assert notes[0].syl.word_end is False
    assert all(n.syl.melisma is True for n in notes[1:])
    assert all(n.syl.nucleus.ipa == "u̝" for n in notes)
    assert notes[-1].syl.word_end is True
    assert notes[-1].syl.phrase_end is True
    assert sum(n.beats for n in notes) == pytest.approx(1.20, abs=0.02)

    out_wav = tmp_path / "melisma_render.wav"
    from chimera_cover.render import render_song_ir

    render_song_ir(res.song_ir, out_wav)
    samples, sr = sf.read(out_wav, dtype="float32")
    assert sr == 48_000
    assert np.all(np.isfinite(samples))
    assert float(np.sqrt(np.mean(samples.astype(np.float64) ** 2))) > 0.005


def test_build_song_ir_handles_identical_clamped_words_without_aliasing() -> None:
    analysis = _synthetic_analysis(duration_sec=2.0)
    # Two distinct words whose clamped fields are identical (same text & timestamps).
    alignment = LyricsAlignment(
        source_path="synthetic_vocals.wav",
        language="en",
        model_id="wav2vec2-en",
        duration_sec=2.0,
        words=[
            _word("go", 0.10, 0.10, line_index=0),
            _word("go", 0.10, 0.10, line_index=0),
            _word("now", 1.10, 1.40, line_index=1),
        ],
        mean_confidence=0.95,
    )
    res = build_song_ir(analysis, alignment)
    assert res.phrase_count == 2
    p0_notes = res.song_ir.phrases[0].notes
    assert len(p0_notes) == 2
    assert p0_notes[0].syl.phrase_end is False
    assert p0_notes[1].syl.phrase_end is True
    assert p0_notes[0].syl.onset_share is None
    assert p0_notes[1].syl.onset_share is not None


def test_configure_fast_consonant_vot_and_short_coda_protection() -> None:
    fast_stop = Syllable(
        text="to",
        onset=[Segment(ipa="t")],
        nucleus=Segment(ipa="u̝"),
        coda=[],
    )
    configure_fast_consonant_vot(fast_stop, 0.10)
    assert fast_stop.onset[0].short_ramp is True
    assert fast_stop.onset[0].vot == pytest.approx(0.018)
    lag = compute_voice_lag_sec(fast_stop, 0.10)
    assert lag == pytest.approx(0.028)

    # /s/ + stop remains unaspirated (no VOT override), and slow syllables are left at default.
    cluster_stop = Syllable(
        text="st",
        onset=[Segment(ipa="s"), Segment(ipa="t")],
        nucleus=Segment(ipa="ɑ"),
        coda=[],
    )
    configure_fast_consonant_vot(cluster_stop, 0.10)
    assert cluster_stop.onset[1].vot is None
    assert cluster_stop.onset[1].short_ramp is None

    slow_stop = Syllable(
        text="to",
        onset=[Segment(ipa="t")],
        nucleus=Segment(ipa="u̝"),
        coda=[],
    )
    configure_fast_consonant_vot(slow_stop, 0.40)
    assert slow_stop.onset[0].vot is None
    assert slow_stop.onset[0].short_ramp is None

    # Short voiceless coda (`if` /ɪf/ or `it` /ɪt/) gets capped >= 25 ms so the vowel stays audible.
    short_coda = Syllable(
        text="if",
        onset=[],
        nucleus=Segment(ipa="ɪ"),
        coda=[Segment(ipa="f")],
    )
    protect_short_voiceless_coda(short_coda, 0.08)
    assert short_coda.coda[0].dur is not None
    assert 0.025 <= short_coda.coda[0].dur <= 0.030


def test_spiky_short_word_phrase_grouping_and_short_word_render(tmp_path: Path) -> None:
    analysis = _synthetic_analysis(duration_sec=2.5)
    # 30 ms spiky words separated by 0.30 s voiced/non-silent gaps must stay in one phrase,
    # while a 0.55 s gap still splits phrases.
    words = [
        _word("to", 0.20, 0.23, line_index=0),
        _word("it", 0.53, 0.56, line_index=0),
        _word("if", 0.86, 0.90, line_index=0),
        _word("of", 1.45, 1.50, line_index=0),
    ]
    alignment = LyricsAlignment(
        source_path="synthetic_vocals.wav",
        language="en",
        model_id="wav2vec2-en",
        duration_sec=2.5,
        words=words,
        mean_confidence=0.95,
    )
    groups = group_words_into_phrases(words, analysis)
    assert [[w.text for w in g] for g in groups] == [["to", "it", "if"], ["of"]]

    # Fast phrase with short voiceless-coda words (`it`, `if`, `to`, `of`) renders cleanly without swallowing.
    fast_align = LyricsAlignment(
        source_path="synthetic_vocals.wav",
        language="en",
        model_id="wav2vec2-en",
        duration_sec=2.5,
        words=[
            _word("to", 0.30, 0.39),
            _word("it", 0.40, 0.48),
            _word("if", 0.49, 0.54),
            _word("of", 1.05, 1.11),
        ],
        mean_confidence=0.95,
    )
    res = build_song_ir(analysis, fast_align)
    assert res.phrase_count == 2
    p0_notes = res.song_ir.phrases[0].notes
    assert p0_notes[0].syl.onset[0].short_ramp is True
    assert p0_notes[-1].beats >= 0.11

    from chimera_cover.render import render_song_ir

    out_wav = tmp_path / "fast_short_words.wav"
    render_song_ir(res.song_ir, out_wav)
    samples, sr = sf.read(out_wav, dtype="float32")
    assert sr == 48_000
    for span in res.song_ir.words:
        lo = max(0, int(round(span.start_sec * sr)))
        hi = min(len(samples), int(round(max(span.end_sec, span.start_sec + 0.08) * sr)))
        rms_db = 20.0 * math.log10(max(float(np.sqrt(np.mean(samples[lo:hi].astype(np.float64) ** 2))), 1e-9))
        assert rms_db > -28.0


def test_sustained_tail_extension_and_diphthong_coda_melisma(tmp_path: Path) -> None:
    # Sustained voiced energy continues for 1.6 s past word_end (0.40 -> 2.00) then drops to silence.
    n_frames = 250
    f0 = [220.0 if idx < 200 else 0.0 for idx in range(n_frames)]
    pressure = [8.5 if idx < 200 else 0.0 for idx in range(n_frames)]
    rms = [-18.0 if idx < 200 else -70.0 for idx in range(n_frames)]
    analysis = _synthetic_analysis(
        duration_sec=2.5,
        f0_hz=f0,
        pressure_cmh2o=pressure,
        rms_dbfs=rms,
        notes=[
            DetectedNote(start_sec=0.10, end_sec=0.70, pitch_hz=261.63, midi=60.0),
            DetectedNote(start_sec=0.70, end_sec=1.35, pitch_hz=329.63, midi=64.0),
            DetectedNote(start_sec=1.35, end_sec=2.00, pitch_hz=392.00, midi=67.0),
        ],
    )
    extended = extend_phrase_final_end_sec(analysis, 0.40, max_end_sec=2.40)
    assert extended == pytest.approx(2.00, abs=0.02)

    # Diphthong + coda ("time" -> /t aɪ m/) splits into melisma chain with coda on parent for Chimera last_of_chain.
    alignment = LyricsAlignment(
        source_path="synthetic_vocals.wav",
        language="en",
        model_id="wav2vec2-en",
        duration_sec=2.5,
        words=[_word("time", 0.10, 0.40, line_index=0)],
        mean_confidence=0.95,
    )
    res = build_song_ir(analysis, alignment)
    assert res.phrase_count == 1
    notes = res.song_ir.phrases[0].notes
    assert len(notes) == 3
    assert notes[0].syl.melisma is None
    assert [seg.ipa for seg in notes[0].syl.coda] == ["m"]
    assert all(n.syl.melisma is True and n.syl.coda == [] for n in notes[1:])
    assert sum(n.beats for n in notes) == pytest.approx(1.90, abs=0.03)

    from chimera_cover.render import render_song_ir

    out_wav = tmp_path / "diphthong_coda_melisma.wav"
    render_song_ir(res.song_ir, out_wav)
    samples, sr = sf.read(out_wav, dtype="float32")
    assert sr == 48_000
    assert np.all(np.isfinite(samples))
    assert float(np.sqrt(np.mean(samples.astype(np.float64) ** 2))) > 0.005


def _synth_formant_pulse(
    f0_hz: float,
    formants_hz: list[float],
    dur_sec: float,
    *,
    sr: int = 48_000,
) -> np.ndarray:
    import scipy.signal

    t = np.arange(max(1, round(sr * dur_sec)), dtype=np.float64) / sr
    n_harm = max(1, int((sr * 0.45) // f0_hz))
    src = sum((1.0 / (k**1.15)) * np.sin(2.0 * np.pi * k * f0_hz * t) for k in range(1, n_harm + 1))
    y = src
    for fc, bw in zip(formants_hz, [65.0, 85.0, 120.0]):
        r = math.exp(-math.pi * bw / sr)
        w0 = 2.0 * math.pi * fc / sr
        y = scipy.signal.lfilter([1.0 - 2.0 * r * math.cos(w0) + r * r], [1.0, -2.0 * r * math.cos(w0), r * r], y)
    peak = float(np.max(np.abs(y)))
    return ((0.30 / peak) * y if peak > 1e-9 else y).astype(np.float32)


def test_fill_vocalizations_lpc_dips_and_cli(tmp_path: Path) -> None:
    from chimera_cover.cli import build_parser
    from chimera_cover.cli.cover import cover_config_from_args
    from chimera_cover.render import render_song_ir

    sr = 48_000
    dur = 3.2
    # [0.0..0.9] silence/word, [1.00..1.68] "i" hook, [1.68..1.72] sharp dip ("ʔ"),
    # [1.72..2.22] "o" hook, [2.22..2.26] softer dip ("ɦ"), [2.26..2.80] "o" hook.
    audio = np.zeros(round(sr * dur), dtype=np.float32)
    seg1 = _synth_formant_pulse(165.0, [342.0, 2_322.0, 3_000.0], 0.68, sr=sr)
    seg2 = _synth_formant_pulse(165.0, [497.0, 910.0, 2_459.0], 0.50, sr=sr)
    seg3 = _synth_formant_pulse(196.0, [497.0, 910.0, 2_459.0], 0.54, sr=sr)
    audio[round(1.00 * sr) : round(1.00 * sr) + len(seg1)] = seg1
    audio[round(1.72 * sr) : round(1.72 * sr) + len(seg2)] = seg2
    audio[round(2.26 * sr) : round(2.26 * sr) + len(seg3)] = seg3
    vocals_wav = tmp_path / "vocals.wav"
    sf.write(vocals_wav, audio, sr, subtype="FLOAT")

    n_frames = round(dur * 100)
    f0 = [0.0] * n_frames
    conf = [0.10] * n_frames
    rms = [-65.0] * n_frames
    pres = [1.0] * n_frames

    # Aligned word [0.15..0.55].
    for idx in range(15, 55):
        f0[idx], conf[idx], rms[idx], pres[idx] = 220.0, 0.95, -24.0, 8.2
    # Unaligned wordless hook [1.00..2.80].
    for idx in range(100, 280):
        f0[idx] = 165.0 if idx < 224 else 196.0
        conf[idx], rms[idx], pres[idx] = 0.92, -22.0, 8.0
    # Sharp unvoiced dip at 1.69..1.71 -> "ʔ".
    for idx in range(168, 172):
        f0[idx], conf[idx], rms[idx], pres[idx] = 0.0, 0.20, -34.0, 5.4
    # Softer voiced breathy dip at 2.23..2.25 -> "ɦ".
    for idx in range(222, 226):
        f0[idx], conf[idx], rms[idx], pres[idx] = 180.0, 0.85, -27.5, 6.2

    analysis = VocalAnalysis(
        source_path=str(vocals_wav),
        duration_sec=dur,
        sample_rate=sr,
        hop_samples=480,
        voiced_ratio=0.68,
        f0_min_hz=165.0,
        f0_max_hz=220.0,
        f0_median_hz=165.0,
        suggested_body=BodyMix(female=0.0, child=0.0),
        notes=[
            DetectedNote(start_sec=0.15, end_sec=0.55, pitch_hz=220.0, midi=57.0),
            DetectedNote(start_sec=1.00, end_sec=2.22, pitch_hz=165.0, midi=52.0),
            DetectedNote(start_sec=2.26, end_sec=2.80, pitch_hz=196.0, midi=55.0),
        ],
        frames=FrameTracks(
            hop_samples=480,
            f0_hz=f0,
            pressure_cmh2o=pres,
            tension=[0.55] * n_frames,
            brightness=[0.28] * n_frames,
            breathiness=[0.14] * n_frames,
        ),
        voicing_confidence=conf,
        rms_dbfs=rms,
    )
    alignment = LyricsAlignment(
        source_path="vocals.wav",
        language="en",
        model_id="wav2vec2-en",
        duration_sec=dur,
        words=[_word("hello", 0.15, 0.55, line_index=0)],
        mean_confidence=0.95,
    )

    # Default (fill_vocalizations=False) leaves only the aligned phrase.
    base_res = build_song_ir(analysis, alignment)
    assert base_res.phrase_count == 1
    assert base_res.word_count == 1

    # Enabled (fill_vocalizations=True) preserves aligned phrase/words and fills [1.00..2.80].
    fill_res = build_song_ir(analysis, alignment, config=PlanConfig(fill_vocalizations=True))
    assert fill_res.word_count == 1
    assert fill_res.song_ir.words == base_res.song_ir.words
    assert fill_res.song_ir.phrases[0] == base_res.song_ir.phrases[0]
    assert fill_res.phrase_count == 2

    hook_phrase = fill_res.song_ir.phrases[1]
    assert hook_phrase.t0_sec == pytest.approx(1.00, abs=0.02)
    onsets = [seg.ipa for n in hook_phrase.notes for seg in n.syl.onset]
    nuclei = [n.syl.nucleus.ipa for n in hook_phrase.notes]
    assert "ʔ" in onsets
    assert "ɦ" in onsets
    assert "i" in nuclei
    assert "o" in nuclei
    for note in hook_phrase.notes:
        validate_chimera_syllable(note.syl)

    out_wav = tmp_path / "filled_hook.wav"
    render_song_ir(fill_res.song_ir, out_wav)
    rendered, out_sr = sf.read(out_wav, dtype="float32")
    assert out_sr == 48_000
    assert np.all(np.isfinite(rendered))
    hook_slice = rendered[round(1.10 * out_sr) : round(2.70 * out_sr)]
    assert float(np.sqrt(np.mean(hook_slice.astype(np.float64) ** 2))) > 0.005

    # CLI plan + cover --fill-vocalizations flag wiring + validation.
    analysis_json = save_vocal_analysis(analysis, tmp_path / "vocal_analysis.json")
    alignment_json = save_alignment(alignment, tmp_path / "alignment.json")
    cli_ir_path = tmp_path / "cli_song_ir.json"
    rc = cli_main(
        [
            "--quiet",
            "plan",
            str(analysis_json),
            str(alignment_json),
            str(tmp_path),
            "--out",
            str(cli_ir_path),
            "--fill-vocalizations",
        ]
    )
    assert rc == 0
    assert len(load_song_ir(cli_ir_path).phrases) == 2

    cover_args = build_parser().parse_args(
        ["cover", str(vocals_wav), "-w", str(tmp_path), "--fill-vocalizations"]
    )
    cover_cfg = cover_config_from_args(cover_args)
    assert cover_cfg.synthesize.plan.fill_vocalizations is True

    with pytest.raises(ValueError, match="fill_vocalizations"):
        PlanConfig(fill_vocalizations="yes").validate()  # type: ignore[arg-type]
