"""Deterministic unit and CLI tests for the offline 8-stage diagnostic scorecard."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import chimera_cover.diagnose as diag_mod
import chimera_cover.diagnose_metrics as diag_metrics_mod
from chimera_cover.align import (
    AlignedWord,
    AlignmentDiagnostics,
    LyricsAlignment,
    save_alignment,
)
from chimera_cover.analyze import DetectedNote, VocalAnalysis, save_vocal_analysis
from chimera_cover.cli import build_parser, main as cli_main
from chimera_cover.diagnose import (
    DIAGNOSE_SCHEMA_VERSION,
    STAGE_ORDER,
    DiagnoseError,
    DiagnoseReport,
    diagnose_alignment,
    diagnose_asr,
    diagnose_f0_body,
    diagnose_g2p,
    diagnose_mix,
    diagnose_planner,
    diagnose_separation,
    diagnose_synthesis,
    diagnose_work_dir,
    parse_tele_file,
    simulate_phrase_post_fit,
)
from chimera_cover.g2p_en import EnglishG2P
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
    save_song_ir,
)
from chimera_cover.mix import measure_lufs
from chimera_cover.transcribe import Transcript, TranscriptSegment, save_transcript

SR = 48_000


def _sine(freq_hz: float, dur_sec: float, sr: int = SR, amp: float = 0.25) -> np.ndarray:
    t = np.arange(int(round(dur_sec * sr)), dtype=np.float64) / float(sr)
    return (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def _write_mono_wav(path: Path, samples: np.ndarray, sr: int = SR) -> Path:
    sf.write(str(path), samples.astype(np.float32), sr, subtype="FLOAT")
    return path


def _write_stereo_wav(path: Path, left: np.ndarray, right: np.ndarray, sr: int = SR) -> Path:
    stereo = np.stack([left, right], axis=1).astype(np.float32)
    sf.write(str(path), stereo, sr, subtype="FLOAT")
    return path


def _write_tele(
    path: Path,
    or_areas_rows: list[list[float]],
    *,
    sr: int = SR,
    hop: int = 768,
    n_artic: int = 1,
    n_ph: int = 2,
    n_scope: int = 32,
) -> Path:
    n_or = len(or_areas_rows[0]) if or_areas_rows else 2
    frame_count = len(or_areas_rows)
    floats_per_frame = 11 + n_artic + 3 * (n_ph + n_or) + 2 * n_scope
    buf = bytearray()
    buf.extend(b"CHTL")
    buf.extend(
        struct.pack(
            "<9I",
            1,
            sr,
            hop,
            frame_count,
            floats_per_frame,
            n_artic,
            n_ph,
            n_or,
            n_scope,
        )
    )
    buf.extend(struct.pack("<2f", 0.0, 0.0))
    assert len(buf) == 48
    or_start = 11 + n_artic + n_ph
    for row_vals in or_areas_rows:
        row = np.ones(floats_per_frame, dtype="<f4")
        row[or_start : or_start + n_or] = np.asarray(row_vals, dtype="<f4")
        buf.extend(row.tobytes())
    path.write_bytes(bytes(buf))
    return path


def _make_analysis(
    source_path: Path,
    duration_sec: float,
    f0_hz: list[float],
    *,
    pressure: list[float] | None = None,
    rms_dbfs: list[float] | None = None,
    f3_hz: float | None = 2_600.0,
    f4_hz: float | None = 3_600.0,
    notes: list[DetectedNote] | None = None,
) -> VocalAnalysis:
    voiced_cnt = sum(1 for f in f0_hz if f > 0.0)
    return VocalAnalysis(
        source_path=str(source_path),
        duration_sec=duration_sec,
        sample_rate=SR,
        hop_samples=480,
        voiced_ratio=voiced_cnt / max(1, len(f0_hz)),
        f0_min_hz=min((f for f in f0_hz if f > 0.0), default=None),
        f0_max_hz=max((f for f in f0_hz if f > 0.0), default=None),
        f0_median_hz=float(np.median([f for f in f0_hz if f > 0.0])) if voiced_cnt else None,
        formant_f3_hz=f3_hz,
        formant_f4_hz=f4_hz,
        suggested_body=BodyMix(female=0.5, child=0.0),
        notes=notes or [],
        frames=FrameTracks(
            hop_samples=480,
            f0_hz=f0_hz,
            pressure_cmh2o=pressure,
        ),
        rms_dbfs=rms_dbfs or [-20.0] * len(f0_hz),
    )


def test_stage1_separation_snr_reverb_and_bass_bleed(tmp_path: Path) -> None:
    voc_mono = _write_mono_wav(tmp_path / "voc_mono.wav", _sine(880.0, 1.0, amp=0.25))
    inst = _write_stereo_wav(
        tmp_path / "inst.wav",
        _sine(1000.0, 1.0, amp=0.05),
        _sine(1000.0, 1.0, amp=0.05),
    )
    clean_score = diagnose_separation(voc_mono, inst)
    assert clean_score.status == "ok"
    assert clean_score.metrics["is_mono"] is True
    assert clean_score.metrics["vocal_instrumental_snr_db"] > 10.0
    assert clean_score.metrics["bass_bleed_ratio"] < 0.02

    # Heavy stereo reverb (out-of-phase side) + < 200 Hz bass bleed -> fail.
    mid = _sine(100.0, 1.0, amp=0.30)
    side = _sine(600.0, 1.0, amp=0.20)
    reverb_bass_voc = _write_stereo_wav(tmp_path / "voc_bad.wav", mid + side, mid - side)
    bad_score = diagnose_separation(reverb_bass_voc, inst)
    assert bad_score.status == "fail"
    assert bad_score.metrics["is_mono"] is False
    assert bad_score.metrics["side_mid_reverb_ratio"] > 0.50
    assert bad_score.metrics["bass_bleed_ratio"] > 0.40


def test_stage2_f0_body_subharmonic_octave_jumps_and_disagreement(tmp_path: Path) -> None:
    # Real 220 Hz audio tracked as 440 Hz -> E(f0/2)/E(f0) >> 1.0 + octave jump + male formants.
    wav = _write_mono_wav(tmp_path / "voc.wav", _sine(220.0, 1.0, amp=0.25))
    f0 = [440.0] * 40 + [220.0] * 10 + [440.0] * 50
    analysis = _make_analysis(wav, 1.0, f0, f3_hz=2_550.0, f4_hz=3_550.0)
    score = diagnose_f0_body(analysis, wav)

    assert score.status == "fail"
    assert score.metrics["octave_jump_count"] == 2
    assert score.metrics["subharmonic_sampled_frames"] == 100
    assert score.metrics["subharmonic_ratio_median"] > 10.0
    assert score.metrics["subharmonic_flagged_ratio"] > 0.40
    assert score.metrics["f0_body_female"] == 1.0
    assert score.metrics["formant_body_female"] == 0.0
    assert score.metrics["body_agreement_diff"] == 1.0


def test_stage3_asr_long_segments_voiced_islands_and_mock_ctc(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    voc = _write_mono_wav(tmp_path / "voc.wav", _sine(220.0, 20.0, amp=0.20))
    # 2000 frames @ 100 Hz; voiced from 15.0..18.0 s left completely uncovered.
    f0 = [220.0] * 300 + [0.0] * 1200 + [220.0] * 300 + [0.0] * 200
    analysis = _make_analysis(voc, 20.0, f0)
    transcript = Transcript(
        source_path=str(voc),
        language="en",
        model_id="whisper-test",
        duration_sec=20.0,
        detected_language="en",
        text="CANARYSECRETWORD",
        segments=[TranscriptSegment(text="CANARYSECRETWORD", start_sec=0.5, end_sec=14.0)],
    )

    model_dir = tmp_path / "ctc_model"
    model_dir.mkdir()
    monkeypatch.setattr(diag_metrics_mod, "verify_model", lambda *a, **kw: model_dir)
    monkeypatch.setattr(
        diag_metrics_mod,
        "_load_bundle_metadata",
        lambda _d: ({"<pad>": 0, "|": 1, "A": 2, "B": 3}, 0, 1, 16_000, True),
    )
    lp = np.full((100, 4), -5.0, dtype=np.float32)
    lp[0, 2] = 0.0  # A
    lp[1, 0] = 0.0  # blank
    lp[2, 3] = 0.0  # B
    lp[3:, 0] = 0.0
    monkeypatch.setattr(diag_metrics_mod, "score_ctc_emissions", lambda *a, **kw: lp)

    score = diagnose_asr(transcript, None, analysis, voc, language="en")
    assert score.status == "warn"
    assert score.metrics["long_segment_count_gt_12s"] == 1
    assert score.metrics["max_segment_span_sec"] == 13.5
    assert score.metrics["unaligned_voiced_island_count"] == 1
    assert score.metrics["unaligned_voiced_total_sec"] == pytest.approx(2.99, abs=0.05)
    assert score.metrics["greedy_ctc_letter_count"] == 2
    assert score.metrics["reference_letter_count"] == len("CANARYSECRETWORD")
    assert "CANARYSECRETWORD" not in json.dumps(score.to_dict())


def test_stage4_alignment_coverage_quantiles_and_2char_collapse(tmp_path: Path) -> None:
    voc = tmp_path / "voc.wav"
    f0 = [200.0] * 100  # 1.0 s voiced
    analysis = _make_analysis(voc, 1.0, f0)
    alignment = LyricsAlignment(
        source_path=str(voc),
        language="en",
        model_id="ctc-test",
        duration_sec=1.0,
        words=[
            AlignedWord(text="if", normalized="if", start_sec=0.00, end_sec=0.03, confidence=0.10),
            AlignedWord(text="to", normalized="to", start_sec=0.10, end_sec=0.14, confidence=0.20),
            AlignedWord(text="go", normalized="go", start_sec=0.20, end_sec=0.35, confidence=0.60),
            AlignedWord(text="home", normalized="home", start_sec=0.50, end_sec=0.90, confidence=0.90),
        ],
        mean_confidence=0.45,
        diagnostics=AlignmentDiagnostics(
            mean_confidence=0.45,
            low_confidence_words=2,
            short_words=1,
            active_frame_coverage=0.62,
            windowed=True,
        ),
    )
    score = diagnose_alignment(alignment, analysis)
    assert score.status == "warn"
    assert score.metrics["short_2char_count"] == 3
    assert score.metrics["collapsed_2char_lt_60ms_count"] == 2
    assert score.metrics["collapsed_2char_lt_60ms_rate"] == pytest.approx(2.0 / 3.0, abs=1e-3)
    assert score.metrics["confidence_p50"] == pytest.approx(0.40, abs=1e-3)
    assert score.metrics["voiced_frame_coverage"] == pytest.approx(0.62, abs=0.02)


def test_stage5_g2p_stretched_explosions_oov_and_blocked_melisma(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mock_lex = {"love": "L AH1 V", "you": "Y UW1", "me": "M IY1", "all": "AO1 L", "day": "D EY1"}
    monkeypatch.setattr(EnglishG2P, "from_models_dir", classmethod(lambda cls, **kw: cls(lexicon=mock_lex)))

    voc = tmp_path / "voc.wav"
    notes = [
        DetectedNote(start_sec=0.50, end_sec=0.80, pitch_hz=220.0, midi=57.0),
        DetectedNote(start_sec=0.80, end_sec=1.10, pitch_hz=293.66, midi=62.0),
    ]
    analysis = _make_analysis(voc, 2.5, [220.0] * 80 + [293.66] * 80 + [0.0] * 90, notes=notes)

    known_words = [
        AlignedWord(text="love", normalized="love", start_sec=0.05 + 0.05 * i, end_sec=0.09 + 0.05 * i, confidence=0.9)
        for i in range(8)
    ]
    alignment = LyricsAlignment(
        source_path=str(voc),
        language="en",
        model_id="ctc-test",
        duration_sec=2.5,
        words=known_words
        + [
            AlignedWord(text="yeaaaaah", normalized="yeaaaaah", start_sec=0.50, end_sec=1.10, confidence=0.9),
            AlignedWord(text="blorgify", normalized="blorgify", start_sec=1.20, end_sec=1.50, confidence=0.9),
        ],
        mean_confidence=0.9,
    )
    # Diphthong/coda note >= 0.35 s spanning two distinct DetectedNotes -> blocked melisma.
    ir = SongIR(
        duration_sec=2.0,
        sample_rate=SR,
        language="en",
        voice=VoiceConfig(body=BodyMix(female=0.5, child=0.0)),
        phrases=[
            Phrase(
                t0_sec=0.50,
                notes=[
                    SungNote(
                        midi=57.0,
                        beats=0.60,
                        syl=Syllable(
                            text="w",
                            onset=[],
                            nucleus=Segment(ipa="aɪ", stress=1),
                            coda=[Segment(ipa="n")],
                            word_end=True,
                            phrase_end=True,
                        ),
                    )
                ],
            )
        ],
        words=[WordSpan(text="w", start_sec=0.50, end_sec=1.10)],
    )
    score = diagnose_g2p(alignment, ir, analysis, language="en")
    assert score.status == "warn"
    assert score.metrics["lexicon_loaded"] is True
    assert score.metrics["oov_count"] == 2  # yeaaaaah + blorgify
    assert score.metrics["stretched_word_count"] == 1
    assert score.metrics["stretched_syllable_explosion_count"] == 1
    assert score.metrics["blocked_long_note_melisma_count"] == 1


def test_stage6_planner_post_fit_overlap_and_truncated_tail(tmp_path: Path) -> None:
    voc = tmp_path / "voc.wav"
    # Phrase ends at 0.80 s, but strong voiced pressure continues from 0.80..1.15 s (0.35 s excess).
    f0 = [220.0] * 120 + [0.0] * 80
    pressure = [7.5] * 120 + [1.0] * 80
    rms = [-20.0] * 120 + [-70.0] * 80
    analysis = _make_analysis(voc, 2.0, f0, pressure=pressure, rms_dbfs=rms)

    phrase = Phrase(
        t0_sec=0.50,
        notes=[
            SungNote(
                midi=60.0,
                beats=0.06,
                syl=Syllable(
                    text="a",
                    onset=[Segment(ipa="p", aspirated=True)],
                    nucleus=Segment(ipa="æ", stress=1),
                    coda=[Segment(ipa="t")],
                    word_end=True,
                ),
            ),
            SungNote(
                midi=62.0,
                beats=0.24,
                syl=Syllable(
                    text="b",
                    onset=[Segment(ipa="k")],
                    nucleus=Segment(ipa="i", stress=1),
                    coda=[],
                    word_end=True,
                    phrase_end=True,
                ),
            ),
        ],
    )
    sim = simulate_phrase_post_fit(phrase, phrase_index=0, pre_roll_sec=0.0)
    assert len(sim) == 2
    assert sim[0].raw_vowel_dur_sec < 0.050
    assert sim[0].squeezed_consonants is True
    assert sim[0].consonant_overlap is True

    ir = SongIR(
        duration_sec=2.0,
        sample_rate=SR,
        language="en",
        voice=VoiceConfig(),
        phrases=[phrase],
        words=[WordSpan(text="a", start_sec=0.50, end_sec=0.60), WordSpan(text="b", start_sec=0.60, end_sec=0.80)],
    )
    score, vowel_spans = diagnose_planner(ir, analysis)
    assert len(vowel_spans) == 2
    assert score.status == "fail"
    assert score.metrics["post_fit_vowel_lt_50ms_count"] >= 1
    assert score.metrics["consonant_overlap_count"] >= 1
    assert score.metrics["truncated_sustained_tail_count"] == 1
    assert score.metrics["truncated_tail_max_excess_sec"] >= 0.30


def test_stage7_synthesis_swallowed_tele_env_f0_and_mock_ctc(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dur = 1.6
    sig = _sine(220.0, dur, amp=0.25)
    # Shape two distinct vocal phrases so RMS envelope variance is non-zero.
    sig[: int(0.05 * SR)] = 0.0
    sig[int(0.82 * SR) : int(0.88 * SR)] = 0.0
    sig[int(1.45 * SR) :] = 0.0
    # Zero out 0.90..1.10 s so word 1 is swallowed (< -28 dBFS) while preserving phrase 1 & tail.
    dry = sig.copy()
    dry[int(0.90 * SR) : int(1.10 * SR)] = 0.0
    voc_path = _write_mono_wav(tmp_path / "vocals.wav", sig)
    dry_path = _write_mono_wav(tmp_path / "chimera_dry.wav", dry)

    # CHTL v1 .tele: 100 frames @ 62.5 Hz (0.016 s/frame), vowel span 0.10..0.40 s has half sealed (<0.05).
    rows = []
    for k in range(100):
        t = k * (768 / SR)
        if 0.10 <= t < 0.25:
            rows.append([0.01, 0.8])
        else:
            rows.append([1.2, 1.4])
    tele_path = _write_tele(tmp_path / "chimera.tele", rows)
    sr_t, hop_t, *_rest, or_areas = parse_tele_file(tele_path)
    assert sr_t == SR and hop_t == 768 and or_areas.shape == (100, 2)

    alignment = LyricsAlignment(
        source_path=str(voc_path),
        language="en",
        model_id="ctc-test",
        duration_sec=dur,
        words=[
            AlignedWord(text="hello", normalized="hello", start_sec=0.10, end_sec=0.70, confidence=0.80),
            AlignedWord(text="world", normalized="world", start_sec=0.90, end_sec=1.10, confidence=0.70),
        ],
        mean_confidence=0.75,
    )
    analysis = _make_analysis(voc_path, dur, [220.0] * 160)

    model_dir = tmp_path / "ctc_model"
    model_dir.mkdir()
    monkeypatch.setattr(diag_mod, "verify_model", lambda *a, **kw: model_dir)
    monkeypatch.setattr(
        diag_mod,
        "_load_bundle_metadata",
        lambda _d: ({"<pad>": 0, "|": 1, "h": 2, "e": 3, "l": 4, "o": 5, "w": 6, "r": 7, "d": 8}, 0, 1, 16_000, True),
    )
    monkeypatch.setattr(diag_mod, "score_ctc_emissions", lambda *a, **kw: np.zeros((50, 9), dtype=np.float32))
    monkeypatch.setattr(
        diag_mod,
        "ctc_forced_align_windowed",
        lambda *a, **kw: [
            AlignedWord(text="hello", normalized="hello", start_sec=0.10, end_sec=0.40, confidence=0.60),
            AlignedWord(text="world", normalized="world", start_sec=0.50, end_sec=0.70, confidence=0.10),
        ],
    )

    score = diagnose_synthesis(
        dry_path,
        vocals_path=voc_path,
        alignment=alignment,
        analysis=analysis,
        tele_path=tele_path,
        vowel_spans=[(0.10, 0.40)],
        skip_f0=False,
    )
    assert score.status == "fail"
    assert score.metrics["swallowed_word_count"] == 1
    assert score.metrics["swallowed_word_indices"] == [1]
    assert score.metrics["tele_present"] is True
    assert score.metrics["airway_sealed_vowel_pct"] == pytest.approx(50.0, abs=10.0)
    assert score.metrics["dry_to_voc_conf_ratio"] == pytest.approx(0.35 / 0.75, abs=0.02)
    assert score.metrics["envelope_r0"] > 0.3
    assert score.metrics["f0_compared_frames"] > 10
    assert score.metrics["f0_rmse_cents"] < 15.0


def test_stage8_mix_balance_catches_minus_3db_attenuation(tmp_path: Path) -> None:
    dur = 2.0
    # Use distinct spectral content so 2-band projection separates inst vs vocal cleanly.
    voc_mono = _sine(1200.0, dur, amp=0.15)
    inst_l = _sine(110.0, dur, amp=0.12) + _sine(5500.0, dur, amp=0.05)
    inst_r = _sine(110.0, dur, amp=0.12) + _sine(6200.0, dur, amp=0.05)
    voc_path = _write_stereo_wav(tmp_path / "vocals.wav", voc_mono, voc_mono)
    inst_path = _write_stereo_wav(tmp_path / "instrumental.wav", inst_l, inst_r)

    # Balanced cover: same relative level as original stems.
    cover_ok = _write_stereo_wav(tmp_path / "cover_ok.wav", voc_mono + inst_l, voc_mono + inst_r)
    ok_score = diagnose_mix(cover_ok, voc_path, inst_path)
    assert ok_score.status == "ok"
    assert abs(ok_score.metrics["vocal_to_inst_delta_error_lu"]) < 0.4

    # Attenuated cover mimicking the -3.01 LU mono-vs-stereo reference mismatch.
    atten = 10.0 ** (-3.01 / 20.0)
    cover_bad = _write_stereo_wav(
        tmp_path / "cover_bad.wav",
        voc_mono * atten + inst_l,
        voc_mono * atten + inst_r,
    )
    bad_score = diagnose_mix(cover_bad, voc_path, inst_path)
    assert bad_score.status == "warn"
    assert bad_score.metrics["vocal_to_inst_delta_error_lu"] == pytest.approx(-3.01, abs=0.4)


def test_zero_lyrics_canary_and_cli_integration(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    work = tmp_path / "canary_work"
    work.mkdir()
    canary_words = ["XYZZYQUX", "PLUGHBAR", "ÄPFELBAUM"]
    dur = 1.5
    sig = _sine(220.0, dur, amp=0.20)
    voc_path = _write_stereo_wav(work / "vocals.wav", sig, sig)
    _write_stereo_wav(work / "instrumental.wav", _sine(100.0, dur, amp=0.10), _sine(100.0, dur, amp=0.10))
    _write_mono_wav(work / "chimera_dry.wav", sig)
    _write_stereo_wav(work / "cover.wav", sig * 1.1, sig * 1.1)

    analysis = _make_analysis(voc_path, dur, [220.0] * 150)
    save_vocal_analysis(analysis, work / "vocal_analysis.json")
    save_transcript(
        Transcript(
            source_path=str(voc_path),
            language="de",
            model_id="whisper-test",
            duration_sec=dur,
            detected_language="de",
            text=" ".join(canary_words),
            segments=[TranscriptSegment(text=" ".join(canary_words), start_sec=0.1, end_sec=1.3)],
        ),
        work / "transcript.json",
    )
    save_alignment(
        LyricsAlignment(
            source_path=str(voc_path),
            language="de",
            model_id="ctc-de",
            duration_sec=dur,
            words=[
                AlignedWord(text=canary_words[0], normalized=canary_words[0].lower(), start_sec=0.1, end_sec=0.4, confidence=0.8),
                AlignedWord(text=canary_words[1], normalized=canary_words[1].lower(), start_sec=0.5, end_sec=0.8, confidence=0.8),
                AlignedWord(text=canary_words[2], normalized=canary_words[2].lower(), start_sec=0.9, end_sec=1.3, confidence=0.8),
            ],
            mean_confidence=0.8,
        ),
        work / "alignment.json",
    )
    save_song_ir(
        SongIR(
            duration_sec=dur,
            sample_rate=SR,
            language="de",
            voice=VoiceConfig(),
            phrases=[
                Phrase(
                    t0_sec=0.1,
                    notes=[
                        SungNote(
                            midi=57.0,
                            beats=1.2,
                            syl=Syllable(text=canary_words[0], onset=[], nucleus=Segment(ipa="a", stress=1), phrase_end=True),
                        )
                    ],
                )
            ],
            words=[WordSpan(text=canary_words[0], start_sec=0.1, end_sec=1.3)],
        ),
        work / "song_ir.json",
    )

    out_json = tmp_path / "scorecard.json"
    report = diagnose_work_dir(work, skip_ctc=True, skip_f0=True)
    assert report.schema_version == DIAGNOSE_SCHEMA_VERSION
    assert set(report.stages.keys()) == set(STAGE_ORDER)

    parser = build_parser()
    parsed = parser.parse_args(["diagnose", str(work), "--skip-ctc", "--skip-f0"])
    assert parsed.command == "diagnose"

    assert cli_main(["diagnose", str(work), "--skip-ctc", "--skip-f0", "--json", "-o", str(out_json)]) == 0
    json_stdout = capsys.readouterr().out
    assert json.loads(json_stdout)["schema_version"] == DIAGNOSE_SCHEMA_VERSION
    saved_text = out_json.read_text(encoding="utf-8")

    assert cli_main(["diagnose", str(work), "--skip-ctc", "--skip-f0", "--no-color"]) == 0
    cap = capsys.readouterr()
    combined = (json_stdout + saved_text + cap.out + cap.err).casefold()
    for word in canary_words:
        assert word.casefold() not in combined

    # Partial empty work dir skips all stages gracefully; nonexistent dir returns exit code 1.
    empty_dir = tmp_path / "empty_work"
    empty_dir.mkdir()
    empty_rep = diagnose_work_dir(empty_dir)
    assert empty_rep.overall_status == "skipped"
    assert all(st.status == "skipped" for st in empty_rep.stages.values())
    assert cli_main(["diagnose", str(tmp_path / "does_not_exist")]) == 1
    with pytest.raises(DiagnoseError):
        diagnose_work_dir(tmp_path / "does_not_exist")
