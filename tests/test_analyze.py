"""Offline tests for Stage 2 SwiftF0 pitch tracking, acoustic controls, and analysis CLI."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from swift_f0 import SwiftF0

from chimera_cover.analyze import (
    AnalysisError,
    analyze_vocals,
    build_vocalise_song_ir,
    detect_f0_streamed,
    estimate_body_mix,
    estimate_vibrato,
    extract_acoustic_controls,
    hz_to_midi,
    load_vocal_analysis,
    midi_to_note_name,
    repair_octave_glitches,
    resample_f0_to_grid,
    resample_mono,
)
from chimera_cover.cli import main as cli_main
from chimera_cover.render import render_song_ir


def _synth_stepped_melody(
    segments: list[tuple[float, float, float]],
    *,
    sr: int = 48_000,
) -> np.ndarray:
    """Synthesize a phase-continuous stepped sine melody [(freq_hz, amp, dur_sec), ...]."""
    chunks: list[np.ndarray] = []
    phase = 0.0
    for freq, amp, dur in segments:
        n = max(1, round(sr * dur))
        if freq > 0.0 and amp > 0.0:
            phases = phase + 2.0 * np.pi * freq * (np.arange(1, n + 1, dtype=np.float64) / sr)
            wave = (amp * np.sin(phases)).astype(np.float32)
            phase = float(phases[-1] % (2.0 * np.pi))
        else:
            wave = np.zeros(n, dtype=np.float32)
        chunks.append(wave)
    return np.concatenate(chunks)


def test_swift_f0_accuracy_and_stream_equivalence(tmp_path: Path) -> None:
    sr = 48_000
    melody = _synth_stepped_melody(
        [(220.0, 0.30, 0.45), (330.0, 0.30, 0.45), (440.0, 0.30, 0.45)],
        sr=sr,
    )
    mono_16k = resample_mono(melody, sr, 16_000)

    streamed = detect_f0_streamed(mono_16k, fmin=65.0, fmax=1100.0, num_threads=1)
    direct = SwiftF0(threads=1, spin=False).detect(mono_16k, 16_000, fmin=65.0, fmax=1100.0)
    assert len(streamed.timestamps) == len(direct.timestamps)
    assert np.allclose(streamed.pitch_hz, direct.pitch_hz, rtol=1e-4)

    wav_path = tmp_path / "melody.wav"
    sf.write(wav_path, melody, sr, subtype="FLOAT")

    stages: list[str] = []
    prog: list[tuple[str, int, int]] = []
    analysis, json_path = analyze_vocals(
        wav_path,
        tmp_path / "work",
        num_threads=1,
        on_stage=lambda s, _: stages.append(s),
        on_progress=lambda s, d, t: prog.append((s, d, t)),
    )
    assert json_path is not None and json_path.is_file()
    assert stages == ["load", "f0", "controls", "notes", "write"]
    assert prog and prog[0][1] == 0 and prog[-1][1] == prog[-1][2]

    f0 = np.asarray(analysis.frames.f0_hz, dtype=np.float64)
    t = np.arange(len(f0)) * (analysis.hop_samples / analysis.sample_rate)

    for t_start, t_end, target_hz in [(0.12, 0.35, 220.0), (0.55, 0.80, 330.0), (1.00, 1.25, 440.0)]:
        seg = f0[(t >= t_start) & (t <= t_end)]
        seg_voiced = seg[seg > 0.0]
        assert seg_voiced.size > 10
        assert float(np.median(seg_voiced)) == pytest.approx(target_hz, rel=0.015)


def test_octave_glitch_repair_and_micro_gap_bridging() -> None:
    raw_pitch = np.array([220.0, 221.0, 442.0, 219.0, 220.0], dtype=np.float64)
    voiced = np.array([True, True, True, True, True])
    repaired = repair_octave_glitches(raw_pitch, voiced)
    assert repaired[2] == pytest.approx(220.0, rel=0.02)
    assert repaired[0] == pytest.approx(220.0)

    # Interior 32 ms gap should bridge across, while 200 ms gap should remain unvoiced.
    raw_ts = np.arange(0.0, 0.50, 0.016)
    pitches = np.full_like(raw_ts, 300.0)
    confs = np.full_like(raw_ts, 0.95)
    confs[5:7] = 0.0  # 32 ms brief gap
    confs[16:28] = 0.0  # ~192 ms long gap

    t_grid = np.arange(0.0, 0.48, 0.01)
    f0_grid, _, voiced_grid = resample_f0_to_grid(
        raw_ts,
        pitches,
        confs,
        t_grid,
        fmin=65.0,
        fmax=1100.0,
        confidence_threshold=0.5,
    )
    # Brief gap near t=0.08..0.10 should be bridged (> 0)
    assert np.all(voiced_grid[(t_grid >= 0.02) & (t_grid <= 0.22)])
    assert np.all(f0_grid[(t_grid >= 0.02) & (t_grid <= 0.22)] > 290.0)
    # Long gap near t=0.28..0.40 should remain unvoiced (0.0)
    assert not np.any(voiced_grid[(t_grid >= 0.29) & (t_grid <= 0.40)])
    assert np.all(f0_grid[(t_grid >= 0.29) & (t_grid <= 0.40)] == 0.0)

    # All-unvoiced input produces zeros safely.
    f0_sil, _, voiced_sil = resample_f0_to_grid(
        raw_ts,
        pitches,
        np.zeros_like(confs),
        t_grid,
        fmin=65.0,
        fmax=1100.0,
        confidence_threshold=0.5,
    )
    assert not np.any(voiced_sil)
    assert np.all(f0_sil == 0.0)


def test_vibrato_detection_positive_and_straight_tone() -> None:
    hop_sec = 0.01
    t = np.arange(0.0, 1.4, hop_sec)
    voiced = np.ones_like(t, dtype=bool)

    vib_f0 = 330.0 * np.power(2.0, (25.0 * np.sin(2.0 * np.pi * 5.5 * t)) / 1_200.0)
    rate_hz, depth_cents = estimate_vibrato(vib_f0, voiced, hop_sec)
    assert rate_hz is not None and depth_cents is not None
    assert rate_hz == pytest.approx(5.5, abs=0.6)
    assert depth_cents == pytest.approx(25.0, abs=8.0)

    straight_f0 = np.full_like(t, 330.0)
    assert estimate_vibrato(straight_f0, voiced, hop_sec) == (None, None)


def test_acoustic_controls_dynamics_brightness_and_silence(tmp_path: Path) -> None:
    sr = 48_000
    dur = 0.8
    t = np.arange(round(sr * dur), dtype=np.float64) / sr
    t_grid = np.arange(0.0, dur, 0.01)
    f0_grid = np.full_like(t_grid, 220.0)
    voiced_grid = np.ones_like(t_grid, dtype=bool)

    soft = (0.04 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    loud = (0.50 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    _, p_soft, ten_soft, _, _ = extract_acoustic_controls(soft, sr, t_grid, f0_grid, voiced_grid)
    _, p_loud, ten_loud, _, _ = extract_acoustic_controls(loud, sr, t_grid, f0_grid, voiced_grid)

    assert np.all((p_soft >= 0.0) & (p_soft <= 15.0))
    assert np.all((p_loud >= 0.0) & (p_loud <= 15.0))
    assert float(np.median(p_loud[15:])) > float(np.median(p_soft[15:])) + 1.5
    assert float(np.median(ten_loud[15:])) > float(np.median(ten_soft[15:]))

    # Harmonic-rich tone must have higher brightness than pure 220 Hz sine.
    bright_wave = np.zeros_like(t)
    for k in range(1, 22):
        bright_wave += (1.0 / (k ** 0.7)) * np.sin(2.0 * np.pi * k * 220.0 * t)
    bright_wave = (0.25 * bright_wave / np.max(np.abs(bright_wave))).astype(np.float32)
    pure_wave = (0.25 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)

    _, _, _, br_pure, breath_pure = extract_acoustic_controls(pure_wave, sr, t_grid, f0_grid, voiced_grid)
    _, _, _, br_bright, _ = extract_acoustic_controls(bright_wave, sr, t_grid, f0_grid, voiced_grid)
    assert float(np.median(br_bright[15:])) > float(np.median(br_pure[15:])) + 0.05

    # Breath noise in upper spectrum increases breathiness over pure sine.
    rng = np.random.default_rng(42)
    noise = rng.standard_normal(t.size).astype(np.float32)
    breathy_wave = np.clip(pure_wave + 0.05 * noise, -1.0, 1.0).astype(np.float32)
    _, _, _, _, breath_noisy = extract_acoustic_controls(breathy_wave, sr, t_grid, f0_grid, voiced_grid)
    assert float(np.median(breath_noisy[15:])) > float(np.median(breath_pure[15:])) + 0.05

    # Pure silence WAV yields zero voicing, zero F0, zero pressure, and finite arrays.
    sil_wav = tmp_path / "silence.wav"
    sf.write(sil_wav, np.zeros((48_000, 2), dtype=np.float32), 48_000, subtype="FLOAT")
    sil_analysis, _ = analyze_vocals(sil_wav, num_threads=1)
    assert sil_analysis.voiced_ratio == 0.0
    assert sil_analysis.f0_median_hz is None
    assert sil_analysis.notes == []
    assert all(f == 0.0 for f in sil_analysis.frames.f0_hz or [])
    assert all(p == 0.0 for p in sil_analysis.frames.pressure_cmh2o or [])
    assert all(math.isfinite(x) for x in sil_analysis.rms_dbfs)


def test_body_mix_and_note_helpers() -> None:
    assert estimate_body_mix(None).female == 0.0
    assert estimate_body_mix(120.0).female == 0.0
    assert estimate_body_mix(195.0).female == pytest.approx(0.5, abs=0.01)
    assert estimate_body_mix(260.0).female == 1.0
    assert estimate_body_mix(260.0).child == 0.0

    assert hz_to_midi(440.0) == pytest.approx(69.0)
    assert midi_to_note_name(69.0) == "A4"
    assert midi_to_note_name(60.0) == "C4"


def test_analyze_vocals_json_roundtrip_and_validation(tmp_path: Path) -> None:
    sr = 48_000
    melody = _synth_stepped_melody([(293.66, 0.25, 0.5), (329.63, 0.25, 0.5)], sr=sr)
    stereo_wav = tmp_path / "stereo_vocals.wav"
    sf.write(stereo_wav, np.column_stack([melody, melody]), sr, subtype="FLOAT")

    analysis, json_path = analyze_vocals(stereo_wav, tmp_path / "out", num_threads=1)
    assert json_path is not None and json_path.name == "vocal_analysis.json"
    loaded = load_vocal_analysis(json_path)
    assert loaded.schema_version == 1
    assert loaded.sample_rate == 48_000
    assert len(loaded.frames.f0_hz or []) == len(loaded.rms_dbfs) == len(loaded.voicing_confidence)
    assert len(loaded.notes) >= 1

    with pytest.raises(AnalysisError, match="URLs"):
        analyze_vocals("https://example.com/vocals.wav")

    four_ch = tmp_path / "four.wav"
    sf.write(four_ch, np.zeros((4_800, 4), dtype=np.float32), 48_000, subtype="FLOAT")
    with pytest.raises(AnalysisError, match="4 channels"):
        analyze_vocals(four_ch)

    nan_wav = tmp_path / "nan.wav"
    sf.write(nan_wav, np.full((4_800, 1), np.nan, dtype=np.float32), 48_000, subtype="FLOAT")
    with pytest.raises(AnalysisError, match="non-finite"):
        analyze_vocals(nan_wav)

    with pytest.raises(ValueError, match="fmin"):
        analyze_vocals(stereo_wav, fmin=500.0, fmax=200.0)

    with pytest.raises(ValueError, match="num_threads"):
        analyze_vocals(stereo_wav, num_threads=8)


def test_vocalise_song_ir_renders_through_chimera_render(tmp_path: Path) -> None:
    sr = 48_000
    melody = _synth_stepped_melody(
        [(261.63, 0.28, 0.45), (0.0, 0.0, 0.10), (329.63, 0.28, 0.45)],
        sr=sr,
    )
    wav_path = tmp_path / "phrase.wav"
    sf.write(wav_path, melody, sr, subtype="FLOAT")

    analysis, _ = analyze_vocals(wav_path, num_threads=1)
    ir = build_vocalise_song_ir(analysis, vowel="ɑ")
    assert ir.language == "vocalise"
    assert len(ir.phrases) >= 1

    out_wav = tmp_path / "vocalise.wav"
    out_tele = tmp_path / "vocalise.tele"
    render_song_ir(ir, out_wav, tele_path=out_tele)

    samples, out_sr = sf.read(out_wav, dtype="float32")
    assert out_sr == 48_000
    assert len(samples) == round(ir.duration_sec * 48_000)
    assert np.all(np.isfinite(samples))
    assert float(np.sqrt(np.mean(samples.astype(np.float64) ** 2))) > 0.005
    assert out_tele.read_bytes()[:4] == b"CHTL"


def test_cli_analyze_and_vocalise_ir(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sr = 48_000
    melody = _synth_stepped_melody([(293.66, 0.28, 0.6), (349.23, 0.28, 0.6)], sr=sr)
    wav_path = tmp_path / "cli_vocals.wav"
    sf.write(wav_path, melody, sr, subtype="FLOAT")

    work_dir = tmp_path / "work"
    vocalise_ir = tmp_path / "vocalise_ir.json"

    rc = cli_main(
        [
            "analyze",
            str(wav_path),
            str(work_dir),
            "--vocalise-ir",
            str(vocalise_ir),
            "--threads",
            "1",
            "--no-color",
        ]
    )
    assert rc == 0
    cap = capsys.readouterr()
    assert "Vocal Analysis" in cap.out
    assert "Pitch range" in cap.out
    assert "Detecting pitch (SwiftF0): 100%" in cap.err
    assert (work_dir / "vocal_analysis.json").is_file()
    assert vocalise_ir.is_file()

    work_q = tmp_path / "work_q"
    assert cli_main(["analyze", str(wav_path), str(work_q), "-q", "--threads", "1"]) == 0
    cap_q = capsys.readouterr()
    assert "analysis ->" in cap_q.out
    assert cap_q.err == ""
