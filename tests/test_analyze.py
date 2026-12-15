"""Offline tests for SwiftF0 pitch tracking, acoustic controls, and analysis CLI."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import scipy.signal
import soundfile as sf
from swift_f0 import SwiftF0

from chimera_cover.analyze import (
    AnalysisError,
    analyze_vocals,
    build_vocalise_song_ir,
    compute_frame_rms_dbfs,
    detect_f0_streamed,
    estimate_body_mix,
    estimate_noise_gate_dbfs,
    estimate_span_formants_f1_f2,
    estimate_vibrato,
    estimate_vocal_formants,
    extract_acoustic_controls,
    hz_to_midi,
    load_vocal_analysis,
    map_formants_to_monophthong,
    median_filter_voiced_f0,
    midi_to_note_name,
    repair_octave_glitches,
    resample_f0_to_grid,
    resample_mono,
)
from chimera_cover.cli import main as cli_main
from chimera_cover.pitch import (
    estimate_body_mix as pitch_estimate_body_mix,
    repair_octave_glitches as pitch_repair_octave_glitches,
)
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

    assert np.all((p_soft >= 0.0) & (p_soft <= 10.5))
    assert np.all((p_loud >= 0.0) & (p_loud <= 10.5))
    assert float(np.median(p_loud[15:])) > float(np.median(p_soft[15:])) + 1.5
    assert float(np.median(ten_loud[15:])) > float(np.median(ten_soft[15:]))

    # Dynamic vocal contour stays calibrated near CHIMERA's ~7.2 cmH2O sweet spot (<= 10.5).
    amp_env = np.where(t < 0.25, 0.04, np.where(t < 0.55, 0.14, 0.35))
    dyn_wave = (amp_env * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    _, p_dyn, _, _, _ = extract_acoustic_controls(dyn_wave, sr, t_grid, f0_grid, voiced_grid)
    active_dyn = p_dyn[p_dyn > 0.5]
    assert 6.0 <= float(np.median(active_dyn)) <= 8.5
    assert float(np.max(active_dyn)) <= 10.5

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


def _synth_formant_vowel(
    f0_hz: float,
    formants_hz: list[float],
    bws_hz: list[float],
    *,
    dur_sec: float = 1.2,
    sr: int = 48_000,
) -> np.ndarray:
    """Synthesize a harmonic vowel through a 4-pole vocal-tract cascade."""
    n = max(1, round(sr * dur_sec))
    t = np.arange(n, dtype=np.float64) / sr
    src = np.zeros(n, dtype=np.float64)
    k = 1
    while k * f0_hz < sr * 0.45:
        src += (1.0 / (k ** 1.2)) * np.sin(2.0 * np.pi * k * f0_hz * t)
        k += 1
    sig = src
    for freq, bw in zip(formants_hz, bws_hz, strict=True):
        r = math.exp(-math.pi * bw / sr)
        theta = 2.0 * math.pi * freq / sr
        a = np.array([1.0, -2.0 * r * math.cos(theta), r * r])
        b = np.array([1.0 - 2.0 * r * math.cos(theta) + r * r])
        sig = scipy.signal.lfilter(b, a, sig)
    peak = max(float(np.max(np.abs(sig))), 1e-9)
    return (0.25 * sig / peak).astype(np.float32)


def test_viterbi_multi_frame_octave_repair_and_bleed_gating() -> None:
    assert pitch_repair_octave_glitches is repair_octave_glitches
    assert pitch_estimate_body_mix is estimate_body_mix

    # 80-frame baritone melody around 165 Hz with multi-frame +12 st and -12 st flips
    # plus a genuine sustained high hook after a pause.
    raw_ts = np.arange(80, dtype=np.float64) * 0.016
    true_f0 = np.full(80, 165.0, dtype=np.float64)
    true_f0[48:] = 330.0
    confs = np.full(80, 0.92, dtype=np.float64)
    confs[44:48] = 0.0  # pause before high hook

    corrupted = true_f0.copy()
    corrupted[8:18] *= 2.0   # 160 ms upper-octave flip
    corrupted[24:30] *= 0.5  # 96 ms sub-octave flip
    corrupted[56:62] *= 2.0  # 96 ms upper-octave flip inside sustained hook
    voiced = confs >= 0.5

    repaired = repair_octave_glitches(corrupted, voiced)
    assert np.allclose(repaired[voiced], true_f0[voiced], rtol=0.02)

    # Hampel 5-frame median removes 2-frame non-octave spikes while keeping vibrato intact.
    t_vib = np.arange(80, dtype=np.float64) * 0.016
    vib_hz = 220.0 * np.power(2.0, (25.0 * np.sin(2.0 * np.pi * 5.5 * t_vib)) / 1_200.0)
    vib_spiked = vib_hz.copy()
    vib_spiked[20:22] = 330.0
    vib_clean = median_filter_voiced_f0(vib_spiked, np.ones(80, dtype=bool))
    assert np.max(np.abs(np.log2(vib_clean / vib_hz))) < 0.05

    # Low-level (-65 dBFS) pre-vocal bleed must be gated out even with high SwiftF0 confidence.
    raw_ts_g = np.arange(0.0, 1.0, 0.016)
    pitches_g = np.full_like(raw_ts_g, 294.0)
    pitches_g[25:] = 165.0
    confs_g = np.full_like(raw_ts_g, 0.90)
    rms_g = np.full_like(raw_ts_g, -28.0)
    rms_g[:15] = -65.0
    rms_g[15:25] = -60.0
    gate = estimate_noise_gate_dbfs(rms_g)
    assert -59.0 <= gate <= -48.0

    t_grid = np.arange(0.0, 0.96, 0.01)
    f0_g, conf_g, voiced_g = resample_f0_to_grid(
        raw_ts_g,
        pitches_g,
        confs_g,
        t_grid,
        fmin=65.0,
        fmax=1_100.0,
        confidence_threshold=0.5,
        raw_rms_dbfs=rms_g,
    )
    assert not np.any(voiced_g[t_grid < 0.35])
    assert np.all(f0_g[t_grid < 0.35] == 0.0)
    assert np.all(conf_g[t_grid < 0.20] == 0.0)
    assert np.median(f0_g[voiced_g]) == pytest.approx(165.0, rel=0.02)

    # Frame RMS helper matches expected dBFS for a 0.25-amplitude sine.
    sr = 48_000
    t_s = np.arange(sr, dtype=np.float64) / sr
    sine = (0.25 * np.sin(2.0 * np.pi * 220.0 * t_s)).astype(np.float32)
    rms_vals = compute_frame_rms_dbfs(sine, sr, np.array([0.25, 0.50, 0.75]))
    assert np.allclose(rms_vals, -15.05, atol=0.3)


def test_formant_and_lower_register_body_mix() -> None:
    sr = 48_000
    ts = np.arange(0.08, 1.0, 0.01)
    voiced = np.ones(ts.size, dtype=bool)

    male_wav = _synth_formant_vowel(160.0, [730.0, 1_090.0, 2_440.0, 3_450.0], [70.0, 90.0, 120.0, 150.0], sr=sr)
    f3_m, f4_m = estimate_vocal_formants(male_wav, sr, ts, np.full_like(ts, 160.0), voiced)
    assert f3_m == pytest.approx(2_440.0, abs=150.0)
    assert f4_m == pytest.approx(3_450.0, abs=180.0)

    # Even with upper-register hook contamination in F0, male baritone formants + lower register stay male.
    mixed_f0 = np.concatenate([np.full(60, 160.0), np.full(40, 320.0)])
    body_male = estimate_body_mix(float(np.median(mixed_f0)), f0_hz=mixed_f0, f3_hz=f3_m, f4_hz=f4_m)
    assert body_male.female < 0.35
    assert body_male.child == 0.0

    fem_wav = _synth_formant_vowel(255.0, [850.0, 1_220.0, 2_950.0, 4_050.0], [80.0, 100.0, 130.0, 160.0], sr=sr)
    f3_f, f4_f = estimate_vocal_formants(fem_wav, sr, ts, np.full_like(ts, 255.0), voiced)
    assert f3_f is not None and f3_f > 2_800.0
    assert f4_f is not None and f4_f > 3_800.0
    body_fem = estimate_body_mix(255.0, f0_hz=np.full_like(ts, 255.0), f3_hz=f3_f, f4_hz=f4_f)
    assert body_fem.female > 0.75

    # Pure sine without upper formants returns (None, None).
    t = np.arange(sr, dtype=np.float64) / sr
    pure_sine = (0.25 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    assert estimate_vocal_formants(pure_sine, sr, ts[:40], np.full(40, 220.0), np.ones(40, dtype=bool)) == (None, None)


def test_analyze_vocals_cleans_f0_track_only_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import chimera_cover.analyze as analyze_mod
    import chimera_cover.pitch as pitch_mod

    sr = 48_000
    wav = tmp_path / "melody.wav"
    audio = _synth_stepped_melody([(220.0, 0.0, 0.5), (261.63, 0.5, 1.0)], sr=sr)
    sf.write(wav, audio, sr, subtype="FLOAT")

    calls = 0
    orig_clean = pitch_mod.clean_raw_f0_track

    def _spy_clean(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_clean(*args, **kwargs)

    monkeypatch.setattr(analyze_mod, "clean_raw_f0_track", _spy_clean)
    monkeypatch.setattr(pitch_mod, "clean_raw_f0_track", _spy_clean)

    analysis, _ = analyze_vocals(wav, num_threads=1)
    assert calls == 1
    assert analysis.voiced_ratio > 0.5

    # Pre-cleaned tuple produces identical output to uncached resample_f0_to_grid.
    raw_ts = np.arange(0.0, 0.5, 0.016)
    raw_pitch = np.full_like(raw_ts, 220.0)
    raw_conf = np.full_like(raw_ts, 0.9)
    t_grid = np.arange(0.0, 0.48, 0.01)
    cleaned = orig_clean(raw_ts, raw_pitch, raw_conf, fmin=65.0, fmax=1_100.0, confidence_threshold=0.5)
    f0_a, c_a, v_a = resample_f0_to_grid(
        raw_ts, raw_pitch, raw_conf, t_grid, fmin=65.0, fmax=1_100.0, confidence_threshold=0.5
    )
    f0_b, c_b, v_b = resample_f0_to_grid(
        raw_ts, raw_pitch, raw_conf, t_grid, fmin=65.0, fmax=1_100.0, confidence_threshold=0.5, cleaned=cleaned
    )
    assert np.array_equal(f0_a, f0_b)
    assert np.array_equal(c_a, c_b)
    assert np.array_equal(v_a, v_b)


def test_estimate_vocal_formants_local_snippet_parity_48k_and_44k(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import chimera_cover.pitch as pitch_mod

    # Ensure full-array resample_poly is never invoked on the entire buffer.
    orig_resample_poly = scipy.signal.resample_poly
    for sr in (48_000, 44_100):
        wav = _synth_formant_vowel(165.0, [730.0, 1_090.0, 2_440.0, 3_450.0], [70.0, 90.0, 120.0, 150.0], sr=sr)
        # Include frames very near start (0.02s) and end (0.97s) as well as interior frames.
        ts = np.arange(0.02, 0.98, 0.01)
        voiced = np.ones(ts.size, dtype=bool)
        f0 = np.full_like(ts, 165.0)

        max_seen_len = 0

        def _spy_resample(x, up, down, *args, **kwargs):
            nonlocal max_seen_len
            max_seen_len = max(max_seen_len, len(x))
            return orig_resample_poly(x, up, down, *args, **kwargs)

        with monkeypatch.context() as m:
            m.setattr(pitch_mod.scipy.signal, "resample_poly", _spy_resample)
            f3, f4 = estimate_vocal_formants(wav, sr, ts, f0, voiced)
        assert f3 == pytest.approx(2_440.0, abs=150.0)
        assert f4 == pytest.approx(3_450.0, abs=180.0)
        assert max_seen_len < int(0.10 * sr)


def test_single_pass_pressure_burst_and_high_f0_lpc_weighting() -> None:
    sr = 48_000
    dur = 0.6
    t = np.arange(round(sr * dur), dtype=np.float64) / sr
    t_grid = np.arange(0.0, dur, 0.01)
    f0_grid = np.full_like(t_grid, 220.0)
    voiced_grid = np.ones_like(t_grid, dtype=bool)

    # Loud steady carrier + short 40 ms burst after silence at [0.20s, 0.24s].
    burst_env = np.where((t >= 0.20) & (t < 0.24), 0.35, np.where(t >= 0.42, 0.35, 0.0))
    burst_wave = (burst_env * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    _, p_burst, _, _, _ = extract_acoustic_controls(burst_wave, sr, t_grid, f0_grid, voiced_grid)
    burst_peak = float(np.max(p_burst[(t_grid >= 0.20) & (t_grid <= 0.25)]))
    assert burst_peak > 6.5

    # High-F0 (> 350 Hz) body_mix de-weights noisy low LPC formants in favor of F0 register.
    body_high_450 = estimate_body_mix(450.0, f0_hz=np.full(50, 450.0), f3_hz=2_550.0, f4_hz=3_550.0)
    assert body_high_450.female > 0.75
    body_high_500 = estimate_body_mix(500.0, f0_hz=np.full(50, 500.0), f3_hz=2_550.0, f4_hz=3_550.0)
    assert body_high_500.female >= 0.90

    # Mixed-register vocal prefers <= 350 Hz frames for LPC formant estimation when enough exist.
    low_wav = _synth_formant_vowel(160.0, [730.0, 1_090.0, 2_440.0, 3_450.0], [70.0, 90.0, 120.0, 150.0], dur_sec=0.8, sr=sr)
    hi_wav = _synth_formant_vowel(450.0, [900.0, 1_300.0, 2_950.0, 4_050.0], [80.0, 100.0, 130.0, 160.0], dur_sec=0.8, sr=sr)
    combo = np.concatenate([low_wav, hi_wav])
    ts = np.arange(0.05, 1.55, 0.02)
    f0 = np.where(ts < 0.8, 160.0, 450.0)
    voiced = np.ones(ts.size, dtype=bool)
    f3_mix, f4_mix = estimate_vocal_formants(combo, sr, ts, f0, voiced)
    assert f3_mix is not None and f3_mix < 2_650.0
    assert f4_mix is not None and f4_mix < 3_650.0


def test_estimate_span_formants_f1_f2_and_monophthong_mapping() -> None:
    from chimera_cover.ir import BodyMix

    sr = 48_000
    cases = [
        ("i", [342.0, 2_322.0, 3_000.0, 3_900.0]),
        ("e", [476.0, 2_089.0, 2_691.0, 3_750.0]),
        ("ɛ", [580.0, 1_799.0, 2_605.0, 3_700.0]),
        ("ɑ", [768.0, 1_333.0, 2_522.0, 3_600.0]),
        ("ɔ", [652.0, 997.0, 2_538.0, 3_550.0]),
        ("o", [497.0, 910.0, 2_459.0, 3_500.0]),
        ("u̝", [345.0, 749.0, 2_258.0, 3_450.0]),
    ]
    male_body = BodyMix(female=0.0, child=0.0)
    for expected_ipa, formants in cases:
        wav = _synth_formant_vowel(160.0, formants, [60.0, 80.0, 110.0, 140.0], dur_sec=0.35, sr=sr)
        f1_hz, f2_hz = estimate_span_formants_f1_f2(wav, sr, 0.05, 0.30)
        assert f1_hz is not None and f2_hz is not None
        assert f1_hz == pytest.approx(formants[0], abs=110.0)
        assert f2_hz == pytest.approx(formants[1], abs=180.0)
        assert map_formants_to_monophthong(f1_hz, f2_hz, body=male_body) == expected_ipa

    # BodyMix shifts reference targets cleanly and missing/invalid formants fall back to "ɑ".
    assert map_formants_to_monophthong(435.0, 2_760.0, body=BodyMix(female=1.0, child=0.0)) == "i"
    assert map_formants_to_monophthong(None, 1_500.0) == "ɑ"
    assert map_formants_to_monophthong(float("nan"), 1_500.0) == "ɑ"
    assert estimate_span_formants_f1_f2(np.zeros(1_000, dtype=np.float32), sr, 0.0, 0.02) == (None, None)
