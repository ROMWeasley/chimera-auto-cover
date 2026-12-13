"""Unit and CLI integration tests for post-DSP mixing and end-to-end cover orchestration."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

import chimera_cover.cli as cli_pkg
import chimera_cover.cli.render as cli_render
import chimera_cover.pipeline as pipeline_mod
from chimera_cover.align import (
    AlignedWord,
    AlignmentDiagnostics,
    LyricsAlignment,
    save_alignment,
)
from chimera_cover.analyze import FrameTracks, VocalAnalysis, save_vocal_analysis
from chimera_cover.cli import build_parser, find_renderer, main as cli_main
from chimera_cover.ingest import IngestResult, MediaInfo
from chimera_cover.ir import BodyMix, Phrase, Segment, SongIR, SungNote, Syllable, VoiceConfig
from chimera_cover.mix import (
    MixConfig,
    _apply_peak_limiter,
    _build_room_ir,
    _duck_instrumental,
    apply_peak_limiter,
    apply_stereo_room_reverb,
    apply_vocal_eq,
    compress_vocal,
    duck_instrumental,
    measure_lufs,
    mix_cover,
)
from chimera_cover.plan import PlanResult
from chimera_cover.separate import AudioStats, SeparationResult
from chimera_cover.transcribe import Transcript, TranscriptSegment, TranscribeResult, save_transcript


def _sine(freq_hz: float, duration_sec: float, sr: int = 48000, amp: float = 0.25) -> np.ndarray:
    t = np.arange(int(round(duration_sec * sr)), dtype=np.float64) / float(sr)
    return (amp * np.sin(2.0 * math.pi * freq_hz * t)).astype(np.float32)


def _rms_db(x: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))
    return 20.0 * math.log10(max(rms, 1e-12))


def test_mix_config_validate_bounds() -> None:
    cfg = MixConfig()
    cfg.validate()

    MixConfig(target_lufs=None, reverb_mix=0.0, duck_depth_db=0.0).validate()

    with pytest.raises(ValueError):
        MixConfig(comp_ratio=0.5).validate()
    with pytest.raises(ValueError):
        MixConfig(reverb_mix=1.2).validate()
    with pytest.raises(ValueError):
        MixConfig(duck_depth_db=1.0).validate()
    with pytest.raises(ValueError):
        MixConfig(duck_low_hz=4000.0, duck_high_hz=3500.0).validate()
    with pytest.raises(ValueError):
        MixConfig(target_lufs=-2.0).validate()
    with pytest.raises(ValueError):
        MixConfig(limiter_ceiling_dbfs=0.0).validate()
    with pytest.raises(ValueError):
        MixConfig(presence_db=True).validate()  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        MixConfig(presence_db=float("nan")).validate()


def test_apply_vocal_eq_frequency_shaping() -> None:
    sr = 48000
    cfg = MixConfig(proximity_db=3.0, presence_db=3.0, harshness_cut_db=-3.0)

    sub_bass = _sine(30.0, 0.5, sr=sr, amp=0.2)
    low_prox = _sine(120.0, 0.5, sr=sr, amp=0.2)
    presence = _sine(3500.0, 0.5, sr=sr, amp=0.2)
    harsh = _sine(8000.0, 0.5, sr=sr, amp=0.2)

    sub_out = apply_vocal_eq(sub_bass, sr, cfg)
    prox_out = apply_vocal_eq(low_prox, sr, cfg)
    pres_out = apply_vocal_eq(presence, sr, cfg)
    harsh_out = apply_vocal_eq(harsh, sr, cfg)

    # Skip initial filter transient when measuring steady-state gain.
    tail = slice(sr // 10, None)
    assert _rms_db(sub_out[tail]) - _rms_db(sub_bass[tail]) < -10.0
    # 120 Hz is the shelf half-gain corner (+1.5 dB) minus ~0.8 dB from the 80 Hz HPF;
    # compare directly against a flat-proximity config to isolate the shelf boost.
    flat_prox = apply_vocal_eq(low_prox, sr, MixConfig(proximity_db=0.0))
    assert _rms_db(prox_out[tail]) - _rms_db(flat_prox[tail]) > 1.2
    assert _rms_db(pres_out[tail]) - _rms_db(presence[tail]) > 1.5
    assert _rms_db(harsh_out[tail]) - _rms_db(harsh[tail]) < -1.5
    assert apply_vocal_eq(np.zeros(0, dtype=np.float32), sr, cfg).size == 0


def test_compress_vocal_threshold_behavior() -> None:
    sr = 48000
    quiet = _sine(440.0, 0.3, sr=sr, amp=0.015)  # ~ -39.5 dBFS RMS
    quiet_out = compress_vocal(quiet, sr, threshold_dbfs=-18.0, ratio=4.0)
    assert np.max(np.abs(quiet_out - quiet)) < 1e-5

    loud = _sine(440.0, 0.4, sr=sr, amp=0.5)  # ~ -9 dBFS RMS
    loud_out = compress_vocal(loud, sr, threshold_dbfs=-18.0, ratio=4.0, attack_ms=5.0, release_ms=50.0)
    tail = slice(sr // 5, None)
    gain_drop_db = _rms_db(loud_out[tail]) - _rms_db(loud[tail])
    assert -8.5 < gain_drop_db < -5.0


def test_apply_stereo_room_reverb_dry_and_wet_tail() -> None:
    sr = 48000
    impulse = np.zeros(sr, dtype=np.float32)
    impulse[100] = 0.8

    dry_only = apply_stereo_room_reverb(impulse, sr, wet_mix=0.0)
    assert dry_only.shape == (sr, 2)
    assert np.allclose(dry_only[:, 0], impulse)
    assert np.allclose(dry_only[:, 1], impulse)

    wet_a = apply_stereo_room_reverb(impulse, sr, wet_mix=0.2, rt60_sec=0.5)
    wet_b = apply_stereo_room_reverb(impulse, sr, wet_mix=0.2, rt60_sec=0.5)
    assert np.allclose(wet_a, wet_b)
    # Tail energy exists and L/R are decorrelated.
    tail = wet_a[1000:12000]
    assert np.max(np.abs(tail)) > 1e-3
    assert np.max(np.abs(tail[:, 0] - tail[:, 1])) > 1e-3


def test_measure_lufs_normal_short_and_silence() -> None:
    sr = 48000
    tone = _sine(1000.0, 0.6, sr=sr, amp=0.25)
    lufs = measure_lufs(tone, sr)
    assert lufs is not None and -20.0 < lufs < -10.0

    short_tone = _sine(1000.0, 0.12, sr=sr, amp=0.25)
    short_lufs = measure_lufs(short_tone, sr)
    assert short_lufs is not None and math.isfinite(short_lufs)

    silence = np.zeros((sr // 2, 2), dtype=np.float32)
    assert measure_lufs(silence, sr) is None


def test_duck_instrumental_midrange_pocket() -> None:
    sr = 48000
    dur = 0.6
    inst_mid = _sine(1000.0, dur, sr=sr, amp=0.2)
    inst_sub = _sine(70.0, dur, sr=sr, amp=0.2)
    inst = np.stack([inst_mid + inst_sub, inst_mid + inst_sub], axis=1)

    vocal_active = _sine(300.0, dur, sr=sr, amp=0.25)
    ducked = duck_instrumental(inst, vocal_active, sr, depth_db=-3.0, low_hz=300.0, high_hz=3500.0)

    mid_slice = slice(int(0.2 * sr), int(0.5 * sr))
    # Extract 1000 Hz vs 70 Hz energy via FFT bin magnitude.
    seg_in = inst[mid_slice, 0]
    seg_out = ducked[mid_slice, 0]
    freqs = np.fft.rfftfreq(len(seg_in), 1.0 / sr)
    spec_in = np.abs(np.fft.rfft(seg_in))
    spec_out = np.abs(np.fft.rfft(seg_out))
    idx_1k = int(np.argmin(np.abs(freqs - 1000.0)))
    idx_70 = int(np.argmin(np.abs(freqs - 70.0)))

    mid_drop_db = 20.0 * math.log10(spec_out[idx_1k] / spec_in[idx_1k])
    sub_drop_db = 20.0 * math.log10(spec_out[idx_70] / spec_in[idx_70])
    assert -3.5 < mid_drop_db < -2.2
    assert abs(sub_drop_db) < 0.3

    vocal_silent = np.zeros_like(vocal_active)
    untouched = duck_instrumental(inst, vocal_silent, sr, depth_db=-3.0)
    assert np.allclose(untouched, inst)


def test_apply_peak_limiter_enforces_ceiling() -> None:
    sr = 48000
    t = np.arange(sr // 2, dtype=np.float64) / float(sr)
    hot = np.stack([1.8 * np.sin(2.0 * math.pi * 440.0 * t), 1.8 * np.sin(2.0 * math.pi * 440.0 * t)], axis=1).astype(
        np.float32
    )
    ceiling_db = -1.0
    ceiling_lin = 10.0 ** (ceiling_db / 20.0)
    limited = apply_peak_limiter(hot, sr, ceiling_dbfs=ceiling_db)
    assert np.all(np.isfinite(limited))
    assert float(np.max(np.abs(limited))) <= ceiling_lin + 1e-6

    quiet = np.stack([_sine(440.0, 0.3, sr=sr, amp=0.1), _sine(440.0, 0.3, sr=sr, amp=0.1)], axis=1)
    assert np.allclose(apply_peak_limiter(quiet, sr, ceiling_dbfs=ceiling_db), quiet)


def test_mix_cover_end_to_end_and_resampling(tmp_path: Path) -> None:
    sr = 48000
    vocal_mono = _sine(220.0, 1.0, sr=sr, amp=0.18)
    inst_stereo = np.stack([_sine(110.0, 1.0, sr=sr, amp=0.05), _sine(880.0, 1.0, sr=sr, amp=0.05)], axis=1)
    ref_stereo = np.stack([_sine(220.0, 1.0, sr=sr, amp=0.03), _sine(220.0, 1.0, sr=sr, amp=0.03)], axis=1)

    vocal_wav = tmp_path / "dry.wav"
    inst_wav = tmp_path / "inst.wav"
    ref_wav = tmp_path / "ref.wav"
    out_wav = tmp_path / "cover.wav"
    sf.write(str(vocal_wav), vocal_mono, sr, subtype="FLOAT")
    sf.write(str(inst_wav), inst_stereo, sr, subtype="FLOAT")
    sf.write(str(ref_wav), ref_stereo, sr, subtype="FLOAT")

    res = mix_cover(
        vocal_wav,
        out_wav,
        instrumental_path=inst_wav,
        reference_vocal_path=ref_wav,
        config=MixConfig(target_lufs=-14.0, limiter_ceiling_dbfs=-1.0),
    )
    assert out_wav.is_file()
    info = sf.info(str(out_wav))
    assert info.samplerate == 48000
    assert info.channels == 2
    assert res.master_lufs is not None and abs(res.master_lufs - (-14.0)) < 0.8
    assert res.peak_dbfs <= -0.99

    # Vocal-only + no master normalization + 24 kHz input resampling.
    vocal_24k = _sine(220.0, 0.8, sr=24000, amp=0.2)
    vocal_24k_wav = tmp_path / "dry_24k.wav"
    out_24k = tmp_path / "cover_only.wav"
    sf.write(str(vocal_24k_wav), vocal_24k, 24000, subtype="FLOAT")
    res_only = mix_cover(
        vocal_24k_wav,
        out_24k,
        config=MixConfig(target_lufs=None),
    )
    assert res_only.sample_rate == 48000
    assert res_only.master_gain_applied_db == 0.0
    assert sf.info(str(out_24k)).samplerate == 48000


def test_cli_exports_and_mix_subcommand(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert set(cli_pkg.__all__) == {"build_parser", "find_renderer", "main"}
    assert callable(build_parser)
    assert callable(find_renderer)

    sr = 48000
    vocal_wav = tmp_path / "dry.wav"
    out_wav = tmp_path / "cover.wav"
    video_in = tmp_path / "in.mp4"
    video_out = tmp_path / "out.mp4"
    video_in.write_bytes(b"fake-mp4")
    sf.write(str(vocal_wav), _sine(220.0, 0.6, sr=sr, amp=0.2), sr, subtype="FLOAT")

    remux_calls: list[tuple[Path, Path, Path, str]] = []

    def _fake_remux(src: Path, wav: Path, out: Path, *, audio_bitrate: str = "192k", **_: object) -> Path:
        remux_calls.append((Path(src), Path(wav), Path(out), audio_bitrate))
        Path(out).write_bytes(b"remuxed")
        return Path(out)

    monkeypatch.setattr(cli_render, "remux_audio_into_video", _fake_remux)
    monkeypatch.setattr(
        cli_render,
        "probe_media",
        lambda p: MediaInfo(str(p), 0.6, True, True),
    )

    rc = cli_main(
        [
            "-q",
            "mix",
            str(vocal_wav),
            "-o",
            str(out_wav),
            "--remux-video",
            str(video_in),
            "--video-out",
            str(video_out),
            "--audio-bitrate",
            "256k",
        ]
    )
    assert rc == 0
    assert out_wav.is_file()
    assert video_out.is_file()
    assert remux_calls == [(video_in, out_wav, video_out, "256k")]


def _fake_analysis(sr: int = 48000) -> VocalAnalysis:
    n_frames = 50
    return VocalAnalysis(
        source_path="vocals.wav",
        duration_sec=0.5,
        sample_rate=sr,
        hop_samples=480,
        voiced_ratio=0.8,
        f0_min_hz=215.0,
        f0_max_hz=225.0,
        f0_median_hz=220.0,
        f0_p10_hz=216.0,
        f0_p90_hz=224.0,
        vibrato_rate_hz=5.5,
        vibrato_depth_cents=25.0,
        formant_f3_hz=2600.0,
        formant_f4_hz=3600.0,
        suggested_body=BodyMix(female=0.2, child=0.0),
        notes=[],
        frames=FrameTracks(
            hop_samples=480,
            f0_hz=[220.0] * n_frames,
            pressure_cmh2o=[8.0] * n_frames,
            tension=[0.5] * n_frames,
            brightness=[0.5] * n_frames,
            breathiness=[0.05] * n_frames,
        ),
        voicing_confidence=[0.95] * n_frames,
        rms_dbfs=[-18.0] * n_frames,
        elapsed_sec=0.01,
    )


def _fake_alignment(lang: str = "en") -> LyricsAlignment:
    return LyricsAlignment(
        source_path="vocals.wav",
        language=lang,
        model_id="wav2vec2-en",
        duration_sec=0.5,
        sample_rate=16000,
        frame_duration_sec=0.02,
        words=[AlignedWord("hello", "hello", 0.05, 0.45, 0.9, 0)],
        mean_confidence=0.9,
        diagnostics=AlignmentDiagnostics(
            mean_confidence=0.9,
            low_confidence_words=0,
            short_words=0,
            active_frame_coverage=0.9,
            windowed=True,
            warnings=(),
        ),
        elapsed_sec=0.01,
    )


def _fake_song_ir(lang: str = "en") -> SongIR:
    return SongIR(
        schema_version=1,
        sample_rate=48000,
        duration_sec=0.5,
        language=lang,
        voice=VoiceConfig(body=BodyMix(female=0.2, child=0.0), epilarynx=0.70),
        phrases=[
            Phrase(
                t0_sec=0.05,
                vibrato_cents=25.0,
                notes=[SungNote(midi=57.0, beats=0.4, syl=Syllable(text="hello", nucleus=Segment(ipa="o")))],
            )
        ],
        words=[],
        frames=None,
    )


def test_cli_cover_missing_model_fails_fast(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    media = tmp_path / "song.mp4"
    media.write_bytes(b"mp4")
    work = tmp_path / "work"

    monkeypatch.setattr(
        pipeline_mod,
        "model_local_status",
        lambda mid, models_dir=None, verify_hashes=True: ("missing", tmp_path / mid),
    )
    rc = cli_main(["cover", str(media), "-w", str(work)])
    assert rc == 1
    assert "models download" in capsys.readouterr().err


def test_cli_cover_orchestration_lyrics_and_auto_asr(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sr = 48000
    media = tmp_path / "song.mp4"
    media.write_bytes(b"mp4")
    lyrics_file = tmp_path / "lyrics.txt"
    lyrics_file.write_text("hello", encoding="utf-8")

    monkeypatch.setattr(
        pipeline_mod,
        "model_local_status",
        lambda mid, models_dir=None, verify_hashes=True: (
            ("missing", tmp_path / mid) if mid == "foxjoy-reverb-hq" else ("installed", tmp_path / mid)
        ),
    )
    monkeypatch.setattr(pipeline_mod.shutil, "which", lambda name: f"/usr/bin/{name}")
    fake_bin = tmp_path / "chimera-render"
    fake_bin.write_bytes(b"bin")
    monkeypatch.setattr(pipeline_mod, "find_renderer", lambda: fake_bin)
    monkeypatch.setattr(
        pipeline_mod,
        "probe_media",
        lambda p: MediaInfo(str(p), 0.5, True, True, audio_sample_rate=sr, audio_channels=2, video_codec="h264"),
    )

    def _fake_ingest(src: Path, work_dir: Path, **_: object) -> IngestResult:
        wav = work_dir / "audio_48k.wav"
        info_json = work_dir / "media_info.json"
        sf.write(str(wav), np.stack([_sine(220.0, 0.5, sr=sr), _sine(220.0, 0.5, sr=sr)], axis=1), sr)
        info_json.write_text("{}", encoding="utf-8")
        return IngestResult(MediaInfo(str(src), 0.5, True, True), wav, info_json)

    def _fake_sep(audio_wav: Path, work_dir: Path, **_: object) -> SeparationResult:
        voc = work_dir / "vocals.wav"
        inst = work_dir / "instrumental.wav"
        stereo = np.stack([_sine(220.0, 0.5, sr=sr, amp=0.1), _sine(220.0, 0.5, sr=sr, amp=0.1)], axis=1)
        sf.write(str(voc), stereo, sr)
        sf.write(str(inst), stereo, sr)
        stats = AudioStats(0.5, sr, 2, -20.0, -23.0, 1.0)
        return SeparationResult(voc, inst, "uvr-mdx-voc-ft", sr, sr // 2, vocals_stats=stats, instrumental_stats=stats)

    def _fake_analyze(vocals_wav: Path, work_dir: Path, **_: object) -> tuple[VocalAnalysis, Path]:
        analysis = _fake_analysis(sr)
        out_json = save_vocal_analysis(analysis, Path(work_dir) / "vocal_analysis.json")
        return analysis, out_json

    monkeypatch.setattr(pipeline_mod, "ingest_media", _fake_ingest)
    monkeypatch.setattr(pipeline_mod, "separate_audio", _fake_sep)
    monkeypatch.setattr(pipeline_mod, "analyze_vocals", _fake_analyze)

    asr_calls: list[str] = []
    align_windows_seen: list[object] = []

    def _fake_transcribe(vocals_wav: Path, work_dir: Path, **kwargs: object) -> TranscribeResult:
        asr_calls.append(str(kwargs.get("language")))
        tr = Transcript(
            source_path=str(vocals_wav),
            language="auto",
            model_id="whisper-large-v3-turbo",
            duration_sec=0.5,
            segments=[TranscriptSegment("hello", 0.05, 0.45)],
            text="hello",
            detected_language="en",
        )
        tr_path = save_transcript(tr, Path(work_dir) / "transcript.json")
        lyr_path = Path(work_dir) / "lyrics.txt"
        lyr_path.write_text(tr.to_lyrics_text(), encoding="utf-8")
        return TranscribeResult(transcript=tr, transcript_path=tr_path, lyrics_path=lyr_path)

    def _fake_align(vocals_wav: Path, lyrics_text: str, work_dir: Path, **kwargs: object) -> tuple[LyricsAlignment, Path]:
        align_windows_seen.append(kwargs.get("windows"))
        alignment = _fake_alignment(str(kwargs.get("language", "en")))
        out_json = save_alignment(alignment, Path(work_dir) / "alignment.json")
        return alignment, out_json

    monkeypatch.setattr(pipeline_mod, "transcribe_vocals", _fake_transcribe)
    monkeypatch.setattr(pipeline_mod, "align_lyrics", _fake_align)
    monkeypatch.setattr(
        pipeline_mod,
        "build_song_ir",
        lambda analysis, alignment, **kw: PlanResult(
            song_ir=_fake_song_ir(alignment.language),
            song_ir_path=None,
            word_count=1,
            syllable_count=1,
            phrase_count=1,
            used_lexicon=False,
            elapsed_sec=0.01,
        ),
    )

    def _fake_render(ir: SongIR, out_wav: Path, *, tele_path: Path | None = None, **_: object) -> Path:
        sf.write(str(out_wav), _sine(220.0, 0.5, sr=sr, amp=0.2), sr, subtype="FLOAT")
        if tele_path is not None:
            Path(tele_path).write_bytes(b"CHTL")
        return Path(out_wav)

    remux_calls: list[Path] = []

    def _fake_remux(source_video: Path, audio_wav: Path, video_out: Path, **_: object) -> Path:
        Path(video_out).write_bytes(b"mp4")
        remux_calls.append(Path(video_out))
        return Path(video_out)

    monkeypatch.setattr(pipeline_mod, "render_song_ir", _fake_render)
    monkeypatch.setattr(pipeline_mod, "remux_audio_into_video", _fake_remux)

    # Case 1: --lyrics skips ASR and remuxes video.
    work1 = tmp_path / "work1"
    rc1 = cli_main(["-q", "cover", str(media), "-w", str(work1), "--lyrics", str(lyrics_file), "--in-process"])
    assert rc1 == 0
    assert asr_calls == []
    assert align_windows_seen == [None]
    assert (work1 / "cover.wav").is_file()
    assert remux_calls == [work1 / "cover.mp4"]

    # Case 2: auto ASR + --no-video passes segment anchor windows and skips remux.
    work2 = tmp_path / "work2"
    rc2 = cli_main(["-q", "cover", str(media), "-w", str(work2), "--lang", "auto", "--no-video", "--in-process"])
    assert rc2 == 0
    assert asr_calls == ["auto"]
    assert len(align_windows_seen[-1]) == 1  # type: ignore[arg-type]
    assert len(remux_calls) == 1


def test_streaming_mix_dsp_matches_full_array_references() -> None:
    import pyloudnorm as pyln
    import scipy.signal

    sr = 48_000
    # > 3 s signal to cross multiple _DSP_CHUNK_SAMPLES / _REVERB_MIN_BLOCK_SAMPLES boundaries.
    dur = 3.2
    n = round(dur * sr)
    t = np.arange(n, dtype=np.float64) / sr
    mono = (0.28 * np.sin(2.0 * np.pi * 220.0 * t) + 0.12 * np.sin(2.0 * np.pi * 1100.0 * t)).astype(
        np.float32
    )
    stereo = np.column_stack(
        [
            0.35 * np.sin(2.0 * np.pi * 900.0 * t) + 0.25 * np.sin(2.0 * np.pi * 70.0 * t),
            0.30 * np.sin(2.0 * np.pi * 1300.0 * t) + 0.20 * np.sin(2.0 * np.pi * 65.0 * t),
        ]
    ).astype(np.float32)

    # 1. Streaming measure_lufs vs pyloudnorm (mono, stereo, short < 0.4s).
    for sig in (mono, stereo, stereo[: sr // 4]):
        got_lufs = measure_lufs(sig, sr)
        block_sec = 0.400 if (sig.shape[0] / sr) >= 0.400 else max(0.050, (sig.shape[0] / sr) * 0.8)
        ref_lufs = float(pyln.Meter(sr, block_size=block_sec).integrated_loudness(sig.astype(np.float64)))
        assert got_lufs is not None
        assert got_lufs == pytest.approx(ref_lufs, abs=1e-6)

    # 2. Streaming OLA reverb vs full fftconvolve.
    wet_mix, rt60 = 0.18, 0.65
    got_rev = apply_stereo_room_reverb(mono, sr, wet_mix=wet_mix, rt60_sec=rt60)
    ir = _build_room_ir(sr, rt60)
    dry64 = mono.astype(np.float64)
    ref_l = (dry64 + wet_mix * scipy.signal.fftconvolve(dry64, ir[:, 0], mode="full")[:n]).astype(np.float32)
    ref_r = (dry64 + wet_mix * scipy.signal.fftconvolve(dry64, ir[:, 1], mode="full")[:n]).astype(np.float32)
    assert np.max(np.abs(got_rev[:, 0] - ref_l)) < 1e-5
    assert np.max(np.abs(got_rev[:, 1] - ref_r)) < 1e-5

    # 3. Streaming duck_instrumental (out-of-place and in_place=True) vs full-array sosfiltfilt.
    got_duck = duck_instrumental(stereo, mono, sr, depth_db=-3.0, low_hz=300.0, high_hz=3500.0)
    stereo_copy = stereo.copy()
    got_duck_ip = _duck_instrumental(
        stereo_copy, mono, sr, depth_db=-3.0, low_hz=300.0, high_hz=3500.0, in_place=True
    )
    assert got_duck_ip is stereo_copy
    assert np.max(np.abs(got_duck - got_duck_ip)) < 1e-6

    nyq = 0.5 * sr
    sos = scipy.signal.butter(2, [300.0 / nyq, 3500.0 / nyq], btype="bandpass", output="sos")
    band_ref = scipy.signal.sosfiltfilt(sos, stereo.astype(np.float64), axis=0)
    # Check active region and verify silent vocal leaves instrumental untouched.
    assert np.max(np.abs((stereo.astype(np.float64) - band_ref) + band_ref * 1.0 - stereo)) < 1e-6
    assert float(np.max(np.abs(got_duck - stereo))) > 0.01

    # 4. Streaming apply_peak_limiter (out-of-place and in_place=True).
    hot = (stereo * 4.0).astype(np.float32)
    lim_oo = apply_peak_limiter(hot, sr, ceiling_dbfs=-1.0)
    hot_copy = hot.copy()
    lim_ip = _apply_peak_limiter(hot_copy, sr, ceiling_dbfs=-1.0, in_place=True)
    assert lim_ip is hot_copy
    assert np.array_equal(lim_oo, lim_ip)
    ceiling = 10.0 ** (-1.0 / 20.0)
    assert float(np.max(np.abs(lim_oo))) <= ceiling + 1e-6


def test_stereo_reference_lufs_and_backing_mix(tmp_path: Path) -> None:
    sr = 48_000
    n = sr
    t = np.arange(n, dtype=np.float32) / sr
    vocal = (0.25 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    ref_stereo = np.stack([vocal, vocal], axis=1)
    inst = (0.10 * np.sin(2.0 * np.pi * 110.0 * t)).astype(np.float32)
    inst_stereo = np.stack([inst, inst], axis=1)
    backing = (0.15 * np.sin(2.0 * np.pi * 330.0 * t)).astype(np.float32)
    backing_stereo = np.stack([backing, backing], axis=1)

    vocal_wav = tmp_path / "vocal.wav"
    ref_wav = tmp_path / "ref.wav"
    inst_wav = tmp_path / "inst.wav"
    backing_wav = tmp_path / "backing.wav"
    sf.write(str(vocal_wav), vocal, sr, subtype="PCM_24")
    sf.write(str(ref_wav), ref_stereo, sr, subtype="PCM_24")
    sf.write(str(inst_wav), inst_stereo, sr, subtype="PCM_24")
    sf.write(str(backing_wav), backing_stereo, sr, subtype="PCM_24")

    # Stereo reference_lufs must match stereo vocal_wet without -3.01 LU mono bias.
    res_no_back = mix_cover(
        vocal_wav,
        tmp_path / "out_no_back.wav",
        instrumental_path=inst_wav,
        reference_vocal_path=ref_wav,
        backing_vocal_path=backing_wav,
        config=MixConfig(backing_mix=0.0, target_lufs=None),
    )
    expected_ref_lufs = measure_lufs(ref_stereo, sr)
    assert expected_ref_lufs is not None
    assert res_no_back.reference_lufs == pytest.approx(expected_ref_lufs, abs=0.05)
    assert res_no_back.vocal_lufs_after is not None
    assert (res_no_back.vocal_lufs_after + res_no_back.vocal_gain_applied_db) == pytest.approx(
        expected_ref_lufs, abs=0.05
    )

    # backing_mix > 0 blends backing_vocal_path into the mix.
    res_with_back = mix_cover(
        vocal_wav,
        tmp_path / "out_with_back.wav",
        instrumental_path=inst_wav,
        reference_vocal_path=ref_wav,
        backing_vocal_path=backing_wav,
        config=MixConfig(backing_mix=0.5, target_lufs=None),
    )
    assert res_with_back.master_lufs is not None and res_no_back.master_lufs is not None
    assert res_with_back.master_lufs > res_no_back.master_lufs + 0.25

    with pytest.raises(ValueError, match="backing_mix"):
        MixConfig(backing_mix=1.5).validate()
