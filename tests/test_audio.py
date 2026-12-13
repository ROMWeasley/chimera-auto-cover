"""Unit tests for shared WAV validation, frame loading, and resampling helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import chimera_cover.mix as mix_mod
from chimera_cover._audio import (
    inspect_wav_file,
    read_wav_mono,
    read_wav_stereo_2n,
    resample_mono,
    resample_stereo,
)


class _DummyAudioError(RuntimeError):
    pass


def test_inspect_wav_file_validation_and_error_formatting(tmp_path: Path) -> None:
    wav = tmp_path / "ok.wav"
    sf.write(wav, np.zeros((2400, 1), dtype=np.float32), 24_000, subtype="FLOAT")

    meta = inspect_wav_file(wav, error_cls=_DummyAudioError)
    assert meta.path == wav.resolve()
    assert meta.sample_rate == 24_000
    assert meta.channels == 1
    assert meta.frames == 2400
    assert meta.duration_sec == pytest.approx(0.1)

    with pytest.raises(_DummyAudioError, match="vocal_path: remote URLs"):
        inspect_wav_file("https://example.com/a.wav", error_cls=_DummyAudioError, label="vocal_path")

    with pytest.raises(_DummyAudioError, match="exceeds limit"):
        inspect_wav_file(wav, max_duration_sec=0.05, error_cls=_DummyAudioError)

    bad_sr = tmp_path / "low_sr.wav"
    sf.write(bad_sr, np.zeros((800, 1), dtype=np.float32), 4_000, subtype="FLOAT")
    with pytest.raises(_DummyAudioError, match="outside supported range"):
        inspect_wav_file(bad_sr, error_cls=_DummyAudioError)

    four_ch = tmp_path / "quad.wav"
    sf.write(four_ch, np.zeros((800, 4), dtype=np.float32), 48_000, subtype="FLOAT")
    with pytest.raises(_DummyAudioError, match="4 channels"):
        inspect_wav_file(four_ch, error_cls=_DummyAudioError)

    empty = tmp_path / "empty.wav"
    sf.write(empty, np.zeros((0, 1), dtype=np.float32), 48_000, subtype="FLOAT")
    with pytest.raises(_DummyAudioError, match="zero frames"):
        inspect_wav_file(empty, error_cls=_DummyAudioError)


def test_read_wav_helpers_and_resample_roundtrip(tmp_path: Path) -> None:
    mono_wav = tmp_path / "mono.wav"
    t = np.arange(4_800, dtype=np.float32) / 24_000.0
    sig = (0.25 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)
    sf.write(mono_wav, sig, 24_000, subtype="FLOAT")

    mono, sr_m = read_wav_mono(mono_wav, error_cls=_DummyAudioError)
    assert sr_m == 24_000
    assert mono.ndim == 1 and mono.dtype == np.float32 and mono.flags["C_CONTIGUOUS"]

    stereo, sr_s = read_wav_stereo_2n(mono_wav, error_cls=_DummyAudioError)
    assert sr_s == 24_000
    assert stereo.shape == (2, 4_800) and stereo.dtype == np.float32
    assert np.allclose(stereo[0], stereo[1])

    up_m = resample_mono(mono, 24_000, 48_000, error_cls=_DummyAudioError)
    assert up_m.shape == (9_600,) and up_m.dtype == np.float32

    up_s = resample_stereo(stereo, 24_000, 48_000, target_len=9_600, error_cls=_DummyAudioError)
    assert up_s.shape == (2, 9_600) and up_s.dtype == np.float32

    nan_wav = tmp_path / "nan.wav"
    sf.write(nan_wav, np.full((100, 1), np.nan, dtype=np.float32), 48_000, subtype="FLOAT")
    with pytest.raises(_DummyAudioError, match="non-finite"):
        read_wav_mono(nan_wav, error_cls=_DummyAudioError)


def test_mix_read_and_prepare_audio_avoids_mono_double_resampling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mono_wav = tmp_path / "mono_24k.wav"
    t = np.arange(4_800, dtype=np.float32) / 24_000.0
    sf.write(mono_wav, 0.2 * np.sin(2.0 * np.pi * 220.0 * t), 24_000, subtype="FLOAT")

    def _fail_stereo(*_args: object, **_kwargs: object) -> np.ndarray:
        raise AssertionError("resample_stereo should not be called for mono input")

    monkeypatch.setattr(mix_mod, "resample_stereo", _fail_stereo)
    prepared, out_sr = mix_mod._read_and_prepare_audio(
        mono_wav,
        label="vocal_path",
        target_sr=48_000,
        max_duration_sec=60.0,
    )
    assert out_sr == 48_000
    assert prepared.shape == (9_600, 1)
    assert prepared.dtype == np.float32
