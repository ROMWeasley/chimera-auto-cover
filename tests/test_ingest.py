"""Tests for hardened ffmpeg/ffprobe media ingest and remux."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from chimera_cover.cli import main as cli_main
from chimera_cover.ingest import IngestError, ingest_media, probe_media, remux_audio_into_video


def _make_sine_wav(path: Path, *, sr: int = 44_100, channels: int = 1, duration_sec: float = 1.0) -> Path:
    t = np.linspace(0.0, duration_sec, round(sr * duration_sec), endpoint=False, dtype=np.float32)
    wave = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
    data = wave if channels == 1 else np.column_stack([wave, 0.5 * wave])
    sf.write(path, data, sr, subtype="PCM_16")
    return path


def _make_synthetic_mp4(path: Path, *, with_audio: bool, duration_sec: float = 1.0) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None
    cmd = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-filter_threads",
        "1",
        "-f",
        "lavfi",
        "-i",
        f"color=c=black:s=64x64:r=25:d={duration_sec}",
    ]
    if with_audio:
        cmd.extend(
            [
                "-f",
                "lavfi",
                "-i",
                f"sine=frequency=330:sample_rate=48000:duration={duration_sec}",
                "-threads",
                "1",
                "-c:v",
                "mpeg4",
                "-c:a",
                "aac",
                "-shortest",
            ]
        )
    else:
        cmd.extend(["-threads", "1", "-c:v", "mpeg4"])
    cmd.append(str(path))
    subprocess.run(cmd, check=True)
    return path


def test_probe_and_ingest_wav(tmp_path: Path) -> None:
    wav_in = _make_sine_wav(tmp_path / "input.wav", sr=44_100, channels=1, duration_sec=1.0)
    work_dir = tmp_path / "work"

    updates: list[tuple[float, float]] = []
    res = ingest_media(wav_in, work_dir, on_progress=lambda d, t: updates.append((d, t)))
    assert res.info.has_audio is True
    assert res.info.has_video is False
    assert res.info.duration_sec == pytest.approx(1.0, abs=0.05)
    assert res.info.file_size_bytes == wav_in.stat().st_size
    assert res.audio_wav_path.is_file()
    assert res.media_info_path.is_file()
    assert updates and updates[-1][0] == pytest.approx(updates[-1][1])

    info = sf.info(res.audio_wav_path)
    assert info.samplerate == 48_000
    assert info.channels == 2
    assert info.subtype == "FLOAT"
    assert info.duration == pytest.approx(1.0, abs=0.05)


def test_ingest_and_remux_mp4(tmp_path: Path) -> None:
    mp4_in = _make_synthetic_mp4(tmp_path / "clip.mp4", with_audio=True, duration_sec=1.0)
    work_dir = tmp_path / "work_mp4"

    res = ingest_media(mp4_in, work_dir)
    assert res.info.has_audio is True
    assert res.info.has_video is True
    assert res.info.video_width == 64
    assert res.info.video_height == 64
    assert res.info.video_fps == pytest.approx(25.0)
    assert res.info.file_size_bytes == mp4_in.stat().st_size

    new_audio = _make_sine_wav(tmp_path / "cover.wav", sr=48_000, channels=2, duration_sec=1.0)
    remuxed = remux_audio_into_video(mp4_in, new_audio, tmp_path / "out.mp4")
    out_info = probe_media(remuxed)
    assert out_info.has_video is True
    assert out_info.has_audio is True
    assert out_info.video_codec == res.info.video_codec


@pytest.mark.parametrize(
    "bad_input",
    [
        "http://127.0.0.1:8080/song.mp3",
        "https://example.com/song.mp3",
        "file:///etc/passwd",
        "concat:a.wav|b.wav",
        "pipe:0",
        "bad\x00path.wav",
    ],
)
def test_rejects_urls_and_protocols(bad_input: str) -> None:
    with pytest.raises(IngestError):
        probe_media(bad_input)


def test_rejects_missing_dir_audioless_and_overlong(tmp_path: Path) -> None:
    with pytest.raises(IngestError):
        probe_media(tmp_path / "does_not_exist.wav")

    subdir = tmp_path / "dir"
    subdir.mkdir()
    with pytest.raises(IngestError):
        probe_media(subdir)

    silent_mp4 = _make_synthetic_mp4(tmp_path / "silent.mp4", with_audio=False, duration_sec=1.0)
    with pytest.raises(IngestError, match="no audio"):
        ingest_media(silent_mp4, tmp_path / "work_silent")

    wav_in = _make_sine_wav(tmp_path / "long.wav", duration_sec=1.0)
    with pytest.raises(IngestError, match="exceeds limit"):
        probe_media(wav_in, max_duration_sec=0.5)


@pytest.mark.parametrize("filename", ["-leading-dash.wav", "colon:name.wav", "spaces & #1.wav"])
def test_handles_unusual_local_filenames_safely(tmp_path: Path, filename: str) -> None:
    src = _make_sine_wav(tmp_path / filename, duration_sec=0.5)
    res = ingest_media(src, tmp_path / f"work_{filename}")
    assert res.audio_wav_path.is_file()
    assert sf.info(res.audio_wav_path).samplerate == 48_000


def test_cli_ingest(tmp_path: Path) -> None:
    src = _make_sine_wav(tmp_path / "cli_in.wav", duration_sec=0.5)
    work = tmp_path / "cli_work"
    assert cli_main(["ingest", str(src), str(work)]) == 0
    assert (work / "audio_48k.wav").is_file()
    assert (work / "media_info.json").is_file()


def test_ingest_and_remux_reuse_media_info_without_reprobing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import chimera_cover.ingest as ingest_mod

    mp4_in = _make_synthetic_mp4(tmp_path / "reuse.mp4", with_audio=True, duration_sec=0.6)
    other_wav = _make_sine_wav(tmp_path / "other.wav", duration_sec=0.5)
    info = probe_media(mp4_in)

    def _fail_probe(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("probe_media should not be called when media_info is provided")

    monkeypatch.setattr(ingest_mod, "probe_media", _fail_probe)

    res = ingest_media(mp4_in, tmp_path / "work_reuse", media_info=info)
    assert res.audio_wav_path.is_file()

    out_mp4 = remux_audio_into_video(mp4_in, res.audio_wav_path, tmp_path / "remuxed.mp4", media_info=info)
    assert out_mp4.is_file()

    with pytest.raises(IngestError, match="does not match"):
        ingest_media(other_wav, tmp_path / "work_mismatch", media_info=info)

    with pytest.raises(IngestError, match="exceeds limit"):
        ingest_media(mp4_in, tmp_path / "work_dur", media_info=info, max_duration_sec=0.2)
