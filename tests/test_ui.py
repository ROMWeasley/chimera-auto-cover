"""Offline tests for terminal UI, progress bars, streaming subprocess, and CLI output."""

from __future__ import annotations

import hashlib
import io
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from chimera_cover._proc import run_streaming_subprocess
from chimera_cover.cli import main as cli_main
from chimera_cover.cli._common import StageBarSpec, StageProgressController
from chimera_cover.ir import BodyMix, Phrase, Segment, SongIR, SungNote, Syllable, VoiceConfig
from chimera_cover.models import MODEL_REGISTRY, MdxNetParams, ModelSpec
from chimera_cover.ui import (
    ProgressBar,
    TerminalUI,
    format_bitrate,
    format_bytes,
    format_db,
    format_duration,
    format_eta,
    format_hz,
    sanitize_text,
)


def _make_sine_wav(path: Path, *, sr: int = 48_000, channels: int = 2, duration_sec: float = 0.4) -> Path:
    t = np.linspace(0.0, duration_sec, round(sr * duration_sec), endpoint=False, dtype=np.float32)
    wave = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
    data = wave if channels == 1 else np.column_stack([wave, 0.5 * wave])
    sf.write(path, data, sr, subtype="PCM_16")
    return path


def _make_synthetic_mp4(path: Path, *, duration_sec: float = 0.8) -> Path:
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None
    subprocess.run(
        [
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
            str(path),
        ],
        check=True,
    )
    return path


class _ChunkedResponse:
    def __init__(self, payload: bytes) -> None:
        self._buf = io.BytesIO(payload)

    def read(self, size: int = -1) -> bytes:
        return self._buf.read(size)

    def __enter__(self) -> _ChunkedResponse:
        return self

    def __exit__(self, *args) -> None:
        self._buf.close()


class _FakeOpener:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload

    def open(self, request, timeout: float = 30.0):
        return _ChunkedResponse(self.payload)


def _write_synthetic_scale_onnx(path: Path, *, dim_f: int, dim_t: int, scale: float) -> Path:
    import struct

    def varint(v: int) -> bytes:
        out = bytearray()
        while True:
            b = v & 0x7F
            v >>= 7
            if v:
                out.append(b | 0x80)
            else:
                out.append(b)
                return bytes(out)

    def pbytes(f: int, d: bytes) -> bytes:
        return varint((f << 3) | 2) + varint(len(d)) + d

    def pvar(f: int, v: int) -> bytes:
        return varint(f << 3) + varint(v)

    def vinfo(name: str, shape: tuple[int, ...]) -> bytes:
        dims = b"".join(pbytes(1, pvar(1, d)) for d in shape)
        return pbytes(1, name.encode()) + pbytes(2, pbytes(1, pvar(1, 1) + pbytes(2, dims)))

    shape = (1, 4, dim_f, dim_t)
    init = pvar(2, 1) + pbytes(8, b"scale") + pbytes(9, struct.pack("<f", scale))
    node = pbytes(1, b"X") + pbytes(1, b"scale") + pbytes(2, b"Y") + pbytes(4, b"Mul")
    graph = (
        pbytes(1, node)
        + pbytes(2, b"scale_graph")
        + pbytes(5, init)
        + pbytes(11, vinfo("X", shape))
        + pbytes(12, vinfo("Y", shape))
    )
    path.write_bytes(pvar(1, 8) + pbytes(7, graph) + pbytes(8, pvar(2, 13)))
    return path


def _sample_song_ir() -> SongIR:
    return SongIR(
        duration_sec=0.5,
        sample_rate=48_000,
        language="en",
        bpm=120.0,
        voice=VoiceConfig(body=BodyMix(female=0.5, child=0.0)),
        phrases=[
            Phrase(
                t0_sec=0.1,
                notes=[
                    SungNote(
                        midi=60.0,
                        beats=0.3,
                        syl=Syllable(text="la", onset=[Segment(ipa="l")], nucleus=Segment(ipa="ɑ"), word_end=True, phrase_end=True),
                    )
                ],
            )
        ],
    )


class _FakeTTY(io.StringIO):
    def __init__(self, *, encoding: str = "utf-8") -> None:
        super().__init__()
        self._encoding = encoding

    @property
    def encoding(self) -> str:
        return self._encoding

    def isatty(self) -> bool:
        return True


def test_sanitize_text_strips_ansi_and_control_chars() -> None:
    raw = "\x1b[31mred\x1b[0m\x1b]0;title\x07song\r\n\x00name\x7f"
    cleaned = sanitize_text(raw)
    assert "\x1b" not in cleaned
    assert "[31m" not in cleaned
    assert "\x00" not in cleaned
    assert "\r" not in cleaned
    assert "\n" not in cleaned
    assert "red" in cleaned
    assert "song" in cleaned
    assert "name" in cleaned


def test_formatting_helpers() -> None:
    assert format_bytes(512) == "512 B"
    assert format_bytes(12_500) == "12.5 KB"
    assert format_bytes(66_762_490) == "66.8 MB"
    assert format_bytes(1_500_000_000) == "1.50 GB"

    assert format_duration(1.84) == "1.8s"
    assert format_duration(192.4) == "3m 12.4s"
    assert format_duration(3_665.0) == "1h 01m 05s"

    assert format_bitrate(192_000) == "192 kbps"
    assert format_bitrate(4_200_000) == "4.2 Mbps"
    assert format_db(-2.14) == "-2.1 dBFS"
    assert format_db(float("-inf")) == "-inf dBFS"
    assert format_hz(48_000) == "48.0 kHz"
    assert format_hz(44_100) == "44.1 kHz"
    assert format_hz(220.0) == "220.0 Hz"
    assert format_eta(None) == ""
    assert format_eta(0.4) == "ETA <1s"
    assert format_eta(75.0) == "ETA 1m 15s"


def test_progress_bar_tty_non_tty_quiet_and_exception() -> None:
    tty = _FakeTTY()
    with ProgressBar("Downloading", total=100.0, stream=tty, color=True, min_interval=0.0) as bar:
        bar.update(25.0)
        bar.update(100.0)
    tty_out = tty.getvalue()
    assert "\r" in tty_out
    assert "100.0%" in tty_out
    assert tty_out.endswith("\n")

    pipe = io.StringIO()
    with ProgressBar("Separating", total=4.0, unit="chunks", stream=pipe) as bar:
        bar.update(0.0)
        bar.update(1.0)
        bar.update(2.0)
        bar.update(3.0)
        bar.update(4.0)
    pipe_out = pipe.getvalue()
    assert "\r" not in pipe_out
    assert "\x1b" not in pipe_out
    assert "Separating: 100%" in pipe_out

    quiet_buf = _FakeTTY()
    with ProgressBar("Hidden", total=10.0, stream=quiet_buf, quiet=True) as bar:
        bar.update(5.0)
    assert quiet_buf.getvalue() == ""

    indet = _FakeTTY()
    with ProgressBar("Working", stream=indet, color=False, min_interval=0.0) as bar:
        bar.update(1.0, detail="step 1")
    assert "Working" in indet.getvalue()
    assert indet.getvalue().endswith("\n")

    err_tty = _FakeTTY()
    with pytest.raises(RuntimeError):
        with ProgressBar("Abort", total=10.0, stream=err_tty, min_interval=0.0) as bar:
            bar.update(3.0)
            raise RuntimeError("boom")
    assert err_tty.getvalue().endswith("\n")


def test_terminal_ui_sanitizes_and_styles() -> None:
    out = _FakeTTY()
    err = _FakeTTY()
    ui = TerminalUI(stdout=out, stderr=err, no_color=True)
    ui.section("Info\x1b[31m")
    ui.kv_block([("File", "track\x1b[32m.wav"), ("Length", "10.0s")])
    ui.step("step\nnext")
    assert "\x1b" not in out.getvalue()
    assert "\x1b" not in err.getvalue()
    assert ui.badge("installed") == "[installed]"


def test_run_streaming_subprocess_streams_and_times_out() -> None:
    lines: list[str] = []
    res = run_streaming_subprocess(
        [
            sys.executable,
            "-c",
            "import sys; print('line1', flush=True); print('err1', file=sys.stderr, flush=True); print('line2', flush=True)",
        ],
        stream="stdout",
        timeout_sec=5.0,
        on_line=lines.append,
    )
    assert res.returncode == 0
    assert lines == ["line1", "line2"]
    assert "err1" in res.other_output

    with pytest.raises(subprocess.TimeoutExpired):
        run_streaming_subprocess(
            [sys.executable, "-c", "import time; time.sleep(5)"],
            stream="stdout",
            timeout_sec=0.2,
        )


def test_cli_probe_and_ingest_show_metadata_and_progress(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mp4 = _make_synthetic_mp4(tmp_path / "sample.mp4", duration_sec=0.8)
    assert cli_main(["probe", str(mp4), "--no-color"]) == 0
    probe_out = capsys.readouterr().out
    assert "Media Info" in probe_out
    assert "64x64" in probe_out
    assert "25 fps" in probe_out

    work = tmp_path / "work"
    assert cli_main(["ingest", str(mp4), str(work), "--no-color"]) == 0
    captured = capsys.readouterr()
    assert "Ingest Output" in captured.out
    assert "Extracting audio" in captured.err
    assert "\r" not in captured.err

    # Quiet flag works both before and after subcommand.
    assert cli_main(["-q", "probe", str(mp4)]) == 0
    quiet_out = capsys.readouterr().out
    assert "64x64" in quiet_out
    assert "Media Info" not in quiet_out

    assert cli_main(["ingest", str(mp4), str(tmp_path / "work_q"), "-q"]) == 0
    q_cap = capsys.readouterr()
    assert "ingested " in q_cap.out
    assert q_cap.err == ""


def test_cli_models_download_progress_and_separate_stats(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    payload = b"MODEL_BYTES_" * 64
    spec = ModelSpec(
        model_id="cli-dl-test",
        filename="cli_dl_test.onnx",
        stage="separate",
        url="https://github.com/TRvlvr/model_repo/releases/download/tag/cli_dl_test.onnx",
        sha256=hashlib.sha256(payload).hexdigest(),
        size_bytes=len(payload),
        attribution="Test Author",
        license_note="MIT",
        usage_caveat="Test only",
        mdx=MdxNetParams(n_fft=512, hop_length=128, dim_f=256, dim_t=16),
    )
    monkeypatch.setitem(MODEL_REGISTRY, "cli-dl-test", spec)

    import chimera_cover.models as models_mod

    monkeypatch.setattr(
        models_mod,
        "_build_https_opener",
        lambda allowed_hosts: _FakeOpener(payload),
    )
    cache_dir = tmp_path / "models"
    assert cli_main(["models", "download", "cli-dl-test", "--models-dir", str(cache_dir), "--no-color"]) == 0
    dl_cap = capsys.readouterr()
    assert "Model Download" in dl_cap.out
    assert "Downloading cli-dl-test: 100%" in dl_cap.err

    # Verify prints short SHA prefix.
    assert cli_main(["models", "verify", "cli-dl-test", "--models-dir", str(cache_dir)]) == 0
    ver_out = capsys.readouterr().out
    assert spec.sha256[:12] in ver_out

    # Separate prints chunk progress and acoustic stem stats.
    sep_cache = tmp_path / "sep_models"
    sep_cache.mkdir(parents=True, exist_ok=True)
    sep_params = MdxNetParams(n_fft=512, hop_length=128, dim_f=256, dim_t=16, compensate=1.0)
    onnx_file = _write_synthetic_scale_onnx(
        sep_cache / "cli_sep_stats.onnx",
        dim_f=sep_params.dim_f,
        dim_t=sep_params.dim_t,
        scale=0.5,
    )
    onnx_bytes = onnx_file.read_bytes()
    monkeypatch.setitem(
        MODEL_REGISTRY,
        "cli-sep-stats",
        ModelSpec(
            model_id="cli-sep-stats",
            filename="cli_sep_stats.onnx",
            stage="separate",
            url="https://github.com/TRvlvr/model_repo/releases/download/tag/cli_sep_stats.onnx",
            sha256=hashlib.sha256(onnx_bytes).hexdigest(),
            size_bytes=len(onnx_bytes),
            attribution="Test",
            license_note="MIT",
            usage_caveat="Test",
            mdx=sep_params,
        ),
    )
    wav = _make_sine_wav(tmp_path / "mix.wav", sr=48_000, channels=2, duration_sec=0.4)
    assert (
        cli_main(
            [
                "separate",
                str(wav),
                str(tmp_path / "sep_work"),
                "--model",
                "cli-sep-stats",
                "--models-dir",
                str(sep_cache),
                "--no-color",
            ]
        )
        == 0
    )
    sep_cap = capsys.readouterr()
    assert "Stem Separation" in sep_cap.out
    assert "dBFS" in sep_cap.out
    assert "active" in sep_cap.out
    assert "Separating (cli-sep-stats): 100%" in sep_cap.err


def test_cli_render_song_and_render_ir_progress(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    ir = _sample_song_ir()
    ir_path = tmp_path / "song_ir.json"
    ir_path.write_text(json.dumps(ir.to_dict()), encoding="utf-8")
    out_wav = tmp_path / "out.wav"
    out_tele = tmp_path / "out.tele"
    req_path = tmp_path / "req.json"

    rc = cli_main(
        [
            "render-song",
            str(ir_path),
            str(out_wav),
            "--tele",
            str(out_tele),
            "--keep-request",
            str(req_path),
            "--no-color",
        ]
    )
    assert rc == 0
    cap = capsys.readouterr()
    assert "SongIR Summary" in cap.out
    assert "Render Output" in cap.out
    assert "CHTL v1" in cap.out
    assert "Synthesizing vocals: 100%" in cap.err

    out_wav2 = tmp_path / "out_ir.wav"
    assert cli_main(["render-ir", str(req_path), str(out_wav2), "--no-color"]) == 0
    cap2 = capsys.readouterr()
    assert "Render Output" in cap2.out
    assert "Synthesizing vocals: 100%" in cap2.err
    assert sf.info(out_wav2).samplerate == 48_000


def test_stage_progress_controller_and_cli_oserror_handling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out_buf = io.StringIO()
    err_buf = io.StringIO()
    ui = TerminalUI(stdout=out_buf, stderr=err_buf, no_color=True)

    with StageProgressController(
        ui,
        {
            "run": StageBarSpec(
                "Running stage",
                predicate=lambda msg: not msg.startswith("Skipping"),
            )
        },
    ) as progress:
        progress.on_stage("load", "Preparing")
        progress.on_stage("run", "Skipping empty")
        assert not progress.is_active
        progress.on_stage("run", "Running")
        assert progress.is_active
        progress.on_progress("run", 1, 2)
        progress.on_progress("run", 2, 2)
        assert not progress.is_active

    err_text = err_buf.getvalue()
    assert "Preparing" in err_text
    assert "Skipping empty" in err_text
    assert "Running stage: 100%" in err_text

    # Unfinished bar closes cleanly on exception and writes newline on TTY.
    tty_err = _FakeTTY()
    tty_ui = TerminalUI(stdout=io.StringIO(), stderr=tty_err, no_color=True)
    with pytest.raises(RuntimeError, match="boom"):
        with StageProgressController(tty_ui, {"work": StageBarSpec("Working")}) as progress:
            progress.on_stage("work", "Go")
            progress.on_progress("work", 1, 4)
            raise RuntimeError("boom")
    assert tty_err.getvalue().endswith("\n")

    # Top-level CLI main catches PermissionError / OSError cleanly without traceback.
    import chimera_cover.cli.media as cli_media

    monkeypatch.setattr(cli_media, "probe_media", lambda _p: (_ for _ in ()).throw(PermissionError("denied")))
    rc = cli_main(["probe", str(tmp_path / "blocked.wav")])
    assert rc == 1
    assert "error: denied" in capsys.readouterr().err
