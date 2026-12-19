"""Tests for GET /api/workspace/anatomy, LRU caching, and per-source waveform peaks."""

from __future__ import annotations

import io
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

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
from chimera_cover.render import render_song_ir
from chimera_cover.web import anatomy as web_anatomy
from chimera_cover.web.server import WebConfig, create_app

_BASE_URL = "http://127.0.0.1:8765"


def _make_wav_bytes(duration_sec: float = 0.35, sr: int = 48_000, freq_hz: float = 440.0) -> bytes:
    t = np.arange(int(sr * duration_sec), dtype=np.float32) / float(sr)
    mono = 0.25 * np.sin(2.0 * np.pi * freq_hz * t)
    buf = io.BytesIO()
    sf.write(buf, np.stack([mono, mono], axis=1), sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _authenticate(client: TestClient, app) -> str:
    resp = client.get(f"/?token={app.state.web.launch_token}", follow_redirects=False)
    assert resp.status_code == 303
    return client.get("/api/session").json()["token"]


def _render_sample_run(run_dir: Path) -> Path:
    """Render a tiny synthetic SongIR with real CHTL v1 telemetry into run_dir."""
    song_ir = SongIR(
        language="en",
        duration_sec=0.35,
        sample_rate=48_000,
        voice=VoiceConfig(body=BodyMix(female=0.5, child=0.0), epilarynx=0.62),
        words=[WordSpan(text="la", start_sec=0.05, end_sec=0.30)],
        phrases=[
            Phrase(
                t0_sec=0.05,
                vibrato_cents=0.0,
                notes=[
                    SungNote(
                        midi=62.0,
                        beats=0.25,
                        syl=Syllable(
                            text="la",
                            onset=(Segment("l"),),
                            nucleus=Segment("ɑ"),
                            word_end=True,
                            phrase_end=True,
                        ),
                    )
                ],
            )
        ],
        frames=FrameTracks(hop_samples=480, f0_hz=[293.66] * 35, pressure_cmh2o=[9.0] * 35),
    )
    save_song_ir(song_ir, run_dir / "song_ir.json")
    tele_path = run_dir / "chimera.tele"
    render_song_ir(song_ir, run_dir / "chimera_dry.wav", tele_path=tele_path)
    return tele_path


def test_anatomy_endpoint_and_waveform_peaks_by_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = create_app(WebConfig(work_dir=tmp_path / "work"))
    with TestClient(app, base_url=_BASE_URL) as client:
        # Unauthenticated requests fail before touching the workspace.
        assert client.get("/api/workspace/anatomy").status_code == 401
        api_token = _authenticate(client, app)

        wav_bytes = _make_wav_bytes(0.35)
        up = client.put(
            "/api/workspace/media",
            content=wav_bytes,
            headers={"X-Chimera-Token": api_token, "X-Filename": "clip.wav"},
        )
        assert up.status_code == 200
        run_dir = app.state.web.workspace.active_run_dir
        assert run_dir is not None

        # Missing telemetry returns 404 while preserving strict security headers.
        missing = client.get("/api/workspace/anatomy")
        assert missing.status_code == 404
        assert missing.headers["cache-control"] == "no-store"
        assert "default-src 'none'" in missing.headers["content-security-policy"]

        # Symlinked telemetry outside the run directory must be rejected.
        outside_tele = tmp_path / "outside.tele"
        outside_tele.write_bytes(b"CHTL" + b"\x00" * 64)
        tele_path = run_dir / "chimera.tele"
        tele_path.symlink_to(outside_tele)
        assert client.get("/api/workspace/anatomy").status_code == 404
        tele_path.unlink()

        tele_path = _render_sample_run(run_dir)

        # Populate per-source WAVs plus a symlinked WAV that timeline must skip.
        (run_dir / "audio_48k.wav").write_bytes(wav_bytes)
        (run_dir / "cover.wav").write_bytes(_make_wav_bytes(0.35, freq_hz=330.0))
        outside_wav = tmp_path / "outside.wav"
        outside_wav.write_bytes(wav_bytes)
        (run_dir / "vocals.wav").symlink_to(outside_wav)

        tl = client.get("/api/workspace/timeline")
        assert tl.status_code == 200
        tl_json = tl.json()
        by_src = tl_json["waveform_peaks_by_source"]
        assert set(by_src.keys()) == {"original", "cover", "chimera_dry"}
        assert tl_json["waveform_peaks"] == by_src["cover"]
        assert "vocals" not in by_src

        # meta_only returns static landmarks, full-head neutral bounds, and configured epilarynx.
        meta_resp = client.get("/api/workspace/anatomy?meta_only=true")
        assert meta_resp.status_code == 200
        assert meta_resp.headers["cache-control"] == "no-store"
        meta = meta_resp.json()
        assert meta["version"] == 1
        assert meta["frames"] == []
        assert meta["airway"]["has_more"] is True
        assert meta["body"]["configured_epilarynx"] == pytest.approx(0.62)
        assert len(meta["static_geometry"]["palate"]) >= 2
        assert meta["static_geometry"]["bounds_cm"][0] < 0.0
        assert meta["static_geometry"]["bounds_cm"][1] < 0.0

        # Default response bundles 2D contours, 3D grid centerline, acoustics, and glottal scope.
        full_resp = client.get("/api/workspace/anatomy")
        assert full_resp.status_code == 200
        full = full_resp.json()
        assert len(full["frames"]) >= 5
        mid = full["frames"][len(full["frames"]) // 2]
        assert len(mid["artic"]) == 17
        assert len(mid["outer"]) >= 4 and len(mid["outer"]) % 2 == 0
        assert len(mid["ph_areas"]) == full["airway"]["n_ph"]
        assert len(mid["or_areas"]) == full["airway"]["n_or"]
        assert len(mid["pressure_rms"]) == full["airway"]["n_total"]
        assert len(mid["flow"]) == full["airway"]["n_total"]
        assert "grid_mid" in mid and len(mid["grid_mid"]) >= 2
        assert "glottal_area" in mid and len(mid["glottal_area"]) == full["airway"]["tele_scope"]

        # Opt-out flags shrink payloads cleanly while respecting time/fps windowing.
        slim_resp = client.get(
            "/api/workspace/anatomy?start_sec=0.08&end_sec=0.22&fps=20&include_grid=false&include_scope=false"
        )
        assert slim_resp.status_code == 200
        slim = slim_resp.json()
        assert slim["frames"]
        assert all(0.079 <= fr["t"] <= 0.221 for fr in slim["frames"])
        assert all("grid_mid" not in fr and "glottal_area" not in fr for fr in slim["frames"])

        assert client.get("/api/workspace/anatomy?start_sec=0.25&end_sec=0.10").status_code == 400

        # Verify LRU cache hit and automatic invalidation when chimera.tele mtime advances.
        real_run = web_anatomy.subprocess.run
        call_count = 0

        def _counting_run(*args, **kwargs):
            nonlocal call_count
            call_count += 1
            return real_run(*args, **kwargs)

        monkeypatch.setattr(web_anatomy.subprocess, "run", _counting_run)
        assert client.get("/api/workspace/anatomy?start_sec=0.05&end_sec=0.20&fps=15").status_code == 200
        assert client.get("/api/workspace/anatomy?start_sec=0.05&end_sec=0.20&fps=15").status_code == 200
        assert call_count == 1

        st = tele_path.stat()
        os.utime(tele_path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))
        assert client.get("/api/workspace/anatomy?start_sec=0.05&end_sec=0.20&fps=15").status_code == 200
        assert call_count == 2

        # Size guard rejects oversized telemetry before calling the Rust binary.
        monkeypatch.setattr(web_anatomy, "MAX_ANATOMY_TELE_BYTES", 64)
        assert client.get("/api/workspace/anatomy?meta_only=true").status_code == 400
