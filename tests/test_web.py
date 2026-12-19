"""Security, workspace, streaming, job-runner, and API tests for Web Studio backend."""

from __future__ import annotations

import io
import json
import os
import posixpath
import re
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from chimera_cover.analyze import VocalAnalysis, save_vocal_analysis
from chimera_cover.cli import build_parser
from chimera_cover.cli.web import build_web_config
from chimera_cover.ir import BodyMix, FrameTracks, Phrase, Segment, SongIR, SungNote, Syllable, VoiceConfig, WordSpan, save_song_ir
from chimera_cover.pipeline import run_stage
from chimera_cover.web.server import WebConfig, create_app
from chimera_cover.web.workspace import MAX_LYRICS_BYTES, sanitize_upload_filename

_BASE_URL = "http://127.0.0.1:8765"


def _make_wav_bytes(duration_sec: float = 0.4, sr: int = 48_000, freq_hz: float = 440.0) -> bytes:
    t = np.arange(int(sr * duration_sec), dtype=np.float32) / float(sr)
    mono = 0.25 * np.sin(2.0 * np.pi * freq_hz * t)
    stereo = np.stack([mono, mono], axis=1)
    buf = io.BytesIO()
    sf.write(buf, stereo, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _authenticate(client: TestClient, app) -> str:
    launch_token = app.state.web.launch_token
    resp = client.get(f"/?token={launch_token}", follow_redirects=False)
    assert resp.status_code == 303
    assert resp.headers["location"] == "/"
    set_cookie = resp.headers.get("set-cookie", "")
    assert "httponly" in set_cookie.lower()
    assert "samesite=strict" in set_cookie.lower()

    sess = client.get("/api/session")
    assert sess.status_code == 200
    token = sess.json()["token"]
    assert isinstance(token, str) and len(token) >= 16
    return token


def test_web_config_validation() -> None:
    WebConfig().validate()
    with pytest.raises(ValueError, match="127.0.0.1"):
        WebConfig(host="0.0.0.0").validate()
    with pytest.raises(ValueError, match="port"):
        WebConfig(port=0).validate()
    with pytest.raises(ValueError, match="max_upload_mib"):
        WebConfig(max_upload_mib=0).validate()


def test_security_headers_host_origin_auth_and_traversal(tmp_path: Path) -> None:
    static_dir = tmp_path / "static"
    static_dir.mkdir()
    (static_dir / "app.js").write_text("console.log('ok');\n", encoding="utf-8")
    secret = tmp_path / "secret.txt"
    secret.write_text("secret", encoding="utf-8")

    app = create_app(WebConfig(work_dir=tmp_path / "work", static_dir=static_dir))
    with TestClient(app, base_url=_BASE_URL) as client:
        # Unauthenticated requests fail cleanly.
        assert client.get("/").status_code == 401
        assert client.get("/?token=wrong-token").status_code == 401
        assert client.get("/api/workspace").status_code == 401
        assert client.get("/api/session").status_code == 401

        # CDN doc endpoints disabled.
        assert client.get("/docs").status_code == 404
        assert client.get("/redoc").status_code == 404
        assert client.get("/openapi.json").status_code == 404

        # Host / Origin / Sec-Fetch-Site rejections.
        bad_host = client.get("/api/health", headers={"Host": "evil.example:8765"})
        assert bad_host.status_code == 403
        assert "default-src 'none'" in bad_host.headers["content-security-policy"]
        assert bad_host.headers["x-content-type-options"] == "nosniff"
        assert bad_host.headers["referrer-policy"] == "no-referrer"
        assert bad_host.headers["x-frame-options"] == "DENY"

        bad_origin = client.get("/api/health", headers={"Origin": "https://evil.example"})
        assert bad_origin.status_code == 403

        bad_sfs = client.get("/api/health", headers={"Sec-Fetch-Site": "cross-site"})
        assert bad_sfs.status_code == 403

        # Authenticate via 1-click launch URL.
        api_token = _authenticate(client, app)

        # Mutating endpoints require X-Chimera-Token.
        assert client.delete("/api/workspace").status_code == 403
        assert client.delete("/api/workspace", headers={"X-Chimera-Token": "wrong"}).status_code == 403

        # Strict CSP & no-store headers on API responses.
        ws = client.get("/api/workspace")
        assert ws.status_code == 200
        assert ws.headers["cache-control"] == "no-store"
        assert "script-src 'self'" in ws.headers["content-security-policy"]

        # Static asset serving & path traversal rejection.
        assert client.get("/static/app.js").status_code == 200
        assert client.get("/static/%2e%2e/secret.txt").status_code == 404

        # Upload a real synthetic WAV, then test artifact allowlist and symlink rejection.
        wav_bytes = _make_wav_bytes(0.25)
        up = client.put(
            "/api/workspace/media",
            content=wav_bytes,
            headers={"X-Chimera-Token": api_token, "X-Filename": "../../weird clip.wav"},
        )
        assert up.status_code == 200
        run_dir = app.state.web.workspace.active_run_dir
        assert run_dir is not None
        (run_dir / "cover.wav").symlink_to(secret)

        assert client.get("/api/workspace/artifacts/.pipeline_cache.json").status_code == 404
        assert client.get("/api/workspace/artifacts/..%2fsecret.txt").status_code == 404
        assert client.get("/api/workspace/artifacts/cover.wav").status_code == 404

        # Disallowed host-path config fields and unknown knobs are rejected with 400.
        assert client.post(
            "/api/jobs",
            json={"kind": "prepare", "prepare": {"lyrics_path": "/etc/passwd"}},
            headers={"X-Chimera-Token": api_token},
        ).status_code == 400
        assert client.post(
            "/api/jobs",
            json={"kind": "remix", "remix": {"mix": {"bogus_knob": 1.0}}},
            headers={"X-Chimera-Token": api_token},
        ).status_code == 400


def test_streaming_upload_cap_replacement_and_ephemeral_cleanup(tmp_path: Path) -> None:
    assert sanitize_upload_filename("../dir/My Song (4K).MP4") == "My_Song_4K.mp4"
    assert sanitize_upload_filename("..") == "media.bin"

    # Ephemeral workspace cleans up automatically on shutdown.
    app = create_app(WebConfig(max_upload_mib=1))
    ephemeral_root = app.state.web.workspace.root_dir
    assert ephemeral_root.is_dir()

    with TestClient(app, base_url=_BASE_URL) as client:
        token = _authenticate(client, app)

        # Oversized Content-Length -> 413 without leaving run dirs behind.
        too_big = b"0" * (1024 * 1024 + 64)
        over = client.put(
            "/api/workspace/media",
            content=too_big,
            headers={"X-Chimera-Token": token, "X-Filename": "huge.wav"},
        )
        assert over.status_code == 413
        assert list(ephemeral_root.iterdir()) == []

        # Chunked upload without Content-Length exceeding cap -> 413.
        def _chunk_stream():
            chunk = b"x" * 262_144
            for _ in range(5):
                yield chunk

        over_stream = client.put(
            "/api/workspace/media",
            content=_chunk_stream(),
            headers={"X-Chimera-Token": token, "X-Filename": "stream_huge.wav"},
        )
        assert over_stream.status_code == 413
        assert list(ephemeral_root.iterdir()) == []

        # Valid upload #1 -> #2 replaces #1.
        wav1 = _make_wav_bytes(0.2)
        res1 = client.put(
            "/api/workspace/media",
            content=wav1,
            headers={"X-Chimera-Token": token, "X-Filename": "first.wav"},
        )
        assert res1.status_code == 200
        run_id_1 = res1.json()["workspace"]["run_id"]
        assert (ephemeral_root / run_id_1).is_dir()

        res2 = client.put(
            "/api/workspace/media",
            content=wav1,
            headers={"X-Chimera-Token": token, "X-Filename": "second.wav"},
        )
        assert res2.status_code == 200
        run_id_2 = res2.json()["workspace"]["run_id"]
        assert run_id_2 != run_id_1
        assert not (ephemeral_root / run_id_1).exists()
        assert (ephemeral_root / run_id_2).is_dir()

        # Delete clears active run.
        cleared = client.delete("/api/workspace", headers={"X-Chimera-Token": token})
        assert cleared.status_code == 200
        assert cleared.json()["has_media"] is False
        assert not (ephemeral_root / run_id_2).exists()

    assert not ephemeral_root.exists()

    # Persistent --work-dir survives shutdown and restores active run.
    persist_root = tmp_path / "persist"
    app_p1 = create_app(WebConfig(work_dir=persist_root))
    with TestClient(app_p1, base_url=_BASE_URL) as client:
        tok = _authenticate(client, app_p1)
        up = client.put(
            "/api/workspace/media",
            content=_make_wav_bytes(0.2),
            headers={"X-Chimera-Token": tok, "X-Filename": "keep.wav"},
        )
        assert up.status_code == 200
        kept_run_id = up.json()["workspace"]["run_id"]

    assert persist_root.is_dir()
    app_p2 = create_app(WebConfig(work_dir=persist_root))
    with TestClient(app_p2, base_url=_BASE_URL) as client:
        _authenticate(client, app_p2)
        ws = client.get("/api/workspace").json()
        assert ws["run_id"] == kept_run_id
        assert ws["has_media"] is True


def test_http_206_range_streaming_and_download(tmp_path: Path) -> None:
    app = create_app(WebConfig(work_dir=tmp_path / "work"))
    with TestClient(app, base_url=_BASE_URL) as client:
        token = _authenticate(client, app)
        assert client.get("/api/workspace/media").status_code == 404

        wav = _make_wav_bytes(0.3)
        up = client.put(
            "/api/workspace/media",
            content=wav,
            headers={"X-Chimera-Token": token, "X-Filename": "song.wav"},
        )
        assert up.status_code == 200
        # Upload only probes media_info.json; ingest remains pending until audio_48k.wav is extracted.
        ingest_stage = next(s for s in up.json()["workspace"]["stages"] if s["id"] == "ingest")
        assert ingest_stage["status"] == "pending"

        media_full = client.get("/api/workspace/media")
        assert media_full.status_code == 200
        assert media_full.headers["content-type"] == "audio/wav"
        assert media_full.content == wav

        media_range = client.get("/api/workspace/media", headers={"Range": "bytes=0-15"})
        assert media_range.status_code == 206
        assert media_range.content == wav[:16]

        media_dl = client.get("/api/workspace/media?download=1")
        assert media_dl.status_code == 200
        assert media_dl.headers["content-disposition"] == 'attachment; filename="song.wav"'

        run_dir = app.state.web.workspace.active_run_dir
        assert run_dir is not None
        cover_path = run_dir / "cover.wav"
        cover_path.write_bytes(wav)
        total = len(wav)

        full = client.get("/api/workspace/artifacts/cover.wav")
        assert full.status_code == 200
        assert full.headers["accept-ranges"] == "bytes"
        assert full.content == wav

        r1 = client.get("/api/workspace/artifacts/cover.wav", headers={"Range": "bytes=0-15"})
        assert r1.status_code == 206
        assert r1.headers["content-range"] == f"bytes 0-15/{total}"
        assert r1.content == wav[:16]

        r2 = client.get("/api/workspace/artifacts/cover.wav", headers={"Range": "bytes=16-"})
        assert r2.status_code == 206
        assert r2.headers["content-range"] == f"bytes 16-{total - 1}/{total}"
        assert r2.content == wav[16:]

        r3 = client.get("/api/workspace/artifacts/cover.wav", headers={"Range": "bytes=-16"})
        assert r3.status_code == 206
        assert r3.headers["content-range"] == f"bytes {total - 16}-{total - 1}/{total}"
        assert r3.content == wav[-16:]

        for bad_range in ("bytes=9999999-", "bytes=5-2", "bytes=0-1,2-3"):
            r_bad = client.get("/api/workspace/artifacts/cover.wav", headers={"Range": bad_range})
            assert r_bad.status_code == 416
            assert r_bad.headers["content-range"] == f"bytes */{total}"

        dl = client.get("/api/workspace/artifacts/cover.wav?download=1")
        assert dl.status_code == 200
        assert dl.headers["content-disposition"] == 'attachment; filename="cover.wav"'


def test_lyrics_timeline_mp4_stale_models_preflight_and_notices(tmp_path: Path) -> None:
    app = create_app(WebConfig(work_dir=tmp_path / "work", models_dir=tmp_path / "models"))
    with TestClient(app, base_url=_BASE_URL) as client:
        token = _authenticate(client, app)
        wav = _make_wav_bytes(0.5, freq_hz=440.0)
        assert client.put(
            "/api/workspace/media",
            content=wav,
            headers={"X-Chimera-Token": token, "X-Filename": "clip.wav"},
        ).status_code == 200

        run_dir = app.state.web.workspace.active_run_dir
        assert run_dir is not None

        # Lyrics read/write & byte limit.
        assert client.get("/api/workspace/lyrics").json()["exists"] is False
        put_lyr = client.put(
            "/api/workspace/lyrics",
            json={"text": "la ah\n"},
            headers={"X-Chimera-Token": token},
        )
        assert put_lyr.status_code == 200
        assert put_lyr.json()["text"] == "la ah\n"
        too_long = client.put(
            "/api/workspace/lyrics",
            json={"text": "a" * (MAX_LYRICS_BYTES + 1)},
            headers={"X-Chimera-Token": token},
        )
        assert too_long.status_code == 400

        # Timeline data with SongIR + VocalAnalysis + cover.wav.
        (run_dir / "cover.wav").write_bytes(wav)
        analysis = VocalAnalysis(
            source_path=str(run_dir / "vocals.wav"),
            duration_sec=0.5,
            frames=FrameTracks(hop_samples=480, f0_hz=[440.0] * 50),
        )
        save_vocal_analysis(analysis, run_dir / "vocal_analysis.json")
        song_ir = SongIR(
            duration_sec=0.5,
            language="en",
            voice=VoiceConfig(body=BodyMix(female=0.5, child=0.0), epilarynx=0.7),
            phrases=[
                Phrase(
                    t0_sec=0.05,
                    vibrato_cents=25.0,
                    notes=[
                        SungNote(
                            midi=69.0,
                            beats=0.2,
                            syl=Syllable(text="la", onset=[], nucleus=Segment(ipa="a"), coda=[]),
                        )
                    ],
                )
            ],
            words=[WordSpan(text="la", start_sec=0.05, end_sec=0.25)],
            frames=FrameTracks(hop_samples=480, f0_hz=[440.0] * 50),
        )
        save_song_ir(song_ir, run_dir / "song_ir.json")

        tl = client.get("/api/workspace/timeline").json()
        assert tl["words"][0]["note_name"] == "A4"
        assert tl["phrases"][0]["notes"][0]["note_name"] == "A4"
        assert len(tl["chimera_f0"]) > 0
        assert len(tl["original_f0"]) > 0
        assert len(tl["waveform_peaks"]) > 0
        assert all(0.0 <= p <= 1.0 for p in tl["waveform_peaks"])

        # mp4_stale detection when media_info reports video stream.
        media_info_path = run_dir / "media_info.json"
        mi = json.loads(media_info_path.read_text(encoding="utf-8"))
        mi["has_video"] = True
        media_info_path.write_text(json.dumps(mi), encoding="utf-8")

        cover_mp4 = run_dir / "cover.mp4"
        cover_mp4.write_bytes(b"mp4-old")
        now = time.time()
        os.utime(cover_mp4, (now - 20.0, now - 20.0))
        os.utime(run_dir / "cover.wav", (now, now))
        assert client.get("/api/workspace").json()["mp4_stale"] is True

        os.utime(cover_mp4, (now + 10.0, now + 10.0))
        assert client.get("/api/workspace").json()["mp4_stale"] is False

        # Models, preflight, notices.
        models_resp = client.get("/api/models").json()["models"]
        assert any(m["model_id"] == "uvr-mdx-voc-ft" for m in models_resp)
        assert client.post(
            "/api/models/unknown-model/download",
            headers={"X-Chimera-Token": token},
        ).status_code == 404
        assert client.post(
            "/api/models/unknown-model/verify",
            headers={"X-Chimera-Token": token},
        ).status_code == 404

        pf = client.post(
            "/api/preflight",
            json={"kind": "cover"},
            headers={"X-Chimera-Token": token},
        )
        assert pf.status_code == 200
        assert pf.json()["ok"] is False
        assert "uvr-mdx-voc-ft" in pf.json()["missing_models"]

        notices = client.get("/api/notices").json()
        primary_names = {c["name"] for c in notices["primary_credits"]}
        assert "CHIMERA" in primary_names
        assert "Jameson Hodge" in json.dumps(notices)
        assert "MUSDB18" in notices["models_and_licenses_text"]


def test_real_subprocess_remix_job_and_sse_stream(tmp_path: Path) -> None:
    app = create_app(WebConfig(work_dir=tmp_path / "work"))
    with TestClient(app, base_url=_BASE_URL) as client:
        token = _authenticate(client, app)
        wav = _make_wav_bytes(0.6)
        assert client.put(
            "/api/workspace/media",
            content=wav,
            headers={"X-Chimera-Token": token, "X-Filename": "mix_src.wav"},
        ).status_code == 200

        run_dir = app.state.web.workspace.active_run_dir
        assert run_dir is not None
        (run_dir / "chimera_dry.wav").write_bytes(wav)
        (run_dir / "instrumental.wav").write_bytes(_make_wav_bytes(0.6, freq_hz=220.0))

        sub = client.post(
            "/api/jobs",
            json={"kind": "remix", "remix": {"mix": {"vocal_gain_db": 1.0}, "remux_video": False}},
            headers={"X-Chimera-Token": token},
        )
        assert sub.status_code == 202
        job_id = sub.json()["job_id"]

        events: list[str] = []
        with client.stream("GET", f"/api/jobs/{job_id}/events") as sse:
            assert sse.status_code == 200
            for line in sse.iter_lines():
                if line.startswith("event:"):
                    events.append(line.split(":", 1)[1].strip())

        snap = client.get(f"/api/jobs/{job_id}").json()
        assert snap["status"] == "done"
        assert "done" in events
        assert (run_dir / "cover.wav").is_file()


def test_job_concurrency_guard_and_process_group_cancel(tmp_path: Path) -> None:
    worker_script = tmp_path / "sleep_worker.py"
    worker_script.write_text(
        "import json, sys, time\n"
        "print('__CHIMERA_JOB_EVENT__:' + json.dumps({'kind': 'stage_start', 'stage': 'separate', 'message': 'Working'}), flush=True)\n"
        "time.sleep(30)\n",
        encoding="utf-8",
    )
    app = create_app(
        WebConfig(work_dir=tmp_path / "work"),
        _worker_cmd_factory=lambda _req_path: [sys.executable, str(worker_script)],
    )
    with TestClient(app, base_url=_BASE_URL) as client:
        token = _authenticate(client, app)
        assert client.put(
            "/api/workspace/media",
            content=_make_wav_bytes(0.2),
            headers={"X-Chimera-Token": token, "X-Filename": "clip.wav"},
        ).status_code == 200

        job1 = client.post(
            "/api/jobs",
            json={"kind": "prepare"},
            headers={"X-Chimera-Token": token},
        )
        assert job1.status_code == 202
        job1_id = job1.json()["job_id"]

        # Overlapping ML or mix jobs and media replacement are rejected with 409.
        assert client.post(
            "/api/jobs",
            json={"kind": "prepare"},
            headers={"X-Chimera-Token": token},
        ).status_code == 409
        assert client.post(
            "/api/jobs",
            json={"kind": "remix"},
            headers={"X-Chimera-Token": token},
        ).status_code == 409
        assert client.put(
            "/api/workspace/media",
            content=_make_wav_bytes(0.2),
            headers={"X-Chimera-Token": token, "X-Filename": "other.wav"},
        ).status_code == 409
        assert client.delete("/api/workspace", headers={"X-Chimera-Token": token}).status_code == 409

        t0 = time.monotonic()
        cancelled = client.post(
            f"/api/jobs/{job1_id}/cancel",
            headers={"X-Chimera-Token": token},
        )
        elapsed = time.monotonic() - t0
        assert cancelled.status_code == 200
        assert cancelled.json()["status"] == "cancelled"
        assert elapsed < 5.0


def test_run_stage_ingest_only_and_cli_web_args(tmp_path: Path) -> None:
    src_wav = tmp_path / "src.wav"
    src_wav.write_bytes(_make_wav_bytes(0.25))
    work_dir = tmp_path / "stage_work"
    res = run_stage(src_wav, work_dir, "ingest", isolate_stages=False)
    assert res.target_stage == "ingest"
    assert (work_dir / "audio_48k.wav").is_file()
    assert (work_dir / "media_info.json").is_file()
    assert not (work_dir / "vocals.wav").exists()

    parser = build_parser()
    args = parser.parse_args(["web", "--port", "9001", "--max-upload-mib", "2048", "--open"])
    cfg = build_web_config(args)
    assert cfg.host == "127.0.0.1"
    assert cfg.port == 9001
    assert cfg.max_upload_mib == 2048
    assert args.open is True


def test_frontend_static_assets_csp_and_dom_safety(tmp_path: Path) -> None:
    app = create_app(WebConfig(work_dir=tmp_path / "work"))
    static_dir = Path(app.state.web.config.static_dir or (Path(__file__).resolve().parents[1] / "src/chimera_cover/web/static"))
    assert static_dir.is_dir()

    with TestClient(app, base_url=_BASE_URL) as client:
        _authenticate(client, app)

        index_resp = client.get("/")
        assert index_resp.status_code == 200
        html = index_resp.text
        assert "Chimera Studio" in html
        assert "CHIMERA" in html
        assert "Jameson Hodge" in html
        assert "Frontend UI arrives in Step 7b" not in html
        assert "default-src 'none'" in index_resp.headers["content-security-policy"]
        assert "script-src 'self'" in index_resp.headers["content-security-policy"]
        assert "style-src 'self'" in index_resp.headers["content-security-policy"]
        assert index_resp.headers["cache-control"] == "no-store"

        # Collect static asset URLs from index.html and follow relative ES module imports recursively.
        pending = set(re.findall(r"""(?:src|href)=["'](/static/[^"']+)["']""", html))
        assert "/static/app.js" in pending
        assert "/static/app.css" in pending
        assert "/static/icon.svg" in pending
        visited: set[str] = set()

        while pending:
            url_path = pending.pop()
            if url_path in visited:
                continue
            visited.add(url_path)
            asset_resp = client.get(url_path)
            assert asset_resp.status_code == 200, f"failed to fetch {url_path}"
            assert asset_resp.headers["cache-control"] == "no-store"
            ctype = asset_resp.headers["content-type"]
            if url_path.endswith(".js"):
                assert "javascript" in ctype
                base_dir = posixpath.dirname(url_path)
                for rel in re.findall(r"""from\s+["'](\./[^"']+\.js)["']""", asset_resp.text):
                    pending.add(posixpath.normpath(posixpath.join(base_dir, rel)))
            elif url_path.endswith(".css"):
                assert "text/css" in ctype
            elif url_path.endswith(".svg"):
                assert "image/svg+xml" in ctype

        assert "/static/js/api.js" in visited
        assert "/static/js/stage_inspector.js" in visited
        assert "/static/js/ab_player.js" in visited
        assert "/static/js/waveform.js" in visited
        assert "/static/js/pitch_lyrics.js" in visited
        assert "/static/js/head_anatomy.js" in visited
        assert "/static/js/head_2d.js" in visited
        assert "/static/js/head_skins.js" in visited
        assert "/static/js/head_3d.js" in visited
        assert "/static/js/head_3d_gl.js" in visited
        assert "/static/js/head_3d_skins.js" in visited
        assert "/static/js/head_3d_tract.js" in visited

        # Synced playback stage hooks replace duplicate native media controls.
        assert 'id="view-selector"' in html
        assert 'data-view="head2d"' in html
        assert 'data-view="head3d"' in html
        assert 'id="stage-wave-canvas"' in html
        assert 'id="stage-head2d-wrap"' in html
        assert 'id="stage-head3d-wrap"' in html
        assert 'id="stage-sync-slot"' in html
        assert not re.search(r'<video\b[^>]*\bcontrols\b', html, re.IGNORECASE)
        assert not re.search(r'<audio\b[^>]*\bcontrols\b', html, re.IGNORECASE)
        assert "prefers-reduced-motion" in (static_dir / "app.css").read_text(encoding="utf-8")

    # Verify strict CSP and zero dangerous DOM sinks / external URLs across all static files.
    forbidden_sinks = (
        "innerHTML",
        "outerHTML",
        "insertAdjacentHTML",
        "document.write",
        "eval(",
        "new Function",
        'setAttribute("style"',
        "setAttribute('style'",
    )
    for path in sorted(static_dir.rglob("*")):
        if not path.is_file() or path.suffix not in (".html", ".css", ".js"):
            continue
        text = path.read_text(encoding="utf-8")
        assert "\u2014" not in text and "\u2013" not in text, f"em/en-dash in {path.name}"
        assert "http://" not in text and "https://" not in text, f"external URL in {path.name}"
        if path.suffix == ".html":
            assert not re.search(r"<script(?![^>]*\bsrc=)[^>]*>", text, re.IGNORECASE), f"inline script in {path.name}"
            assert not re.search(r"<style\b", text, re.IGNORECASE), f"inline style tag in {path.name}"
            assert not re.search(r"\sstyle\s*=", text, re.IGNORECASE), f"inline style attr in {path.name}"
            assert not re.search(r"\son[a-z]+\s*=", text, re.IGNORECASE), f"inline event attr in {path.name}"
        for sink in forbidden_sinks:
            assert sink not in text, f"forbidden sink {sink!r} in {path.name}"
