"""Offline tests for pinned model manifest, HTTPS security checks, and verification."""

from __future__ import annotations

import hashlib
import io
import os
import stat
import urllib.request
from pathlib import Path

import pytest

from chimera_cover.cli import main as cli_main
from chimera_cover.models import (
    ALLOWED_DOWNLOAD_HOSTS,
    MAX_REDIRECTS,
    MODEL_REGISTRY,
    MdxNetParams,
    ModelError,
    ModelSpec,
    _SafeRedirectHandler,
    download_model,
    list_models,
    model_local_status,
    validate_download_url,
    verify_model,
)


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
        self.calls = 0

    def open(self, request, timeout: float = 30.0):
        self.calls += 1
        return _ChunkedResponse(self.payload)


def test_manifest_specs_are_valid() -> None:
    specs = list_models()
    assert len(specs) >= 3
    for spec in specs:
        validate_download_url(spec.url, ALLOWED_DOWNLOAD_HOSTS)
        assert len(spec.sha256) == 64
        int(spec.sha256, 16)
        assert spec.sha256 == spec.sha256.lower()
        assert spec.size_bytes > 0
        assert spec.stage in ("separate", "dereverb")
        assert spec.attribution.strip()
        assert spec.license_note.strip()
        assert spec.usage_caveat.strip()
        assert spec.mdx.n_fft % 2 == 0
        assert 0 < spec.mdx.dim_f <= spec.mdx.n_fft // 2 + 1
        chunk_size = spec.mdx.hop_length * (spec.mdx.dim_t - 1)
        assert chunk_size > spec.mdx.n_fft


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://github.com/TRvlvr/model_repo/releases/download/tag/model.onnx",
        "file:///etc/passwd",
        "https://evil.example/model.onnx",
        "https://127.0.0.1/model.onnx",
        "https://169.254.169.254/latest/meta-data",
        "https://user:pass@github.com/model.onnx",
        "https://github.com:8443/model.onnx",
        "https://github.com/model.onnx\x00",
    ],
)
def test_validate_download_url_blocks_unsafe_urls(bad_url: str) -> None:
    with pytest.raises(ModelError):
        validate_download_url(bad_url)


def test_redirect_handler_blocks_downgrade_untrusted_host_and_loops() -> None:
    handler = _SafeRedirectHandler(ALLOWED_DOWNLOAD_HOSTS)
    req = urllib.request.Request(
        "https://github.com/TRvlvr/model_repo/releases/download/tag/a.onnx",
        headers={"Authorization": "Bearer secret", "Cookie": "sid=1"},
    )
    fp = io.BytesIO(b"")

    for bad_target in (
        "http://objects.githubusercontent.com/a.onnx",
        "https://169.254.169.254/a.onnx",
        "https://evil.example/a.onnx",
    ):
        with pytest.raises(ModelError):
            handler.redirect_request(req, fp, 302, "Found", {}, bad_target)

    valid_target = "https://release-assets.githubusercontent.com/asset.onnx"
    cur = req
    for _ in range(MAX_REDIRECTS):
        cur = handler.redirect_request(cur, fp, 302, "Found", {}, valid_target)
        assert cur is not None
        assert "Authorization" not in cur.headers
        assert "Cookie" not in cur.headers
        assert "Authorization" not in cur.unredirected_hdrs
        assert "Cookie" not in cur.unredirected_hdrs

    with pytest.raises(ModelError, match="maximum redirect"):
        handler.redirect_request(cur, fp, 302, "Found", {}, valid_target)


def test_download_verify_idempotency_and_corrupt_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = b"ONNX_SYNTHETIC_WEIGHTS_PAYLOAD" * 32
    spec = ModelSpec(
        model_id="test-mdx",
        filename="test_mdx.onnx",
        stage="separate",
        url="https://github.com/TRvlvr/model_repo/releases/download/tag/test_mdx.onnx",
        sha256=hashlib.sha256(payload).hexdigest(),
        size_bytes=len(payload),
        attribution="Test Attribution",
        license_note="MIT",
        usage_caveat="Synthetic test fixture",
        mdx=MdxNetParams(n_fft=512, hop_length=128, dim_f=256, dim_t=16),
    )
    monkeypatch.setitem(MODEL_REGISTRY, "test-mdx", spec)

    cache_dir = tmp_path / "models"
    opener = _FakeOpener(payload)
    dl_updates: list[tuple[int, int]] = []
    dl_statuses: list[str] = []
    dest = download_model(
        "test-mdx",
        models_dir=cache_dir,
        _opener=opener,  # type: ignore[arg-type]
        on_progress=lambda d, t: dl_updates.append((d, t)),
        on_status=dl_statuses.append,
    )
    assert dest == cache_dir.resolve() / "test_mdx.onnx"
    assert dest.is_file()
    assert stat.S_IMODE(dest.stat().st_mode) == 0o644
    assert [p.name for p in cache_dir.iterdir()] == ["test_mdx.onnx"]
    assert opener.calls == 1
    assert dl_statuses == ["downloading"]
    assert dl_updates[0] == (0, len(payload))
    assert dl_updates[-1] == (len(payload), len(payload))

    # Second call without --force verifies locally and skips network.
    ver_updates: list[tuple[int, int]] = []
    ver_statuses: list[str] = []
    dest2 = download_model(
        "test-mdx",
        models_dir=cache_dir,
        _opener=opener,  # type: ignore[arg-type]
        on_progress=lambda d, t: ver_updates.append((d, t)),
        on_status=ver_statuses.append,
    )
    assert dest2 == dest
    assert opener.calls == 1
    assert ver_statuses == ["verifying_cached"]
    assert ver_updates[-1] == (len(payload), len(payload))

    # Mismatched SHA-256 must fail and clean up any temp files.
    bad_dir = tmp_path / "models_bad_hash"
    bad_payload = b"X" * len(payload)
    with pytest.raises(ModelError, match="SHA-256 mismatch"):
        download_model(
            "test-mdx",
            models_dir=bad_dir,
            _opener=_FakeOpener(bad_payload),  # type: ignore[arg-type]
        )
    assert list(bad_dir.iterdir()) == []

    # Oversized payload must abort mid-stream and clean up temp files.
    over_dir = tmp_path / "models_oversize"
    with pytest.raises(ModelError, match="exceeded expected size"):
        download_model(
            "test-mdx",
            models_dir=over_dir,
            _opener=_FakeOpener(payload + b"extra"),  # type: ignore[arg-type]
        )
    assert list(over_dir.iterdir()) == []


def test_verify_model_rejects_missing_tampered_and_symlink(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = b"VALID_MODEL_BYTES" * 16
    spec = ModelSpec(
        model_id="test-verify",
        filename="test_verify.onnx",
        stage="separate",
        url="https://github.com/TRvlvr/model_repo/releases/download/tag/test_verify.onnx",
        sha256=hashlib.sha256(payload).hexdigest(),
        size_bytes=len(payload),
        attribution="Test",
        license_note="MIT",
        usage_caveat="Test",
        mdx=MdxNetParams(n_fft=512, hop_length=128, dim_f=256, dim_t=16),
    )
    monkeypatch.setitem(MODEL_REGISTRY, "test-verify", spec)

    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    assert model_local_status("test-verify", models_dir=cache_dir)[0] == "missing"
    with pytest.raises(ModelError, match="not installed"):
        verify_model("test-verify", models_dir=cache_dir)

    target = cache_dir / "test_verify.onnx"
    tampered = bytearray(payload)
    tampered[0] ^= 0xFF
    target.write_bytes(bytes(tampered))
    assert model_local_status("test-verify", models_dir=cache_dir)[0] == "corrupt"
    with pytest.raises(ModelError, match="SHA-256 mismatch"):
        verify_model("test-verify", models_dir=cache_dir)

    target.unlink()
    real_file = tmp_path / "elsewhere.onnx"
    real_file.write_bytes(payload)
    os.symlink(real_file, target)
    assert model_local_status("test-verify", models_dir=cache_dir)[0] == "corrupt"
    with pytest.raises(ModelError, match="symlink"):
        verify_model("test-verify", models_dir=cache_dir)


def test_cli_models_list_and_verify(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cache_dir = tmp_path / "cli_models"
    assert cli_main(["models", "list", "--models-dir", str(cache_dir)]) == 0
    out = capsys.readouterr().out
    assert "uvr-mdx-voc-ft" in out
    assert "foxjoy-reverb-hq" in out

    assert cli_main(["models", "verify", "--models-dir", str(cache_dir)]) == 0
    assert "no models installed" in capsys.readouterr().out

    assert cli_main(["models", "verify", "uvr-mdx-voc-ft", "--models-dir", str(cache_dir)]) == 1
