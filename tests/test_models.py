"""Offline tests for pinned model manifest, HTTPS security checks, and verification."""

from __future__ import annotations

import hashlib
import io
import os
import stat
import time
import urllib.request
from pathlib import Path

import pytest

from chimera_cover.cli import main as cli_main
from chimera_cover.models import (
    ALLOWED_DOWNLOAD_HOST_SUFFIXES,
    ALLOWED_DOWNLOAD_HOSTS,
    MAX_REDIRECTS,
    MODEL_REGISTRY,
    CtcAlignParams,
    MdxNetParams,
    ModelError,
    ModelFile,
    ModelSpec,
    _SafeRedirectHandler,
    clear_hash_cache,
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
    def __init__(self, payload: bytes | dict[str, bytes]) -> None:
        self.payload = payload
        self.calls = 0

    def open(self, request, timeout: float = 30.0):
        self.calls += 1
        if isinstance(self.payload, dict):
            return _ChunkedResponse(self.payload[request.full_url])
        return _ChunkedResponse(self.payload)


def test_manifest_specs_are_valid() -> None:
    import chimera_cover.models as models_mod
    import chimera_cover.models_catalog as catalog_mod

    assert models_mod.MODEL_REGISTRY is catalog_mod.MODEL_REGISTRY
    specs = list_models()
    assert len(specs) >= 11
    for spec in specs:
        assert spec.stage in ("separate", "lead", "dereverb", "align", "transcribe", "vad", "g2p")
        assert spec.total_size_bytes > 0
        if spec.is_bundle:
            assert spec.total_size_bytes == spec.size_bytes
        assert len(spec.manifest_sha256) == 64
        int(spec.manifest_sha256, 16)
        assert spec.manifest_sha256 == spec.manifest_sha256.lower()
        assert spec.attribution.strip()
        assert spec.license_note.strip()
        assert spec.usage_caveat.strip()

        files = spec.iter_files()
        assert len(files) >= 1
        for mf in files:
            validate_download_url(mf.url, ALLOWED_DOWNLOAD_HOSTS, ALLOWED_DOWNLOAD_HOST_SUFFIXES)
            assert len(mf.sha256) == 64
            int(mf.sha256, 16)
            assert mf.sha256 == mf.sha256.lower()
            assert mf.size_bytes > 0
            assert Path(mf.filename).suffix.lower() not in {".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle"}

        if spec.mdx is not None:
            assert spec.mdx.n_fft % 2 == 0
            assert 0 < spec.mdx.dim_f <= spec.mdx.n_fft // 2 + 1
            chunk_size = spec.mdx.hop_length * (spec.mdx.dim_t - 1)
            assert chunk_size > spec.mdx.n_fft
        if spec.ctc is not None:
            assert spec.is_bundle
            assert spec.ctc.language in ("en", "de")
            assert spec.ctc.sample_rate == 16_000
            names = {mf.filename for mf in files}
            assert {"config.json", "vocab.json", "model.safetensors"}.issubset(names)
        if spec.asr is not None:
            assert spec.is_bundle
            assert spec.asr.sample_rate == 16_000
            names = {mf.filename for mf in files}
            assert {"config.json", "generation_config.json", "preprocessor_config.json", "vocab.json", "model.safetensors"}.issubset(names)
        if spec.lexicon is not None:
            assert not spec.is_bundle
            assert spec.lexicon.language == "en"
            assert spec.lexicon.format == "cmudict"
            assert spec.filename.endswith(".dict")
        if spec.vad is not None:
            assert not spec.is_bundle
            assert spec.vad.sample_rate == 16_000
            assert spec.vad.window_samples == 512
            assert spec.vad.context_samples == 64
            assert spec.filename.endswith(".onnx")


@pytest.mark.parametrize(
    "good_url",
    [
        "https://huggingface.co/facebook/wav2vec2-base-960h/resolve/rev/model.safetensors",
        "https://us.aws.cdn.hf.co/repos/blob/model.safetensors",
        "https://cas-bridge.xethub.hf.co/xet/blob",
        "https://raw.githubusercontent.com/cmusphinx/cmudict/rev/cmudict.dict",
    ],
)
def test_validate_download_url_allows_huggingface_hosts(good_url: str) -> None:
    assert validate_download_url(good_url) == good_url


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://github.com/TRvlvr/model_repo/releases/download/tag/model.onnx",
        "http://huggingface.co/facebook/wav2vec2-base-960h/resolve/rev/model.safetensors",
        "file:///etc/passwd",
        "https://evil.example/model.onnx",
        "https://evil-cdn.hf.co/model.safetensors",
        "https://cdn.hf.co.evil.com/model.safetensors",
        "https://cdn.hf.co/model.safetensors",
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


def test_bundle_download_verify_idempotency_and_pickle_rejection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payloads = {
        "https://huggingface.co/test/repo/resolve/rev1/config.json": b'{"pad_token_id": 0}',
        "https://huggingface.co/test/repo/resolve/rev1/vocab.json": b'{"<pad>": 0, "A": 1}',
        "https://huggingface.co/test/repo/resolve/rev1/model.safetensors": b"SAFETENSORS_SYNTH_" * 16,
    }
    files = tuple(
        ModelFile(
            filename=url.rsplit("/", 1)[-1],
            url=url,
            sha256=hashlib.sha256(data).hexdigest(),
            size_bytes=len(data),
        )
        for url, data in payloads.items()
    )
    spec = ModelSpec(
        model_id="test-ctc-bundle",
        filename="test-ctc-bundle",
        stage="align",
        size_bytes=sum(len(d) for d in payloads.values()),
        attribution="Test",
        license_note="Apache-2.0",
        usage_caveat="Synthetic test bundle",
        ctc=CtcAlignParams(language="en", sample_rate=16_000, repo_id="test/repo", revision="rev1"),
        files=files,
    )
    monkeypatch.setitem(MODEL_REGISTRY, "test-ctc-bundle", spec)

    cache_dir = tmp_path / "bundle_models"
    opener = _FakeOpener(payloads)
    dl_updates: list[tuple[int, int]] = []
    dl_statuses: list[str] = []
    bundle_dir = download_model(
        "test-ctc-bundle",
        models_dir=cache_dir,
        _opener=opener,  # type: ignore[arg-type]
        on_progress=lambda d, t: dl_updates.append((d, t)),
        on_status=dl_statuses.append,
    )
    assert bundle_dir == cache_dir.resolve() / "test-ctc-bundle"
    assert bundle_dir.is_dir()
    assert opener.calls == 3
    assert dl_statuses == ["downloading"]
    assert dl_updates[0] == (0, spec.total_size_bytes)
    assert dl_updates[-1] == (spec.total_size_bytes, spec.total_size_bytes)
    assert model_local_status("test-ctc-bundle", models_dir=cache_dir)[0] == "installed"
    for mf in files:
        fpath = bundle_dir / mf.filename
        assert fpath.is_file()
        assert stat.S_IMODE(fpath.stat().st_mode) == 0o644

    # Cached bundle skips network on subsequent call without --force.
    ver_statuses: list[str] = []
    ver_updates: list[tuple[int, int]] = []
    bundle_dir2 = download_model(
        "test-ctc-bundle",
        models_dir=cache_dir,
        _opener=opener,  # type: ignore[arg-type]
        on_progress=lambda d, t: ver_updates.append((d, t)),
        on_status=ver_statuses.append,
    )
    assert bundle_dir2 == bundle_dir
    assert opener.calls == 3
    assert ver_statuses == ["verifying_cached"]
    assert ver_updates[-1] == (spec.total_size_bytes, spec.total_size_bytes)

    # Presence of any pickle weight file inside bundle must be rejected.
    pickle_file = bundle_dir / "pytorch_model.bin"
    pickle_file.write_bytes(b"unsafe")
    assert model_local_status("test-ctc-bundle", models_dir=cache_dir)[0] == "corrupt"
    with pytest.raises(ModelError, match="pickle"):
        verify_model("test-ctc-bundle", models_dir=cache_dir)
    pickle_file.unlink()

    # Tampering with a bundle file fails SHA-256 verification.
    vocab_file = bundle_dir / "vocab.json"
    vocab_file.write_bytes(b"X" * len(payloads["https://huggingface.co/test/repo/resolve/rev1/vocab.json"]))
    assert model_local_status("test-ctc-bundle", models_dir=cache_dir)[0] == "corrupt"
    with pytest.raises(ModelError, match="SHA-256 mismatch"):
        verify_model("test-ctc-bundle", models_dir=cache_dir)

    # Replacing a bundle file with a symlink fails verification.
    vocab_file.unlink()
    outside = tmp_path / "outside_vocab.json"
    outside.write_bytes(payloads["https://huggingface.co/test/repo/resolve/rev1/vocab.json"])
    os.symlink(outside, vocab_file)
    assert model_local_status("test-ctc-bundle", models_dir=cache_dir)[0] == "corrupt"
    with pytest.raises(ModelError, match="symlink"):
        verify_model("test-ctc-bundle", models_dir=cache_dir)


def test_cli_models_list_and_verify(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cache_dir = tmp_path / "cli_models"
    assert cli_main(["models", "list", "--models-dir", str(cache_dir)]) == 0
    out = capsys.readouterr().out
    assert "uvr-mdx-voc-ft" in out
    assert "uvr-mdx-kara-2" in out
    assert "foxjoy-reverb-hq" in out
    assert "wav2vec2-en" in out
    assert "wav2vec2-de" in out
    assert "whisper-large-v3-turbo" in out
    assert "whisper-base" in out
    assert "whisper-small" in out
    assert "silero-vad" in out
    assert "cmudict-en" in out

    assert cli_main(["models", "verify", "--models-dir", str(cache_dir)]) == 0
    assert "no models installed" in capsys.readouterr().out

    assert cli_main(["models", "verify", "uvr-mdx-voc-ft", "--models-dir", str(cache_dir)]) == 1


def test_model_hash_memoization_and_cli_list_verify_efficiency(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import chimera_cover.models as models_mod

    clear_hash_cache()
    payload = b"CACHED_ONNX_WEIGHTS_" * 32
    spec = ModelSpec(
        model_id="test-memo",
        filename="test_memo.onnx",
        stage="separate",
        url="https://github.com/TRvlvr/model_repo/releases/download/tag/test_memo.onnx",
        sha256=hashlib.sha256(payload).hexdigest(),
        size_bytes=len(payload),
        attribution="Test",
        license_note="MIT",
        usage_caveat="Test",
        mdx=MdxNetParams(n_fft=512, hop_length=128, dim_f=256, dim_t=16),
    )
    monkeypatch.setitem(MODEL_REGISTRY, "test-memo", spec)

    cache_dir = tmp_path / "memo_cache"
    cache_dir.mkdir()
    target = cache_dir / "test_memo.onnx"
    target.write_bytes(payload)
    # Backdate past the racy-clean timestamp window so memoization engages deterministically.
    past = time.time() - 10.0
    os.utime(target, (past, past))

    hash_calls: list[Path] = []
    orig_sha256 = models_mod.sha256_file

    def _spy_sha256(path: str | Path, *, on_progress=None) -> str:
        hash_calls.append(Path(path))
        return orig_sha256(path, on_progress=on_progress)

    monkeypatch.setattr(models_mod, "sha256_file", _spy_sha256)

    # models list uses verify_hashes=False (0 hash calls).
    assert cli_main(["-q", "models", "list", "--models-dir", str(cache_dir)]) == 0
    assert len(hash_calls) == 0

    # verify_hashes=False still detects size mismatches.
    assert model_local_status("test-memo", models_dir=cache_dir, verify_hashes=False)[0] == "installed"
    assert len(hash_calls) == 0

    # First cryptographic verification hashes once; second verify_model and status hit cache.
    assert verify_model("test-memo", models_dir=cache_dir) == target.resolve()
    assert len(hash_calls) == 1
    assert model_local_status("test-memo", models_dir=cache_dir)[0] == "installed"
    assert verify_model("test-memo", models_dir=cache_dir) == target.resolve()
    assert len(hash_calls) == 1

    # Explicit CLI `models verify` bypasses cache once per installed model (not twice).
    assert cli_main(["-q", "models", "verify", "--models-dir", str(cache_dir)]) == 0
    assert len(hash_calls) == 2

    # Tampering with updated mtime invalidates the cache and triggers a fresh hash failure.
    tampered = bytearray(payload)
    tampered[0] ^= 0xFF
    target.write_bytes(bytes(tampered))
    future = time.time() - 5.0
    os.utime(target, (future, future))
    assert model_local_status("test-memo", models_dir=cache_dir)[0] == "corrupt"
    assert len(hash_calls) == 3
    clear_hash_cache()
