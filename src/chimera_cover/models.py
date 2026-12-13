"""Pinned model registry, HTTPS-only verified downloader, and offline verification."""

from __future__ import annotations

import hashlib
import hmac
import math
import os
import ssl
import stat
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path

from chimera_cover.models_catalog import (
    DEFAULT_ALIGN_MODELS,
    DEFAULT_ASR_MODEL,
    DEFAULT_DEREVERB_MODEL,
    DEFAULT_LEAD_MODEL,
    DEFAULT_LEXICON_MODELS,
    DEFAULT_VAD_MODEL,
    DEFAULT_VOCAL_MODEL,
    MODEL_REGISTRY,
    CtcAlignParams,
    LexiconParams,
    MdxNetParams,
    ModelFile,
    ModelSpec,
    VadParams,
    WhisperAsrParams,
    _hf_bundle_files,
    _WHISPER_TOKENIZER_SHARED,
)

ALLOWED_DOWNLOAD_HOSTS = frozenset(
    {
        "github.com",
        "objects.githubusercontent.com",
        "release-assets.githubusercontent.com",
        # Commit-pinned raw GitHub lexicon and ONNX files (still verified by exact size + SHA-256).
        "raw.githubusercontent.com",
        "huggingface.co",
        "cdn-lfs.huggingface.co",
        "cdn-lfs.hf.co",
        "cdn-lfs-us-1.hf.co",
        "cas-bridge.xethub.hf.co",
    }
)
ALLOWED_DOWNLOAD_HOST_SUFFIXES = frozenset({".cdn.hf.co", ".xethub.hf.co"})
_FORBIDDEN_PICKLE_EXTS = frozenset({".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle"})
MAX_REDIRECTS = 5
DOWNLOAD_CHUNK_BYTES = 65_536
# Guard against coarse filesystem timestamp ticks when caching freshly written files.
_HASH_CACHE_RACY_WINDOW_NS = 250_000_000
_HASH_CACHE_LOCK = threading.Lock()
_HASH_CACHE: dict[Path, tuple[int, int, int, int, int, str]] = {}


class ModelError(RuntimeError):
    """Raised when a model specification, download, or verification check fails."""


__all__ = [
    "ALLOWED_DOWNLOAD_HOSTS",
    "ALLOWED_DOWNLOAD_HOST_SUFFIXES",
    "CtcAlignParams",
    "DEFAULT_ALIGN_MODELS",
    "DEFAULT_ASR_MODEL",
    "DEFAULT_DEREVERB_MODEL",
    "DEFAULT_LEAD_MODEL",
    "DEFAULT_LEXICON_MODELS",
    "DEFAULT_VAD_MODEL",
    "DEFAULT_VOCAL_MODEL",
    "DOWNLOAD_CHUNK_BYTES",
    "LexiconParams",
    "MAX_REDIRECTS",
    "MODEL_REGISTRY",
    "MdxNetParams",
    "ModelError",
    "ModelFile",
    "ModelSpec",
    "VadParams",
    "WhisperAsrParams",
    "_WHISPER_TOKENIZER_SHARED",
    "_hf_bundle_files",
    "clear_hash_cache",
    "default_models_dir",
    "download_model",
    "get_model_spec",
    "list_models",
    "model_local_status",
    "sha256_file",
    "validate_download_url",
    "verify_model",
]


def get_model_spec(model_id: str) -> ModelSpec:
    """Return the pinned ModelSpec for model_id or raise ModelError."""
    spec = MODEL_REGISTRY.get(model_id)
    if spec is None:
        known = ", ".join(sorted(MODEL_REGISTRY))
        raise ModelError(f"unknown model id {model_id!r}; available: {known}")
    return spec


def list_models() -> tuple[ModelSpec, ...]:
    """Return all registered model specs."""
    return tuple(MODEL_REGISTRY.values())


def default_models_dir(override: str | Path | None = None) -> Path:
    """Resolve the local model cache directory safely."""
    if override is not None:
        raw = str(override)
        if not raw or "\x00" in raw:
            raise ModelError("models_dir must be a non-empty path without NUL bytes")
        return Path(raw)

    env_dir = os.environ.get("CHIMERA_MODELS_DIR")
    if env_dir is not None:
        if not env_dir or "\x00" in env_dir:
            raise ModelError("CHIMERA_MODELS_DIR must be a non-empty path without NUL bytes")
        return Path(env_dir)

    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    if xdg_cache and "\x00" not in xdg_cache:
        return Path(xdg_cache) / "chimera-auto-cover" / "models"

    return Path.home() / ".cache" / "chimera-auto-cover" / "models"


def _is_valid_hostname(host: str) -> bool:
    if not host or not host.isascii() or host.startswith(".") or host.endswith(".") or ".." in host:
        return False
    for label in host.split("."):
        if not label or label.startswith("-") or label.endswith("-"):
            return False
        if not all(ch.isalnum() or ch == "-" for ch in label):
            return False
    return True


def validate_download_url(
    url: str,
    allowed_hosts: frozenset[str] = ALLOWED_DOWNLOAD_HOSTS,
    allowed_host_suffixes: frozenset[str] = ALLOWED_DOWNLOAD_HOST_SUFFIXES,
) -> str:
    """Ensure a download URL uses HTTPS on port 443, has no credentials, and targets an allowed host."""
    if not isinstance(url, str) or not url or "\x00" in url:
        raise ModelError("download URL must be a non-empty string without NUL bytes")
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme.lower() != "https":
        raise ModelError(f"only HTTPS download URLs are allowed, got scheme {parsed.scheme!r}")
    if parsed.username is not None or parsed.password is not None:
        raise ModelError("download URLs must not contain embedded credentials")
    if parsed.port not in (None, 443):
        raise ModelError(f"only default HTTPS port 443 is allowed, got {parsed.port}")
    host = (parsed.hostname or "").lower()
    if not _is_valid_hostname(host):
        raise ModelError(f"download host {host!r} is invalid")
    allowed = host in allowed_hosts or any(
        host.endswith(sfx) and len(host) > len(sfx) for sfx in allowed_host_suffixes
    )
    if not allowed:
        raise ModelError(f"download host {host!r} is not in the allowlist")
    return url


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Redirect handler that enforces HTTPS host allowlists, hop caps, and header stripping."""

    def __init__(
        self,
        allowed_hosts: frozenset[str],
        allowed_host_suffixes: frozenset[str] = ALLOWED_DOWNLOAD_HOST_SUFFIXES,
    ) -> None:
        super().__init__()
        self.allowed_hosts = allowed_hosts
        self.allowed_host_suffixes = allowed_host_suffixes

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        count = getattr(req, "_redirect_count", 0) + 1
        if count > MAX_REDIRECTS:
            raise ModelError(f"exceeded maximum redirect limit ({MAX_REDIRECTS})")
        validate_download_url(newurl, self.allowed_hosts, self.allowed_host_suffixes)
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None
        new_req._redirect_count = count
        for header_map in (new_req.headers, new_req.unredirected_hdrs):
            for key in [k for k in header_map if k.lower() in ("authorization", "cookie")]:
                del header_map[key]
        return new_req


def _build_https_opener(
    allowed_hosts: frozenset[str],
    allowed_host_suffixes: frozenset[str] = ALLOWED_DOWNLOAD_HOST_SUFFIXES,
) -> urllib.request.OpenerDirector:
    """Build an OpenerDirector restricted strictly to HTTPS and safe redirects."""
    opener = urllib.request.OpenerDirector()
    opener.add_handler(urllib.request.HTTPSHandler(context=ssl.create_default_context()))
    opener.add_handler(_SafeRedirectHandler(allowed_hosts, allowed_host_suffixes))
    opener.add_handler(urllib.request.HTTPDefaultErrorHandler())
    opener.add_handler(urllib.request.HTTPErrorProcessor())
    return opener


def sha256_file(
    path: str | Path,
    *,
    on_progress: Callable[[int, int], None] | None = None,
) -> str:
    """Compute the lowercase SHA-256 hex digest of a regular file."""
    target = Path(path)
    try:
        st = target.lstat()
    except OSError as exc:
        raise ModelError(f"cannot stat model file {target}: {exc}") from exc
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise ModelError(f"model path must be a regular non-symlink file: {target}")

    total_bytes = st.st_size
    read_bytes = 0
    if on_progress is not None:
        on_progress(0, total_bytes)

    digest = hashlib.sha256()
    with target.open("rb") as fh:
        while chunk := fh.read(DOWNLOAD_CHUNK_BYTES):
            digest.update(chunk)
            read_bytes += len(chunk)
            if on_progress is not None:
                on_progress(read_bytes, total_bytes)
    return digest.hexdigest()


def _validate_manifest_filename(filename: str, *, allow_pickle: bool = False) -> str:
    if (
        not filename
        or "\x00" in filename
        or "/" in filename
        or "\\" in filename
        or filename in (".", "..")
    ):
        raise ModelError(f"invalid model filename in manifest: {filename!r}")
    if not allow_pickle and Path(filename).suffix.lower() in _FORBIDDEN_PICKLE_EXTS:
        raise ModelError(f"refusing unsafe pickle weight format in manifest: {filename!r}")
    return filename


def _resolve_model_paths(
    spec: ModelSpec,
    models_dir: str | Path | None = None,
) -> tuple[Path, Path]:
    _validate_manifest_filename(spec.filename)
    cache_dir = default_models_dir(models_dir).resolve(strict=False)
    dest = cache_dir / spec.filename
    return cache_dir, dest


def clear_hash_cache() -> None:
    """Clear the in-process verified SHA-256 cache."""
    with _HASH_CACHE_LOCK:
        _HASH_CACHE.clear()


def _verified_file_sha256(
    target: Path,
    resolved: Path,
    st: os.stat_result,
    *,
    on_progress: Callable[[int, int], None] | None = None,
    use_cache: bool = True,
) -> str:
    stat_key = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    if use_cache:
        with _HASH_CACHE_LOCK:
            cached = _HASH_CACHE.get(resolved)
        if cached is not None and cached[:5] == stat_key:
            if on_progress is not None:
                on_progress(0, st.st_size)
                on_progress(st.st_size, st.st_size)
            return cached[5]

    digest = sha256_file(target, on_progress=on_progress)
    if (time.time_ns() - st.st_mtime_ns) >= _HASH_CACHE_RACY_WINDOW_NS:
        with _HASH_CACHE_LOCK:
            _HASH_CACHE[resolved] = (*stat_key, digest)
    return digest


def _verify_single_file(
    model_id: str,
    file_spec: ModelFile,
    parent_dir: Path,
    *,
    on_progress: Callable[[int, int], None] | None = None,
    verify_hashes: bool = True,
    use_cache: bool = True,
) -> Path:
    _validate_manifest_filename(file_spec.filename)
    target = parent_dir / file_spec.filename
    try:
        st = target.lstat()
    except FileNotFoundError as exc:
        raise ModelError(
            f"model {model_id!r} ({file_spec.filename}) is not installed at {target}; "
            f"run: chimera-cover models download {model_id}"
        ) from exc
    except OSError as exc:
        raise ModelError(f"cannot access model {model_id!r} at {target}: {exc}") from exc

    if stat.S_ISLNK(st.st_mode):
        raise ModelError(f"refusing symlinked model file: {target}")
    if not stat.S_ISREG(st.st_mode):
        raise ModelError(f"model path is not a regular file: {target}")
    resolved = target.resolve(strict=True)
    if resolved.parent != parent_dir.resolve(strict=True):
        raise ModelError(f"model file escaped cache directory: {target}")
    if st.st_size != file_spec.size_bytes:
        raise ModelError(
            f"model {model_id!r} ({file_spec.filename}) size mismatch at {target}: "
            f"expected {file_spec.size_bytes} bytes, got {st.st_size}"
        )

    if not verify_hashes:
        if on_progress is not None:
            on_progress(0, file_spec.size_bytes)
            on_progress(file_spec.size_bytes, file_spec.size_bytes)
        return target

    digest = _verified_file_sha256(
        target,
        resolved,
        st,
        on_progress=on_progress,
        use_cache=use_cache,
    )
    if not hmac.compare_digest(digest, file_spec.sha256):
        raise ModelError(
            f"model {model_id!r} ({file_spec.filename}) SHA-256 mismatch at {target}: "
            f"expected {file_spec.sha256}, got {digest}"
        )
    return target


def _check_bundle_dir_clean(bundle_dir: Path, cache_dir: Path) -> None:
    if bundle_dir.resolve(strict=True).parent != cache_dir.resolve(strict=True):
        raise ModelError(f"model bundle escaped cache directory: {bundle_dir}")
    for entry in bundle_dir.iterdir():
        st = entry.lstat()
        if stat.S_ISLNK(st.st_mode):
            raise ModelError(f"refusing symlinked file in model bundle: {entry}")
        if entry.suffix.lower() in _FORBIDDEN_PICKLE_EXTS:
            raise ModelError(f"refusing unsafe pickle weight file in model bundle: {entry}")


def model_local_status(
    model_id: str,
    *,
    models_dir: str | Path | None = None,
    verify_hashes: bool = True,
) -> tuple[str, Path]:
    """Return ('missing' | 'installed' | 'corrupt', path) for a registered model."""
    spec = get_model_spec(model_id)
    cache_dir, dest = _resolve_model_paths(spec, models_dir)
    try:
        st = dest.lstat()
    except FileNotFoundError:
        return "missing", dest
    except OSError:
        return "corrupt", dest

    if stat.S_ISLNK(st.st_mode):
        return "corrupt", dest

    if not spec.is_bundle:
        if not stat.S_ISREG(st.st_mode):
            return "corrupt", dest
        try:
            _verify_single_file(model_id, spec.iter_files()[0], cache_dir, verify_hashes=verify_hashes)
        except ModelError:
            return "corrupt", dest
        return "installed", dest

    if not stat.S_ISDIR(st.st_mode):
        return "corrupt", dest
    try:
        entries = list(dest.iterdir())
    except OSError:
        return "corrupt", dest
    if not entries:
        return "missing", dest
    try:
        _check_bundle_dir_clean(dest, cache_dir)
        for mf in spec.iter_files():
            _verify_single_file(model_id, mf, dest, verify_hashes=verify_hashes)
    except ModelError:
        return "corrupt", dest
    return "installed", dest


def verify_model(
    model_id: str,
    *,
    models_dir: str | Path | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    verify_hashes: bool = True,
    use_cache: bool = True,
) -> Path:
    """Verify a locally cached model's file type, byte size, and SHA-256 digest."""
    spec = get_model_spec(model_id)
    cache_dir, dest = _resolve_model_paths(spec, models_dir)

    if not spec.is_bundle:
        return _verify_single_file(
            model_id,
            spec.iter_files()[0],
            cache_dir,
            on_progress=on_progress,
            verify_hashes=verify_hashes,
            use_cache=use_cache,
        )

    try:
        st = dest.lstat()
    except FileNotFoundError as exc:
        raise ModelError(
            f"model {model_id!r} is not installed at {dest}; run: chimera-cover models download {model_id}"
        ) from exc
    except OSError as exc:
        raise ModelError(f"cannot access model {model_id!r} at {dest}: {exc}") from exc

    if stat.S_ISLNK(st.st_mode):
        raise ModelError(f"refusing symlinked model bundle directory: {dest}")
    if not stat.S_ISDIR(st.st_mode):
        raise ModelError(f"model bundle path is not a directory: {dest}")
    _check_bundle_dir_clean(dest, cache_dir)

    total_bytes = spec.total_size_bytes
    completed = 0
    if on_progress is not None:
        on_progress(0, total_bytes)
    for mf in spec.iter_files():
        file_cb: Callable[[int, int], None] | None = None
        if on_progress is not None:
            base = completed

            def _progress(done: int, _total: int, offset: int = base) -> None:
                on_progress(offset + done, total_bytes)

            file_cb = _progress
        _verify_single_file(
            model_id,
            mf,
            dest,
            on_progress=file_cb,
            verify_hashes=verify_hashes,
            use_cache=use_cache,
        )
        completed += mf.size_bytes
    return dest


def _download_verified_file(
    model_id: str,
    file_spec: ModelFile,
    dest_dir: Path,
    *,
    timeout_sec: float,
    allowed_hosts: frozenset[str],
    allowed_host_suffixes: frozenset[str],
    opener: urllib.request.OpenerDirector,
    on_progress: Callable[[int, int], None] | None = None,
) -> Path:
    _validate_manifest_filename(file_spec.filename)
    dest = dest_dir / file_spec.filename
    if dest.is_symlink():
        raise ModelError(f"refusing symlink at destination model path: {dest}")
    if dest.exists() and dest.is_dir():
        raise ModelError(f"destination model file path is a directory: {dest}")

    url = validate_download_url(file_spec.url, allowed_hosts, allowed_host_suffixes)
    request = urllib.request.Request(url, headers={"User-Agent": "chimera-auto-cover/0.1"})

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=dest_dir,
            prefix=f".{file_spec.filename}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_fh:
            tmp_path = Path(tmp_fh.name)
            digest = hashlib.sha256()
            total_bytes = 0

            with opener.open(request, timeout=timeout_sec) as resp:
                if on_progress is not None:
                    on_progress(0, file_spec.size_bytes)
                while chunk := resp.read(DOWNLOAD_CHUNK_BYTES):
                    total_bytes += len(chunk)
                    if total_bytes > file_spec.size_bytes:
                        raise ModelError(
                            f"download for {model_id!r} ({file_spec.filename}) exceeded expected size "
                            f"of {file_spec.size_bytes} bytes"
                        )
                    digest.update(chunk)
                    tmp_fh.write(chunk)
                    if on_progress is not None:
                        on_progress(total_bytes, file_spec.size_bytes)

        if total_bytes != file_spec.size_bytes:
            raise ModelError(
                f"download for {model_id!r} ({file_spec.filename}) truncated: "
                f"expected {file_spec.size_bytes} bytes, got {total_bytes}"
            )
        actual_sha256 = digest.hexdigest()
        if not hmac.compare_digest(actual_sha256, file_spec.sha256):
            raise ModelError(
                f"download for {model_id!r} ({file_spec.filename}) SHA-256 mismatch: "
                f"expected {file_spec.sha256}, got {actual_sha256}"
            )

        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, dest)
        tmp_path = None
        with _HASH_CACHE_LOCK:
            _HASH_CACHE.pop(dest.resolve(strict=False), None)
        return dest
    except ModelError:
        raise
    except OSError as exc:
        raise ModelError(f"failed to download {model_id!r} ({file_spec.filename}): {exc}") from exc
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)


def download_model(
    model_id: str,
    *,
    models_dir: str | Path | None = None,
    force: bool = False,
    timeout_sec: float = 30.0,
    allowed_hosts: frozenset[str] = ALLOWED_DOWNLOAD_HOSTS,
    allowed_host_suffixes: frozenset[str] = ALLOWED_DOWNLOAD_HOST_SUFFIXES,
    _opener: urllib.request.OpenerDirector | None = None,
    on_progress: Callable[[int, int], None] | None = None,
    on_status: Callable[[str], None] | None = None,
) -> Path:
    """Download a pinned model over HTTPS, verify exact byte size & SHA-256, and install atomically."""
    if isinstance(timeout_sec, bool) or not math.isfinite(timeout_sec) or timeout_sec <= 0.0:
        raise ValueError(f"timeout_sec must be positive and finite, got {timeout_sec!r}")

    spec = get_model_spec(model_id)
    cache_dir, dest = _resolve_model_paths(spec, models_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = cache_dir.resolve(strict=True)
    dest = cache_dir / spec.filename

    if dest.is_symlink():
        raise ModelError(f"refusing symlink at destination model path: {dest}")

    if not spec.is_bundle:
        if dest.exists():
            if not force:
                if on_status is not None:
                    on_status("verifying_cached")
                try:
                    return verify_model(model_id, models_dir=cache_dir, on_progress=on_progress)
                except ModelError as exc:
                    raise ModelError(
                        f"existing model file at {dest} failed verification ({exc}); "
                        "re-run with --force to replace"
                    ) from exc

        if on_status is not None:
            on_status("downloading")
        opener = (
            _opener
            if _opener is not None
            else (
                _build_https_opener(allowed_hosts)
                if allowed_host_suffixes == ALLOWED_DOWNLOAD_HOST_SUFFIXES
                else _build_https_opener(allowed_hosts, allowed_host_suffixes)
            )
        )
        return _download_verified_file(
            model_id,
            spec.iter_files()[0],
            cache_dir,
            timeout_sec=timeout_sec,
            allowed_hosts=allowed_hosts,
            allowed_host_suffixes=allowed_host_suffixes,
            opener=opener,
            on_progress=on_progress,
        )

    if dest.exists():
        if not dest.is_dir():
            raise ModelError(f"expected bundle directory at {dest}, found non-directory")
        if not force and any(dest.iterdir()):
            if on_status is not None:
                on_status("verifying_cached")
            try:
                return verify_model(model_id, models_dir=cache_dir, on_progress=on_progress)
            except ModelError as exc:
                raise ModelError(
                    f"existing model bundle at {dest} failed verification ({exc}); "
                    "re-run with --force to replace"
                ) from exc

    for mf in spec.iter_files():
        _validate_manifest_filename(mf.filename)
        validate_download_url(mf.url, allowed_hosts, allowed_host_suffixes)

    if on_status is not None:
        on_status("downloading")
    dest.mkdir(parents=True, exist_ok=True)
    dest = dest.resolve(strict=True)
    _check_bundle_dir_clean(dest, cache_dir)

    opener = (
        _opener
        if _opener is not None
        else (
            _build_https_opener(allowed_hosts)
            if allowed_host_suffixes == ALLOWED_DOWNLOAD_HOST_SUFFIXES
            else _build_https_opener(allowed_hosts, allowed_host_suffixes)
        )
    )
    total_bytes = spec.total_size_bytes
    completed = 0
    if on_progress is not None:
        on_progress(0, total_bytes)
    for mf in spec.iter_files():
        file_cb: Callable[[int, int], None] | None = None
        if on_progress is not None:
            base = completed

            def _progress(done: int, _total: int, offset: int = base) -> None:
                on_progress(offset + done, total_bytes)

            file_cb = _progress
        _download_verified_file(
            model_id,
            mf,
            dest,
            timeout_sec=timeout_sec,
            allowed_hosts=allowed_hosts,
            allowed_host_suffixes=allowed_host_suffixes,
            opener=opener,
            on_progress=file_cb,
        )
        completed += mf.size_bytes
    return dest
