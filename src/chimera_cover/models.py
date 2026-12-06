"""Pinned model registry, HTTPS-only verified downloader, and offline verification."""

from __future__ import annotations

import hashlib
import hmac
import math
import os
import ssl
import stat
import tempfile
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

ALLOWED_DOWNLOAD_HOSTS = frozenset(
    {
        "github.com",
        "objects.githubusercontent.com",
        "release-assets.githubusercontent.com",
    }
)
MAX_REDIRECTS = 5
DOWNLOAD_CHUNK_BYTES = 65_536

DEFAULT_VOCAL_MODEL = "uvr-mdx-voc-ft"
DEFAULT_DEREVERB_MODEL = "foxjoy-reverb-hq"


class ModelError(RuntimeError):
    """Raised when a model specification, download, or verification check fails."""


@dataclass(frozen=True, slots=True)
class MdxNetParams:
    """STFT and chunking parameters required by an MDX-Net ONNX checkpoint."""

    sample_rate: int = 44_100
    n_fft: int = 7680
    hop_length: int = 1024
    dim_f: int = 3072
    dim_t: int = 256
    compensate: float = 1.021
    primary_stem: str = "vocals"
    secondary_stem: str = "instrumental"


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Immutable manifest entry for a pinned ONNX model."""

    model_id: str
    filename: str
    stage: str
    url: str
    sha256: str
    size_bytes: int
    attribution: str
    license_note: str
    usage_caveat: str
    mdx: MdxNetParams


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "uvr-mdx-voc-ft": ModelSpec(
        model_id="uvr-mdx-voc-ft",
        filename="UVR-MDX-NET-Voc_FT.onnx",
        stage="separate",
        url="https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/UVR-MDX-NET-Voc_FT.onnx",
        sha256="534b2070fcc7df514b13ef660dc8cbb328679c2374d04354a5c42bb14ecce111",
        size_bytes=66_762_490,
        attribution="Ultimate Vocal Remover (UVR) — Anjok07 & aufr33",
        license_note="UVR MIT attribution requested; weights hosted by TRvlvr/model_repo",
        usage_caveat=(
            "Community separation checkpoint; verify dataset restrictions "
            "(e.g. MUSDB18 non-commercial terms) before commercial use."
        ),
        mdx=MdxNetParams(
            sample_rate=44_100,
            n_fft=7680,
            hop_length=1024,
            dim_f=3072,
            dim_t=256,
            compensate=1.021,
            primary_stem="vocals",
            secondary_stem="instrumental",
        ),
    ),
    "kim-vocal-2": ModelSpec(
        model_id="kim-vocal-2",
        filename="Kim_Vocal_2.onnx",
        stage="separate",
        url="https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/Kim_Vocal_2.onnx",
        sha256="ce74ef3b6a6024ce44211a07be9cf8bc6d87728cc852a68ab34eb8e58cde9c8b",
        size_bytes=66_759_214,
        attribution="Kimberley Jensen (KimberleyJSN) via Ultimate Vocal Remover (UVR)",
        license_note="UVR MIT attribution requested; weights hosted by TRvlvr/model_repo",
        usage_caveat=(
            "Community separation checkpoint; verify dataset restrictions "
            "(e.g. MUSDB18 non-commercial terms) before commercial use."
        ),
        mdx=MdxNetParams(
            sample_rate=44_100,
            n_fft=7680,
            hop_length=1024,
            dim_f=3072,
            dim_t=256,
            compensate=1.009,
            primary_stem="vocals",
            secondary_stem="instrumental",
        ),
    ),
    "foxjoy-reverb-hq": ModelSpec(
        model_id="foxjoy-reverb-hq",
        filename="Reverb_HQ_By_FoxJoy.onnx",
        stage="dereverb",
        url="https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/Reverb_HQ_By_FoxJoy.onnx",
        sha256="233bb5c6aaa365e568659a0a81211746fa881f8f47f82d9e864fce1f7692db80",
        size_bytes=66_780_123,
        attribution="FoxJoy via Ultimate Vocal Remover (UVR)",
        license_note="UVR MIT attribution requested; weights hosted by TRvlvr/model_repo",
        usage_caveat="Community de-reverb checkpoint; verify dataset terms before commercial use.",
        mdx=MdxNetParams(
            sample_rate=44_100,
            n_fft=6144,
            hop_length=1024,
            dim_f=3072,
            dim_t=512,
            compensate=1.035,
            primary_stem="reverb",
            secondary_stem="dry_vocals",
        ),
    ),
}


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


def validate_download_url(
    url: str,
    allowed_hosts: frozenset[str] = ALLOWED_DOWNLOAD_HOSTS,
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
    if not host or host not in allowed_hosts:
        raise ModelError(f"download host {host!r} is not in the allowlist")
    return url


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Redirect handler that enforces HTTPS host allowlists, hop caps, and header stripping."""

    def __init__(self, allowed_hosts: frozenset[str]) -> None:
        super().__init__()
        self.allowed_hosts = allowed_hosts

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        count = getattr(req, "_redirect_count", 0) + 1
        if count > MAX_REDIRECTS:
            raise ModelError(f"exceeded maximum redirect limit ({MAX_REDIRECTS})")
        validate_download_url(newurl, self.allowed_hosts)
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None
        new_req._redirect_count = count
        for header_map in (new_req.headers, new_req.unredirected_hdrs):
            for key in [k for k in header_map if k.lower() in ("authorization", "cookie")]:
                del header_map[key]
        return new_req


def _build_https_opener(allowed_hosts: frozenset[str]) -> urllib.request.OpenerDirector:
    """Build an OpenerDirector restricted strictly to HTTPS and safe redirects."""
    opener = urllib.request.OpenerDirector()
    opener.add_handler(urllib.request.HTTPSHandler(context=ssl.create_default_context()))
    opener.add_handler(_SafeRedirectHandler(allowed_hosts))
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


def _resolve_model_paths(
    spec: ModelSpec,
    models_dir: str | Path | None = None,
) -> tuple[Path, Path]:
    if not spec.filename or "/" in spec.filename or "\\" in spec.filename or spec.filename in (".", ".."):
        raise ModelError(f"invalid model filename in manifest: {spec.filename!r}")
    cache_dir = default_models_dir(models_dir).resolve(strict=False)
    dest = cache_dir / spec.filename
    return cache_dir, dest


def model_local_status(
    model_id: str,
    *,
    models_dir: str | Path | None = None,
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

    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        return "corrupt", dest
    if dest.resolve(strict=True).parent != cache_dir.resolve(strict=True):
        return "corrupt", dest
    if st.st_size != spec.size_bytes:
        return "corrupt", dest
    try:
        digest = sha256_file(dest)
    except ModelError:
        return "corrupt", dest
    if not hmac.compare_digest(digest, spec.sha256):
        return "corrupt", dest
    return "installed", dest


def verify_model(
    model_id: str,
    *,
    models_dir: str | Path | None = None,
    on_progress: Callable[[int, int], None] | None = None,
) -> Path:
    """Verify a locally cached model's file type, byte size, and SHA-256 digest."""
    spec = get_model_spec(model_id)
    cache_dir, dest = _resolve_model_paths(spec, models_dir)

    try:
        st = dest.lstat()
    except FileNotFoundError as exc:
        raise ModelError(
            f"model {model_id!r} is not installed at {dest}; run: chimera-cover models download {model_id}"
        ) from exc
    except OSError as exc:
        raise ModelError(f"cannot access model {model_id!r} at {dest}: {exc}") from exc

    if stat.S_ISLNK(st.st_mode):
        raise ModelError(f"refusing symlinked model file: {dest}")
    if not stat.S_ISREG(st.st_mode):
        raise ModelError(f"model path is not a regular file: {dest}")
    if dest.resolve(strict=True).parent != cache_dir.resolve(strict=True):
        raise ModelError(f"model file escaped cache directory: {dest}")
    if st.st_size != spec.size_bytes:
        raise ModelError(
            f"model {model_id!r} size mismatch at {dest}: expected {spec.size_bytes} bytes, got {st.st_size}"
        )

    digest = sha256_file(dest, on_progress=on_progress)
    if not hmac.compare_digest(digest, spec.sha256):
        raise ModelError(
            f"model {model_id!r} SHA-256 mismatch at {dest}: expected {spec.sha256}, got {digest}"
        )
    return dest


def download_model(
    model_id: str,
    *,
    models_dir: str | Path | None = None,
    force: bool = False,
    timeout_sec: float = 30.0,
    allowed_hosts: frozenset[str] = ALLOWED_DOWNLOAD_HOSTS,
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
    if dest.exists():
        if not force:
            if on_status is not None:
                on_status("verifying_cached")
            try:
                return verify_model(model_id, models_dir=cache_dir, on_progress=on_progress)
            except ModelError as exc:
                raise ModelError(
                    f"existing model file at {dest} failed verification ({exc}); re-run with --force to replace"
                ) from exc

    if on_status is not None:
        on_status("downloading")
    url = validate_download_url(spec.url, allowed_hosts)
    opener = _opener if _opener is not None else _build_https_opener(allowed_hosts)
    request = urllib.request.Request(url, headers={"User-Agent": "chimera-auto-cover/0.1"})

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=cache_dir,
            prefix=f".{spec.filename}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_fh:
            tmp_path = Path(tmp_fh.name)
            digest = hashlib.sha256()
            total_bytes = 0

            with opener.open(request, timeout=timeout_sec) as resp:
                if on_progress is not None:
                    on_progress(0, spec.size_bytes)
                while chunk := resp.read(DOWNLOAD_CHUNK_BYTES):
                    total_bytes += len(chunk)
                    if total_bytes > spec.size_bytes:
                        raise ModelError(
                            f"download for {model_id!r} exceeded expected size of {spec.size_bytes} bytes"
                        )
                    digest.update(chunk)
                    tmp_fh.write(chunk)
                    if on_progress is not None:
                        on_progress(total_bytes, spec.size_bytes)

        if total_bytes != spec.size_bytes:
            raise ModelError(
                f"download for {model_id!r} truncated: expected {spec.size_bytes} bytes, got {total_bytes}"
            )
        actual_sha256 = digest.hexdigest()
        if not hmac.compare_digest(actual_sha256, spec.sha256):
            raise ModelError(
                f"download for {model_id!r} SHA-256 mismatch: expected {spec.sha256}, got {actual_sha256}"
            )

        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, dest)
        tmp_path = None
        return dest
    except ModelError:
        raise
    except OSError as exc:
        raise ModelError(f"failed to download {model_id!r}: {exc}") from exc
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
