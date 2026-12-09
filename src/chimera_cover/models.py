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
        # Commit-pinned raw GitHub lexicon files (still verified by exact size + SHA-256).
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

DEFAULT_VOCAL_MODEL = "uvr-mdx-voc-ft"
DEFAULT_LEAD_MODEL = "uvr-mdx-kara-2"
DEFAULT_DEREVERB_MODEL = "foxjoy-reverb-hq"
DEFAULT_ALIGN_MODELS: dict[str, str] = {"en": "wav2vec2-en", "de": "wav2vec2-de"}
DEFAULT_ASR_MODEL = "whisper-base"
DEFAULT_LEXICON_MODELS: dict[str, str] = {"en": "cmudict-en"}


class ModelError(RuntimeError):
    """Raised when a model specification, download, or verification check fails."""


@dataclass(frozen=True, slots=True)
class ModelFile:
    """Single pinned file within a model artifact or multi-file bundle."""

    filename: str
    url: str
    sha256: str
    size_bytes: int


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
class CtcAlignParams:
    """Parameters for a pinned SafeTensors CTC forced-alignment bundle."""

    language: str
    sample_rate: int = 16_000
    repo_id: str = ""
    revision: str = ""


@dataclass(frozen=True, slots=True)
class WhisperAsrParams:
    """Parameters for a pinned SafeTensors Whisper ASR bundle."""

    sample_rate: int = 16_000
    repo_id: str = ""
    revision: str = ""
    multilingual: bool = True


@dataclass(frozen=True, slots=True)
class LexiconParams:
    """Parameters for a pinned text pronunciation lexicon (e.g. CMUdict)."""

    language: str
    format: str = "cmudict"
    repo_id: str = ""
    revision: str = ""


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Immutable manifest entry for a pinned single-file model or SafeTensors bundle."""

    model_id: str
    filename: str
    stage: str
    url: str = ""
    sha256: str = ""
    size_bytes: int = 0
    attribution: str = ""
    license_note: str = ""
    usage_caveat: str = ""
    mdx: MdxNetParams | None = None
    ctc: CtcAlignParams | None = None
    files: tuple[ModelFile, ...] = ()
    asr: WhisperAsrParams | None = None
    lexicon: LexiconParams | None = None

    @property
    def is_bundle(self) -> bool:
        return bool(self.files)

    def iter_files(self) -> tuple[ModelFile, ...]:
        if self.files:
            return self.files
        return (
            ModelFile(
                filename=self.filename,
                url=self.url,
                sha256=self.sha256,
                size_bytes=self.size_bytes,
            ),
        )

    @property
    def total_size_bytes(self) -> int:
        return sum(f.size_bytes for f in self.iter_files())

    @property
    def manifest_sha256(self) -> str:
        if not self.files:
            return self.sha256
        manifest_text = "\n".join(f"{f.filename}:{f.sha256}" for f in self.files)
        return hashlib.sha256(manifest_text.encode("utf-8")).hexdigest()


def _hf_bundle_files(
    repo_id: str,
    revision: str,
    entries: tuple[tuple[str, int, str], ...],
) -> tuple[ModelFile, ...]:
    base_url = f"https://huggingface.co/{repo_id}/resolve/{revision}"
    return tuple(
        ModelFile(
            filename=filename,
            url=f"{base_url}/{filename}",
            sha256=sha256,
            size_bytes=size_bytes,
        )
        for filename, size_bytes, sha256 in entries
    )


_WHISPER_TOKENIZER_SHARED: tuple[tuple[str, int, str], ...] = (
    ("added_tokens.json", 34_604, "9715fd2243b6f06a5858b5e32950d2853f73dd5bc201aafcf76f5082a2d8acd1"),
    ("merges.txt", 493_869, "2df2990a395e35e8dfbc7511e08c12d56018d8d04691e0133e5d63b21e154dc6"),
    ("normalizer.json", 52_666, "bf1c507dc8724ca9cf9903640dacfb69dae2f00edee4f21ceba106a7392f26dd"),
    ("preprocessor_config.json", 184_990, "9b5cd03a36fbb8a627c64d98a5b5b126ead95a77720723944487311f0110b666"),
    ("special_tokens_map.json", 2_194, "e67ae3a0aaa99abcd9f187138e12db1f65c16a14761c50ef10eef2c174a7a691"),
    ("tokenizer.json", 2_480_466, "27fc476bfe7f17299480be2273fc0608e4d5a99aba2ab5dec5374b4482d1a566"),
    ("tokenizer_config.json", 282_683, "2a4c4281cf9f51ac6ccc406fdc711a087afe6530f671fa7b80953edc498275ce"),
    ("vocab.json", 835_550, "8f680bba319e01a653d2e8a5dbc17a9157179e0576e6ce74ce0c06356c6e24f9"),
)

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
    "uvr-mdx-kara-2": ModelSpec(
        model_id="uvr-mdx-kara-2",
        filename="UVR_MDXNET_KARA_2.onnx",
        stage="lead",
        url="https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/UVR_MDXNET_KARA_2.onnx",
        sha256="bf32e15105a09c0f7dddd2b67346146334d6f3ecb399ed7638eba2ab07cbf5f4",
        size_bytes=52_786_726,
        attribution="Ultimate Vocal Remover (UVR) — Anjok07 & aufr33",
        license_note="UVR MIT attribution requested; weights hosted by TRvlvr/model_repo",
        usage_caveat=(
            "Community karaoke/lead-vocal isolation checkpoint; verify dataset restrictions "
            "(e.g. MUSDB18 non-commercial terms) before commercial use."
        ),
        mdx=MdxNetParams(
            sample_rate=44_100,
            n_fft=5120,
            hop_length=1024,
            dim_f=2048,
            dim_t=256,
            compensate=1.065,
            primary_stem="backing",
            secondary_stem="lead_vocals",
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
    "wav2vec2-en": ModelSpec(
        model_id="wav2vec2-en",
        filename="wav2vec2-base-960h",
        stage="align",
        size_bytes=377_609_947,
        attribution="Meta AI (facebook/wav2vec2-base-960h)",
        license_note="Apache-2.0 (code and SafeTensors weights)",
        usage_caveat="Trained on LibriSpeech (CC-BY-4.0); SafeTensors weights downloaded on demand.",
        ctc=CtcAlignParams(
            language="en",
            sample_rate=16_000,
            repo_id="facebook/wav2vec2-base-960h",
            revision="22aad52d435eb6dbaf354bdad9b0da84ce7d6156",
        ),
        files=(
            ModelFile(
                filename="config.json",
                url="https://huggingface.co/facebook/wav2vec2-base-960h/resolve/22aad52d435eb6dbaf354bdad9b0da84ce7d6156/config.json",
                sha256="d3ec255c063d9f95057b553b19c20135b259875834a4fe9deb218a6be25b4cf3",
                size_bytes=1_596,
            ),
            ModelFile(
                filename="preprocessor_config.json",
                url="https://huggingface.co/facebook/wav2vec2-base-960h/resolve/22aad52d435eb6dbaf354bdad9b0da84ce7d6156/preprocessor_config.json",
                sha256="b225d617c025463b9e157e06afea8b90dc7078fc70b013c533328423e0486b4a",
                size_bytes=159,
            ),
            ModelFile(
                filename="vocab.json",
                url="https://huggingface.co/facebook/wav2vec2-base-960h/resolve/22aad52d435eb6dbaf354bdad9b0da84ce7d6156/vocab.json",
                sha256="19727f8944fe6459fc3f240ae2c198395b740f6a029bd23e06656266b83bcf64",
                size_bytes=291,
            ),
            ModelFile(
                filename="model.safetensors",
                url="https://huggingface.co/facebook/wav2vec2-base-960h/resolve/22aad52d435eb6dbaf354bdad9b0da84ce7d6156/model.safetensors",
                sha256="8aa76ab2243c81747a1f832954586bc566090c83a0ac167df6f31f0fa917d74a",
                size_bytes=377_607_901,
            ),
        ),
    ),
    "wav2vec2-de": ModelSpec(
        model_id="wav2vec2-de",
        filename="wav2vec2-base-german-cv9",
        stage="align",
        size_bytes=377_623_280,
        attribution="Oliver Guhr (oliverguhr/wav2vec2-base-german-cv9)",
        license_note="MIT (fine-tuned from Apache-2.0 wav2vec2-base; SafeTensors weights)",
        usage_caveat="Trained on Mozilla Common Voice 9.0 German (CC0-1.0); SafeTensors weights downloaded on demand.",
        ctc=CtcAlignParams(
            language="de",
            sample_rate=16_000,
            repo_id="oliverguhr/wav2vec2-base-german-cv9",
            revision="e3c2cb317c771e7fbbdfbf20be6017b8e65b232d",
        ),
        files=(
            ModelFile(
                filename="config.json",
                url="https://huggingface.co/oliverguhr/wav2vec2-base-german-cv9/resolve/e3c2cb317c771e7fbbdfbf20be6017b8e65b232d/config.json",
                sha256="cf2474ba692f79124dc764e0fe30876aa6b9225b742cf15cf659d5ba52fa1c66",
                size_bytes=2_343,
            ),
            ModelFile(
                filename="preprocessor_config.json",
                url="https://huggingface.co/oliverguhr/wav2vec2-base-german-cv9/resolve/e3c2cb317c771e7fbbdfbf20be6017b8e65b232d/preprocessor_config.json",
                sha256="0fe637f769a755763e83127effe7034a1bfb51620361893f265f3f86fd930839",
                size_bytes=263,
            ),
            ModelFile(
                filename="vocab.json",
                url="https://huggingface.co/oliverguhr/wav2vec2-base-german-cv9/resolve/e3c2cb317c771e7fbbdfbf20be6017b8e65b232d/vocab.json",
                sha256="79f3d2e3920f811e684bfac2a726e8553cb020fa0c445e370180daaa8c8f75d6",
                size_bytes=368,
            ),
            ModelFile(
                filename="model.safetensors",
                url="https://huggingface.co/oliverguhr/wav2vec2-base-german-cv9/resolve/e3c2cb317c771e7fbbdfbf20be6017b8e65b232d/model.safetensors",
                sha256="60b775855f21f05e4f270c5e6c9fd6f595b4985b3c6f20d1ea084c1cc46f74b2",
                size_bytes=377_620_306,
            ),
        ),
    ),
    "whisper-base": ModelSpec(
        model_id="whisper-base",
        filename="whisper-base",
        stage="transcribe",
        size_bytes=294_776_748,
        attribution="OpenAI (openai/whisper-base)",
        license_note="MIT / Apache-2.0 (SafeTensors weights via Hugging Face)",
        usage_caveat="Multilingual speech recognition weights downloaded on demand; verify accuracy on singing vocals.",
        asr=WhisperAsrParams(
            sample_rate=16_000,
            repo_id="openai/whisper-base",
            revision="e37978b90ca9030d5170a5c07aadb050351a65bb",
            multilingual=True,
        ),
        files=_hf_bundle_files(
            "openai/whisper-base",
            "e37978b90ca9030d5170a5c07aadb050351a65bb",
            (
                ("config.json", 1_983, "a153c53883a6799b6f056b4a8d1a515c9926d03994682ba88a7616618d7da0c1"),
                ("generation_config.json", 3_807, "444b3f636d2fff89dd9ecf549e2a085b61f7ff0fa0246d4628bac6a3b8cc9ba4"),
                ("model.safetensors", 290_403_936, "07cadb9f25677c8d50df603e66a98fbd842cce45047139baeb16e6219a1e807b"),
                *_WHISPER_TOKENIZER_SHARED,
            ),
        ),
    ),
    "whisper-small": ModelSpec(
        model_id="whisper-small",
        filename="whisper-small",
        stage="transcribe",
        size_bytes=971_367_937,
        attribution="OpenAI (openai/whisper-small)",
        license_note="MIT / Apache-2.0 (SafeTensors weights via Hugging Face)",
        usage_caveat="Higher-accuracy multilingual speech recognition weights (~971 MB) downloaded on demand.",
        asr=WhisperAsrParams(
            sample_rate=16_000,
            repo_id="openai/whisper-small",
            revision="973afd24965f72e36ca33b3055d56a652f456b4d",
            multilingual=True,
        ),
        files=_hf_bundle_files(
            "openai/whisper-small",
            "973afd24965f72e36ca33b3055d56a652f456b4d",
            (
                ("config.json", 1_967, "e6a2b489da1b5aed65a8eb8d1e7466fa867ad5643a8bc138ba708bd56b2875c4"),
                ("generation_config.json", 3_868, "71565b8ef50d0bf7a1193ed4bbed195b94e70c18894d81bba2f1233dcec3ab53"),
                ("model.safetensors", 966_995_080, "1d7734884874f1a1513ed9aa760a4f8e97aaa02fd6d93a3a85d27b2ae9ca596b"),
                *_WHISPER_TOKENIZER_SHARED,
            ),
        ),
    ),
    # Commit-pinned BSD-2-Clause US English pronunciation dictionary (~135k entries).
    "cmudict-en": ModelSpec(
        model_id="cmudict-en",
        filename="cmudict.dict",
        stage="g2p",
        url="https://raw.githubusercontent.com/cmusphinx/cmudict/74790861f652b15e4ac49015a90074ad62a27690/cmudict.dict",
        sha256="81917843c7f44ce2b094ac63873c2c7a4cf802040792c455ba3ca406891c3d22",
        size_bytes=3_618_488,
        attribution="Carnegie Mellon University (cmusphinx/cmudict)",
        license_note="BSD-2-Clause (Carnegie Mellon University, 1993-2015)",
        usage_caveat="US English pronouncing dictionary (~135k entries) downloaded on demand; OOV words fall back to MIT rules.",
        lexicon=LexiconParams(
            language="en",
            format="cmudict",
            repo_id="cmusphinx/cmudict",
            revision="74790861f652b15e4ac49015a90074ad62a27690",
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


def _verify_single_file(
    model_id: str,
    file_spec: ModelFile,
    parent_dir: Path,
    *,
    on_progress: Callable[[int, int], None] | None = None,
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
    if target.resolve(strict=True).parent != parent_dir.resolve(strict=True):
        raise ModelError(f"model file escaped cache directory: {target}")
    if st.st_size != file_spec.size_bytes:
        raise ModelError(
            f"model {model_id!r} ({file_spec.filename}) size mismatch at {target}: "
            f"expected {file_spec.size_bytes} bytes, got {st.st_size}"
        )

    digest = sha256_file(target, on_progress=on_progress)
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
            _verify_single_file(model_id, spec.iter_files()[0], cache_dir)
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
            _verify_single_file(model_id, mf, dest)
    except ModelError:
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

    if not spec.is_bundle:
        return _verify_single_file(
            model_id,
            spec.iter_files()[0],
            cache_dir,
            on_progress=on_progress,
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
        _verify_single_file(model_id, mf, dest, on_progress=file_cb)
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
