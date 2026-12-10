"""Static pinned model catalog and manifest dataclasses."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

DEFAULT_VOCAL_MODEL = "uvr-mdx-voc-ft"
DEFAULT_LEAD_MODEL = "uvr-mdx-kara-2"
DEFAULT_DEREVERB_MODEL = "foxjoy-reverb-hq"
DEFAULT_ALIGN_MODELS: dict[str, str] = {"en": "wav2vec2-en", "de": "wav2vec2-de"}
DEFAULT_ASR_MODEL = "whisper-large-v3-turbo"
DEFAULT_VAD_MODEL = "silero-vad"
DEFAULT_LEXICON_MODELS: dict[str, str] = {"en": "cmudict-en"}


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
class VadParams:
    """Parameters for a pinned ONNX voice activity detector."""

    sample_rate: int = 16_000
    window_samples: int = 512
    context_samples: int = 64
    repo_id: str = ""
    revision: str = ""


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
    vad: VadParams | None = None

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
        files=_hf_bundle_files(
            "facebook/wav2vec2-base-960h",
            "22aad52d435eb6dbaf354bdad9b0da84ce7d6156",
            (
                ("config.json", 1_596, "d3ec255c063d9f95057b553b19c20135b259875834a4fe9deb218a6be25b4cf3"),
                ("preprocessor_config.json", 159, "b225d617c025463b9e157e06afea8b90dc7078fc70b013c533328423e0486b4a"),
                ("vocab.json", 291, "19727f8944fe6459fc3f240ae2c198395b740f6a029bd23e06656266b83bcf64"),
                ("model.safetensors", 377_607_901, "8aa76ab2243c81747a1f832954586bc566090c83a0ac167df6f31f0fa917d74a"),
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
        files=_hf_bundle_files(
            "oliverguhr/wav2vec2-base-german-cv9",
            "e3c2cb317c771e7fbbdfbf20be6017b8e65b232d",
            (
                ("config.json", 2_343, "cf2474ba692f79124dc764e0fe30876aa6b9225b742cf15cf659d5ba52fa1c66"),
                ("preprocessor_config.json", 263, "0fe637f769a755763e83127effe7034a1bfb51620361893f265f3f86fd930839"),
                ("vocab.json", 368, "79f3d2e3920f811e684bfac2a726e8553cb020fa0c445e370180daaa8c8f75d6"),
                ("model.safetensors", 377_620_306, "60b775855f21f05e4f270c5e6c9fd6f595b4985b3c6f20d1ea084c1cc46f74b2"),
            ),
        ),
    ),
    "whisper-large-v3-turbo": ModelSpec(
        model_id="whisper-large-v3-turbo",
        filename="whisper-large-v3-turbo",
        stage="transcribe",
        size_bytes=1_622_443_339,
        attribution="OpenAI (openai/whisper-large-v3-turbo)",
        license_note="MIT (SafeTensors weights via Hugging Face)",
        usage_caveat=(
            "Singing-grade multilingual speech recognition weights (~1.62 GB, 128-mel, 4 decoder layers) "
            "downloaded on demand; loaded in bfloat16 on CPU."
        ),
        asr=WhisperAsrParams(
            sample_rate=16_000,
            repo_id="openai/whisper-large-v3-turbo",
            revision="41f01f3fe87f28c78e2fbf8b568835947dd65ed9",
            multilingual=True,
        ),
        files=_hf_bundle_files(
            "openai/whisper-large-v3-turbo",
            "41f01f3fe87f28c78e2fbf8b568835947dd65ed9",
            (
                ("config.json", 1_256, "c5b526b3e3cd64cd8940dabb45e8ba726629e22d8ed389c29b552f9140daf04a"),
                ("generation_config.json", 3_772, "cce11bfe3aaa6ae9e072ea2637caaec8795e68d9b67e655a5af16ee509681a4c"),
                ("model.safetensors", 1_617_824_864, "542566a422ae4f3fd23f1ba11add198fca01bbf82e66e6a2857b3f608b1eb9d1"),
                ("added_tokens.json", 34_648, "3c51f66c4c21f9e126970078f11ae77a78c74aee8df606ee9daba86e467108e0"),
                ("merges.txt", 493_869, "2df2990a395e35e8dfbc7511e08c12d56018d8d04691e0133e5d63b21e154dc6"),
                ("normalizer.json", 52_666, "bf1c507dc8724ca9cf9903640dacfb69dae2f00edee4f21ceba106a7392f26dd"),
                ("preprocessor_config.json", 340, "7ccc62c6f2765af1f3b46c00c9b5894426835a05021c8b9c01eecb6dfb542711"),
                ("special_tokens_map.json", 2_186, "baea4ea09372eb4fca86b4e4346139fd73cb807d5087e9de0948e971739c3e74"),
                ("tokenizer.json", 2_710_337, "297b13372ac43916285644fb9687add3cc62ee2a1adb60da3dc25cc94c1871fd"),
                ("tokenizer_config.json", 282_843, "844b642c73a91359722f47b35705f7174686df33d252695d8572cf9ac03a6389"),
                ("vocab.json", 1_036_558, "e2aa043ef015641d363d8288e7c241c85e36a5c761fb303598e0710233344387"),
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
        usage_caveat="Lightweight multilingual speech recognition weights downloaded on demand; less accurate on singing vocals.",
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
    "silero-vad": ModelSpec(
        model_id="silero-vad",
        filename="silero_vad.onnx",
        stage="vad",
        url="https://raw.githubusercontent.com/snakers4/silero-vad/63d4a2a7bfce8cd9bb39ed8fa0afcb5236d73e01/src/silero_vad/data/silero_vad.onnx",
        sha256="f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31",
        size_bytes=2_204_103,
        attribution="Silero Team (snakers4/silero-vad v6.3)",
        license_note="MIT (Copyright (c) 2020-present Silero Team)",
        usage_caveat="Lightweight 16 kHz ONNX voice activity detector (~2.2 MB) downloaded on demand for phrase-aware ASR chunking.",
        vad=VadParams(
            sample_rate=16_000,
            window_samples=512,
            context_samples=64,
            repo_id="snakers4/silero-vad",
            revision="63d4a2a7bfce8cd9bb39ed8fa0afcb5236d73e01",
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
