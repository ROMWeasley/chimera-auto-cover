# Models and Licenses

This repository does **not** bundle or distribute any pretrained neural model weights, copyrighted audio, or copyrighted lyrics. When models are downloaded locally on demand, each model remains governed by its own code and weight licenses.

## Models and External Tools

| Component | Tool / Model | Code License | Weight / Data License & Caveats |
|---|---|---|---|
| Audio / Video I/O | System `ffmpeg` (invoked as external CLI subprocess) | LGPL / GPL (system binary, not linked) | Depends on the user's system `ffmpeg` build |
| Audio File I/O | `soundfile` + `libsndfile` (dynamically loaded via CFFI) | BSD-3-Clause (`soundfile`) / LGPL-2.1 (`libsndfile`) | Pure audio container I/O; not bundled in repository |
| Stem Separation & De-Reverb | Direct `onnxruntime` inference on user-downloaded MDX-Net ONNX checkpoints | MIT (`onnxruntime`) / BSD-3-Clause (`scipy`) | Community checkpoints trained on **MUSDB18 / MUSDB18-HQ** carry **non-commercial / research** dataset restrictions; check each model card before commercial use |
| Continuous Pitch (F0) | `swift-f0` (bundles a `135 KB` MIT `model.onnx`) | MIT | MIT (`swift-f0` code and bundled ONNX weights) |
| Voice Activity Detection | Direct `onnxruntime` inference on `snakers4/silero-vad` `v6.3` (`silero_vad.onnx`) | MIT (`onnxruntime`) | MIT (`snakers4/silero-vad`, downloaded on demand) |
| Speech Recognition (ASR) | `transformers` `WhisperForConditionalGeneration` + `openai/whisper-large-v3-turbo` / `whisper-small` / `whisper-base` (SafeTensors) | Apache-2.0 / MIT | MIT / Apache-2.0 (OpenAI Whisper SafeTensors weights) |
| Forced Alignment (EN / DE) | `facebook/wav2vec2-base-960h` (EN), `oliverguhr/wav2vec2-base-german-cv9` (DE) | Apache-2.0 / MIT | Apache-2.0 (EN) / MIT (DE, trained on Mozilla Common Voice 9.0 CC0-1.0); SafeTensors only |
| Grapheme-to-Phoneme (G2P) | `cmusphinx/cmudict` + MIT EN/DE rule-based G2P & CHIMERA IPA normalizer | MIT | BSD-2-Clause (`cmudict.dict`, downloaded on demand) |
| Loudness Normalization | `pyloudnorm` | MIT | Pure DSP, no weights |
| Vocal Tract Synthesis | `chimera` (Rust crate, deterministic physics) | MIT | No neural weights; embedded formant/physics tables are MIT |

## Pinned Downloads (`chimera-cover models`)

### Stem Separation & De-Reverb

| Model ID | Filename | Stage | Upstream Source | License & Caveats |
|---|---|---|---|---|
| `uvr-mdx-voc-ft` | `UVR-MDX-NET-Voc_FT.onnx` | `separate` | `TRvlvr/model_repo` (`all_public_uvr_models`) | UVR MIT attribution requested; verify dataset restrictions (e.g. MUSDB18 non-commercial terms) before commercial use |
| `kim-vocal-2` | `Kim_Vocal_2.onnx` | `separate` | `TRvlvr/model_repo` (`all_public_uvr_models`) | UVR MIT attribution requested (Kimberley Jensen); verify dataset restrictions before commercial use |
| `uvr-mdx-kara-2` | `UVR_MDXNET_KARA_2.onnx` | `lead` | `TRvlvr/model_repo` (`all_public_uvr_models`) | UVR MIT attribution requested (`UVR-MDX-NET Karaoke 2`, lead/backing vocal isolation); verify dataset restrictions (e.g. MUSDB18 non-commercial terms) before commercial use |
| `foxjoy-reverb-hq` | `Reverb_HQ_By_FoxJoy.onnx` | `dereverb` | `TRvlvr/model_repo` (`all_public_uvr_models`) | UVR MIT attribution requested (FoxJoy); verify dataset restrictions before commercial use |

### Forced Alignment (EN / DE)

| Model ID | Bundle Dir | Stage | Upstream Source & Revision | License & Caveats |
|---|---|---|---|---|
| `wav2vec2-en` | `wav2vec2-base-960h` | `align` | `facebook/wav2vec2-base-960h` (`22aad52d435e`) | Apache-2.0 (`model.safetensors`, trained on LibriSpeech CC-BY-4.0) |
| `wav2vec2-de` | `wav2vec2-base-german-cv9` | `align` | `oliverguhr/wav2vec2-base-german-cv9` (`e3c2cb317c77`) | MIT (`model.safetensors`, fine-tuned from Apache-2.0 `wav2vec2-base` on Common Voice 9.0 CC0-1.0) |

### Speech Recognition (ASR) & Voice Activity Detection

| Model ID | Artifact / Bundle Dir | Stage | Upstream Source & Revision | License & Caveats |
|---|---|---|---|---|
| `whisper-large-v3-turbo` | `whisper-large-v3-turbo` | `transcribe` | `openai/whisper-large-v3-turbo` (`41f01f3fe87f`) | MIT (`model.safetensors`, ~1.62 GB, 128-mel / 4 decoder layers; default singing-grade EN/DE ASR) |
| `whisper-small` | `whisper-small` | `transcribe` | `openai/whisper-small` (`973afd24965f`) | MIT / Apache-2.0 (`model.safetensors`, ~971 MB, multilingual EN/DE ASR) |
| `whisper-base` | `whisper-base` | `transcribe` | `openai/whisper-base` (`e37978b90ca9`) | MIT / Apache-2.0 (`model.safetensors`, ~295 MB, lightweight multilingual EN/DE ASR) |
| `silero-vad` | `silero_vad.onnx` | `vad` | `snakers4/silero-vad` `v6.3` (`63d4a2a7bfce`) | MIT (`Copyright (c) 2020-present Silero Team`, ~2.2 MB ONNX; SHA-256 `f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31`) |

### Pronunciation Lexicon (EN)

| Model ID | Filename | Stage | Upstream Source & Revision | License & Caveats |
|---|---|---|---|---|
| `cmudict-en` | `cmudict.dict` | `g2p` | `cmusphinx/cmudict` (`74790861f652`) | BSD-2-Clause (Carnegie Mellon University); downloaded on demand, OOV words use MIT rules |
