# Models and Licenses

This repository does **not** bundle or distribute any pretrained neural model weights, copyrighted audio, or copyrighted lyrics. When models are downloaded locally on demand, each model remains governed by its own code and weight licenses.

## Planned Models and Tools

| Stage | Tool / Model | Code License | Weight / Data License & Caveats |
|---|---|---|---|
| Audio / Video I/O | System `ffmpeg` (invoked as external CLI subprocess) | LGPL / GPL (system binary, not linked) | Depends on the user's system `ffmpeg` build |
| Stem Separation & De-Reverb | `audio-separator` (RoFormer / MDX-Net checkpoints) | MIT | Community checkpoints trained on **MUSDB18 / MUSDB18-HQ** carry **non-commercial / research** dataset restrictions; check each model card before commercial use |
| Continuous Pitch (F0) | `swift-f0` / `rmvpe-onnx` / `torchfcpe` | MIT | Verify specific checkpoint terms on Hugging Face / GitHub |
| Speech Recognition (ASR) | `faster-whisper` (`ctranslate2` + Whisper weights) | MIT | MIT (OpenAI Whisper weights) |
| Forced Alignment (EN / DE) | `facebook/wav2vec2-base-960h` (EN), `jonatasgrosman/wav2vec2-large-xlsr-53-german` (DE) | Apache-2.0 | Apache-2.0 |
| Loudness Normalization | `pyloudnorm` | MIT | Pure DSP, no weights |
| Vocal Tract Synthesis | `chimera` (Rust crate, deterministic physics) | MIT | No neural weights; embedded formant/physics tables are MIT |
