# Third-Party Notices

`chimera-auto-cover` is licensed under the MIT License (see [LICENSE](LICENSE)). Third-party components currently used by this repository are listed below.

For a complete list of transitive Rust crate licenses in `Cargo.lock`, run `cargo metadata --format-version 1 --locked` (all transitive crates of `chimera` are permissively licensed under MIT, Apache-2.0, Unicode-3.0, or Unlicense).

---

## CHIMERA (`chimera` crate)

Repository: https://github.com/jamesondh/chimera-vocal-synth  
Pinned commit: `bd269c5d13e9dd04c099eec5fff769ccc5f52c43`  
The Web Studio 2D and 3D singing-head viewers are independent clean-room procedural visualizations driven at runtime by `chimera::anatomy::human::HumanVocalTract` (MIT); no upstream UI code or visual assets are copied.

```text
MIT License

Copyright (c) 2026 Jameson Hodge

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

---

## Ultimate Vocal Remover (UVR) Models

Stem separation, lead/karaoke isolation (`UVR-MDX-NET Karaoke 2`), and de-reverb support user-downloaded MDX-Net ONNX checkpoints from the [Ultimate Vocal Remover](https://github.com/Anjok07/ultimatevocalremovergui) project (`TRvlvr/model_repo`), including work by `Anjok07`, `aufr33`, `KimberleyJensen`, and `FoxJoy`. Weights are not bundled in this repository and are downloaded locally by the user on demand with SHA-256 verification. Per UVR's MIT attribution notice, credit is provided here to the UVR project and contributors; check each checkpoint's training-dataset restrictions before commercial use.

---

## SwiftF0 (`swift-f0`)

Repository: https://github.com/lars76/swift-f0  
License: MIT (`Copyright (c) 2025-2026 Lars Nieradzik`)

Pitch tracking uses `swift-f0` (code and bundled `model.onnx` weights under MIT) for continuous fundamental frequency (`F0`) tracking and dynamic-programming note segmentation.

---

## PyTorch, Transformers & SafeTensors

- **PyTorch (`torch`):** BSD-3-Clause (`https://pytorch.org`, CPU-only wheel distribution).
- **Hugging Face `transformers` & `safetensors`:** Apache-2.0 (`https://github.com/huggingface/transformers`, `https://github.com/huggingface/safetensors`).

---

## Wav2Vec2 CTC Forced Alignment Models

Forced alignment supports user-downloaded SafeTensors bundles (no weights bundled in this repository, SHA-256 verified on download):

- **English (`wav2vec2-en`):** [`facebook/wav2vec2-base-960h`](https://huggingface.co/facebook/wav2vec2-base-960h) — Apache-2.0 (Meta AI; trained on LibriSpeech CC-BY-4.0).
- **German (`wav2vec2-de`):** [`oliverguhr/wav2vec2-base-german-cv9`](https://huggingface.co/oliverguhr/wav2vec2-base-german-cv9) — MIT (Oliver Guhr; fine-tuned from Apache-2.0 `wav2vec2-base` on Mozilla Common Voice 9.0 CC0-1.0).

---

## OpenAI Whisper Models

Speech recognition supports user-downloaded SafeTensors bundles (no weights bundled in this repository, SHA-256 verified on download):

- **Multilingual Large v3 Turbo (`whisper-large-v3-turbo`):** [`openai/whisper-large-v3-turbo`](https://huggingface.co/openai/whisper-large-v3-turbo) — MIT (OpenAI).
- **Multilingual Small (`whisper-small`):** [`openai/whisper-small`](https://huggingface.co/openai/whisper-small) — MIT / Apache-2.0 (OpenAI).
- **Multilingual Base (`whisper-base`):** [`openai/whisper-base`](https://huggingface.co/openai/whisper-base) — MIT / Apache-2.0 (OpenAI).

---

## Silero VAD (`silero-vad`)

Voice activity detection for phrase-aware ASR chunking supports user-downloaded ONNX weights (not bundled in this repository, SHA-256 verified on download):

- **Repository:** https://github.com/snakers4/silero-vad (`v6.3`, commit `63d4a2a7bfce8cd9bb39ed8fa0afcb5236d73e01`)
- **License:** MIT License (`Copyright (c) 2020-present Silero Team`)

---

## CMU Pronouncing Dictionary (`cmudict`)

English G2P supports user-downloaded US English pronouncing dictionary data (not bundled in this repository, SHA-256 verified on download):

- **Repository:** https://github.com/cmusphinx/cmudict
- **Pinned commit:** `74790861f652b15e4ac49015a90074ad62a27690`

```text
Copyright (C) 1993-2015 Carnegie Mellon University. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:

1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.
   The contents of this file are deemed to be source code.

2. Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in
   the documentation and/or other materials provided with the
   distribution.

THIS SOFTWARE IS PROVIDED BY CARNEGIE MELLON UNIVERSITY ``AS IS'' AND
ANY EXPRESSED OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL CARNEGIE MELLON UNIVERSITY
NOR ITS EMPLOYEES BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

---

## pyloudnorm

Repository: https://github.com/csteinmetz1/pyloudnorm  
License: MIT

Loudness metering and LUFS normalization in post-DSP mixing use `pyloudnorm` (ITU-R BS.1770-4 integrated loudness implementation by Christian Steinmetz).

---

## Web Studio Backend (`fastapi`, `starlette`, `pydantic`, `uvicorn`, `httpx`)

The local `127.0.0.1` Web Studio backend and test suite use the following permissively licensed Python packages:

- **FastAPI (`fastapi`):** MIT (`https://github.com/fastapi/fastapi`)
- **Starlette (`starlette`) & HTTPX (`httpx`, dev test client):** BSD-3-Clause (`https://github.com/encode/starlette`, `https://github.com/encode/httpx`)
- **Pydantic (`pydantic` / `pydantic-core`):** MIT (`https://github.com/pydantic/pydantic`)
- **Uvicorn (`uvicorn`):** BSD-3-Clause (`https://github.com/encode/uvicorn`)
