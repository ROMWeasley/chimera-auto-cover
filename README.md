# chimera-auto-cover

Converts an audio or video file into a singing cover synthesized by the [CHIMERA](https://github.com/jamesondh/chimera-vocal-synth) physical vocal-tract model, keeping the original instrumental track.

Work in progress. Currently the Rust renderer (`crates/chimera-render`), `SongIR` v1 schema, Stage 0 `ffmpeg` ingest/remux, Stage 1 pinned model manager + offline `onnxruntime` stem separation, Stage 2 `swift-f0` pitch/expression analysis, Stage 3a/3b offline Whisper ASR & CTC forced alignment (`EN`/`DE`), and CLI entrypoints are implemented.

## Planned Pipeline

1. **Ingest:** Demux audio from input audio or video files via `ffmpeg`.
2. **Separate:** Isolate dry lead vocals and instrumental backing track.
3. **Analyze:** Extract 100 Hz continuous pitch (`F0`), loudness/breath envelope, and English/German lyrics with word timestamps.
4. **Plan (`SongIR`):** Convert English and German lyrics to CHIMERA-compatible IPA syllables and combine them with the pitch/breath curves in a versioned JSON intermediate representation.
5. **Synthesize (`chimera-render`):** Render dry vocals (and optional `.tele` vocal-tract telemetry) using the `chimera` Rust engine.
6. **Mix & Remux:** Apply post-synthesis EQ/compression/reverb, match loudness to the instrumental, and remux with the original video stream if present.

## Requirements

- **Rust** (`>= 1.88`, tested with `1.100.0`)
- **Python 3.12–3.14** via `uv`
- **`ffmpeg`** and **`libsndfile1`** (included in the devcontainer)

## Quick Check

Build and run the Rust synthesis tests and Python test suite:

```bash
cargo test --release --locked
uv sync --locked && uv run pytest
```

## Stage 0–3b CLI Usage

```bash
uv run chimera-cover probe input.mp4
uv run chimera-cover ingest input.mp4 ./work
uv run chimera-cover models download uvr-mdx-voc-ft
uv run chimera-cover separate ./work/audio_48k.wav ./work
uv run chimera-cover analyze ./work/vocals.wav ./work --vocalise-ir ./work/vocalise_ir.json
uv run chimera-cover models download whisper-base
uv run chimera-cover transcribe ./work/vocals.wav ./work --lang en
uv run chimera-cover models download wav2vec2-en
uv run chimera-cover align ./work/vocals.wav ./work/lyrics.txt ./work --lang en
```

Pass `-q`/`--quiet` or `--no-color` (before or after any subcommand) for minimal output or plain-text logs.

## Legal & Attribution

- This is an independent, unofficial project built on top of `chimera` and is not affiliated with or endorsed by Jameson Hodge.
- Code in this repository is licensed under the [MIT License](LICENSE).
- See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for upstream `chimera` license notices and [MODELS_AND_LICENSES.md](MODELS_AND_LICENSES.md) for locally downloaded ML model terms.
- You are responsible for ensuring you have the necessary rights to any audio, video, or lyrics you process or publish.
