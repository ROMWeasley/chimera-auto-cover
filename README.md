# chimera-auto-cover

Converts an audio or video file into a singing cover synthesized by the [CHIMERA](https://github.com/jamesondh/chimera-vocal-synth) physical vocal-tract model, keeping the original instrumental track.

Work in progress: the full audio/video-to-cover CLI (`cover`) and individual stages—ingest, stem separation, pitch/expression tracking, offline ASR & forced alignment (`EN`/`DE`), EN/DE G2P + `SongIR` planning, Rust `chimera-render` synthesis, and post-DSP mixing/video remux (`mix`)—are implemented; the local Web UI is next.

## Pipeline

1. **Ingest:** Demux audio from local audio or video files via `ffmpeg` (`ingest.py`).
2. **Separate:** Isolate vocals and instrumental backing track offline with MDX-Net ONNX models (`models.py`, `separate.py`).
3. **Analyze:** Extract 100 Hz continuous pitch (`F0`), breath/expression controls, and note segments with `swift-f0` (`analyze.py`).
4. **Transcribe & Align:** Transcribe English/German vocals offline with Whisper and force-align lyrics word-by-word with Wav2Vec2 CTC (`transcribe.py`, `align.py`).
5. **Phonetics & Plan (`SongIR`):** Convert English/German lyrics to CHIMERA-calibrated IPA syllables (`phonetics.py`, `g2p_en.py`, `g2p_de.py`) and assemble `SongIR` (`plan.py`, `ir.py`).
6. **Synthesize, Mix & Remux:** Render dry vocals (and optional `.tele` vocal-tract telemetry) with the Rust `chimera-render` binary (`render.py`, `crates/chimera-render/`), then apply `CloseMic`-style post-DSP polish, LUFS matching, vocal-pocket ducking, peak limiting, and video remux (`mix.py`, `ingest.py`).

## Project Layout

| Component | Files | Role |
|---|---|---|
| Ingest & Remux | `src/chimera_cover/ingest.py` | Hardened `ffprobe`/`ffmpeg` audio extraction and video remuxing (`-protocol_whitelist file`) |
| Models & Separation | `src/chimera_cover/models.py`, `models_catalog.py`, `separate.py` | HTTPS-allowlisted SHA-256 model downloads and offline MDX-Net ONNX stem separation |
| Pitch & Expression | `src/chimera_cover/pitch.py`, `analyze.py` | Streamed `swift-f0` continuous 100 Hz F0, Viterbi octave repair, LPC formant/body detection, and breath/pressure curves |
| ASR & Alignment | `src/chimera_cover/transcribe.py`, `align.py`, `align_text.py` | Offline Silero VAD + Whisper transcription and anchored Wav2Vec2 CTC Viterbi forced alignment (`EN`/`DE`) |
| G2P & IPA | `src/chimera_cover/phonetics.py`, `g2p_en.py`, `g2p_de.py` | CHIMERA IPA normalizer, pinned BSD-2-Clause `cmudict.dict` + MIT EN/DE G2P and syllabifiers |
| Timeline Planner | `src/chimera_cover/plan.py` | Phrase grouping, syllable timing weights, pitch sampling, and `SongIR` v1 builder |
| SongIR & Renderer | `src/chimera_cover/ir.py`, `render.py`, `crates/chimera-render/` | Versioned `SongIR` v1 schema and deterministic Rust `chimera` synthesis + `.tele` export |
| Post-DSP & Mix | `src/chimera_cover/mix.py` | Vocal EQ, soft-knee compression, stereo room reverb, `pyloudnorm` LUFS matching, pocket ducking, and peak limiter |
| CLI | `src/chimera_cover/cli/`, `ui.py`, `_proc.py` | Modular subcommands (`cover`, `mix`, and per-stage tools), progress bars, and terminal cards |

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

## CLI Usage

```bash
# End-to-end audio/video-to-cover (after downloading required models):
uv run chimera-cover cover input.mp4 -w ./work --lang en

# Or run stage-by-stage:
uv run chimera-cover probe input.mp4
uv run chimera-cover ingest input.mp4 ./work
uv run chimera-cover models download uvr-mdx-voc-ft
uv run chimera-cover separate ./work/audio_48k.wav ./work  # add --lead-only for harmonies or --no-dereverb to skip FoxJoy de-reverb
uv run chimera-cover analyze ./work/vocals.wav ./work --vocalise-ir ./work/vocalise_ir.json
uv run chimera-cover models download silero-vad
uv run chimera-cover models download whisper-large-v3-turbo
uv run chimera-cover transcribe ./work/vocals.wav ./work --lang en --align  # anchored alignment when --align is set
uv run chimera-cover models download wav2vec2-en
uv run chimera-cover align ./work/vocals.wav ./work/lyrics.txt ./work --lang en
uv run chimera-cover models download cmudict-en
uv run chimera-cover plan ./work/vocal_analysis.json ./work/alignment.json ./work
uv run chimera-cover render-song ./work/song_ir.json ./work/chimera_dry.wav
uv run chimera-cover mix ./work/chimera_dry.wav --instrumental ./work/instrumental.wav --reference-vocals ./work/vocals.wav -o ./work/cover.wav --remux-video input.mp4
```

Pass `-q`/`--quiet` or `--no-color` (before or after any subcommand) for minimal output or plain-text logs.

## Legal & Attribution

- This is an independent, unofficial project built on top of `chimera` and is not affiliated with or endorsed by Jameson Hodge.
- Code in this repository is licensed under the [MIT License](LICENSE).
- See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for upstream `chimera` license notices and [MODELS_AND_LICENSES.md](MODELS_AND_LICENSES.md) for locally downloaded ML model terms.
- You are responsible for ensuring you have the necessary rights to any audio, video, or lyrics you process or publish.
