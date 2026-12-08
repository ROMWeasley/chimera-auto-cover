"""Offline tests for Stage 3b SafeTensors Whisper ASR transcription."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from chimera_cover.cli import main as cli_main
from chimera_cover.models import MODEL_REGISTRY, ModelFile, ModelSpec, WhisperAsrParams
from chimera_cover.transcribe import (
    TRANSCRIPT_SCHEMA_VERSION,
    TranscribeError,
    Transcript,
    TranscriptSegment,
    clean_transcript_text,
    load_transcript,
    plan_vocal_chunks,
    save_transcript,
    transcribe_vocals,
)


def test_plan_vocal_chunks_silence_splitting_and_energy_dips() -> None:
    sr = 16_000

    # Pure silence -> no chunks (prevents Whisper hallucinations on empty stems).
    silence = np.zeros(sr * 3, dtype=np.float32)
    assert plan_vocal_chunks(silence, sample_rate=sr) == []

    # Two 2.0 s vocal bursts separated by 3.0 s silence -> 2 separate chunks.
    burst_audio = np.zeros(sr * 7, dtype=np.float32)
    t2 = np.arange(sr * 2, dtype=np.float32) / sr
    tone = 0.25 * np.sin(2.0 * np.pi * 220.0 * t2)
    burst_audio[0 : sr * 2] = tone
    burst_audio[sr * 5 : sr * 7] = tone
    chunks = plan_vocal_chunks(burst_audio, sample_rate=sr)
    assert len(chunks) == 2
    assert chunks[0][0] == 0
    assert chunks[0][1] < sr * 3
    assert chunks[1][0] > sr * 4
    assert chunks[1][1] == sr * 7

    # Long 40 s continuous vocal with a quiet dip at 22.0 s -> splits near the dip, all chunks <= 28 s.
    n_long = sr * 40
    t_long = np.arange(n_long, dtype=np.float32) / sr
    long_vocal = 0.25 * np.sin(2.0 * np.pi * 260.0 * t_long)
    long_vocal[sr * 21 : sr * 23] *= 0.02  # -34 dB quiet dip inside active vocal
    long_chunks = plan_vocal_chunks(long_vocal, sample_rate=sr, max_chunk_sec=28.0)
    assert len(long_chunks) >= 2
    for s, e in long_chunks:
        assert (e - s) <= int(round(28.0 * sr))
    assert (sr * 21) <= long_chunks[0][1] <= (sr * 23 + sr)


def test_clean_transcript_text_artifacts_and_repetition() -> None:
    assert clean_transcript_text("  ♪ [Music] Hello   world! (Instrumental) ♫ ") == "Hello world!"
    assert clean_transcript_text("Große Straße, über alles!") == "Große Straße, über alles!"
    assert clean_transcript_text("oh la la la la la yeah") == "oh la la yeah"
    assert clean_transcript_text("La, la, la, la, la") == "La La"
    assert clean_transcript_text("hey hey hey") == "hey hey hey"
    assert clean_transcript_text("[BLANK_AUDIO]") == ""


def test_transcript_validation_and_json_roundtrip(tmp_path: Path) -> None:
    tr = Transcript(
        source_path="/tmp/vocals.wav",
        language="de",
        model_id="whisper-base",
        duration_sec=5.0,
        detected_language="de",
        text="Hallo Welt\nGute Nacht",
        segments=[
            TranscriptSegment(text="Hallo Welt", start_sec=0.2, end_sec=1.8),
            TranscriptSegment(text="Gute Nacht", start_sec=2.1, end_sec=4.3),
        ],
    )
    out = save_transcript(tr, tmp_path / "transcript.json")
    loaded = load_transcript(out)
    assert loaded.schema_version == TRANSCRIPT_SCHEMA_VERSION
    assert loaded.detected_language == "de"
    assert loaded.to_lyrics_text() == "Hallo Welt\nGute Nacht\n"
    assert [s.text for s in loaded.segments] == ["Hallo Welt", "Gute Nacht"]

    bad = Transcript(
        source_path="/tmp/vocals.wav",
        language="en",
        model_id="whisper-base",
        duration_sec=2.0,
        segments=[
            TranscriptSegment(text="one", start_sec=0.5, end_sec=1.2),
            TranscriptSegment(text="two", start_sec=1.0, end_sec=1.8),
        ],
    )
    with pytest.raises(ValueError, match="overlaps"):
        bad.validate()


def _create_synthetic_whisper_bundle(
    cache_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    model_id: str = "synth-whisper",
    bundle_name: str = "synth-whisper",
) -> Path:
    import torch
    from transformers import (
        WhisperConfig,
        WhisperFeatureExtractor,
        WhisperForConditionalGeneration,
        WhisperTokenizer,
    )

    bundle_dir = cache_dir / bundle_name
    bundle_dir.mkdir(parents=True, exist_ok=True)

    vocab = {
        "<|endoftext|>": 0,
        "<|startoftranscript|>": 1,
        "<|en|>": 2,
        "<|de|>": 3,
        "<|transcribe|>": 4,
        "<|notimestamps|>": 5,
        "hello": 6,
        "world": 7,
    }
    vocab_file = bundle_dir / "vocab.json"
    merges_file = bundle_dir / "merges.txt"
    vocab_file.write_text(json.dumps(vocab), encoding="utf-8")
    merges_file.write_text("#version: 0.2\n", encoding="utf-8")

    tokenizer = WhisperTokenizer(
        vocab=str(vocab_file),
        merges=str(merges_file),
        unk_token="<|endoftext|>",
        bos_token="<|startoftranscript|>",
        eos_token="<|endoftext|>",
        pad_token="<|endoftext|>",
    )
    tokenizer.save_pretrained(bundle_dir)

    fe = WhisperFeatureExtractor(
        feature_size=80,
        sampling_rate=16_000,
        hop_length=160,
        chunk_length=30,
        n_fft=400,
    )
    fe.save_pretrained(bundle_dir)

    cfg = WhisperConfig(
        vocab_size=len(vocab),
        num_mel_bins=80,
        encoder_layers=1,
        decoder_layers=1,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        d_model=16,
        encoder_ffn_dim=32,
        decoder_ffn_dim=32,
        max_source_positions=1500,
        max_target_positions=32,
        tie_word_embeddings=False,
        decoder_start_token_id=1,
        bos_token_id=1,
        eos_token_id=0,
        pad_token_id=0,
        suppress_tokens=[],
        begin_suppress_tokens=[],
    )
    model = WhisperForConditionalGeneration(cfg)
    with torch.no_grad():
        model.model.decoder.layer_norm.weight.zero_()
        model.model.decoder.layer_norm.bias.fill_(1.0)
        model.proj_out.weight.fill_(-1.0)
        model.proj_out.weight[6].fill_(1.0)
    model.eval()
    model.save_pretrained(bundle_dir, safe_serialization=True)

    files: list[ModelFile] = []
    for p in sorted(bundle_dir.iterdir()):
        if p.is_file():
            data = p.read_bytes()
            files.append(
                ModelFile(
                    filename=p.name,
                    url=f"https://huggingface.co/test/{bundle_name}/resolve/rev1/{p.name}",
                    sha256=hashlib.sha256(data).hexdigest(),
                    size_bytes=len(data),
                )
            )

    spec = ModelSpec(
        model_id=model_id,
        filename=bundle_name,
        stage="transcribe",
        size_bytes=sum(f.size_bytes for f in files),
        attribution="Synthetic Test",
        license_note="MIT",
        usage_caveat="Test fixture",
        asr=WhisperAsrParams(sample_rate=16_000, repo_id=f"test/{bundle_name}", revision="rev1", multilingual=True),
        files=tuple(files),
    )
    monkeypatch.setitem(MODEL_REGISTRY, model_id, spec)
    return bundle_dir


def test_transcribe_vocals_and_cli_end_to_end_offline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cache_dir = tmp_path / "models"
    _create_synthetic_whisper_bundle(cache_dir, monkeypatch)

    sr = 48_000
    dur = 1.5
    t = np.arange(round(sr * dur), dtype=np.float32) / sr
    wave = 0.25 * np.sin(2.0 * np.pi * 220.0 * t)
    stereo = np.column_stack([wave, 0.8 * wave])
    wav_path = tmp_path / "vocals.wav"
    sf.write(wav_path, stereo, sr, subtype="FLOAT")

    stages: list[str] = []
    progress: list[tuple[str, int, int]] = []
    res = transcribe_vocals(
        wav_path,
        tmp_path / "work",
        language="en",
        model_id="synth-whisper",
        models_dir=cache_dir,
        num_threads=1,
        on_stage=lambda s, _: stages.append(s),
        on_progress=lambda s, d, tot: progress.append((s, d, tot)),
    )
    assert res.transcript_path is not None and res.transcript_path.is_file()
    assert res.lyrics_path is not None and res.lyrics_path.is_file()
    assert stages == ["load", "transcribe", "write"]
    assert progress[0] == ("transcribe", 0, 1)
    assert progress[-1] == ("transcribe", 1, 1)
    assert res.transcript.duration_sec == pytest.approx(dur)
    assert len(res.transcript.segments) == 1
    assert res.transcript.text.strip()
    assert res.lyrics_path.read_text(encoding="utf-8") == res.transcript.to_lyrics_text()

    # Pure silence skips ASR and writes empty lyrics.txt.
    silent_wav = tmp_path / "silent.wav"
    sf.write(silent_wav, np.zeros((sr, 1), dtype=np.float32), sr, subtype="FLOAT")
    res_silent = transcribe_vocals(
        silent_wav,
        tmp_path / "work_silent",
        language="auto",
        model_id="synth-whisper",
        models_dir=cache_dir,
        num_threads=1,
    )
    assert res_silent.transcript.segments == []
    assert res_silent.transcript.text == ""
    assert res_silent.lyrics_path is not None and res_silent.lyrics_path.read_text(encoding="utf-8") == ""

    # CLI transcribe (normal + quiet).
    cli_work = tmp_path / "cli_work"
    rc = cli_main(
        [
            "transcribe",
            str(wav_path),
            str(cli_work),
            "--lang",
            "en",
            "--model",
            "synth-whisper",
            "--models-dir",
            str(cache_dir),
            "--threads",
            "1",
            "--no-color",
        ]
    )
    assert rc == 0
    cap = capsys.readouterr()
    assert "Lyrics Transcript" in cap.out
    assert "Transcribing vocals (synth-whisper): 100%" in cap.err
    assert (cli_work / "transcript.json").is_file()
    assert (cli_work / "lyrics.txt").is_file()

    rc_q = cli_main(
        [
            "transcribe",
            str(wav_path),
            str(tmp_path / "cli_work_q"),
            "--model",
            "synth-whisper",
            "--models-dir",
            str(cache_dir),
            "--threads",
            "1",
            "-q",
        ]
    )
    assert rc_q == 0
    q_cap = capsys.readouterr()
    assert "transcript ->" in q_cap.out
    assert "lyrics ->" in q_cap.out
    assert q_cap.err == ""


def test_transcribe_rejects_bad_inputs_and_security_violations(tmp_path: Path) -> None:
    cache_dir = tmp_path / "empty_models"
    wav = tmp_path / "ok.wav"
    sf.write(wav, 0.1 * np.ones((4_800, 1), dtype=np.float32), 48_000, subtype="FLOAT")

    with pytest.raises(TranscribeError, match="URLs"):
        transcribe_vocals("https://example.com/vocals.wav", models_dir=cache_dir)

    with pytest.raises(TranscribeError, match="not installed"):
        transcribe_vocals(wav, model_id="whisper-base", models_dir=cache_dir)

    with pytest.raises(TranscribeError, match="expected 'transcribe'"):
        transcribe_vocals(wav, model_id="wav2vec2-en", models_dir=cache_dir)

    with pytest.raises(ValueError, match="unsupported language"):
        transcribe_vocals(wav, language="fr", models_dir=cache_dir)
