"""Offline tests for SafeTensors Whisper ASR transcription."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from collections import Counter

from chimera_cover.cli import main as cli_main
from chimera_cover.models import (
    MODEL_REGISTRY,
    CtcAlignParams,
    ModelFile,
    ModelSpec,
    VadParams,
    WhisperAsrParams,
)
from chimera_cover.transcribe import (
    TRANSCRIPT_SCHEMA_VERSION,
    TranscribeError,
    Transcript,
    TranscriptSegment,
    _extract_whisper_segments,
    clean_transcript_text,
    detect_speech_probs_silero,
    load_transcript,
    normalize_asr_audio,
    plan_vad_chunks,
    plan_vocal_chunks,
    resolve_vad_model,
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
    assert clean_transcript_text("oh oh oh oh") == "oh oh oh oh"
    assert clean_transcript_text("oh la la la la la yeah") == "oh la la la la la yeah"
    assert clean_transcript_text("La, la, la, la, la") == "La, la, la, la, la"
    assert clean_transcript_text("la la la la la la la la") == "la la"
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
    assert stages == ["load", "load_model", "transcribe", "write"]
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


def test_normalize_asr_audio_boosts_quiet_vocals_and_preserves_silence() -> None:
    quiet = 0.05 * np.sin(2.0 * np.pi * 220.0 * np.arange(1600, dtype=np.float32) / 16_000.0)
    boosted = normalize_asr_audio(quiet)
    assert float(np.max(np.abs(boosted))) == pytest.approx(10.0 ** (-1.0 / 20.0), rel=1e-3)

    ultra_quiet = 0.001 * np.sin(2.0 * np.pi * 220.0 * np.arange(1600, dtype=np.float32) / 16_000.0)
    capped = normalize_asr_audio(ultra_quiet, max_gain_db=20.0)
    assert float(np.max(np.abs(capped))) == pytest.approx(0.01, rel=1e-3)

    near_silence = np.full(1600, 1e-6, dtype=np.float32)
    untouched = normalize_asr_audio(near_silence)
    assert np.allclose(untouched, near_silence)


def test_plan_vad_chunks_hysteresis_bounded_merge_and_split() -> None:
    sr = 16_000
    win = 512
    # 10 s total = 313 frames: two separated phrases, plus a sub-min-speech blip.
    probs = np.zeros(313, dtype=np.float32)
    probs[10:12] = 0.80  # ~64 ms blip (< min_speech_sec=0.15) -> dropped
    probs[30:90] = 0.70  # speech 1 (0.96..2.88 s)
    probs[160:220] = 0.65  # speech 2 (5.12..7.04 s, gap > 0.6 s)
    chunks = plan_vad_chunks(probs, 313 * win, sample_rate=sr, window_samples=win)
    assert len(chunks) == 2
    assert chunks[0][1] < chunks[1][0]

    # Long continuous speech > max_chunk_sec splits at lowest-prob dip.
    long_probs = np.full(400, 0.85, dtype=np.float32)  # ~12.8 s
    long_probs[250:255] = 0.25  # dip inside [0.55*8, 8] s
    split_chunks = plan_vad_chunks(
        long_probs,
        400 * win,
        sample_rate=sr,
        window_samples=win,
        max_chunk_sec=8.0,
    )
    assert len(split_chunks) == 2
    assert split_chunks[0][1] == split_chunks[1][0]
    assert 248 * win <= split_chunks[0][1] <= 258 * win


def test_detect_speech_probs_silero_mock_contract(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import onnxruntime as ort

    calls: list[dict[str, object]] = []

    seen_arena: list[bool] = []

    class _FakeSession:
        def __init__(self, path: str, providers: list[str], sess_options: object) -> None:
            assert providers == ["CPUExecutionProvider"]
            seen_arena.append(bool(getattr(sess_options, "enable_cpu_mem_arena")))

        def run(self, _outputs: object, inputs: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
            inp = inputs["input"]
            state = inputs["state"]
            sr_arr = inputs["sr"]
            assert inp.shape == (1, 576) and inp.dtype == np.float32
            assert state.shape == (2, 1, 128) and state.dtype == np.float32
            assert sr_arr.shape == () and sr_arr.dtype == np.int64 and int(sr_arr) == 16_000
            calls.append({"tail": inp[0, :64].copy()})
            next_state = state + 0.1
            return np.array([[0.75]], dtype=np.float32), next_state

    monkeypatch.setattr(ort, "InferenceSession", _FakeSession)
    vad_file = tmp_path / "silero_vad.onnx"
    vad_file.write_bytes(b"fake-onnx")
    audio = np.arange(1000, dtype=np.float32) / 1000.0
    probs = detect_speech_probs_silero(audio, vad_file, num_threads=1)
    assert probs.shape == (2,)
    assert np.allclose(probs, [0.75, 0.75])
    # Second frame must receive the last 64 samples of frame 0 as context.
    assert np.allclose(calls[0]["tail"], np.zeros(64, dtype=np.float32))
    assert np.allclose(calls[1]["tail"], audio[512 - 64 : 512])
    assert seen_arena == [False]


def test_extract_whisper_segments_offsets_and_clamping() -> None:
    class _FakeTok:
        def convert_ids_to_tokens(self, tid: int) -> str:
            return "<|en|>" if tid == 50259 else "tok"

        def decode(self, seq: list[int], skip_special_tokens: bool = True) -> str:
            return "first line" if 10 in seq else "second line"

    votes: Counter[str] = Counter()
    out = {
        "sequences": [np.array([50258, 50259, 10, 20])],
        "segments": [
            [
                {"start": 0.2, "end": 1.4, "tokens": np.array([10])},
                {"start": 1.2, "end": 3.5, "tokens": np.array([20])},
            ]
        ],
    }
    segs = _extract_whisper_segments(
        out,
        _FakeTok(),
        chunk_start_sec=5.0,
        chunk_end_sec=7.5,
        duration_sec=10.0,
        prev_end_sec=4.8,
        detect_lang=True,
        detected_votes=votes,
    )
    assert votes["en"] == 1
    assert [(s.text, s.start_sec, s.end_sec) for s in segs] == [
        ("first line", 5.2, 6.4),
        ("second line", 6.4, 7.5),
    ]


def test_extract_whisper_segments_torch_tensor_stripped_bos_auto_lang() -> None:
    import torch

    class _FakeTok:
        def convert_ids_to_tokens(self, tid: int) -> str:
            return {50261: "<|de|>"}.get(tid, "tok")

        def decode(self, seq: list[int], skip_special_tokens: bool = True) -> str:
            return "hallo welt" if 10 in seq else ""

    votes: Counter[str] = Counter()
    # Transformers >=5.x returns a torch.Tensor `sequences` without BOS/lang tokens
    # and keeps the full sequence (including <|startoftranscript|><|de|>) in `seg["result"]`.
    out = {
        "sequences": torch.tensor([[50364, 10, 50464]]),
        "segments": [
            [
                {
                    "start": 0.1,
                    "end": 1.2,
                    "tokens": torch.tensor([50364, 10, 50464]),
                    "result": torch.tensor([50258, 50261, 50359, 50364, 10, 50464]),
                }
            ]
        ],
    }
    segs = _extract_whisper_segments(
        out,
        _FakeTok(),
        chunk_start_sec=0.0,
        chunk_end_sec=2.0,
        duration_sec=2.0,
        prev_end_sec=0.0,
        detect_lang=True,
        detected_votes=votes,
    )
    assert votes["de"] == 1
    assert len(segs) == 1 and segs[0].text == "hallo welt"

    # Also handle `seg["result"]` returned as a dict/ModelOutput containing `sequences`.
    votes2: Counter[str] = Counter()
    out["segments"][0][0]["result"] = {"sequences": torch.tensor([[50258, 50261, 50359, 50364, 10, 50464]])}
    segs2 = _extract_whisper_segments(
        out,
        _FakeTok(),
        chunk_start_sec=0.0,
        chunk_end_sec=2.0,
        duration_sec=2.0,
        prev_end_sec=0.0,
        detect_lang=True,
        detected_votes=votes2,
    )
    assert votes2["de"] == 1
    assert len(segs2) == 1 and segs2[0].text == "hallo welt"


def test_transcribe_with_vad_and_anchored_align_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from transformers import Wav2Vec2Config, Wav2Vec2ForCTC

    import chimera_cover.transcribe as tr_mod

    cache_dir = tmp_path / "models"
    _create_synthetic_whisper_bundle(cache_dir, monkeypatch)

    # Local minimal Wav2Vec2 bundle so this test stays self-contained.
    w2v_dir = cache_dir / "wav2vec2-en"
    w2v_dir.mkdir(parents=True, exist_ok=True)
    vocab = {"<pad>": 0, "|": 1, "A": 2, "B": 3, "H": 4, "E": 5, "L": 6, "O": 7}
    (w2v_dir / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (w2v_dir / "preprocessor_config.json").write_text(
        json.dumps({"sampling_rate": 16_000, "do_normalize": True}), encoding="utf-8"
    )
    Wav2Vec2ForCTC(
        Wav2Vec2Config(
            vocab_size=len(vocab),
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=32,
            conv_dim=(16, 16, 16, 16, 16, 16, 16),
            conv_stride=(5, 2, 2, 2, 2, 2, 2),
            conv_kernel=(10, 3, 3, 3, 3, 2, 2),
            pad_token_id=0,
        )
    ).save_pretrained(w2v_dir, safe_serialization=True)
    w2v_files = tuple(
        ModelFile(
            filename=p.name,
            url=f"https://huggingface.co/test/w2v/resolve/rev1/{p.name}",
            sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
            size_bytes=p.stat().st_size,
        )
        for p in sorted(w2v_dir.iterdir())
        if p.is_file()
    )
    monkeypatch.setitem(
        MODEL_REGISTRY,
        "wav2vec2-en",
        ModelSpec(
            model_id="wav2vec2-en",
            filename="wav2vec2-en",
            stage="align",
            size_bytes=sum(f.size_bytes for f in w2v_files),
            attribution="Synthetic Test",
            license_note="Apache-2.0",
            usage_caveat="Test fixture",
            ctc=CtcAlignParams(language="en", sample_rate=16_000, repo_id="test/w2v", revision="rev1"),
            files=w2v_files,
        ),
    )

    vad_bytes = b"synthetic-vad-onnx"
    vad_path = cache_dir / "silero_vad.onnx"
    vad_path.write_bytes(vad_bytes)
    monkeypatch.setitem(
        MODEL_REGISTRY,
        "synth-vad",
        ModelSpec(
            model_id="synth-vad",
            filename="silero_vad.onnx",
            stage="vad",
            url="https://raw.githubusercontent.com/snakers4/silero-vad/rev1/silero_vad.onnx",
            sha256=hashlib.sha256(vad_bytes).hexdigest(),
            size_bytes=len(vad_bytes),
            attribution="Synthetic VAD",
            license_note="MIT",
            usage_caveat="Test fixture",
            vad=VadParams(sample_rate=16_000, window_samples=512, context_samples=64),
        ),
    )

    def _fake_silero(mono_16k: np.ndarray, *_args: object, **_kwargs: object) -> np.ndarray:
        n_frames = (mono_16k.size + 511) // 512
        probs = np.zeros(n_frames, dtype=np.float32)
        probs[5 : min(n_frames, 80)] = 0.85
        return probs

    monkeypatch.setattr(tr_mod, "detect_speech_probs_silero", _fake_silero)

    sr = 48_000
    dur = 4.0
    t = np.arange(round(sr * dur), dtype=np.float32) / sr
    wav_path = tmp_path / "vocals.wav"
    sf.write(wav_path, (0.2 * np.sin(2.0 * np.pi * 220.0 * t)).reshape(-1, 1), sr, subtype="FLOAT")

    work_dir = tmp_path / "work"
    rc = cli_main(
        [
            "transcribe",
            str(wav_path),
            str(work_dir),
            "--lang",
            "en",
            "--model",
            "synth-whisper",
            "--vad-model",
            "synth-vad",
            "--models-dir",
            str(cache_dir),
            "--threads",
            "1",
            "--align",
            "-q",
        ]
    )
    assert rc == 0
    al_data = json.loads((work_dir / "alignment.json").read_text(encoding="utf-8"))
    assert al_data["diagnostics"]["windowed"] is True
    assert len(al_data["words"]) >= 1
    assert resolve_vad_model(None, models_dir=cache_dir) is None
