"""Offline tests for Stage 3a SafeTensors Wav2Vec2 CTC forced alignment."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from chimera_cover.align import (
    ALIGNMENT_SCHEMA_VERSION,
    AlignedWord,
    AlignmentError,
    LyricsAlignment,
    TargetWord,
    align_lyrics,
    ctc_forced_align,
    load_alignment,
    load_lyrics_file,
    prepare_lyric_targets,
    save_alignment,
    score_ctc_emissions,
)
from chimera_cover.cli import main as cli_main
from chimera_cover.models import MODEL_REGISTRY, CtcAlignParams, ModelFile, ModelSpec

EN_VOCAB: dict[str, int] = {
    "<pad>": 0,
    "<s>": 1,
    "</s>": 2,
    "<unk>": 3,
    "|": 4,
    "E": 5,
    "T": 6,
    "A": 7,
    "O": 8,
    "N": 9,
    "I": 10,
    "H": 11,
    "S": 12,
    "R": 13,
    "D": 14,
    "L": 15,
    "U": 16,
    "M": 17,
    "W": 18,
    "C": 19,
    "F": 20,
    "G": 21,
    "Y": 22,
    "P": 23,
    "B": 24,
    "V": 25,
    "K": 26,
    "'": 27,
    "X": 28,
    "J": 29,
    "Q": 30,
    "Z": 31,
}

DE_VOCAB: dict[str, int] = {
    "|": 0,
    "a": 1,
    "b": 2,
    "c": 3,
    "d": 4,
    "e": 5,
    "f": 6,
    "g": 7,
    "h": 8,
    "i": 9,
    "j": 10,
    "k": 11,
    "l": 12,
    "m": 13,
    "n": 14,
    "o": 15,
    "p": 16,
    "q": 17,
    "r": 18,
    "s": 19,
    "t": 20,
    "u": 21,
    "v": 22,
    "w": 23,
    "x": 24,
    "y": 25,
    "z": 26,
    "ß": 27,
    "ä": 28,
    "ö": 29,
    "ü": 30,
    "[UNK]": 31,
    "[PAD]": 32,
}


def _make_emissions(frame_tokens: list[int], vocab_size: int, *, peak_prob: float = 0.94) -> np.ndarray:
    t_len = len(frame_tokens)
    other_prob = (1.0 - peak_prob) / max(1, vocab_size - 1)
    probs = np.full((t_len, vocab_size), other_prob, dtype=np.float32)
    for t, tok in enumerate(frame_tokens):
        probs[t, tok] = peak_prob
    return np.log(probs).astype(np.float32)


def test_prepare_lyric_targets_en_and_de_normalization() -> None:
    en_lyrics = """
    [Verse 1]
    Don’t stop — café!

    [Chorus]
    Sing it.
    """
    en_targets = prepare_lyric_targets(en_lyrics, EN_VOCAB)
    assert [(w.text, w.normalized, w.line_index) for w in en_targets] == [
        ("Don’t", "DON'T", 0),
        ("stop", "STOP", 0),
        ("café", "CAFE", 0),
        ("Sing", "SING", 1),
        ("it", "IT", 1),
    ]
    assert en_targets[0].token_ids == tuple(EN_VOCAB[c] for c in "DON'T")

    de_lyrics = """
    [Strophe 1]
    Große Straße, über-all!
    Schön & heiß.
    """
    de_targets = prepare_lyric_targets(de_lyrics, DE_VOCAB)
    assert [(w.text, w.normalized, w.line_index) for w in de_targets] == [
        ("Große", "große", 0),
        ("Straße", "straße", 0),
        ("über", "über", 0),
        ("all", "all", 0),
        ("Schön", "schön", 1),
        ("heiß", "heiß", 1),
    ]
    assert DE_VOCAB["ß"] in de_targets[0].token_ids

    with pytest.raises(AlignmentError, match="no alignable"):
        prepare_lyric_targets("[Intro]\n... !!! ---", EN_VOCAB)


def test_ctc_forced_align_exact_boundaries_repeated_chars_and_delimiters() -> None:
    # "HELLO WORLD": repeated 'L' requires a blank frame between the two L's.
    # Also test boundary '|' delimiter and zero-gap legato boundary.
    targets = prepare_lyric_targets("HELLO ALL IN", EN_VOCAB)
    p = EN_VOCAB["<pad>"]
    d = EN_VOCAB["|"]
    # Frames (25 frames @ 0.02s = 0.50s):
    # 0..1: <pad>
    # 2..8: H E L <pad> L O  -> frames 2..8 (start=0.04s, end=0.18s)
    # 9..10: | | (word delimiter)
    # 11..15: A L <pad> L L -> frames 11..15 (start=0.22s, end=0.32s)
    # 16..18: I N N         -> zero-gap legato right after ALL (start=0.32s, end=0.38s)
    # 19..24: <pad>
    seq = [
        p, p,
        EN_VOCAB["H"], EN_VOCAB["E"], EN_VOCAB["L"], p, EN_VOCAB["L"], EN_VOCAB["O"],
        d, d,
        EN_VOCAB["A"], EN_VOCAB["L"], p, EN_VOCAB["L"], EN_VOCAB["L"],
        EN_VOCAB["I"], EN_VOCAB["N"], EN_VOCAB["N"],
        p, p, p, p, p, p, p,
    ]
    log_probs = _make_emissions(seq, len(EN_VOCAB), peak_prob=0.95)
    aligned = ctc_forced_align(
        log_probs,
        targets,
        blank_id=p,
        word_delim_id=d,
        frame_duration_sec=0.02,
        duration_sec=len(seq) * 0.02,
    )
    assert [w.normalized for w in aligned] == ["HELLO", "ALL", "IN"]
    assert aligned[0].start_sec == pytest.approx(2 * 0.02)
    assert aligned[0].end_sec == pytest.approx(8 * 0.02)
    assert aligned[1].start_sec == pytest.approx(10 * 0.02)
    assert aligned[1].end_sec == pytest.approx(15 * 0.02)
    assert aligned[2].start_sec == pytest.approx(15 * 0.02)
    assert aligned[2].end_sec == pytest.approx(18 * 0.02)
    assert all(w.confidence > 0.9 for w in aligned)

    # Too few frames for repeated-char target must fail clearly.
    short_lp = _make_emissions([p, p, p], len(EN_VOCAB))
    with pytest.raises(AlignmentError, match="audio too short"):
        ctc_forced_align(
            short_lp,
            [TargetWord("ALL", "ALL", (EN_VOCAB["A"], EN_VOCAB["L"], EN_VOCAB["L"]), 0)],
            blank_id=p,
            frame_duration_sec=0.02,
            duration_sec=0.06,
        )


def test_lyrics_alignment_validation_json_roundtrip_and_word_spans(tmp_path: Path) -> None:
    alignment = LyricsAlignment(
        source_path="/tmp/vocals.wav",
        language="de",
        model_id="wav2vec2-de",
        duration_sec=1.5,
        sample_rate=16_000,
        frame_duration_sec=0.02,
        words=[
            AlignedWord("Hallo", "hallo", 0.1, 0.5, 0.92, line_index=0),
            AlignedWord("Welt", "welt", 0.55, 1.1, 0.88, line_index=0),
        ],
        mean_confidence=0.90,
    )
    out = save_alignment(alignment, tmp_path / "alignment.json")
    loaded = load_alignment(out)
    assert loaded.schema_version == ALIGNMENT_SCHEMA_VERSION
    assert loaded.language == "de"
    assert [w.text for w in loaded.words] == ["Hallo", "Welt"]

    spans = loaded.to_word_spans()
    assert len(spans) == 2
    assert spans[0].text == "Hallo"
    assert spans[1].end_sec == pytest.approx(1.1)

    bad = LyricsAlignment(
        source_path="/tmp/vocals.wav",
        language="en",
        model_id="wav2vec2-en",
        duration_sec=1.0,
        words=[
            AlignedWord("one", "ONE", 0.3, 0.6, 0.9),
            AlignedWord("two", "TWO", 0.5, 0.8, 0.9),
        ],
        mean_confidence=0.9,
    )
    with pytest.raises(ValueError, match="overlaps"):
        bad.validate()


def _create_synthetic_wav2vec2_bundle(
    cache_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    model_id: str = "synth-w2v2",
    bundle_name: str = "synth-w2v2",
) -> Path:
    from transformers import Wav2Vec2Config, Wav2Vec2ForCTC

    bundle_dir = cache_dir / bundle_name
    bundle_dir.mkdir(parents=True, exist_ok=True)

    cfg = Wav2Vec2Config(
        vocab_size=len(EN_VOCAB),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        conv_dim=(16, 16, 16, 16, 16, 16, 16),
        conv_stride=(5, 2, 2, 2, 2, 2, 2),
        conv_kernel=(10, 3, 3, 3, 3, 2, 2),
        pad_token_id=EN_VOCAB["<pad>"],
        bos_token_id=EN_VOCAB["<s>"],
        eos_token_id=EN_VOCAB["</s>"],
        feat_extract_norm="group",
        num_conv_pos_embeddings=16,
        num_conv_pos_embedding_groups=4,
    )
    model = Wav2Vec2ForCTC(cfg)
    model.eval()
    model.save_pretrained(bundle_dir, safe_serialization=True)

    (bundle_dir / "vocab.json").write_text(json.dumps(EN_VOCAB), encoding="utf-8")
    (bundle_dir / "preprocessor_config.json").write_text(
        json.dumps({"do_normalize": True, "sampling_rate": 16_000}),
        encoding="utf-8",
    )

    files: list[ModelFile] = []
    for fname in ("config.json", "preprocessor_config.json", "vocab.json", "model.safetensors"):
        data = (bundle_dir / fname).read_bytes()
        files.append(
            ModelFile(
                filename=fname,
                url=f"https://huggingface.co/test/{bundle_name}/resolve/rev1/{fname}",
                sha256=hashlib.sha256(data).hexdigest(),
                size_bytes=len(data),
            )
        )

    spec = ModelSpec(
        model_id=model_id,
        filename=bundle_name,
        stage="align",
        size_bytes=sum(f.size_bytes for f in files),
        attribution="Synthetic Test",
        license_note="Apache-2.0",
        usage_caveat="Test fixture",
        ctc=CtcAlignParams(language="en", sample_rate=16_000, repo_id=f"test/{bundle_name}", revision="rev1"),
        files=tuple(files),
    )
    monkeypatch.setitem(MODEL_REGISTRY, model_id, spec)
    return bundle_dir


def test_align_lyrics_and_cli_end_to_end_offline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cache_dir = tmp_path / "models"
    bundle_dir = _create_synthetic_wav2vec2_bundle(cache_dir, monkeypatch)

    sr = 48_000
    dur = 1.2
    t = np.arange(round(sr * dur), dtype=np.float32) / sr
    wave = 0.25 * np.sin(2.0 * np.pi * 220.0 * t)
    stereo = np.column_stack([wave, 0.8 * wave])
    wav_path = tmp_path / "vocals.wav"
    sf.write(wav_path, stereo, sr, subtype="FLOAT")

    lyrics_path = tmp_path / "lyrics.txt"
    lyrics_text = "[Verse 1]\nHello world\nSecond line\n"
    lyrics_path.write_text(lyrics_text, encoding="utf-8")

    stages: list[str] = []
    progress: list[tuple[str, int, int]] = []
    alignment, out_json = align_lyrics(
        wav_path,
        lyrics_text,
        tmp_path / "work",
        language="en",
        model_id="synth-w2v2",
        models_dir=cache_dir,
        num_threads=1,
        on_stage=lambda s, _: stages.append(s),
        on_progress=lambda s, d, tot: progress.append((s, d, tot)),
    )
    assert out_json is not None and out_json.is_file()
    assert stages == ["load", "score", "align", "write"]
    assert progress[0] == ("score", 0, 1)
    assert progress[-1] == ("score", 1, 1)
    assert alignment.duration_sec == pytest.approx(dur)
    assert [w.text for w in alignment.words] == ["Hello", "world", "Second", "line"]
    assert [w.line_index for w in alignment.words] == [0, 0, 1, 1]
    for prev, nxt in zip(alignment.words, alignment.words[1:]):
        assert prev.end_sec <= nxt.start_sec + 1e-6

    # Exercise multi-chunk emission scoring & overlap trimming directly.
    mono_16k = np.sin(2.0 * np.pi * 220.0 * np.arange(19_200, dtype=np.float32) / 16_000.0)
    chunk_prog: list[tuple[int, int]] = []
    lp_multi = score_ctc_emissions(
        mono_16k,
        bundle_dir,
        num_threads=1,
        chunk_sec=0.5,
        overlap_sec=0.1,
        on_progress=lambda d, tot: chunk_prog.append((d, tot)),
    )
    assert lp_multi.ndim == 2 and lp_multi.shape[1] == len(EN_VOCAB)
    assert lp_multi.shape[0] > 40
    assert chunk_prog[0][0] == 0 and chunk_prog[-1][0] == chunk_prog[-1][1] == 3

    # CLI align command (normal + quiet).
    cli_work = tmp_path / "cli_work"
    rc = cli_main(
        [
            "align",
            str(wav_path),
            str(lyrics_path),
            str(cli_work),
            "--lang",
            "en",
            "--model",
            "synth-w2v2",
            "--models-dir",
            str(cache_dir),
            "--threads",
            "1",
            "--no-color",
        ]
    )
    assert rc == 0
    cap = capsys.readouterr()
    assert "Lyrics Alignment" in cap.out
    assert "4 words across 2 lines" in cap.out
    assert "Scoring CTC emissions (synth-w2v2): 100%" in cap.err
    assert (cli_work / "alignment.json").is_file()

    rc_q = cli_main(
        [
            "align",
            str(wav_path),
            str(lyrics_path),
            str(tmp_path / "cli_work_q"),
            "--model",
            "synth-w2v2",
            "--models-dir",
            str(cache_dir),
            "--threads",
            "1",
            "-q",
        ]
    )
    assert rc_q == 0
    q_cap = capsys.readouterr()
    assert "alignment ->" in q_cap.out
    assert "4 words" in q_cap.out
    assert q_cap.err == ""


def test_align_rejects_bad_inputs_and_security_violations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "empty_models"
    wav = tmp_path / "ok.wav"
    sf.write(wav, 0.1 * np.ones((4_800, 1), dtype=np.float32), 48_000, subtype="FLOAT")

    with pytest.raises(AlignmentError, match="URLs"):
        align_lyrics("https://example.com/vocals.wav", "hello", models_dir=cache_dir)

    with pytest.raises(AlignmentError, match="not installed"):
        align_lyrics(wav, "hello", language="en", models_dir=cache_dir)

    with pytest.raises(AlignmentError, match="expected 'align'"):
        align_lyrics(wav, "hello", model_id="uvr-mdx-voc-ft", models_dir=cache_dir)

    with pytest.raises(ValueError, match="unsupported language"):
        align_lyrics(wav, "hello", language="fr", models_dir=cache_dir)

    nan_models = tmp_path / "nan_models"
    _create_synthetic_wav2vec2_bundle(
        nan_models,
        monkeypatch,
        model_id="synth-nan",
        bundle_name="synth-nan",
    )
    nan_wav = tmp_path / "nan.wav"
    sf.write(nan_wav, np.full((1_000, 1), np.nan, dtype=np.float32), 48_000, subtype="FLOAT")
    with pytest.raises(AlignmentError, match="non-finite"):
        align_lyrics(nan_wav, "hello", model_id="synth-nan", models_dir=nan_models)

    big_lyrics = tmp_path / "big.txt"
    big_lyrics.write_text("hello world " * 20, encoding="utf-8")
    with pytest.raises(AlignmentError, match="too large"):
        load_lyrics_file(big_lyrics, max_bytes=16)

    with pytest.raises(AlignmentError, match="URLs"):
        load_lyrics_file("file:///etc/passwd")
