"""Tests for SongIR v1 validation, serialization, and chimera-render synthesis."""

from __future__ import annotations

import math
import struct
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from chimera_cover.cli import main as cli_main
from chimera_cover.ir import (
    BodyMix,
    FrameTracks,
    Phrase,
    Segment,
    SongIR,
    SungNote,
    Syllable,
    VoiceConfig,
    WordSpan,
    load_song_ir,
    save_song_ir,
)
from chimera_cover.render import render_song_ir


def _syl(
    text: str,
    onset: list[str],
    nucleus: str,
    coda: list[str],
    *,
    word_end: bool = False,
    phrase_end: bool = False,
) -> Syllable:
    return Syllable(
        text=text,
        onset=[Segment(ipa=s) for s in onset],
        nucleus=Segment(ipa=nucleus),
        coda=[Segment(ipa=s) for s in coda],
        word_end=word_end,
        phrase_end=phrase_end,
    )


def _sample_bilingual_ir() -> SongIR:
    duration_sec = 1.8
    n_frames = 180
    f0_hz = [
        (293.66 if i * 0.01 < 0.9 else 329.63)
        * (2.0 ** ((18.0 * math.sin(2.0 * math.pi * 5.5 * (i * 0.01))) / 1200.0))
        for i in range(n_frames)
    ]
    return SongIR(
        duration_sec=duration_sec,
        sample_rate=48_000,
        language="en+de",
        bpm=120.0,
        downbeat_sec=0.12,
        voice=VoiceConfig(body=BodyMix(female=0.6, child=0.0), epilarynx=0.45),
        phrases=[
            Phrase(
                t0_sec=0.12,
                notes=[
                    SungNote(midi=62.0, beats=0.30, syl=_syl("hel-", ["h"], "ɛ", [])),
                    SungNote(midi=64.0, beats=0.45, syl=_syl("-lo", ["l"], "oʊ", [], word_end=True, phrase_end=True)),
                ],
            ),
            Phrase(
                t0_sec=0.95,
                notes=[
                    SungNote(midi=64.0, beats=0.35, syl=_syl("Glück", ["g", "l"], "ø", ["k"], word_end=True)),
                    SungNote(midi=64.0, beats=0.35, syl=_syl("ich", [], "ɪ", ["ç"], word_end=True, phrase_end=True)),
                ],
            ),
        ],
        words=[
            WordSpan(text="hello", start_sec=0.12, end_sec=0.87),
            WordSpan(text="Glück", start_sec=0.95, end_sec=1.30),
            WordSpan(text="ich", start_sec=1.30, end_sec=1.65),
        ],
        frames=FrameTracks(
            hop_samples=480,
            f0_hz=f0_hz,
            pressure_cmh2o=[9.5] * n_frames,
        ),
    )


def test_song_ir_json_roundtrip(tmp_path: Path) -> None:
    ir = _sample_bilingual_ir()
    ir_path = tmp_path / "song_ir.json"
    save_song_ir(ir, ir_path)
    loaded = load_song_ir(ir_path)
    assert loaded == ir
    req = loaded.to_render_request()
    assert req["sampleRate"] == 48_000
    assert VoiceConfig().f0_glide == pytest.approx(0.015)
    assert req["voice"]["body"] == {"female": 0.6, "child": 0.0}
    assert req["frames"]["hopSamples"] == 480
    assert len(req["phrases"]) == 2


@pytest.mark.parametrize(
    "mutator",
    [
        lambda ir: setattr(ir, "schema_version", 99),
        lambda ir: setattr(ir, "sample_rate", 4_000),
        lambda ir: setattr(ir, "duration_sec", 0.0),
        lambda ir: setattr(ir, "duration_sec", 4_000.0),
        lambda ir: setattr(ir, "duration_sec", float("nan")),
        lambda ir: setattr(ir.voice.body, "female", 1.2),
        lambda ir: setattr(ir.voice, "tension", -0.1),
        lambda ir: setattr(ir.frames, "hop_samples", 0),
        lambda ir: ir.frames.f0_hz.__setitem__(0, float("inf")),  # type: ignore[union-attr]
        lambda ir: setattr(ir.phrases[0].notes[0].syl.nucleus, "ipa", ""),
        lambda ir: setattr(ir.words[0], "end_sec", 0.05),
    ],
)
def test_song_ir_rejects_invalid_values(mutator) -> None:
    ir = _sample_bilingual_ir()
    mutator(ir)
    with pytest.raises(ValueError):
        ir.validate()


def test_render_song_ir_bilingual_and_tele(tmp_path: Path) -> None:
    ir = _sample_bilingual_ir()
    out_wav = tmp_path / "chimera_dry.wav"
    out_tele = tmp_path / "chimera.tele"
    req_copy = tmp_path / "render_request.json"

    updates: list[tuple[int, int]] = []
    render_song_ir(
        ir,
        out_wav,
        tele_path=out_tele,
        keep_request_path=req_copy,
        on_progress=lambda d, t: updates.append((d, t)),
    )
    assert updates and updates[0][0] == 0 and updates[-1][0] == updates[-1][1]

    assert req_copy.is_file()
    samples, sr = sf.read(out_wav, dtype="float32")
    expected_samples = round(ir.duration_sec * ir.sample_rate)
    assert sr == 48_000
    assert len(samples) == expected_samples
    assert np.all(np.isfinite(samples))
    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
    assert rms > 0.005

    tele = out_tele.read_bytes()
    assert tele[:4] == b"CHTL"
    frames, frame_len = struct.unpack("<II", tele[16:24])
    assert frames == 1 + expected_samples // 768
    assert len(tele) == 48 + 4 * frames * frame_len


def test_cli_render_song(tmp_path: Path) -> None:
    ir = _sample_bilingual_ir()
    ir_path = tmp_path / "song_ir.json"
    out_wav = tmp_path / "cli_out.wav"
    save_song_ir(ir, ir_path)

    rc = cli_main(["render-song", str(ir_path), str(out_wav), "--float"])
    assert rc == 0
    info = sf.info(out_wav)
    assert info.samplerate == 48_000
    assert info.subtype == "FLOAT"


def test_render_song_ir_preserves_pre_onset_consonant_airflow(tmp_path: Path) -> None:
    n_frames = 100
    pressure = [0.0] * 45 + [8.5] * (n_frames - 45)
    ir = SongIR(
        duration_sec=1.0,
        sample_rate=48_000,
        language="en",
        voice=VoiceConfig(),
        phrases=[
            Phrase(
                t0_sec=0.45,
                notes=[SungNote(midi=57.0, beats=0.45, syl=_syl("stɑ", ["s", "t"], "ɑ", [], word_end=True, phrase_end=True))],
            )
        ],
        words=[WordSpan(text="sta", start_sec=0.45, end_sec=0.90)],
        frames=FrameTracks(hop_samples=480, f0_hz=[220.0] * n_frames, pressure_cmh2o=pressure),
    )
    out_wav = tmp_path / "onset_airflow.wav"
    render_song_ir(ir, out_wav)
    samples, sr = sf.read(out_wav, dtype="float32")
    assert sr == 48_000
    pre_onset = samples[14_400:21_120]
    rms = float(np.sqrt(np.mean(pre_onset.astype(np.float64) ** 2)))
    assert rms > 0.002
