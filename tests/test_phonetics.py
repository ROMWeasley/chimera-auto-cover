"""Offline tests for CHIMERA IPA normalization, EN/DE G2P, and synthesis."""

from __future__ import annotations

import hashlib
import os
import unicodedata
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from chimera_cover.g2p_de import GermanG2P
from chimera_cover.g2p_en import EnglishG2P, arpabet_to_segments, load_cmudict
from chimera_cover.ir import BodyMix, Phrase, Segment, SongIR, SungNote, Syllable, VoiceConfig
from chimera_cover.models import MODEL_REGISTRY, ModelSpec
from chimera_cover.phonetics import (
    PhoneticsError,
    normalize_ipa_token,
    normalize_segment,
    normalize_syllable,
    validate_chimera_syllable,
    word_to_syllables,
)
from chimera_cover.render import render_song_ir


def test_normalize_ipa_token_handles_aliases_diacritics_and_calibrated_targets() -> None:
    assert normalize_ipa_token("ɡ")[0] == "g"
    assert normalize_ipa_token("ʧ")[0] == "tʃ"
    assert normalize_ipa_token("ʤ")[0] == "dʒ"
    assert normalize_ipa_token("t͡ʃ")[0] == "tʃ"
    assert normalize_ipa_token("aː")[0] == "a"
    assert normalize_ipa_token("aɪ̯")[0] == "aɪ"
    assert normalize_ipa_token("n̩")[0] == "n"
    assert normalize_ipa_token("/ˈɛː/")[0] == "ɛ"

    # Uncalibrated vowels remap cleanly onto CHIMERA's calibrated vowelTargets table.
    assert normalize_ipa_token("ʏ")[0] == "ø"
    assert normalize_ipa_token("ɔʏ")[0] == "ɔɪ"
    assert normalize_ipa_token("ɜ")[0] == "ɝ"

    # Composite calibrated CHIMERA symbols must NOT have their diacritics stripped.
    for sym in ("u̝", "l̪", "t̪", "æ̞", "ɑ̠", "u̠", "ʊ̠"):
        assert normalize_ipa_token(sym)[0] == sym

    # Precomposed and combining nasal/breathy/aspiration/palatalization modifiers.
    assert normalize_ipa_token("ã") == ("a", {"nasalized": True})
    assert normalize_ipa_token("ɛ\u0303") == ("ɛ", {"nasalized": True})
    assert normalize_ipa_token("ṳ") == ("u", {"breathy": True})
    assert normalize_ipa_token("pʰ") == ("p", {"aspirated": True})
    assert normalize_ipa_token("t˭") == ("t", {"aspirated": False})
    assert normalize_ipa_token("nʲ") == ("n", {"palatalized": True})

    # Unknown or non-IPA tokens must fail loudly rather than dropping silently.
    with pytest.raises(PhoneticsError):
        normalize_ipa_token("?")
    with pytest.raises(PhoneticsError):
        normalize_ipa_token("")


def test_normalize_segment_preserves_explicit_flags() -> None:
    seg = normalize_segment(Segment(ipa="tʰ", aspirated=False))
    assert seg.ipa == "t"
    assert seg.aspirated is False

    syl = normalize_syllable(
        Syllable(
            text="Glück",
            onset=[Segment(ipa="ɡ"), Segment(ipa="l")],
            nucleus=Segment(ipa="ʏ"),
            coda=[Segment(ipa="k")],
            word_end=True,
        )
    )
    assert [s.ipa for s in syl.onset] == ["g", "l"]
    assert syl.nucleus.ipa == "ø"
    validate_chimera_syllable(syl)


def test_load_cmudict_and_cache_verification(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dict_bytes = (
        ";;; synthetic BSD-2-Clause test fixture\n"
        "HELLO HH AH0 L OW1 # comment\n"
        "HELLO(2) HH EH1 L OW0\n"
        "WORLD W ER1 L D\n"
        "ROSE R OW1 Z\n"
        "CAT K AE1 T\n"
        "DOG D AO1 G\n"
    ).encode("utf-8")
    dict_path = tmp_path / "cmudict.dict"
    dict_path.write_bytes(dict_bytes)

    parsed = load_cmudict(dict_path)
    assert parsed["hello"] == "HH AH0 L OW1"
    assert "hello(2)" not in parsed
    assert parsed["world"] == "W ER1 L D"

    # Symlinked lexicons must be rejected.
    link_path = tmp_path / "link.dict"
    os.symlink(dict_path, link_path)
    with pytest.raises(PhoneticsError, match="symlink"):
        load_cmudict(link_path)

    # Missing cache falls back cleanly unless require_dict=True.
    empty_models = tmp_path / "empty_models"
    empty_models.mkdir()
    g2p_fallback = EnglishG2P.from_models_dir(empty_models)
    assert not g2p_fallback.has_lexicon
    with pytest.raises(PhoneticsError, match="not installed"):
        EnglishG2P.from_models_dir(empty_models, require_dict=True)

    # Verified cache is loaded; tampered cache raises PhoneticsError.
    pinned_dir = tmp_path / "pinned_models"
    pinned_dir.mkdir()
    cached_file = pinned_dir / "cmudict.dict"
    cached_file.write_bytes(dict_bytes)
    spec = ModelSpec(
        model_id="cmudict-en",
        filename="cmudict.dict",
        stage="g2p",
        url="https://raw.githubusercontent.com/cmusphinx/cmudict/rev/cmudict.dict",
        sha256=hashlib.sha256(dict_bytes).hexdigest(),
        size_bytes=len(dict_bytes),
        attribution="Test",
        license_note="BSD-2-Clause",
        usage_caveat="Synthetic fixture",
    )
    monkeypatch.setitem(MODEL_REGISTRY, "cmudict-en", spec)

    g2p_loaded = EnglishG2P.from_models_dir(pinned_dir, require_dict=True)
    assert g2p_loaded.has_lexicon

    cached_file.write_bytes(b"TAMPERED" + dict_bytes[8:])
    with pytest.raises(PhoneticsError, match="integrity"):
        EnglishG2P.from_models_dir(pinned_dir)


def test_english_g2p_dict_and_oov_rules() -> None:
    ah0 = arpabet_to_segments("AH0 AH1 ER0 ER1")
    assert [s.ipa for s in ah0] == ["ə", "ʌ", "ɚ", "ɝ"]
    assert [s.stress for s in ah0] == [0, 1, 0, 1]

    lexicon = {
        "cat": "K AE1 T",
        "dog": "D AO1 G",
        "rose": "R OW1 Z",
        "star": "S T AA1 R",
        "sky": "S K AY1",
        "spin": "S P IH1 N",
        "full": "F UH1 L",
        "wind": "W AY1 N D",
    }
    en = EnglishG2P(lexicon)

    # Homograph override (`wind` -> /wɪnd/).
    wind_syls = en.word_to_syllables("wind")
    assert len(wind_syls) == 1
    assert wind_syls[0].nucleus.ipa == "ɪ"

    # Possessive allomorphs (`/s/`, `/z/`, `/ɪz/`).
    assert [s.ipa for s in en.word_to_syllables("cat's")[-1].coda] == ["t", "s"]
    assert [s.ipa for s in en.word_to_syllables("dog's")[-1].coda] == ["g", "z"]
    rose_syls = en.word_to_syllables("rose's")
    assert [s.nucleus.ipa for s in rose_syls] == ["oʊ", "ɪ"]
    assert [s.ipa for s in rose_syls[-1].coda] == ["z"]

    # Unaspirated fortis stops after /s/ and dark coda /ɫ/.
    for word, stop in (("star", "t"), ("sky", "k"), ("spin", "p")):
        onset = en.word_to_syllables(word)[0].onset
        assert [s.ipa for s in onset] == ["s", stop]
        assert onset[1].aspirated is False
    assert [s.ipa for s in en.word_to_syllables("full")[0].coda] == ["ɫ"]

    # Pure OOV fallback words must produce valid, non-empty CHIMERA syllables.
    oov = EnglishG2P(None)
    for word in ("hello", "twinkle", "music", "nation", "shadow", "night", "world"):
        syls = oov.word_to_syllables(word)
        assert syls
        assert syls[-1].word_end is True
        for syl in syls:
            validate_chimera_syllable(syl)

    phrase_syls = oov.text_to_syllables("Hello world, night.")
    assert phrase_syls[-1].phrase_end is True
    assert any(s.phrase_end for s in phrase_syls[:-1])


def test_german_g2p_phonology_and_chimera_rules() -> None:
    de = GermanG2P()

    # Long vs short vowels + CHIMERA `u̝` and `ø` (for short ü).
    assert de.word_to_syllables("See")[0].nucleus.ipa == "e"
    assert de.word_to_syllables("Bett")[0].nucleus.ipa == "ɛ"
    assert de.word_to_syllables("gut")[0].nucleus.ipa == "u̝"
    assert de.word_to_syllables("und")[0].nucleus.ipa == "ʊ"
    assert de.word_to_syllables("schön")[0].nucleus.ipa == "ø"
    assert de.word_to_syllables("können")[0].nucleus.ipa == "œ"
    assert de.word_to_syllables("über")[0].nucleus.ipa == "y"
    assert de.word_to_syllables("Glück")[0].nucleus.ipa == "ø"

    # Diphthongs.
    assert de.word_to_syllables("mein")[0].nucleus.ipa == "aɪ"
    assert de.word_to_syllables("Haus")[0].nucleus.ipa == "aʊ"
    assert de.word_to_syllables("heute")[0].nucleus.ipa == "ɔɪ"
    assert de.word_to_syllables("Träume")[0].nucleus.ipa == "ɔɪ"

    # Centering diphthongs vs onset /ʁ/.
    for word in ("hier", "mehr", "Ohr", "Uhr", "für"):
        syls = de.word_to_syllables(word)
        assert len(syls) == 1
        assert syls[0].coda[0] == Segment(ipa="ɐ", dur=0.07)
    assert de.word_to_syllables("hören")[1].onset[0].ipa == "ʁ"
    assert de.word_to_syllables("rot")[0].onset[0].ipa == "ʁ"
    assert de.word_to_syllables("fahren")[1].onset[0].ipa == "ʁ"

    # Unstressed `-er` and `-e`.
    assert de.word_to_syllables("Wasser")[-1].nucleus.ipa == "ɐ"
    assert de.word_to_syllables("Vater")[-1].nucleus.ipa == "ɐ"
    assert de.word_to_syllables("immer")[-1].nucleus.ipa == "ɐ"
    assert de.word_to_syllables("Liebe")[-1].nucleus.ipa == "ə"
    assert de.word_to_syllables("Sonne")[-1].nucleus.ipa == "ə"

    # Ich-Laut vs Ach-Laut.
    assert de.word_to_syllables("ich")[0].coda[-1].ipa == "ç"
    assert de.word_to_syllables("Licht")[0].coda[0].ipa == "ç"
    assert de.word_to_syllables("Milch")[0].coda[-1].ipa == "ç"
    assert de.word_to_syllables("Mädchen")[1].onset[0].ipa == "ç"
    assert de.word_to_syllables("Nacht")[0].coda[0].ipa == "x"
    assert de.word_to_syllables("Buch")[0].coda[0].ipa == "x"
    assert de.word_to_syllables("auch")[0].coda[0].ipa == "x"

    # `sp`/`st` -> `ʃ` + unaspirated stop vs non-prefix `st` (`beste`, `gestern`, `fest`, `bist`).
    spiel = de.word_to_syllables("Spiel")
    assert [s.ipa for s in spiel[0].onset] == ["ʃ", "p"]
    assert spiel[0].onset[1].aspirated is False
    stein = de.word_to_syllables("Stein")
    assert [s.ipa for s in stein[0].onset] == ["ʃ", "t"]
    assert stein[0].onset[1].aspirated is False
    assert de.word_to_syllables("verstehen")[1].onset[0].ipa == "ʃ"
    assert de.word_to_syllables("aufstehen")[1].onset[0].ipa == "ʃ"
    assert de.word_to_syllables("beste")[1].onset[0].ipa == "s"
    assert de.word_to_syllables("gestern")[1].onset[0].ipa == "s"
    assert [s.ipa for s in de.word_to_syllables("fest")[0].coda] == ["s", "t"]
    assert [s.ipa for s in de.word_to_syllables("bist")[0].coda] == ["s", "t"]

    # Affricates, digraphs, Auslautverhärtung, `-ig`, and clear coda `l̪`.
    assert de.word_to_syllables("Zeit")[0].onset[0].ipa == "ts"
    assert de.word_to_syllables("Apfel")[1].onset[0].ipa == "pf"
    assert de.word_to_syllables("Deutsch")[0].coda[-1].ipa == "tʃ"
    assert de.word_to_syllables("singen")[0].coda[-1].ipa == "ŋ"
    assert de.word_to_syllables("danken")[0].coda[-1].ipa == "ŋ"
    assert [s.ipa for s in de.word_to_syllables("Quelle")[0].onset] == ["k", "v"]
    assert [s.ipa for s in de.word_to_syllables("Schnee")[0].onset] == ["ʃ", "n"]
    assert de.word_to_syllables("Tag")[0].coda[-1].ipa == "k"
    assert de.word_to_syllables("Tage")[1].onset[0].ipa == "g"
    assert de.word_to_syllables("Kind")[0].coda[-1].ipa == "t"
    assert de.word_to_syllables("Kinder")[1].onset[0].ipa == "d"
    assert de.word_to_syllables("ewig")[-1].coda[-1].ipa == "ç"
    assert de.word_to_syllables("ewige")[2].onset[0].ipa == "g"
    assert de.word_to_syllables("Welt")[0].coda[0].ipa == "l̪"
    assert de.word_to_syllables("still")[0].coda[0].ipa == "l̪"
    assert de.word_to_syllables("Liebe")[0].onset[0].ipa == "l"

    # Both NFC and NFD umlauts + `ß` must normalize cleanly.
    nfd_traeume = unicodedata.normalize("NFD", "Träume")
    assert de.word_to_syllables(nfd_traeume) == de.word_to_syllables("Träume")
    assert de.word_to_syllables("Straße")[1].onset[0].ipa == "s"


def test_vocabulary_chimera_inventory_invariant() -> None:
    en_words = (
        "hello", "world", "music", "light", "shadow", "night", "star", "sky", "heart", "dream",
        "water", "river", "mountain", "whisper", "singing", "echo", "twinkle", "nation", "golden",
        "silver", "rain", "wind", "fire", "stone", "ocean", "bridge", "voice", "time", "moon", "sun",
    )
    de_words = (
        "hallo", "Welt", "Musik", "Licht", "Schatten", "Nacht", "Stern", "Himmel", "Herz", "Traum",
        "Wasser", "Fluss", "Berg", "Flüstern", "singen", "Echo", "Glück", "schön", "Straße", "Zeit",
        "Mond", "Sonne", "Feuer", "Stein", "Meer", "Brücke", "Stimme", "Morgen", "Abend", "Regen",
        "hier", "mehr", "Ohr", "Uhr", "für",
    )
    for word in en_words:
        syls = word_to_syllables(word, language="en")
        assert syls
        for syl in syls:
            validate_chimera_syllable(syl)
    for word in de_words:
        syls = word_to_syllables(word, language="de")
        assert syls
        for syl in syls:
            validate_chimera_syllable(syl)


def test_g2p_bilingual_chimera_render_smoke(tmp_path: Path) -> None:
    en_syls = [
        *word_to_syllables("hello", language="en"),
        *word_to_syllables("world", language="en"),
    ]
    de_syls = [
        *word_to_syllables("Glück", language="de"),
        *word_to_syllables("schön", language="de"),
        *word_to_syllables("hier", language="de"),
        *word_to_syllables("Stein", language="de"),
    ]
    en_syls[-1].phrase_end = True
    de_syls[-1].phrase_end = True

    ir = SongIR(
        duration_sec=2.6,
        sample_rate=48_000,
        language="en+de",
        voice=VoiceConfig(body=BodyMix(female=0.5, child=0.0), epilarynx=0.45),
        phrases=[
            Phrase(
                t0_sec=0.10,
                notes=[SungNote(midi=62.0, beats=0.30, syl=s) for s in en_syls],
            ),
            Phrase(
                t0_sec=1.15,
                notes=[SungNote(midi=64.0, beats=0.30, syl=s) for s in de_syls],
            ),
        ],
    )
    out_wav = tmp_path / "g2p_smoke.wav"
    render_song_ir(ir, out_wav)

    samples, sr = sf.read(out_wav, dtype="float32")
    assert sr == 48_000
    assert np.all(np.isfinite(samples))
    rms = float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))
    assert rms > 0.005
