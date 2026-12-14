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
    expand_integer_words,
    normalize_ipa_token,
    normalize_segment,
    normalize_syllable,
    parse_vocalization_syllables,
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


def test_english_g2p_apostrophes_contractions_numbers_and_short_cv() -> None:
    lexicon = {
        "'em": "AH0 M",
        "em": "EH1 M",
        "'cause": "K AH0 Z",
        "'bout": "B AW1 T",
        "watchin'": "W AA1 CH IH0 N",
        "loving": "L AH1 V IH0 NG",
        "lovin": "L OW1 V IH0 N",
        "chilling": "CH IH1 L IH0 NG",
        "watching": "W AA1 CH IH0 NG",
        "make": "M EY1 K",
        "get": "G EH1 T",
        "would": "W UH1 D",
        "they": "DH EY1",
        "she": "SH IY1",
        "you": "Y UW1",
        "one": "W AH1 N",
        "hundred": "HH AH1 N D R AH0 D",
        "twenty": "T W EH1 N T IY0",
        "four": "F AO1 R",
    }
    en = EnglishG2P(lexicon)

    # Boundary-apostrophe CMUdict entries hit directly rather than stripping `'`.
    assert [s.ipa for s in en.word_to_segments("'em")] == ["ə", "m"]
    assert [s.ipa for s in en.word_to_segments("em")] == ["ɛ", "m"]
    assert [s.ipa for s in en.word_to_segments("'cause")] == ["k", "ə", "z"]
    assert [s.ipa for s in en.word_to_segments("'bout")] == ["b", "aʊ", "t"]
    assert [s.ipa for s in en.word_to_segments("watchin'")] == ["w", "ɑ", "tʃ", "ɪ", "n"]

    # Text tokenization preserves leading apostrophes.
    tok_syls = en.text_to_syllables("Get 'em watchin'!")
    assert [s.nucleus.ipa for s in tok_syls] == ["ɛ", "ə", "ɑ", "ɪ"]

    # `-in'` resolves via `-ing` before stripping `'` (avoids `lovin` surname trap), and `-in` also falls back.
    assert [s.ipa for s in en.word_to_segments("lovin'")] == ["l", "ʌ", "v", "ɪ", "n"]
    assert [s.ipa for s in en.word_to_segments("chillin'")] == ["tʃ", "ɪ", "l", "ɪ", "n"]
    assert [s.ipa for s in en.word_to_segments("watchin")] == ["w", "ɑ", "tʃ", "ɪ", "n"]

    # Internal-apostrophe compounds & OOV contractions.
    assert [s.ipa for s in en.word_to_segments("mak'em")] == ["m", "eɪ", "k", "ə", "m"]
    assert [s.ipa for s in en.word_to_segments("get'em")] == ["g", "ɛ", "t", "ə", "m"]
    assert [s.ipa for s in en.word_to_segments("don't")] == ["d", "oʊ", "n", "t"]
    assert [s.ipa for s in en.word_to_segments("won't")] == ["w", "oʊ", "n", "t"]
    assert [s.ipa for s in en.word_to_segments("wouldn't")] == ["w", "ʊ", "d", "ə", "n", "t"]
    assert [s.ipa for s in en.word_to_segments("i've")] == ["aɪ", "v"]
    assert [s.ipa for s in en.word_to_segments("they'll")] == ["ð", "eɪ", "l"]
    assert [s.ipa for s in en.word_to_segments("she'd")] == ["ʃ", "i", "d"]
    assert [s.ipa for s in en.word_to_segments("you're")] == ["j", "u", "ɹ"]

    # Numbers route through dictionary/fallback (`100` -> "one hundred", not OOV "own hundrd").
    assert [s.ipa for s in en.word_to_segments("100")] == ["w", "ʌ", "n", "h", "ʌ", "n", "d", "ɹ", "ə", "d"]
    assert [s.ipa for s in en.word_to_segments("24")] == ["t", "w", "ɛ", "n", "t", "i", "f", "ɔ", "ɹ"]

    # Pure OOV short CV `-e` words retain /i/ instead of silencing the only vowel.
    oov = EnglishG2P(None)
    for word, expected_onset in (("he", "h"), ("me", "m"), ("we", "w"), ("be", "b")):
        syls = oov.word_to_syllables(word)
        assert len(syls) == 1
        assert syls[0].onset[0].ipa == expected_onset
        assert syls[0].nucleus.ipa == "i"


def test_german_g2p_stems_loanwords_and_large_numbers() -> None:
    de = GermanG2P()

    # Exact non-prefix stems still keep `s t` / `s p` and initial stress.
    for non_prefix in ("beste", "gestern", "erste", "gespenst"):
        syls = de.word_to_syllables(non_prefix)
        assert syls[0].nucleus.stress == 1
        assert "ʃ" not in [s.ipa for s in syls[1].onset]

    # Real inseparable prefix + stem words must reduce `be-/ge-` and palatalize `ʃt`/`ʃp` on stem.
    for prefix_word, expected_stop in (
        ("bestehen", "t"),
        ("gestehen", "t"),
        ("gestalten", "t"),
        ("erstellen", "t"),
        ("gespannt", "p"),
        ("gesprochen", "p"),
    ):
        syls = de.word_to_syllables(prefix_word)
        assert len(syls) >= 2
        assert syls[0].nucleus.stress == 0
        assert syls[1].nucleus.stress == 1
        assert [s.ipa for s in syls[1].onset[:2]] == ["ʃ", expected_stop]
        assert syls[1].onset[1].aspirated is False

    # Common singing loanwords.
    assert de.word_to_syllables("yeah")[0].nucleus.ipa == "æ"
    assert [s.ipa for s in de.word_to_syllables("hey")[0].onset] == ["h"]
    assert de.word_to_syllables("hey")[0].nucleus.ipa == "eɪ"
    assert len(de.word_to_syllables("okay")) == 2
    assert len(de.word_to_syllables("baby")) == 2

    # Shared integer expansion handles DE >= 100 cleanly.
    assert expand_integer_words(100, language="de") == ["einhundert"]
    assert expand_integer_words(124, language="de") == ["einhundert", "vierundzwanzig"]
    assert expand_integer_words(2025, language="de") == ["zweitausend", "fünfundzwanzig"]
    for num in ("100", "124", "2025"):
        syls = de.word_to_syllables(num)
        assert len(syls) >= 3
        for syl in syls:
            validate_chimera_syllable(syl)


def test_tier1_non_lexical_vocalizations_and_render_smoke(tmp_path: Path) -> None:
    en = EnglishG2P(None)
    de = GermanG2P()

    # Sustained pure monophthongs (1 syllable, no diphthong off-glide).
    assert [s.nucleus.ipa for s in en.word_to_syllables("ooooh")] == ["u̝"]
    assert [s.nucleus.ipa for s in de.word_to_syllables("ooooh")] == ["o"]
    assert [s.nucleus.ipa for s in en.word_to_syllables("aaaah")] == ["ɑ"]
    assert [s.nucleus.ipa for s in en.word_to_syllables("eeee")] == ["i"]
    assert [s.nucleus.ipa for s in en.word_to_syllables("uuuh")] == ["u̝"]
    ohhh = en.word_to_syllables("ohhh")
    assert len(ohhh) == 1
    assert ohhh[0].nucleus.ipa == "o"
    assert ohhh[0].nucleus.breathy is True

    # Intervocalic `h` -> voiced glottal fricative `ɦ` keeping vocal fold vibration.
    ehe = en.word_to_syllables("eeeeeheheee")
    assert [s.nucleus.ipa for s in ehe] == ["i", "ɛ", "i"]
    assert ehe[0].onset == []
    assert [s.ipa for s in ehe[1].onset] == ["ɦ"]
    assert [s.ipa for s in ehe[2].onset] == ["ɦ"]
    hehe = en.word_to_syllables("hehe")
    assert [s.nucleus.ipa for s in hehe] == ["ɛ", "ɛ"]
    assert [s.ipa for s in hehe[0].onset] == ["h"]
    assert [s.ipa for s in hehe[1].onset] == ["ɦ"]

    oh_ho = de.word_to_syllables("oh-ho")
    assert [s.nucleus.ipa for s in oh_ho] == ["o", "o"]
    assert [s.ipa for s in oh_ho[1].onset] == ["ɦ"]

    # Staccato repeated vowels use crisp glottal stop `ʔ`.
    oh_oh_oh = en.word_to_syllables("oh-oh-oh")
    assert [s.nucleus.ipa for s in oh_oh_oh] == ["o", "o", "o"]
    assert oh_oh_oh[0].onset == []
    assert [s.ipa for s in oh_oh_oh[1].onset] == ["ʔ"]
    assert [s.ipa for s in oh_oh_oh[2].onset] == ["ʔ"]

    uh_oh = en.word_to_syllables("uh-oh")
    assert [s.nucleus.ipa for s in uh_oh] == ["ʌ", "o"]
    assert [s.ipa for s in uh_oh[1].onset] == ["ʔ"]

    # Nasal humming maps directly to nasal nucleus without trailing schwa.
    for hum in ("hmm", "mm", "mmm"):
        syls = en.word_to_syllables(hum)
        assert len(syls) == 1
        assert syls[0].nucleus.ipa == "m"
        assert syls[0].coda == []
        validate_chimera_syllable(syls[0])

    # Guard against false positives on ordinary lexical words.
    for lexical in ("ehe", "ohio", "see", "moon", "beam", "beste"):
        assert parse_vocalization_syllables(lexical, language="en") is None
        assert parse_vocalization_syllables(lexical, language="de") is None

    # End-to-end chimera-render smoke with nasal nucleus, `ɦ`, `ʔ`, `breathy`, and `melisma`.
    mel_base = en.word_to_syllables("ooooh")[0]
    mel_cont = Syllable(
        text="~",
        onset=[],
        nucleus=Segment(ipa="u̝", stress=1, breathy=True),
        coda=[],
        melisma=True,
        word_end=True,
        phrase_end=True,
    )
    hum_syl = en.word_to_syllables("hmm")[0]
    hum_syl.phrase_end = True
    staccato = en.word_to_syllables("oh-oh-oh")
    staccato[-1].phrase_end = True
    glottal_pulse = en.word_to_syllables("hehe")
    glottal_pulse[-1].phrase_end = True

    ir = SongIR(
        duration_sec=2.6,
        sample_rate=48_000,
        language="en",
        voice=VoiceConfig(body=BodyMix(female=0.4, child=0.0), epilarynx=0.70),
        phrases=[
            Phrase(t0_sec=0.10, notes=[SungNote(midi=60.0, beats=0.35, syl=hum_syl)]),
            Phrase(
                t0_sec=0.65,
                notes=[SungNote(midi=62.0, beats=0.18, syl=s) for s in staccato],
            ),
            Phrase(
                t0_sec=1.35,
                notes=[
                    SungNote(midi=64.0, beats=0.22, syl=glottal_pulse[0]),
                    SungNote(midi=64.0, beats=0.22, syl=glottal_pulse[1]),
                ],
            ),
            Phrase(
                t0_sec=1.95,
                notes=[
                    SungNote(midi=65.0, beats=0.25, syl=mel_base),
                    SungNote(midi=67.0, beats=0.25, syl=mel_cont),
                ],
            ),
        ],
    )
    out_wav = tmp_path / "voc_smoke.wav"
    render_song_ir(ir, out_wav)
    samples, sr = sf.read(out_wav, dtype="float32")
    assert sr == 48_000
    assert np.all(np.isfinite(samples))
    assert float(np.sqrt(np.mean(samples.astype(np.float64) ** 2))) > 0.005


def test_german_g2p_prefix_ch_tion_and_ends_fixes() -> None:
    de = GermanG2P()

    # Non-prefix roots must keep stressed stem vowels instead of reducing initial `be-/ge-/er-`.
    for word, expected_v in (
        ("gehen", "e"),
        ("geben", "e"),
        ("gegen", "e"),
        ("gerne", "ɛ"),
        ("besser", "ɛ"),
        ("beten", "e"),
        ("Erde", "ɛ"),
        ("Becher", "ɛ"),
    ):
        syls = de.word_to_syllables(word)
        assert syls[0].nucleus.ipa == expected_v, (word, syls)
        assert syls[0].nucleus.stress == 1, (word, syls)

    # `ch` allows long /yː/ in `Bücher`, while `cht` stays short /ɪ/ in `Licht`.
    assert de.word_to_syllables("Bücher")[0].nucleus.ipa == "y"
    assert de.word_to_syllables("Licht")[0].nucleus.ipa == "ɪ"

    # `-tion` uses /ts/ + stressed /oː/ rather than /t/ + initial stress.
    for word in ("Nation", "Station", "Aktion"):
        syls = de.word_to_syllables(word)
        assert [s.nucleus.ipa for s in syls[-2:]] == ["i", "o"]
        assert syls[-1].nucleus.stress == 1
        assert [s.ipa for s in syls[-2].onset] == ["ts"]

    # `-ends` / `-ens` reduce to schwa with final devoiced /ts/ for `-ends`.
    assert [s.ipa for s in de.word_to_syllables("Abends")[-1].coda] == ["n", "t", "s"]
    assert de.word_to_syllables("Abends")[-1].nucleus.ipa == "ə"
    for word in ("Morgens", "bestens", "erstens"):
        syls = de.word_to_syllables(word)
        assert syls[-1].nucleus.ipa == "ə"
        assert [s.ipa for s in syls[-1].coda] == ["n", "s"]


def test_mixed_vowel_and_cv_vocalizations_and_stretched_words() -> None:
    en = EnglishG2P({"yeah": "Y AE1", "no": "N OW1", "feel": "F IY1 L"})
    de = GermanG2P()

    # Mixed-vowel vocalization pulses (`eehoohohohohieeeoh`, `eieio`).
    eeh = en.word_to_syllables("eehoohohohohieeeoh")
    assert [s.nucleus.ipa for s in eeh] == ["i", "u̝", "o", "o", "o", "i", "o"]
    assert [s.ipa for s in eeh[1].onset] == ["ɦ"]
    assert eeh[-1].word_end is True
    for s in eeh:
        validate_chimera_syllable(s)

    eieio = en.word_to_syllables("eieio")
    assert [s.nucleus.ipa for s in eieio] == ["ɛ", "i", "ɛ", "i", "o"]

    # Repeated CV vocalization chains (`lalala`, `nanana`, `la-la-la`).
    lalala = en.word_to_syllables("lalala")
    assert len(lalala) == 3
    assert [s.nucleus.ipa for s in lalala] == ["ɑ", "ɑ", "ɑ"]
    assert all([seg.ipa for seg in s.onset] == ["l"] for s in lalala)
    nanana = de.word_to_syllables("na-na-na")
    assert len(nanana) == 3
    assert [s.nucleus.ipa for s in nanana] == ["ɑ", "ɑ", "ɑ"]
    assert all([seg.ipa for seg in s.onset] == ["n"] for s in nanana)

    # Guard against hijacking diphthongs or normal words (`ei`, `au`, `banana`).
    for lexical in ("ei", "au", "banana"):
        assert parse_vocalization_syllables(lexical, language="de") is None
        assert parse_vocalization_syllables(lexical, language="en") is None

    # Stretched lexical words collapse cleanly to base word + sustained vowel.
    assert [s.nucleus.ipa for s in en.word_to_syllables("yeaaaaah")] == ["æ"]
    assert [s.nucleus.ipa for s in en.word_to_syllables("noooooo")] == ["oʊ"]
    assert [s.nucleus.ipa for s in en.word_to_syllables("feeeel")] == ["i"]
    assert [s.nucleus.ipa for s in de.word_to_syllables("jaaaaa")] == ["a"]
    assert [s.nucleus.ipa for s in de.word_to_syllables("neeeein")] == ["aɪ"]
    assert [s.nucleus.ipa for s in de.word_to_syllables("lieeeebe")] == ["i", "ə"]
