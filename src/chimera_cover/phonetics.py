"""CHIMERA IPA inventory, normalizer, syllabifier, and G2P dispatcher."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import replace
from pathlib import Path
from typing import Any

from chimera_cover.ir import Segment, Syllable

SUPPORTED_G2P_LANGUAGES = frozenset({"en", "de"})

# Exact calibrated monophthongs from CHIMERA `vowel_data.rs` / `vowelTargets.generated.json`.
# Note: `"ʏ"` is intentionally absent upstream; German short ü must map to `"ø"`.
CHIMERA_VOWELS: frozenset[str] = frozenset(
    {
        "i",
        "ɪ",
        "e",
        "ɛ",
        "æ",
        "a",
        "ɑ",
        "ɒ",
        "ɔ",
        "o",
        "ʊ",
        "u",
        "ʌ",
        "ə",
        "ɐ",
        "ɝ",
        "y",
        "ø",
        "œ",
        "ɨ",
        "ɯ",
        "ɤ",
        "ɿ",
        "ʅ",
        "u̠",
        "ʊ̠",
        "æ̞",
        "u̝",
        "ɑ̠",
    }
)

# Exact expandable diphthongs, triphthongs, and rhotic nuclei from CHIMERA `planner.rs`.
CHIMERA_DIPHTHONGS: frozenset[str] = frozenset(
    {
        "aɪ",
        "aʊ",
        "ɔɪ",
        "eɪ",
        "oʊ",
        "œy",
        "ɚ",
        "ie",
        "ʊɔ",
        "yœ",
        "ɑ̠i",
        "ɑ̠u̝",
        "oi",
        "ou̝",
        "æ̞i",
        "œi",
        "u̝i",
        "yi",
        "æ̞y",
        "eu̝",
        "iu̝",
        "ey",
        "iy",
        "ia",
        "iɛ",
        "iɑ",
        "iʊ",
        "ua",
        "uo",
        "uɑ",
        "uə",
        "yɛ",
        "əɝ",
        "aɝ",
        "uɔ",
        "u̠a",
        "u̠ɔ",
        "u̠ɑ",
        "u̠ə",
        "u̠aɪ",
        "u̠eɪ",
        "iʊ̠",
        "aʊ̠",
        "əʊ̠",
        "iaʊ̠",
        "iəʊ̠",
        "əʊ",
        "iaʊ",
        "iəʊ",
        "uaɪ",
        "ueɪ",
    }
)

# Exact consonant inventory from CHIMERA `inventory.rs` (including dental/clear `t̪` and `l̪`).
CHIMERA_CONSONANTS: frozenset[str] = frozenset(
    {
        "p",
        "b",
        "t",
        "t̪",
        "d",
        "ʈ",
        "ɖ",
        "c",
        "ɟ",
        "k",
        "g",
        "q",
        "ɢ",
        "ʔ",
        "m",
        "ɱ",
        "n",
        "ɳ",
        "ɲ",
        "ŋ",
        "ɴ",
        "ɸ",
        "β",
        "f",
        "v",
        "θ",
        "ð",
        "s",
        "z",
        "ʃ",
        "ʒ",
        "ʂ",
        "ʐ",
        "ç",
        "ʝ",
        "x",
        "ɣ",
        "χ",
        "ʁ",
        "ħ",
        "ʕ",
        "h",
        "ɦ",
        "ɬ",
        "ɮ",
        "ts",
        "dz",
        "tʃ",
        "dʒ",
        "ɕ",
        "ʑ",
        "tɕ",
        "dʑ",
        "tʂ",
        "dʐ",
        "pf",
        "w",
        "ʋ",
        "ɹ",
        "ɻ",
        "j",
        "ɥ",
        "ɰ",
        "l",
        "l̪",
        "ɫ",
        "ɭ",
        "ʎ",
        "ɾ",
        "ɽ",
        "r",
        "ʀ",
        "ʙ",
    }
)

CHIMERA_NUCLEI: frozenset[str] = CHIMERA_VOWELS | CHIMERA_DIPHTHONGS
CHIMERA_ALL_SYMBOLS: frozenset[str] = CHIMERA_NUCLEI | CHIMERA_CONSONANTS

_GLOTTAL_CONSONANTS: frozenset[str] = frozenset({"ʔ", "h", "ɦ"})

_PRECOMPOSED_MARKS: tuple[tuple[str, str], ...] = (
    ("ã", "a\u0303"),
    ("õ", "o\u0303"),
    ("ẽ", "e\u0303"),
    ("ĩ", "i\u0303"),
    ("ũ", "u\u0303"),
    ("ỹ", "y\u0303"),
    ("ṳ", "u\u0324"),
)

_IPA_ALIASES: tuple[tuple[str, str], ...] = (
    ("ɡ", "g"),
    ("ʧ", "tʃ"),
    ("ʤ", "dʒ"),
    ("ʦ", "ts"),
    ("ʣ", "dz"),
    ("r̥", "r"),
)

# Map common IPA vowels that lack entries in `vowelTargets.generated.json` to nearest targets.
_UNCALIBRATED_FALLBACKS: dict[str, str] = {
    "ʏ": "ø",
    "ɔʏ": "ɔɪ",
    "ɜ": "ɝ",
    "ɵ": "ø",
    "ɘ": "ə",
    "ɞ": "œ",
    "ɶ": "œ",
    "ᵻ": "ɪ",
    "ᵿ": "ʊ",
}

_STRIP_SYMBOLS = frozenset(
    {
        "ː",
        ":",
        "\u0361",  # tie bar above
        "\u035c",  # tie bar below
        "\u032f",  # non-syllabic
        "\u0329",  # syllabic
        "ˈ",
        "ˌ",
    }
)

_SPELL_VOWELS_EN = frozenset("aeiouy")
_SPELL_VOWELS_DE = frozenset("aeiouyäöü")
_DIGRAPHS_EN = frozenset({"th", "sh", "ch", "ph", "wh", "ck", "gh"})
_TRIGRAPHS_DE = frozenset({"sch"})
_DIGRAPHS_DE = frozenset({"ch", "ck", "pf", "tz", "sp", "st", "ph", "th"})
_WORD_SPLIT_RE = re.compile(r"([.,;:!?\n]+)")


class PhoneticsError(RuntimeError):
    """Raised when IPA normalization, dictionary loading, or G2P fails."""


def is_chimera_vowel(ipa: str) -> bool:
    """Return True if ipa is a calibrated CHIMERA monophthong or expandable diphthong."""
    return ipa in CHIMERA_NUCLEI


def is_chimera_consonant(ipa: str) -> bool:
    """Return True if ipa is a CHIMERA consonant symbol."""
    return ipa in CHIMERA_CONSONANTS


def is_chimera_symbol(ipa: str) -> bool:
    """Return True if ipa is directly accepted by CHIMERA's Segment fields."""
    return ipa in CHIMERA_ALL_SYMBOLS


def _apply_aliases(token: str) -> str:
    for src, dst in _IPA_ALIASES:
        if src in token:
            token = token.replace(src, dst)
    return token


def normalize_ipa_token(raw_ipa: str) -> tuple[str, dict[str, Any]]:
    """Normalize an IPA token onto CHIMERA's exact calibrated symbol inventory.

    Returns ``(normalized_ipa, segment_flags)`` where ``segment_flags`` holds
    boolean modifiers extracted from IPA diacritics (``nasalized``, ``breathy``,
    ``aspirated``, ``palatalized``).
    """
    if not isinstance(raw_ipa, str):
        raise PhoneticsError(f"IPA token must be a string, got {type(raw_ipa).__name__}")

    tok = raw_ipa.strip().strip("/[]").strip()
    if not tok:
        raise PhoneticsError("IPA token must not be empty")

    tok = unicodedata.normalize("NFC", tok)
    for composed, expanded in _PRECOMPOSED_MARKS:
        if composed in tok:
            tok = tok.replace(composed, expanded)

    flags: dict[str, Any] = {}
    out_chars: list[str] = []
    for ch in tok:
        if ch == "\u0303":
            flags["nasalized"] = True
        elif ch == "\u0324" or ch == "ʱ":
            flags["breathy"] = True
        elif ch == "ʰ":
            flags["aspirated"] = True
        elif ch == "˭":
            flags["aspirated"] = False
        elif ch == "ʲ":
            flags["palatalized"] = True
        elif ch in _STRIP_SYMBOLS:
            continue
        else:
            out_chars.append(ch)

    tok = _apply_aliases("".join(out_chars))

    # Check calibrated symbols BEFORE stripping any remaining combining marks so
    # CHIMERA composite targets like `u̝`, `l̪`, `t̪`, `æ̞`, `ɑ̠`, `u̠`, `ʊ̠` stay intact.
    if tok not in CHIMERA_ALL_SYMBOLS:
        tok = _UNCALIBRATED_FALLBACKS.get(tok, tok)

    if tok not in CHIMERA_ALL_SYMBOLS:
        stripped = "".join(ch for ch in tok if not unicodedata.combining(ch))
        stripped = _apply_aliases(stripped)
        tok = _UNCALIBRATED_FALLBACKS.get(stripped, stripped)

    if tok not in CHIMERA_ALL_SYMBOLS:
        raise PhoneticsError(f"unsupported CHIMERA IPA symbol: {raw_ipa!r} (normalized: {tok!r})")

    # Only vowels carry `nasalized`; only non-glottal consonants carry `palatalized`.
    if not is_chimera_vowel(tok):
        flags.pop("nasalized", None)
    if is_chimera_vowel(tok) or tok in _GLOTTAL_CONSONANTS:
        flags.pop("palatalized", None)

    return tok, flags


def normalize_segment(seg: Segment) -> Segment:
    """Return a copy of seg normalized to CHIMERA IPA without clobbering explicit flags."""
    ipa, extracted = normalize_ipa_token(seg.ipa)
    return replace(
        seg,
        ipa=ipa,
        nasalized=seg.nasalized if seg.nasalized is not None else extracted.get("nasalized"),
        breathy=seg.breathy if seg.breathy is not None else extracted.get("breathy"),
        aspirated=seg.aspirated if seg.aspirated is not None else extracted.get("aspirated"),
        palatalized=seg.palatalized if seg.palatalized is not None else extracted.get("palatalized"),
    )


def validate_chimera_syllable(syl: Syllable) -> None:
    """Validate structural bounds and CHIMERA phoneme inventory membership."""
    syl.validate("syllable")
    for idx, seg in enumerate(syl.onset):
        if seg.ipa not in CHIMERA_ALL_SYMBOLS:
            raise PhoneticsError(f"syllable.onset[{idx}] has unsupported CHIMERA IPA {seg.ipa!r}")

    if syl.melisma is True and syl.nucleus.ipa == "":
        pass
    elif syl.nucleus.ipa not in CHIMERA_NUCLEI:
        raise PhoneticsError(
            f"syllable.nucleus has unsupported CHIMERA vowel/diphthong {syl.nucleus.ipa!r}"
        )

    for idx, seg in enumerate(syl.coda):
        # Allow vocalic codas such as `ɐ` for German centering diphthongs.
        if seg.ipa not in CHIMERA_ALL_SYMBOLS:
            raise PhoneticsError(f"syllable.coda[{idx}] has unsupported CHIMERA IPA {seg.ipa!r}")


def normalize_syllable(syl: Syllable) -> Syllable:
    """Normalize all segments in a Syllable and verify CHIMERA compatibility."""
    onset = [normalize_segment(seg) for seg in syl.onset]
    if syl.melisma is True and syl.nucleus.ipa == "":
        nucleus = replace(syl.nucleus)
    else:
        nucleus = normalize_segment(syl.nucleus)
    coda = [normalize_segment(seg) for seg in syl.coda]
    normalized = replace(syl, onset=onset, nucleus=nucleus, coda=coda)
    validate_chimera_syllable(normalized)
    return normalized


def syllabify_segments(
    segments: list[Segment],
    legal_onsets: frozenset[str],
) -> list[tuple[list[Segment], Segment, list[Segment]]]:
    """Split segment stream into (onset, nucleus, coda) triples via maximal onset."""
    vowel_indices = [idx for idx, seg in enumerate(segments) if is_chimera_vowel(seg.ipa)]
    if not vowel_indices:
        return []

    syllables: list[tuple[list[Segment], Segment, list[Segment]]] = []
    start = 0
    for n, v_idx in enumerate(vowel_indices):
        end = len(segments)
        if n + 1 < len(vowel_indices):
            next_v = vowel_indices[n + 1]
            between = segments[v_idx + 1 : next_v]
            onset_len = 0
            for k in range(len(between), 0, -1):
                cluster = "".join(seg.ipa for seg in between[len(between) - k :])
                if cluster in legal_onsets:
                    onset_len = k
                    break
            end = next_v - onset_len

        onset = list(segments[start:v_idx])
        nucleus = segments[v_idx]
        coda = list(segments[v_idx + 1 : end])
        syllables.append((onset, nucleus, coda))
        start = end

    return syllables


def split_word_spelling(word: str, n_syllables: int, *, language: str = "en") -> list[str]:
    """Split a display word into n_syllables readable chunks at vowel groups."""
    if n_syllables <= 0:
        return []
    if n_syllables == 1 or not word:
        return [word] if n_syllables == 1 else ["~"] * n_syllables

    vowel_letters = _SPELL_VOWELS_DE if language == "de" else _SPELL_VOWELS_EN
    lower = word.lower()

    groups: list[list[int]] = []
    i = 0
    while i < len(lower):
        if lower[i] in vowel_letters:
            start = i
            while i < len(lower) and lower[i] in vowel_letters:
                i += 1
            groups.append([start, i])
        else:
            i += 1

    # Drop English silent trailing `e` (but keep consonant + `le` as a syllable, e.g. `lit-tle`).
    if language == "en" and len(groups) > 1 and len(lower) >= 2:
        silent_e = lower[-1] == "e" and lower[-2] not in vowel_letters
        cons_le = (
            len(lower) >= 3
            and lower[-2:] == "le"
            and lower[-3] not in vowel_letters
            and lower[-3] != "l"
        )
        if silent_e and not cons_le and groups[-1][0] + 1 == len(lower):
            groups.pop()

    if len(groups) < n_syllables:
        return [word] + ["~"] * (n_syllables - 1)

    while len(groups) > n_syllables:
        last = groups.pop()
        groups[-1][1] = last[1]

    cuts: list[int] = [0]
    for idx in range(len(groups) - 1):
        a = groups[idx][1]
        b = groups[idx + 1][0]
        gap = b - a
        if language == "de" and gap >= 3 and lower[b - 3 : b] in _TRIGRAPHS_DE:
            cuts.append(b - 3)
        elif gap >= 2 and lower[b - 2 : b] in (_DIGRAPHS_DE if language == "de" else _DIGRAPHS_EN):
            cuts.append(b - 2)
        else:
            cuts.append(a if gap <= 1 else a + gap // 2)
    cuts.append(len(word))

    return [word[cuts[idx] : cuts[idx + 1]] for idx in range(len(cuts) - 1)]


def _validate_language(language: str) -> str:
    lang = language.strip().lower() if isinstance(language, str) else ""
    if lang not in SUPPORTED_G2P_LANGUAGES:
        supported = ", ".join(sorted(SUPPORTED_G2P_LANGUAGES))
        raise ValueError(f"unsupported G2P language {language!r}; expected one of: {supported}")
    return lang


def _get_g2p(
    language: str,
    *,
    models_dir: str | Path | None = None,
    dict_path: str | Path | None = None,
):
    lang = _validate_language(language)
    if lang == "de":
        from chimera_cover.g2p_de import GermanG2P

        return GermanG2P()

    from chimera_cover.g2p_en import EnglishG2P, load_cmudict

    if dict_path is not None:
        return EnglishG2P(load_cmudict(dict_path))
    return EnglishG2P.from_models_dir(models_dir=models_dir)


def word_to_syllables(
    word: str,
    *,
    language: str = "en",
    models_dir: str | Path | None = None,
    dict_path: str | Path | None = None,
) -> list[Syllable]:
    """Convert one English or German word into validated CHIMERA Syllables."""
    g2p = _get_g2p(language, models_dir=models_dir, dict_path=dict_path)
    return g2p.word_to_syllables(word)


def text_to_syllables(
    text: str,
    *,
    language: str = "en",
    models_dir: str | Path | None = None,
    dict_path: str | Path | None = None,
) -> list[Syllable]:
    """Convert English or German lyrics text into validated CHIMERA Syllables."""
    g2p = _get_g2p(language, models_dir=models_dir, dict_path=dict_path)
    return g2p.text_to_syllables(text)


def split_lyrics_phrases(text: str) -> list[str]:
    """Split lyrics text into phrase chunks while preserving punctuation triggers."""
    return [part for part in _WORD_SPLIT_RE.split(text) if part]
