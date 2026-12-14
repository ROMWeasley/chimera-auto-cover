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
CHIMERA_NASAL_NUCLEI: frozenset[str] = frozenset({"m", "n", "ŋ"})
CHIMERA_SYLLABLE_NUCLEI: frozenset[str] = CHIMERA_NUCLEI | CHIMERA_NASAL_NUCLEI
CHIMERA_ALL_SYMBOLS: frozenset[str] = CHIMERA_NUCLEI | CHIMERA_CONSONANTS

VOCALIZATION_GLOTTAL_FRICATIVE_DUR_SEC = 0.05
VOCALIZATION_GLOTTAL_STOP_DUR_SEC = 0.04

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

_EN_ONES = (
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
)
_EN_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
_DE_ONES = (
    "null",
    "eins",
    "zwei",
    "drei",
    "vier",
    "fünf",
    "sechs",
    "sieben",
    "acht",
    "neun",
    "zehn",
    "elf",
    "zwölf",
    "dreizehn",
    "vierzehn",
    "fünfzehn",
    "sechzehn",
    "siebzehn",
    "achtzehn",
    "neunzehn",
)
_DE_TENS = (
    "",
    "",
    "zwanzig",
    "dreißig",
    "vierzig",
    "fünfzig",
    "sechzig",
    "siebzig",
    "achtzig",
    "neunzig",
)

_NON_VOCALIZATION_WORDS = frozenset({"ehe", "ohio"})
_HUM_RE = re.compile(r"^(h*)(m+|n+)h*$")
_HUM_ALTERNATING_RE = re.compile(r"^(m+)(h+)(m+)h*$")
_HYPHEN_VOWEL_PART_RE = re.compile(r"^(h*)([aeiouäöü]+)(h*)$")
_HYPHEN_NASAL_PART_RE = re.compile(r"^(h*)([mn]+)(h*)$")
_SUSTAINED_VOWEL_RE = re.compile(r"^(h*)([aeiouäöü]+)(h*)$")
_VOCAL_PULSE_TOKEN_RE = re.compile(r"^[aeiouäöüh]+$")
_VOCAL_PULSE_GROUP_RE = re.compile(r"(h*)([aeiouäöü]+)")
_CV_VOCALIZATION_PART_RE = re.compile(r"^([ln])([aeiouäöü]+)(h*)$")
_CV_VOCALIZATION_CHAIN_RE = re.compile(r"^(?:l[aeiouäöü]+h*){3,}$|^(?:n[aeiouäöü]+h*){3,}$")
_CV_VOCALIZATION_SYLLABLE_RE = re.compile(r"([ln])([aeiouäöü]+)(h*)")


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
    elif syl.nucleus.ipa not in CHIMERA_SYLLABLE_NUCLEI:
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


def expand_integer_words(value: int, *, language: str = "en") -> list[str]:
    """Expand a non-negative integer into pronounceable English or German words."""
    if value < 0:
        return []
    lang = language.strip().lower()
    if lang == "de":
        if value < 20:
            return [_DE_ONES[value]]
        if value < 100:
            tens, rem = divmod(value, 10)
            if rem == 0:
                return [_DE_TENS[tens]]
            unit = "ein" if rem == 1 else _DE_ONES[rem]
            return [f"{unit}und{_DE_TENS[tens]}"]
        if value < 1000:
            hundreds, rem = divmod(value, 100)
            prefix = "ein" if hundreds == 1 else _DE_ONES[hundreds]
            word = f"{prefix}hundert"
            return [word, *expand_integer_words(rem, language="de")] if rem else [word]
        if value < 10_000:
            thousands, rem = divmod(value, 1000)
            prefix = "ein" if thousands == 1 else _DE_ONES[thousands]
            word = f"{prefix}tausend"
            return [word, *expand_integer_words(rem, language="de")] if rem else [word]
        return [_DE_ONES[int(ch)] for ch in str(value)]

    if value < 20:
        return [_EN_ONES[value]]
    if value < 100:
        tens, rem = divmod(value, 10)
        return [_EN_TENS[tens]] + ([_EN_ONES[rem]] if rem else [])
    if value < 1000:
        hundreds, rem = divmod(value, 100)
        out = [_EN_ONES[hundreds], "hundred"]
        if rem:
            out.extend(expand_integer_words(rem, language="en"))
        return out
    if value < 10_000:
        thousands, rem = divmod(value, 1000)
        out = [_EN_ONES[thousands], "thousand"]
        if rem:
            out.extend(expand_integer_words(rem, language="en"))
        return out
    return [_EN_ONES[int(ch)] for ch in str(value)]


def _vocalization_vowel_ipa(vowel_run: str, trailing_h: int, *, language: str) -> str | None:
    """Map a uniform vowel run in a non-lexical vocalization to a pure CHIMERA monophthong."""
    if not vowel_run or len(set(vowel_run)) != 1:
        return None
    ch = vowel_run[0]
    n = len(vowel_run)
    if ch == "a":
        return "ɑ"
    if ch == "i":
        return "i"
    if ch == "e":
        return "i" if n >= 2 else "ɛ"
    if ch == "o":
        if language == "en" and n >= 2 and trailing_h > 0:
            return "u̝"
        return "o"
    if ch == "u":
        if language == "en" and n == 1:
            return "ʌ"
        return "u̝"
    if ch == "ä":
        return "ɛ"
    if ch == "ö":
        return "ø"
    if ch == "ü":
        return "y"
    return None


def _split_uniform_vowel_runs(vowel_run: str) -> list[str]:
    """Split a mixed vowel string such as ``ieeeo`` into uniform runs ``['i', 'eee', 'o']``."""
    if not vowel_run:
        return []
    runs: list[str] = []
    start = 0
    for idx in range(1, len(vowel_run)):
        if vowel_run[idx] != vowel_run[start]:
            runs.append(vowel_run[start:idx])
            start = idx
    runs.append(vowel_run[start:])
    return runs


def _vocalization_vowel_ipas(
    vowel_run: str,
    trailing_h: int,
    *,
    language: str,
) -> list[tuple[str, str]] | None:
    """Map a possibly mixed vowel run into pure CHIMERA monophthongs, merging identical IPAs."""
    sub_runs = _split_uniform_vowel_runs(vowel_run)
    if not sub_runs:
        return None
    mapped: list[tuple[str, str]] = []
    for idx, sub in enumerate(sub_runs):
        sub_trail = trailing_h if idx == len(sub_runs) - 1 else 0
        ipa = _vocalization_vowel_ipa(sub, sub_trail, language=language)
        if ipa is None:
            return None
        if mapped and mapped[-1][1] == ipa:
            prev_text, _ = mapped[-1]
            mapped[-1] = (prev_text + sub, ipa)
        else:
            mapped.append((sub, ipa))
    return mapped


def _build_cv_vocalization_syllables(
    cv_groups: list[tuple[str, str, str]],
    *,
    language: str,
) -> list[Syllable] | None:
    """Build pure monophthong CV syllables for repeated vocalization chains like ``lalala``."""
    cv_syllables: list[Syllable] = []
    for idx, (cons, v_run, trail_h) in enumerate(cv_groups):
        ipas = _vocalization_vowel_ipas(v_run, len(trail_h), language=language)
        if ipas is None:
            return None
        for sub_idx, (sub_text, ipa) in enumerate(ipas):
            is_sub_last = sub_idx == len(ipas) - 1
            cv_syllables.append(
                Syllable(
                    text=f"{cons}{sub_text}" if sub_idx == 0 else sub_text,
                    onset=[Segment(ipa=cons)] if sub_idx == 0 else [],
                    nucleus=Segment(
                        ipa=ipa,
                        stress=1 if (idx == 0 and sub_idx == 0) else 0,
                        breathy=True if (is_sub_last and len(trail_h) >= 2) else None,
                    ),
                    coda=[],
                )
            )
    return _finalize_vocalization(cv_syllables) if cv_syllables else None


def _finalize_vocalization(syllables: list[Syllable]) -> list[Syllable]:
    normalized = [normalize_syllable(syl) for syl in syllables]
    if normalized:
        normalized[-1].word_end = True
    return normalized


def parse_vocalization_syllables(word: str, *, language: str = "en") -> list[Syllable] | None:
    """Parse Tier 1 non-lexical vocalizations into pure monophthong/nasal CHIMERA Syllables.

    Returns ``None`` for ordinary lexical words so normal G2P handles them unchanged.
    """
    if not isinstance(word, str):
        return None
    lang = language.strip().lower()
    if lang not in SUPPORTED_G2P_LANGUAGES:
        lang = "en"

    normalized = unicodedata.normalize("NFC", word).replace("\u2019", "'").replace("\u2018", "'").strip()
    clean = normalized.lower().strip("'")
    if not clean or clean in _NON_VOCALIZATION_WORDS:
        return None

    # 1. Nasal humming (`hmm`, `mm`, `mmm`, `mhm`, `nnn`): map directly to nasal nuclei without schwa.
    alt_hum = _HUM_ALTERNATING_RE.fullmatch(clean)
    if alt_hum is not None:
        m1, _h, m2 = alt_hum.groups()
        breathy = clean.endswith("hh")
        return _finalize_vocalization(
            [
                Syllable(
                    text=m1,
                    onset=[],
                    nucleus=Segment(ipa="m", stress=1),
                    coda=[],
                ),
                Syllable(
                    text=f"h{m2}",
                    onset=[Segment(ipa="ɦ", dur=VOCALIZATION_GLOTTAL_FRICATIVE_DUR_SEC)],
                    nucleus=Segment(ipa="m", stress=0, breathy=True if breathy else None),
                    coda=[],
                ),
            ]
        )

    hum_match = _HUM_RE.fullmatch(clean)
    if hum_match is not None:
        lead_h, nasal_run = hum_match.groups()
        if len(nasal_run) >= 2 or len(lead_h) >= 1:
            onset = (
                [Segment(ipa="ɦ", dur=VOCALIZATION_GLOTTAL_FRICATIVE_DUR_SEC)]
                if lead_h
                else []
            )
            breathy = clean.endswith("hh")
            return _finalize_vocalization(
                [
                    Syllable(
                        text=normalized,
                        onset=onset,
                        nucleus=Segment(
                            ipa=nasal_run[0],
                            stress=1,
                            breathy=True if breathy else None,
                        ),
                        coda=[],
                    )
                ]
            )

    # 2. Hyphenated vocalized/staccato pulses (`oh-ho`, `ha-ha`, `oh-oh-oh`, `uh-oh`, `mm-hmm`).
    if "-" in clean:
        parts = [p for p in clean.split("-") if p]
        if len(parts) >= 2:
            parsed_parts: list[Syllable] = []
            valid_all = True
            for idx, part in enumerate(parts):
                v_match = _HYPHEN_VOWEL_PART_RE.fullmatch(part)
                n_match = _HYPHEN_NASAL_PART_RE.fullmatch(part)
                if v_match is not None:
                    lead_h, v_run, trail_h = v_match.groups()
                    if len(parts) == 2 and all(len(p) == 1 for p in parts):
                        valid_all = False
                        break
                    ipa = _vocalization_vowel_ipa(v_run, len(trail_h), language=lang)
                    if ipa is None:
                        valid_all = False
                        break
                elif n_match is not None:
                    lead_h, n_run, trail_h = n_match.groups()
                    if len(n_run) < 2 and not lead_h:
                        valid_all = False
                        break
                    ipa = n_run[0]
                else:
                    valid_all = False
                    break

                if idx == 0:
                    onset = [Segment(ipa="h")] if lead_h else []
                elif lead_h:
                    onset = [Segment(ipa="ɦ", dur=VOCALIZATION_GLOTTAL_FRICATIVE_DUR_SEC)]
                else:
                    onset = [Segment(ipa="ʔ", dur=VOCALIZATION_GLOTTAL_STOP_DUR_SEC)]

                parsed_parts.append(
                    Syllable(
                        text=part,
                        onset=onset,
                        nucleus=Segment(
                            ipa=ipa,
                            stress=1 if idx == 0 else 0,
                            breathy=True if len(trail_h) >= 2 else None,
                        ),
                        coda=[],
                    )
                )
            if valid_all and parsed_parts:
                return _finalize_vocalization(parsed_parts)
            # Hyphenated repeated CV vocalization chains (`la-la-la`, `na-na-na`).
            if len(parts) >= 3:
                cv_matches = [_CV_VOCALIZATION_PART_RE.fullmatch(p) for p in parts]
                if all(m is not None for m in cv_matches):
                    cv_groups = [m.groups() for m in cv_matches if m is not None]
                    if len({g[0] for g in cv_groups}) == 1:
                        cv_syllables = _build_cv_vocalization_syllables(cv_groups, language=lang)
                        if cv_syllables is not None:
                            return cv_syllables
        return None

    # 3. Single sustained repeated-letter vowel (`ooooh`, `aaaah`, `eeee`, `uuuh`, `ohhh`, `haaah`).
    sustained = _SUSTAINED_VOWEL_RE.fullmatch(clean)
    if sustained is not None:
        lead_h, v_run, trail_h = sustained.groups()
        is_sustained = (
            (len(set(v_run)) == 1)
            and (
                len(v_run) >= 3
                or (len(v_run) == 2 and len(trail_h) >= 1)
                or (len(v_run) == 1 and len(trail_h) >= 2)
            )
        )
        if is_sustained:
            ipa = _vocalization_vowel_ipa(v_run, len(trail_h), language=lang)
            if ipa is not None:
                onset = [Segment(ipa="h")] if lead_h else []
                return _finalize_vocalization(
                    [
                        Syllable(
                            text=normalized,
                            onset=onset,
                            nucleus=Segment(
                                ipa=ipa,
                                stress=1,
                                breathy=True if len(trail_h) >= 2 else None,
                            ),
                            coda=[],
                        )
                    ]
                )

    # 4. Single-token intervocalic-h & mixed-vowel vocalized pulses (`eeeeeheheee`, `eehoohohohohieeeoh`).
    if _VOCAL_PULSE_TOKEN_RE.fullmatch(clean):
        groups = _VOCAL_PULSE_GROUP_RE.findall(clean)
        allow_mixed_single = (
            len(groups) == 1
            and (
                len(_split_uniform_vowel_runs(groups[0][1])) >= 3
                or any(len(r) >= 3 for r in _split_uniform_vowel_runs(groups[0][1]))
            )
        )
        if len(groups) >= 2 or allow_mixed_single:
            trail_h_len = len(clean) - len(clean.rstrip("h"))
            pulse_syllables: list[Syllable] = []
            for idx, (h_run, v_run) in enumerate(groups):
                # Intervocalic `ooh` inside a multi-pulse token maps `o{2,}` to `u̝` in EN.
                effective_trail = 1 if (idx < len(groups) - 1 or trail_h_len > 0) else 0
                ipas = _vocalization_vowel_ipas(v_run, effective_trail, language=lang)
                if ipas is None:
                    return None
                is_last_group = idx == len(groups) - 1
                for sub_idx, (sub_text, ipa) in enumerate(ipas):
                    is_first_sub = sub_idx == 0
                    is_last_sub = is_last_group and (sub_idx == len(ipas) - 1)
                    if idx == 0 and is_first_sub:
                        onset = [Segment(ipa="h")] if h_run else []
                    elif is_first_sub:
                        onset = [Segment(ipa="ɦ", dur=VOCALIZATION_GLOTTAL_FRICATIVE_DUR_SEC)]
                    else:
                        onset = []
                    pulse_syllables.append(
                        Syllable(
                            text=(
                                (f"{h_run}{sub_text}" if is_first_sub else sub_text)
                                + ("h" * trail_h_len if is_last_sub else "")
                            ),
                            onset=onset,
                            nucleus=Segment(
                                ipa=ipa,
                                stress=1 if (idx == 0 and is_first_sub) else 0,
                                breathy=True if (is_last_sub and trail_h_len >= 2) else None,
                            ),
                            coda=[],
                        )
                    )
            return _finalize_vocalization(pulse_syllables)

    # 5. Unhyphenated repeated CV vocalization chains (`lalala`, `nanana`, `laaaalaaaala`).
    if _CV_VOCALIZATION_CHAIN_RE.fullmatch(clean):
        cv_groups = _CV_VOCALIZATION_SYLLABLE_RE.findall(clean)
        if len(cv_groups) >= 3:
            cv_syllables = _build_cv_vocalization_syllables(cv_groups, language=lang)
            if cv_syllables is not None:
                return cv_syllables

    return None


def is_vocalization_word(word: str, *, language: str = "en") -> bool:
    """Return True when word parses as a Tier 1 non-lexical vocalization."""
    return parse_vocalization_syllables(word, language=language) is not None
