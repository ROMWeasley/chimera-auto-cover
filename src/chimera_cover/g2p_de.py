"""German (Hochdeutsch) rule-based G2P and CHIMERA syllabifier."""

from __future__ import annotations

import re
import unicodedata

from chimera_cover.ir import Segment, Syllable
from chimera_cover.phonetics import (
    PhoneticsError,
    expand_integer_words,
    is_chimera_vowel,
    normalize_syllable,
    parse_vocalization_syllables,
    split_lyrics_phrases,
    split_word_spelling,
    syllabify_segments,
)

GERMAN_ONSETS: frozenset[str] = frozenset(
    {
        "p",
        "b",
        "t",
        "d",
        "k",
        "g",
        "f",
        "v",
        "s",
        "z",
        "ʃ",
        "ʒ",
        "ç",
        "x",
        "ʁ",
        "h",
        "m",
        "n",
        "l",
        "j",
        "pf",
        "ts",
        "tʃ",
        "dʒ",
        "pl",
        "bl",
        "kl",
        "gl",
        "fl",
        "ʃl",
        "pʁ",
        "bʁ",
        "tʁ",
        "dʁ",
        "kʁ",
        "gʁ",
        "fʁ",
        "ʃʁ",
        "kn",
        "gn",
        "ʃn",
        "ʃm",
        "ʃp",
        "ʃt",
        "ʃv",
        "sp",
        "st",
        "sk",
        "kv",
        "tsv",
        "pfl",
        "pfʁ",
        "ʃpl",
        "ʃpʁ",
        "ʃtʁ",
    }
)

_INSEPARABLE_PREFIXES = ("ver", "zer", "ent", "emp", "be", "ge", "er", "miss")
_SEPARABLE_SP_ST_PREFIXES = (
    "zurück",
    "wieder",
    "unter",
    "über",
    "nach",
    "auf",
    "aus",
    "ein",
    "mit",
    "vor",
    "weg",
    "ab",
    "an",
    "um",
    "zu",
)
# Non-prefix stems beginning with `be-/ge-/er- + st/sp` where the cluster is not a morpheme boundary.
_NON_PREFIX_ST_SP_EXACT: frozenset[str] = frozenset(
    {
        "best",
        "beste",
        "bester",
        "bestes",
        "besten",
        "bestem",
        "bestens",
        "bestie",
        "bestien",
        "bestseller",
        "geste",
        "gesten",
        "gestern",
        "gestrig",
        "gestrige",
        "gestrigen",
        "gestriger",
        "gestriges",
        "gestik",
        "gestikulieren",
        "erst",
        "erste",
        "erster",
        "erstes",
        "ersten",
        "erstem",
        "erstens",
        "erstmal",
        "erstmals",
        "erstling",
        "erstklassig",
        "gespenst",
        "gespenster",
        "gespenstern",
        "gespenstisch",
        "gespenstische",
        "gespenstischen",
    }
)
_NON_PREFIX_COMPOUND_PREFIXES: tuple[str, ...] = (
    "bestzeit",
    "bestleistung",
    "bestpreis",
    "bestnote",
    "bestmarke",
    "bestform",
    "erstausgabe",
    "ersthilfe",
    "ersthelfer",
    "erstsemester",
    "erstwagen",
    "erstwahl",
    "vorgestern",
    "übergestern",
)
# Non-prefix roots starting with `be-`, `ge-`, or `er-` whose initial syllable is the stressed stem.
_NON_INSEPARABLE_PREFIX_EXACT: frozenset[str] = frozenset(
    {
        "becher",
        "bechern",
        "bechers",
        "beere",
        "beeren",
        "beide",
        "beiden",
        "beider",
        "beides",
        "beine",
        "beinen",
        "berg",
        "berge",
        "bergen",
        "besen",
        "besser",
        "bessere",
        "besseren",
        "besserer",
        "besseres",
        "bessern",
        "bessert",
        "bete",
        "beten",
        "betest",
        "betet",
        "bett",
        "betten",
        "erbe",
        "erben",
        "erde",
        "erden",
        "erdig",
        "ernst",
        "ernste",
        "ernte",
        "ernten",
        "gebe",
        "geben",
        "gegen",
        "gegend",
        "gehe",
        "gehen",
        "gehst",
        "geht",
        "geige",
        "geigen",
        "geist",
        "geister",
        "gelb",
        "gelbe",
        "geld",
        "gelder",
        "gern",
        "gerne",
    }
)

_SPELLING_VOWELS = frozenset("aeiouyäöü")
_BACK_VOWELS_ORTHO = frozenset("aou")
_FRONT_E_I = frozenset("eiäöyü")
_CODA_DEVOICE_MAP: dict[str, str] = {
    "b": "p",
    "d": "t",
    "g": "k",
    "z": "s",
    "v": "f",
}

# High-frequency German function words and irregular vowel-length stems.
# All entries use CHIMERA-calibrated IPA (`u̝` for long /uː/, `ø` for short ü, `ɐ` for vocalic r).
_CLOSED_CLASS: dict[str, tuple[tuple[str, int], ...]] = {
    "der": (("d", 0), ("e", 1), ("ʁ", 0)),
    "die": (("d", 0), ("i", 1)),
    "das": (("d", 0), ("a", 1), ("s", 0)),
    "den": (("d", 0), ("e", 1), ("n", 0)),
    "dem": (("d", 0), ("e", 1), ("m", 0)),
    "des": (("d", 0), ("ɛ", 1), ("s", 0)),
    "ein": (("aɪ", 1), ("n", 0)),
    "eine": (("aɪ", 1), ("n", 0), ("ə", 0)),
    "in": (("ɪ", 1), ("n", 0)),
    "im": (("ɪ", 1), ("m", 0)),
    "an": (("a", 1), ("n", 0)),
    "am": (("a", 1), ("m", 0)),
    "ab": (("a", 1), ("p", 0)),
    "ob": (("ɔ", 1), ("p", 0)),
    "um": (("ʊ", 1), ("m", 0)),
    "mit": (("m", 0), ("ɪ", 1), ("t", 0)),
    "bis": (("b", 0), ("ɪ", 1), ("s", 0)),
    "was": (("v", 0), ("a", 1), ("s", 0)),
    "es": (("ɛ", 1), ("s", 0)),
    "man": (("m", 0), ("a", 1), ("n", 0)),
    "ich": (("ɪ", 1), ("ç", 0)),
    "dich": (("d", 0), ("ɪ", 1), ("ç", 0)),
    "mich": (("m", 0), ("ɪ", 1), ("ç", 0)),
    "sich": (("z", 0), ("ɪ", 1), ("ç", 0)),
    "bin": (("b", 0), ("ɪ", 1), ("n", 0)),
    "hat": (("h", 0), ("a", 1), ("t", 0)),
    "von": (("f", 0), ("ɔ", 1), ("n", 0)),
    "vom": (("f", 0), ("ɔ", 1), ("m", 0)),
    "zum": (("ts", 0), ("ʊ", 1), ("m", 0)),
    "zur": (("ts", 0), ("u̝", 1), ("ʁ", 0)),
    "vor": (("f", 0), ("o", 1), ("ʁ", 0)),
    "für": (("f", 0), ("y", 1), ("ʁ", 0)),
    "nur": (("n", 0), ("u̝", 1), ("ʁ", 0)),
    "wir": (("v", 0), ("i", 1), ("ʁ", 0)),
    "mir": (("m", 0), ("i", 1), ("ʁ", 0)),
    "dir": (("d", 0), ("i", 1), ("ʁ", 0)),
    "ihr": (("i", 1), ("ʁ", 0)),
    "ihm": (("i", 1), ("m", 0)),
    "ihn": (("i", 1), ("n", 0)),
    "er": (("e", 1), ("ʁ", 0)),
    "wer": (("v", 0), ("e", 1), ("ʁ", 0)),
    "her": (("h", 0), ("e", 1), ("ʁ", 0)),
    "sehr": (("z", 0), ("e", 1), ("ʁ", 0)),
    "mehr": (("m", 0), ("e", 1), ("ʁ", 0)),
    "gut": (("g", 0), ("u̝", 1), ("t", 0)),
    "rot": (("ʁ", 0), ("o", 1), ("t", 0)),
    "schön": (("ʃ", 0), ("ø", 1), ("n", 0)),
    "groß": (("g", 0), ("ʁ", 0), ("o", 1), ("s", 0)),
    "hoch": (("h", 0), ("o", 1), ("x", 0)),
    "nach": (("n", 0), ("a", 1), ("x", 0)),
    "buch": (("b", 0), ("u̝", 1), ("x", 0)),
    "fuß": (("f", 0), ("u̝", 1), ("s", 0)),
    "tag": (("t", 0), ("a", 1), ("k", 0)),
    "weg": (("v", 0), ("e", 1), ("k", 0)),
    "mond": (("m", 0), ("o", 1), ("n", 0), ("t", 0)),
    "bist": (("b", 0), ("ɪ", 1), ("s", 0), ("t", 0)),
    # Common singing loanwords & interjections in German pop lyrics.
    "yeah": (("j", 0), ("æ", 1)),
    "hey": (("h", 0), ("eɪ", 1)),
    "okay": (("o", 0), ("k", 0), ("eɪ", 1)),
    "ok": (("o", 0), ("k", 0), ("eɪ", 1)),
    "baby": (("b", 0), ("eɪ", 1), ("b", 0), ("i", 0)),
    "yo": (("j", 0), ("o", 1)),
    "cool": (("k", 0), ("u̝", 1), ("l", 0)),
    "show": (("ʃ", 0), ("o", 1)),
    "beat": (("b", 0), ("i", 1), ("t", 0)),
    "oh": (("o", 1),),
    "ah": (("a", 1),),
    "uh": (("u̝", 1),),
}

_DE_WORD_RE = re.compile(r"'?[A-Za-zÄÖÜäöüß0-9][A-Za-zÄÖÜäöüß0-9'\-]*")


_STRETCHED_CHAR_RE = re.compile(r"(.)\1{2,}")


def _has_vowel_earlier(word: str, idx: int) -> bool:
    return any(ch in _SPELLING_VOWELS for ch in word[:idx])


def _is_long_vowel_context(word: str, after_idx: int) -> bool:
    """Estimate Hochdeutsch vowel tenseness/length from the following orthographic context."""
    rest = word[after_idx:]
    if not rest:
        return True

    # Silent Dehnungs-h before consonant/end or hiatus vowel, or following ß, marks long vowels.
    if rest[0] == "h" and (len(rest) == 1 or rest[1] not in _SPELLING_VOWELS or rest[1] == "e"):
        return True
    if rest[0] == "ß":
        return True

    # Two-letter consonant digraphs/clusters force a short vowel unless covered above.
    # `ch` allows long vowels for `u`/`ü`/`a` in open syllables (`Bücher`, `Suche`, `Sprache`),
    # while `e`/`i`/`o`/`ö` before `ch` (`Becher`, `sicher`, `Woche`, `Löcher`) stay short/lax.
    if rest.startswith(("ck", "tz", "ss", "ng", "nk", "sch", "pf")):
        return False
    if rest.startswith("ch") and after_idx > 0 and word[after_idx - 1] not in ("u", "ü", "a"):
        return False
    if rest[0] in ("x", "z"):
        return False

    # Count consecutive consonant units after the vowel (`ch` counts as 1 unit).
    cons_run = 0
    idx = 0
    while idx < len(rest):
        if rest[idx] in _SPELLING_VOWELS:
            break
        cons_run += 1
        idx += 2 if rest.startswith("ch", idx) else 1

    # Single consonant before vowel (open syllable) or single final consonant -> tense/long.
    return cons_run <= 1


def _is_non_prefix_st_sp_word(word: str) -> bool:
    return word in _NON_PREFIX_ST_SP_EXACT or word.startswith(_NON_PREFIX_COMPOUND_PREFIXES)


def _is_sp_st_onset(word: str, idx: int) -> bool:
    """Return True if `sp`/`st` at idx sits at a word or prefix-stem onset (`ʃp`/`ʃt`)."""
    if idx == 0:
        return True
    if _is_non_prefix_st_sp_word(word):
        return False
    prefix = word[:idx]
    return prefix in _INSEPARABLE_PREFIXES or prefix in _SEPARABLE_SP_ST_PREFIXES


def _match_inseparable_prefix(word: str) -> str | None:
    if _is_non_prefix_st_sp_word(word) or word in _NON_INSEPARABLE_PREFIX_EXACT:
        return None
    for prefix in _INSEPARABLE_PREFIXES:
        if word.startswith(prefix) and len(word) > len(prefix) + 1:
            if any(ch in _SPELLING_VOWELS for ch in word[len(prefix) :]):
                return prefix
    return None


def german_word_to_segments(word: str) -> list[Segment]:
    """Convert one German word into CHIMERA-compatible Segments before syllabification."""
    # Use .lower() instead of .casefold() so `ß` is preserved rather than expanded to `ss`.
    normalized = unicodedata.normalize("NFC", word).replace("\u2019", "'").replace("\u2018", "'").strip().lower()
    clean = normalized.strip("'")
    if not clean:
        return []

    voc_syls = parse_vocalization_syllables(normalized, language="de")
    if voc_syls is not None:
        return [seg for syl in voc_syls for seg in (*syl.onset, syl.nucleus, *syl.coda)]

    if clean.isdigit():
        segs: list[Segment] = []
        for token in expand_integer_words(int(clean), language="de"):
            segs.extend(german_word_to_segments(token))
        return segs

    if "'" in clean:
        # Handle poetic/colloquial elisions such as `geht's` -> `geht` + `s`.
        parts = [p for p in clean.split("'") if p]
        if len(parts) == 2 and parts[1] == "s":
            segs = german_word_to_segments(parts[0])
            segs.append(Segment(ipa="s", stress=0))
            return segs
        clean = "".join(parts)

    if clean in _CLOSED_CLASS:
        return [Segment(ipa=ipa, stress=stress) for ipa, stress in _CLOSED_CLASS[clean]]

    if _STRETCHED_CHAR_RE.search(clean):
        collapse_two = _STRETCHED_CHAR_RE.sub(r"\1\1", clean)
        if collapse_two in _CLOSED_CLASS:
            return [Segment(ipa=ipa, stress=stress) for ipa, stress in _CLOSED_CLASS[collapse_two]]
        collapse_one = _STRETCHED_CHAR_RE.sub(r"\1", clean)
        if collapse_one in _CLOSED_CLASS:
            return [Segment(ipa=ipa, stress=stress) for ipa, stress in _CLOSED_CLASS[collapse_one]]
        clean = collapse_one

    prefix = _match_inseparable_prefix(clean)
    phones: list[tuple[str, bool]] = []  # (ipa, vowel_is_reduced_ending)
    forced_stress_idx: int | None = None
    i = 0
    n = len(clean)
    last_ortho_vowel = ""

    while i < n:
        ch = clean[i]

        # 1. Multi-letter consonant clusters and affricates.
        if clean.startswith("tsch", i):
            phones.append(("tʃ", False))
            i += 4
            continue
        if clean.startswith("sch", i):
            phones.append(("ʃ", False))
            i += 3
            continue
        if clean.startswith("chs", i) and (i + 3 == n or clean[i + 3] not in _SPELLING_VOWELS):
            phones.extend([("k", False), ("s", False)])
            i += 3
            continue
        if clean.startswith("pf", i):
            phones.append(("pf", False))
            i += 2
            continue
        if clean.startswith(("tz", "ck", "ph", "th", "rh"), i):
            pair = clean[i : i + 2]
            mapped = {"tz": "ts", "ck": "k", "ph": "f", "th": "t", "rh": "ʁ"}[pair]
            phones.append((mapped, False))
            i += 2
            continue
        if clean.startswith("qu", i):
            phones.extend([("k", False), ("v", False)])
            i += 2
            continue
        if clean.startswith("ng", i):
            phones.append(("ŋ", False))
            i += 2
            continue
        if clean.startswith("nk", i):
            phones.extend([("ŋ", False), ("k", False)])
            i += 2
            continue
        if clean.startswith("ch", i):
            if i == 0 and i + 2 < n and clean[i + 2] in ("a", "o", "u", "l", "r"):
                phones.append(("k", False))
            elif last_ortho_vowel in _BACK_VOWELS_ORTHO and i > 0 and clean[i - 1] in _BACK_VOWELS_ORTHO:
                phones.append(("x", False))
            else:
                phones.append(("ç", False))
            i += 2
            continue
        if clean.startswith(("sp", "st"), i):
            stop = clean[i + 1]
            sibilant = "ʃ" if _is_sp_st_onset(clean, i) else "s"
            phones.extend([(sibilant, False), (stop, False)])
            i += 2
            continue

        # 2. Unstressed word-final endings (`-ig`, `-er`, `-e`, `-en`, `-el`, `-em`, `-es`, `-ens`, `-end`, `-ends`)
        #    and stressed Latinate `-tion` endings.
        if _has_vowel_earlier(clean, i):
            rem = clean[i:]
            if rem in ("tion", "tions", "tionen"):
                phones.extend([("ts", False), ("i", False)])
                forced_stress_idx = len(phones)
                phones.extend([("o", False), ("n", False)])
                if rem == "tions":
                    phones.append(("s", False))
                elif rem == "tionen":
                    phones.extend([("ə", True), ("n", False)])
                break
            if rem == "ig":
                phones.extend([("ɪ", True), ("ç", False)])
                break
            if rem in ("er", "ern", "ers", "ert"):
                phones.append(("ɐ", True))
                for tail in rem[2:]:
                    phones.append((tail, False))
                break
            if rem in ("end", "ends"):
                phones.extend([("ə", True), ("n", False), ("t", False)])
                if rem == "ends":
                    phones.append(("s", False))
                break
            if rem in ("e", "en", "el", "em", "es", "ens"):
                phones.append(("ə", True))
                for tail in rem[1:]:
                    phones.append((tail, False))
                break

        # 3. Diphthongs and long vowel digraphs.
        if clean.startswith(("äu", "eu"), i):
            phones.append(("ɔɪ", False))
            last_ortho_vowel = "äu"
            i += 2
            continue
        if clean.startswith("au", i):
            phones.append(("aʊ", False))
            last_ortho_vowel = "a"
            i += 2
            continue
        if clean.startswith(("ei", "ai", "ey", "ay"), i):
            phones.append(("aɪ", False))
            last_ortho_vowel = "i"
            i += 2
            continue
        if clean.startswith("ie", i):
            phones.append(("i", False))
            last_ortho_vowel = "i"
            i += 2
            if i < n and clean[i] == "h" and (i + 1 == n or clean[i + 1] not in _SPELLING_VOWELS):
                i += 1
            continue
        if clean.startswith(("aa", "ee", "oo"), i):
            long_pair = {"aa": "a", "ee": "e", "oo": "o"}[clean[i : i + 2]]
            phones.append((long_pair, False))
            last_ortho_vowel = clean[i]
            i += 2
            continue

        # 4. Single vowels with length/tenseness context.
        if ch in _SPELLING_VOWELS:
            # Unstressed inseparable `be-` / `ge-` prefix vowel reduces to schwa.
            if prefix in ("be", "ge") and i == 1:
                phones.append(("ə", True))
                last_ortho_vowel = ch
                i += 1
                continue

            is_long = _is_long_vowel_context(clean, i + 1)
            if ch == "a":
                ipa = "a"
            elif ch == "ä":
                ipa = "ɛ"
            elif ch == "e":
                ipa = "e" if is_long else "ɛ"
            elif ch == "i":
                ipa = "i" if is_long else "ɪ"
            elif ch == "o":
                ipa = "o" if is_long else "ɔ"
            elif ch == "u":
                # CHIMERA calibrated `/uː/` uses `u̝` rather than English-fronted `u`.
                ipa = "u̝" if is_long else "ʊ"
            elif ch == "ö":
                ipa = "ø" if is_long else "œ"
            else:
                # `ü` / `y`: CHIMERA lacks `ʏ`, so short/lax ü maps to `ø`.
                ipa = "y" if is_long else "ø"

            phones.append((ipa, False))
            last_ortho_vowel = ch
            i += 1
            # Consume silent Dehnungs-h so it is not emitted as /h/.
            if i < n and clean[i] == "h" and (i + 1 == n or clean[i + 1] not in _SPELLING_VOWELS or clean[i + 1] == "e"):
                i += 1
            continue

        # 5. Single consonants (with doubled consonant collapse).
        if ch in ("ß",) or clean.startswith("ss", i):
            phones.append(("s", False))
            i += 2 if clean.startswith("ss", i) else 1
            continue
        if ch == "s":
            prev_v = i > 0 and clean[i - 1] in _SPELLING_VOWELS
            next_v = i + 1 < n and clean[i + 1] in _SPELLING_VOWELS
            phones.append(("z" if (i == 0 and next_v) or (prev_v and next_v) else "s", False))
            i += 1
            continue
        if ch == "w":
            phones.append(("v", False))
            i += 1
            continue
        if ch == "v":
            prev_v = i > 0 and clean[i - 1] in _SPELLING_VOWELS
            next_v = i + 1 < n and clean[i + 1] in _SPELLING_VOWELS
            phones.append(("v" if prev_v and next_v else "f", False))
            i += 1
            continue
        if ch == "z":
            phones.append(("ts", False))
            i += 1
            continue
        if ch == "x":
            phones.extend([("k", False), ("s", False)])
            i += 1
            continue
        if ch == "c":
            next_ch = clean[i + 1] if i + 1 < n else ""
            phones.append(("ts" if next_ch in _FRONT_E_I else "k", False))
            i += 1
            continue
        if ch == "h":
            next_v = i + 1 < n and clean[i + 1] in _SPELLING_VOWELS
            if next_v and (i == 0 or clean[i - 1] not in _SPELLING_VOWELS):
                phones.append(("h", False))
            i += 1
            continue
        if ch == "r":
            phones.append(("ʁ", False))
            i += 2 if clean.startswith("rr", i) else 1
            continue

        simple_map = {
            "b": "b",
            "d": "d",
            "f": "f",
            "g": "g",
            "j": "j",
            "k": "k",
            "l": "l",
            "m": "m",
            "n": "n",
            "p": "p",
            "t": "t",
        }
        if ch in simple_map:
            phones.append((simple_map[ch], False))
            if i + 1 < n and clean[i + 1] == ch:
                i += 2
            else:
                i += 1
            continue

        i += 1

    # Assign primary stress to the first stem vowel (skipping inseparable prefixes when present).
    vowel_positions = [idx for idx, (ipa, _) in enumerate(phones) if is_chimera_vowel(ipa)]
    stressed_idx: int | None = None
    if forced_stress_idx is not None:
        stressed_idx = forced_stress_idx
    elif vowel_positions:
        if prefix is not None and len(vowel_positions) >= 2:
            stressed_idx = vowel_positions[1]
        else:
            stressed_idx = vowel_positions[0]

    return [
        Segment(ipa=ipa, stress=1 if idx == stressed_idx else 0)
        for idx, (ipa, _) in enumerate(phones)
    ]


class GermanG2P:
    """Hochdeutsch MIT rule-based grapheme-to-phoneme and syllable converter."""

    def word_to_segments(self, word: str) -> list[Segment]:
        """Convert one German word (with optional hyphens) into pre-syllable Segments."""
        clean = unicodedata.normalize("NFC", word).replace("\u2019", "'").replace("\u2018", "'").strip()
        if not clean:
            return []
        voc_syls = parse_vocalization_syllables(clean, language="de")
        if voc_syls is not None:
            return [seg for syl in voc_syls for seg in (*syl.onset, syl.nucleus, *syl.coda)]
        if "-" in clean:
            segs: list[Segment] = []
            for part in clean.split("-"):
                if part:
                    segs.extend(german_word_to_segments(part))
            return segs
        return german_word_to_segments(clean)

    def word_to_syllables(self, word: str) -> list[Syllable]:
        """Convert one German word into CHIMERA-calibrated Syllables."""
        normalized_word = unicodedata.normalize("NFC", word).replace("\u2019", "'").replace("\u2018", "'").strip()
        if not normalized_word:
            return []

        voc_syls = parse_vocalization_syllables(normalized_word, language="de")
        if voc_syls is not None:
            return voc_syls

        parts = [p for p in normalized_word.split("-") if p] or [normalized_word]
        out: list[Syllable] = []

        for part in parts:
            segs = german_word_to_segments(part)
            if not segs:
                continue

            grouped = syllabify_segments(segs, GERMAN_ONSETS)
            if not grouped:
                grouped = [(segs, Segment(ipa="ə", stress=0), [])]

            spellings = (
                [part] + ["~"] * (len(grouped) - 1)
                if len(parts) > 1
                else split_word_spelling(part, len(grouped), language="de")
            )
            for idx, (onset, nucleus, coda) in enumerate(grouped):
                # 1. Onset: fortis stops after `/ʃ/` or `/s/` are unaspirated (`Spiel`, `Stein`).
                adj_onset: list[Segment] = []
                for pos, seg in enumerate(onset):
                    if pos > 0 and onset[pos - 1].ipa in ("ʃ", "s") and seg.ipa in ("p", "t", "k"):
                        adj_onset.append(
                            Segment(
                                ipa=seg.ipa,
                                stress=seg.stress,
                                aspirated=False if seg.aspirated is None else seg.aspirated,
                            )
                        )
                    else:
                        adj_onset.append(seg)

                # 2. Coda: vocalize coda `/ʁ/` to 70 ms `[ɐ]` (`hier`, `mehr`, `Herz`), map coda
                #    `/l/` to CHIMERA clear lateral `l̪`, and apply Auslautverhärtung devoicing.
                adj_coda: list[Segment] = []
                for pos, seg in enumerate(coda):
                    if pos == 0 and seg.ipa == "ʁ":
                        adj_coda.append(Segment(ipa="ɐ", dur=0.07))
                    elif seg.ipa == "l":
                        adj_coda.append(Segment(ipa="l̪", stress=seg.stress))
                    elif seg.ipa in _CODA_DEVOICE_MAP:
                        adj_coda.append(Segment(ipa=_CODA_DEVOICE_MAP[seg.ipa], stress=seg.stress))
                    else:
                        adj_coda.append(seg)

                out.append(
                    normalize_syllable(
                        Syllable(
                            text=spellings[idx] if idx < len(spellings) else "~",
                            onset=adj_onset,
                            nucleus=nucleus,
                            coda=adj_coda,
                            word_end=False,
                            phrase_end=False,
                        )
                    )
                )

        if out:
            out[-1].word_end = True
        return out

    def text_to_syllables(self, text: str) -> list[Syllable]:
        """Convert German lyrics text into Syllables with word/phrase boundaries."""
        if not isinstance(text, str):
            raise PhoneticsError("lyrics text must be a string")

        normalized_text = unicodedata.normalize("NFC", text).replace("\u2019", "'").replace("\u2018", "'")
        out: list[Syllable] = []
        for chunk in split_lyrics_phrases(normalized_text):
            if chunk and chunk[0] in ".,;:!?\n":
                if out:
                    out[-1].phrase_end = True
                continue
            for match in _DE_WORD_RE.finditer(chunk):
                out.extend(self.word_to_syllables(match.group(0)))

        if out:
            out[-1].phrase_end = True
        return out
