"""English grapheme-to-phoneme conversion (CMUdict + MIT OOV fallback)."""

from __future__ import annotations

import re
import stat
from pathlib import Path

from chimera_cover.ingest import IngestError, _validate_input_file
from chimera_cover.ir import Segment, Syllable
from chimera_cover.models import DEFAULT_LEXICON_MODELS, ModelError, model_local_status, verify_model
from chimera_cover.phonetics import (
    PhoneticsError,
    is_chimera_vowel,
    normalize_syllable,
    split_lyrics_phrases,
    split_word_spelling,
    syllabify_segments,
)

MAX_LEXICON_BYTES = 16 * 1024 * 1024

ARPABET_TO_IPA: dict[str, str] = {
    "AA": "ɑ",
    "AE": "æ",
    "AH": "ʌ",
    "AO": "ɔ",
    "AW": "aʊ",
    "AY": "aɪ",
    "EH": "ɛ",
    "ER": "ɝ",
    "EY": "eɪ",
    "IH": "ɪ",
    "IY": "i",
    "OW": "oʊ",
    "OY": "ɔɪ",
    "UH": "ʊ",
    "UW": "u",
    "B": "b",
    "CH": "tʃ",
    "D": "d",
    "DH": "ð",
    "F": "f",
    "G": "g",
    "HH": "h",
    "JH": "dʒ",
    "K": "k",
    "L": "l",
    "M": "m",
    "N": "n",
    "NG": "ŋ",
    "P": "p",
    "R": "ɹ",
    "S": "s",
    "SH": "ʃ",
    "T": "t",
    "TH": "θ",
    "V": "v",
    "W": "w",
    "Y": "j",
    "Z": "z",
    "ZH": "ʒ",
}

ENGLISH_ONSETS: frozenset[str] = frozenset(
    {
        "p",
        "b",
        "t",
        "d",
        "k",
        "g",
        "f",
        "v",
        "θ",
        "ð",
        "s",
        "z",
        "ʃ",
        "ʒ",
        "h",
        "m",
        "n",
        "l",
        "ɹ",
        "w",
        "j",
        "tʃ",
        "dʒ",
        "pl",
        "bl",
        "kl",
        "gl",
        "fl",
        "sl",
        "pɹ",
        "bɹ",
        "tɹ",
        "dɹ",
        "kɹ",
        "gɹ",
        "fɹ",
        "θɹ",
        "ʃɹ",
        "sp",
        "st",
        "sk",
        "sm",
        "sn",
        "sw",
        "sf",
        "tw",
        "kw",
        "dw",
        "gw",
        "θw",
        "pj",
        "bj",
        "kj",
        "gj",
        "mj",
        "nj",
        "fj",
        "vj",
        "hj",
        "lj",
        "spl",
        "spɹ",
        "stɹ",
        "skɹ",
        "skw",
        "skj",
        "spj",
    }
)

# Common singing readings when CMUdict's primary entry stores the rarer homograph.
_HOMOGRAPHS: dict[str, str] = {
    "wind": "W IH1 N D",
    "read": "R IY1 D",
    "live": "L IH1 V",
    "lead": "L IY1 D",
    "close": "K L OW1 Z",
    "wound": "W UW1 N D",
}

# Compact irregular-word fallback so OOV mode still sings common English words naturally.
_FALLBACK_EXCEPTIONS: dict[str, str] = {
    "a": "AH0",
    "an": "AE1 N",
    "are": "AA1 R",
    "by": "B AY1",
    "come": "K AH1 M",
    "could": "K UH1 D",
    "do": "D UW1",
    "done": "D AH1 N",
    "eye": "AY1",
    "eyes": "AY1 Z",
    "give": "G IH1 V",
    "gone": "G AO1 N",
    "have": "HH AE1 V",
    "heart": "HH AA1 R T",
    "i": "AY1",
    "know": "N OW1",
    "light": "L AY1 T",
    "love": "L AH1 V",
    "my": "M AY1",
    "night": "N AY1 T",
    "none": "N AH1 N",
    "of": "AH1 V",
    "one": "W AH1 N",
    "said": "S EH1 D",
    "should": "SH UH1 D",
    "some": "S AH1 M",
    "the": "DH AH0",
    "their": "DH EH1 R",
    "there": "DH EH1 R",
    "they": "DH EY1",
    "though": "DH OW1",
    "through": "TH R UW1",
    "to": "T UW1",
    "two": "T UW1",
    "was": "W AA1 Z",
    "were": "W ER1",
    "what": "W AH1 T",
    "where": "W EH1 R",
    "who": "HH UW1",
    "why": "W AY1",
    "world": "W ER1 L D",
    "would": "W UH1 D",
    "you": "Y UW1",
    "your": "Y AO1 R",
}

_SIBILANTS = frozenset({"s", "z", "ʃ", "ʒ", "tʃ", "dʒ"})
_VOICELESS_OBSTRUENTS = frozenset({"p", "t", "k", "f", "θ"})
_ALT_KEY_RE = re.compile(r"\(\d+\)$")
_WORD_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9'\-]*")

_ONES = (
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
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")

# Longest-match context-sensitive English letter-to-sound rules (MIT).
# Context classes: `#` word boundary, `V` vowel letter, `C` consonant letter.
_OOV_RULES: tuple[tuple[str, str, str, str], ...] = (
    ("", "tion", "", "ʃ ə n"),
    ("", "sion", "", "ʒ ə n"),
    ("", "ture", "", "tʃ ɚ"),
    ("", "ough", "#", "oʊ"),
    ("", "augh", "", "ɔ"),
    ("", "igh", "", "aɪ"),
    ("", "eigh", "", "eɪ"),
    ("", "tch", "", "tʃ"),
    ("", "dge", "", "dʒ"),
    ("", "sch", "", "s k"),
    ("", "ch", "", "tʃ"),
    ("", "sh", "", "ʃ"),
    ("", "th", "", "θ"),
    ("", "ph", "", "f"),
    ("", "wh", "", "w"),
    ("", "ck", "", "k"),
    ("", "ng", "#", "ŋ"),
    ("", "ng", "", "ŋ g"),
    ("", "qu", "", "k w"),
    ("#", "kn", "", "n"),
    ("#", "wr", "", "ɹ"),
    ("", "gh", "", ""),
    ("", "ee", "", "i"),
    ("", "ea", "", "i"),
    ("", "oo", "", "u"),
    ("", "ou", "", "aʊ"),
    ("", "ow", "#", "oʊ"),
    ("", "ow", "", "aʊ"),
    ("", "oi", "", "ɔɪ"),
    ("", "oy", "", "ɔɪ"),
    ("", "ai", "", "eɪ"),
    ("", "ay", "", "eɪ"),
    ("", "au", "", "ɔ"),
    ("", "aw", "", "ɔ"),
    ("", "ie", "#", "aɪ"),
    ("", "ie", "", "i"),
    ("", "ei", "", "eɪ"),
    ("", "ey", "#", "i"),
    ("", "oa", "", "oʊ"),
    ("", "ue", "#", "u"),
    ("w", "or", "", "ɝ"),
    ("", "er", "#", "ɚ"),
    ("", "er", "C", "ɝ"),
    ("", "ir", "", "ɝ"),
    ("", "ur", "", "ɝ"),
    ("", "or", "", "ɔ ɹ"),
    ("", "ar", "", "ɑ ɹ"),
    ("C", "le", "#", "ə ɫ"),
    ("", "ed", "#", "d"),
    ("", "es", "#", "z"),
    ("C", "s", "#", "s"),
    ("V", "s", "#", "z"),
    ("", "y", "#", "i"),
    ("#", "y", "", "j"),
    ("C", "y", "", "aɪ"),
    ("", "e", "#", ""),
    ("", "o", "#", "oʊ"),
    ("", "a", "CV", "eɪ"),
    ("", "a", "", "æ"),
    ("", "e", "", "ɛ"),
    ("", "i", "CV", "aɪ"),
    ("", "i", "", "ɪ"),
    ("", "o", "CV", "oʊ"),
    ("", "o", "", "ɑ"),
    ("", "u", "CV", "u"),
    ("", "u", "", "ʌ"),
    ("", "y", "", "ɪ"),
    ("", "c", "e", "s"),
    ("", "c", "i", "s"),
    ("", "c", "y", "s"),
    ("", "c", "", "k"),
    ("", "g", "e", "dʒ"),
    ("", "g", "i", "dʒ"),
    ("", "g", "", "g"),
    ("", "x", "", "k s"),
    ("", "j", "", "dʒ"),
    ("", "q", "", "k"),
    ("", "b", "", "b"),
    ("", "d", "", "d"),
    ("", "f", "", "f"),
    ("", "h", "", "h"),
    ("", "k", "", "k"),
    ("", "l", "", "l"),
    ("", "m", "", "m"),
    ("", "n", "", "n"),
    ("", "p", "", "p"),
    ("", "r", "", "ɹ"),
    ("", "s", "", "s"),
    ("", "t", "", "t"),
    ("", "v", "", "v"),
    ("", "w", "", "w"),
    ("", "z", "", "z"),
)

# Cache parsed CMUdict tables by (resolved_path, mtime_ns, size) to avoid re-parsing 3.6 MB.
_CMUDICT_CACHE: dict[tuple[Path, int, int], dict[str, str]] = {}


def load_cmudict(path: str | Path, *, max_bytes: int = MAX_LEXICON_BYTES) -> dict[str, str]:
    """Validate and parse a BSD-2-Clause cmudict.dict file into lowercase headwords."""
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes <= 0:
        raise ValueError(f"max_bytes must be a positive int, got {max_bytes!r}")

    raw_path = Path(path)
    try:
        lstat = raw_path.lstat()
    except OSError as exc:
        raise PhoneticsError(f"lexicon file is missing or unreadable: {path}") from exc
    if stat.S_ISLNK(lstat.st_mode):
        raise PhoneticsError(f"refusing symlinked lexicon file: {path}")

    try:
        resolved = _validate_input_file(raw_path)
    except IngestError as exc:
        raise PhoneticsError(str(exc)) from exc

    size = resolved.stat().st_size
    if size > max_bytes:
        raise PhoneticsError(f"lexicon file {resolved} is too large ({size} bytes; max {max_bytes})")

    try:
        content = resolved.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise PhoneticsError(f"lexicon file {resolved} is not valid UTF-8: {exc}") from exc

    entries: dict[str, str] = {}
    for raw_line in content.splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line or line.startswith(";;;"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        headword, phones = parts[0], parts[1].strip()
        if not headword or not phones or _ALT_KEY_RE.search(headword):
            continue
        key = headword.lower()
        entries.setdefault(key, phones)

    if not entries:
        raise PhoneticsError(f"lexicon file {resolved} contained zero pronunciation entries")
    return entries


def arpabet_to_segments(phones: str) -> list[Segment]:
    """Convert an ARPAbet string (with 0/1/2 stress digits) into CHIMERA Segments."""
    out: list[Segment] = []
    for raw_tok in phones.split():
        if not raw_tok:
            continue
        if raw_tok[-1] in ("0", "1", "2"):
            base, stress = raw_tok[:-1], int(raw_tok[-1])
        else:
            base, stress = raw_tok, 0

        ipa = ARPABET_TO_IPA.get(base.upper())
        if ipa is None:
            continue
        if base.upper() == "AH" and stress == 0:
            ipa = "ə"
        elif base.upper() == "ER" and stress == 0:
            ipa = "ɚ"

        out.append(Segment(ipa=ipa, stress=stress if is_chimera_vowel(ipa) else 0))
    return out


def _int_to_english_words(value: int) -> list[str]:
    if value < 20:
        return [_ONES[value]]
    if value < 100:
        tens, rem = divmod(value, 10)
        return [_TENS[tens]] + ([_ONES[rem]] if rem else [])
    if value < 1000:
        hundreds, rem = divmod(value, 100)
        out = [_ONES[hundreds], "hundred"]
        if rem:
            out.extend(_int_to_english_words(rem))
        return out
    if value < 10_000:
        thousands, rem = divmod(value, 1000)
        out = [_ONES[thousands], "thousand"]
        if rem:
            out.extend(_int_to_english_words(rem))
        return out
    return [_ONES[int(ch)] for ch in str(value)]


def _is_spell_vowel(ch: str | None) -> bool:
    return ch is not None and ch in "aeiouy"


def _match_ctx(word: str, idx: int, ctx: str, direction: int) -> bool:
    if not ctx:
        return True
    pos = idx
    seq = ctx if direction == 1 else ctx[::-1]
    for expected in seq:
        ch = word[pos] if 0 <= pos < len(word) else None
        if expected == "#":
            if ch is not None:
                return False
        elif expected == "V":
            if not _is_spell_vowel(ch):
                return False
        elif expected == "C":
            if ch is None or _is_spell_vowel(ch):
                return False
        elif ch != expected:
            return False
        pos += direction
    return True


def english_oov_to_segments(word: str) -> list[Segment]:
    """Convert an out-of-vocabulary English word into CHIMERA Segments via MIT LTS rules."""
    clean = word.lower().strip()
    if not clean:
        return []
    if clean.isdigit():
        segs: list[Segment] = []
        for num_word in _int_to_english_words(int(clean)):
            segs.extend(english_oov_to_segments(num_word))
        return segs

    phones: list[str] = []
    i = 0
    while i < len(clean):
        # Collapse doubled identical consonant letters (e.g. `hello`, `apple`).
        if (
            i + 1 < len(clean)
            and clean[i] == clean[i + 1]
            and clean[i].isalpha()
            and not _is_spell_vowel(clean[i])
        ):
            i += 1
            continue

        matched = False
        for pre, grapheme, post, ipa_seq in _OOV_RULES:
            if not clean.startswith(grapheme, i):
                continue
            if not _match_ctx(clean, i - 1, pre, -1):
                continue
            if not _match_ctx(clean, i + len(grapheme), post, 1):
                continue
            if ipa_seq:
                phones.extend(ipa_seq.split(" "))
            i += len(grapheme)
            matched = True
            break
        if not matched:
            i += 1

    # Stress the first vowel as a clean singing default for unknown words.
    stressed = False
    out: list[Segment] = []
    for ipa in phones:
        vowel = is_chimera_vowel(ipa)
        stress = 1 if (vowel and not stressed) else 0
        if vowel:
            stressed = True
        out.append(Segment(ipa=ipa, stress=stress))
    return out


def _append_possessive_s(segs: list[Segment]) -> None:
    if not segs:
        return
    last = segs[-1].ipa
    if last in _SIBILANTS:
        segs.append(Segment(ipa="ɪ", stress=0))
        segs.append(Segment(ipa="z", stress=0))
    elif last in _VOICELESS_OBSTRUENTS:
        segs.append(Segment(ipa="s", stress=0))
    else:
        segs.append(Segment(ipa="z", stress=0))


class EnglishG2P:
    """English text-to-syllable converter backed by optional CMUdict + MIT OOV fallback."""

    def __init__(self, lexicon: dict[str, str] | None = None) -> None:
        self._lexicon = lexicon

    @property
    def has_lexicon(self) -> bool:
        """Return True when a verified CMUdict lexicon is loaded."""
        return self._lexicon is not None

    @classmethod
    def from_models_dir(
        cls,
        models_dir: str | Path | None = None,
        *,
        require_dict: bool = False,
    ) -> EnglishG2P:
        """Load verified `cmudict-en` if cached, or fall back to MIT OOV rules."""
        model_id = DEFAULT_LEXICON_MODELS["en"]
        status, _ = model_local_status(model_id, models_dir=models_dir)
        if status == "corrupt":
            raise PhoneticsError(
                f"cached lexicon {model_id!r} failed integrity checks; "
                f"re-run: chimera-cover models download {model_id} --force"
            )
        if status == "missing":
            if require_dict:
                raise PhoneticsError(
                    f"lexicon {model_id!r} is not installed; "
                    f"run: chimera-cover models download {model_id}"
                )
            return cls(lexicon=None)

        try:
            verified_path = verify_model(model_id, models_dir=models_dir)
        except ModelError as exc:
            raise PhoneticsError(str(exc)) from exc

        st = verified_path.stat()
        cache_key = (verified_path.resolve(strict=True), st.st_mtime_ns, st.st_size)
        lexicon = _CMUDICT_CACHE.get(cache_key)
        if lexicon is None:
            lexicon = load_cmudict(verified_path)
            _CMUDICT_CACHE[cache_key] = lexicon
        return cls(lexicon=lexicon)

    def _lookup_entry(self, key: str) -> str | None:
        if key in _HOMOGRAPHS:
            return _HOMOGRAPHS[key]
        if self._lexicon is not None and key in self._lexicon:
            return self._lexicon[key]
        return _FALLBACK_EXCEPTIONS.get(key)

    def word_to_segments(self, word: str) -> list[Segment]:
        """Convert one English word (preserving full vowels for singing) to Segments."""
        lower = word.replace("\u2019", "'").replace("\u2018", "'").lower().strip()
        clean = lower.strip("'")
        if not clean:
            return []

        entry = self._lookup_entry(clean)
        if entry is not None:
            return arpabet_to_segments(entry)

        if "-" in clean:
            segs: list[Segment] = []
            for part in clean.split("-"):
                if part:
                    segs.extend(self.word_to_segments(part))
            return segs

        # Recover possessive `'s` / `s'` stems from dictionary entries when inflected form is absent.
        stem: str | None = None
        if clean.endswith("'s"):
            stem = clean[:-2]
        elif not lower.startswith("'") and lower.endswith("s'") and not clean.endswith("ss"):
            stem = clean[:-1]
        if stem and len(stem) >= 2:
            stem_entry = self._lookup_entry(stem)
            if stem_entry is not None:
                segs = arpabet_to_segments(stem_entry)
                _append_possessive_s(segs)
                return segs

        return english_oov_to_segments(clean)

    def word_to_syllables(self, word: str) -> list[Syllable]:
        """Convert one English word into normalized CHIMERA Syllables."""
        normalized_word = word.replace("\u2019", "'").replace("\u2018", "'").strip()
        if not normalized_word:
            return []

        parts = [p for p in normalized_word.split("-") if p] or [normalized_word]
        out: list[Syllable] = []

        for part in parts:
            segs = self.word_to_segments(part)
            if not segs:
                continue

            grouped = syllabify_segments(segs, ENGLISH_ONSETS)
            if not grouped:
                # Consonantal interjections (e.g. "hmm") get a minimal neutral nucleus.
                grouped = [(segs, Segment(ipa="ə", stress=0), [])]

            spellings = (
                [part] + ["~"] * (len(grouped) - 1)
                if len(parts) > 1
                else split_word_spelling(part, len(grouped), language="en")
            )
            for idx, (onset, nucleus, coda) in enumerate(grouped):
                # English singing allophones: unaspirated fortis stops after /s/ in onset,
                # and velarized dark /ɫ/ in syllable codas.
                adj_onset: list[Segment] = []
                for pos, seg in enumerate(onset):
                    if pos > 0 and onset[pos - 1].ipa == "s" and seg.ipa in ("p", "t", "k"):
                        adj_onset.append(
                            Segment(
                                ipa=seg.ipa,
                                stress=seg.stress,
                                aspirated=False if seg.aspirated is None else seg.aspirated,
                            )
                        )
                    else:
                        adj_onset.append(seg)

                adj_coda = [
                    Segment(ipa="ɫ" if seg.ipa == "l" else seg.ipa, stress=seg.stress)
                    for seg in coda
                ]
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
        """Convert English lyrics text into Syllables with word/phrase boundaries."""
        if not isinstance(text, str):
            raise PhoneticsError("lyrics text must be a string")

        out: list[Syllable] = []
        for chunk in split_lyrics_phrases(text):
            if chunk and chunk[0] in ".,;:!?\n":
                if out:
                    out[-1].phrase_end = True
                continue
            for match in _WORD_TOKEN_RE.finditer(chunk):
                out.extend(self.word_to_syllables(match.group(0)))

        if out:
            out[-1].phrase_end = True
        return out
