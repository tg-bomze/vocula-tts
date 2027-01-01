"""``encode()``: text → ``Utterance``."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..homograph.choice import mark_homographs
from ..lang.ru import context as _ru_context
from ..lang.ru import phonetics
from ..lang.ru.hypotheses import (
    Decision,
    Phone,
    candidates,
    chain,
    consistent,
    decide,
    marked,
)
from ..lang.ru.inventory import PHONE_SET as RU_PHONE_SET
from ..lang.ru.language import LANGUAGE as _CORE
from ..lang.ru.normalizer import normalize as text_normalize
from ..lang.ru.phrase import TOKEN, Piece
from ..lang.ru.phrase import tokenize as ru_tokenize
from ..lang.ru.shift import stressed_preposition
from ..lang.ru.text import clean as ru_clean
from ..symbols import (
    CHAR_BOS,
    CHAR_EOS,
    CHAR_LETTERS,
    CHAR_TO_ID,
    CHAR_UNK,
    CHARS,
    FILLERS,
    LANGUAGE_IDS,
    PAUSABLE_IDS,
    PAUSE_LONG,
    PHONOLOGIES,
    PUNCT_TO_CLASS,
    PUNCTUATION,
    SENT_TYPES,
    SYMBOL_TO_ID,
    UNK,
    UNK_ID,
    VOWEL_SET,
)
from ..types import SRC_MONO, SRC_NONE, Utterance
from . import language as _language
from . import languages as _languages
from . import phones as inline_phones
from . import userdict as _userdict
from .syllables import syllabify

STRESS_MODES: tuple[str, ...] = ("dict", "none", "lite")
_CORE_ID: int = LANGUAGE_IDS[_CORE.code]  # the core language (Russian)
# Russian phonetics does not know Kazakh letters. In a piece read as Russian (the model speaks
# only Russian, or ``language="ru"``) they become the closest Russian ones: Қарағанды → Караганды.
_KK_TO_RU: dict[int, str] = str.maketrans(
    {
        form(letter): form(donor)
        for item in PHONOLOGIES
        if item.code == "kk"
        for letter, donor in item.letter_donors.items()
        for form in (str.lower, str.upper)
    }
)


def resolve_stress_mode(stress_mode: str, smp: str) -> str:
    """Stress mode for a model: for a model without the accentor (``smp="off"``) the "full"
    mode is the ``"lite"`` path, since it has nothing to choose hypotheses with."""
    return "lite" if stress_mode == "dict" and smp == "off" else stress_mode


_FILLER = re.compile("|".join(re.escape(tag) for tag in FILLERS))
# A filler survives text cleanup as a single Private Use Area character.
_SENTINELS: dict[str, str] = {chr(0xE000 + i): tag for i, tag in enumerate(FILLERS)}
_SENTINEL_OF: dict[str, str] = {tag: char for char, tag in _SENTINELS.items()}
# Inline phonemes (``слово{f o n}``) are sentinel characters too, one per occurrence.
_INLINE_BASE, _INLINE_LIMIT = 0xE100, 0xF8FF
_GLUE_MARKS: frozenset[str] = frozenset(",.?!;:…")  # "<эм> ," → "<эм>,": no space
_LETTERS: frozenset[str] = frozenset(CHAR_LETTERS)
_LETTER_IDS: frozenset[int] = frozenset(CHAR_TO_ID[c] for c in CHAR_LETTERS)
_TERMINAL: frozenset[str] = frozenset(".!?…")
_WEAK: frozenset[str] = frozenset('"()')  # quotes and brackets do not hide a neighbouring mark

_CLOSING: frozenset[str] = frozenset(",.!?;:…)»”")  # no space before these


@dataclass(frozen=True)
class _Piece:
    """A piece of prepared text: language, glue to the previous piece, sentinel flag."""

    text: str
    lang: int
    glue: bool = False
    sentinel: bool = False
    first: bool = True  # first piece of its text part (between fillers and inline phonemes)


@dataclass
class _Prepared:
    """Prepared text and the language of each of its characters."""

    text: str
    inline: dict[str, _Inline]
    lang_at: list[int]
    glue_at: set[int]  # positions of the first characters of glued pieces


@dataclass
class _RuleToken:
    """A word of a rule-based language (or a glued suffix) in the prepared text."""

    text: str
    start: int


@dataclass
class _Run:
    """Consecutive words of a phrase in one language: core G2P units or rule-based words."""

    lang: int
    units: list[phonetics.Unit]
    tokens: list[_RuleToken]
    glue: bool = False  # the first word is a suffix glued to the last word before it


@dataclass(frozen=True)
class _Inline:
    """A word with a given pronunciation from ``word{phonemes}``."""

    spelling: str  # the word before the braces; for bare braces — "{phonemes}"
    markup: str  # original markup, as shown in ``Utterance.text``
    phones: inline_phones.Phones


@dataclass
class _Info:
    """Information about a written unit that ``phonetics.Unit`` lacks."""

    letters: list[int]  # indices of its letters in chars
    decision: Decision | None


@dataclass
class _Word:
    """A phonetic word with all its hypotheses."""

    spelling: str
    letters: list[int]
    readings: tuple[str, ...]
    variants: list[tuple[Phone, ...]]  # phonemes per hypothesis; one entry when n_cand=0/1
    n_cand: int
    label: int
    given: int
    source: int
    cand_char: list[int]
    cand_yo: list[int]
    lang: int = _CORE_ID  # word language (for a hybrid, the stem's language)
    phone_lang: list[int] | None = None  # language of each phoneme; None — all ``lang``

    @property
    def ref(self) -> tuple[Phone, ...]:
        return self.variants[max(self.label, 0)]

    def phone_langs(self) -> list[int]:
        return self.phone_lang or [self.lang] * len(self.ref)


def _join(pieces: Sequence[_Piece]) -> _Prepared:
    """Join pieces into one text, with a space between pieces except glued ones, closing marks
    within a part and a mark right after a sentinel."""
    text: list[str] = []
    lang_at: list[int] = []
    glue_at: set[int] = set()
    size = 0
    previous: _Piece | None = None
    for piece in pieces:
        if previous is not None:
            if piece.first:
                space = not (previous.sentinel and piece.text[:1] in _GLUE_MARKS)
            else:
                space = not piece.glue and piece.text[:1] not in _CLOSING
            if space:
                text.append(" ")
                lang_at.append(previous.lang)
                size += 1
        if piece.glue:
            glue_at.add(size)
        text.append(piece.text)
        lang_at.extend([piece.lang] * len(piece.text))
        size += len(piece.text)
        previous = piece
    return _Prepared("".join(text), {}, lang_at, glue_at)


def _prepare(
    text: str,
    stressed: bool,
    normalize: bool,
    words: _userdict.UserDict,
    *,
    lite: bool = False,
    language: str = "auto",
    languages: Sequence[str] | None = None,
) -> _Prepared:
    """Clean or normalize text; replace fillers and inline phonemes with sentinel characters.

    Text between fillers (and inline phonemes) is processed piecewise, since cleanup would drop
    the tags. Without them there is one piece and the result equals the normalizer's. Each piece
    is split by language (``language.segment``) and normalized by its own pack. ``lite`` — place
    "+" with the external accentor (Russian) or the language's homograph model.
    Returns the text, the inline-phoneme sentinels and the language of each text character.
    """
    inline: dict[str, _Inline] = {}

    def plain(part: str) -> list[_Piece]:
        if not part.strip():
            return []
        out: list[_Piece] = []
        for span in _language.segment(part, language, languages):
            body = span.text.lstrip("-") if span.glue else span.text
            spec = _languages.get(span.language)
            if not spec.core:
                _languages.ensure_dictionary(spec.code)
                assert spec.prepare is not None
                body = spec.prepare(body, stressed, normalize)
                if lite and spec.stress_readings is not None:
                    body = mark_homographs(spec.code, body, spec.stress_readings)
                lang = _languages.language_id(spec.code)
            else:
                body, lang = body.translate(_KK_TO_RU), _CORE_ID
                body = ru_clean(body) if stressed or not normalize else text_normalize(body)
            if body.strip():
                out.append(_Piece(body, lang, glue=span.glue and bool(out), first=not out))
        return out

    def chunk(part: str) -> list[_Piece]:
        if not part.strip():
            return []
        if stressed:
            return plain(part)
        part = words.apply(part)
        out: list[_Piece] = []
        end = 0
        for match in inline_phones.INLINE.finditer(part):
            word, body = match.group("word"), match.group("body")
            if inline_phones.kind(word, body) != "phones":
                continue
            if _INLINE_BASE + len(inline) > _INLINE_LIMIT:
                raise ValueError("too many words with inline phonemes in one phrase")
            char = chr(_INLINE_BASE + len(inline))
            spelling = word.lower().replace("+", "") if word else "{" + body.strip() + "}"
            inline[char] = _Inline(spelling, match.group(), inline_phones.parse(body))
            out.extend((*plain(part[end : match.start()]), _Piece(char, _CORE_ID, sentinel=True)))
            end = match.end()
        out.extend(plain(part[end:]))
        return out

    pieces: list[_Piece] = []
    end = 0
    for match in _FILLER.finditer(text):
        sentinel = _Piece(_SENTINEL_OF[match.group()], _CORE_ID, sentinel=True)
        pieces.extend((*chunk(text[end : match.start()]), sentinel))
        end = match.end()
    pieces.extend(chunk(text[end:]))
    mixed = any(piece.lang != _CORE_ID for piece in pieces)
    if lite and mixed:
        _lite = _ru_context.lite_stress().accentuate
        # Russian pieces one by one: Kazakh words are not shown to the external accentor
        pieces = [
            _Piece(_lite(p.text), p.lang, p.glue, p.sentinel, p.first)
            if p.lang == _CORE_ID and not p.sentinel
            else p
            for p in pieces
        ]
    prepared = _join(pieces)
    prepared.inline = inline
    if lite and not mixed:
        # the old path: the accentor sees the whole text (homograph context, «н+е был»)
        prepared.text = _ru_context.lite_stress().accentuate(prepared.text)  # only inserts "+"
        prepared.lang_at = [_CORE_ID] * len(prepared.text)
    return prepared


def _punct_reps(run: Sequence[str]) -> tuple[int, int]:
    """Representative marks between two words: the one nearest the left and the right word."""
    strong = [m for m in run if m not in _WEAK] or list(run)
    return (PUNCT_TO_CLASS[strong[0]], PUNCT_TO_CLASS[strong[-1]]) if strong else (0, 0)


def _sent_type(trailing: Sequence[str], sentence: Sequence[tuple[str, bool, int]]) -> int:
    if "?" in trailing:
        wh = False
        for word, after_comma, lang in sentence:
            spec = _languages.by_id(lang)
            if spec.is_wh(word) or (word in spec.wh_conjunctions and not after_comma):
                wh = True
                break
        return SENT_TYPES.index("wh_question" if wh else "yn_question")
    if "!" in trailing:
        return SENT_TYPES.index("exclamation")
    if "…" in trailing:
        return SENT_TYPES.index("trailing")
    return SENT_TYPES.index("statement")


def _build_word(
    group: Sequence[phonetics.Unit],
    infos: dict[int, _Info],
    chars: Sequence[int],
    use_dict: bool,
    max_cand: int,
) -> _Word | None:
    """Hypotheses and phonemes of one phonetic word; ``None`` — the word is silent."""
    texts = [(unit.text, unit.hyphen) for unit in group]
    spelling = group[0].key + "".join(("-" if u.hyphen else " ") + u.key for u in group[1:])
    letters = [index for unit in group for index in infos[id(unit)].letters]
    host = next((i for i, unit in enumerate(group) if unit.stressed), None)
    if host is None:  # clitics only: no stress, nothing to choose
        phones = chain(tuple(texts))
        if not phones:
            return None
        n_cand = int(any(phone in VOWEL_SET for phone, _, _ in phones))
        fixed = (spelling,) * n_cand  # a "hypothesis" with no stressed letter: cand_char = -1
        no_char, no_yo = [-1] * n_cand, [0] * n_cand
        return _Word(spelling, letters, fixed, [phones], n_cand, 0, 1, SRC_NONE, no_char, no_yo)
    info = infos[id(group[host])]
    decision = info.decision or marked(group[host].text)
    shown = "".join(CHARS[chars[index]] for index in info.letters)
    readings, keys, label = candidates(shown, decision, use_dict=use_dict, max_cand=max_cand)
    variants = [
        chain((*texts[:host], (reading, group[host].hyphen), *texts[host + 1 :]))
        for reading in readings
    ]
    ref = max(label, 0)  # an unknown word's reference is the first hypothesis
    keep = [ref]
    if consistent(variants[ref], host, readings[ref]):
        keep = [
            k
            for k in range(len(readings))
            if k == ref
            or (
                len(variants[k]) == len(variants[ref])
                and consistent(variants[k], host, readings[k])
            )
        ]
    return _Word(
        spelling,
        letters,
        tuple(readings[k] for k in keep),
        [variants[k] for k in keep],
        len(keep),
        keep.index(label) if label >= 0 else -1,
        int(decision.label is not None and not decision.dict_only),
        decision.source,
        [info.letters[keys[k][0]] if 0 <= keys[k][0] < len(info.letters) else -1 for k in keep],
        [keys[k][1] for k in keep],
    )


def _rule_words(
    lang: int, tokens: Sequence[_RuleToken], low: str, char_at: Sequence[int], stressed: bool
) -> list[_Word]:
    """Rule-based language words from consecutive tokens of one phrase (``Language.words``:
    assimilation rules see the whole run). A hyphenated part is a separate phonetic word."""
    parts: list[tuple[str, int]] = []  # (lowercased part, position in text)
    for token in tokens:
        offset = token.start
        for part in low[token.start : token.start + len(token.text)].split("-"):
            if part:
                parts.append((part, offset))
            offset += len(part) + 1
    spec = _languages.by_id(lang)
    assert spec.words is not None
    read = spec.words([part for part, _ in parts], stressed)
    if len(read) != len(parts):
        raise AssertionError(f"{spec.code}.words: {len(read)} readings for {len(parts)} words")
    out: list[_Word] = []
    for (part, offset), item in zip(parts, read, strict=True):
        reading, source, word = item.reading, item.source, item.phones
        if not word:
            continue
        letters = [char_at[offset + i] for i, char in enumerate(part) if char in _LETTERS]
        n_cand = int(any(phone in VOWEL_SET for phone, _ in word))
        mark = reading.find("+")
        cand = -1
        if mark >= 0:
            position = sum(char in _LETTERS for char in reading[:mark])
            cand = letters[position] if position < len(letters) else -1
        out.append(
            _Word(
                spelling=part.replace("+", ""),
                letters=letters,
                readings=(reading,) * n_cand,
                variants=[tuple((phone, level, 0) for phone, level in word)],
                n_cand=n_cand,
                label=0,
                given=1,
                source=source if n_cand else SRC_NONE,
                cand_char=[cand] * n_cand,
                cand_yo=[0] * n_cand,
                lang=lang,
            )
        )
    return out


def _attach(host: _Word, affix: _Word) -> _Word:
    """Glue a Kazakh suffix to the stem's phonetic word (``интернет`` + ``те``) in all
    hypotheses; the suffix loses its stress if the stem has one."""
    tail = affix.variants[0]
    if host.n_cand == 0:  # the stem has no vowels: the whole word behaves as a suffix
        return _Word(
            host.spelling + affix.spelling,
            host.letters + affix.letters,
            tuple(host.spelling + r for r in affix.readings),
            [host.variants[0] + tail],
            affix.n_cand,
            0,
            1,
            affix.source,
            affix.cand_char,
            affix.cand_yo,
            host.lang,
            host.phone_langs() + affix.phone_langs(),
        )
    if any(level for _, level, _ in host.ref):
        tail = tuple((phone, 0, unit) for phone, _, unit in tail)
    return _Word(
        host.spelling + affix.spelling,
        host.letters + affix.letters,
        tuple(reading + affix.spelling for reading in host.readings),
        [variant + tail for variant in host.variants],
        host.n_cand,
        host.label,
        host.given,
        host.source,
        host.cand_char,
        host.cand_yo,
        host.lang,
        host.phone_langs() + affix.phone_langs(),
    )


def _fill(values: list[int]) -> list[int]:
    """Language of silent tokens (``-1``): the left neighbour's, at the start the right one's."""
    current = next((value for value in values if value >= 0), _CORE_ID)
    out = []
    for value in values:
        current = value if value >= 0 else current
        out.append(current)
    return out


def encode(
    text: str,
    *,
    stressed: bool = False,
    stress_mode: str = "dict",
    max_cand: int = 12,
    fold_yo: bool = False,
    normalize: bool = True,
    userdict: _userdict.UserDict | Mapping[str, str] | str | Path | None = None,
    language: str = "auto",
    languages: Sequence[str] | None = None,
) -> Utterance:
    """Encode one phrase.

    ``stressed=True`` — the text is already normalized and stress-marked ("+", «ё»): it is only
    cleaned, unmarked words are unstressed (as in the dataset markup), ``normalize`` and the user
    dictionary do not apply. Otherwise the text is normalized (``normalize=False`` — cleanup
    only; digits and Latin raise ``NotNormalized``), and stress comes from the dictionary
    (``stress_mode="dict"``) or stays open (``"none"`` — no dictionary at all, hypotheses
    included). In ``"dict"`` a homograph whose context rule fired (``homograph_cues``) gets a
    reliable label. ``"lite"`` — the external accentor with fixes
    (``lang.ru.context.LiteStress``: dictionary, a homograph's context rule or first reading or
    the homograph model if one is chosen, ``accent.onnx`` for unknown words) places "+" before
    encoding, then as ``"dict"``; this is how text is read at synthesis. "+" in the text
    overrides everything in any mode.

    ``userdict`` — user dictionary for this call (object, mapping or file path); ``None`` — the
    process-wide one (``userdict.install``). The dictionary, inline phonemes
    (``слово{f o n ˈe m}``) and the "capitalized name" rule apply only to unmarked text.

    ``language`` — the text language (``"auto"`` — detect, ``frontend.language.segment``);
    ``languages`` — the model's languages (``model.languages``), the candidates for ``"auto"``;
    ``None`` — every registered language without the Latin-script rule.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must not be empty")
    if stress_mode not in STRESS_MODES:
        raise ValueError(f"stress_mode: {stress_mode!r}; allowed {STRESS_MODES}")
    if max_cand < 1:
        raise ValueError("max_cand must be >= 1")
    use_dict = stress_mode != "none"
    words_dict = _userdict.active() if userdict is None else _userdict.resolve(userdict)
    lite = stress_mode == "lite" and not stressed
    prepared = _prepare(
        text, stressed, normalize, words_dict, lite=lite, language=language, languages=languages
    )
    cleaned, inline, lang_at = prepared.text, prepared.inline, prepared.lang_at
    low = cleaned.lower()
    if len(low) != len(cleaned):
        raise ValueError(f"lowercasing changes the text length: {cleaned!r}")

    # --- letters for the accentor: cleaned lowercase text without "+" ---
    chars: list[int] = [CHAR_TO_ID[CHAR_BOS]]
    char_at: list[int] = []  # position in cleaned → index in chars (-1 for "+")
    for char in low:
        if char == "+":
            char_at.append(-1)
            continue
        if fold_yo and char == "ё":
            char = "е"
        char_at.append(len(chars))
        chars.append(CHAR_TO_ID.get(char, CHAR_TO_ID[CHAR_UNK]))
    chars.append(CHAR_TO_ID[CHAR_EOS])

    words: list[_Word] = []
    pieces: list[Piece] = []
    runs: list[list[str]] = [[]]  # runs[i] — source marks after i words
    # words of the last sentence: (key, after a comma, language)
    sentence: list[tuple[str, bool, int]] = []
    sentence_closed = after_comma = False
    phrase_runs: list[_Run] = []
    infos: dict[int, _Info] = {}

    def flush() -> None:
        phrase: list[list[tuple[str, int]]] = []
        for run in phrase_runs:
            if run.lang == _CORE_ID:
                for group in phonetics.group_units(run.units):
                    word = _build_word(group, infos, chars, use_dict, max_cand)
                    if word is not None:
                        words.append(word)
                        runs.append([])
                        phrase.append([(phone, level) for phone, level, _ in word.ref])
                continue
            for position, word in enumerate(
                _rule_words(run.lang, run.tokens, low, char_at, stressed)
            ):
                if position == 0 and run.glue and phrase:
                    words[-1] = _attach(words[-1], word)
                    phrase[-1] = [(phone, level) for phone, level, _ in words[-1].ref]
                    continue
                words.append(word)
                runs.append([])
                phrase.append([(phone, level) for phone, level, _ in word.ref])
        if phrase:
            pieces.append((False, phrase))
        phrase_runs.clear()
        infos.clear()

    def note(key: str, lang: int) -> None:
        nonlocal sentence_closed, after_comma
        if sentence_closed:
            sentence.clear()
            sentence_closed = False
        sentence.append((key, after_comma, lang))
        after_comma = False

    def add_rule(token: str, start: int, glue: bool, lang: int) -> None:
        if glue or not phrase_runs or phrase_runs[-1].lang != lang:
            phrase_runs.append(_Run(lang, [], [], glue=glue))
        phrase_runs[-1].tokens.append(_RuleToken(token, start))
        note(low[start : start + len(token)].replace("+", ""), lang)

    def add_ru(token: str, start: int, number: int, whole: bool) -> None:
        parts = token.lower().split("-")
        if stressed or "+" in token:
            # stress-marked text: a word without "+" is unstressed (token parity)
            decided: list[tuple[str, Decision | None]] = [(part, None) for part in parts]
        elif whole and number in moved:
            host = stressed_preposition(parts[0])
            decided = [(host, Decision(SRC_MONO, host)) if moved[number] else (parts[0], None)]
        else:
            capital = [part[:1].isupper() for part in token.split("-")]
            decided = decide(parts, use_dict, capital)
            if use_dict:
                decided = _ru_context.context_cues(decided, parts, cleaned, start)
        spans: list[list[int]] = []
        offset = start
        for part in parts:
            found = [char_at[offset + i] for i, char in enumerate(part) if char in _LETTERS]
            if found:
                spans.append(found)
            offset += len(part) + 1
        made = phonetics.split_units("-".join(part for part, _ in decided))
        decisions = [d for (part, d) in decided if any(char in _LETTERS for char in part)]
        if not phrase_runs or phrase_runs[-1].lang != _CORE_ID:
            phrase_runs.append(_Run(_CORE_ID, [], []))
        for unit, letters, decision in zip(made, spans, decisions, strict=True):
            if len(letters) != len(unit.key):
                raise AssertionError(f"letters and unit diverged: {token!r}")
            infos[id(unit)] = _Info(letters, decision)
            phrase_runs[-1].units.append(unit)
            note(unit.key.replace("ё", "е"), _CORE_ID)

    matches = list(TOKEN.finditer(cleaned))
    moved = {} if stressed else _ru_context.moved_stress(cleaned, matches)
    for number, match in enumerate(matches):
        token = match.group()
        if token in PUNCTUATION:
            flush()
            pieces.append((True, token))
            if token in PUNCT_TO_CLASS:
                runs[-1].append(token)
            sentence_closed = sentence_closed or token in _TERMINAL
            after_comma = after_comma or token == ","
            continue
        if token in _SENTINELS:
            flush()
            tag = _SENTINELS[token]
            at = char_at[match.start()]
            words.append(_Word(tag, [at], (), [((tag, 0, 0),)], 0, 0, 1, SRC_NONE, [], []))
            runs.append([])
            pieces.append((False, [[(tag, 0)]]))
            continue
        if token in inline:
            flush()
            item = inline[token]
            fixed = tuple((phone, level, 0) for phone, level in item.phones)
            n_cand = int(any(phone in VOWEL_SET for phone, _ in item.phones))
            at = [char_at[match.start()]]
            readings = (item.spelling,) * n_cand  # no stressed letter: cand_char = -1
            no_char, no_yo = [-1] * n_cand, [0] * n_cand
            # rule-based piece: the word is its language's; core piece: by phonemes and letters
            lang = lang_at[match.start()]
            if lang == _CORE_ID:
                own = _languages.inline_language([p for p, _ in item.phones], item.spelling)
                lang = own if own is not None else lang
            words.append(
                _Word(item.spelling, at, readings, [fixed], n_cand, 0, 1, SRC_NONE, no_char, no_yo)
            )
            words[-1].lang = lang
            runs.append([])
            pieces.append((False, [list(item.phones)]))
            continue
        # per-language pieces of the token: usually one; a hybrid has the stem and the glued suffix
        bounds = [0] + [
            i
            for i in range(1, len(token))
            if lang_at[match.start() + i] != lang_at[match.start() + i - 1]
            or match.start() + i in prepared.glue_at
        ]
        for index, begin in enumerate(bounds):
            finish = bounds[index + 1] if index + 1 < len(bounds) else len(token)
            start = match.start() + begin
            part = token[begin:finish]
            glue = index > 0 or start in prepared.glue_at
            if lang_at[start] != _CORE_ID:
                add_rule(part, start, glue, lang_at[start])
            else:
                add_ru(part, start, number, whole=len(bounds) == 1)
    flush()

    seq = ru_tokenize(pieces)  # NothingToPronounce if nothing is pronounceable

    # --- assign tokens to words ---
    count = len(seq.symbols)
    symbols = list(seq.symbols)
    ids = list(seq.ids)
    word_of = [-1] * count
    syll = [-1] * count
    nucleus = [0] * count
    word_pos = [0] * count
    region = [0] * count  # how many words have started by this token
    at = [-1] * count  # phoneme index within the word
    var_ids = np.repeat(np.array(ids, dtype=np.int64)[:, None], max_cand, axis=1)
    var_stress = np.repeat(np.array(seq.stress, dtype=np.int64)[:, None], max_cand, axis=1)
    flat = [(w, i) for w, word in enumerate(words) for i in range(len(word.ref))]
    cursor = n_sylls = started = 0
    for t, symbol in enumerate(seq.symbols):
        if symbol not in RU_PHONE_SET and symbol != UNK:
            region[t] = started
            continue
        w, i = flat[cursor]
        cursor += 1
        word = words[w]
        size = len(word.ref)
        if i == 0:
            started = w + 1
            local, cores = syllabify([phone for phone, _, _ in word.ref], word.lang)
            for j in range(size):
                syll[t + j] = n_sylls + local[j]
                nucleus[t + j] = cores[j]
            n_sylls += local[-1] + 1
        region[t] = started
        word_of[t] = w
        at[t] = i
        word_pos[t] = 4 if size == 1 else 1 if i == 0 else 3 if i == size - 1 else 2
        if symbol == UNK and word.ref[i][0] in SYMBOL_TO_ID:  # fillers and Kazakh phonemes
            symbols[t] = word.ref[i][0]
            ids[t] = SYMBOL_TO_ID[symbols[t]]
            var_ids[t, :] = ids[t]
        for k in range(word.n_cand):
            phone, level, _ = word.variants[k][i]
            var_ids[t, k] = SYMBOL_TO_ID.get(phone, UNK_ID)
            var_stress[t, k] = level
    if cursor != len(flat):
        raise AssertionError("the tokenizer lost phonemes")
    langs = _fill(
        [words[w].phone_langs()[i] if w >= 0 else -1 for w, i in zip(word_of, at, strict=True)]
    )

    # --- source punctuation on the left and right ---
    n_words = len(words)
    reps = [_punct_reps(run) for run in runs[: n_words + 1]]
    left = [0] * (n_words + 1)  # nearest mark in gaps 0..r
    right = [0] * (n_words + 2)  # nearest mark in gaps r..n_words
    for r in range(n_words + 1):
        left[r] = reps[r][1] or (left[r - 1] if r else 0)
    for r in range(n_words, -1, -1):
        right[r] = reps[r][0] or right[r + 1]
    punct_prev = [left[word_of[t]] if word_of[t] >= 0 else left[region[t]] for t in range(count)]
    punct_next = [
        right[word_of[t] + 1] if word_of[t] >= 0 else right[region[t]] for t in range(count)
    ]

    # --- the only pause known from text is the long one at «…» ---
    # The class goes to the gap's carrier (as in ``units.build_layout``: the first punctuation
    # mark, otherwise the first silent token); everything else is 0, "unknown".
    pause_class = [0] * count
    for r in range(n_words + 1):
        if "…" not in runs[r]:
            continue
        gap = [t for t in range(count) if word_of[t] < 0 and region[t] == r]
        gap = [t for t in gap if ids[t] in PAUSABLE_IDS]
        marks = [t for t in gap if symbols[t] in PUNCTUATION]
        if gap:
            pause_class[(marks or gap)[0]] = PAUSE_LONG

    # --- words ---
    cand_char = np.full((n_words, max_cand), -1, dtype=np.int64)
    cand_yo = np.zeros((n_words, max_cand), dtype=np.int64)
    char_word = [-1] * len(chars)
    for w, word in enumerate(words):
        cand_char[w, : word.n_cand] = word.cand_char
        cand_yo[w, : word.n_cand] = word.cand_yo
        for index in word.letters:
            char_word[index] = w

    def array(values: Sequence[int]) -> np.ndarray:
        return np.array(values, dtype=np.int64)

    shown_text = "".join(
        inline[char].markup if char in inline else _SENTINELS.get(char, char) for char in cleaned
    )
    return Utterance(
        text=shown_text,
        symbols=tuple(symbols),
        ids=array(ids),
        stress=array(seq.stress),
        word=array(word_of),
        syll=array(syll),
        nucleus=array(nucleus),
        word_pos=array(word_pos),
        punct_prev=array(punct_prev),
        punct_next=array(punct_next),
        pause_class=array(pause_class),
        var_ids=var_ids,
        var_stress=var_stress,
        n_cand=array([word.n_cand for word in words]),
        label=array([word.label for word in words]),
        given=array([word.given for word in words]),
        label_source=array([word.source for word in words]),
        cand_char=cand_char,
        cand_yo=cand_yo,
        chars=array(chars),
        char_word=array(char_word),
        sent_type=_sent_type(runs[n_words], sentence),
        cand_text=tuple(word.readings for word in words),
        words=tuple(word.spelling for word in words),
        unknown=tuple(phone for phone in seq.unknown if phone not in SYMBOL_TO_ID),
        lang=array(langs),
    )


def spoken_text(text: str, language: str = "auto", languages: Sequence[str] | None = None) -> str:
    """Raw text written out in words as ``encode`` does it: each piece by the normalizer of its
    language, without the user dictionary and the choice of stress for homographs."""
    out = ""
    for span in _language.segment(text, language, languages):
        body = span.text.lstrip("-") if span.glue else span.text
        spec = _languages.get(span.language)
        if spec.core:
            body = text_normalize(body.translate(_KK_TO_RU))
        else:
            _languages.ensure_dictionary(spec.code)
            assert spec.prepare is not None
            body = spec.prepare(body, False, True)
        if body.strip():
            out += body if span.glue or not out else " " + body
    return out


def stressed_text(utt: Utterance, choice: Sequence[int] | None = None) -> str:
    """Stress-marked text for the chosen hypotheses, in ``ru.phonemize_marked`` format.

    ``choice[w]`` — hypothesis index of word ``w``; defaults to the reference (the label, or the
    first one for an unknown word). This turns the accentor's choice back into text with "+"
    and «ё».
    """
    out = [CHARS[int(i)] for i in utt.chars[1:-1]]
    for position, name in enumerate(out):
        if name == CHAR_UNK:  # only the apostrophe and fillers fall outside the letter table
            w = int(utt.char_word[position + 1])
            out[position] = utt.words[w] if w >= 0 else "'"
    for w in range(utt.n_words):
        if int(utt.n_cand[w]) < 1 or int(utt.cand_char[w, 0]) < 0:
            continue
        k = int(choice[w]) if choice is not None else max(int(utt.label[w]), 0)
        if not 0 <= k < int(utt.n_cand[w]):
            raise ValueError(f"word {w} has no hypothesis {k}")
        start = end = int(utt.cand_char[w, 0])
        while int(utt.chars[start - 1]) in _LETTER_IDS:
            start -= 1
        while int(utt.chars[end + 1]) in _LETTER_IDS:
            end += 1
        out[start - 1 : end] = [utt.cand_text[w][k]] + [""] * (end - start)
    return "".join(out)


def _restore_case(marked: str, source: str) -> str:
    """Restore letter case from ``source`` into stress-marked ``marked`` (the same text
    lowercased; "+" and «ё» may differ). On any other mismatch return ``marked`` as is."""
    out: list[str] = []
    letters = [char for char in source if char != "+"]
    position = 0
    for char in marked:
        if char == "+":
            out.append(char)
            continue
        if position >= len(letters):
            return marked
        original = letters[position]
        position += 1
        if original.lower().replace("ё", "е") != char.replace("ё", "е"):
            return marked
        out.append(char.upper() if original.isupper() else char)
    return "".join(out) if position == len(letters) else marked


def normalize_text(
    text: str,
    stress_mode: str = "lite",
    *,
    choose: Callable[[Utterance], Sequence[int]] | None = None,
    userdict: _userdict.UserDict | Mapping[str, str] | str | Path | None = None,
    keep_case: bool = True,
    language: str = "auto",
    languages: Sequence[str] | None = None,
) -> str:
    """Normalized, "+"-stress-marked text: a draft of the ``text_stressed`` column to review.

    Exactly the "+" and «ё» that data preparation will see (``encode(..., stressed=True)``):
    ``ru.phonemize_marked(normalize_text(t))`` gives the reference tokens of ``encode(t)``.
    Stress of unknown words: ``stress_mode="lite"`` (default) — dictionary and ``accent.onnx``
    (``ru.accent``); ``"dict"`` — the first vowel (the real one would be chosen by the model's
    accentor); ``choose(utt)`` — a custom hypothesis choice, e.g. by a
    pretrained accentor (``vocula.eval.stress.predicted_text``). ``keep_case`` —
    restore the source case. ``language``, ``languages`` — as in ``encode``.
    """
    utt = encode(
        text, stress_mode=stress_mode, userdict=userdict, language=language, languages=languages
    )
    marked = stressed_text(utt, choose(utt) if choose is not None else None)
    # rule-based languages lowercase the text; without numbers the source has the same letters
    source = text if language != "auto" and utt.text == text.lower() else utt.text
    return _restore_case(marked, source) if keep_case else marked
