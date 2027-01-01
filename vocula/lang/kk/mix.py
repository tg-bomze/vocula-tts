"""Kazakh–Russian segmenter: the language of each word in mixed text (code-switching), untagged."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache

from ..base import Span
from ..ru.lexicon import fold, stress_extra, stress_lexicon
from ..ru.normalizer.clean import KK_ONLY, LETTER, is_kazakh_latin
from . import detect, letters, morph
from . import numbers as kk_numbers
from .normalize import parse_chain as kk_parse_chain

LANGUAGE_MODES: tuple[str, ...] = ("auto", "ru", "kk")

_CHUNK = re.compile(r"\S+")
_EDGE = re.compile(r"^[^\w+́]+|[^\w+́]+$")
_LATIN = re.compile(r"[A-Za-zÀ-ɏ]")
_LATIN_TOKEN = re.compile(r"[A-Za-zÀ-ɏİı]+")
_CYRILLIC = re.compile(rf"[{LETTER}]")
_LETTERS_ONLY = re.compile(rf"[{LETTER}+́]+")
_NUMBER_AFFIX = re.compile(r"\d[^\s\w]*-(?P<affix>[^\W\d_]+)$")
_RU_ONLY = frozenset("ъьёщэвфцчЪЬЁЩЭВФЦЧ")
_KK_ONLY = frozenset(KK_ONLY)
# Kazakh suffixes after digits that have no Kazakh-only letters.
_KK_NUMBER_AFFIXES = frozenset(
    (
        *("да", "де", "та", "те", "дан", "ден", "тан", "тен", "нан", "нен", "ге", "ке", "ы"),
        *("сы", "сі", "шы", "ші", "ншы", "ыншы", "мен", "бен", "пен", "лар", "лер", "дар"),
        *("дер", "тар", "тер", "нда", "нде", "ында", "сына", "сында"),
    )
)
# Russian case endings after a Latin word (``email-а``, ``Bluetooth-ом``); those shared with
# Kazakh (``-ы``, ``-а``, ``-е``) are decided by the matrix language.
_RU_LATIN_ENDINGS = frozenset(
    ("ом", "ем", "ой", "ей", "ам", "ям", "ами", "ями", "ах", "ях", "ов", "ев", "у", "ю", "я", "и")
)
_AMBIGUOUS_LATIN_ENDINGS = frozenset(["а", "е", "ы"])
_BRAND_AFFIX = re.compile(
    rf"(?P<latin>[A-Za-z](?:[A-Za-z0-9.&'’+-]*[A-Za-z0-9])?)-(?P<affix>[{LETTER}]+)"
)
_CLAUSE_END = frozenset(",;:.!?…")
_VOWEL_LETTERS = frozenset("аоуыэяёюиеәөүұі")
_SENTENCE_END = frozenset(".!?…")


@dataclass
class _Chunk:
    text: str
    start: int
    end: int
    language: str | None
    # "word", "latin", "brand" (Latin + "-" + Cyrillic suffix), "number", "symbol"
    kind: str
    strong: bool = False
    formula: bool = False  # part of a Kazakh formula (``kk.detect.KK_FORMULAS``)


# --- word language ---------------------------------------------------------------------------


def word_language(word: str) -> str | None:
    """``"kk"``, ``"ru"`` or ``None`` (undecidable without context) for one Cyrillic word."""
    result = detect.word_language(word)
    return None if result is None else str(result)


def in_ru_lexicon(word: str) -> bool:
    """The word form is in the Russian stress dictionary («ё» folded). ``stress_extra`` does not
    count: rare words and names there are no evidence of Russian."""
    key = fold(word)
    return key in stress_lexicon() and key not in stress_extra()


def _known_kazakh(word: str) -> bool:
    """A word from the Kazakh dictionary or frequent-word list (берді, баланы): never a Russian
    stem with a Kazakh suffix, even if the stem is also a Russian word form."""
    lower = word.lower()
    return lower in detect.KK_COMMON or lower in detect.kk_lexicon() or lower in detect.not_hybrid()


def split_hybrid(word: str) -> tuple[str, str] | None:
    """``(Russian stem, Kazakh suffix)`` for words like ``интернетте``, else ``None``.

    The whole word must not be a Russian word form (``столы`` is not ``стол + ы``); a word with
    "+" is not split.
    """
    if not _LETTERS_ONLY.fullmatch(word):
        return None
    plain = word.replace("+", "").replace("́", "")
    if plain != word or in_ru_lexicon(plain):
        return None
    result = detect.split_hybrid(plain)
    if result is None:
        return None
    stem, affix = result
    return str(stem), str(affix)


def _core(chunk: str) -> str:
    return _EDGE.sub("", chunk)


def _number_affix_language(core: str) -> str | None:
    m = _NUMBER_AFFIX.search(core)
    if m is None:
        return None
    affix = m["affix"].lower()
    if set(affix) & _KK_ONLY or affix in _KK_NUMBER_AFFIXES:
        return "kk"
    return "ru"


def _acronym_or_brand(token: str) -> bool:
    if len(token) > 1 and token.isupper():
        return True
    return any(ch.isupper() for ch in token[1:]) and not token.isupper()


# --- chunking --------------------------------------------------------------------------------


def _chunks(text: str) -> list[_Chunk]:
    out: list[_Chunk] = []
    for m in _CHUNK.finditer(text):
        core = _core(m[0])
        if not core:
            kind = "symbol"
        elif _BRAND_AFFIX.fullmatch(core) and _CYRILLIC.search(core):
            kind = "brand"
        elif _CYRILLIC.search(core):
            kind = "word"
        elif _LATIN.search(core):
            kind = "latin"
        elif any(ch.isdigit() for ch in core):
            kind = "number"
        else:
            kind = "symbol"
        out.append(_Chunk(m[0], m.start(), m.end(), None, kind))
    return out


def _kazakh_latin_text(chunks: Sequence[_Chunk]) -> bool:
    """The Latin words are Kazakh Latin-2021, not English."""
    latin = [c for c in chunks if c.kind == "latin"]
    cyrillic = sum(c.kind == "word" for c in chunks)
    if not latin or len(latin) <= cyrillic:
        return False
    tokens = [t for c in latin for t in _LATIN_TOKEN.findall(c.text)]
    common = sum(t.lower() in letters.KK_LATIN_WORDS for t in tokens)
    markers = sum(is_kazakh_latin(t) for t in tokens)  # ä ö ü ğ ş ū ñ ı
    q_words = sum(letters.is_kk_latin(t) for t in tokens) - markers  # "q" not before "u"
    return common >= 2 or markers >= 2 or (markers + q_words >= 1 and common >= 1)


@cache
def _formula_index() -> dict[str, tuple[tuple[str, ...], ...]]:
    """``KK_FORMULAS`` grouped by first word."""
    grouped: dict[str, list[tuple[str, ...]]] = {}
    for formula in detect.KK_FORMULAS:
        if formula:
            grouped.setdefault(formula[0], []).append(formula)
    return {first: tuple(group) for first, group in grouped.items()}


def _formula_key(chunk: _Chunk) -> str:
    return letters.fold_homoglyphs(_core(chunk.text)).lower().replace("+", "").replace("́", "")


def _formula_chunks(chunks: Sequence[_Chunk]) -> set[int]:
    """Words of a Kazakh formula (``kk.detect.KK_FORMULAS``): several consecutive words in one
    clause (``Ладно, сау бол.``) or a single word forming a whole clause (``Спасибо. Рахмет!``)."""
    by_first = _formula_index()
    ids = _sentence_and_clause_ids(chunks)
    clauses: dict[tuple[int, int], list[int]] = {}
    for index in range(len(chunks)):
        clauses.setdefault(ids[index], []).append(index)
    found: set[int] = set()
    for members in clauses.values():
        keys = [_formula_key(chunks[i]) if chunks[i].kind == "word" else None for i in members]
        for start, key in enumerate(keys):
            for formula in by_first.get(key, ()) if key is not None else ():
                size = len(formula)
                if size == 1 and len(members) > 1:
                    continue  # a one-word formula must be a whole clause
                if tuple(keys[start : start + size]) == formula:
                    found.update(members[start : start + size])
    return found


def _syllables(word: str) -> int:
    return sum(ch in _VOWEL_LETTERS for ch in word)


def _brand_affix_language(core: str) -> str | None:
    """Suffix language in ``Bluetooth-қа`` (``kk``), ``Bluetooth-ом`` (``ru``); ``None`` for endings
    both languages write (``-ы``, ``-а``, ``-е``)."""
    match = _BRAND_AFFIX.fullmatch(core)
    if match is None:
        return None
    affix = match["affix"].lower()
    if set(affix) & _KK_ONLY:
        return "kk"
    if affix in _AMBIGUOUS_LATIN_ENDINGS:
        return None
    if affix in _RU_LATIN_ENDINGS or set(affix) & _RU_ONLY:
        return "ru"
    if kk_parse_chain(affix) is not None:
        return "kk"
    return "ru"


def _shared_form(lower: str) -> bool:
    """Also a Russian word form (``бала``, ``той``): not Kazakh evidence on its own."""
    return lower in detect.RU_COMMON or in_ru_lexicon(lower)


def _decisive(core: str, sentence_start: bool, vocative: bool) -> bool:
    """A single word that makes the text definitely mixed: a Kazakh stem with a suffix chain
    (``барамыз``, ``жаста``) in lowercase (capitalized mid-sentence it is a name, ``Жанар``), in
    an address (``Бауырым, …``) or sentence-initial with an inflection names never take
    (``Балалар уже спят``)."""
    found, outer = morph.analyze(core.lower())
    if found < 2 or _syllables(core.lower()) < 2:  # бар, мин: also Russian monosyllables
        return False
    if core[:1].islower() or vocative:
        return True
    return sentence_start and outer in morph.INFLECTIONS


def _has_kazakh(chunks: Sequence[_Chunk], kk_latin: bool) -> bool:
    """Whether the text contains Kazakh (the gate before per-word language detection).

    Plain Russian text does not open the gate: words that can also be Russian (``той``,
    ``бала``) and monosyllables count as half, Russian words count against; with no Russian
    words one point is enough (``Ол бала.``).
    """
    if any(set(c.text) & _KK_ONLY or set(c.text.lower()) & _KK_ONLY for c in chunks):
        return True
    if kk_latin:
        return True
    if any(c.kind == "number" and _number_affix_language(_core(c.text)) == "kk" for c in chunks):
        return True
    if any(c.kind == "brand" and _brand_affix_language(_core(c.text)) == "kk" for c in chunks):
        return True
    if _formula_chunks(chunks):
        return True  # сау бол, рахмет: Kazakh formulas in Russian speech
    kk = ru = 0.0
    sentence_start = True
    for chunk in chunks:
        if chunk.kind != "word":
            sentence_start = sentence_start and chunk.kind == "symbol"
            continue
        core = _core(chunk.text)
        lower = core.lower()
        vocative = chunk.text.rstrip()[-1:] in ",!"
        language = word_language(core)
        if language == "ru":
            ru += 1.0 if lower in detect.RU_COMMON or set(lower) & _RU_ONLY else 0.5
        elif language == "kk":
            if lower in detect.ADDRESS_TERMS and (core[:1].islower() or vocative):
                return True  # бауырым, апа: an address, not a name
            if _shared_form(lower):
                kk += 0.5  # бала, той: Kazakh only if there is no Russian around
            else:
                kk += 1.0 if _syllables(lower) > 1 else 0.5
                if _decisive(core, sentence_start, vocative):
                    return True
        sentence_start = chunk.text.rstrip()[-1:] in _SENTENCE_END
    return (kk >= 2 and kk > ru) or (kk >= 1 and ru == 0)


def _sentence_and_clause_ids(chunks: Sequence[_Chunk]) -> list[tuple[int, int]]:
    """``(sentence, clause)`` of each chunk: a mark at the end of a chunk closes them."""
    out: list[tuple[int, int]] = []
    sentence = clause = 0
    for chunk in chunks:
        out.append((sentence, clause))
        last = chunk.text.rstrip()[-1:]
        if last in _CLAUSE_END or chunk.kind == "symbol":
            clause += 1
        if last in _SENTENCE_END:
            sentence += 1
    return out


def _majority(languages: Sequence[str | None]) -> str | None:
    kk, ru = languages.count("kk"), languages.count("ru")
    return None if kk == ru else ("kk" if kk > ru else "ru")


def _context(chunks: list[_Chunk], matrix: str) -> None:
    """An unclear word follows its clause (alone in the clause — the dictionary), then its
    sentence, then the nearest decided word, then ``matrix``; a short Russian dictionary word
    (``нами``) becomes Kazakh only if all its neighbours in the sentence are Kazakh."""
    ids = _sentence_and_clause_ids(chunks)
    words = [i for i, c in enumerate(chunks) if c.kind == "word"]
    decided = {i: chunks[i].language for i in words}
    by_clause: dict[tuple[int, int], list[str | None]] = {}
    by_sentence: dict[int, list[int]] = {}
    for i in words:
        by_clause.setdefault(ids[i], []).append(decided[i])
        by_sentence.setdefault(ids[i][0], []).append(i)
    for index in words:
        if decided[index] is not None:
            continue
        same_clause = by_clause[ids[index]]
        sentence = by_sentence[ids[index][0]]
        language = _majority(same_clause)
        if language is None and not any(same_clause):
            # alone in its clause (``Слушай, біз …``): the dictionary decides
            language = word_language(_core(chunks[index].text))
        language = language or _majority([decided[i] for i in sentence])
        if language is None:
            nearest = min(
                ((abs(i - index), i) for i in sentence if decided[i] is not None), default=None
            )
            language = decided[nearest[1]] if nearest else matrix
        chunks[index].language = language
    for position, index in enumerate(words):
        chunk = chunks[index]
        if chunk.language != "ru" or chunk.strong or len(_core(chunk.text)) > 4:
            continue
        sentence = ids[index][0]
        neighbours = [
            chunks[words[p]]
            for p in (position - 1, position + 1)
            if 0 <= p < len(words) and ids[words[p]][0] == sentence
        ]
        # a formula is an island (``Окей, рахмет, …``), not Kazakh context
        if neighbours and all(n.language == "kk" and not n.formula for n in neighbours):
            chunk.language = "kk"  # a short Russian dictionary match inside Kazakh


def _decide(chunks: list[_Chunk], mode: str) -> str:
    """Fill in the chunks' ``language``; return the matrix language."""
    kk_latin = mode != "ru" and _kazakh_latin_text(chunks)
    if mode == "ru" or (mode == "auto" and not _has_kazakh(chunks, kk_latin)):
        for chunk in chunks:
            chunk.language = "ru"
        return "ru"
    forced = mode if mode != "auto" else None
    formulas = _formula_chunks(chunks) if forced is None else set()
    for index, chunk in enumerate(chunks):
        if index in formulas:
            chunk.language, chunk.strong, chunk.formula = "kk", True, True  # сау бол
            continue
        core = _core(chunk.text)
        if chunk.kind == "latin":
            if (kk_latin and not _acronym_or_brand(core)) or (
                forced == "kk" and letters.is_kk_latin(core)
            ):
                chunk.language, chunk.strong = "kk", True
            else:
                chunk.language, chunk.strong = "ru", True  # English: read with Russian phonemes
        elif chunk.kind == "number":
            chunk.language = forced or _number_affix_language(core)
            chunk.strong = chunk.language is not None
        elif chunk.kind == "brand":
            chunk.language = forced or _brand_affix_language(core)
            chunk.strong = chunk.language is not None
        elif chunk.kind == "word":
            if forced is not None:
                chunk.language, chunk.strong = forced, True
                continue
            language = word_language(core)
            lower = core.lower()
            if language == "ru" and split_hybrid(core) is not None:
                language = "kk"  # Russian stem + Kazakh suffix: Kazakh grammar
            elif (
                language == "kk"
                and lower in detect.KK_COMMON
                and lower not in detect.ADDRESS_TERMS
                and _shared_form(lower)
            ):
                language = None  # also a Russian word form (бала, той): context decides
            strong = bool(set(lower) & (_KK_ONLY | _RU_ONLY)) or lower in detect.RU_COMMON
            if language == "ru" and not strong and core[:1].isupper() and core[1:].islower():
                language = None  # a name (Ерлан, Шымкент) is read in its clause's language
            chunk.language, chunk.strong = language, strong or language == "kk"
    decided = [c.language for c in chunks if c.kind in ("word", "latin", "brand") and c.language]
    matrix = forced or ("kk" if decided.count("kk") >= decided.count("ru") else "ru")
    for chunk in chunks:
        if chunk.kind == "brand" and chunk.language is None:
            chunk.language = matrix
    if forced is None:
        _context(chunks, matrix)
    _neighbours(chunks, matrix)
    return matrix


def _neighbours(chunks: list[_Chunk], matrix: str) -> None:
    """A number follows the next word if it is in the matrix language or continues an insertion
    (``Бүгін в 2 часа``); a lone inserted noun after the number does not switch it
    (``Маған 2 билет керек`` reads «екі»). Symbols follow the previous chunk."""
    for index, chunk in enumerate(chunks):
        if chunk.language is not None or chunk.kind != "number":
            continue
        following = next((c for c in chunks[index + 1 :] if c.kind in ("word", "latin")), None)
        previous = next(
            (c for c in reversed(chunks[:index]) if c.kind in ("word", "latin") and c.language),
            None,
        )
        if following is not None:
            language = following.language
            if language != matrix and previous is not None and previous.language != language:
                language = matrix
            chunk.language = language
            continue
        chunk.language = previous.language if previous is not None else matrix
    for index, chunk in enumerate(chunks):
        if chunk.language is None:
            previous = chunks[index - 1].language if index else None
            chunk.language = previous or next(
                (c.language for c in chunks[index + 1 :] if c.language), matrix
            )


def _brand_affix(latin: str, affix: str) -> str:
    """A Kazakh suffix chain after a brand, rebuilt for the spoken form: the spelling
    ``Bluetooth-қа`` follows the writer's idea of the vowels, speech follows ``блютус``."""
    from ..ru.normalizer.normalize import latin as read_latin

    chain = kk_parse_chain(affix)
    if chain is None or chain.ordinal or chain.collective or not chain.morphemes:
        return affix
    spoken = read_latin(latin).replace("+", "").replace("́", "").lower().strip()
    if not spoken or not _CYRILLIC.search(spoken):
        return affix
    rebuilt = kk_numbers.attach_all(spoken, list(chain.morphemes))
    if not rebuilt.startswith(spoken):
        return affix
    out = rebuilt[len(spoken) :]
    return out.upper() if affix.isupper() else out


def _spans(text: str, chunks: Sequence[_Chunk], mode: str, matrix: str) -> list[Span]:
    """Merge chunks into ``Span`` by language; split hybrids and brands with a Kazakh suffix."""
    spans: list[Span] = []
    run: list[_Chunk] = []

    def flush() -> None:
        if run:
            assert run[0].language is not None
            spans.append(Span(text[run[0].start : run[-1].end], run[0].language))
            run.clear()

    for chunk in chunks:
        hybrid = None
        if (
            mode != "ru"
            and chunk.kind == "word"
            and (matrix == "kk" or chunk.language == "kk")
            and not _known_kazakh(_core(chunk.text))  # берді, баланы: Kazakh words
        ):
            hybrid = split_hybrid(_core(chunk.text))
        brand = None
        if chunk.kind == "brand" and chunk.language == "kk":
            brand = _BRAND_AFFIX.search(chunk.text)
        if run and (run[0].language != chunk.language or hybrid or brand):
            flush()
        if brand is not None:
            # Bluetooth-қа: the Latin word is read by the normalizer (Russian phonemes), the Kazakh
            # suffix is rebuilt for the spoken form (блютус + қа).
            spans.append(Span(chunk.text[: brand.end("latin")], "ru"))
            affix = _brand_affix(brand["latin"], brand["affix"])
            tail = chunk.text[brand.end("affix") :]
            spans.append(Span(f"-{affix}{tail}", "kk", glue=True))
            continue
        if hybrid is not None:
            stem, _ = hybrid
            cut = chunk.text.index(_core(chunk.text)) + len(stem)
            spans.append(Span(chunk.text[:cut], "ru"))
            spans.append(Span(chunk.text[cut:], "kk", glue=True))
            continue
        run.append(chunk)
    flush()
    return spans


def segment(text: str, language: str = "auto") -> list[Span]:
    """Split raw ``text`` into per-language pieces (before normalization).

    ``language``: ``"auto"`` — detect by words, ``"ru"`` — all Russian, ``"kk"`` — Kazakh
    (brands and Latin-2021 are still parsed). Text with no Kazakh evidence is a single Russian
    ``Span`` with the original text.
    """
    if language not in LANGUAGE_MODES:
        raise ValueError(f"language {language!r}; allowed {LANGUAGE_MODES}")
    if not text.strip():
        return []
    if language == "ru":
        return [Span(text, "ru")]
    chunks = _chunks(text)
    matrix = _decide(chunks, language)
    if all(c.language == "ru" for c in chunks):
        return [Span(text, "ru")]
    return _spans(text, chunks, language, matrix)


def mix(text: str, forced: bool) -> list[Span]:
    """Kazakh's ``Language.segment``: a mix with Russian (``forced=False``) or all-Kazakh text
    (``forced=True``)."""
    return segment(text, "kk" if forced else "auto")
