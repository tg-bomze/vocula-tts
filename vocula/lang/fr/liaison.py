"""French liaison and h aspiré across the words of one phrase."""

from __future__ import annotations

from collections.abc import Sequence

from ..common.rules import Phones
from .g2p import VOWEL_LETTERS

# ---------------------------------------------------------------------------------------------
# h aspiré
# ---------------------------------------------------------------------------------------------

# nouns and adjectives: + s / x, and + e / es unless they end in e
_H_NOMINAL = """
    hache hachis haie haillon haine haineux hall halle halte hamac hameau hamburger hamster
    hanche handball handicap hangar hanneton harcèlement hardi hareng harem hargne hargneux
    haricot harnais harpe harpon hasard hasardeux hâte hâtif haut hautain hautbois hauteur
    havre hérisson hernie héron héros hêtre heurt hibou hideux hiérarchie hiérarchique hippie
    hobby hochet hockey holding hollandais hollande homard hongrie hongrois honte honteux
    hoquet hors hotte houblon houille houle housse houx hublot huée huit huitième huppe
    hurlement hussard hutte
"""
# verb stems: + the endings below
_H_VERBAL = "hach handicap hant harcel harcèl hasard hât hauss heurt hiss hu hurl hériss"
_VERB_ENDINGS = (
    "er", "e", "es", "ent", "ons", "ez", "é", "ée", "és", "ées", "ant", "ait", "ais", "aient",
    "ai", "a", "as", "èrent", "era", "erai", "eront", "erait", "ions", "iez",
)  # fmt: skip
_H_FORMS = "haïr hais hait haïssons haïssez haïssent haï haïe haïs haïes hautement hauts"


def _aspirated() -> frozenset[str]:
    forms: set[str] = set(_H_FORMS.split())
    for base in _H_NOMINAL.split():
        forms.update((base, base + "s", base + "x"))
        if base.endswith("eux"):
            forms.update((base[:-1] + "se", base[:-1] + "ses"))
        elif not base.endswith("e"):
            forms.update((base + "e", base + "es"))
    for stem in _H_VERBAL.split():
        forms.update(stem + ending for ending in _VERB_ENDINGS)
    return frozenset(forms)


ASPIRATED: frozenset[str] = _aspirated()

# vowel-initial words that still block liaison
_BLOCKING = frozenset(
    ("et", "oui", "onze", "onzième", "onzièmes", "ouistiti", "ouistitis", "uhlan", "uhlans")
)


def vowel_initial(word: str) -> bool:
    """The word starts with a vowel for liaison (mute h counts; h aspiré, oui, onze and a
    consonantal y do not)."""
    word = word.replace("+", "")
    if not word or word in _BLOCKING or word in ASPIRATED:
        return False
    if word[0] == "h":
        return len(word) > 1 and word[1] in VOWEL_LETTERS
    if word[0] == "y" and len(word) > 1 and word[1] in VOWEL_LETTERS:
        return word == "yeux"  # yaourt, yoga: [j] is a consonant
    return word[0] in VOWEL_LETTERS


# ---------------------------------------------------------------------------------------------
# Triggers
# ---------------------------------------------------------------------------------------------

# liaison before any vowel-initial word
_ALWAYS = frozenset(
    (
        "les", "des", "ces", "mes", "tes", "ses", "nos", "vos", "leurs", "aux", "un", "aucun",
        "mon", "ton", "son", "quelques", "plusieurs", "certains", "certaines", "quels",
        "quelles", "lesquels", "lesquelles", "desquels", "desquelles", "auxquels", "auxquelles",
        "autres", "dautres", "dans", "en", "chez", "sans", "sous", "dès", "très", "cest",
    )
)  # fmt: skip
_PRONOUNS = frozenset(("nous", "vous", "ils", "elles", "on"))
_SUBJECTS = frozenset(("il", "ils", "elle", "elles", "on"))
# numerals and prenominal adjectives: liaison before a content word
_NUMERALS = frozenset(("deux", "trois", "six", "dix", "vingt", "vingts", "cent", "cents"))
_ADJECTIVES = frozenset(
    (
        "petit", "petits", "petites", "grand", "grands", "grandes", "gros", "grosses", "bon",
        "bons", "bonnes", "mauvais", "mauvaises", "beaux", "belles", "jolis", "jolies",
        "nouveaux", "nouvelles", "vieux", "vieilles", "jeunes", "ancien", "anciens",
        "anciennes", "certain", "plein", "prochain", "prochains", "prochaines", "premier",
        "premiers", "premières", "dernier", "derniers", "dernières", "nombreux", "nombreuses",
        "différents", "différentes", "divers", "diverses",
    )
)  # fmt: skip
# adjectives that lose their nasal vowel in liaison (bon ami [b o n])
_DENASAL = frozenset(("bon", "ancien", "certain", "plein", "prochain"))
# words after which a numeral, an adjective or a pronoun makes no liaison
_FUNCTION = frozenset(
    (
        "ou", "où", "à", "au", "aux", "avec", "aussi", "ainsi", "alors", "après", "avant",
        "autour", "autant", "assez", "ici", "encore", "enfin", "ensuite", "ensemble", "entre",
        "eux",
    )
)  # fmt: skip
_NOT_CONTENT = _FUNCTION | frozenset(
    ("en", "y", "est", "a", "as", "ai", "ont", "il", "ils", "elle", "elles", "on", "un", "une")
)
_QUAND = frozenset(("il", "ils", "elle", "elles", "on", "un", "une", "en", "est", "nous", "vous"))
# verb forms that take a liaison [t] before an inverted subject pronoun (+ any form in -ait)
_INVERSION_VERBS = frozenset(
    (
        "est", "sont", "ont", "font", "vont", "fait", "dit", "peut", "veut", "doit", "sait",
        "vaut", "faut", "vient", "tient", "devient", "prend", "comprend", "apprend", "rend",
        "attend", "entend", "répond", "perd", "vend", "met", "permet", "part", "sort", "dort",
        "sert", "suit", "vit", "lit", "écrit", "croit", "voit", "boit", "reçoit", "finit",
        "choisit", "connaît", "paraît", "plaît", "naît", "conduit", "produit",
    )
)  # fmt: skip
_AIT_NOUNS = frozenset(
    ("lait", "trait", "portrait", "souhait", "attrait", "retrait", "extrait", "abstrait")
)
# vingt is [v ɛ̃ t] in 21–29 (not in quatre-vingt-…)
_AFTER_VINGT = frozenset(("et", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf"))
# fixed phrases: (words, index of the word that makes the liaison)
_FIXED: tuple[tuple[tuple[str, ...], int], ...] = tuple(
    (tuple(phrase.split()), index)
    for phrase, index in (
        ("plus ou moins", 0),
        ("de plus en plus", 1),
        ("de moins en moins", 1),
        ("de temps en temps", 1),
        ("de haut en bas", 1),
        ("tout à fait", 0),
        ("tout à coup", 0),
        ("tout à lheure", 0),
        ("petit à petit", 0),
        ("mot à mot", 0),
        ("pied à terre", 0),
        ("vis à vis", 0),
        ("pot au feu", 0),
        ("quant à", 0),
        ("quant aux", 0),
        ("comment allez", 0),
        ("bien entendu", 0),
        ("avant hier", 0),
        ("états unis", 0),
        ("etats unis", 0),
        ("nations unies", 0),
        ("champs élysées", 0),
    )
)

# the liaison consonant of a word's final letter
_LATENT = {"s": "z", "x": "z", "z": "z", "t": "t", "d": "t", "n": "n", "r": "ʁ", "f": "v"}
# a pronounced final consonant the liaison consonant replaces (six [s i s] → [s i] [z …])
_REPLACES = {"z": ("s", "z"), "t": ("t", "d"), "v": ("f",), "n": ("n",), "ʁ": ("ʁ",)}
_ORAL = {"ɔ̃": "o", "ɛ̃": "e", "ɑ̃": "a"}
_ONSET = frozenset(("a", "e", "i", "o", "u", "ʏ", "ɵ", "ə", "ɑ̃", "ɛ̃", "ɔ̃", "w", "j"))


def _latent(word: str) -> str:
    return _LATENT.get(word[-1:], "")


def _inversion_verb(word: str) -> bool:
    return word in _INVERSION_VERBS or (
        word.endswith(("ait", "aît")) and len(word) > 3 and word not in _AIT_NOUNS
    )


def _inverted(previous: str, pronoun: str) -> bool:
    """The pronoun follows its verb (avez-vous, ont-ils, a-t-il): no liaison after it."""
    if pronoun == "nous":
        return previous.endswith("ons") or previous == "sommes"
    if pronoun == "vous":
        return previous.endswith("ez") or previous in ("êtes", "faites", "dites")
    return previous == "t" or _inversion_verb(previous)


def _fixed(words: Sequence[str], i: int) -> bool:
    for phrase, index in _FIXED:
        start = i - index
        if start >= 0 and tuple(words[start : start + len(phrase)]) == phrase:
            return True
    return False


def consonant(words: Sequence[str], i: int) -> str:
    """The liaison consonant between ``words[i]`` and ``words[i + 1]`` ("" — none); words are
    lowercase without "+"."""
    if i + 1 >= len(words):
        return ""
    word, following = words[i], words[i + 1]
    previous = words[i - 1] if i else ""
    if _fixed(words, i):
        return _latent(word)
    # numeral compounds: before a consonant or h aspiré too
    if word == "vingt" and previous != "quatre" and following in _AFTER_VINGT:
        return "t"
    if word == "dix" and following in ("huit", "neuf"):
        return "z"
    if not vowel_initial(following):
        return ""
    if word in _ALWAYS:
        return _latent(word)
    if word in _PRONOUNS:
        if following in _FUNCTION or _inverted(previous, word):
            return ""
        return _latent(word)
    if word == "quand":
        return "t" if following in _QUAND else ""
    if following in _SUBJECTS and _inversion_verb(word):
        return "t"
    if word == "neuf":
        return "v" if following in ("ans", "heures") else ""
    if word in _NUMERALS or word in _ADJECTIVES:
        return "" if following in _NOT_CONTENT else _latent(word)
    if following == "y" and (word.endswith(("ons", "ez")) or word == "vas"):
        return "z"  # allons-y, allez-y, vas-y
    return ""


def apply(words: Sequence[str], phones: Sequence[Phones]) -> list[Phones]:
    """Phonemes of a phrase's words (``words`` — lowercase, "+" allowed) with liaisons made."""
    plain = [word.replace("+", "") for word in words]
    out = [list(item) for item in phones]
    for i in range(len(plain) - 1):
        if plain[i] == "t" and i and plain[i + 1] in _SUBJECTS:
            # euphonic t (a-t-il, va-t-on): the onset of the pronoun
            out[i + 1] = [("t", 0), *out[i + 1]]
            out[i] = []
            continue
        sound = consonant(plain, i)
        if not sound or not out[i] or not out[i + 1]:
            continue
        left = out[i]
        if left[-1][0] in _REPLACES[sound]:
            left.pop()
        elif sound == "n" and plain[i] in _DENASAL and left[-1][0] in _ORAL:
            left[-1] = (_ORAL[left[-1][0]], left[-1][1])
        if out[i + 1][0][0] in _ONSET:
            out[i + 1] = [(sound, 0), *out[i + 1]]
        else:
            left.append((sound, 0))
    return out
