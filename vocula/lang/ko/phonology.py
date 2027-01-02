"""Korean phonology: its contribution to the model inventory (``lang.base.Phonology``)."""

from __future__ import annotations

from ..base import Phonology

# Unicode conjoining Hangul jamo (NFD of all 11,172 modern Hangul syllables U+AC00..U+D7A3):
# 19 leading consonants (choseong), 21 vowels (jungseong), 27 trailing consonants (jongseong).
CHOSEONG = "".join(chr(code) for code in range(0x1100, 0x1113))
JUNGSEONG = "".join(chr(code) for code in range(0x1161, 0x1176))
JONGSEONG = "".join(chr(code) for code in range(0x11A8, 0x11C3))
LETTERS = CHOSEONG + JUNGSEONG + JONGSEONG

_CHOSEONG_DONORS = dict(
    zip(CHOSEONG, "гкндтрмбпссңчччктпх", strict=True),
)
_JUNGSEONG_DONORS = dict(
    zip(JUNGSEONG, "аеяяоеёеооееёуоеиюыии", strict=True),
)
_JONGSEONG_DONORS = dict(
    zip(JONGSEONG, "гккннндррмбрртпхмббссңччктпх"[:27], strict=True),
)
# Exact 27 jongseong jamo: ᆨᆩᆪᆫᆬᆭᆮᆯᆰᆱᆲᆳᆴᆵᆶᆷᆸᆹᆺᆻᆼᆽᆾᆿᇀᇁᇂ
_JONGSEONG_DONORS = dict(
    zip(JONGSEONG, "гккннндркмрррпхмббссңччктпх", strict=True),
)

PHONOLOGY = Phonology(
    code="ko",
    index=16,
    phones={
        # aspirated stops and alveolo-palatal affricate
        "pʰ": "consonant labial stop aspirated",
        "tʰ": "consonant dental stop aspirated",
        "kʰ": "consonant velar stop aspirated",
        "tɕʰ": "consonant postalveolar palatal affricate sibilant soft aspirated",
        # tense (fortis) stops, fricative and alveolo-palatal affricate
        "p͈": "consonant labial stop tense",
        "t͈": "consonant dental stop tense",
        "k͈": "consonant velar stop tense",
        "s͈": "consonant dental fricative sibilant tense",
        "tɕ͈": "consonant postalveolar palatal affricate sibilant soft tense",
        # unreleased coda stops (받침 대표음 ㄱ ㄷ ㅂ)
        "p̚": "consonant labial stop unreleased",
        "t̚": "consonant dental stop unreleased",
        "k̚": "consonant velar stop unreleased",
        # open-mid back unrounded vowel (ㅓ) and Korean syllabic diphthongs
        "ʌ": "vowel voiced back",
        "ja": "vowel voiced low palatal",
        "je": "vowel voiced front palatal",
        "jʌ": "vowel voiced back palatal",
        "jo": "vowel voiced back rounded palatal",
        "ju": "vowel voiced high back rounded palatal",
        "wa": "vowel voiced low back rounded",
        "we": "vowel voiced front rounded",
        "wʌ": "vowel voiced back rounded",
        "wi": "vowel voiced high front rounded",
        "ɰi": "vowel voiced high front velar",
    },
    letters=LETTERS,
    vowel_letters=JUNGSEONG,
    new_features=("aspirated", "tense", "unreleased"),
    max_onset=1,
    aligner_labels={
        "pʰ": "pʰ",
        "tʰ": "tʰ",
        "kʰ": "kʰ",
        "tɕʰ": "tɕh",
        "p͈": "pː",
        "t͈": "tː",
        "k͈": "kː",
        "s͈": "s̪ː",
        "tɕ͈": "tʃː",
        "p̚": "p",
        "t̚": "t",
        "k̚": "k",
        "ʌ": "ʌ",
        "ja": "ja",
        "je": "ie",
        "jʌ": "ʌ",
        "jo": "o",
        "ju": "ju",
        "wa": "ua1",
        "we": "oe",
        "wʌ": "uo",
        "wi": "ui",
        "ɰi": "ɨu",
    },
    aligner_spare={
        "pʰ": ("Ph", "ph", "p"),
        "tʰ": ("Th", "th", "t"),
        "kʰ": ("Kh", "kh", "k"),
        "tɕʰ": ("CHh", "tʃʰ", "tɕ"),
        "p͈": ("BB", "p"),
        "t͈": ("DD", "t"),
        "k͈": ("GG", "k"),
        "s͈": ("SS", "s"),
        "tɕ͈": ("JJ", "tɕ"),
        "p̚": ("p",),
        "t̚": ("t",),
        "k̚": ("k",),
        "ʌ": ("EO", "ə"),
        "ja": ("iA", "a"),
        "je": ("iE", "e"),
        "jʌ": ("iEO", "ə"),
        "jo": ("iO", "o"),
        "ju": ("iU", "u"),
        "wa": ("oA", "a"),
        "we": ("oE", "e"),
        "wʌ": ("uEO", "o"),
        "wi": ("uI", "i"),
        "ɰi": ("euI", "i"),
    },
    # All donors belong to ru/kk (indices 0 and 1), so warm-starting from any checkpoint works.
    phone_donors={
        "pʰ": ("p", "x"),
        "tʰ": ("t", "x"),
        "kʰ": ("k", "x"),
        "tɕʰ": ("tɕ", "x"),
        "p͈": ("p",),
        "t͈": ("t",),
        "k͈": ("k",),
        "s͈": ("s",),
        "tɕ͈": ("tɕ",),
        "p̚": ("p",),
        "t̚": ("t",),
        "k̚": ("k",),
        "ʌ": ("o", "ɐ"),
        "ja": ("j", "a"),
        "je": ("j", "e"),
        "jʌ": ("j", "o", "ɐ"),
        "jo": ("j", "o"),
        "ju": ("j", "u"),
        "wa": ("w", "a"),
        "we": ("w", "e"),
        "wʌ": ("w", "o", "ɐ"),
        "wi": ("w", "i"),
        "ɰi": ("ɨ", "i"),
    },
    letter_donors={**_CHOSEONG_DONORS, **_JUNGSEONG_DONORS, **_JONGSEONG_DONORS},
)
