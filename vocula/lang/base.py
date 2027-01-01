"""Language description: phonology, frontend language, shared tokens."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

# --- shared tokens: specials and punctuation (belong to no language) -------------------------

PAD, BOS, EOS, SP, UNK = "<pad>", "<bos>", "<eos>", "<sp>", "<unk>"
SPECIALS: tuple[str, ...] = (PAD, BOS, EOS, SP, UNK)
PUNCTUATION: tuple[str, ...] = tuple(",.?!;:\"'()") + ("—", "…")


@dataclass(frozen=True)
class Phonology:
    """A language's contribution to the model inventory (a checkpoint contract: change only
    together with vocabulary growth, ``vocula.train.grow``).

    * ``index`` — the language's slot: its tokens, letters and features come after languages
      with a smaller ``index``, so earlier ids never shift; it is also the language id in
      ``Utterance.lang``. Language indices are 0, 1, 2… with no gaps;
    * ``phones`` — phoneme → space-separated articulatory features (columns of
      ``frontend.features``); the order is the token order. A vowel is a phoneme with the
      ``vowel`` feature. Phonemes already defined by an earlier language are not repeated;
    * ``fillers`` — the language's hesitation tokens (``<эм>``) with features (``pause`` and a
      rough sound);
    * ``letters`` / ``vowel_letters`` — letters the language adds (they join the accentor
      letters) and the vowels among them;
    * ``new_features`` — feature columns that did not exist yet (appended to the table);
    * ``max_onset`` — how many consonants of an intervocalic cluster go to the next syllable
      (``None`` — the generic sonority rule);
    * ``aligner_labels`` / ``aligner_spare`` / ``filler_phones`` — CTC aligner labels for the
      language's phonemes: primary, spare, filler phonemes;
    * ``phone_donors`` / ``letter_donors`` — how new rows are initialized when checkpoint
      vocabularies grow (``vocula.train.grow``): a phoneme is the mean of donor phonemes of
      earlier languages, a letter copies the donor letter's row. Without a donor a phoneme
      starts from the nearest one by features.
    """

    code: str
    index: int
    phones: Mapping[str, str]
    letters: str = ""
    vowel_letters: str = ""
    fillers: Mapping[str, str] = field(default_factory=dict)
    new_features: tuple[str, ...] = ()
    max_onset: int | None = None
    aligner_labels: Mapping[str, str] = field(default_factory=dict)
    aligner_spare: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    filler_phones: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    phone_donors: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    letter_donors: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.index < 0:
            raise ValueError(f"{self.code}: index >= 0")
        bad = [char for char in self.vowel_letters if char not in self.letters]
        if bad:
            raise ValueError(f"{self.code}: vowel letters {bad} are not among letters")

    @property
    def vowels(self) -> tuple[str, ...]:
        return tuple(phone for phone, spec in self.phones.items() if "vowel" in spec.split())

    @property
    def consonants(self) -> tuple[str, ...]:
        return tuple(phone for phone, spec in self.phones.items() if "vowel" not in spec.split())


@dataclass(frozen=True)
class WordReading:
    """Reading of one word of a rule-based language.

    ``reading`` — spelling with "+" before the stressed vowel (no "+" — unstressed);
    ``source`` — stress source (``vocula.types.SRC_MARK``, ``SRC_RULE``, ``SRC_NONE``);
    ``phones`` — phonemes with stress level (0/1); empty — the word is silent.
    """

    reading: str
    source: int
    phones: tuple[tuple[str, int], ...]


@dataclass(frozen=True)
class Span:
    """A piece of text in one language; ``glue`` — attached to the previous piece without a
    space (e.g. a suffix appended to a word of another language)."""

    text: str
    language: str
    glue: bool = False


Prepare = Callable[[str, bool, bool], str]
Words = Callable[[Sequence[str], bool], list[WordReading]]
Segment = Callable[[str, bool], list[Span]]
QuestionFocus = Callable[[Sequence[tuple[str, bool]]], int]
StressReadings = Callable[[str], list[tuple[int, int, tuple[str, ...]]]]


@dataclass(frozen=True)
class Asset:
    """A language data file that is not shipped in the package and is downloaded on first use
    (``vocula.lang.common.assets``): a dictionary or a model taken from its original source.

    ``name`` — path in the data directory (``"ru/accent.onnx"``); ``url`` — where to download it
    (a pinned revision); ``sha256`` and ``size`` — the expected content; ``source`` — a short
    description of origin and license for messages and the documentation."""

    name: str
    url: str
    sha256: str
    size: int
    source: str


@dataclass(frozen=True)
class Language:
    """A frontend language: how it reads text.

    * ``core`` — the core language (Russian): its words get several stress hypotheses (SMP) and
      the accentor; ``encode`` reads it on its own path. There is exactly one core;
    * a rule-based language is any other: ``prepare(text, stressed, normalize)`` normalizes and
      cleans a piece of text (stress-marked text and ``normalize=False`` get cleanup only),
      ``words(parts, stressed)`` reads the words of one phrase in order (one ``WordReading``
      per word);
    * ``own_phones`` / ``own_letters`` — distinctive phonemes and letters (they assign a word
      ``word{phonemes}`` to the language);
    * ``wh_words`` — question words; ``wh_conjunctions`` — question words that act as
      conjunctions right after a comma («Ты знаешь, что он пришёл?» is a yes/no question);
    * ``wh_stems`` — question words of agglutinative languages: pairs (stem, its suffixes), per
      stem so vowel harmony holds; a word is a question word if it is a stem followed by up to
      ``WH_MAX_SUFFIXES`` of them (Uzbek «qayer|da|siz», Turkish «nere|li|siniz»); ``is_wh``;
    * ``segment(text, forced)`` — the segmenter: splits text mixing this language with the core
      into per-language pieces (``Span``); ``forced=True`` — the language is set explicitly and
      the whole text is in it (it may contain core pieces, e.g. Latin names). Without a
      segmenter the language is not detected in a mix and must be set explicitly;
    * ``dictionary(path)`` — load the language's pronunciation (or stress) dictionary from a
      file; returns the number of words. The registry calls it for files listed in the
      ``VOCULA_DICTIONARIES`` environment variable (``frontend.languages.use_dictionary``) and
      for ``dictionary_asset``;
    * ``script`` — the writing system, an ISO 15924 code (``"Latn"``, ``"Cyrl"``). With
      ``language="auto"`` and the model's language set, text written only in Latin goes to the
      model's Latin-script language (``frontend.language.segment``); ``""`` — never chosen so;
    * ``abbreviations`` — lowercase abbreviations without the final period («dr», «z.b»), after
      which a period does not end a sentence (``frontend.language.split_sentences``);
    * ``before_number`` — abbreviations without the final period, exactly as written («No», «Kap»),
      after which a period does not end a sentence if a digit follows;
    * ``scales`` — abbreviated scales, exactly as written, that continue the phrase after a number
      («5 Mio. Euro»);
    * ``openers`` — capitalized words that open a sentence: after a scale, «p.m.» or a single
      letter with a period they mean a new sentence («vitamin C. It is good»); ``opening``;
    * ``after_number`` — capitalized words that continue the sentence after a number with a
      period (German «3. Mai»);
    * ``assets`` — data files downloaded on first use (``Asset``); ``vocula-download <code>``
      fetches them in advance;
    * ``dictionary_asset`` — the language's dictionary in the data repository: the registry
      downloads and loads it (``dictionary``) the first time text in the language is encoded
      (``frontend.languages.ensure_dictionary``);
    * ``optional_assets`` — files that only improve quality (a homograph model): the
      language downloads them itself on first use and works without them; ``vocula-download``
      fetches them too;
    * ``stress_readings(text)`` — ``(start, end, readings)`` of the words whose stress the
      language's dictionary knows, readings with "+": one for a known word, several for a
      homograph. It is the data of a homograph model (``vocula.homograph``): homographs are what
      the model learns to choose, known words teach it the language's stress;
    * ``homograph_models`` — published homograph models of the language: name → files, the
      default first; the files of a model are in one directory of the data repository. A model
      is used only when asked for (``vocula.homograph.choice``);
    * ``homograph_teacher(device)`` — a model that already reads homographs in context, or
      ``None`` when it is unavailable: an object with ``probabilities(text, homographs)`` →
      ``{(start, end): [p, ...]}`` (one probability per reading, in order) and optionally
      ``probabilities_many([(text, homographs), ...])`` for batches. ``vocula-homograph label``
      labels a corpus with it; without a teacher the labels come from stress-marked text;
    * ``question_focus(words)`` — index of the word a question asks about (its tone rises,
      ``model.question_focus``), -1 — none; ``words`` — phonetic words of the sentence, each
      with a flag "right after a comma";
    * ``samples`` — sample sentences: speed measurements, server warm-up, export checks and int8
      calibration speak them when no texts are given (``frontend.samples``). The first is one
      word, the last a long sentence (about 150 characters), the one before it an ordinary
      sentence without digits; between them a greeting, a question, a sentence with numbers. If
      the language has homograph models, include a homograph: warm-up then loads the model;
    * ``probe`` — stress-marked phrases whose tokens are part of the frontend fingerprint
      (``frontend.fingerprint``): a change in how they are read makes checkpoints of the language
      incompatible. Frozen once a model is trained; a new language may leave it empty.
    """

    code: str
    name: str
    core: bool = False
    prepare: Prepare | None = None
    words: Words | None = None
    own_phones: tuple[str, ...] = ()
    own_letters: str = ""
    wh_words: frozenset[str] = field(default_factory=frozenset)
    wh_conjunctions: frozenset[str] = field(default_factory=frozenset)
    wh_stems: tuple[tuple[str, frozenset[str]], ...] = ()
    segment: Segment | None = None
    dictionary: Callable[[str], int] | None = None
    script: str = ""
    abbreviations: tuple[str, ...] = ()
    before_number: tuple[str, ...] = ()
    scales: tuple[str, ...] = ()
    openers: tuple[str, ...] = ()
    after_number: tuple[str, ...] = ()
    assets: tuple[Asset, ...] = ()
    dictionary_asset: Asset | None = None
    optional_assets: tuple[Asset, ...] = ()
    stress_readings: StressReadings | None = None
    homograph_models: Mapping[str, tuple[Asset, ...]] = field(default_factory=dict, hash=False)
    homograph_teacher: Callable[[str], Any] | None = None
    question_focus: QuestionFocus | None = None
    samples: tuple[str, ...] = ()
    probe: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.code or not self.code.isascii() or not self.code.replace("-", "").isalnum():
            raise ValueError(f"language code {self.code!r}: Latin letters, digits and hyphen only")
        if not self.core and (self.prepare is None or self.words is None):
            raise ValueError(f"{self.code}: a rule-based language needs prepare and words")

    def is_wh(self, word: str) -> bool:
        """Is ``word`` (lowercase, no stress marks) a question word: listed in ``wh_words`` or a
        ``wh_stems`` stem plus at most ``WH_MAX_SUFFIXES`` of that stem's suffixes."""
        if word in self.wh_words:
            return True
        return any(
            word.startswith(stem) and _suffix_chain(word[len(stem) :], suffixes)
            for stem, suffixes in self.wh_stems
        )


# Words of ``Language.openers`` that are also surnames, parts of them or letters: after an initial
# they do not open a sentence (S. Das, K. He, A. De Vries).
_NAMES: frozenset[str] = frozenset(
    (
        *("I", "He", "She", "You", "So", "My", "But"),
        *("Der", "Die", "Das", "Den", "Ein", "Er", "Sie", "Ihr", "Im", "Am", "Was", "Wie", "Man"),
        *("Dies", "Dann", "Bei", "Le", "La", "Les", "Mais", "El", "Los", "Las", "Este", "No"),
        *("Lui", "Lei", "Loro", "Mas", "De", "Een", "Als", "Nu", "Ona", "Oni", "Ale", "W"),
        *("Na", "To"),
    )
)


def opening(words: Iterable[str], after_letter: bool) -> str:
    """Regular expression source: one of ``words`` (``Language.openers``) opens a sentence here;
    ``after_letter`` — after a single letter, which may be an initial."""
    kept = sorted({word for word in words if not (after_letter and word in _NAMES)})
    if not kept:
        return r"(?!)"
    surname = r"(?!In\s+(?:['’]t|de[nr]?|het)\b)" if after_letter else ""  # S. In 't Veld
    return rf"{surname}(?:{'|'.join(map(re.escape, kept))})(?![\w.-])"


WH_MAX_SUFFIXES = 3  # case + plural/possessive + personal ending; more is likely another word


def _suffix_chain(rest: str, suffixes: frozenset[str], depth: int = 0) -> bool:
    """Can ``rest`` be split into at most ``WH_MAX_SUFFIXES - depth`` suffixes (empty: yes)."""
    if not rest:
        return True
    if depth >= WH_MAX_SUFFIXES:
        return False
    return any(
        rest.startswith(suffix) and _suffix_chain(rest[len(suffix) :], suffixes, depth + 1)
        for suffix in suffixes
    )
