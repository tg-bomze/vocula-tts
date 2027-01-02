# Languages

Everything specific to a language lives in its directory `vocula/lang/<code>/`: numbers and abbreviations, pronunciation, stress, questions. The shared frontend discovers these directories itself and builds the inventory of phonemes, letters and features from them.

## What is ready

| Code | Language | Script | Where the stress comes from |
|---|---|---|---|
| `ru` | Russian | Cyrillic | dictionary, homographs by context, otherwise the model decides |
| `kk` | Kazakh | Cyrillic, Latin is transliterated | dictionary and rules |
| `ky` | Kyrgyz | Cyrillic | last syllable |
| `uk` | Ukrainian | Cyrillic | your dictionary, otherwise the penultimate syllable |
| `be` | Belarusian | Cyrillic | dictionary, otherwise the penultimate syllable |
| `uz` | Uzbek | Latin, Cyrillic is transliterated | last syllable |
| `tr` | Turkish | Latin | last syllable and a list of exceptions |
| `es` | Spanish | Latin | spelling rules |
| `it` | Italian | Latin | your dictionary, accent marks, otherwise the penultimate syllable |
| `pl` | Polish | Latin | penultimate syllable and exceptions |
| `en` | English (American) | Latin | dictionary, then rules |
| `de` | German | Latin | dictionary, then rules |
| `nl` | Dutch | Latin | dictionary, then rules |
| `fr` | French | Latin | end of the word, obligatory liaison |
| `pt` | Portuguese (Brazil) | Latin | dictionary, then spelling rules |
| `ptpt` | Portuguese (Portugal) | Latin | dictionary, then spelling rules |
| `ko` | Korean | Hangul | rules (Standard Korean Pronunciation; `+` marks emphasis) |

Every language reads numbers, dates, times, money, units, common abbreviations and links as words. Russian and Kazakh cover the most cases; in the others the rules are simpler, so write rare abbreviations and unusual formats out in the text. A `+` before a vowel in the text always wins over the dictionary and the rules.

## Languages of a model

`model.languages` is the beginning of the inventory, in this order: `ru, kk, ky, uk, be, uz, tr, es, it, pl, en, de, nl, fr, pt, ptpt, ko`. For a Turkish model that is `[ru, kk, ky, uk, be, uz, tr]`. The languages you have no recordings for only add a few rows to the vocabulary tables. This order is what lets new languages be appended without changing older models: their tables stay a prefix of the new ones.

`model.language` is the language of texts that do not name one. Set it to a code for a model of one language. With the default, `auto`, the frontend detects the language itself:

- Russian, Kazakh and a mix of the two are told apart word by word;
- text with Hangul letters (and no Cyrillic) goes to Korean if it is in the model;
- text written only in Latin letters goes to the Latin-script language of the model; with several of them, to the one whose own letter occurs in the text (ß, ñ), otherwise to the first in the order;
- everything else is read as Russian.

So a model of several languages needs the language named: `tts.speak(text, language="es")`, `vocula-speak --language es`, the `language` field of a service request, the `lang` column of a dataset.

## Pronunciation dictionaries

Dictionaries are downloaded on first use into `VOCULA_DATA_DIR` (`~/.cache/vocula` by default) and checked by hash:

```bash
vocula-download            # all languages, about 35 MB
vocula-download en de      # only these
vocula-download --list     # what, from where and to where
```

For a machine without network, run `vocula-download --dir DIR` elsewhere, copy the directory and set `VOCULA_DATA_DIR=DIR` and `VOCULA_OFFLINE=1`. `VOCULA_AUTO_DICTIONARIES=0` turns the pronunciation dictionaries off. Sources and licenses are in [NOTICE](../NOTICE).

Your own dictionary replaces the downloaded one. All commands and the service read it from the environment:

```bash
export VOCULA_DICTIONARIES="uk=dictionaries/stress.txt,it=dictionaries/ita.tsv"
```

Ukrainian and Italian have no dictionary to download, so give one before training. A Ukrainian one is [`stress.txt`](https://github.com/lang-uk/ukrainian-word-stress-dictionary) by lang-uk; an Italian one can be built from Wiktionary with [WikiPron](https://github.com/CUNY-CL/wikipron): `wikipron ita --no-syllable-boundaries > ita.tsv`.

The format is detected line by line, the file may be gzip-compressed:

- English: CMUdict, `word  W ER1 D`;
- German, Dutch, French, Portuguese: `word<TAB>phonemes`, either phonemes of the inventory separated by spaces with `ˈ` before the stressed vowel, or IPA as in WikiPron and ipa-dict;
- Ukrainian, Belarusian, Italian: a word with an accent mark (`молоко́`), `word<TAB>wo+rd` or `word<TAB>IPA`. A word listed with different stresses is a homograph: without a model it gets the default stress, a [homograph model](homographs.md) chooses by the sentence.

Use the same dictionaries for data preparation, training and synthesis: the model learns the phonemes they produced.

## Names and rare words

The package has no list of brands, companies or people. A word in another script is read by general rules, which is fine for many names and wrong for some. Give the right reading yourself:

```python
tts = Vocula.load("owner/name", userdict={"acme": "+акме", "acme labs": "+акме л+эбс"})
```

or in a file with a pair per line, `acme=+акме`, for `vocula-speak --lexicon names.txt` and for the service (`LEXICON=names.txt`). The key is the written form in any letter case, one word or several; the reading is ordinary letters with `+`, or phonemes in braces: `acme={ˈa k m e}`. The dictionary works at synthesis. In the texts of a training dataset write such a name the way it is pronounced.

## Adding a language

Create `vocula/lang/<code>/` with three modules. [`vocula/lang/ky`](../vocula/lang/ky) is a small complete example.

`phonology.py` is what the language adds to the inventory:

```python
from ..base import Phonology

PHONOLOGY = Phonology(
    code="az",
    index=17,  # the next free number: languages are only appended
    phones={"ɟ": "consonant voiced palatal stop"},  # new phonemes and their features
    letters="ə",  # new letters
    vowel_letters="ə",
    phone_donors={"ɟ": ("ɡ",)},  # what a new row starts from in fine-tuning
    letter_donors={"ə": "ә"},
)
```

Phonemes and letters that earlier languages already have are simply used, not listed again. The feature names are in `vocula/frontend/features.py`.

`language.py` is how the language reads text:

```python
from ..base import Language
from .samples import SAMPLES

LANGUAGE = Language(
    code="az",
    name="Azerbaijani",
    prepare=prepare,
    words=words,
    script="Latn",
    own_letters="ə",
    abbreviations=("prof",),
    wh_words=frozenset({"nə", "kim", "harada"}),
    samples=SAMPLES,
)
```

- `prepare(text, stressed, normalize) -> str` cleans the text and spells out numbers and abbreviations;
- `words(parts, stressed) -> list[WordReading]` gives each word its phonemes and stress;
- `script` and `own_letters` help detection, `abbreviations` do not end a sentence, `wh_words` give a question its intonation;
- `before_number` ("No", only before a digit), `scales` ("Mio", only after a digit) and `after_number` ("Mai" in "3. Mai") also keep a sentence whole, and `openers` ("The", "It") start a new one after a single letter: "vitamin C. It is good". Write them exactly as they appear in the text, without the period.

`samples.py` holds about seven sentences in the language, `SAMPLES = ("Bəli.", "Salam!", …)`. The service warms up on them, speed measurements and the bench speak them, and the export is checked and calibrated on them, unless you pass your own texts. The first is one word, the last is a long sentence of about 150 characters, the one before it is an ordinary sentence without digits; put a question and a sentence with numbers between them.

Building blocks are in `vocula/lang/common/`: text cleanup, spelling out numbers, dates and signs (`written.py`), grapheme rules, voicing assimilation, dictionaries. All fields are described in `vocula/lang/base.py`. Check the result with `python -m vocula.frontend --language az "..."`.

The model then lists it last: `model.languages=[ru, kk, …, ko, az]`.

## Homographs

Words whose reading depends on the sentence can be read by a small separate model. It is off by default and switched on per language, `homographs="ru"`. Russian has a ready one, for other languages you can train your own: [homographs.md](homographs.md).
