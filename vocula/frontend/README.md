# Text frontend

From text to `Utterance`, the input of the model. The languages themselves are in [lang](../lang/README.md), the frontend knows nothing about a particular one except the core (Russian).

## `encode.py`

`encode()`: text → `Utterance`.

On top of the Russian phonetic core (`vocula.lang.ru`) this module builds:

- per-word stress hypotheses (SMP) — `var_ids`/`var_stress`, labels and their source;
- the letter stream for the accentor (`chars`, `cand_char`, `cand_yo`);
- syllables, phoneme position in the word, source punctuation left/right, sentence type;
- filler tokens, the user dictionary and inline phonemes (`phones`).

Unmarked text is normalized by `vocula.lang.ru.normalizer`; stress-marked text (`stressed=True`) is only cleaned (`ru.text.clean`), so token parity does not depend on the normalizer.

The reference hypothesis comes from the same core functions (`phonetics.split_units`, `group_units`, `group_phones`, `phrase.tokenize`), so `encode(t, stressed=True).ids` equals `ru.phonemize_marked(t).ids` for stress-marked `t`, and for any result equals `ru.phonemize_marked(stressed_text(u)).ids`. Stress-marked text is read like the dataset markup: a word without "+" and without «ё» is unstressed, even a monosyllable («Я», «нам», «так» in the dataset's `text_stressed`) — its vowel is reduced and it cliticizes to a neighbour. This is deliberate: recordings are aligned to these tokens.

A word without a host (clitics only, no vowels, a filler) has no choice: `label=0`, `given=1`, `label_source=SRC_NONE`; `n_cand` is 1 if it has vowels, otherwise 0.

Other languages and the mix: each word's language is decided by `language.segment` (the input has no language tag; a registry language can be set explicitly); pieces are normalized and cleaned by their own language (`frontend.languages`: Russian is the core, Kazakh `lang.kk.language` is rule-based). Text with no Kazakh evidence is one Russian piece and takes the old path bit for bit (token parity). A word of a rule-based language is read by its `words` (hyphenated parts are separate phonetic words, particles do not cliticize); it has one hypothesis and a reliable label (`given=1`, `SRC_MARK` or `SRC_RULE`): the accentor and SMP hypotheses are for Russian words only. A Kazakh suffix glued to a Russian stem (`интернетте`) or a Latin word (`Bluetooth-қа`) is appended as phonemes to the stem's phonetic word in all its hypotheses (the suffix loses its stress if the stem has one). `Utterance.lang` is each token's language (registry id).

## `language.py`

Language of each piece of text — a generic choice not tied to any particular language.

The input carries no language tag. `segment(text, language)`:

- language set explicitly (`language="code"`): a language with a segmenter (`Language.segment`) parses with `forced=True` (core pieces may occur inside, e.g. Latin names); for the core and a language without a segmenter the whole text is in it;
- `"auto"`: a registered language's segmenter splits a mix of that language and the core by words; with no segmenter the whole text is in the core language. There is one segmenter now (Kazakh, `vocula.lang.kk.mix`); if there are several, the first by id is used. With the model's language set (`languages`, `model.languages`) only its languages are candidates, and text the segmenter leaves wholly in the core without Cyrillic goes by script (`Language.script`): Hangul text goes to the Hangul language (`ko`), and Latin-only text goes to the set's Latin-script language — the one whose own letters (`own_letters`) occur in the text if that singles one out, otherwise the first by id. Without a matching language in the set the text stays in the core (it reads Latin itself). `languages=None` — all registered languages, no script rule (data and the golden reference of ru+kk models do not depend on it).

`split_sentences` splits text into sentences: the core rule (no break after abbreviations and initials) plus the abbreviations of every registered language (`Language.abbreviations`; `before_number` — only if a digit follows: "No. 5"; `scales` — only after a digit: "5 Mio. Euro") and capitalized words that continue the phrase after an ordinal (`after_number`: "3. Mai", "II. Weltkrieg"). A word that opens a sentence (`openers`) ends it after a single letter, "U.S.", "p.m." or a scale: "It has vitamin C. It is good". A sentence may start with a capital letter of any inventory language.

## `languages.py`

Registry of frontend languages (`vocula.lang.base.Language`).

A language is a package `vocula/lang/<code>/` with `language.py` (`LANGUAGE`); the registry discovers such packages itself (`_builtin`), nothing needs editing here. Two kinds:

- **core** (`core=True`) — Russian (`vocula.lang.ru.language`). Its words get several stress hypotheses (SMP), the accentor and the homograph dictionary; this is the `encode` path of the Russian core. There is exactly one core;
- **rule-based language** — all others (Kazakh `vocula.lang.kk.language`). A word has one pronunciation hypothesis with a reliable label (`given=1`): stress comes either from "+" in the text or from the language's rule. The scheme suits languages with phonemic spelling (Turkish, Uzbek, Spanish, Polish…). A language needs `prepare` and `words` (see `Language`).

A language id is its phonology `index` (`vocula.symbols.LANGUAGE_IDS`); a language without its own phonology (its phonemes are already in the inventory) gets the next free id. The language of each word in mixed text is decided by `frontend.language.segment` via the language's segmenter (`Language.segment`); a language without a segmenter is chosen explicitly: `encode(text, language="code")`.

Pronunciation dictionaries (`Language.dictionary`): a language with a dictionary in the data repository (`Language.dictionary_asset`) downloads and loads it the first time its text is encoded (`ensure_dictionary`; `VOCULA_AUTO_DICTIONARIES=0` turns this off). Another file is given in the `VOCULA_DICTIONARIES` environment variable, read on first registry access — comma-separated `code=path` (`en=/data/cmudict.dict,uk=/data/stress.txt`) — or explicitly: `use_dictionary(code, path)`; a language with such a dictionary skips the automatic one.

A separate package plugs in through an entry point in the `vocula.languages` group (the value is a `Language` object; `load_plugins` reads them once on first registry access). Its phonemes must already be in the `vocula.symbols.SYMBOLS` inventory: only a package in `vocula/lang` with its own phonology adds new phonemes. How to add a language: docs/languages.md.

## `userdict.py`

User pronunciations: an exceptions dictionary and inline readings in text.

Both mechanisms run before normalization and G2P:

- exceptions dictionary — a file of `слово=чт+ение` or TSV `word<TAB>reading[<TAB>lang]` (one entry per line, `#` starts a comment; the language column is ignored). On the left is a word or multi-word phrase as written (any script, case-insensitive), on the right how to read it: ordinary letters with "+" before the stressed vowel (`замок=зам+ок`, `router=р+оутер`, `Night City=н+айт с+ити`) or phonemes in braces (`гиф={ɡ ˈi f}`, see `phones`; a phrase's words are joined with a hyphen: `Night-City{n ˈa j t}` is one word with phonemes). Phrases are matched before words, longest first;
- inline reading in braces: `открой {зам+ок}` — the content is taken as is and not replaced by the dictionary; `замок{зам+ок}` — the reading replaces the word before the braces; `слово{f o n ˈe m}` and bare `{…}` of phonemes only are a given pronunciation (`phones`): the dictionary leaves such braces alone and `encode` parses them.

The dictionary applies only to unmarked text (`encode(..., stressed=False)`): stress-marked dataset text must be encoded exactly as marked. Pass it to `encode` via `userdict=` (per call, no shared state — for a service with several clients) or install it process-wide with `install`.

## `phones.py`

Inline phonemes in text: `слово{f o n ˈe m}` or bare `{f o n ˈe m}`.

- phonemes are inventory symbols (`vocula.symbols.PHONE_SET`, Kazakh included) separated by spaces; Latin `g` is read as IPA `ɡ`;
- `ˈ` before a vowel marks stress; before a consonant it is an error;
- `слово{…}` — a word with a given pronunciation: phonemes, or a reading in ordinary letters of any script (`замок{зам+ок}`, see `userdict`). Content that looks like phonemes but has an unknown one — it carries the `ˈ` mark, or most of its space-separated items are phonemes — is a `ValueError`;
- bare `{…}` count as phonemes only if every item is a valid phoneme; otherwise it is a reading.

Applies only to unmarked text (`encode(..., stressed=False)`): stress-marked dataset text is encoded exactly as marked. `stressed_text` cannot put phonemes back into text, so the token check, the third-party `marked` mode and `eval/stress` do not apply to such phrases.

## `features.py`

Articulatory features of symbols.

A phoneme embedding in the model = its ID embedding + a linear projection of these features: rare phonemes share knowledge with frequent ones, and a new language's phonemes get a meaningful initial value.

Columns are the shared `BASE_FEATURES` (`N_BASE_ART`) plus those appended by languages (`Phonology.new_features`, in language order). To stay compact, vowels have no separate "mid height" and "central" columns: these are "neither high nor low" and "neither front nor back". Column order is part of the checkpoint contract (`ART_FEATURES`); append only. Phoneme and filler features come from language phonologies (`vocula/lang/<code>/phonology.py`); specials and punctuation carry pauses (`pause`); `<pad>` and `<unk>` rows are zero.

## `syllables.py`

Syllabification of a phonetic word.

Rules: the syllable nucleus is a vowel; consonants between vowels go to the next syllable, except a sonorant before an obstruent and the palatal glide («й») before a consonant — those stay on the left (кар-та, май-ка, but се-стра, во-гзал). A word without vowels is one syllable with the nucleus on its most sonorous consonant. A syllable never crosses a phonetic word boundary.

A language may have its own cluster rule (`Phonology.max_onset`): e.g. the Kazakh syllable is (C)V(C)(C), with at most one consonant in the onset, so only the last consonant of an intervocalic cluster moves right (ас-пан, айт-ты, құр-быс).

Sonority is derived from the phonemes' articulatory features (language phonologies): vowels, glides, liquids, nasals, fricatives, stops.

## `focus.py`

The word a question asks about, or its question word, for question intonation (`model.question_focus`, `model.question_word`).

## `samples.py`

`samples(language, languages)`: the built-in sentences of a model's languages (`Language.samples`) for everything that needs some text when the user gave none — server warm-up, the text process pool, speed measurements, the export check, int8 calibration, the bench. With `"auto"` these are the core language and those with a segmenter, otherwise the one language. A language without samples is a `ValueError`.

## `fingerprint.py`

Frontend version fingerprints.

A model is meaningless without its own frontend: a different symbol set or different stress placement silently feeds it foreign tokens. But a change that leaves the tokens of stress-marked text intact (normalizer, dictionaries for text without "+") must not make checkpoints unloadable. Hence two fingerprints.

- `fingerprint()` — the **token contract**, checked strictly. It is a sha256 of two parts:

  - `contract()` — what defines index meaning: `vocula.symbols` constants (inventory, language phonologies, accentor letters, punctuation classes, sentence types), the articulatory feature table `frontend.features` and the `SRC_*` codes of `vocula.types`;
  - `probe()` — behaviour: all integer fields of `encode(stressed=True)` on the stress-marked phrases of the model's languages (`Language.probe`, now for Russian and Kazakh: `PROBE` in `lang/<code>/samples.py`; clitics, «ё», hyphens, fillers, punctuation, G2P exceptions, Kazakh and the mix) in `dict`/`none` modes and with `fold_yo`. It catches G2P and hypothesis drift on the path used for data preparation.

- `fingerprint_full()` — a hash of the frontend files (`vocula/symbols.py`, `frontend/*.py`, top-level `lang/*.py` modules and language packs `lang/<code>/**` without their `README.md` and `samples.py`). A mismatch is only a warning: reading of text without "+" may have changed.

Both fingerprints are computed for a **language set** — the first inventory languages known to the model or dataset (`ModelConfig.languages`): model tables are a prefix of the shared tables, so languages appended later do not change the fingerprints of earlier models.

Metadata get `stamp(languages)`: `{"frontend": …, "frontend_full": …, "languages": […]}`; it is verified by `check(meta, where)` (languages from `meta`; old metadata without them use the first `LEGACY_LANGUAGES`) or `same(saved, languages)`. Old metadata without `frontend_full` are checked by `frontend`, as before.

When only the way the contract is recorded changes, not the token meaning (e.g. the inventory began to be built from language phonologies), the previous fingerprint goes into `COMPATIBLE`: it counts as equal to the current one until the current one changes again.

## `download.py`

`vocula-download`: fetch language data in advance (dictionaries and models are not shipped in the package and are otherwise downloaded on first use, `vocula.lang.common.assets`).

```bash
vocula-download              # data of every language that has any
vocula-download ru --dir /opt/vocula-data
vocula-download --list # what would be downloaded, from where, and where it goes
```

Run it on a machine with network access; for an offline machine copy the directory over and point `VOCULA_DATA_DIR` at it (`VOCULA_OFFLINE=1` forbids any download).

## `__main__.py`

Frontend debug dump: `python -m vocula.frontend "text" [--stressed]`.

The language of each word is detected; `--language CODE` forces it.

`--text-only` prints only the normalized, "+"-stress-marked text (`normalize_text`). With `--input` it reads a file — text lines or JSONL with a `text` field — and writes JSONL `{"text": …, "text_stressed": …}`. `--lexicon` — user dictionary (`word=reading` or TSV); `--homographs` — read homographs with a model (`vocula.homograph.choice`).
