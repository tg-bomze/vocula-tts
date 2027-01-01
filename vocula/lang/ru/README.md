# Russian

The core language: its words have several stress hypotheses, an accentor and context rules, so `frontend/encode.py` reads them along its own path.

## `language.py`

Russian as a frontend language (`vocula.lang.base.Language`): the core language.

Russian words have several stress hypotheses (SMP) and an accentor, so `encode` reads them along its own path (`vocula.lang.ru`: phonetics, hypotheses, homograph context). This module only describes the language for the registry: question words for the phrase type.

## `text.py`

Cleaning of already normalized Russian text before phonetics.

Three steps: `unify` brings Unicode to one form (quotes, dashes, spaces, the U+0301 stress accent → "+" before the vowel, Latin diacritics); `unspoken` finds words that need the normalizer (digits, Latin, signs); `tidy` keeps only letters, "+", word-internal hyphens and inventory punctuation. `clean` combines them and raises `NotNormalized` on anything unpronounceable.

## `lexicon.py`

Russian stress dictionary and function words that never take stress.

Reading notation: "+" precedes the stressed vowel; «ё» is stressed by itself and needs no "+". The dictionary key is the word in lower case without "+" and with «ё» folded to «е» (`fold`).

The dictionary itself is `stress.txt.gz`, downloaded on first use (`assets.STRESS_DICTIONARY`; source and license in `NOTICE`): one line per word, readings separated by spaces, the frequent one first. On load, the frequent reading is put first for some homographs (`PREFERRED`), and patronymics in `PATRONYMICS` keep only the standard reading. Words missing from it that the stress model reads wrong come from a second file (`stress_extra`). Compound words that the files or the model stress wrong are corrected here (`CORRECTIONS`).

## `accent.py`

External accentor: places "+" in normalized Russian text.

Stress sources in decreasing order of trust:

1. "+" in the word itself — the word is left alone;
2. a homograph choice passed in from outside (`accentuate_with`);
3. the dictionary (`lexicon.stress_lexicon`): a hyphenated word is looked up whole first, otherwise each part separately;
4. stress without a dictionary: «ё» or a single vowel (`lexicon.implied`);
5. the character model `accent.onnx` (downloaded on first use, `assets.ACCENT_MODEL`; source and license in `NOTICE`) for words outside the dictionary.

Function words (`lexicon.CLITICS` and hyphenated parts from `ENCLITICS`/`PROCLITICS`) stay unstressed; "+" before «ё» is removed. Two rules work at the phrase level: «не был» → «н+е был» (`NE_STRESSED`) and «доставка на дом» → «доставка н+а дом» (`shift`).

## `context.py`

Russian stress from phrase context, for `encode` (the core path).

- `LiteStress` / `lite_stress()` — the external accentor of the `lite` mode: the dictionary with `hypotheses` fixes (`LEXICON_FIXES`, `STANDARD_ONLY`, `PREFERRED`). A word written with «е» that the dictionary also has with «ё» gets «е» or «ё» by `yo` (word frequencies and the «ё» model); the stress of a homograph is read from its sentence by the homograph model (`homograph_model`), without it by a context rule (`homograph_cues`), otherwise it is the first dictionary reading; an unknown word goes to `accent.onnx`;
- `context_cues` — a dictionary homograph whose context rule fired gets a reliable mark;
- `moved_stress` — «н+е был», «доставка н+а дом» (`shift`): the stress is on «не» or on the preposition, the word after it is unstressed.

## `hypotheses.py`

Stress hypotheses (SMP): host readings, candidate order, G2P for each hypothesis.

Pronunciation rules live in `vocula.lang.ru.phonetics` (`group_phones`), the dictionary and clitic lists in `vocula.lang.ru.lexicon`. This module only decides which readings of a word are possible and in what order.

A reading is a string: letters, "+" before the stressed vowel, «ё» as is (`зам+ок`, `всё`, `трёхэт+ажный`).

Two tables sit on top of the stress dictionary:

- `LEXICON_FIXES` — readings missing from the dictionary; they go first. The dictionary only has «лёвой» (from «Лёва»), so «на левой стороне» was read «лёвой» with `given=1`. Now «левой» is a dictionary homograph («л+евой» first) and the accentor chooses;
- `NAME_READINGS` — reading a capitalized word as a name: «Максим» → «макс+им» with `given=1` (the accentor does not see case). Sentence starts are not excluded: «максим» (genitive plural of «максима») is rare at the start of a phrase.

Both tables apply to text without "+": `NAME_READINGS` only in `dict` mode, `LEXICON_FIXES` in `lite` as well (the `context.lite_lexicon` dictionary).

Two more tables reorder the readings of dictionary homographs: `PREFERRED` puts the frequent reading first (г+орода, больш+ие…); `STANDARD_ONLY` keeps a single standard reading of orthoepic variants (ш+арфы, понял+а, звон+ит), so the word is no longer a homograph and gets a reliable mark. Context rules in `homograph_cues` pick a homograph reading from neighbouring words. All of this applies to text without "+" in the `dict` and `lite` modes (`lite` — synthesis by default, `context.lite_stress`). On stress-marked text the set and order of hypotheses do not change (token parity).

## `homograph_cues.py`

Context rules for frequent homographs: pure Python, applied before the accentor and dictionary.

The dictionary lists a homograph's most frequent reading first, but misses everyday cases (`сто+ит` "stands" vs `ст+оит` "costs", `орг+ан` in a cathedral, `зам+ок` on a door). A rule is a small, high-precision context pattern; a rule that fires overrides the dictionary order and the accentor:

- `dict` mode (the model path): the rule's reading is a reliable mark (`SRC_DICT`, like `NAME_READINGS`), not "first dictionary reading" (`SRC_DICT_FIRST`);
- `lite` mode (synthesis by default): the rule's reading replaces the first dictionary reading (`context.lite_stress`), unless a homograph model has read the word.

A rule looks only at its own sentence: the previous and next word, word stems within `WINDOW` words on either side, and endings of the next `SOON` words. Words are lower case, «ё» folded to «е». On the stress exam (40 phrases), errors over all words: `lite` 13 → 0, `full` 6 → 0.

## `homograph_model.py`

Russian homographs read from their sentence by neural models over onnxruntime.

- the small model — the stress of a homograph (`homographs="ru"`): Vocula's own character model (`vocula.homograph.SentenceModel`, int8, 5 MB) reads the homograph's sentence and scores the stressed letter of each reading. It was trained on sentences labeled by the large model below and by its successor, RUAccent 2.0 large. On the homograph test sets it is right in 98% and 97.5% of cases (the large model: 99% and 97%), at ~4 ms per sentence on one CPU thread and ~30 MB of memory.
- `HomographModel` — the large model (`homographs={"ru": "large"}`), also the teacher of the small one (`homograph_teacher`): a cross-encoder that scores a pair, the sentence with the homograph wrapped in `<w>…</w>` and one candidate reading with "+"; the reading with the highest probability of the "fits" class wins. It is RUAccent's turbo3.1 homograph model (MIT), unchanged. The sentence is turned into the text form the model was trained on (`model_text`): characters outside `_MODEL_CHAR` are dropped, words and punctuation runs are joined back with spaces, and the spaces before punctuation are removed. On 112 homograph sentences it picks 97% of readings, context rules 63%.
- `YoModel` — «е» or «ё» in a word of its list (`words`: «все»/«всё», «чем»/«чём»): a token classifier over the lower-case sentence, the probability of the `YO` label averaged over the pieces of the word. It is RUAccent's «ё» homograph model (MIT), unchanged; `ru.yo` decides when to ask it.

All are off by default: the `lite` accentor uses context rules, word frequencies and the first dictionary reading. The `homographs` setting (`vocula.homograph.choice`) switches Russian on: the chosen model reads the stress, and the «ё» model works together with it. `vocula-download ru` fetches the small models ahead of time.

## `yo.py`

«е» or «ё» in a Russian word written with «е» that the dictionary knows both ways: «все» and «всё», «чем» and «чём», «черт» and «чёрт», «слезы» and «слёзы».

Text is usually written without «ё», and the wrong choice is audible: «всё» read as «вс+е». The decision, for a word written with «е»:

1. how often the word is written with «ё» in prose that spells «ё» consistently (`assets.YO_COUNTS`, words met at least `MIN_COUNT` times): a clear majority (all but `CLEAR` of the cases) decides;
2. otherwise, for a word of the «ё» model's list (`homograph_model.YoModel`), the model reads the sentence: «ё» if its probability is above one half;
3. otherwise the frequency majority, and for a word without counts the first dictionary reading.

Measured on 4000 held-out cases from prose with consistent «ё»: 94% right with the model, 77% with frequencies alone, 58% with the first dictionary reading (the previous rule).

## `shift.py`

Stress that moves from a noun to its preposition: «доставка н+а дом», «пропал б+ез вести».

The shift belongs to a meaning, not to a pair of words: «вызвать врача н+а дом», but «дерево упало на д+ом». So a pair shifts by itself only if it has one meaning; the others need a word before the preposition that shows the meaning (`_AFTER`). Without such a word the noun keeps its stress: a missing shift sounds bookish at worst, a wrong one changes the sense.

The noun becomes unstressed and attaches to the preposition (`phonetics`: «н+а дом» is one phonetic word). A pair with "+" in the source is left as written.

## `focus.py`

The word a Russian yes/no question is about: it carries the rise of the tone.

«Мама звонила утром?» asks about «звонила», «Успеет ли она?» about «успеет»; the last word rises only when nothing before it is asked about («Ключи у тебя?»). The rule: the word before «ли», the word before «или», else the first predicate, else the last word. An adverb next to the predicate takes the rise from it: «Ты точно выключил утюг?», «Вы живёте далеко от центра?». Verbs are told from nouns by their other forms in the stress dictionary: «знал» has «знали», «журнал» has no «журнали».

## `numerals.py`

Russian numerals as words.

Cardinals in all cases and genders, with animacy in the accusative and collective forms for plural-only nouns; ordinals; decimal and common fractions; digit-by-digit reading; the first part of compound words («двух-», «пяти-», «сорока-»).

Design. A number is split into scales from the top down (from decillions, 10^33, through trillions, billions, millions and thousands down to a remainder below a thousand), and each scale into hundreds, tens and units (11–19 count as units). Words come from paradigms: a tuple of six case forms in `CASES` order. Agreement with a noun comes down to two decisions: which paradigm to take (gender, «две», collective «двое») and which case to take the form from (the animate accusative equals the genitive). An ordinal is the words before the last one plus the stem of the last word, to which an adjective ending is added; fraction denominators are built on the same stem («трет» → «третьих»).

The top scale is unbounded: a count of decillions from a thousand up is read as a whole number («тысяча дециллионов»), so any integer can be read as words.

## `pronunciation.py`

Orthographic layer of Russian pronunciation: how a word is read "by its letters".

Before letters turn into sounds (`phonetics`), the word is rewritten so that the letter rules yield the right pronunciation. Rewriting never changes the number of vowel letters: stress is carried over to the new spelling by their ordinal positions.

Steps, in order:

1. exceptions — a whole word or a stem with an ending (`что` → `што`, `кафе` → `кафэ`, `тестами` → `тэстами`);
2. consonant cluster simplification (`солнце`, `чувство`, `детский`, `учится`);
3. `г` in the endings `-ого`/`-его` is read as `в` (`нового`, `его`), except for words in `KEEP_G`.

Exceptions use "as heard" markup: an upper-case letter shows how a written letter is read. `Э` is «е» read hard, `Ш` is «ч» read as «ш», `Х` and `В` are «г» read as «х» and «в». So `тЭст` means: written «тест», read «тэст».

Also here: lists of function words that phonetics uses when building phonetic words (clitics) and in reduction (words where «о» is not reduced).

## `phonetics.py`

Russian phonetics: stressed words → phonemes.

Input: words with "+" before the stressed vowel (`мол+око`); if a word has no "+", every «ё» counts as stressed. A word without "+" and «ё» is unstressed, even a monosyllable: it attaches to a neighbour as a clitic. Output: phonetic words (a stressed host with its clitics), each a list of `(phoneme, stress)` pairs.

A written unit (`Unit`) is a word or its part after a hyphen. Units form a phonetic word like this:

- unstressed units wait for a stressed one to their right (`в дом`, `не был`);
- parts after a hyphen (`кто-то`), particles (`же`, `ли`) and a word after a stressed preposition or «не» (`н+а дом`) attach to the previous phonetic word;
- an unstressed phrase tail attaches to the last word.

The sounds of a phonetic word come from several passes:

1. each unit is rewritten by the orthographic layer `pronunciation` (exceptions, consonant clusters, `-ого`); stress is carried over by vowel index;
2. letters → sounds: softness before «е ё и ю я ь», [j] for iotated vowels at syllable start, [ɨ] after «ж ш ц»; each vowel remembers what precedes it;
3. a vowel at the start of a unit after a hard consonant of the previous unit is read hard (`к игре`);
4. «г» before [k], [kʲ], [tɕ] within a unit → [x] (`легко`, `мягче`);
5. voicing: an obstruent takes the voicing of the next obstruent and is devoiced at the end of the phonetic word; «в» assimilates itself but does not affect its left neighbours;
6. softness: a consonant before its own soft pair, [n] before [tɕ ɕ], [s z] before [tʲ dʲ nʲ] within a unit (`есть`, `песня`, `женщина`);
7. fusion: within a unit, double consonants merge, and sibilants and stops with affricates yield one consonant (`счастье`, `отца`); across units both consonants stay and only the place of articulation of the left one changes (`с шумом`, `с чем`);
8. reduction of unstressed vowels by position relative to the first stress of the phonetic word; «о» after a vowel stays [o] at the end of a word and right after stressed «а», «я», «и» (`видео`, `хаос`).

## `phrase.py`

The whole phrase: "words/mark" pieces, token sequence assembly, text splitting.

A phrase piece (`Piece`) is a pair `(is_mark, value)`: a punctuation mark as a string, or a group of phonetic words `[[(phoneme, stress), ...], ...]` between two marks.

`tokenize` builds `<bos> … <eos>` from the pieces. Punctuation turns into pauses by rules that consider whether speech came before the mark and whether more follows:

- brackets and dashes inside speech become a comma; at the phrase edges, nothing;
- ".", "!", "?" and "…" mid-speech become a comma (a final "…" becomes a period unless "!"/"?" follows);
- no pauses before the first speech and no two in a row; ";"/":" replace a dangling comma, a final mark replaces all dangling pauses; repeated identical marks collapse;
- the apostrophe is silent; quotes are kept but are "transparent" to the rules.

Also here: splitting text into sentences (no break after abbreviations and initials) and splitting overly long sentences into parts.

## `inventory.py`

Token inventory of Russian phonetics: specials, punctuation, consonants and vowels.

Symbol order is part of the checkpoint contract: these phonemes make up the Russian phonology (`phonology`), and that in turn makes up the model inventory `vocula.symbols`.

Consonants are described by the `_consonant_rows` table: base phoneme, whether it has a soft pair, and whether it is voiceless. Softness and voicing pairs are derived from the table.

## `phonology.py`

Russian phonology: its contribution to the model inventory (`lang.base.Phonology`).

Phonemes are `inventory.PHONES` in their order (61 tokens together with specials and punctuation, the first ids of the inventory); features are the `frontend.features` columns. Russian is the first language (`index=0`): its letters precede punctuation in the accentor table. Also here: fillers (hesitations like `<эм>`) and CTC aligner labels (the wav2vec2 eSpeak vocabulary) for Russian phonemes.

## `assets.py`

Russian data downloaded on first use from the Vocula data repository (`vocula.lang.common.assets`).

- `ACCENT_MODEL` — the character stress model for unknown words: RUAccent's `nn_accent` model (MIT), unchanged;
- `STRESS_DICTIONARY` — the stress dictionary, 400 thousand frequent word forms with their readings, a selection from the RUAccent dictionaries (MIT);
- `STRESS_EXTRA` — 6 thousand rarer words that the stress model reads wrong, with the right stress (`lexicon.stress_extra`);
- `HOMOGRAPH_MODEL`, `HOMOGRAPH_CONFIG` — Vocula's own homograph model (`vocula.homograph`, int8, 5 MB): the stress of a homograph from its sentence (`homograph_model`), trained on sentences labeled by the large model below and by its successor, RUAccent 2.0 large;
- `LARGE_HOMOGRAPH_MODEL`, `LARGE_HOMOGRAPH_TOKENIZER` — RUAccent's turbo3.1 homograph model (MIT), unchanged, 359 MB: as accurate as the small one and about five times slower; the first teacher of the small model;
- `YO_MODEL`, `YO_TOKENIZER`, `YO_WORDS` — RUAccent's «ё» homograph model and its word list (MIT), unchanged: «е» or «ё» from the sentence (`homograph_model`, `yo`);
- `YO_COUNTS` — how often a word is written with «ё» and with «е» (`yo`).

`HOMOGRAPH_MODELS` are the homograph models a user can switch on (`vocula.homograph.choice`); without them homographs are read by context rules and «ё» by word frequencies. `OPTIONAL_ASSETS` only improve quality; the large homograph model is not among them, it is downloaded only when asked for.

## `normalizer/`

Vocula's Russian text normalizer: written text → pronounceable Cyrillic words.

Numbers, dates, times, phone numbers, versions, units and currencies (₽ $ € ₸), abbreviations, acronyms, Roman numerals, and Latin script are spelled out as words, with a stress mark "+" before the stressed vowel where the stress is not obvious. Module map:

- `clean` — Unicode and junk cleanup (shared with the Kazakh frontend);
- `nouns`, `grammar` — declension and number–noun agreement;
- `tables` — lexical data; `context` — the preposition before a number, the word after it;
- `links`, `codes`, `dates`, `amounts`, `words`, `latin` — passes per expression kind; `normalize` — their order.

The stable entry point is `normalize(text)`.

### `normalize.py`

Normalization pipeline: written Russian text → pronounceable words and punctuation.

Passes run in order, each over the output of the previous one:

1. preparation: fraction characters, `unify`, Latin look-alike letters, links and e-mails, spaces between digits and letters («MP3» → «MP 3», «Ту-154» → «Ту 154»);
2. codes: phone numbers, versions;
3. dates and times, digit grouping, years, Roman numerals;
4. abbreviations and addresses;
5. signs, fractions, powers, quantities with units, abbreviations without a number;
6. Russian acronyms, Latin script, remaining symbols;
7. `tidy`.

### `clean.py`

Text cleanup: Unicode, typography, the stress sign, stray characters and spaces.

Shared by Russian and Kazakh. Letters are the Cyrillic of both languages, so a hyphen inside a Kazakh word stays a hyphen and Kazakh letters are not treated as unpronounceable.

- `unify` — a single Unicode form: NFC, quotes and brackets, dashes, spaces, fractions, U+0301 → "+", Latin without diacritics (except Kazakh Latin), "..." → "…";
- `tidy` — keeps only letters, "+", in-word hyphens, inventory punctuation and spaces;
- `clean` — `unify` and `tidy`; raises `NotNormalized` if digits, Latin script or symbols that are read as words remain.

### `links.py`

Web links and e-mail addresses as they are dictated: `https://example.com/news` → «example точка com слэш news»; the scheme, the query and the anchor are not said.

### `codes.py`

Code-like numbers read in digit groups: phone numbers, software versions, grouping, dots.

- Russian and Kazakh phone numbers: `+7 (999) 123-45-67`, `8 701 123 4567`, `8 (727) 2-50-50-50`;
- versions: only after `v` or the word «версия»/`version` (`v2.1`, `версия 3.0.1`);
- grouping: `1 000 000` and `1.000.000` → `1000000`, `1.2.3` → «один точка два точка три», `3.5` → `3,5`.

### `dates.py`

Dates, times, years and centuries, Roman numerals.

The case of an ordinal comes from the preposition before it («до 17 ноября» → genitive, «на 5 мая» → accusative) or from the ending after a hyphen («5-го мая»).

### `amounts.py`

Quantities: signs before numbers, fractions, powers, numbers with units, currencies, words.

The main pass is `quantities`: the number (or range), the ending after a hyphen, the scale («тыс.», «млн»), the unit («км», «₽», «%») and the next word together decide how to read the number and which form the noun after it takes.

### `grammar.py`

Number–noun agreement: case, gender, number, stress in numerals.

`numerals` spells numbers as words; here a "+" is added to words with non-obvious stress (`пять+ю`, `двухс+от`, `од+ин`) and the form of the noun after the number is chosen (`два час+а`, `пять час+ов`, `полтора часа`).

### `nouns.py`

Nouns that agree with numbers: declension paradigms with stress.

Forms are not listed but built from a stem, a declension type and a stress pattern. Irregular forms (`л+ет`, `л+юди`, `д+ень`) are given explicitly. "+" precedes the stressed vowel; "ё" is stressed by itself and gets no mark.

Each word has 12 cells: singular in the `CASES` order, then plural. There is also a "counting" form after 2–4 in the nominative/accusative (`два час+а`, but `до ч+аса`); it usually equals the genitive singular.

### `words.py`

Abbreviations, address abbreviations, Russian acronyms and remaining symbols.

### `latin.py`

Latin script: look-alike letters in Russian words, acronyms and transliteration.

A Latin word is read (`latin`) by trying in order:

1. the `tables.LATIN_WORDS` dictionary;
2. letter by letter — acronyms from `tables.SPELLED` and all-caps words up to 5 letters;
3. by the pieces of a name with a capital inside (`_read_camel`);
4. rule-based English transliteration (`transliterate`).

### `context.py`

Context around a number or abbreviation: preposition before, word after, sentence end.

All functions look at the pass's source string (`match.string`) at the match position.

### `tables.py`

Lexical data of the normalizer: preposition government, units, months, endings, abbreviations, letters and symbols.

Noun declension lives in `nouns`.
