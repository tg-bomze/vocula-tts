# Languages

A package per language. How to use the languages and how to add one is in [docs/languages.md](../../docs/languages.md); this page describes what the code of each does. Russian and Kazakh have their own pages: [ru](ru/README.md), [kk](kk/README.md).

Every language package has the same files:

| File | Contents |
|---|---|
| `phonology.py` | what the language adds to the model inventory: phonemes, letters, the syllable rule |
| `language.py` | `LANGUAGE`: how the language reads text |
| `samples.py` | sentences for warm-up, speed measurements, export checks |
| `g2p.py` | letters → phonemes and stress |
| `numbers.py` | cardinal and ordinal numerals as words |
| `written.py` | dates, times, money, units, abbreviations, links as words (all languages except Russian and Kazakh, which have their own normalizers) |
| `assets.py` | the dictionary downloaded on first use, if the language has one |

## `base.py`

Language description: phonology (`Phonology`), frontend language (`Language`), shared tokens.

A language is a package `vocula/lang/<code>/`. For a language to appear in the model and the frontend, the package needs three modules and nothing else has to change:

- `phonology.py` with `PHONOLOGY` — what the language adds to the model inventory: phonemes with articulatory features, accentor letters, the syllable rule, aligner labels. The `vocula.symbols` inventory is built from the phonologies of all packages in `index` order;
- `language.py` with `LANGUAGE` — how the language reads text: normalization and word reading (`vocula.frontend.languages` discovers it);
- `samples.py` with `SAMPLES` — a few sentences for warm-up, measurements and export checks when the user gives no texts. The order matters, see `Language.samples`. Russian and Kazakh also have `PROBE`, the frozen phrases of the frontend fingerprint.

The module imports nothing from Vocula: `vocula.symbols` and the language packs build on it.

## `common/`

This is not a language: the package has no `phonology.py` or `language.py`; languages pull it in themselves (`vocula/lang/<code>/language.py`). Imports nothing from `vocula.frontend`.

### `text.py`

Text cleanup and number reading for rule-based languages.

The output of `clean` is what the frontend expects from `Language.prepare`: lowercase letters of the language, "+" before the stressed vowel, word-internal hyphens, `lang.base.PUNCTUATION` marks and spaces. Other characters become spaces; digits are read by `spell_numbers` (before cleanup).

### `written.py`

Dates, times, money, units, links and abbreviations in words for rule-based languages.

`Written` is a set of tables with one method, `speak(text)`. A language fills in what it says (units, currencies, abbreviations, letter names, signs), three small functions (`date`, `clock`, `form` of a counted noun) and its own patterns (`rules`). Every table is optional: a sign without an entry is left to `spell_numbers` and the cleanup. Stress-marked text is not touched.

Passes: links and e-mails, the language's own patterns, abbreviations, acronyms (`DVD` by letters, `XIV` as a number), then phone numbers, dates, clock times, versions, signs, ranges, amounts with units or currencies, and the remaining numbers.

`nouns` and `words_of` build the tables of counted nouns: with a gender the numeral agrees with the noun. A dot that is both part of an abbreviation and the end of the text stays a dot.

### `numerals.py`

Builders of cardinal numerals: `turkic` (Kyrgyz, Uzbek, Turkish) and `east_slavic` (Ukrainian, Belarusian), with the noun form after a number.

### `latin.py`

Latin words in the Cyrillic languages (`cyrillic`): transliterated instead of dropped by the cleanup.

### `rules.py`

Stress and graphemes for rule-based languages.

- `units` splits a word reading (with "+") into graphemes: the longest from the language's list, otherwise single letters; "+" marks the next grapheme as stressed;
- `mark` puts "+" before a letter of the word;
- `read_words` — the shared `Language.words` procedure: "+" from the text — `SRC_MARK`; stress-marked text without "+" — an unstressed word (as in the dataset markup); otherwise the language's rule — `SRC_RULE`.

### `lexicon.py`

Pronunciation dictionaries for rule-based languages.

`Lexicon` — word → inventory phonemes with stress. File format (`Lexicon.use`): a line `word<TAB>phonemes` — space-separated phonemes, "ˈ" before the stressed vowel (as in `слово{ɡ ˈi f}`); `#` starts a comment. `use(path, ipa=True)` reads an IPA dictionary (`word<TAB>transcription`, segments space-separated or not): the transcription is mapped to inventory phonemes by the language's table (`ipa_phones`); words with unknown symbols are skipped. The first variant of a word wins.

`StressLexicon` — stress only (word → stressed syllable index) for languages whose rules read phonemes well but whose stress is free (Ukrainian, Belarusian, Italian). File lines: `word<TAB>сл+ово`, `word<TAB>IPA` (the stressed syllable from "ˈ") or a word with U+0301 after the stressed vowel.

A dictionary complements the language rules: dictionary words are read from it, others by the rules. The package ships no full dictionaries: the user picks the file (and checks its license); the built-in ones are short exception lists.

`mark_syllable` puts "+" in the spelling before the vowel-letter group of the stressed syllable: exactly if there are as many groups as syllables, otherwise at the same relative position in the word.

### `assets.py`

Language data downloaded on first use: dictionaries and models are not shipped in the package.

All files live in the Vocula data repository on Hugging Face (`DATA_REPO`, pinned to a commit): third-party dictionaries and models unchanged (gzip-compressed), each with its license; the repository card lists the original sources. A file (`vocula.lang.base.Asset`) is looked up in the data directory: `VOCULA_DATA_DIR` if set, otherwise `$XDG_CACHE_HOME/vocula` (`~/.cache/vocula`). A missing file is downloaded into that directory, and its size and sha256 are checked; a file with other content is an error, not a silent re-download. For a private repository the Hugging Face token is taken from `HF_TOKEN` or the `huggingface-cli login` token file. `VOCULA_OFFLINE=1` forbids downloading: a missing file is then an error with instructions (`vocula-download <code>` on a machine with network access, or the URL to fetch by hand and the path to put it at).

The module uses only the standard library and imports nothing from Vocula.

## Kyrgyz: `ky`

Normalization: signs and numbers as words (`written`, `numbers`), cleanup. Reading is `g2p`: vowel harmony decides к/г ([q ʁ] next to back vowels), long vowels (аа, оо…) are two phonemes, stress is on the last syllable (`g2p.stress`), particles are unstressed. The language is set explicitly (`language="ky"`): it is not auto-detected in mixed text.

Reading:

- Vowels: а [a], о [o], у [u], ы [ɨ], э [e], и [i], ө [ɵ], ү [ʏ]; е — [je] word-initially and after a vowel, otherwise [e]; ё ю я — [jo ju ja]. A long vowel (аа, оо, үү…) is two phonemes.
- Harmony: к is [q] next to a back vowel (the following one in the word, otherwise the preceding one), otherwise [k]; г is [ʁ] after a vowel in a word with a back vowel nearby, otherwise [ɡ].
- Stress is on the last syllable; particles (да, бы, го, эле…) are unstressed.

Inventory: The Kyrgyz Cyrillic alphabet is fully covered by Russian and Kazakh (ң ө ү). Own phonemes: two affricates, ж [dʒ] and ч [tʃ] (Russian ч is soft, [tɕ]). A syllable is (C)V(C)(C), as in Kazakh (`max_onset=1`).

## Ukrainian: `uk`

Normalization: signs and numbers as words with stress (`written`, `numbers`), cleanup; an apostrophe inside a word becomes ʼ. Reading and stress are `g2p`. Stress is lexical and no dictionary is built in: without «+» in the text or your own dictionary it falls on the penultimate syllable (reliable only for stress-marked text). The language is set explicitly (`language="uk"`).

Reading:

- Vowels: а [a], е [e], и [ɪ], і [i], о [o], у [u]; є ю я — [je ju ja] word-initially, after a vowel, an apostrophe and ь, otherwise they palatalize the consonant; ї is always [ji].
- г [ɦ], ґ [ɡ], ж ш [ʐ ʂ], ч [tʃ], щ [ʂtʃ], дж дз — [dʒ dz]; в — [w] after a vowel before a consonant and word-finally, otherwise [v].
- Palatalization: before ь, і, є, ю, я a consonant is palatalized if it has a soft counterpart (sibilants and ч stay hard). Voiced consonants are not devoiced word-finally; a voiceless obstruent before a voiced one becomes voiced (боротьба).
- Stress is lexical: «+» from the text, then your own dictionary if you give one; without them — the penultimate syllable, the only one in monosyllables; function words (і, та, в, на, не…) are unstressed.
- -ться is [tsʲ tsʲ a], -шся [sʲ sʲ a]; д of a prefix before з ж is a sound of its own (підземний).

Inventory: Own phonemes: г [ɦ] (voiced glottal, a new `glottal` feature), дз [dz], дзь [dzʲ] and ць [tsʲ]. The rest come from Russian (soft pairs, ш ж [ʂ ʐ]) and Kazakh (и [ɪ], в [w] at the end of a syllable), ч [tʃ] and дж [dʒ] from Kyrgyz. Own letters: ґ є ї and the apostrophe ʼ (inside a word).

## Belarusian: `be`

Normalization: signs and numbers as words with stress (`written`, `numbers`), cleanup; an apostrophe inside a word becomes ʼ. Reading and stress are `g2p`; the stress dictionary is downloaded on first use (`assets`). The language is set explicitly (`language="be"`).

Reading:

- Vowels: а [a], о [o], у [u], ы [ɨ], э [e], і [i]; е ё ю я — [je jo ju ja] word-initially, after a vowel, an apostrophe, ь and ў, otherwise they palatalize the consonant (і palatalizes too; after an apostrophe it is [ji]).
- г [ɣ], ў [w], ж ш [ʐ ʂ], ч [tʃ], дж дз — [dʒ dz]; р, sibilants and ч are always hard; дзь ць — [dzʲ tsʲ].
- Voiced consonants are devoiced word-finally; inside a word voicing assimilates.
- Stress: «+» from the text, then the downloaded stress dictionary. For a word that is not there: о, ё, э occur in native words only under stress, so the first of them is stressed; otherwise the penultimate syllable. Function words are unstressed.
- і after a vowel is [ji] (краіна).

Inventory: Own phoneme: г [ɣ] (voiced velar fricative); ў [w] comes from Kazakh, дз дзь ць from Ukrainian. Own letter: ў.

## Uzbek: `uz`

The script is Latin; Cyrillic is transliterated into it (`g2p.latin`). The apostrophe after o and g (oʻ, gʻ) and the hardness sign are ʻ. Normalization: signs and numbers as words (`written`, `numbers`), cleanup. Reading and stress (last syllable) are `g2p`. The language is set explicitly (`language="uz"`).

Reading:

- Vowels: a [a], e [e], i [i], o [o], u [u], oʻ [ɵ].
- Consonants: q [q], gʻ [ʁ], x [x], h [h], j [dʒ], y [j], sh [ʂ], ch [tʃ], ng [ŋ], c [ts], w [v]; ʻ after other letters (hardness sign, maʼno) is silent.
- Cyrillic is transliterated to Latin (`latin`) before reading.
- Stress is on the last syllable; particles (-mi, -chi, -ku, va, ham…) are unstressed.

Inventory: Uzbek is the first Latin-script language: it adds the letters a–z and ʻ (oʻ, gʻ). Own phoneme: h (voiceless glottal); q ʁ ŋ ɵ come from Kazakh, ch j [tʃ dʒ] from Kyrgyz. A syllable is (C)V(C)(C), as in its Turkic neighbours (`max_onset=1`).

## Turkish: `tr`

Normalization: Turkish lowercase (I → ı, İ → i), «%25» → «yüzde 25», numbers as words (`numbers`), cleanup; an apostrophe before an affix (İstanbul'da) is removed. Reading and stress are `g2p`. The language is set explicitly (`language="tr"`).

Reading:

- Vowels: a e i o u, ı [ɨ], ö [ɵ], ü [ʏ]; â î û — a i u that soften a preceding k g l.
- Consonants: c [dʒ], ç [tʃ], j [ʐ], ş [ʂ], y [j], h [h], r [ɾ]; k g l next to a front vowel (the following one, otherwise the preceding one) are soft [kʲ ɡʲ lʲ].
- ğ between vowels is silent; after a vowel before a consonant and word-finally it lengthens the vowel.
- Stress is on the last syllable; particles (mi, de, ki, ile, ve…) are unstressed; adverbs, place names and loanwords from the short `EXCEPTIONS` list have their own syllable (only in the base form: the rule knows no exceptions for affixed forms).
- The present tense is stressed before -yor (gel+iyorum), in the negative before -mi- (g+elmiyorum).

Inventory: Own phoneme: the tap r [ɾ] (a new `tap` feature). ı ö ü are [ɨ ɵ ʏ] of earlier languages, c ç j are [dʒ tʃ ʐ]. A syllable is (C)V(C)(C) (`max_onset=1`). Own letters: ç ğ ı ö ş ü and â î û.

## Spanish: `es`

Normalization: ¿ ¡ are removed, numbers as words (`numbers`; thousands separated by a dot or space, decimal comma), cleanup. Reading and stress are `g2p` (stress from spelling rules is reliable); b d g across words of a phrase — `g2p.phrase`. The language is set explicitly (`language="es"`).

Reading:

- Vowels a e i o u; unstressed i u next to another vowel are glides [j w] (diphthong); stressed í ú break the diphthong. y at the end of a word after a vowel and the conjunction y are [i].
- Consonants: c before e i and z — [s] (seseo), otherwise c qu — [k]; g before e i and j — [x]; gu before e i — [ɡ], gü — [ɡw]; h is silent; ch [tʃ], ll and y — [j], ñ [nʲ], x [ks].
- b v d g are stops at the start of a phrase and after nasals (d also after l), otherwise fricatives [v ð ɣ] — inside a word and across words of a phrase (`phrase`: la boca [v], el dedo [d], el gato [ɣ], un beso [b]); a pause restores the stop. r word-initially, after n l s and rr is a trill [r], otherwise a tap [ɾ].
- Stress: an accent over a vowel; otherwise words ending in a vowel, n, s — the penultimate syllable, others — the last. Function words (articles, prepositions, conjunctions, clitic pronouns) are unstressed.
- sc xc before e i have one [s] (escena); word-initial x is [s], in México, Texas, Oaxaca — [x].

Inventory: Own phoneme: ð (voiced dental fricative: d between vowels). [β ɣ] are v and ɣ of earlier languages, the tap r is Turkish [ɾ], ñ is [nʲ]. Own letters: á é í ó ú ñ.

## Italian: `it`

Normalization: an elision apostrophe joins words (l'amico → lamico), numbers as words (`numbers`), cleanup. Reading and stress are `g2p` (without an accent mark — the penultimate syllable plus short exception lists). The language is set explicitly (`language="it"`).

Reading:

- Vowels a e i o u (open and closed e o are not distinguished); unstressed i u before a vowel are glides [j w]; i after c g sc before a vowel is silent (ciao, giorno, scienza).
- c g before e i — [tʃ dʒ], otherwise [k ɡ]; ch gh — [k ɡ]; sc before e i — [ʂ], sch — [sk]; gn [nʲ], gli [lʲ]; z — [dz] word-initially, otherwise [ts]; qu [kw]; h is silent.
- Doubled consonants are two phonemes in a row.
- Stress: an accent over a vowel; otherwise the penultimate syllable; for -ico -ica -ici -iche -abile -ibile -evole and words in `ANTEPENULTIMATE` — the antepenultimate. Function words are unstressed.
- s before a voiced consonant is [z] (sbaglio); -issimo, -abile, -logo and similar endings are stressed on the third syllable from the end, amico, antico, fatica on the second.

Inventory: No new phonemes: gli gn — [lʲ nʲ], c g before e i — [tʃ dʒ], z — [ts dz]. Doubled consonants are two phonemes in a row. Own letters: à è ì ò ù.

## Polish: `pl`

Normalization: signs and numbers as words (`written`, `numbers`), cleanup. Reading and stress (penultimate syllable) are `g2p`; voicing across words of a phrase is `g2p.phrase`. The language is set explicitly (`language="pl"`).

Reading:

- Vowels a e i o u, y [ɨ], ó [u]; ą ę — vowel + a nasal matching the next consonant (m before b p, n before t d c cz dz, ŋ before k g, nʲ before ć dź, otherwise [w]); word-final ę is [e].
- sz cz rz/ż dż — [ʂ tʃ ʐ dʒ]; ś ć ź dź — [ɕ tɕ ʑ dʑ], as are si ci zi dzi; ni ń — [nʲ]; ł [w], w [v], ch h [x], c [ts], dz [dz]. A consonant before i is soft; i before a vowel after a consonant is silent (miasto, nie).
- Voicing: final devoicing, assimilation inside a word; w and rz after a voiceless consonant are devoiced (kwiat, przy).
- Across words inside a phrase (`phrase`; a pause stops it), the standard (Warsaw) norm: a word-final obstruent cluster becomes voiced before a word starting with a voiced obstruent (jest duży [zd d]) and stays voiceless before a vowel or a sonorant (pod oknem [t ɔ]); w and rz do not voice it themselves, but the obstruent behind them does (jak wdowa [ɡ vd]). The prepositions w and z have no vowel and lean on the next word: voiceless only before a voiceless obstruent (w polu [f p], w domu [v d], z ojcem [z ɔ]).
- Stress is on the penultimate syllable; for -yka -ika (and their case forms) and -liśmy -liście -łyśmy -łyście — on the antepenultimate. One-syllable prepositions, particles and conjunctions are unstressed.

Inventory: Own phonemes: the voiced counterparts of ś ć: ź [ʑ] and dź [dʑ]. sz cz rz/ż dż are [ʂ tʃ ʐ dʒ], ś ć are Russian [ɕ tɕ], ł is [w], y is [ɨ]. Own letters: ą ć ę ł ń ś ź ż.

## English: `en`

Normalization: numbers as words (`numbers`; thousands separated by commas, decimal point), cleanup; an apostrophe inside a word is removed (don't → dont). Reading is `g2p`: a built-in dictionary of frequent words plus an optional full one (`lexicon.use(path)`), endings on top of the dictionary, otherwise rules with stress. The language is set explicitly (`language="en"`). Contractions that would turn into another word without the apostrophe are written out: we're → we are, I'll → I will.

Reading:

Order of reading a word:

1. ARPAbet dictionary (`lexicon`: ~550 built-in frequent words, `lexicon.use(path)` for a full dictionary). Stress comes from the dictionary (digit 1), unstressed AH0 is [ə].
2. Suffix parsing on top of the dictionary: -s -es -ies, -ed -ied, -ing, -er -est, -ly, -ness, -ment, -ful, -less and the prefix un-; the stem is also looked up with a restored silent e (making → make), without doubling (stopped → stop) and with y (cities → city). The ending is read after the stem: [s z ɪz], [t d ɪd].
3. Rules for an unknown word. Stress: suffixes -tion -sion -ic -ial -ian -ious — on the syllable before them; -ity -ogy -graphy -ical -ify — on the syllable before the penultimate; -ee -eer -oon -ese -ique -ette — on the last one; a prefix a be de re pre un dis ex mis before a consonant in a two-syllable stem — on the second syllable; otherwise a two-syllable word — on the first, longer ones — on the penultimate if it is heavy (a digraph or two consonants after it), otherwise on the antepenultimate. Unstressed single vowels are [ə] (i y — [ɪ], final y — [i]), final e is silent. A stressed vowel is long before a consonant + final e (make, time) and in an open syllable for a o u (paper, over, music); ar or — [a ɹ o ɹ], er ir ur — [ə ɹ]. Consonants: th [θ] (ther — [ð]), sh ch tch, ph, ng nk, initial kn wr gn, -tion [ʂ ə n], -sion, -ture [tʃ ə ɹ], -sure, -le [ə l], c g before e i y, s between vowels and finally after a voiced sound — [z].

Without «+» in the text, vowel quality follows the computed stress, but no stress level is set (stress-marked text without «+» is unstressed). A dictionary word has dictionary stress.

Inventory: Own phonemes: θ (voiceless dental fricative) and the approximant r [ɹ]; ð comes from Spanish, h from Uzbek, æ ɪ ʊ ŋ w from Kazakh. Diphthongs are two phonemes. Adds no letters.

## German: `de`

Normalization: numbers as words (`numbers`; thousands separated by a dot or space, decimal comma), cleanup. Reading and stress are `g2p`: a dictionary (`g2p.LEXICON.use(path)`), otherwise rules. The language is set explicitly (`language="de"`).

Reading:

- Dictionary (`LEXICON`, `LEXICON.use(path)`) — exceptions and additions; other words follow the rules below.
- Vowels: a e o u, i [i] / [ɪ] before two consonants, u [u] / [ʊ] likewise; ä [e], ö [ɵ], ü y [ʏ]; ie ih [i]; ei ai ey ay [a ɪ]; eu äu [o ɪ]; au [a ʊ]; a doubled vowel and vowel + h are one vowel (h is silent). Unstressed e in a final syllable (-e -en -el -em -es -et) and in the prefixes be- ge- is [ə]; final -er and r after a vowel at the end of a syllable are [ɐ].
- Consonants: sch [ʂ], tsch [tʃ], ch — [x] after a o u au, otherwise [ç] (chr — [k r]); ck [k]; ph [f]; pf [p f]; qu [k v]; th [t]; tz z [ts]; ng [ŋ]; word-initial sp st — [ʂ p] [ʂ t]; s before a vowel at the start of a syllable — [z]; ß [s]; v [f]; w [v]; j [j]; x [k s]; r [ʁ]; final -ig — [ɪ ç]. Voiced consonants are devoiced at the end of a word.
- Stress is on the first syllable of the stem: the prefixes be- ge- er- ver- zer- ent- emp- miss- are unstressed if a stem remains after them; the suffixes -ion -tät -ieren -iert -ei -ie -ur -ant -ent -ist -ik take the stress (-tion — [ts j o n]).
- st sp are [ʂt ʂp] at the start of a word and of a stem after a prefix (verstehen, aufstehen).

Inventory: Own phoneme: ç (ich-Laut, voiceless palatal fricative). The rest come from earlier languages: ʁ, ŋ, x, ʏ ɵ (ü ö), ɪ ʊ (short i u), ə ɐ (unstressed e, vocalic r), h, ts, ʂ ʐ (sch, j in loanwords). Own letters: ä and ß.

## Dutch: `nl`

Normalization: numbers as words (`numbers`; thousands separated by a dot or space, decimal comma), cleanup; an apostrophe inside a word is removed (auto's → autos). Reading and stress are `g2p`: a dictionary (`g2p.LEXICON.use(path)`), otherwise rules. The language is set explicitly (`language="nl"`).

Reading:

- Dictionary (`LEXICON`, `LEXICON.use(path)`) — exceptions and additions; other words follow the rules below.
- Vowels: a e o (the same when doubled and in an open syllable), i [ɪ], u uu [ʏ], ie [i], oe [u], eu [ɵ], ij ei [e ɪ], ui [ɵ ʏ], ou au [a ʊ], aai ooi oei [a j] [o j] [u j], eeuw ieuw uw — vowel + [w]. Unstressed e in a final syllable (-e -en -el -er -em -es -et) and in the prefixes be- ge- ver- te- is [ə]; final -en is [ə] (n is silent). ë ï mark separate vowels.
- Consonants: -tie — [ts i]; sch [s x], ch g [x ɣ], ng [ŋ], nk [ŋ k], w [w], v [v], c — [s] before e i, otherwise [k]; j [j]; x [k s]; r [r]. Voiced consonants are devoiced at the end of a word and assimilate inside it.
- Stress is on the first syllable of the stem: the prefixes be- ge- ver- ont- her- er- te- are unstressed; the suffixes -ij -erij -teit -atie -eren -ie (-ië) take the stress.
- Unstressed -lijk and -ig have [ə] (moeilijk, twintig); -isch is [i s].

Inventory: No new phonemes: g ch — [ɣ x], ui — [ɵ ʏ], u — [ʏ], eu — [ɵ], ij ei — [e ɪ], unstressed e — [ə]. Own letters: ë and ï (vowels read separately).

## French: `fr`

Normalization: numbers as words (`numbers`; thousands separated by a space or dot, decimal comma), cleanup; an elision apostrophe joins words (l'homme → lhomme: h is silent). Reading and stress are `g2p`: a dictionary (`g2p.LEXICON.use(path)`), otherwise rules; -ent after ils/elles is silent. Obligatory liaisons and h aspiré within a phrase are `liaison`. The language is set explicitly (`language="fr"`).

Reading:

- Dictionary (`LEXICON`, `LEXICON.use(path)`) — function words, exceptions and additions.
- Silent endings: final s x z t d p g (up to two: temps), final e (es, and ent in verbs after ils/elles) are not pronounced; -er -ez -ed in polysyllables are [e], -et is [e]; final c r f l are pronounced.
- Vowels: eau au [o], ou [u], oi [w a], ai ei [e], eu œu œ [ɵ], u [ʏ], ui [w i], é è ê [e]; e before two consonants and before a pronounced final consonant is [e], otherwise [ə]. Nasals: an am en em [ɑ̃], in im yn ym ain aim ein un um [ɛ̃], on om [ɔ̃], ien [j ɛ̃], oin [w ɛ̃] — unless followed by a vowel or a second n m.
- Consonants: ch [ʂ], ph [f], th [t], gn [nʲ], qu [k], gu before e i [ɡ], ge before a o u [ʐ], c g before e i y — [s ʐ], ç [s], s between vowels [z], x [k s] (ex + vowel — [ɡ z]), h is silent, j [ʐ], r [ʁ], ill after a vowel and ille — [j] (ville mille — [l]), -tion [s j ɔ̃].
- Stress falls on the last full (not [ə]) vowel of the word; function words are unstressed.
- An elided word (l'homme, d'euros) is the consonant and the dictionary reading of the word.

Inventory: Own phonemes: the nasal vowels [ɑ̃ ɛ̃ ɔ̃] (the vowel has the `nasal` feature; un is read as ɛ̃). The rest come from earlier languages: ʁ, ʏ ɵ ə, nʲ (gn), ʂ ʐ (ch j). Own letters: ê ô æ œ ÿ.

### `liaison.py`

French liaison and h aspiré across the words of one phrase.

Only liaisons that are obligatory (or nearly so) in neutral speech are made; optional ones (after a plural noun, after «est», «pas», «trop», a verb form) are left out. A phrase is the run of words between punctuation marks, so there is never a liaison across a pause.

Where it happens (the word on the left → a vowel-initial word on the right):

- determiners and clitics: les des ces mes tes ses nos vos leurs aux un aucun mon ton son quelques plusieurs certains certaines quels quelles autres — before any word;
- monosyllabic prepositions and adverbs: dans en chez sans sous dès très; «c'est» — before any word;
- subject and object pronouns nous vous ils elles on — before a verb or «en», «y» (not before à, et, aussi… and not after an inverted verb: «avez-vous un…»);
- inversion: a verb form + il ils elle elles on («est-il», «ont-ils», «prend-il» [t]); the euphonic «-t-» of «a-t-il» joins the pronoun;
- numerals un deux trois six dix vingt cent (cents, vingts) and prenominal adjectives (petit grand gros bon mauvais ancien certain plein prochain premier dernier vieux and the plural forms petits grands bons beaux nouveaux jeunes…) — before a word that is not a function word; neuf → [v] only in «neuf ans», «neuf heures»;
- «quand» + il ils elle elles on un une en est nous vous; a verb in -ons, -ez and «vas» + «y» («allons-y», «allez-y», «vas-y»); fixed phrases (de plus en plus, tout à fait, États-Unis, …).

Never: after «et»; before h aspiré (`ASPIRATED`: les héros, les haricots), before oui, onze, onzième, before a «y» that is a consonant (yaourt, yoga; but les yeux [z]).

Realization: s x z → [z], t d → [t], n → [n], r → [ʁ], f → [v]. The determiners, pronouns and adverbs ending in a nasal vowel keep it (un ami [ɛ̃ n], mon ami, on a, en avion); adjectives lose it (bon ami [b o n], ancien, certain, plein, prochain). A final consonant that is already pronounced (six [s i s], dix, neuf, plus) is replaced. The liaison consonant starts the next word — it is the onset of its first syllable (les amis → [l e] [z a m i]); before a consonant (vingt-deux [v ɛ̃ t], dix-neuf [d i z]) it stays at the end of the word. The latent consonant always comes from the spelling, so a word read from the dictionary gets its liaison too.

h aspiré is a list of common words with their inflections (`ASPIRATED`); any other word starting with h + vowel counts as vowel-initial (les hommes [z]).

## Portuguese, Brazilian standard: `pt`

Normalization: numbers as words (`numbers`; thousands separated by a dot or space, decimal comma), cleanup. Reading and stress are `g2p`: a dictionary (`g2p.LEXICON.use(path)`), otherwise rules (stress from spelling is reliable). The language is set explicitly (`language="pt"`).

Reading:

- Dictionary (`LEXICON`, `LEXICON.use(path)`) — function words, exceptions and additions.
- Stress: an accent over a vowel (á â é ê í ó ô ú) or a tilde (ã õ); otherwise words ending in a e o (+s), am em ens — the penultimate syllable, others — the last. Diphthongs (ai ei oi ui au eu ou iu) are one syllable.
- Vowels: unstressed final e o (+s) — [i u], a — [ɐ]; nasals: ã an am — [ɑ̃], en em — [ɛ̃], in im — [ĩ], õ on om — [ɔ̃], un um — [ũ] (before a consonant and word-finally); ão — [ɑ̃ w], ãe — [ɑ̃ j], õe — [ɔ̃ j], -am — [ɑ̃ w], -em -ens — [ɛ̃ j]; i u after a strong vowel — [j w].
- Consonants: ch x [ʂ], lh [lʲ], nh [nʲ], j g before e i — [ʐ], c before e i and ç — [s], qu gu before e i — [k ɡ]; s between vowels [z]; r word-initially, after n l s and rr — [x], otherwise [ɾ]; l at the end of a syllable — [w]; t d before [i] — [tʃ dʒ]; h is silent.
- x: [z] in ex- before a vowel (exame), [s] before a consonant and in próximo, máximo, [ks] in táxi, fixo, otherwise [ʂ]; u in qua gua quo is [w].

The rules also serve the European norm (`vocula.lang.ptpt`): `stress` and `phones` take a `Norm` (its own dictionary and the European rule differences); without one they read the Brazilian standard.

Inventory: Own phonemes: the nasals [ĩ ũ]; [ɑ̃ ɛ̃ ɔ̃] come from French, ɾ from Turkish, x (initial r and rr), lʲ nʲ (lh nh), tʃ dʒ (t d before i), ʂ ʐ (ch j), ɐ (final unstressed a). Own letters: ã and õ.

## Portuguese, European norm: `ptpt`

Normalization as in the Brazilian `pt` with European numerals (`numbers`). Reading and stress are `g2p`: the Brazilian rules with the European differences, across words of a phrase — `g2p.phrase`. The pronunciation dictionary of the European norm (`assets.DICTIONARY`, not the Brazilian one) is downloaded on first use; your own replaces it via `VOCULA_DICTIONARIES=ptpt=path` (`g2p.LEXICON.use(path)`). The language shares its letters with `pt` and is set explicitly (`language="ptpt"`).

Reading:

Portuguese (European norm): letters → phonemes and stress, the rules of `vocula.lang.pt` with the European differences (`pt.g2p.Norm`).

- Stress — the same rules as the Brazilian standard.
- Vowels: unstressed a e o — [ɐ ɨ u] anywhere in the word (word-initial e and e before a vowel — [i]), not before a diphthong glide; ei — [ɐ j], ou — [o], â — [ɐ]; -em -ens — [ɑ̃ j].
- Consonants: no [tʃ dʒ] before i; s z at the end of a syllable — [ʂ] (before a voiceless consonant or a pause) or [ʐ] (before a voiced one), sc before e i — [ʂ s]; r word-initially, after n l s and rr — [ʁ]; l at the end of a syllable stays [l].
- Across words of a phrase (`phrase`): a final s z before a vowel — [z], before a voiced consonant — [ʐ].
- Dictionary (`LEXICON`): function words, plus the European pronunciation dictionary (`assets.DICTIONARY`, without stress marks: the stress comes from the rules) loaded on first use; your own file — `VOCULA_DICTIONARIES=ptpt=path`.

Inventory: The norm needs no new phonemes or letters: its sounds are already in the inventory — [ɨ ɐ] (Russian), [ʁ] (Kazakh), ʃ ʒ ʎ ɲ as [ʂ ʐ lʲ nʲ] and the nasals (Brazilian `pt`), dark l as [l]. The phonology gives the language its own slot (`index`), so a model lists it in `model.languages` like any other language.

## Korean: `ko`

Normalization (`written`, `numbers`): Sino-Korean and native numerals (`한/두/세/네/스무…` before native counters such as `개, 명, 살, 병, 시간, 시`, ordinals `첫 번째, 둘째`, `유월/시월` for June/October, digit-by-digit decimals and phone numbers with `공`), ISO dates, clock times, currencies and units, links, compatibility jamo and Latin words/acronyms (attached Korean particles stay glued: `TTS를 → 티티에스를`). Precomposed Hangul syllables (`U+AC00..U+D7A3`) are decomposed to canonical NFD conjoining jamo (19 choseong + 21 jungseong + 27 jongseong = 67 letters) so the letter table stays compact while `+` before a syllable or vowel marks explicit emphasis.

Reading (`g2p`): optional user/external dictionary (`g2p.LEXICON.use(path)`, `VOCULA_DICTIONARIES=ko=path`), otherwise Standard Korean Pronunciation (`표준 발음법`) across the syllables of a phonetic word:

- Liaison and double-coda resyllabification before silent `ㅇ` (`한국어 → [한구거]`, `읽어 → [일거]`, `값이 → [갑씨]`, `좋아 → [조아]`, `많아 → [마나]`).
- Coda neutralization to the seven representative finals (`[k̚ n t̚ l m p̚ ŋ]`) and double-coda simplification (`ㄺ ㄻ ㄿ` keep the second consonant, others the first, with lexical exceptions `밟- → [밥]` and `읽고/맑게 → [일꼬/말께]`).
- Palatalization (`굳이 → [구지]`, `같이 → [가치]`, `붙여 → [부처]`), `ㅎ` aspiration/deletion (`놓고 → [노코]`, `먹히다 → [머키다]`, `좋소 → [조쏘]`), nasalization (`국물 → [궁물]`, `읽는 → [잉는]`, `협력 → [혐녁]`), liquidization (`신라 → [실라]`, `설날 → [설랄]`), post-obstruent tensification (`학교 → [학꾜]`, `국밥 → [국빱]`), and common `ㄴ`-insertion compounds (`십육 → [심뉵]`, `꽃잎 → [꼰닙]`).
- Vowels and glides: single-unit diphthongs (`ja je jʌ jo ju wa we wʌ wi ɰi`), post-consonantal `ㅖ → [e]` and `ㅢ → [i]`, `[ɕ]` before palatal vowels/glides, and `ㅈ/ㅉ/ㅊ + ㅠ → [u]` (keeping `죠/져` distinct).

Inventory: `max_onset=1` (`(C)V(C)` Hangul syllable boundaries). Own phonemes: laryngeal aspirated (`pʰ tʰ kʰ tɕʰ`) and fortis (`p͈ t͈ k͈ s͈ tɕ͈`) obstruents, unreleased finals (`p̚ t̚ k̚`), `[ʌ]`, and the ten Korean rising diphthongs; lenis stops/affricate, nasals, `[ɾ l s ɕ h]` and monophthongs `[a e o u ɨ i]` are shared with earlier languages. Hangul text without Cyrillic is detected automatically (`script="Hang"`).
