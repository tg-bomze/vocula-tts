# Kazakh

Normalization, stress, reading and the detection of the language of a word in a mix of Kazakh and Russian. Pure Python.

## `language.py`

Kazakh as a rule-based frontend language (`vocula.lang.base.Language`).

A piece of text: Latin-2021 → Cyrillic, homoglyphs → Kazakh letters, then `kk.normalize` (stress-marked text and `normalize=False` get cleanup only). A phrase's words are read by `kk.g2p.phrase_phones` as one run (assimilation across word boundaries); stress is "+" from the text or the `kk.stress` rule (exceptions dictionary, otherwise the last syllable, with unstressable affixes). Stress-marked text: a word without "+" is unstressed, as in the dataset markup.

## `letters.py`

Kazakh alphabet, vowel classes, homoglyph folding and the 2021 Latin alphabet.

Covers the Latin-2021 table and its ambiguities and homoglyphs.

## `normalize.py`

Kazakh text normalization: written Kazakh -> spoken Cyrillic words.

Design: Latin-2021 sentences are converted to Cyrillic first, homoglyphs are folded, numbers in a Russian context are handed to the Russian normalizer, and everything else is one left-to-right pass over the text where every matcher (phone, date, time range, time, number range, fraction, roman numeral, number with unit/affix chain, abbreviation) proposes a match and the longest match at the earliest position wins. Affixes written after digits are parsed by *function* (case, possessive, ordinal, ...) and rebuilt for the spoken last word with vowel harmony: `14:00-де` -> `он төртте`, `15%-ға` -> `он бес пайызға`.

Canon: `100 -> жүз`, `1000 -> мың`, `1xxx -> бір мың …`; years and days of months are ordinals; `1,5 млн` -> `бір жарым миллион`; known abbreviations are expanded, acronyms without vowels are read by letter names (`ҚМГ`); `60 км/сағ` -> `сағатына алпыс километр`; `№ 5` -> `нөмір бес`; `9:05` -> `тоғыз нөл бес`.

Russian words are never changed; text that is already normalized comes back unchanged.

## `numbers.py`

Kazakh numerals and affix harmony for spoken numbers.

Covers numerals (canon `100 -> жүз`, `1000 -> мың`, `1xxx -> бір мың …`), the allomorph table and the golden forms. In Kazakh a noun after a numeral does not change; the work is (a) ordinal vs cardinal reading and (b) rebuilding the case/possessive affix after the *spoken* last word.

## `stress.py`

Kazakh lexical stress: lexicon exceptions + "last syllable" with unstressable affixes.

Policy:

1. Words that already contain `+` are kept.
2. Lexicon wins: the silero-stress vocabulary (downloaded on first use, `assets.VOCABULARY`; source and license — `NOTICE`), except the entries that break rules 3–5 for certain (`_wrong_entry`).
3. Otherwise stress the last syllable nucleus. `у` after a vowel and word-initially before a vowel is the glide [w], `и` after a vowel is [j]; neither carries stress (қолд+ау, not қолда+у).
4. Unstressable tails move stress to the preceding syllable: predicative personal endings after the present-tense vowel (бар+амын, кел+еміз), predicative endings after a noun (мұғал+іммін, ж+оқпын), similative -дай/-дей/-тай/-тей (бөр+ідей), optative -йын/-йін (жаз+айын), negative past -ма/-ме/-ба/-бе/-па/-пе + -ды/-ді (б+армады), the particle -шы/-ші after polite/3rd-person imperatives (барың+ызшы).
5. Particles written as separate words stay unstressed: ма ме ба бе па пе (question), ғой, ше, да де та те ("also"), шы ші.

Tails are matched on the word end only, so false positives exist (баламыз "our child" is read as a predicative); in-vocabulary words are protected by the lexicon. The corpus is stressed by this same code, so training and inference agree by construction.

## `g2p.py`

Kazakh letters → phonemes.

Implements the Kazakh phoneme inventory and the ordered rules:

- rule 3: word row (back/front) from the last native vowel, used by `у` and prothesis;
- rule 4: letters -> phones. ә æ, ө ɵ, ү ʏ, і ɪ, ұ ʊ, ы ə (shared schwa), қ q, ғ ʁ, ң ŋ, у = `w` after a vowel and word-initially before a vowel, else `u w` (back) / `ʏ w` (front); и = `i j` (`j` after a vowel); ю = `j` + у; я `j a`; ё `j o`; word-initial е and е after ъ/ь = `j e`; ъ ь silent; щ ɕ, ч tɕ, ц ts, х/һ x; ш ж = ʂ ʐ. No palatalization before front vowels (that is the Russian accent);
- rule 5: н -> м before б/п/м, н -> ң before к/қ/г/ғ; с/з + ш/ж -> ʂʂ; ш + с -> ʂʂ; regressive devoicing of a voiced obstruent before a voiceless one (жазса [ss]); applied inside words and across word boundaries within one phrase (тас жол [ʂʂ]);
- rule 6: word-final қ/к/п before a word starting with a vowel -> ʁ/ɡ/b (ақ ешкі);
- rule 7: prothesis: word-initial о/ө -> `w o`/`w ɵ`, р -> `ɪ r`/`ə r` by row;
- rule 8 (labial harmony of the 2nd syllable) and rule 9 (kʲ ɡʲ lʲ in front words) are off by default (chosen by listening); rule 10 is not implemented.

Contract (same as the Russian `g2p.phrase_phones`): input words carry `+` before the stressed vowel; the output has one inner list per word with level 1 on the stressed vowel. Particles are *not* merged into the previous word: each word (hyphen parts included) is its own inner list; cross-word rules still see the whole phrase.

## `detect.py`

Word-level language detection for Russian/Kazakh code-switching.

Algorithm: first rule that fires wins:

1. any of ә ғ қ ң ө ұ ү һ і -> `kk` (homoglyphs are folded first: бiр -> бір);
2. Russian-only letters (ъ ь ё щ э, and в ф ц ч that never occur in native Kazakh words) or a pattern impossible in Kazakh (initial consonant cluster, word-final double consonant, Russian inflections such as -ого/-ться) -> `ru`;
3. built-in lists of frequent words written only with shared letters (бар, мен, сен, болды / и, в, на, что, году);
4. Kazakh lexicon (`stress.lexicon` keys) and not in the Russian dictionary -> `kk`; Russian dictionary (`ru.assets.STRESS_DICTIONARY`) and not in the Kazakh lexicon -> `ru`;
5. neither: a Russian stem with a Kazakh affix (hybrid) -> `ru`; a Kazakh suffix chain with harmony-correct allomorphs on a known or Kazakh-shaped stem (`morph.score`: барамыз, достар, жиналды, жаста) -> `kk`;
6. otherwise `None`: the caller decides by context (`resolve`).

Hyphenated words (`ата-анам`) are Kazakh when a part is Kazakh, Russian when all parts are.

Hybrids — a Russian stem with a Kazakh case affix (интернетте, магазинге) — are reported as `ru`; `split_hybrid` returns the stem and the affix for a caller that reads the affix with Kazakh rules.

## `morph.py`

Cheap Kazakh morphology for language detection of words without Kazakh-only letters.

Kazakh words spelt only with letters shared with Russian (`барамыз`, `достар`, `жиналды`, `жаста`) are recognised by stripping productive suffixes from the end and checking that (a) every suffix is the allomorph that vowel harmony and the stem's last sound demand (`бар+а+мыз`, but not `ай+дар`: the plural of `ай` is `айлар`) and (b) the remaining stem is a known Kazakh word (`kk.stress.lexicon`, the frequent-word list of `detect` or `STEMS` below).

`score(word)`: 2 — known stem + valid suffix chain; 1 — valid verbal/personal suffix chain on an unknown stem whose shape is Kazakh (harmony, о only in the first syllable); 0 — no evidence. The caller must rule out Russian word forms first (the Russian stress dictionary): Russian forms such as `сады` or `каким` would otherwise look like stem + suffix.

Only suffixes without Kazakh-only letters matter: a word with any of ә ғ қ ң ө ұ ү һ і is decided by its letters before this module is asked.

## `mix.py`

Kazakh–Russian segmenter: the language of each word in mixed text (code-switching), untagged.

This is Kazakh's `Language.segment` (`kk.language`); the generic language choice is `vocula.frontend.language.segment`. The input carries no language markup (no `<ru>`/`<kk>` tags either): focus is parsed by `vocula.markup`, inline phonemes and the user dictionary by `encode`.

How the language is decided (`segment`):

1. The text is split on whitespace into chunks: word (has Cyrillic), Latin, "brand" (Latin, hyphen, Cyrillic suffix: `Bluetooth-қа`), number, symbol.
2. Gate: with no Kazakh evidence (letters `әғқңөұүһі`, Kazakh Latin-2021, a Kazakh suffix after digits or a brand, formulas like «сау бол», a word with a Kazakh suffix chain…) the whole text is one Russian piece, and the Russian path does not change by a single character.
3. Otherwise `kk.detect.word_language` decides each word (letters, frequent words, dictionaries, morphology); a Russian stem with a Kazakh suffix (`интернетте`) is Kazakh grammar; an unclear word follows its clause, then its sentence, then the nearest decided word, then the matrix language (majority); a short Russian dictionary word among Kazakh neighbours becomes Kazakh. Numbers take the language of their written suffix (`2023-де`), else of the next word, else of the previous one; symbols take a neighbour's language. English words are read with Russian phonemes and count as Russian.
4. Consecutive chunks of one language merge into a `Span`. The hybrid `интернетте` gives two pieces: the Russian stem and the glued (`glue`) Kazakh suffix; a suffix after a brand (`Bluetooth-қа`) is rebuilt by harmony for the spoken form (`блютус` + `қа`).

Works on stress-marked text too ("+" inside a word does not hinder detection; a hybrid with "+" is not split).

## `phonology.py`

Kazakh phonology: its contribution to the model inventory (`lang.base.Phonology`).

Kazakh is second (`index=1`): its phonemes, letters and the `uvular` feature column are appended after the Russian ones, Russian ids are unchanged. Phonemes shared with Russian reuse the Russian ones; its own are five vowels (ә ө ү і ұ), қ, ғ, ң and «у» as a glide. Each shares features with the nearest Russian phoneme (`q←k`, `ʁ←ɡ+x`, `æ←a+e`…); the short lax і [ɪ] and ұ [ʊ] are marked `reduced`.

The syllable is (C)V(C)(C): at most one consonant in the onset (`max_onset=1`: ас-пан, айт-ты, құр-быс). Aligner labels come from the `aligner-labels.kk-calibrated.json` calibration.

## `assets.py`

Kazakh data downloaded on first use from the Vocula data repository (`vocula.lang.common.assets`).

- `VOCABULARY` — the Kazakh stress vocabulary of silero-stress (`vocab-kaz.gz`, 6876 words, MIT), unchanged; `kk.stress.lexicon` corrects it by rule on load;
- `NOT_HYBRID` (optional) — Kazakh words that look like a Russian word with a Kazakh suffix (`kk.detect.not_hybrid`).
