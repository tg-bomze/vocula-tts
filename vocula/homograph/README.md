# Homograph model

What it is for, how to switch it on and how to train your own is in [docs/homographs.md](../../docs/homographs.md); this page describes how the code works.

## `choice.py`

Which model reads homographs, words whose stress depends on the sentence.

Off by default: context rules, word frequencies and the first dictionary reading decide. A model is switched on for a language, with one setting everywhere: `homographs=` of `Vocula.load` and the runtimes, `--homographs` of the commands, the `VOCULA_HOMOGRAPHS` variable. It is

- `"ru"` — the default published model of the language (the first of `Language.homograph_models`; the files are in the Vocula data repository);
- `{"ru": "large"}` — one of the published models by name;
- `{"ru": "bomze/vocula-data/ru/homograph-small"}` — a model by its place: a Hugging Face repository (`owner/name[/dir][@revision]`) or a directory, what `vocula-homograph train` and `export` write;
- several languages: `{"ru": "small", "uk": "runs/homograph-uk/best"}`;
- `"off"` — no models (an empty variable means the same).

On the command line and in the variable a mapping is written `ru=large,uk=runs/homograph-uk`. A place without a language switches the model on for the languages it was trained on (`languages` of its `config.json`). A setting passed to a runtime wins over the variable. The files are found (downloaded) at once, so a wrong setting fails at loading and not on the first homograph; the model itself loads once per process, when it is first needed.

## `cli.py`

`vocula-homograph`: train a small model that reads homographs in context.

Four steps, each a subcommand:

```bash
vocula-homograph collect ru corpus/*.parquet --out phrases.jsonl
vocula-homograph label ru phrases.jsonl --out labeled.jsonl --device cuda
vocula-homograph train ru labeled.jsonl --run runs/homograph --device cuda
vocula-homograph export runs/homograph/best
```

`collect` reads texts (parquet, jsonl or plain text; `--column`), splits them into sentences and keeps those with a homograph of the language (`Language.stress_readings`). `label` gives every homograph the reading probabilities of the language's teacher (`Language.homograph_teacher`, `--teacher module:factory` for another one). Text whose homographs carry stress marks needs no teacher: `collect --marked`. `train` trains the model (`--evaluate` — stress-marked sentences checked by a person), `export` writes ONNX graphs, fp32 and int8 (`vocula.homograph.StressModel` reads them).

## `data.py`

Training phrases of a homograph model.

A phrase is one jsonl line:

- `text` — a sentence (the frontend's sentence split, `MIN_CHARS`–`MAX_CHARS`);
- `homographs` — `[[start, end, [positions], probs], ...]`: homographs as the language sees them (`Language.stress_readings` with several readings), `positions` — absolute indices of each reading's stressed letter in `text`, `probs` — the target probability of each reading or `null` while unlabeled;
- `known` — `[position, ...]`: stressed letters of words with a single reading. They teach the model the language's stress (morphology) for free.

Labels come from stress-marked text (`collect --marked`: "+" before or U+0301 after the stressed vowel of a homograph gives it a one-hot target) or from a teacher model (`label`, `Language.homograph_teacher`).

## `model.py`

The homograph model in torch: a character-level bidirectional transformer encoder.

Input — the characters of a sentence (`Alphabet`: lower-case ids and an upper-case flag) and learned positions; output — a "stressed vowel" logit per character. Pre-norm blocks with full self-attention over the sentence; padding is masked out of attention and its logits are zero.

## `train.py`

Training a homograph model on labeled phrases (`data`).

Every word with a known stress is a group of candidate letters in its phrase:

- a homograph — the stressed letters of its readings, target — their probabilities;
- a single-reading word (`known`) — the vowels of the word, target — the stressed one (weight `known_weight`: the language's stress for free, it helps on rare homographs).

The loss is the cross-entropy of the softmax over a group's candidates. Held-out phrases measure agreement with the labels; `evaluate` files (stress-marked sentences) measure accuracy on homographs a person checked. The best checkpoint by agreement plus accuracy is kept in `RUN/best`, the latest in `RUN/last`.

## `runtime.py`

The homograph model at run time: numpy and onnxruntime only (no torch).

A model directory holds `config.json` (`ModelConfig`: alphabet and sizes) and the graph `model.onnx` and/or `model.int8.onnx` (`vocula-homograph export`). The graph reads the characters of a sentence and gives every character a "stressed vowel" logit; a homograph's reading probabilities are the softmax of the logits at its readings' stressed letters, so one run reads every homograph of a sentence.
