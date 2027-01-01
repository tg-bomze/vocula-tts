# Homographs

A homograph is a word with one spelling and several readings: Russian «замок» is a castle (`з+амок`) or a lock (`зам+ок`). Which one is meant depends on the sentence. A small separate model can read the sentence and choose. It works before synthesis, on text only, and one homograph model serves all voices.

It is optional and off by default: without it homographs get the reading of a few context rules or the most frequent one. On our Russian test sentences that is right in about 60% of cases, the small model in 98%.

## Switching it on

The model is used only for the languages you name:

```python
from vocula import Vocula

voice = "bomze/vocula-masha"
tts = Vocula.load(voice)  # off
tts = Vocula.load(voice, homographs="ru")  # Russian, its default model
tts = Vocula.load(voice, homographs={"ru": "large"})  # Russian, a model by name
tts = Vocula.load(voice, homographs={"ru": "bomze/vocula-data/ru/homograph-small"})  # by path
tts = Vocula.load(voice, homographs={"ru": "runs/homograph-ru/best"})  # your own, from a directory
```

The published models are in [`bomze/vocula-data`](https://huggingface.co/bomze/vocula-data):

| Language | Name | Path | Size |
|---|---|---|---|
| `ru` | `small`, the default for `"ru"` | `bomze/vocula-data/ru/homograph-small` | 5 MB |
| `ru` | `large`, an older model: just as accurate on our tests, about five times slower | `bomze/vocula-data/ru/homograph` | 360 MB |

A language without a published model needs one of your own: a directory, what `vocula-homograph train` writes to `RUN/best`, or a Hugging Face repository `owner/name`. A name alone, `homographs="large"`, is an error, because it does not say which language is meant. For a voice that speaks several languages list them all in the same dictionary, one model for each.

The commands and the service take the same setting as `language` or `language=model`, separated by commas:

```bash
vocula-speak --model bomze/vocula-masha --homographs ru --text "Старинный замок." --output out.wav
vocula-speak --model bomze/vocula-masha --homographs ru=large --text "Старинный замок." --output out.wav
VOCULA_HOMOGRAPHS=ru=runs/homograph-ru/best vocula-serve
```

The variable `VOCULA_HOMOGRAPHS` works for all commands; `homographs=` and `--homographs` override it, `off` switches the models off. In Russian the setting also turns on a model that chooses between «е» and «ё» («все» and «всё»).

If the model is wrong in a particular sentence, put `+` before the stressed vowel in the text: marked words are never changed.

## Training your own

The frontend must know which words are homographs, so the language needs a stress dictionary where such words are listed once per reading. The following languages are ready for it: `ru`, `uk`, `be`, `it` (for `uk` and `it` give your dictionary first, see [languages.md](languages.md#pronunciation-dictionaries)). In a language of your own, implement `stress_readings` in its `language.py`; the contract is in `vocula/lang/base.py`.

Training needs the packages of the extra `train`: `pip install "vocula[train]"`.

The model learns from sentences where the right reading of each homograph is known. There are two ways to get them: mark the stress by hand, or let a larger model that already reads homographs, a teacher, label plain text.

### Without a teacher

You need sentences with the stress marked, either `+` before the vowel or the accent sign after it (`за́мок`). Only the homographs have to be marked:

```
Старый з+амок стоял на холме.
Ключ застрял, и зам+ок пришлось сменить.
```

Suitable sources are textbooks for learners, dictionaries with examples, poetry and subtitles for language courses. What is missing you mark by hand:

1. Collect sentences with homographs from any plain text: `vocula-homograph collect ru texts/*.txt --per-word 300 --out phrases.jsonl`.
2. Start with the most frequent homographs; a few dozen words cover most of the cases in real text.
3. For each word take sentences of both readings, at least a few dozen of each. If one reading is much rarer, look for it on purpose, otherwise the model learns to always answer with the frequent one.
4. Take sentences from different sources, and different forms of the word.
5. A draft saves time: `python -m vocula.frontend --language ru --text-only --input phrases.jsonl --output draft.jsonl` writes every sentence with the readings the frontend would use now into `text_stressed`, and you only correct the wrong ones (then give `collect --marked` the option `--column text_stressed`).
6. If the sentence does not tell the reading, leave it out. A wrong mark is worse than a missing one.
7. Set aside a few hundred marked sentences for the check and do not train on them.

Then train:

```bash
vocula-homograph collect ru marked/*.txt --marked --exclude checked.txt --out labeled.jsonl
vocula-homograph train ru labeled.jsonl --run runs/homograph-ru --device cuda --evaluate checked.txt
```

Words with a single reading teach the model the stress of the language too, they need no marks. With a small dataset take a smaller model and fewer steps, for example `--model dim=128 layers=4 ff=512 --steps 10000`. A tenth of the sentences, at most `--holdout` of them (20,000 by default), is not trained on: it measures progress and picks the best checkpoint.

### With a teacher

A teacher labels plain text, so you can have millions of sentences instead of thousands. This is how the ready Russian model was made: about 10 million sentences, and the 5 MB student is right almost as often as its teacher. The steps are the same for any teacher:

1. `collect` finds sentences with homographs in plain text, books, news, subtitles, the more varied the better;
2. `label` asks the teacher for the probability of each reading;
3. `train` teaches the small model to give the same probabilities.

Check any teacher on a few hundred sentences you marked yourself: the student repeats its mistakes. The same sentences are then given to `--evaluate`.

#### Example: RUAccent v2 for Russian

[RUAccent](https://github.com/Den4ikAI/ruaccent) v2 is an open Russian stress model (MIT). For every homograph it returns all readings with their probabilities, exactly what the student needs. The connection is ready in [`examples/ruaccent_teacher.py`](../examples/ruaccent_teacher.py):

```bash
pip install "ruaccent>=2.0"
vocula-homograph collect ru texts/*.txt --exclude checked.txt --out phrases.jsonl
RUACCENT_MODEL=large RUACCENT_WORKERS=8 vocula-homograph label ru phrases.jsonl \
  --teacher examples/ruaccent_teacher.py:factory --out labeled.jsonl
vocula-homograph train ru labeled.jsonl --run runs/homograph-ru --device cuda --evaluate checked.txt
```

RUAccent v2 runs on the CPU. `large` takes about 40 ms per sentence on one core, so with 8 processes a million sentences take an hour and a half; `medium` is several times faster and on our test sentences just as accurate. Label a hundred thousand first, train on them and see how close the student gets.

Then the result is used like any other model: `homographs={"ru": "runs/homograph-ru/best"}`.

Without `--teacher`, `label ru` uses the published `large` model. It needs no other package and runs on a GPU with `--device cuda`.

#### A teacher of your own

For another model, or for another language (put its code instead of `ru`), a teacher is a Python file with a function that returns an object with one method:

```python
# my_teacher.py
class Teacher:
    def probabilities(self, text, homographs):
        # homographs: [(start, end, ["з+амок", "зам+ок"]), ...], positions in the text
        # answer: the probability of each reading, in the same order
        return {(start, end): [0.9, 0.1] for start, end, readings in homographs}


def factory(device):
    return Teacher()
```

```bash
vocula-homograph label ru phrases.jsonl --teacher my_teacher.py:factory --device cuda --out labeled.jsonl
```

`probabilities_many([(text, homographs), ...])` may be used instead to label in batches. A homograph without an answer is left unlabeled. If the model only says which reading is right, without a probability, return 1 and 0; a large language model asked about each word works this way too.

### More data later

Both kinds of data can be mixed: give `train` several files. `--init runs/homograph-ru/best` continues from a trained model, for example to add marked sentences later.

### The data file

Each line of `labeled.jsonl` is one sentence, so you can also write the file yourself:

```json
{"text": "Старый замок стоял на холме.", "homographs": [[7, 12, [8, 10], [1.0, 0.0]]], "known": [2, 16, 26]}
```

`homographs` is a list of `[start, end, positions of the stressed letter in each reading, probability of each reading]`, `known` is the positions of the stressed letters in words with a single reading. All positions are counted from the start of the sentence.

### Result

`runs/homograph-ru/best` contains the weights and the ONNX graphs, in full precision and int8. Use it with `homographs={"ru": "runs/homograph-ru/best"}`, or upload it, `hf upload owner/name runs/homograph-ru/best .`, and give `{"ru": "owner/name"}`.
