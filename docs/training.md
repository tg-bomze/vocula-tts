# Training

Everything is configured in YAML files on top of `base.yaml`. This file and the presets below come with the package ([`vocula/configs/`](../vocula/configs)): `--config` and `base:` take them by these names. Any field can be changed on the command line after the file as `section.key=value`; all fields are described in [`vocula/config.py`](../vocula/config.py). Training needs a GPU with CUDA; preparation also runs on a CPU, only slower.

| Preset | What it does | Data |
|---|---|---|
| `base.yaml` | trains a model from scratch, 120k steps | from an hour of speech, one voice or several |
| `warm/new-language.yaml` | adds a language to a trained model, the old voices stay | hours of speech in the new language plus sentences of the old ones |
| `voice/full.yaml` | a new voice on top of a trained model, all weights | the more the better, from tens of minutes |
| `voice/adapter.yaml` | a new voice, about 4% of the weights: a small add-on to the base | minutes |
| `voice/timbre.yaml` | a new voice from a sample, rhythm and intonation stay the base's | 10 seconds to 2 minutes |

## Data

The model learns from recordings and their texts, nothing else takes part in training. The result is as good as the dataset, so use one you are sure of:

- the text matches the speech word for word;
- the recordings are clean, 24 kHz or higher, without music, noise and echo;
- they are cut into phrases of 2 to 15 seconds;
- there are questions and exclamations among them, numbers, names, and all sounds of the language.

A model from scratch needs an hour of clean speech in one voice or more; more speech makes rare words and sounds more reliable. If you have less, start from a trained model, see [below](#on-top-of-a-trained-model): tens of minutes are enough to train all weights, minutes for an adapter.

`data.dataset` is a dataset in the usual Hugging Face format for speech: a Hub repository or a local directory. Two layouts work:

- audio files with a `metadata.csv` (or `.jsonl`) next to them (AudioFolder), where `file_name` is the path to the file; splits are the subdirectories `train/`, `validation/`, `test/`, without them everything is training data;
- parquet shards with the audio inside, as in Hub datasets.

Only the audio and the text are required:

```csv
file_name,text
wavs/0001.wav,"Hola, ¿qué tal?"
```

| Column | Required | Contents |
|---|---|---|
| `file_name` or `audio` | yes | the recording, any sample rate and format that libsndfile reads |
| `text` | yes | what is said; numbers, dates and common abbreviations may be left as they are |
| `text_stressed` | no | the same text with `+` before stressed vowels |
| `speaker` | no | the voice |
| `lang` | no | the language code of the row |
| `id`, `group_id` | no | the name of the clip; the same sentence read by several voices |

**Stress.** Without `text_stressed` the frontend places the stress itself, by its dictionary and rules. Marks are worth adding where it is wrong, homographs first; `python -m vocula.frontend --language es --text-only --input texts.txt` makes a draft to correct (for Russian add `--homographs ru`). Rows with and without marks can be mixed; in a marked row numbers must be written out as words.

**Speaker.** Without the column all recordings belong to one voice, the one in `data.voices`. In a dataset with several speakers the column is needed, and only the voices listed in `data.voices` are used.

**Language.** Without the column the language is `model.language`. The column is needed only when one dataset has several languages.

Common column names of other datasets (`transcription`, `sentence`, `client_id`…) are recognized, the rest can be mapped: `'data.columns={speaker: narrator}'`. Without a validation split, `data.val_ratio` of the training data is set aside.

### No recordings?

The dataset can also be made with another TTS: let it read your texts in one voice and save the clips with their texts in the format above. Any TTS of good quality whose license allows it will do, for example the open Qwen3-TTS, and so will your own voice and a microphone.

One hour, about 1,000 phrases of one voice, is enough to train from scratch. Mix the kinds of phrases: for example, half questions, a fifth exclamations, the rest statements, numbers, dates and names.

- **Check the clips.** Such models sometimes skip, repeat or mispronounce words, and a small model learns these mistakes. Run the clips through a speech recognizer you trust and drop those where the recognized text differs, or listen to them yourself: an hour of speech is not much.
- **Check the terms.** The license of the TTS must allow training on its output, and the owner of the voice must agree. Qwen3-TTS is under Apache 2.0; proprietary services often forbid it.

## Preparation

```bash
vocula-prepare --config runs/my.yaml --device cuda --workers 16
```

Preparation aligns phonemes with the audio, extracts pitch and energy, rejects bad clips and writes the reasons. The aligner is a multilingual phoneme recognizer (`data.aligner`) downloaded from Hugging Face. If it rejects much of a clean dataset as `weak_alignment` or `low_confidence`, it hears your language poorly: loosen `data.max_weak_phone_fraction` and `data.min_token_probability`. Listen to what was kept and rejected:

```bash
python -m vocula.data.listen data/my_voice --out listen --sample
```

Texts you keep for evaluation can be put into a directory given as `data.testsets` (`.txt` or `.tsv`): preparation and training warn if any of them occurs in the training data.

## From scratch

```bash
vocula-train --config runs/my.yaml --output runs/my --device cuda
vocula-train --output runs/my --resume     # continue after an interruption
```

A run directory holds the config, the log, TensorBoard files, audio samples of validation phrases and `ckpt/`. Pinned steps contain `deploy-ema/` and `deploy-raw/`, the model for synthesis without the training state. `python -m vocula.eval.listen runs/my --out listen.html` makes a page with the samples.

120k steps give a working model. A longer run with a stronger GAN sounds better:

```bash
vocula-train --config runs/my.yaml --output runs/my-long --device cuda --until 40000 \
  train.steps=240000 train.critic_start_frac=0.15 'train.keep_steps=[40000,120000,240000]'
vocula-train --output runs/my-long --resume --device cuda train.gan_ratio=6
```

## On top of a trained model

`--init-from` starts from the weights of another model, given as a full checkpoint `ckpt/<step>`. The `model` section must match it except for the languages and the voices.

**A new voice.** `model.speakers` is the new voice only; it starts from the base voices closest in pitch.

```bash
vocula-train --config voice/full.yaml --init-from runs/my/ckpt/step-0120000 \
  --output runs/voice --device cuda \
  'model.speakers=[new_voice]' 'data.voices=[new_voice]' data.prepared_dir=data/prepared/new_voice
```

If the base has languages other than the default `[ru, kk]`, repeat its `model.languages` and `model.language` here and in `vocula-prepare`.

**A new language.** `model.languages` grows up to the new language, `model.speakers` lists the new voices, the old ones are kept. New phonemes and letters start from the closest known ones. Keep sentences of the old languages in the data, or the model forgets them. A complete example is in [`warm/new-language.yaml`](../vocula/configs/warm/new-language.yaml).

**From a published model.** A `deploy-*` directory or a Hugging Face model has no discriminators, so they start from zero: add `train.gan_start=8000` and enough steps after it.

## Evaluation

```bash
vocula-eval --model runs/my/ckpt/step-0120000/deploy-ema --out results/my --device cuda
```

The report (`summary.md`, `results.json`) shows how accurately the stress is placed and how fast the model is; what could not be measured is marked "n/a" with the reason. Phrases come from the splits of your dataset (`--sets test validation`) or from your own files, one phrase per line (`--texts phrases.txt`).

## Publishing

Upload a `deploy-ema` directory or an ONNX export as is, and the model loads by the repository name everywhere a path is expected:

```bash
hf upload owner/name runs/my/ckpt/step-0120000/deploy-ema .
```
