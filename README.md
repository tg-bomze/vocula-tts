<p align="center">
  <img src="https://github.com/tg-bomze/vocula-tts/raw/main/assets/vocula_logo.jpg" alt="" width="840">
</p>

# Vocula

Vocula (Latin for "little voice") is a tiny text-to-speech model you can train on any language: about 3M parameters, 24 kHz sound, fast on a CPU. This repository is the whole tool: text frontend, data preparation, training, evaluation, ONNX export and an HTTP service with an OpenAI-compatible API.

- **Small and fast.** Syllables set the rhythm and melody, a light convolutional decoder works at the frame rate, and a parameter-free DSP renderer makes the waveform instead of a neural vocoder.
- **Streaming.** Audio comes in chunks that join into the same waveform as full synthesis.
- **Languages are plugins.** 17 languages have a ready text frontend (numbers, stress, pronunciation); a new one is a directory with three Python modules.
- **Control.** Stress marks (`+`), focus on a word (`^`), your own pronunciations, tempo and intonation.
- **Your voice.** Train from scratch, or fine-tune a trained model on hours, minutes or even seconds of speech.

## Trained models

| Model | Languages | Voice | Trained on |
|---|---|---|---|
| [`bomze/vocula-masha`](https://huggingface.co/bomze/vocula-masha) | Russian | masha | 4 hours of an actress from the [Dialogs](https://huggingface.co/datasets/langswap/dialogs-ru-emotional-conversations) corpus, from scratch |

Next to the voice there is a small Russian [homograph model](https://github.com/tg-bomze/vocula-tts/blob/main/docs/homographs.md) (5 MB), which picks the stress of words like «замок» from the sentence. It is in [`bomze/vocula-data`](https://huggingface.co/bomze/vocula-data) together with the dictionaries, works with any voice and is switched on with `homographs="ru"`.

For any other language you need recordings and a training run, see [Training](https://github.com/tg-bomze/vocula-tts#training).

## Installation

Python 3.11 or newer:

```bash
pip install vocula            # synthesis (torch or ONNX)
pip install "vocula[serve]"   # HTTP service
pip install "vocula[train]"   # data preparation and training
pip install "vocula[eval]"    # evaluation and ONNX export
```

To change the code, clone the repository and run `pip install -e ".[train,eval,serve,dev]"` in it.

Dictionaries are not part of the package. The frontend downloads what a language needs on first use into `~/.cache/vocula` (`VOCULA_DATA_DIR` changes the place), and `vocula-download en de` does it in advance.

## Synthesis

```python
from vocula import Vocula

tts = Vocula.load("bomze/vocula-masha")
audio = tts.speak("Привет! Как дела?")  # float32 numpy array, tts.sample_rate Hz
tts.save("Привет!", "out.wav")
for chunk in tts.stream("Длинный текст…", chunk_frames=32):
    ...
```

Or from the command line:

```bash
vocula-speak --model bomze/vocula-masha --text "Привет! Как дела?" --output out.wav
```

Markup in the text: `+` before a vowel sets the stress (`з+амок`), `^` before a word puts the focus on it (`^завтра`), `слово{f o n ˈe m}` gives the pronunciation in phonemes. Short scripts are in [`examples/`](https://github.com/tg-bomze/vocula-tts/tree/main/examples).

**Homographs.** Some words are read differently depending on the sentence: «замок» is a castle (`з+амок`) or a lock (`зам+ок`). By default such words get their usual reading. A small extra model that reads the sentence can choose instead; it is used only if you name the language, and the languages with a published model are in [`bomze/vocula-data`](https://huggingface.co/bomze/vocula-data), for now it is Russian:

```python
tts = Vocula.load("bomze/vocula-masha")  # without a homograph model
tts = Vocula.load("bomze/vocula-masha", homographs="ru")  # the default model for Russian, small
tts = Vocula.load("bomze/vocula-masha", homographs={"ru": "large"})  # another model for Russian

# the same small model by its path on Hugging Face; a local directory works too
tts = Vocula.load("bomze/vocula-masha", homographs={"ru": "bomze/vocula-data/ru/homograph-small"})
```

On the command line it is `--homographs ru` or `--homographs ru=large`. All the ways to choose a model and how to train one for your language: [docs/homographs.md](https://github.com/tg-bomze/vocula-tts/blob/main/docs/homographs.md).

**Names and rare words.** Your own readings go into `userdict={"vocula": "в+окула"}`, or into a file for `--lexicon`: [docs/languages.md](https://github.com/tg-bomze/vocula-tts/blob/main/docs/languages.md#names-and-rare-words).

**Text passes.** To follow the stress marks closely, the model may read the text of a phrase up to 4 times. This is the default; `text_passes=2` or `1` in `Vocula.load` (`--text-passes` on the command line and in `vocula-export`) makes synthesis a little faster.

**ONNX.** An export runs on onnxruntime:

```bash
vocula-export --model bomze/vocula-masha --out export/masha --int8
vocula-speak --onnx export/masha --int8 --threads 1 --text "Привет!" --output out.wav
```

The class `vocula.export.runtime.OnnxTTS` does not import torch, so a program that uses it directly starts faster and takes less memory.

## Languages

The text frontend is ready for these languages:

| Code | Language | Code | Language |
|---|---|---|---|
| `ru` | Russian | `pl` | Polish |
| `kk` | Kazakh | `en` | English (American) |
| `ky` | Kyrgyz | `de` | German |
| `uk` | Ukrainian | `nl` | Dutch |
| `be` | Belarusian | `fr` | French |
| `uz` | Uzbek | `pt` | Portuguese (Brazil) |
| `tr` | Turkish | `ptpt` | Portuguese (Portugal) |
| `es` | Spanish | `it` | Italian |
| `ko` | Korean | | |

A ready frontend turns text into phonemes; the sound comes from training on recordings of the language. To see what the frontend makes of a text: `python -m vocula.frontend --language es "Hola, ¿qué tal?"`.

How to choose the languages of a model, plug in a pronunciation dictionary or add a language that is not in the table: [docs/languages.md](https://github.com/tg-bomze/vocula-tts/blob/main/docs/languages.md).

## Training

Put your recordings into a directory with a `metadata.csv` (or take any dataset in the Hugging Face format):

```csv
file_name,text
wavs/0001.wav,Hola. ¿Qué tal?
```

Describe the run in a small config on top of the base one. `model.languages` is the list of the languages from the start of the inventory up to yours, `model.language` is the language of your texts:

```yaml
# runs/spanish.yaml
base: base.yaml
name: spanish
model:
  languages: [ru, kk, ky, uk, be, uz, tr, es]
  language: es
  speakers: [my_voice]
data:
  dataset: data/my_voice
  voices: [my_voice]
  prepared_dir: data/prepared/my_voice
```

Then prepare the data (phoneme alignment, pitch, quality checks), train and listen:

```bash
vocula-prepare --config runs/spanish.yaml --device cuda
vocula-train --config runs/spanish.yaml --output runs/spanish --device cuda
vocula-speak --model runs/spanish/ckpt/step-0120000/deploy-ema --text "Hola. ¿Qué tal?" --output out.wav
```

No recordings? Any good TTS can read the texts for you, and one hour of synthesized speech is enough to train a voice from scratch, see [docs/training.md](https://github.com/tg-bomze/vocula-tts/blob/main/docs/training.md#no-recordings).

Only `file_name` and `text` are required; the speaker, the language and stress marks are optional columns. Fine-tuning a trained model on a new voice or a new language needs far less data and time than training from scratch. All of this, the ready presets and evaluation are described in [docs/training.md](https://github.com/tg-bomze/vocula-tts/blob/main/docs/training.md).

## Service

`vocula-serve` answers `POST /v1/audio/speech` the way the OpenAI API does, on a CPU or a GPU:

```bash
MODEL_PATH=bomze/vocula-masha vocula-serve
```

or in docker, from the [`serve/`](https://github.com/tg-bomze/vocula-tts/tree/main/serve) directory of the repository:

```bash
cd serve
cp .env.example .env   # set MODEL_PATH (a directory) or MODEL_REPO (a Hugging Face repository)
docker compose up -d --build
```

```bash
curl http://localhost:8000/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"model": "vocula", "input": "Привет! Как дела?", "response_format": "mp3"}' -o out.mp3
```

GPU, streaming, request options and voice adapters: [docs/service.md](https://github.com/tg-bomze/vocula-tts/blob/main/docs/service.md).

## Speed

Measured on 16 cores of an Intel Xeon (Ice Lake) and an NVIDIA RTX 4090. The times are medians for a single request, throughput is seconds of audio made per second with many requests at once:

| Machine | Whole phrase | First byte, streaming | Peak throughput | Peak throughput, streaming |
|---|---|---|---|---|
| CPU, 1 process × 4 threads (default) | 56 ms | 45 ms | 82× | 40× |
| CPU, 16 processes × 1 thread | 80 ms | 95 ms | 476× | 393× |
| RTX 4090 (default) | 10 ms | 18 ms | 3049× | 430× |

On one thread of the same CPU, without the service:

| Phrase | PyTorch | ONNX |
|---|---|---|
| 1.9 s | 43 ms, 44× | 31 ms, 61× |
| 6 s | 91 ms, 66× | 72 ms, 83× |
| 10 s | 146 ms, 70× | 128 ms, 80× |

Numbers for each load and how to set the service up for it: [docs/service.md](https://github.com/tg-bomze/vocula-tts/blob/main/docs/service.md#speed).

## How the code works

Every folder of the package has a README about its files and the reasons behind them: start with [vocula/README.md](https://github.com/tg-bomze/vocula-tts/blob/main/vocula/README.md), and for the dataset see [vocula/data/README.md](https://github.com/tg-bomze/vocula-tts/blob/main/vocula/data/README.md).

## Limitations

- One voice per request, and no cloning from a sample at synthesis time: a new voice is a fine-tuning run.
- A model's languages are a prefix of the inventory, so adding one later means a fine-tuning run.

## License

MIT, see [LICENSE](https://github.com/tg-bomze/vocula-tts/blob/main/LICENSE). A few parts of the code are adapted from an Apache 2.0 project, and the dictionaries downloaded at run time keep their own licenses, listed in [NOTICE](https://github.com/tg-bomze/vocula-tts/blob/main/NOTICE). Trained models have licenses of their own: `bomze/vocula-masha` is under OpenRAIL, the license of the corpus it was trained on. Use someone's voice only with their consent.
