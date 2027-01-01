# Service

`vocula-serve` is an HTTP service compatible with the OpenAI speech API. The docker files and the settings are in [`serve/`](../serve), the code is in `vocula/serve`.

## Running

Without docker (`ffmpeg` is needed for mp3, opus, aac and flac):

```bash
pip install "vocula[serve]"
MODEL_PATH=owner/name vocula-serve     # or a checkpoint directory
```

With docker, go to `serve/`, copy `.env.example` to `.env`, set `MODEL_PATH` (a directory on the host) or `MODEL_REPO` (a Hugging Face repository) and start:

```bash
cd serve
cp .env.example .env
docker compose up -d --build
docker compose logs -f tts
```

**GPU.** Install the NVIDIA Container Toolkit and add this line to `serve/.env`; the commands stay the same:

```bash
COMPOSE_FILE=docker-compose.yml:docker-compose.gpu.yml
```

The first start on a GPU compiles kernels for 7–15 minutes, depending on the CPU; they are kept in a volume, later starts are faster. `COMPILE=off` skips this at the cost of speed.

The container runs as user 1000, so the model directory must be readable for this user. A cache volume created by an older image belongs to root: remove it with `docker compose down -v`, it only holds compiled kernels and downloads.

All settings with their defaults are described in [`serve/.env.example`](../serve/.env.example): the key, the default voice, the number of processes, batching, stream chunks. The defaults choose the fast path for the machine themselves.

## Pronunciation

- `LEXICON=names.txt` is a file with your own readings of names and rare words, `word=read+ing` per line, see [languages.md](languages.md#names-and-rare-words).
- `VOCULA_HOMOGRAPHS` switches on a homograph model for a language: `ru`, `ru=large`, `ru=DIRECTORY` or `ru=owner/name`. Without it homographs get their usual reading, see [homographs.md](homographs.md#switching-it-on).

In docker the files must be visible inside the container: `DICTIONARIES_DIR` on the host is mounted as `/dictionaries`, `HOMOGRAPHS_DIR` as `/homographs`. For example, in `serve/.env`:

```bash
DICTIONARIES_DIR=./dictionaries
LEXICON=/dictionaries/names.txt
HOMOGRAPHS_DIR=../runs/homograph-ru/best
VOCULA_HOMOGRAPHS=ru=/homographs
```

## Requests

```bash
curl http://localhost:8000/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"model": "vocula", "input": "Привет! Как дела?", "voice": "masha", "response_format": "mp3"}' \
  -o out.mp3
```

| Field | Meaning |
|---|---|
| `input` | the text, with `+` and `^` markup if needed |
| `voice` | a voice name or index; an unknown name gives the default voice |
| `response_format` | `mp3`, `opus`, `aac`, `flac`, `wav`, `pcm` |
| `speed` | 0.25 to 4 |
| `stream_format` | `audio` streams the bytes, `sse` sends events; without it the whole file is returned |
| `language` | code of one of the model's languages; by default the model's own or detected |
| `temperature`, `seed` | variety of the intonation; with temperature 0 (the default) a text is always read the same way |
| `controls` | shifts of tempo and intonation, e.g. `{"tempo": 0.5}` |
| `stressed` | the text is already normalized and marked with `+` |
| `stress_mode` | `lite` (default): the frontend places the stress; `dict`: the model decides on homographs and unknown words; `none`: the model decides everywhere |
| `focus` | `false` leaves `^` in the text unparsed |

Also available: `GET /v1/models`, `GET /v1/audio/voices`, `GET /health`. With `API_KEY` set, requests need the header `Authorization: Bearer <key>`. Without it the service is open to everyone who can reach the port: docker publishes the port on this machine only until you set `HOST_BIND=0.0.0.0`, and without docker the same setting is `HOST`.

A service process works on at most `MAX_REQUESTS` synthesis requests at once (512 by default); the next ones get the status 503 with `Retry-After`. `GET /health` also answers 503 when the service can no longer synthesize. If synthesis fails in the middle of a stream, `sse` sends an event of type `error` instead of `speech.audio.done`, and with `audio` the connection is cut.

## Speed

Measured on 16 cores of an Intel Xeon (Ice Lake) and an NVIDIA RTX 4090 with `vocula.serve.bench`: 1000 different statements of about 4 seconds, the text cache off, the client on the same machine. Throughput is seconds of audio made per second (×), times are medians.

| Setup | Requests at once | Throughput | Whole answer | Throughput, streaming | First byte, streaming |
|---|---|---|---|---|---|
| CPU, default (`WORKERS=1`, 4 threads) | 1 | 64× | 56 ms | 39× | 45 ms |
| | 16 | 82× | 702 ms | 40× | 296 ms |
| | 64 | 81× | 2.6 s | 39× | 1.5 s |
| CPU, `WORKERS=16 TORCH_THREADS=1` | 1 | 43× | 80 ms | 29× | 95 ms |
| | 16 | 338× | 131 ms | 229× | 107 ms |
| | 64 | 476× | 389 ms | 393× | 169 ms |
| RTX 4090, default (`WORKERS=3`) | 1 | 268× | 10 ms | 64× | 18 ms |
| | 32 | 2128× | 51 ms | 426× | 92 ms |
| | 64 | 2760× | 83 ms | 430× | 134 ms |
| | 128 | 3049× | 144 ms | 423× | 249 ms |
| | 256 | 3008× | 303 ms | 420× | 581 ms |

- **On a CPU under load** set `WORKERS` to the number of cores and `TORCH_THREADS=1`: one request takes a little longer, but the machine does six times more. For single requests keep the defaults. More than 4 threads per process do not help.
- **Text passes.** `TEXT_PASSES=2` or `1` limits how many times the model may read the text of a phrase (4 by default). Synthesis gets a little faster, stress marks are followed a little less, and with `1` the tone at the end of yes/no questions is not raised.
- **Streams** are synthesized one by one, whole phrases in batches. So on a GPU ask for a stream only when the first byte matters.

Your own numbers:

```bash
python -m vocula.serve.bench --url http://localhost:8000 --concurrency 1 16 64 --requests 500 --texts phrases.txt
python -m vocula.serve.bench --url http://localhost:8000 --concurrency 1 16 64 --requests 500 --texts phrases.txt --stream
```

Without `--texts` the bench speaks a few built-in sentences in the language of the model; `--language es` picks another one of its languages.

## Voice adapters

A voice trained with `voice/adapter.yaml` can be served on top of its base: set `ADAPTER_PATH` (or `ADAPTER_REPO`) next to `MODEL_PATH`. The base must be the one the adapter was trained on.

```bash
# a compact adapter, about 0.4 MB
vocula-adapter --base BASE --adapter ADAPTER --out my-adapter
# or a standalone model with the adapter built in
vocula-adapter --merge --base BASE --adapter ADAPTER --out my-voice
```
