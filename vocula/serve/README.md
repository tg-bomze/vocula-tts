# Service

How to run the service and call it is in [docs/service.md](../../docs/service.md); this page describes how the code works.

## `__main__.py`

Entry point: `vocula-serve` or `python -m vocula.serve` (settings from the environment, see `serve/.env.example`).

The model is created before uvicorn: frontend processes are forked while the process has neither CUDA nor server threads. `WORKERS=N` runs N such processes on one GPU (`server.py`).

## `server.py`

Service processes: one (`WORKERS=1`) or several on one GPU.

Under load with short requests a single process is bound not by the GPU but by its own GIL: HTTP, batch assembly and responses run in one interpreter (the GPU is ~45% busy). Several processes — each with its own model, graphs and frontend pool — listen on one port with `SO_REUSEPORT`, and the kernel distributes connections. Single-request latency is the same, throughput grows.

Open streams get 8 seconds to finish after a stop signal, then they are cut: docker kills a container after 10.

Processes are started with `spawn`: they have neither CUDA nor parent threads, so each one's frontend pool starts by forking, as in single-process mode. The parent only waits: if one process dies it stops the rest (docker restarts the container); `SIGTERM`/`SIGINT` are forwarded.

## `app.py`

HTTP API compatible with OpenAI `POST /v1/audio/speech`.

The request is the same as OpenAI's: `model` (any name), `input`, `voice`, `response_format` (`mp3` by default, `opus`, `aac`, `flac`, `wav`, `pcm` — s16le 24 kHz mono, as in OpenAI), `speed` (0.25–4), `instructions` (ignored), `stream_format`:

- none — whole-text synthesis (the request's sentences join shared batches with other requests), the response is a file;
- `audio` — a byte stream in the format as synthesis goes (first chunk of a sentence ~6 ms on GPU);
- `sse` — `speech.audio.delta` (base64) and `speech.audio.done` events; after a synthesis error an `error` event instead of `speech.audio.done`.

Vocula extensions: `temperature`, `seed`, `controls` ({name: z}), `stressed` (the text carries «+» stress marks), `stress_mode`, `focus` (`^word` markup), `language` (a code of one of the model's languages, others give 400; `auto` by default). The voice is a speaker name, its index, or an unknown name (`alloy` etc.) → the default voice (`STRICT_VOICE=1` gives 400). Also: `GET /v1/models`, `GET /v1/audio/voices`, `GET /health`. `/health` answers 503 with `"status": "failed"` when the batch thread has stopped or new text processes keep dying.

## `guard.py`

Checks before a request reaches the application, for the paths under `/v1/`: the key `API_KEY` (header `Authorization: Bearer …`; empty means no check), the number of synthesis requests in progress (`MAX_REQUESTS`, 503 above it) and the size of the body (`Settings.max_body_bytes`, 413 above it). FastAPI reads and parses the body before its own dependencies run, so the key is checked here, before the body is read. It is a plain ASGI middleware: the framework's base class would buffer streams.

## `engine.py`

Service synthesis: one `Synthesizer` per process, batches of sentences from different requests, streaming.

- With `frontend_workers` the frontend (text → sentences) runs in a process pool (`vocula.textpool`) for every request, even a single sentence: pure-Python frontend work in the main process would hold the GIL and slow the synthesis thread. A stream sends its sentences there a few at a time (`STREAM_AHEAD`), so a long text does not fill the queue, and takes repeated ones from a cache (`ParsedCache`). Without the pool it runs in the request thread (the cache is thread-safe). If a text process dies, the requests it was parsing fail and the next one starts new processes.
- Whole-text synthesis goes through `Batcher`: one thread takes all waiting requests from the queue, packs their sentences into shared batches (for equal voice, speed, temperature and controls) and hands the waveforms back. A sentence's seed depends only on its text (`sentence_seed`), so the audio does not depend on which requests share its batch. When there are more sentences than one batch holds, each batch takes its own turn at the model, so a long text does not stop the streams.
- Streaming parses the text outside the model's turn and gives each sentence to `Synthesizer.stream_utterance` (on GPU the plan and the first chunk of a sentence run as CUDA graphs); the result is the same as `Synthesizer.stream`. Streams and batches take turns at the model chunk by chunk in the order of arrival, under a lock on GPU (`FairLock`) and in one model thread on CPU. A stream sentence's plan is copied before the first chunk is returned (`GraphEngine.stream`), so interleaving is safe.

## `audio.py`

Audio in OpenAI `/v1/audio/speech` formats: `pcm` (s16le, mono), `wav`, while `mp3`, `opus` (in ogg), `aac` (adts) and `flac` go through ffmpeg (whole and streamed).

## `config.py`

Service settings from the environment (`serve/.env` in docker).

## `voice.py`

Service model: the base model and, optionally, a voice adapter on top of it.

A voice adapter (`voice/adapter.yaml`, `full`, `timbre`) is fine-tuning of the base model in which only part of the weights is trained: voice rows (`SPEAKER_TABLES`), controls, AdaLN projections, `decoder.cond_proj` and the `dur_scale` duration calibration. The trainer saves the whole model, so an adapter directory weighs as much as the base model (~12 MB), although only ~0.4 MB of it is its own (~109k parameters for the `adapter` preset).

`load_model(base, adapter)` takes only the adapter's own weights from the adapter (the `train.trainable` / `train.freeze` patterns of its config, voice tables, `dur_scale`, tensors of a different shape) and the rest from the base model. The config and `Stats` come from the adapter (its voice list and their F0 medians). If the remaining weights of a full adapter differ from the base model, the adapter was trained on another base model: the voice may sound different than in training, and a warning is logged (`mismatch`).

`extract` saves a compact adapter: a checkpoint directory with only the adapter weights (`meta.json: adapter`) — `vocula-adapter --base B --adapter A --out DIR`. It holds a fingerprint of the remaining base model weights (`base_hash`, sha256): with another base model it gives the same warning as a full adapter.

`merge` builds the adapter into the base model and saves a standalone checkpoint with only the adapter's voices — `vocula-adapter --merge --base B --adapter A --out DIR`: it is loaded and served like any checkpoint (`Vocula.load`, `vocula-speak`, `MODEL_PATH` without `ADAPTER_PATH`) and synthesizes the same as the base with the adapter.

## `bench.py`

Black-box service check: a single request, a stream (time to first byte) and a load test.

```bash
python -m vocula.serve.bench --url http://HOST:8000 [--key KEY] [--concurrency 1 8 32]
    [--requests 64] [--stream] [--format mp3] [--voice NAME] [--language CODE] [--texts phrases.txt]
    [--out sample.mp3]
```

Load: `--requests` requests over the phrases of `--texts` (one per line; by default the built-in sentences in the language of the model, which the bench learns from `/health`, or in `--language`) at each concurrency level: requests per second, xRT (seconds of audio per second), latency p50/p95. With `--stream` the requests are streams and the time to first byte under load is reported too. The client is async httpx with keep-alive in `--procs` processes (a single httpx process saturates its core already at ~64 connections); without httpx, urllib threads.
