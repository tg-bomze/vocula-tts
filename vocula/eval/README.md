# Evaluation

`vocula-eval` is `run.py`; the other modules are its metrics. What to run and how to read the report is in [docs/training.md](../../docs/training.md#evaluation).

## `run.py`

`vocula-eval`: what the model says and how fast — stress, CER, RTF.

The model reads the texts of each set; a phoneme recognizer (`data.aligner`) gives stress accuracy by audio. If a transcription service is configured (`STT_BASE_URL`, `STT_MODEL`, `STT_API_KEY` in the environment or `.env`, `vocula.eval.asr`), CER and WER are computed too.

Sets:

- dataset splits (`test`, `validation`, `homographs`) — stress-marked texts of the model's dataset for the evaluation voice: from the prepared dataset (`data.prepared_dir`), else from the source dataset (`data.dataset`, not downloaded); only the texts are read, not the audio;
- `--texts FILE …` — your own phrases, one per line, optionally followed by a tab and the same phrase written out in words (the CER reference; by default the normalizer writes it). A set is named after its file; lines with "+" stress marks form a separate `<name>_marked` set.

Marked phrases are read in three modes: `marked` — by the "+" marks, `plain` — without them (the model places stress), `plain_none` — without them and without the dictionary (accentor only); plus "obedience" — synthesis with one deliberately wrong mark. Phrases without marks are `plain` only.

Metrics per set and mode: `cer` (mean, failure share, WER, corpus CER; by category and language), `stress` (`audio` — by the phoneme recognizer, `text` — the accentor's choice against the marks), `homographs` (target word of the `homographs` split), `obedience`. With `--onnx DIR` the export is evaluated by the same protocol. Speed — `vocula.eval.rtf.benchmark`.

Output in `--out`: `results.json`, `details.jsonl` (recognized text, CER and WER of each phrase) and `summary.md`. A metric that lacks a model, service or data is an "n/a (reason)" string in its place; a failure of one metric does not stop the others.

## `asr.py`

CER and WER: a transcription service, text normalization, edit distance.

Speech recognition is not part of Vocula. `ServiceASR` calls any OpenAI-compatible `/audio/transcriptions` service; its address, model and key are `STT_BASE_URL`, `STT_MODEL` and `STT_API_KEY` in the environment or the nearest `.env` file (the environment wins). Without them evaluation runs and leaves CER out. The service needs no dependencies (HTTP via `urllib`); the key never appears in the recognizer name, in error messages or in the report. Any object with `name` and `transcribe` (`ASR`) works in its place.

The service gets the language of each phrase as a hint (`ServiceASR.for_language`); a phrase that mixes languages goes without one.

Text comparison: NFC, no U+0301 stress sign, lowercase, "ё" = "е", no "+" and no punctuation. The reference is already written out in words; in the hypothesis (`spell_numbers=True`) digits are expanded by the normalizer of the phrase language, and in a language written in Cyrillic Latin words ("email", "Bluetooth") are read as Cyrillic by the same rule as the reference, otherwise they give false errors. A third-party system can be scored with its own normalizer (`eval.normalizer`).

Besides the mean CER we compute WER, corpus CER/WER (total edits over total length) and CER without spaces, so merged words are not penalized. A failed batch does not break evaluation: it is recognized phrase by phrase, a failed phrase gets hypothesis `None`, and the summary has a `failed` counter.

## `normalizer.py`

Evaluation normalizer: written text → spoken words for CER references and ASR hypotheses.

`"vocula"` is the built-in normalizer: the module of the core language here, the frontend for phrases in other languages (`eval.asr.spoken`). Any other name is an import path to a module with `normalize(text)` and `latin(text)`: a system with its own normalizer is then scored without depending on differences between normalizers.

## `stress.py`

Stress accuracy: from audio (CTC scoring of hypotheses) and from text (accentor choice).

From audio. For a word with several stress hypotheses the frontend gives the tokens of each hypothesis (`var_ids`); vowel reduction makes them differ («з+амок» → z a m ə k, «зам+ок» → z ɐ m o k). The sentence with a hypothesis substituted is aligned to the emissions of a phoneme recognizer; the hypothesis with the best path wins. Three numbers:

- with "+": synthesis from stress-marked text, compared with the marks;
- without "+": synthesis from unmarked text (the system places stress), compared with the golden reference;
- obedience: synthesis with a deliberately WRONG stress mark; share of words where exactly that mark is heard.

Limitation: if a word's hypotheses map to identical recognizer labels (stress moves between non-reducing vowels: «+или» / «ил+и»), the audio cannot tell them apart. Such words count as "undecidable" and are excluded from accuracy; their number is always reported.

From text: the argmax of the hypothesis probabilities is turned back into text with "+" and compared with the reference marks word by word, so words are matched even where the phonetic words of the two encodings are grouped differently.

## `metrics.py`

Homographs: what a stress-aware synthesizer reads right or wrong — correct reading of the target word by the accentor's text and by audio.

## `rtf.py`

Speed: RTF on CPU and GPU, time to first audio, MAC/s.

- CPU: one sentence at a time (batch 1) with 1, 2 and 4 `torch` threads;
- GPU: batches of 1, 64 and 256 sentences if CUDA is available, otherwise "n/a (reason)";
- time to first audio: from text to the first chunk of 16, 32 and 64 frames (frontend, sentence plan and rendering of one chunk);
- MAC/s: analytic estimate by `vocula.model.count.estimate_macs` (machine-independent).

Each measurement is a warmup plus several repeats; the report holds the median. Without `--texts` the phrases are the built-in sentences in the model's languages (`frontend.samples`). RTF = synthesis time / audio duration, measured on the model without the frontend; the frontend is a separate row.

Fair speed comparison:

- `xrt_texts`: xRT (seconds of audio per second) of the whole text through `speak`: frontend, sentence batches (batches 1/4/16 pick the CPU default);
- `stream_long`: a long text (all sentences joined) streamed: first audio and RTF with fixed and growing chunks;
- `gpu_graph_rtf`: like `gpu_rtf`, but with the CUDA-graph engine (`vocula.engine`);
- `onnx_rtf` / `onnx_int8_rtf`: fp32 and int8 ONNX graphs (`--onnx DIR`), 1/2/4 threads;
- `baseline_rtf`: another system on the same texts, with its frontend (`benchmark(baseline=...)`: any object with `speak(text)` and `sample_rate`);
- `machine`: machine load (CPU load average, `nvidia-smi`); the CLI refuses to measure on a busy machine without `--force`;
- `frontend_profile`: cProfile of the frontend (`--profile-frontend`);
- `--compile dsp|full`: torch synthesizers with `torch.compile` (`infer.compile_model`); the report gets `compile`. ONNX and the third-party system are unaffected.

The frontend sentence cache (`Synthesizer.cache`) is cleared before every measurement that includes the frontend: otherwise the repeats would measure the cache, not the frontend.

## `listen.py`

HTML page for listening to validation samples across training steps.

```bash
python -m vocula.eval.listen RUN [RUN ...] [--out listen.html] [--title T]
```

The trainer (`train.samples` > 0) writes the step's phrases and their WAVs (`raw`, `ema`, `raw-plain`, `ema-plain`) to `<run>/samples/step-XXXXXXX/index.json`, and the speaker recordings to `<run>/samples/reference/` (`vocula.train.samples`). The page has one tab per run: rows are steps (the speaker recording first), columns are phrases, a cell holds the variant players; steps after the WSD cooldown starts are marked. With several runs there is also one tab per phrase: rows are steps, columns are runs (phrases matched by `id`), to compare runs at equal steps.

WAVs are not copied: the page links to them by relative paths, so put it next to the runs and serve the directory holding both the page and the runs, e.g. `python -m http.server 8777 --bind 127.0.0.1` and `ssh -N -L 8777:localhost:8777 <server>`.

The page: tabs, shared style, one player at a time. Standard library only.
