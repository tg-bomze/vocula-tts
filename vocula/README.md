# The package

What the files are for. A folder has its own README with the details.

| Path | Inference | Training | What it is |
|---|:-:|:-:|---|
| `api.py` | ✓ | | `Vocula.load`, the entry point for code |
| `infer.py` | ✓ | | `Synthesizer` and `vocula-speak` |
| `engine.py` | ✓ | | the fast GPU engine (CUDA graphs) |
| `textpool.py` | ✓ | | sentences of a long text, a pool of frontend processes |
| `markup.py` | ✓ | | emphasis of a word, `^word` |
| `hub.py` | ✓ | ✓ | a model from a directory or from Hugging Face |
| `checkpoint.py` | ✓ | ✓ | saving and loading a model |
| `config.py` | ✓ | ✓ | all settings |
| `configs/` | | ✓ | the base config and the training presets |
| `symbols.py`, `types.py`, `units.py` | ✓ | ✓ | the token inventory, data structures, prosody units |
| [`model/`](model/README.md) | ✓ | ✓ | the network and the renderer |
| [`frontend/`](frontend/README.md) | ✓ | ✓ | text → tokens |
| [`lang/`](lang/README.md) | ✓ | ✓ | 17 languages, a folder each; more than half of all files |
| [`homograph/`](homograph/README.md) | ✓ | | the optional homograph model: reading and training it |
| [`data/`](data/README.md) | | ✓ | `vocula-prepare`: dataset → training data |
| [`train/`](train/README.md) | | ✓ | `vocula-train` |
| [`eval/`](eval/README.md) | | ✓ | `vocula-eval`: errors and speed |
| [`export/`](export/README.md) | ✓ | | `vocula-export` and synthesis on ONNX without torch |
| [`serve/`](serve/README.md) | ✓ | | the HTTP service |

A language that is not in `model.languages` is not used, but its folder must stay: the token numbers of a model are assigned in the order of the languages.

## `api.py`

Simple inference from code: one entry point over the torch and ONNX runtimes.

```python
from vocula import Vocula

tts = Vocula.load("path/or/owner/repo", device="cpu")  # torch or ONNX, by the directory contents
audio = tts.speak("Привет!", voice="F")  # float32 numpy array at tts.sample_rate
for chunk in tts.stream("Длинный текст…"):
    ...
tts.save("Привет!", "out.wav")
```

A model directory is either a checkpoint (`meta.json` + `model.safetensors`, written by `vocula-train`; synthesized by `vocula.infer.Synthesizer`) or an export (`vocula.json` + ONNX graphs, written by `vocula-export`; synthesized by `vocula.export.runtime.OnnxTTS`). A source that is not an existing path is a Hugging Face Hub repository `owner/name` or a directory inside one, `owner/name/sub/dir`, optionally `@revision` (`vocula.hub`). No synthesis logic lives here: options are passed to the runtime as they are.

## `infer.py`

`vocula-speak`: text → wav, and the `Synthesizer` class for code.

Text is split into sentences; each is synthesized separately with its own noise seed and joined with a short silence. A sentence's seed depends only on the global seed and the sentence text, so the same utterance sounds the same wherever it stands, and chunked streaming output equals the regular one. There is no global loudness normalization for the same reason: it needs the whole waveform.

Stress modes:

- default — `stress_mode="lite"`: normalization, stress placed by the frontend (dictionary, context homographs, `accent.onnx` for unknown words), the model reads the stress marks. The model's built-in accentor errs on homographs («всё возражения», «веретёна») and unknown words («каршёринг»), which the frontend marks correctly;
- "dictionary and model accentor" — `stress_mode="dict"`: the model accentor chooses for homographs and unknown words;
- "no dictionary" — `stress_mode="none"`: the model accentor places all stress;
- "stress-marked" — `stressed=True`: the text is already normalized and marked with "+" and "ё".

Sentence loop: splitting before and after normalization, recursive splitting of overly long ones (`vocula.textpool`).

Knobs on top of the plan: focus `^слово` (`vocula.markup`) — per-word unit prosody; `enhance` — soft F0 limit and minimum pauses, off by default. The `enhance` value is stored in `Synthesizer.enhance`: evaluation writes it to the report.

Speed and robustness:

- `speak` synthesizes the text's utterances in batches: by default 16 on CUDA and 4 on CPU, but at most `max_batch_tokens` padded tokens per batch; seeds are per-utterance, so the sound does not depend on batching up to float rounding (a batch sums convolutions in a different order, ~1e-8; in the rare case when a running sum of durations lies within that of a half frame, `round_durations` moves one frame between two neighboring tokens; the utterance length stays the same). A batch result is moved to the host in one transfer; all synthesis runs under `torch.inference_mode`;
- `engine="graph"` — the `vocula.engine.GraphEngine` engine (two stages, shape buckets, CUDA graphs);
- `compile="dsp" | "full"` — `torch.compile` (Inductor) of synthesis hot spots (`compile_model`); compatible with `engine="graph"`: Inductor kernels go into CUDA graphs;
- LRU of finished frontend utterances (`FrontendCache`) — here, not in the frontend;
- user dictionary (`userdict`, `vocula-speak --lexicon`);
- streaming: growing chunks (`chunk_growth`) and frontend for the next utterances in a separate thread (`prefetch_sentences`), both off by default;
- `max_text_chars` — text limit for whole-text synthesis; `write_wav_stream` — streaming write; on error the incomplete file is deleted;
- `vocula-speak --onnx DIR [--int8] [--threads N]` — the same CLI on the ONNX runtime.

## `engine.py`

Synthesis engine on CUDA graphs: two stages with static shapes (`vocula-speak --engine graph`).

At ~3M parameters, GPU synthesis is bound not by arithmetic but by kernel launches: the plan has many small operations (accentor, SMP, four CFM Euler steps, F0 spline). A CUDA graph records the whole kernel sequence once and then replays it in a single call. A graph requires static shapes and no host synchronization inside, so synthesis is cut where synchronization is unavoidable — at the frame count:

1. **Token stage** (`Vocula._plan_tokens`): text → stress, controls, unit vector, durations, `n_frames`. Inputs are padded to buckets along `T` (tokens), `W` (words), `C` (letters), `U` (units) and the batch; batch padding rows copy the first row.
2. One synchronization: `n_frames` to the host, frame bucket `F_b ≥ max(n_frames)`.
3. **Frame stage** (`Vocula._plan_frames` + `Vocula._render(plan, 0, F_b)`): upsampler weights, contours, excitation, decoder and filter — waveform `[B, F_b·hop]`.

Why padding does not change the sound: each batch row is computed independently of its neighbors and of the padding length along all axes; past the end of an utterance the excitation and waveform are zeros and contours hold the last frame. So the engine's output for each utterance equals `Vocula.synthesize` up to rounding, and the waveform tail past `n_frames` is zeros.

Synthesis options are per-utterance tensors: `speed`, `temperature`, controls (`NaN` — keep the predicted ones; exactly the same as omitting them) and per-word prosody (neutral rows `(1, 0, 0)` give a bit-identical plan). Option values are not baked into the graph, and utterances with different options go in one batch. Planner noise is drawn from an on-device counter generator (`counter_noise`) — no `torch.Generator` and no synchronizations.

Capture: warmup runs on a separate CUDA stream (the cuFFT plan and the allocator are created before capture); capture itself runs with the garbage collector disabled (it could free CUDA objects mid-capture) and in `thread_local` mode (CUDA calls from the frontend thread do not break capture). Token-stage graphs share one memory pool, frame-stage graphs (including the plan and the first stream chunk) another. A graph captured into a shared pool treats the working memory of earlier graphs as free: its outputs may land there. As long as a frame graph runs only after "its" token graph, this is safe; but a frame graph is shared across token shapes (below) and is replayed after token graphs captured later — in a single pool it would overwrite their outputs (`n_frames`, `dur`). Separate pools prevent this. `warm` captures graphs in advance for the needed batches and frame buckets; the example for a frame bucket is built so that the sum of durations fits the buffer (`fit_durations`).

Graph memory. Each captured graph costs ~8 MB outside the torch allocator (the executable graph) and holds its static inputs and outputs; under load with batches of varying shapes, graphs number in the hundreds (service: 150 graphs — 3.4 GB of VRAM versus 1 GB after warmup). Therefore:

- the frame-stage graph key is only batch, tokens, units and frames: the stage reads only `_FRAME_TEXT_KEYS` from the text batch and does not need `probs` (word axis) — word, letter and reading-variant buckets do not multiply the number of frame graphs;
- the waveform and F0 of all frame graphs are written to one shared buffer `[max_batch, max_frames·hop]` (`synthesize` copies its slice immediately) rather than to each graph's outputs: output memory does not grow with the number of graphs, and intermediate buffers return to the shared pool and are reused by subsequent captures;
- frame buckets can be geometric (`Buckets.frame_growth`): two to three times fewer steps at the cost of padding up to `frame_growth − 1` of the length.

An utterance longer than the last frame bucket (`Buckets.max_frames`) runs the frame stage without a graph with the exact frame count: the sound is the same as without the engine; splitting by clauses would change the prosody. Without CUDA (`graphs=False`) the engine runs the same two stages with buckets but no capture — this is how CPU tests check its logic.

## `textpool.py`

Text utterances for synthesis and a frontend process pool (no torch).

`split_utterances` splits one sentence into utterances no longer than the token limit (split after normalization and by clauses; the same as `Synthesizer.iter_sentences`).

`FrontendPool` parses the sentences of a long text in parallel, one process per core: the frontend is pure Python (normalizer, G2P, stress hypotheses, ~1 ms per utterance), so threads do not help it, and on GPU it lags behind synthesis many times over. Utterance order is preserved; the result is the same as parsing in one process (the frontend is deterministic). The user dictionary and the homograph models' choice are passed to the processes once at startup.

Process start. On Linux, `fork` right in the constructor (`start=True`): `Synthesizer` creates the pool before loading the model, while CUDA is untouched and there are no torch threads, so children get the already imported frontend and restart nothing (like `DataLoader` workers). Where `fork` is unavailable or unsafe (macOS), `spawn` is used: then the program's main module must be guarded by `if __name__ == "__main__"` (the usual `multiprocessing` rule).

## `markup.py`

Inline markup of input text outside the frontend: focus `^слово` and per-word prosody.

Focus is an inference-time prototype of logical stress without retraining: the F0 points of the highlighted word are raised by `FOCUS_SEMITONES` semitones, energy by `FOCUS_ENERGY` (log-RMS), duration by a factor of `FOCUS_DURATION` (at most `FOCUS_MAX_DURATION`). This is exactly the per-word prosody (`Vocula.plan(prosody=...)`, the `unit_prosody` input of the "plan" graph), assembled from the markup. There is no trainable focus label.

Why not in the frontend. Parsing in `vocula/frontend` would change the frontend fingerprint (prepared data and checkpoints would stop matching), and token parity requires that "^" never reach G2P: the sign is removed here, before normalization, and the utterance tokens are the same as for the text without it.

The sign goes before a letter (`^слово`, `^з+амок`); before a digit or after a letter it is not markup ("10^6", "x^2" read as before). Normalization may expand a word into several, and sentence splitting may move it into another utterance, so highlighted words are matched to the words of finished utterances by their spelling after normalization (`FocusTracker`), in order, with no assumptions about where the splitter cuts.

The module does without torch: the ONNX runtime uses it too.

## `hub.py`

Where a model comes from: a local directory or a Hugging Face Hub repository.

Every command and function that loads a model takes either of

- a directory (a checkpoint or a `vocula-export` export);
- `owner/name` — a Hub repository; `owner/name/sub/dir` — a directory inside one; `@revision` (branch, tag or commit) may follow: `owner/name@v1`.

A repository is downloaded once to the Hugging Face cache (`HF_HOME`); a private one needs `HF_TOKEN` or `hf auth login`. With `HF_HUB_OFFLINE=1` only the cache is used.

## `checkpoint.py`

Model checkpoint: a directory of four files.

- `model.safetensors` — weights (safetensors: no pickle, readable from any runtime);
- `config.json` — the full `Config`;
- `stats.json` — dataset `Stats` (unit vector normalization, speaker F0, controls);
- `meta.json` — format, step, frontend fingerprint, deploy flag, arbitrary `extra`.

A model is meaningless without its frontend: a different symbol set or different stress placement silently feeds it foreign tokens. Hence the frontend fingerprints (`vocula.frontend.fingerprint.stamp`) are written to `meta.json`. `load` refuses to proceed if the token contract (`frontend`) differs, unless explicitly allowed; a mismatch of the full file hash (`frontend_full`: normalizer, dictionaries — reading of text without "+") is only a warning.

Training state (optimizers, discriminators, sampler, counters) is the trainer's business: it puts its own files alongside. The deploy variant (`deploy=True`) is the same files without the `vocula.model.vocula.TRAIN_ONLY` modules; EMA weights are saved via `state`.

## `config.py`

Vocula configuration: audio, model, data, training.

Every variant of the model is switched on by a config field. A run is one YAML file:

```yaml
base: base.yaml             # a ready config from configs/, or a path (or a list) relative to this file
model:
  dec_attn_block: 5         # override only what changes
train:
  steps: 25000
```

Command-line overrides can be given on top of the YAML: `model.dec_dim=160 train.seed=2`.

## `symbols.py`

Vocula symbol tables: model tokens, accentor symbols, punctuation classes, languages.

The inventory is assembled from the language phonologies (`vocula/lang/<code>/phonology.py`, `PHONOLOGY`) in `index` order: special symbols and punctuation marks, then each language's phonemes and fillers. Accentor letters: special symbols, letters of the first language, punctuation marks, letters of the other languages. The order in all tables is part of the checkpoint contract: a new language gets the next `index` and is appended at the end; ids of existing symbols do not shift.

## `types.py`

Shared Vocula data structures — the contract between frontend, data, model and training.

Size notation:

```text
T — tokens (phonemes + special symbols + punctuation): <bos> ... <eos>
K — stress hypotheses per word (``ModelConfig.max_cand``)
W — phonetic words (host + clitics; separated in tokens by <sp> or a punctuation mark)
C — letters for the accentor
U — prosody units (syllables or phonemes — ``ModelConfig.plan_unit``)
F — frames (93.75 Hz), N = F·hop — samples
B — batch
```

## `units.py`

Prosody units: layout, targets from audio, utterance controls and the inverse path.

A unit is a syllable (`plan_unit="syllable"`) or a phoneme (`"phoneme"`). The module does two things:

- numpy, one utterance at a time: `build_layout` (which tokens are in which unit, who carries a pause), `unit_targets` (a `Y_DIM` vector per unit from the alignment, F0 and energy), `phrase_controls` (six utterance scalars) and `compute_stats` (dataset normalization);
- torch, batched: the inverse path from the unit vector to token durations and per-frame F0 and energy contours. Everything is vectorized and independent of batch padding.

Time. Frame `j` occupies the interval `[j, j+1)`, its center is `j + 0.5`. A token of duration `d` occupies `[start, start + d)`. F0 spline points sit in the nucleus `[a, b)` at positions `a + (b - a)·ANCHOR_POS`; targets are read from the measured contour at the same positions, and the contour is reconstructed at frame centers — so the forward and inverse paths agree.

The PCHIP formulas (Fritsch–Carlson, including end-point derivatives) reproduce `scipy.interpolate.PchipInterpolator`.

Synthesis knobs on top of the plan (inference only, training never sees them):

- `prosody_offsets` — per-word prosody (duration factor, F0 shift in semitones, log-RMS shift) as an offset to the unit vector;
- `soft_limit_f0` — soft F0 limit with a tanh knee at the speaker quantiles;
- `pause_floor` — minimum pauses at punctuation marks.

The F0 limit is computed in semitones from the speaker quantiles, not in fixed hertz.
