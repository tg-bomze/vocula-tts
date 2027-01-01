# ONNX export

`onnx.py` turns a checkpoint into graphs, `runtime.py` speaks with them without torch, `quantize.py` makes the int8 version (`vocula-export --int8`).

## `onnx.py`

`vocula-export`: checkpoint → ONNX graphs and the `vocula.json` descriptor.

- `plan.onnx` — phoneme and syllable rate, once per phrase: text tensors (batch 1, any lengths) → encoder states, condition vector, integer durations, per-frame prosody and F0. The CFM Euler loop is unrolled to `cfg.model.cfm_steps` steps; planner noise, temperature, speed, controls and per-word unit prosody (`unit_prosody [1,U,3]`) are graph inputs. The graph takes lengths from input shapes. The `enhance` inference hygiene (soft F0 limit and minimum pauses) is an export constant (`vocula-export --enhance`), not an input: the graph does not branch; the value is written to `vocula.json`.
- `plan-question.onnx` — the same plan with the final rise of yes/no questions (`cfg.model.question_rise`), exported if the model has it. The rise costs another pass of the text part and more planner samples, and a graph does not branch, so the host takes this file only for the phrases that need it (`OnnxTTS.plan`).
- `render.onnx` — frame and sample rate, per chunk: a span of frames with margins → waveform. Span upsampling, convolutional decoder, heads and the renderer filter.
- Excitation (pulses and noise) is computed by the host — `vocula.export.runtime.excitation` (see `runtime.py` below for why). Chunk geometry (which frames and samples to feed) is defined by `runtime.render_feeds`.

Filter. STFT and iSTFT are built from `MatMul`, `Slice`, `Concat` and `Pad`: the opset 17 `STFT`/`DFT` operators are missing from some runtime builds (web, mobile), while matrix multiplication is available everywhere. The long harmonic window (600 = 25×24) uses a mixed-radix DFT decomposition — six times fewer multiplications than a direct DFT; the short noise window (120) uses a single matrix with no axis permutations (`DIRECT_DFT_MAX`). Matrices are not stored in the file: the graph holds window-length cosine and sine tables, and the matrices are gathered as `table[(k·n) mod W]`; the runtime folds this into constants at load time. Subframe geometry does not depend on chunk position: the graph receives frame parameters for `[start−m, end+m)` (repeating the edge frame beyond the phrase ends), so there is no branching at the edges.

Checks: `ALLOWED_OPS` is the full list of operators allowed in the graphs; `check_ops` fails on any other, so exotic operators cannot slip in unnoticed.

## `runtime.py`

Reference runtime for an exported model: numpy and onnxruntime only, no torch.

This is the template for WASM and mobile ports: everything the host must do is written here with plain arrays and takes four steps.

1. Text → `vocula.frontend` → "plan" graph inputs (`text_feeds`): one phrase, no padding.
2. The "plan" graph (`plan.onnx`) → encoder states, condition vector, integer durations, per-frame prosody and F0. Planner noise and temperature are graph inputs.
3. Excitation of the whole phrase (`excitation`) is computed here, not in the graph. Reasons: the renderer's counter-based generator mixes bits with shifts and xor in int64 (`BitShift` in ONNX is unsigned only, `BitwiseXor` appeared in opset 18 and is missing from some web builds), the phase accumulates in fixed-point integers, and the result itself is phrase state at the sample rate, which the host keeps between chunks anyway. In JS this is `Math.imul` for the hash and `BigInt` (or a pair of numbers) for the 2⁻⁴⁰ phase; about sixty lines.
4. The "render" graph (`render.onnx`) → waveform for the frame span `[start, end)`. It is stateless: the host slices prosody and excitation by the formulas in `render_feeds`, and the joined chunks equal full synthesis.

Numbers must match `vocula.model`: `excitation` mirrors `Renderer.excitation`, `text_feeds` mirrors `build_text_batch` (their modules pull in torch, hence the copies here). Excitation algorithm constants are duplicated; model parameters come from `vocula.json`.

The per-sentence loop (splitting before and after normalization) mirrors `vocula.infer.Synthesizer`.

Synthesis knobs (as in `Vocula.plan`): per-word prosody is the `unit_prosody [1,U,3]` input of the "plan" graph (`vocula.markup` builds the `^word` focus); `enhance` (soft F0 limit and minimum pauses) is an export-time constant stored in `vocula.json`.

Torch-free helpers shared by this runtime and `vocula.infer`: `FrontendCache` is an LRU of frontend phrases (it lives here rather than in `vocula.frontend` so that the frontend fingerprint does not change), `chunk_spans` gives growing streaming chunks, `prefetch` runs the frontend for upcoming phrases in a separate thread, `MAX_TEXT_CHARS` is the text limit for whole-text synthesis.

## `quantize.py`

Static int8 quantization of the exported graphs and a loss report.

QDQ format (`onnxruntime.quantization.quantize_static`): weights are int8, symmetric and per-channel for convolutions; activations are uint8 from the min and max seen in calibration. Calibration is fed a list of texts (by default the built-in sentences in the model's languages; for a real model better pass about a hundred validation phrases, `vocula-export --texts`): frontend → plan graph inputs; its float output and the excitation → render graph chunks.

What is quantized. Only `Conv`/`MatMul`/`Gemm` nodes with a constant weight, i.e. model layers. All the arithmetic around them (durations, F0 spline, upsampling) stays float: errors there cost frames, not fractions of a decibel. On top of that there are two exclusion lists matched by node name substring:

- `exclude` — nodes left untouched. By default, the DSP of the render graph (`/gains/`, `/harm/`, `/noise/`): DFT convolutions and the band matrix are exact math, 8 bits add audible noise there, and they hold no model weights. Envelope sharpening (`/sharpen/`, only in models with `env_sharpen` other than 1) is left in float for the same reason.
- `weights_only` — the weight is stored in int8 but activations stay float (the weight goes through `DequantizeLinear`). By default, the renderer head: its outputs are the log envelope, aperiodicity logit and phase; 8 bits over their joint range give steps of about 0.5 dB and up to 0.5 rad, while the layer itself is the largest matrix in the graph and its compression is worth keeping.

Report (`quantization.json` and the `int8` section of `vocula.json`): graph sizes before and after, counts of quantized and skipped nodes, and losses versus float: for the plan, the share of matching durations and the unit vector deviation; for the render (with the same float plan), signal-to-noise ratio and log-mel L1; plus end-to-end log-mel.

QAT is not part of this module. The hook point is the node list `quantizable_nodes` and the weight scheme (int8, symmetric, per-channel for `Conv`): fake-quant training must put observers on the same layers with the same scheme; then this same `quantize` yields a graph equal to the trained one, and activation calibration is replaced by learned ranges (`TensorQuantOverrides` in `extra_options` of `quantize_static`).
