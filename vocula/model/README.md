# Model

`Vocula` is assembled in `vocula.py` from the parts below; every variant is switched on by a field of `ModelConfig` in [config.py](../config.py). Import the modules directly, the package re-exports nothing.

## `vocula.py`

Model assembly: `Vocula` for training (`forward`), synthesis and streaming rendering.

Frequency pyramid: the accentor and encoder run at the phoneme rate, the planner at the syllable rate, only the conv decoder and linear filter heads at the frame rate, and parameter-free DSP at the sample rate. Everything that depends on the whole phrase (stress, controls, durations, F0 contour, excitation) is computed once in `plan`; `render` turns any frame span into a waveform without state, so full synthesis is just `render(plan, 0, F)`, and chunks with margins give the same waveform.

Three modes of one graph:

- `forward`: paired training step; durations come from alignment, decoder prosody is the truth or the truth refined by the planner after partial noising (teacher forcing);
- `unpaired`: a step only for the GAN and critics; full planner sample, own durations;
- `plan` / `render` / `synthesize` / `stream`: inference.

Gradient: prosody (F0, energy, residual, creak, jitter) enters the decoder detached. Otherwise the reconstruction loss would turn the F0 residual and creak into a hidden channel to the decoder, while they drive the excitation and must mean what they mean. The F0 residual learns only from the F0 loss, creak and jitter only through the excitation, the unit vector only from the planner loss.

## `text.py`

Phoneme stage of the model: accentor and SMP embedding, phoneme encoder, controls.

Steps 1–5. Call order in `Vocula`:

```python
h_c, s, y = accentor(batch["chars"], batch["n_chars"])  # smp != "off"
scores = hypothesis_scores(s, y, batch["cand_char"], batch["cand_yo"], batch["n_cand"])
P = hypothesis_probs(scores, batch["label"], batch["given"], batch["n_cand"], hard=...)
x, stress_exp = embedding(batch, P, h_c)  # smp == "off": embedding(batch)
h = encoder(x, length_mask(batch["n_tokens"], x.shape[1]))
c = controls.embed(batch["controls"], batch["speaker"], drop=...)  # or controls.predict(h)
```

The key SMP property: if `P` is one-hot on the reference hypothesis, the embedding is bit-identical to the non-SMP input `E[ids] + stress·e_stress`. So stress marks ("+", dictionary) are a special case of the same path, not a separate model branch.

Everything here runs at the letter and phoneme rates, so whole-phrase operations (the accentor's full attention, word and phrase means) are allowed: they never reach the frame rate.

## `planner.py`

Prosody planner at the unit rate: syllables or phonemes.

Call order in `Vocula`:

```python
g = planner.condition(h, stress_exp, batch, c)  # [B,U,plan_dim]
loss, logs = planner.loss(g, batch["unit_y"], batch["unit_mask"], batch["n_units"])
y = planner.refine(g, batch["unit_y"], batch["n_units"], t0=t0, known_mask=dur_dims)  # training
y = planner.sample(g, batch["n_units"], temperature=0.0)  # sampling
logits = planner.share_logits(h, g, batch)  # → vocula.units.token_durations
micro = planner.micro(h, g, batch)  # F0 residual, creak and jitter logits
```

Why a generative head. One text admits many valid intonations. Regression answers with a single point between them: a flat contour that does not occur in the data (oversmoothing, treated with the pitch-spread correction). Flow matching learns the whole conditional distribution of the unit vector; "temperature 0" is the deterministic image of zero noise, i.e. the middle variant without randomness. Regression is `plan_head="reg"`.

The velocity field is a per-unit MLP, but it also receives the noisy vectors of `cfm_context` neighboring units. Without them the noise of adjacent syllables is independent and samples at temperature > 0 jitter from syllable to syllable; with neighbors the flow is joint, and over `cfm_steps` steps the coupling spreads by as many units in each direction.

Everything here runs at the syllable and phoneme rates: whole-phrase operations (full attention, per-phrase std) are allowed and never reach the frame rate.

The pitch-spread correction (matching the phrase F0 spread) is computed on unit F0 points, not on frames.

## `question.py`

Question intonation at synthesis (`cfg.model.question_rise`).

A small planner averages the melodies of its data, and yes/no questions, told from statements by intonation alone, come out flat. The planner still knows which way a question differs from a statement, so its velocity field is extrapolated from the same phrase read as a statement: `v = v_statement + w·(v_question − v_statement)`, F0 points only.

One `w` for all phrases overshoots some and leaves others flat. Here it is chosen per phrase: the plan is sampled at every weight of `WEIGHTS`, and two neighbors are mixed so that the tone on the last stressed unit stands about `question_rise` semitones above the phrase before it. A phrase that already rises that much keeps its plan bit for bit. Everything runs at the unit rate, before frames, so streaming does not change.

Where the language names the word a question asks about (`batch["focus"]`, `cfg.model.question_focus`), the tone rises there instead: `raise_focus`. A question with a question word gets its peak on that word, but only when the whole phrase would otherwise stay flat (`cfg.model.question_word`, `raise_word`).

## `acoustic.py`

Frame-rate stage before the renderer: Gaussian upsampling, position features, decoder.

Steps 8–9. Call order in `Vocula`:

```python
w = upsampler.weights(h, dur, n_tokens, F)  # [B, F, T]
frames, feats, frame_mask = upsampler(h, dur, n_tokens, F, pause=tok_unit < 0, weights=w)
micro_f = upsampler.upsample_values(micro, w)  # F0 residual, creak, jitter
prosody = torch.stack([f0, energy, residual, creak, jitter], -1)  # PROSODY_NAMES order
h_f = decoder(frames, feats, prosody, frame_mask, c)  # [B, F, dec_dim]
```

Time is as in `vocula.units`: frame `f` spans `[f, f+1)` with center `f + 0.5`; a token of duration `d` spans `[begin, begin + d)`.

Streaming. The upsampler computes each frame independently of the others (`start`/`end`), and the decoder has a finite field (`receptive_field` frames per side), so chunk `[start, end)` is:

```python
lo, hi = decoder.window(start, end, F)  # margins clipped at edges
w = upsampler.weights(h, dur, n_tokens, F, start=lo, end=hi)
frames, feats, frame_mask = upsampler(
    h, dur, n_tokens, F, start=lo, end=hi, pause=tok_unit < 0, weights=w
)
h_f = decoder.decode_range(frames, feats, prosody[:, lo:hi], frame_mask, c, start, end, offset=lo)
```

which matches a slice of the full pass: exactly on the conv path, up to float rounding with the attention block. At the frame rate there is only Conv1d, Linear, GELU and per-frame norms.

## `renderer.py`

Renderer: linear heads and parameter-free DSP.

Scheme. The excitation (pulse train and noise) is built for the whole phrase at once from phoneme-rate F0, creak and jitter; the decoder does not affect it. Through its heads the decoder sets only a per-frame filter: power envelope `E`, aperiodicity `a` and phase rotation. Then

```text
harmonics:  STFT(pulses; 25 ms window) · sqrt(E·(1−a)) · e^{iφ} → iSTFT
noise:      STFT(noise;  5 ms window)  · sqrt(M·(E·a))           → iSTFT
```

Both excitations have unit power, so the output power spectrum equals `E` by construction, and `a` only splits that energy between branches: harmonics cannot "steal" noise energy.

Units: `E = 1` on all bins ↔ unit-variance output (full scale). `M` is a fixed 301 → 61 bin matrix (not a parameter); it preserves both a flat envelope and total power.

Time grid. Frame `f` is samples `[f·hop, (f+1)·hop)`; head values refer to its center `f·hop + hop/2`. STFT subframe `j` is a window peaking at sample `j·sub_hop`; gains and phase are linearly interpolated between frame centers, and the edge frame is held past the phrase edges.

Streaming. The full render is defined as filtering the excitation zero-padded past the phrase edges, with iSTFT normalized by the *periodic* sum of squared windows (as if subframes went on forever). A sample depends only on the subframes whose windows cover it, so `filter(start, end)` is stateless and matches a slice of the full render. The caller needs `margin_frames` frames of parameters on each side of the chunk.

The pulse train is a closed-form sum of harmonics `cos(kθ)` below 0.47·sr (Dirichlet kernel). Why not place impulses on samples: the closed form gives an ideal band-limited impulse whose position is set by a continuous phase (sub-sample precision), with no aliasing at all, at a cost of two sines per sample for any number of harmonics. With linear fractional placement, by contrast, the frequency response depends on the impulse position between samples: upper harmonics get modulated and inharmonic components appear next to them.

Details:

- the closed-form impulse with a fractional top harmonic is computed in single precision (phase accumulates in integers); power normalization is exact;
- per-bin phase rotation, 5 ms noise window, creaky excitation;
- noise is a hashed 32-bit counter (stateless: a chunk does not depend on its neighbors);
- noise AM by pulse phase (`(1 + d·cos θ)/sqrt(1 + d²/2)`) and the raised-cosine aperiodicity ramp at 3.5–6.5 kHz are not inference-time patches on top of the vocoder but a learned AM depth and an initial head bias.

## `layers.py`

Shared neural network layers of Vocula.

Conventions for all layers:

- tensors are channel-last `[B, L, D]`; the mask is `bool [B, L]`, `True` = real element (`None` means no padding, e.g. a chunk during streaming rendering);
- output on padding is zeroed, and input values on padding do not affect the result;
- no statistics over time: only per-channel LayerNorm and finite-field operations. So a chunk with `receptive_field`-wide margins gives the same result as the whole phrase. The exception is `TransformerBlock`/`SelfAttention` (full attention): they are for the syllable and letter rates and must not be used at the frame rate;
- `torch` only; every operation exports to ONNX (Conv, MatMul, Softmax, Where, Pad).

Attention positions are rotary. Why rotary rather than a learned distance bias: the bias `b[i-j]` does not depend on content, so a query cannot choose a distance itself ("the vowel two symbols to the left"); rotary can, adds no parameters and depends only on the position difference, so shifting the phrase changes nothing.

## `count.py`

Parameter accounting and compute estimates per frequency level (CLI `vocula-params`).

The model budget is not just the parameter count but also how often each parameter runs (the "frequency pyramid"): an encoder parameter is touched ~12 times per second of speech, a decoder parameter ~94 times. The MAC/s table makes this explicit and keeps size changes from silently moving compute to the frame rate.

The MAC estimate is analytic, from weight shapes: a linear layer or convolution does as many multiplications per position as its weight has elements; attention adds the "query × key" and "weights × value" products. Norms, activations and lookup embeddings are not counted. The parameter-free renderer DSP is estimated from FFT sizes. This is a yardstick for comparing configs with each other, not a speed measurement.
