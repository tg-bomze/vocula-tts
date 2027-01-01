# Training

The commands are in [docs/training.md](../../docs/training.md), the settings are `TrainConfig` in [config.py](../config.py). This page describes how the code works. A minimal training run uses `cli`, `trainer`, `losses`, `schedule` and `discriminators`; `critics`, `samples` and the duration calibration are on in `base.yaml` and can be turned off there; `grow` and `voice` are needed to start from a trained model.

## `cli.py`

Training command line: `vocula-train`.

```bash
vocula-train --config base.yaml --output runs/base
vocula-train --config base.yaml train.lr=1e-4 --output runs/x --steps 60000
vocula-train --output runs/base --resume
vocula-train --config base.yaml --output runs/base --until 5000   # planned pause
vocula-train --config base.yaml --output runs/base --branch-budgets 25000,60000
vocula-train --config base.yaml --output runs/base-25k --steps 25000 --branch-from runs/base/ckpt/step-0021250
vocula-train --config base.yaml --output runs/base --resume --deadline 7.5 --stop-file runs/base/STOP # rented GPU: save and exit
vocula-train --config base.yaml --output runs/ft train.steps=6000 'train.freeze=[accentor, encoder, planner]' --init-from runs/base/ckpt/step-0120000 --resume
vocula-train --config base.yaml --output runs/x --profile-trace 9000:9005
```

The config with all overrides is written to `<output>/config.json`; `--resume` without `--config` reads it from there. Cooldown branches are described in `vocula.train.trainer`: `--branch-budgets` on the trunk pins the needed checkpoints, `--branch-from` with `--steps` starts a branch from such a checkpoint. `--init-from` together with `--resume`: if the run has already started it continues, otherwise it starts from the checkpoint weights.

`--deadline` (hours from start or an ISO 8601 moment; without a timezone it is local time) and `--stop-file` are not written to the config, so the trunk's and branches' `config.json` do not depend on the GPU rental.

## `trainer.py`

Vocula training loop: step, validation, checkpoints, WSD branches, profiling.

Step order: first a discriminator step, then the generator against frozen discriminators; the GAN gradient norm on the synthesized wave is scaled to `gan_ratio` of the reconstruction gradient norm on the same samples.

**Generator step.** Reconstruction (multi-resolution STFT, mel, outlier penalty), GAN and wave critics depend on the weights only through the wave, so their gradients w.r.t. the wave are computed once each (`autograd.grad`), summed with the balance factors and sent into the generator in a single backward pass via the surrogate `(wave · grad).sum()`. These are the same gradients as for the weighted sum of losses, but the spectral losses, discriminators and SSL model are back-propagated once rather than twice (the second pass would go to measuring norms). The remaining losses (mel head, F0, accentor, controls, planner, duration shares) are a plain sum.

**Critics** switch on at step `critic_start_frac·steps` and ramp up over `critic_ramp` steps from that point. The SSL critic and the stress critic act through the wave and are balanced like GAN (with their own cap `critic_scale_max`): the gradient norm of each over the whole wave is `gan_ratio·weights[critic_*]` of the reconstruction's. The monotony critic looks at the planner sample (not the wave) and enters with weight `weights["critic_monotony"]`; in a paired step the sample comes from a separate planner pass (`forward` returns decoder prosody without gradient), and the encoder does not learn from that pass.

**Unpaired passes** (`unpaired_frac`, from the critics' start; without critics — from `gan_start`): `Vocula.unpaired` uses its own durations and prosody; only adversarial terms, with the factors of the paired pass. The pass is added to a paired one with weight `unpaired_weight` and never makes a step of its own: gradient clipping would bring such a step to full length, and with nothing holding it to a recording the sound falls apart.

**AMP** (`train.amp`) is CUDA-only; the renderer, spectral losses and discriminator STFTs leave autocast to float32 on their own.

**Resuming.** All step randomness derives from `(seed, step, microbatch)` (`schedule.step_generator`); the global torch generator (dropout) and the sampler state are stored in the checkpoint. Resuming from step N reproduces an uninterrupted run.

**Checkpoints** in `<run>/ckpt`: `last` every `save_every` steps (written to a temporary directory and swapped in); `step-XXXXXXX` at `keep_steps` and at the end, with the `deploy-raw` and `deploy-ema` deliverables exported. The directory holds `vocula.checkpoint` files (raw weights) and `train.pt`: EMA, optimizers, discriminators, critics, sampler, RNG, counters.

**WSD branches.** `branch_from=<trunk checkpoint>` with `train.steps = B` runs the cooldown of a short budget `B` off a long run. The checkpoint must be taken at step `decay_start(B) = B − round(B·decay_frac)` (`schedule.trunk_steps`; the trunk keeps these steps in `keep_steps`), and the trunk itself must not be cooling down yet at that step. What is counted from what:

- LR is relative to the branch budget: steps `[decay_start(B), B)` go through the same cooldown as a run started directly with `B` steps (warmup and plateau do not depend on the budget);
- critics are relative to the branch too: `critic_start_frac·B` is below the branch step, so they switch on from the first branch step (with the ramp) and act only during the cooldown, the last `decay_frac` of the budget rather than `1 − critic_start_frac` as in an honest short run. This is the only difference between a branch and such a run; the stress detector is taken from the trunk;
- everything else is in absolute steps and continues as in the trunk: mel weight, GAN, teacher forcing, EMA, sampler and RNG, save and eval steps.

**Profiling**: `Trainer.profile` times the step by parts: data / generator forward / DSP and losses / discriminators and critics / backward and optimizer. `train(profile_trace=(A, B))` writes a torch.profiler trace of steps `A..B-1` of a real run: `<run>/profile.txt` (`step/*` sections in ms per step, top kernels) and `profile.json` (Chrome trace).

**Speed-ups and robustness**:

- discriminators run under their own autocast (`train.disc_amp`), the generator under `train.amp`; fused AdamW and TF32 matmuls on CUDA; weight_norm cache per pass of the judges (`parametrize.cached`, closed before their optimizer step); speedup options `disc_channels_last`, `compile_disc`, `compile_modules`;
- on CUDA the step does not wait for the GPU (`defer`): metrics accumulate on the device and are read with a single `tolist()` on the log step; the flag for non-finite losses and gradient norms accumulates there too and is checked before logging, eval, saving and stopping (a broken step does not reach a checkpoint but does reach the weights, so resume from the previous checkpoint); the step's random numbers are copied from pinned memory without waiting (`model.planner.host_to`);
- stopping by deadline and stop file (`train(deadline=..., stop_file=...)`): `last` is saved, a `stopped` event goes to the log, continue with `--resume`;
- `train.preload` keeps train features and text in memory before the start;
- `init_from` is fine-tuning: weights (and judges, if the source run passed `gan_start`) from a checkpoint, step 0, own schedule, `train.freeze` for frozen model parts. A base model with an older frontend inventory (fewer languages) grows its vocabulary tables by name (`train.grow`), `train.voice_extend` appends new voices to the base model's voices;
- deliverable with tempo correction (`train.calibrate_durations`), separate caps for GAN and critics with the share of steps "at cap" in the log, `critic_ramp`;
- `<run>/run.json` holds data fingerprints, row counts and versions at start; `resume` / `branch` / `init_from` events go to the log; with `train.samples`, audio of fixed validation phrases goes to `<run>/samples` and TensorBoard.

**Leakage** (`train.check_leakage`): before building the model, `vocula.data.leakage.check_training_sets` compares the train split of the main dataset and `data.extra_prepared` with held-out splits and `data.testsets` by normalized text; `data.leakage` decides: `error` refuses to start, `warn` prints a line to stderr and logs a `leakage` event, `ignore` stays silent. The result is written to `run.json`.

## `schedule.py`

Training schedules, EMA and seeds.

Everywhere `step` is the zero-based index of the step being run; "checkpoint of step N" is the state after N steps, and the next step to run has index N.

The LR schedule is WSD (warmup → stable → decay): warmup and plateau do not depend on the budget, and the cooldown takes the last `decay_frac` of the steps. So a short budget `B` comes almost for free from a long run: take its checkpoint at step `decay_start(B)` (still on the plateau) and train only the cooldown steps — see `trunk_steps` and `vocula.train.trainer`.

Schedules in absolute steps (warmup, GAN, mel weight decay, teacher forcing) are the same for the trunk and a branch; only the LR cooldown and the critics' start depend on the budget.

## `losses.py`

Vocula training losses: spectral, outlier, mel head, F0, HF statistics, crops, GAN balance.

The spectral part is a multi-resolution STFT (convergence + log-magnitude L1) and log-mel L1 on Slaney filters. For the GAN: matched waveform crops and balancing, where the GAN loss multiplier keeps its gradient norm at a fixed fraction of the reconstruction gradient. Outlier loss: only energy errors above 3 dB are penalized.

All spectral computations run in float32 with autocast disabled: STFT in bf16/fp16 loses quiet bins, and their logarithm gives a noisy gradient.

## `discriminators.py`

Waveform discriminators for the GAN phase (training only, not part of the model checkpoint).

Two families of judges: the multi-period one (MPD, periods 2, 3, 5, 7, 11) catches periodic structure; the multi-resolution one (MRD) looks at the complex STFT, i.e. spectrum and phase. Losses are LSGAN and feature matching.

Details: MRD receives the complex spectrum (Re, Im) rather than the magnitude, since our renderer predicts phase itself and the critic must see it; the STFT is normalized and always computed in float32; MRD width is 48 channels. `disc_outputs` runs the judges under bf16 autocast with float32 outputs (the generator keeps its own precision); `Discriminators.use_channels_last` switches the convolutions to NHWC with the same state dict.

## `critics.py`

Speech critics: SSL critic, stress critic, anti-monotony critic.

Training only; not shipped.

- `SSLCritic`: small convolutional heads on top of early layers of a frozen SSL model, LSGAN on ~0.8 s crops: early SSL layers are sensitive to a "dirty microphone". The default model is the multilingual wav2vec2 of the aligner; `load_extractor` takes any other.
- `StressCritic`: a frozen stressed-vowel detector (a classifier over SSL features averaged over the vowel segment). Its CE on synthesis makes the model stress the vowel it was told to stress.
- `MonotonyCritic`: a discriminator over prosody tracks at the unit rate. Besides planner samples it treats as fake real recordings with artificially flattened F0 and compressed pauses ("corrupted negatives"), so it penalizes monotony specifically rather than any deviation from the recording.

LSGAN and feature matching are the same functions as in `discriminators.py`. The resampler is a plain polyphase windowed sinc (the same principle as in torchaudio/julius).

The frozen SSL model is not registered as a submodule: it is absent from `parameters()` and `state_dict()`, `train()` does not touch it, while `.to(device)` moves it (see `SSLFeatures`).

## `samples.py`

Audio of fixed validation phrases during training: phrase choice, WAV, TensorBoard.

Without listening step by step, defects show up late; these samples also reveal plateaus. At every evaluation the trainer synthesizes `train.samples` validation phrases with raw and EMA weights, with and without "+" stress marks, and writes:

- `<run>/samples/step-XXXXXXX/{raw,ema,raw-plain,ema-plain}/NN.wav` and the step's `index.json`;
- `<run>/samples/reference/NN.wav` — the speaker's recording, once;
- the same to TensorBoard (`add_audio` and a log-mel image), if available.

Phrase choice: round-robin over groups, within a group from the median length outwards. Groups here are sentence types of a single voice: statement, question, exclamation (phrases are not grouped by language or speaker).

## `voice.py`

Base model on another speaker list: fine-tuning a multi-speaker base on a new voice.

A voice in Vocula is two rows of embedding tables (`SPEAKER_TABLES`: one added to the encoder phonemes and one to the control vector `c`, which modulates the planner and decoder via AdaLN). All other weights are speaker-independent, so a base model with one speaker list fits a model with another:

- rows of speakers present in the base model are copied;
- a new speaker's row is the mean of its donors' rows (`donors`): by default the 8 base voices closest in median F0 (sex and register are the main things known about a voice without a model), `closest` — the one closest;
- `Stats`: global normalizations (energy, durations, F0 scale) come from the base model, which was trained on them; per-speaker ones (median F0, controls, F0 limits) come from the prepared data for new speakers.

What is trained is set by `train.trainable` (fnmatch patterns): presets in `configs/voice/` are `adapter` (the voice tables, AdaLN projections and controls — conditional normalization), `full` (all weights; the best quality, the voice settles in ~100 steps) and `timbre` (the decoder only, with the voice rows of the closest base voice frozen: rhythm, durations and intonation stay the base model's, only the sound learns — for 10 s – 2 min). `train.voice_lr` is a separate LR for the voice tables.

## `grow.py`

Warm start with growing vocabularies: base model on the old inventory → model on a new one (more languages).

Three weight tables depend on the frontend inventory (`TABLE_ROWS`, `TABLE_COLUMNS`):

- `embedding.tokens.weight` — a row per symbol (`vocula.symbols.SYMBOLS`);
- `embedding.art_proj.weight` — a column per articulatory feature (`frontend.features`);
- `accentor.embed.weight` — a row per accentor letter (`vocula.symbols.CHARS`).

Rows and columns are transferred **by name** of the symbol, letter or feature, not by index. Old rows are copied bit for bit. New entries are filled as follows:

- a phoneme of the new language — the mean of its donor phonemes' rows (`PHONE_DONORS` from `Phonology.phone_donors`; for Kazakh `ɵ` ← o+e, `w` ← u+v, `q` ← k). A phoneme without donors takes the base model's phonemes closest in articulatory features (Hamming distance over the features the base model knew). The encoder input is `E + A·W_art`, so `q` starts exactly as `k`: they differ by the new feature (`uvular`) through its `W_art` column, which starts at zero;
- a new feature column — zeros: the encoder input of old symbols stays the same bit for bit;
- a letter — the row of its donor letter (`LETTER_DONORS` from `Phonology.letter_donors`: қ → к…);
- any other symbol (not a phoneme) — zeros.

The base model's names come from `meta.json` (`tables`, written since this version); for older checkpoints they are matched by size among the inventories of the first N languages (`prefix_tables`: the same tables without the tails of later languages). Speakers are extended the same way, by name (`extend_speakers`, `voice.transfer_state`): base voice rows bit for bit, new voices from donors by F0.

All other weights (encoder, planner, decoder, renderer, discriminators) do not depend on the inventory and are transferred 1:1.
