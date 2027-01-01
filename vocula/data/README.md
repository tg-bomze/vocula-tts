# Data preparation

From a dataset in the Hugging Face format to training batches. How to collect a dataset and which commands to run is in [docs/training.md](../../docs/training.md); this page describes how the code works and what the files contain. All settings are fields of `DataConfig` in [config.py](../config.py), written as `data.*` in a config or on the command line.

```text
dataset ──source──▶ rows ──prepare──▶ data.prepared_dir ──dataset──▶ batches for vocula-train
                              │
              features, align, qc, leakage
```

| File | What it does |
|---|---|
| `source.py` | reads a dataset: a Hub repository or a local directory |
| `prepare.py` | the `vocula-prepare` command: runs everything below and writes the prepared dataset |
| `features.py` | audio loading, F0, voicing, energy |
| `align.py` | aligns phonemes with the audio |
| `qc.py` | rejects bad phrases, suggests thresholds, finds outliers |
| `leakage.py` | finds evaluation phrases that got into the training data |
| `dataset.py` | the prepared dataset as training batches |
| `listen.py` | an HTML page for listening to a dataset |

## Input: `source.py`

`data.dataset` is a Hub repository (`owner/name`) or a local directory with the same layout. Two layouts are understood:

- **parquet**: shards with an audio column (`{bytes, path}`), the text and other columns. Configs and splits come from the YAML header of the dataset's `README.md`; without it, from file and directory names: `data/train-00000-of-00002.parquet`, `test/x.parquet`. Files without a split name are train;
- **AudioFolder**: `metadata.csv`, `metadata.jsonl` or `metadata.parquet` next to the audio, where `file_name` is the path relative to the metadata. Splits are the directories `train/`, `validation/`, …; without them everything is train.

Columns `audio` and `text` are required; `speaker`, `id`, `text_stressed` (the text with `+` before stressed vowels), `group_id` (one sentence read by several voices, never divided between splits), `lang` and others are optional. Names are looked up among synonyms (`ALIASES`: `voice_id` and `speaker_id` mean `speaker`), and `data.columns` sets them explicitly: `{speaker: client_id}`. Audio is anything `soundfile` reads, at any sample rate; it is resampled to the rate of the config.

`data.splits` maps a Vocula split to a split of the dataset: `test`, or `homographs:test` for the split `test` of the config `homographs`. If there is no validation split, `data.val_ratio` of train is set aside by the hash of the group.

A Hub dataset is downloaded to `data.raw_dir` (`data/raw/<repository name>` by default), only the files of the needed splits; `data.dataset_revision` pins the revision. `pyarrow` and `huggingface_hub` are imported when needed, the `datasets` library is not used.

## Preparation: `prepare.py`

```bash
vocula-prepare --config base.yaml data.dataset=my_voice data.prepared_dir=data/prepared/my
```

| Option | Meaning |
|---|---|
| `--splits train validation` | only these splits |
| `--limit N` | the first N rows, for a trial run |
| `--device cuda`, `--workers N` | the device of the aligner, processes for F0 |
| `--offline` | do not download the dataset |
| `--against DIR` | also check for overlaps with another prepared dataset |
| `--testsets DIR` | the directory of evaluation texts, the same as `data.testsets` |
| `--allow-unstressed` | accept a dataset with fewer stress-marked rows than `data.min_stressed_share` |
| `--force` | recompute the features; after a change of audio settings the old feature files are deleted first |

Worker processes compute the features (F0 is the most expensive part on CPU). The main process encodes the text with the frontend, checks the tokens, aligns in batches and writes the rows.

### Output

Everything is in `data.prepared_dir`:

| File | Contents |
|---|---|
| `manifest.json` | counters, rejection reasons, hours, fingerprints of the frontend, features and alignment, the revision of the dataset, the aligner's confidence per phoneme, outliers, leaks |
| `stats.json` | normalization computed on train: median F0 of each speaker, prosody units, controls |
| `<split>.jsonl` | accepted phrases |
| `rejected.jsonl` | rejected phrases: the same rows with `reasons`, or `id` and `error` |
| `leakage.json` | overlaps between splits, `--against` datasets and `data.testsets` |
| `outliers.txt` | `id<TAB>reasons`: phrases that stand out within their voice, candidates for `data.exclude_ids` |
| `features/<hash>.npz` | waveform (int16), `f0_hz`, `voiced`, `energy`; the name is a hash of the clip id, and of the split for held-out splits |

Fields of an accepted row: `id`, `speaker`, `text`, `text_plain`, `stressed`, `kind`, `category`, `frames`, `ids`, `dur`, `path`, `qc`, `rel` and, when the dataset has them, `group_id`, `normalized_cer`, `lang`.

- `text` is what the frontend encodes; `stressed` tells whether it carries stress marks;
- `ids` are the tokens, `dur` is the number of frames of each; for a punctuation token it is the pause;
- `rel` is the reliability of the stress mark, one digit per phonetic word: 0 no data, 1 confirmed, 2 uncertain, 3 relabelled;
- `qc` are the measurements the quality thresholds are applied to.

### Repeated runs

Preparation continues where it stopped: existing features are not recomputed, existing rows are not aligned again. Quality thresholds are applied to the stored `qc`, so they can be changed without a new alignment.

The fingerprint in `manifest['signature']` has two parts:

- `acoustic`: what the feature files depend on, i.e. the sample rate, the hop, F0 settings, `FEATURE_VERSION`, the edge margin, the revision of the dataset. If it changed, preparation asks for `--force`;
- `alignment`: the recognizer, `AlignmentSettings` and the label table. If it changed, the rows are aligned again from the saved features.

## Features: `features.py`

Frame `j` covers samples `[j·hop, (j+1)·hop)`, and all features refer to its center, as in `vocula.units` and the renderer. librosa centers a frame at `j·hop`, so the signal is shifted by half a frame before pyin. `continuous_pitch` removes octave jumps and interpolates over unvoiced frames. `speech_bounds` and `fit_edges` give all clips the same silence at the edges (`data.edge_pad_ms`; it changes the audio, so it is part of the fingerprint). Mel is not stored: the losses compute it on the GPU from the waveform.

**Rule for changes.** If a change to `extract_features`, `load_audio` or their constants changes what is written to `features/*.npz`, increase `FEATURE_VERSION` by one. Otherwise old and new features silently mix in one directory.

## Alignment: `align.py`

A phoneme recognizer (`data.aligner`, a multilingual wav2vec2 with eSpeak labels) gives the probabilities of its labels for every frame, and a Viterbi search finds the best path for the known sequence of tokens. A token may have several labels in a row: the filler `<эм>` is e, m. Phonemes the recognizer does not know use the labels of a calibrated table (æ→ɛ, ʏ→y, ŋ→n, w→u, …) with spare ones; a language adds its own in `Phonology.aligner_labels` and `aligner_spare`.

Timing is calibrated for wav2vec2: a phoneme starts 10 ms before its first emission (`data.align_shift_ms`), and silence shorter than about 75 ms is not a pause (`data.min_pause_ms`). A pause belongs to the first punctuation mark of a run of silent tokens, otherwise to its first token, as in `vocula.units.build_layout`.

The noise floor of the silence detector ignores digital zeros. With them it would fall to −120 dB in a clip padded with zeros, real pauses with a quiet background would count as speech, and the neighbouring phoneme would stretch over the pause.

`PhoneRecognizer` is only one implementation of a `Protocol`; anything with the same methods can replace it.

## Quality control: `qc.py`

- `check_quality` returns the reasons to reject an aligned phrase. It reads only the stored fields of the row.
- `suggest_limits` proposes thresholds for a new dataset: median ± 3·MAD of each metric, never stricter than the thresholds of the config and within physical bounds, with the share of rejected rows before and after.
- `find_outliers` finds phrases that passed the check but stand out within their voice by tempo, loudness, signal-to-noise ratio, recognition errors or median F0 (more than 4 deviations, about an octave: usually a mixed-up speaker label). Nothing is removed by itself: list the ids in a file and give it as `data.exclude_ids`.

```bash
python -m vocula.data.qc data/prepared/my --config runs/my.yaml --spread 3 --outliers
```

If a clean dataset is rejected as `weak_alignment` or `low_confidence`, the recognizer hears the language poorly: loosen `data.max_weak_phone_fraction` and `data.min_token_probability`.

## Leakage: `leakage.py`

A leak is the same phrase in training and in evaluation: a shared `id`, normalized text, group (`group_id`, `text_id`) or hash of the audio (`audio_sha256`). Splits of one dataset rarely overlap; the usual source is an additional dataset that contains a test sentence and inflates the scores.

Preparation checks the splits, `--against` datasets and `data.testsets`; training checks `data.prepared_dir` together with `data.extra_prepared`; evaluation adds a note to its report. `data.leakage` says what to do: `warn` prints a warning, `error` stops, `ignore` stays silent.

## Training batches: `dataset.py`

`SpeechDataset` builds an item on every access: it encodes the text again and compares the tokens with the row (a guard against a changed frontend), converts F0 to semitones relative to the speaker's median, and computes the targets of prosody units and controls from the alignment. `collate` pads items into a batch, `BucketSampler` chooses which ones.

| Setting | Effect |
|---|---|
| `train.preload` | keep all built items in memory; loader processes inherit them |
| `data.extra_prepared`, `data.extra_repeat` | additional prepared datasets and how many times an epoch repeats each |
| `data.replay`, `data.replay_hours` | fine-tuning together with the data of the base model: every epoch is the whole main dataset plus new rows of the additional ones, `replay` of all frames |
| `data.sentence_crops` | also train on short sentences cut out of long clips, with their real pauses at the edges |
| `data.edge_min_ms`, `data.edge_max_ms` | pad a short silence at the edges with zeros, trim a long one |
| `data.pause_class_drop` | how often the lengths of pauses are hidden from the model, as at synthesis |
| `train.yo_fold_p` | how often the accentor sees «е» instead of «ё» |

Batches are made of phrases of similar length under a limit on the padded duration. An epoch has no repeats, and all randomness comes from (seed, epoch, position), so the state of the sampler is a few numbers and training resumes from any batch.

## Listening: `listen.py`

```bash
python -m vocula.data.listen data/my_voice --out listen --sample --limit 50
python -m vocula.data.listen --config runs/my.yaml --out listen --prepared data/prepared/my --rejected
```

Writes a page with players and texts, and copies of the audio next to it. `--sample` takes random rows (`--seed`), `--grep` the ones with a word in the text, `--voices` some of the voices. With `--prepared` every row shows what preparation did with it, and `--rejected` leaves only the rejected ones. From a server:

```bash
python -m http.server 8777 --bind 127.0.0.1 -d listen      # on the server
ssh -N -L 8777:localhost:8777 <server>                     # on your computer
```
