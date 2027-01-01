"""Vocula configuration: audio, model, data, training."""

from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
from pathlib import Path
from typing import Any, get_type_hints

import yaml

from .symbols import DEFAULT_LANGUAGE_COUNT, LANGUAGES, inventory

# Default model.languages: the first inventory languages (vocula/lang/<code>/phonology.py).
DEFAULT_LANGUAGES: tuple[str, ...] = LANGUAGES[:DEFAULT_LANGUAGE_COUNT]  # ru, kk
_DERIVED_SIZES = ("vocab_size", "n_chars", "n_art")  # vocabulary sizes from model.languages

# ModelConfig fields for synthesis only: they do not affect weights and may differ from the
# checkpoint under --resume and --init-from.
INFERENCE_FIELDS: tuple[str, ...] = (
    "pitch_smoothing",
    "stress_guidance",
    "text_passes",
    "env_sharpen",
    "question_rise",
    "question_focus",
    "question_word",
    "language",
)
# Widest ModelConfig.pitch_smoothing window, frames (~330 ms): wider flattens the intonation.
MAX_PITCH_SMOOTHING = 31
# ModelConfig.text_passes: slower and closer to the marks first.
TEXT_PASSES: tuple[int, ...] = (4, 2, 1)
TEXT_PASSES_HELP = (
    "how many times the text part may read a phrase: 4 follows the stress marks best, 2 is faster, "
    "1 also leaves the end of yes/no questions as it is (default: from the checkpoint, usually 4)"
)

# Ready configs (base, voice/*, warm/*): --config and ``base:`` take them by name.
PRESETS = Path(__file__).resolve().parent / "configs"

# ============================================================================================
# Audio
# ============================================================================================


@dataclass
class AudioConfig:
    sample_rate: int = 24000
    hop: int = 256  # frame = 256 samples = 93.75 Hz
    # mel — only for losses and the auxiliary mel head
    mel_fft: int = 1024
    n_mels: int = 80
    # F0
    f0_min: float = 50.0
    f0_max: float = 600.0
    # Renderer: harmonic branch — 25 ms window, 2 subframes per frame
    harm_win: int = 600
    harm_hop: int = 128
    # Renderer: noise branch — 5 ms window, 8 subframes per frame
    noise_win: int = 120
    noise_hop: int = 32

    @property
    def frame_rate(self) -> float:
        return self.sample_rate / self.hop

    @property
    def harm_bins(self) -> int:
        return self.harm_win // 2 + 1  # 301

    @property
    def noise_bins(self) -> int:
        return self.noise_win // 2 + 1  # 61

    def validate(self) -> None:
        if self.hop % self.harm_hop or self.hop % self.noise_hop:
            raise ValueError("renderer hops must divide the frame hop")
        if self.harm_win % 2 or self.noise_win % 2:
            raise ValueError("renderer windows must be even")


# ============================================================================================
# Model
# ============================================================================================


@dataclass
class ModelConfig:
    # --- vocabularies (must not change: checkpoint contract) ---
    # Model languages are the first inventory languages in order (``vocula.symbols.LANGUAGES``).
    # Model tables are a prefix of the shared tables, so languages appended to vocula/lang later
    # do not change the model. Vocabulary sizes are derived from the language set (0 — derive).
    languages: tuple[str, ...] = DEFAULT_LANGUAGES
    # The language of texts that do not name one, in preparation, training and synthesis:
    # "auto" — detect it word by word and by script, or a code from ``languages``. A model of one
    # language sets it here: detection cannot tell languages of one script apart.
    language: str = "auto"
    vocab_size: int = 0
    n_chars: int = 0
    n_art: int = 0
    max_cand: int = 12  # K: maximum stress hypotheses per word
    speakers: tuple[str, ...] = ("F",)

    # --- SMP and accentor ---
    # "soft"  — embedding = sum of hypotheses weighted by P (baseline);
    # "hard"  — argmax (straight-through in training);
    # "off"   — no SMP and no accentor: hard stress from the frontend.
    smp: str = "soft"
    acc_dim: int = 96
    acc_convnext: int = 3
    acc_kernel: int = 9
    acc_expansion: int = 4
    acc_attn: int = 1
    acc_heads: int = 4
    acc_to_encoder: bool = True  # accentor context (per word) → into the encoder
    art_features: bool = True  # articulatory features in the embedding

    # --- phoneme encoder ---
    enc_dim: int = 160
    enc_convnext: int = 2
    enc_conformer: int = 2
    enc_passes: int = 2  # shared weights: blocks are applied enc_passes times (1 = unshared)
    enc_kernel: int = 7
    enc_expansion: int = 4
    enc_heads: int = 4
    enc_window: int = 32  # attention window ±N phonemes
    enc_conv_kernel: int = 15
    enc_ffn: int = 2
    dropout: float = 0.1

    # --- utterance controls ---
    ctrl_enabled: bool = True  # False: no phrase controls
    n_controls: int = 6
    ctrl_dim: int = 64
    ctrl_drop: float = 0.2  # probability of replacing a control with "no value" in training

    # --- prosody planner ---
    plan_unit: str = "syllable"  # "syllable" (baseline) | "phoneme"
    plan_head: str = "cfm"  # "cfm" (baseline) | "reg" (regression + pitch-spread)
    plan_dim: int = 128
    plan_blocks: int = 1
    plan_heads: int = 4
    cfm_hidden: int = 256
    cfm_layers: int = 2
    cfm_steps: int = 4
    cfm_context: int = 1  # neighbor units on each side at the velocity-field input; 0 — none

    # --- upsampling ---
    upsample: str = "gauss"  # "gauss" (baseline) | "repeat"
    sigma_min: float = 0.5  # in frames
    sigma_max: float = 8.0

    # --- frame decoder: convolutions only ---
    dec_dim: int = 128
    dec_kernel: int = 7
    dec_dilations: tuple[int, ...] = (1, 2, 4, 8, 1, 2, 4, 8, 1, 1)
    dec_expansion: int = 3
    dec_attn_block: int = -1  # after which block to insert windowed attention; -1 — none
    dec_attn_window: int = 32
    dec_attn_heads: int = 4
    # AdaLN condition width in decoder blocks: c → shared projection → blocks; 0 — ctrl_dim as is
    dec_cond_dim: int = 16
    f0_residual_st: float = 2.0  # limit of the decoder's F0 residual, semitones
    # Inference knobs (no weights; training ignores them):
    # stress guidance — the text is extrapolated from the accentor's own reading through the marked
    # one: ``lerp(unmarked, marked, stress_guidance)``. Words where the accentor already agrees with
    # the mark do not change; > 1 pushes the rest further toward the mark. 1 — off.
    stress_guidance: float = 1.0
    # how many times the text part may read a phrase (``TEXT_PASSES``). 4 — stress guidance reads
    # it with the marks and without them, and a question that ``question_rise`` raises is read both
    # ways once more, as a statement; other phrases take two. 2 — guidance is applied to the encoder
    # input, so one reading is enough, two for those questions. 1 — also no ``question_rise``.
    text_passes: int = 4
    # envelope sharpening (a formant postfilter): the log-power envelope's deviation from its
    # frequency-smoothed version is scaled by ``env_sharpen``, frame power is kept. 1 — off.
    env_sharpen: float = 1.0
    # question intonation: in yes/no questions the tone of the last stressed syllable is brought
    # to at least this many semitones above the phrase before it (``model.question``; about 5 is
    # a clear question). Phrases that already rise as much do not change. 0 — off.
    question_rise: float = 0.0
    # the word a question asks about: its stressed syllable is brought to at least this many
    # semitones above the voice median, the rest of the phrase stays below it. The word is found
    # by a rule of the language (``Language.question_focus``); questions without one follow
    # ``question_rise``. About 8 is a clear question. 0 — off.
    question_focus: float = 0.0
    # questions with a question word («Когда начало?»): if the tone of the whole phrase stays below
    # this many semitones above the voice median, the stressed syllable of the question word is
    # brought there. Livelier phrases do not change. For languages with a ``question_focus`` rule;
    # 8 suits Russian. 0 — off.
    question_word: float = 0.0

    # --- renderer ---
    renderer: str = "energy_ap"  # "energy_ap" (baseline: E·a, keeps energy) | "dual_gain"
    phase_head: bool = True
    creak: bool = True
    jitter: bool = True
    creak_hz: float = 45.0
    # Prior on the maximum voiced frequency: initial bias of the
    # aperiodicity head — a raised-cosine ramp from "harmonics" below the first frequency to
    # "noise" above the second, Hz. Initialization only, only renderer="energy_ap"; (0, 0) — off.
    ap_init_hz: tuple[float, float] = (0.0, 0.0)
    # HF noise modulated by the pulse phase: a fourth channel of the
    # "micro" head sets the AM depth of the noise in time with F0. Changes micro_out and decoder
    # input shapes.
    noise_am: bool = False
    # Synthesis only (weights unchanged): triangular moving average of the excitation F0 over
    # this many frames (0 — off, odd 3–31; 5 frames = 53 ms). Counters pitch jitter in a base model
    # with an unsure planner (spontaneous speech); the decoder input is not smoothed.
    pitch_smoothing: int = 0

    # --- input streams ---
    pause_classes: bool = False  # pause classes from audio as input
    # utterance length (word-count bucket: 1, 2, 3, 4, 5–6, 7–9, 10–14, 15+) — an embedding added
    # to all tokens, like the sentence type: short replies have different prosody. Zero init
    phrase_length: bool = False
    fillers: bool = False  # filler tokens in the input

    def __post_init__(self) -> None:
        size = inventory(tuple(self.languages))  # ValueError unless the first languages in order
        self.vocab_size = self.vocab_size or size.vocab_size
        self.n_chars = self.n_chars or size.n_chars
        self.n_art = self.n_art or size.n_art

    def text_language(self, language: str = "auto") -> str:
        """``language`` of a text, or the model's own when it is ``"auto"``."""
        return self.language if language == "auto" else language

    @property
    def marks_questions(self) -> bool:
        """Synthesis looks for the word that carries the tone of a question (``batch["focus"]``)."""
        return self.question_focus > 0.0 or self.question_word > 0.0

    @property
    def n_speakers(self) -> int:
        return len(self.speakers)

    @property
    def dec_receptive_field(self) -> int:
        """Decoder receptive field in frames, one side (without the attention block)."""
        return sum(d * (self.dec_kernel - 1) // 2 for d in self.dec_dilations)

    def validate(self) -> None:
        if self.smp not in ("soft", "hard", "off"):
            raise ValueError(f"smp: {self.smp!r}")
        if self.plan_unit not in ("syllable", "phoneme"):
            raise ValueError(f"plan_unit: {self.plan_unit!r}")
        if self.plan_head not in ("cfm", "reg"):
            raise ValueError(f"plan_head: {self.plan_head!r}")
        if self.upsample not in ("gauss", "repeat"):
            raise ValueError(f"upsample: {self.upsample!r}")
        if self.renderer not in ("energy_ap", "dual_gain"):
            raise ValueError(f"renderer: {self.renderer!r}")
        size = inventory(tuple(self.languages))
        if (self.vocab_size, self.n_chars, self.n_art) != (
            size.vocab_size,
            size.n_chars,
            size.n_art,
        ):
            raise ValueError(
                f"vocabulary sizes do not match the model languages {tuple(self.languages)}"
            )
        if self.language not in ("auto", *self.languages):
            raise ValueError(f"model.language {self.language!r}: not in {tuple(self.languages)}")
        for name in ("acc_kernel", "enc_kernel", "enc_conv_kernel", "dec_kernel"):
            if not getattr(self, name) % 2:
                raise ValueError(f"{name} must be odd")
        if self.enc_dim % self.enc_heads or self.acc_dim % self.acc_heads:
            raise ValueError("the width must be divisible by the number of attention heads")
        if self.plan_dim % self.plan_heads or self.dec_dim % self.dec_attn_heads:
            raise ValueError("the width must be divisible by the number of attention heads")
        if not self.speakers or len(set(self.speakers)) != len(self.speakers):
            raise ValueError("speaker names must be unique and non-empty")
        if not -1 <= self.dec_attn_block < len(self.dec_dilations):
            raise ValueError("dec_attn_block is out of range")
        if self.cfm_context < 0 or self.dec_cond_dim < 0:
            raise ValueError("cfm_context and dec_cond_dim must be >= 0")
        if not 0.0 <= self.question_rise <= 12.0:
            raise ValueError("question_rise must be in [0, 12] semitones")
        if not 0.0 <= self.question_focus <= 16.0:
            raise ValueError("question_focus must be in [0, 16] semitones")
        if not 0.0 <= self.question_word <= 16.0:
            raise ValueError("question_word must be in [0, 16] semitones")
        if self.stress_guidance < 0 or not self.env_sharpen > 0:
            raise ValueError("stress_guidance must be >= 0 and env_sharpen > 0")
        if self.text_passes not in TEXT_PASSES:
            raise ValueError(f"text_passes {self.text_passes}: one of {TEXT_PASSES}")
        if self.pitch_smoothing != 0 and (
            not 3 <= self.pitch_smoothing <= MAX_PITCH_SMOOTHING or not self.pitch_smoothing % 2
        ):
            raise ValueError(f"pitch_smoothing: 0 or an odd value in [3, {MAX_PITCH_SMOOTHING}]")
        if len(self.ap_init_hz) != 2:
            raise ValueError("ap_init_hz is a pair of frequencies (ramp start, ramp end), Hz")
        low, high = self.ap_init_hz
        if (low, high) != (0.0, 0.0):
            if not 0.0 <= low < high:
                raise ValueError("ap_init_hz: need 0 <= start < end (or (0, 0) to disable)")
            if self.renderer != "energy_ap":
                raise ValueError('ap_init_hz is only set for renderer="energy_ap"')


# ============================================================================================
# Data
# ============================================================================================


@dataclass
class DataConfig:
    # Hugging Face dataset: Hub id or local directory (parquet or AudioFolder,
    # vocula.data.source; format — docs/training.md). Required for data preparation
    dataset: str = ""
    voices: tuple[str, ...] = ("F",)
    # dataset revision on the Hub (commit sha); part of the dataset fingerprint. Empty — latest
    dataset_revision: str = ""
    # where the Hub dataset is downloaded; empty — data/raw/<repository name>
    raw_dir: str = ""
    # standard column → dataset column, on top of synonyms (voice_id → speaker, etc.)
    columns: dict[str, str] = field(default_factory=dict)
    # our split → dataset split ("test" or "config:split"); unlisted — the same name.
    # A split missing from the dataset is skipped
    splits: dict[str, str] = field(default_factory=dict)
    # fraction of train groups moved to validation if the dataset has no validation of its own
    val_ratio: float = 0.05
    prepared_dir: str = "data/prepared/voice"
    # additional prepared datasets (e.g. synthetic data)
    extra_prepared: tuple[str, ...] = ()
    # how many times per epoch the sampler sees the train rows of each additional dataset (in
    # extra_prepared order; missing — 1): new clips ×3–5 when fine-tuning on top of a large set
    extra_repeat: tuple[int, ...] = ()
    # replay (voice fine-tuning on top of a base model): fraction of each train epoch's frames from
    # the additional datasets (extra_prepared — the base model's prepared data); fresh rows every
    # epoch, cycling. 0 — additional datasets are used whole (extra_repeat). The voice trains
    # together with the base data, otherwise it forgets durations and "swallows" words
    replay: float = 0.0
    # cap on train hours of the additional datasets under replay (stable subset by id; 0 — all)
    replay_hours: float = 0.0
    # short utterances from long ones (train only): sentences of at most this many words inside
    # multi-sentence clips are cut out as separate utterances, with edge pauses from the
    # recording (0 — off). Needed when the dataset has almost no separate clips shorter than 3 s,
    # while long clips contain many such sentences («Для чего?», «Кто знает.»)
    sentence_crops: int = 0
    # on-the-fly edge silence (ms, all splits): pad leading and trailing pauses shorter than
    # edge_min_ms with zeros, trim those longer than edge_max_ms (0 — leave as is). Pre-speech
    # pauses vary from ~20 to ~160 ms across datasets; a reasonable middle is ~0.2 s per edge
    edge_min_ms: float = 0.0
    edge_max_ms: float = 0.0
    # alignment
    aligner: str = "facebook/wav2vec2-lv-60-espeak-cv-ft"
    align_shift_ms: float = -10.0
    min_pause_ms: float = 75.0
    # F0
    f0_method: str = "pyin"  # "pyin" | "rmvpe" (if installed)
    # alignment quality filters
    max_weak_phone_fraction: float = 0.25
    min_token_probability: float = 0.50
    # The aligner hears some languages worse than others. If preparation rejects much of a clean
    # dataset as weak_alignment or low_confidence, loosen the two thresholds above. Rows labeled
    # kk and mix (metadata column lang) have their own: with the common ones the aligner, unsure
    # of ɵ, æ, ɪ, w, q, ʁ, rejects ~80% of Kazakh speech
    kk_max_weak_phone_fraction: float = 0.50
    kk_min_token_probability: float = 0.28
    mix_max_weak_phone_fraction: float = 0.47
    mix_min_token_probability: float = 0.27
    max_phone_frames: int = 70
    min_vowel_voiced: float = 0.50
    min_phones_per_second: float = 4.0
    max_phones_per_second: float = 30.0
    # length limits
    max_tokens: int = 512
    max_frames: int = 3000
    min_frames: int = 32
    # edge silence (ms): > 0 — reject an utterance whose edge is longer (from the saved qc);
    # edge_pad_ms > 0 — trim/pad clip edges to this margin (changes the audio)
    max_edge_ms: float = 0.0
    edge_pad_ms: float = 0.0
    # input check: minimum share of rows with a non-empty text_stressed (before acoustics)
    min_stressed_share: float = 0.0
    # file of ids excluded from all splits (first field of a line up to the tab; e.g. the
    # preparation's outliers.txt); empty — no exclusions
    exclude_ids: str = ""
    # overlaps between splits, datasets and evaluation texts: "warn" | "error" | "ignore"
    leakage: str = "warn"
    # directory of your own evaluation texts (.txt, .tsv: one phrase per line) that must not occur
    # in train; empty — none
    testsets: str = ""
    # pause class thresholds (ms): short < p1 <= medium < p2 <= long
    pause_class_ms: tuple[float, float] = (200.0, 450.0)
    # fraction of training utterances whose audio classes are replaced by text classes (as at
    # synthesis: only "…"): the model must place pauses without hints from the audio too
    pause_class_drop: float = 0.5

    def validate(self) -> None:
        if self.leakage not in ("warn", "error", "ignore"):
            raise ValueError(f"data.leakage: {self.leakage!r}")
        if self.max_edge_ms < 0 or self.edge_pad_ms < 0:
            raise ValueError("data.max_edge_ms and data.edge_pad_ms must be >= 0")
        if self.edge_min_ms < 0 or self.edge_max_ms < 0:
            raise ValueError("data.edge_min_ms and data.edge_max_ms must be >= 0")
        if self.edge_max_ms and self.edge_max_ms < self.edge_min_ms:
            raise ValueError("data.edge_max_ms is less than data.edge_min_ms")
        if not 0.0 <= self.replay < 1.0:
            raise ValueError("data.replay must be in [0, 1)")
        if self.replay and not self.extra_prepared:
            raise ValueError("data.replay needs data.extra_prepared (the base data)")
        if self.replay and self.extra_repeat:
            raise ValueError("data.replay and data.extra_repeat cannot be set together")
        if self.sentence_crops < 0 or self.replay_hours < 0:
            raise ValueError("data.sentence_crops and data.replay_hours must be >= 0")
        if not 0.0 <= self.min_stressed_share <= 1.0:
            raise ValueError("data.min_stressed_share must be in [0, 1]")
        if not 0.0 <= self.val_ratio < 1.0:
            raise ValueError("data.val_ratio must be in [0, 1)")


# ============================================================================================
# Training
# ============================================================================================

DEFAULT_LOSS_WEIGHTS: dict[str, float] = {
    "accent": 1.0,  # accentor CE on verified labels
    "controls": 0.5,  # predicting controls from text
    "plan": 1.0,  # CFM (or regression) on the unit vector
    "share": 1.0,  # phoneme duration shares within a unit
    "pitch_spread": 2.0,  # plan_head="reg" only
    "f0": 2.0,  # per-frame F0: spline + residual vs. measured
    "mel_head": 2.0,  # auxiliary mel head
    "stft": 2.0,  # multi-resolution STFT
    "mel": 10.0,  # mel L1 on the waveform; decays to mel_final
    "outlier": 1.0,  # penalty for outliers > 3 dB
    "feature_matching": 30.0,
    "critic_ssl": 1.0,
    "critic_stress": 0.5,
    "critic_monotony": 0.5,
    # experimental loss, off by default
    "spread": 0.0,  # spectral spread (formant contrast and per-bin variance) to the recording
}


@dataclass
class TrainConfig:
    # --- budget (unit — a step of ~batch_seconds of audio) ---
    steps: int = 120000
    batch_seconds: float = 90.0
    max_batch: int = 64
    grad_accum: int = 1
    # --- optimizer and WSD schedule: warmup → plateau → cooldown ---
    lr: float = 2e-4
    d_lr: float = 2e-4
    betas: tuple[float, float] = (0.8, 0.99)
    weight_decay: float = 0.01
    warmup: int = 2000
    decay_frac: float = 0.15  # fraction of final steps for the cooldown
    lr_final_ratio: float = 0.05
    grad_clip: float = 10.0
    ema: float = 0.999
    amp: str = "bf16"  # "bf16" | "fp16" | "off"
    # MPD/MRD discriminator precision (CUDA only): "bf16" — autocast around them, outputs
    # in float32; the generator follows ``amp``. "+28%" steps/s in the GAN phase
    disc_amp: str = "bf16"  # "bf16" | "off"
    compile: bool = False  # torch.compile of the whole model (paired step only)
    # --- speedups (off by default: payoff not proven) ---
    compile_modules: bool = False  # compile(dynamic=True) of pure submodules in place
    compile_disc: bool = False  # compile(dynamic=True) of discriminators in place (CUDA)
    disc_channels_last: bool = False  # discriminator convolutions in NHWC (CUDA)
    # train features and encoded text loaded into memory before start (≈0.5 GB per hour of audio)
    preload: bool = True
    # --- GAN ---
    gan_start: int = 8000
    gan_ramp: int = 3000
    gan_ratio: float = 0.7  # GAN gradient norm = 0.7 of the reconstruction gradient
    gan_scale_max: float = 2000.0  # cap on the GAN multiplier (10 on small data)
    critic_scale_max: float = 2000.0  # a separate cap for the waveform critics
    crop_samples: int = 8192
    crops: int = 2
    mel_final: float = 3.0  # mel loss weight after the decay
    mel_decay_steps: int = 20000  # over how many steps after gan_start the weight decays
    # --- prosody teacher forcing: ground truth → planner prediction ---
    tf_hold: int = 3000
    tf_ramp: int = 7000
    tf_final: float = 0.3  # fraction of utterances on ground-truth values after the ramp
    # --- stress dropout. Default "none" — all labels kept. ---
    stress_drop: str = "none"  # "none" | "word" | "phrase" | "both"
    stress_drop_p: float = 0.3
    # "both": a whole utterance loses its labels with probability
    # stress_drop_p, otherwise each word with this one
    stress_drop_words_p: float = 0.1
    # on dropout: hard choice (straight-through) with this probability
    stress_hard_p: float = 0.5
    yo_fold_p: float = 0.3  # with this probability the accentor sees "е" instead of "ё"
    # --- critics ---
    critics: tuple[str, ...] = ("ssl", "stress", "monotony")
    critic_start_frac: float = 0.6  # enabled over the last 40% of steps
    critic_ramp: int = 1000  # critic ramp from their start step (in a branch — from its start)
    # frozen speech model of the critics: "wav2vec2-aligner" — the first layers of data.aligner
    # (nothing extra to download), "module:factory" — a model of your own (train/critics.py)
    critic_ssl_model: str = "wav2vec2-aligner"
    # --- unpaired passes: synthesis with planner prosody, GAN and critics only; with probability
    # ``unpaired_frac`` one is added to a paired step with weight ``unpaired_weight`` ---
    unpaired_frac: float = 0.0
    unpaired_weight: float = 0.25
    # --- fine-tuning (``vocula-train --init-from``): prefixes of model parameter names that are
    # frozen (``decoder``, ``planner``, ``encoder``...); empty — everything trains ---
    freeze: tuple[str, ...] = ()
    # name patterns (fnmatch) of parameters trained during fine-tuning; empty — all except
    # freeze. Voice presets — vocula/configs/voice/*.yaml
    trainable: tuple[str, ...] = ()
    # transferring a base model to a different speaker list (``--init-from`` with another
    # model.speakers): voice table rows of new speakers — "nearest" (mean of the 8 base voices
    # closest by F0 median), "closest" (the one closest), "mean" (mean of all base voices) or a
    # base voice name
    voice_init: str = "nearest"
    # LR of the voice tables (speaker embeddings); 0 — same as the whole model. No weight decay
    voice_lr: float = 0.0
    # ``--init-from``: model.speakers lists only new voices; all base voices are prepended in the
    # base order (the speaker table is extended, not replaced; base rows bit for bit)
    voice_extend: bool = False
    # --- deployment: duration multiplier of deploy-raw / deploy-ema = 1 / syn_dur_ratio of their
    # last validation (small models speak 3–8% faster than the recordings) ---
    calibrate_durations: bool = True
    # --- leakage: before start, check train (main and extra_prepared) against held-out
    # splits and data.testsets by normalized text (vocula.data.leakage); what to do with a
    # finding — data.leakage (warn | error | ignore) ---
    check_leakage: bool = True
    # --- housekeeping ---
    seed: int = 1
    log_every: int = 50
    eval_every: int = 2500
    save_every: int = 2500
    keep_steps: tuple[int, ...] = (10000, 20000, 30000, 40000, 60000, 80000, 100000, 120000)
    validation_size: int = 32
    num_workers: int = 4
    # TensorBoard: "auto" — if the package is installed, "on" — required, "off" — log.jsonl only
    tensorboard: str = "auto"
    # validation utterances (statement / question / exclamation) synthesized at every evaluation
    # with raw weights, EMA and without "+", and written to <run>/samples and TensorBoard
    samples: int = 6
    weights: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_LOSS_WEIGHTS))

    def validate(self) -> None:
        if self.stress_drop not in ("none", "word", "phrase", "both"):
            raise ValueError(f"stress_drop: {self.stress_drop!r}")
        if not 0.0 <= self.stress_drop_p <= 1.0 or not 0.0 <= self.stress_drop_words_p <= 1.0:
            raise ValueError("stress_drop_p and stress_drop_words_p must be in [0, 1]")
        if self.amp not in ("bf16", "fp16", "off"):
            raise ValueError(f"amp: {self.amp!r}")
        if self.disc_amp not in ("bf16", "off"):
            raise ValueError(f"disc_amp: {self.disc_amp!r}")
        if self.tensorboard not in ("auto", "on", "off"):
            raise ValueError(f"tensorboard: {self.tensorboard!r}")
        if self.compile and self.compile_modules:
            raise ValueError("compile and compile_modules cannot be set together")
        if not self.voice_init or self.voice_lr < 0:
            raise ValueError("voice_init cannot be empty, voice_lr must be >= 0")
        if self.samples < 0 or self.critic_ramp < 0 or self.gan_ramp < 0:
            raise ValueError("samples, critic_ramp and gan_ramp must be >= 0")
        unknown = set(self.critics) - {"ssl", "stress", "monotony"}
        if unknown:
            raise ValueError(f"unknown critics: {sorted(unknown)}")
        if not 0.0 <= self.decay_frac < 1.0:
            raise ValueError("decay_frac must be in [0, 1)")
        extra = set(self.weights) - set(DEFAULT_LOSS_WEIGHTS)
        if extra:
            raise ValueError(f"unknown loss weights: {sorted(extra)}")
        if self.unpaired_weight <= 0.0:
            raise ValueError("unpaired_weight must be > 0")


# ============================================================================================
# All together
# ============================================================================================


@dataclass
class Config:
    name: str = "base"
    audio: AudioConfig = field(default_factory=AudioConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def validate(self) -> Config:
        self.audio.validate()
        self.model.validate()
        self.data.validate()
        self.train.validate()
        return self

    # --- serialization ---
    def to_dict(self) -> dict[str, Any]:
        return _plain(asdict(self))

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> Config:
        return _build(cls, _without_removed(value)).validate()

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(self.to_json() + "\n", encoding="utf-8")
        return target

    def replace(self, **sections: dict[str, Any]) -> Config:
        """A copy with changes: ``cfg.replace(model={"dec_dim": 160})``."""
        data = self.to_dict()
        for section, patch in sections.items():
            if section == "model" and isinstance(patch, dict) and "languages" in patch:
                for key in _DERIVED_SIZES:  # derived from the new languages
                    data["model"].pop(key, None)
            if isinstance(patch, dict):
                data[section] = _merge(data.get(section, {}), patch)
            else:
                data[section] = patch
        return Config.from_dict(data)


# Settings of earlier versions, still present in ``config.json`` of saved checkpoints. A model
# that used one of ``_REMOVED_PARTS`` has weights this version cannot run; the rest is ignored
# there and rejected in configs and overrides written by hand (``load_config``).
_REMOVED_PARTS = ("dec_hyper_rank", "channel_ir_ms", "source_dim", "voice_dim")
_REMOVED: dict[str, frozenset[str]] = {
    "model": frozenset((*_REMOVED_PARTS, "source_layers", "source_hop", "voice_hidden")),
    "train": frozenset(
        ("snapshot_every", "snapshot_from", "fit_targets", "phase_lock", "stress_flip_p")
        + ("voice_bank", "voice_mix", "knn_bank", "knn_k", "init_accentor")
    ),
    "weights": frozenset(("fit_env", "fit_ap", "fit_phase", "phase", "knn")),
}


def _without_removed(value: dict[str, Any]) -> dict[str, Any]:
    """Config tree without the settings of earlier versions."""
    model = value.get("model")
    if isinstance(model, dict):
        used = [name for name in _REMOVED_PARTS if model.get(name)]
        if used:
            raise ValueError(f"the model uses parts removed from Vocula: {', '.join(used)}")
    out = {}
    for key, item in value.items():
        if isinstance(item, dict):
            drop = _REMOVED.get(key, frozenset())
            item = _without_removed({k: v for k, v in item.items() if k not in drop})
        out[key] = item
    return out


def _removed_names(value: dict[str, Any], prefix: str = "") -> list[str]:
    """Settings of earlier versions mentioned in a config tree, as dotted names."""
    out = []
    for key, item in value.items():
        if isinstance(item, dict):
            drop = _REMOVED.get(key, frozenset())
            out += [f"{prefix}{key}.{name}" for name in item if name in drop]
            out += _removed_names(item, f"{prefix}{key}.")
    return out


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    return value


def _merge(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in patch.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _build(cls: type, value: dict[str, Any]) -> Any:
    hints = get_type_hints(cls)
    known = {f.name for f in fields(cls)}
    unknown = set(value) - known
    if unknown:
        raise ValueError(f"{cls.__name__}: unknown fields {sorted(unknown)}")
    kwargs: dict[str, Any] = {}
    for name, raw in value.items():
        target = hints[name]
        if is_dataclass(target) and isinstance(raw, dict):
            kwargs[name] = _build(target, raw)  # type: ignore[arg-type]
        elif isinstance(raw, list) and str(target).startswith("tuple"):
            kwargs[name] = tuple(raw)
        else:
            kwargs[name] = raw
    return cls(**kwargs)


def _find(path: Path, name: str | Path) -> Path:
    """``path``, or the ready config called ``name`` if there is no such file."""
    preset = PRESETS / name
    return preset if not path.exists() and preset.is_file() else path


def _load_yaml_tree(path: Path, seen: tuple[Path, ...] = ()) -> dict[str, Any]:
    path = path.resolve()
    if path in seen:
        raise ValueError(f"circular config inheritance: {path}")
    if path.suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
    else:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: the root must be a mapping")
    parents = data.pop("base", None)
    merged: dict[str, Any] = {}
    if parents:
        for parent in [parents] if isinstance(parents, str) else parents:
            source = _find(path.parent / parent, parent)
            merged = _merge(merged, _load_yaml_tree(source, (*seen, path)))
    return _merge(merged, data)


def _parse_scalar(text: str) -> Any:
    return yaml.safe_load(text)


def apply_overrides(data: dict[str, Any], overrides: list[str] | tuple[str, ...]) -> dict[str, Any]:
    """Apply overrides of the form ``model.dec_dim=160`` or ``train.weights.mel=5``."""
    out = copy.deepcopy(data)
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"an override must look like key=value: {item!r}")
        key, raw = item.split("=", 1)
        node = out
        parts = key.strip().split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise ValueError(f"cannot override {key!r}")
        node[parts[-1]] = _parse_scalar(raw)
    return out


def load_config(
    path: str | Path | None = None, overrides: list[str] | tuple[str, ...] = ()
) -> Config:
    """Load a config from YAML/JSON (with inheritance via ``base:``) and apply overrides.

    ``path`` is a file or the name of a ready config, e.g. ``voice/full.yaml``.
    """
    data = _load_yaml_tree(_find(Path(path), path)) if path is not None else {}
    saved = path is not None and Path(path).suffix == ".json"  # config of a run or checkpoint
    removed = _removed_names(apply_overrides({} if saved else data, overrides))
    if removed:
        raise ValueError(f"settings removed from Vocula: {', '.join(removed)}")
    if "config" in data and isinstance(data["config"], dict):  # config nested in a checkpoint
        data = data["config"]
    defaults = Config().to_dict()
    for key in _DERIVED_SIZES:  # derived from model.languages unless the file sets them
        defaults["model"].pop(key)
    data = _merge(defaults, data)
    data = apply_overrides(data, overrides)
    return Config.from_dict(data)


def same_weights(saved: ModelConfig, target: ModelConfig) -> bool:
    """The models match in everything except synthesis-only fields (``INFERENCE_FIELDS``)."""
    keep = {name: getattr(target, name) for name in INFERENCE_FIELDS}
    return replace(saved, **keep) == target
