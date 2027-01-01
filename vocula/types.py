"""Shared Vocula data structures — the contract between frontend, data, model and training."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

IntArray = NDArray[np.int64]
FloatArray = NDArray[np.float32]

# --------------------------------------------------------------------------------------------
# Prosody unit vector. Seven numbers per syllable (or per phoneme with plan_unit="phoneme").
# All values are normalized by ``Stats`` statistics (see below).
# --------------------------------------------------------------------------------------------
Y_LOGDUR = 0  # log(unit duration in frames)
Y_F0_A = 1  # F0 at the nucleus start (semitones from the speaker median)
Y_F0_B = 2  # F0 at the nucleus middle
Y_F0_C = 3  # F0 at the nucleus end
Y_ENERGY = 4  # mean log-RMS energy of the unit
Y_PAUSE_AFTER = 5  # log1p(pause frames after the unit); 0 — no pause
Y_PAUSE_BEFORE = 6  # log1p(silence frames before the unit); meaningful only for the first unit
Y_DIM = 7
# F0 spline points inside the nucleus [a, b) in frames: a + (b - a) * ANCHOR_POS[i]
ANCHOR_POS: tuple[float, float, float] = (1.0 / 6.0, 0.5, 5.0 / 6.0)

# Utterance controls; the order is a contract. All z-normalized by speaker statistics.
CONTROL_NAMES: tuple[str, ...] = (
    "tempo",  # syllables per second (excluding pauses)
    "f0_median",  # F0 median, semitones from the speaker median
    "f0_range",  # F0 interquartile range, semitones
    "f0_final_slope",  # F0 slope over the last ~0.4 s of voiced speech, semitones/s
    "pause_fraction",  # fraction of pause frames inside the utterance
    "loudness",  # mean log-RMS energy of voiced frames
)
N_CONTROLS = len(CONTROL_NAMES)

# Source of a word's stress label (``Utterance.label_source``).
SRC_NONE = 0  # no label
SRC_MARK = 1  # "+" in the text (user, dataset, external stress tagger)
SRC_YO = 2  # the letter "ё"
SRC_MONO = 3  # a single vowel in the word
SRC_DICT = 4  # dictionary, the only reading
SRC_DICT_FIRST = 5  # dictionary, homograph: first reading taken (unreliable label, given=0)
SRC_RULE = 6  # language package rule (Kazakh: stress by the kk.stress rule)


@dataclass
class Utterance:
    """Frontend output for one utterance. All arrays are numpy.

    The reference hypothesis (``ids``/``stress``) matches 1:1 the output of
    ``vocula.lang.ru.phonemize_marked`` for the same text with the same stress marks.
    """

    text: str  # normalized text as fed to the frontend (with "+" if present)
    symbols: tuple[str, ...]  # T symbol strings of the reference hypothesis
    # --- tokens, [T] ---
    ids: IntArray  # token ids of the reference hypothesis
    stress: IntArray  # 0/1 — stressed vowel in the reference hypothesis
    word: IntArray  # phonetic word index; -1 for special symbols and punctuation
    syll: IntArray  # syllable index (running through the utterance); -1 for non-phonemes
    nucleus: IntArray  # 1 — syllable nucleus (exactly one token per syllable), otherwise 0
    word_pos: IntArray  # 0 not a phoneme, 1 word start, 2 middle, 3 end, 4 one-phoneme word
    punct_prev: IntArray  # class of the nearest mark on the left (PUNCT_CLASSES; 0 — none)
    punct_next: IntArray  # class of the nearest mark on the right
    pause_class: IntArray  # pause class (0 — unknown, 1 — none, 2..4 — length)
    # --- SMP hypotheses, [T, K] ---
    var_ids: IntArray  # token id if hypothesis k is chosen for its word
    var_stress: IntArray  # 0/1 — token is stressed under hypothesis k
    # --- words, [W] ---
    n_cand: IntArray  # number of hypotheses (>= 1 for a word with vowels; 0 — no vowels)
    label: IntArray  # index of the correct/reference hypothesis; -1 — unknown
    given: IntArray  # 1 — the label is reliable and fed to the model as one-hot
    label_source: IntArray  # SRC_*
    # --- word-level hypotheses, [W, K] ---
    cand_char: IntArray  # letter index (in ``chars``) of hypothesis k's stressed vowel; -1 — none
    cand_yo: IntArray  # 1 — hypothesis k reads a written "е" as "ё"
    # --- letters for the accentor, [C] ---
    chars: IntArray  # ids from vocula.symbols.CHARS, with <bos>/<eos>
    char_word: IntArray  # word index of the letter; -1 for spaces and punctuation
    # --- scalars ---
    sent_type: int = 0  # SENT_TYPES
    # --- for debugging and evaluation ---
    cand_text: tuple[tuple[str, ...], ...] = ()  # hypothesis readings per word («зам+ок», «з+амок»)
    words: tuple[str, ...] = ()  # spelling of the phonetic words
    unknown: tuple[str, ...] = ()  # phonemes outside the inventory
    # language of each token [T] (``symbols.LANGUAGES``; silent ones take a neighbor's). An empty
    # array means the whole utterance is Russian (this is how tests build ``Utterance`` by hand).
    lang: IntArray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))

    def __len__(self) -> int:
        return int(self.ids.shape[0])

    @property
    def langs(self) -> IntArray:
        """Language of each token [T]; for an utterance without ``lang``, all Russian (0)."""
        if self.lang.shape[0] == len(self):
            return self.lang
        return np.zeros(len(self), dtype=np.int64)

    @property
    def n_words(self) -> int:
        return int(self.n_cand.shape[0])

    @property
    def n_sylls(self) -> int:
        return int(self.syll.max()) + 1 if self.syll.size and self.syll.max() >= 0 else 0


@dataclass
class UnitLayout:
    """Layout of prosody units over the tokens of one utterance (numpy).

    A unit is a run of voiced tokens of one syllable (or one phoneme). Pause-carrying tokens
    between units form "gaps"; the frames of a gap go to a single carrier token.
    """

    kind: str  # "syllable" | "phoneme"
    n_units: int
    tok_unit: IntArray  # [T] unit index of a voiced token; -1 for pause carriers
    unit_nucleus: IntArray  # [U] index of the unit's nucleus token
    unit_word: IntArray  # [U] word index of the unit
    # gaps: gap_unit[t] — the unit that token t's pause belongs to (-1 for voiced tokens);
    # gap_side[t]: 0 — pause AFTER the unit, 1 — BEFORE (only before the utterance's first unit)
    gap_unit: IntArray  # [T]
    gap_side: IntArray  # [T]
    carrier: IntArray  # [T] 1 — this token receives all frames of its gap


@dataclass
class Stats:
    """Normalization statistics. Computed in ``vocula-prepare``, stored in the checkpoint."""

    speakers: tuple[str, ...] = ("F",)
    f0_ref_hz: tuple[float, ...] = (200.0,)  # speaker F0 median
    f0_scale_st: float = 4.0  # semitone divisor for Y_F0_*
    energy_mean: float = -4.0
    energy_std: float = 2.0
    # per unit kind: {"syllable": {"logdur_mean": .., "logdur_std": .., "pause_scale": ..}, ...}
    units: dict[str, dict[str, float]] = field(
        default_factory=lambda: {
            "syllable": {"logdur_mean": 2.6, "logdur_std": 0.5, "pause_scale": 2.0},
            "phoneme": {"logdur_mean": 1.9, "logdur_std": 0.6, "pause_scale": 2.0},
        }
    )
    # controls: per speaker, [n_speakers][N_CONTROLS]
    control_mean: tuple[tuple[float, ...], ...] = ((0.0,) * N_CONTROLS,)
    control_std: tuple[tuple[float, ...], ...] = ((1.0,) * N_CONTROLS,)
    # 1st and 99th percentiles of voiced-nucleus F0 points per speaker, semitones from its median
    # (soft F0 limits at synthesis); old stats.json files lack this dict
    f0_range_st: dict[str, tuple[float, float]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        for key in ("speakers", "f0_ref_hz"):
            data[key] = list(data[key])
        data["control_mean"] = [list(row) for row in self.control_mean]
        data["control_std"] = [list(row) for row in self.control_std]
        data["f0_range_st"] = {name: list(pair) for name, pair in self.f0_range_st.items()}
        return data

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> Stats:
        data = dict(value)
        data["speakers"] = tuple(data["speakers"])
        data["f0_ref_hz"] = tuple(float(x) for x in data["f0_ref_hz"])
        data["control_mean"] = tuple(tuple(float(x) for x in row) for row in data["control_mean"])
        data["control_std"] = tuple(tuple(float(x) for x in row) for row in data["control_std"])
        data["f0_range_st"] = {
            str(name): (float(pair[0]), float(pair[1]))
            for name, pair in dict(data.get("f0_range_st") or {}).items()
        }
        return cls(**data)


# --------------------------------------------------------------------------------------------
# Batch. A dict of tensors; keys and shapes are the contract between
# ``vocula.data.dataset.collate`` and the model.
# Padding: tokens — PAD_ID (0); word/syllable/unit indices — -1; everything else — 0.
# --------------------------------------------------------------------------------------------
BATCH_TEXT_KEYS: dict[str, str] = {
    # tokens
    "ids": "long [B,T]",
    "stress": "long [B,T]",
    "word": "long [B,T]",
    "syll": "long [B,T]",
    "nucleus": "long [B,T]",
    "word_pos": "long [B,T]",
    "punct_prev": "long [B,T]",
    "punct_next": "long [B,T]",
    "pause_class": "long [B,T]",
    "var_ids": "long [B,T,K]",
    "var_stress": "long [B,T,K]",
    "n_tokens": "long [B]",
    # words
    "n_cand": "long [B,W]",
    "label": "long [B,W]  (-1: unknown)",
    "given": "bool [B,W]",
    "cand_char": "long [B,W,K]  (-1: none)",
    "cand_yo": "long [B,W,K]",
    "n_words": "long [B]",
    # letters
    "chars": "long [B,C]",
    "char_word": "long [B,C]",
    "n_chars": "long [B]",
    # utterance
    "sent_type": "long [B]",
    "focus": "long [B]  word a question asks about; -2 - i — question word; -1 — none",
    "speaker": "long [B]",
    # prosody units (layout; computed by vocula.units)
    "tok_unit": "long [B,T]",
    "unit_nucleus": "long [B,U]",
    "unit_word": "long [B,U]",
    "gap_unit": "long [B,T]",
    "gap_side": "long [B,T]",
    "carrier": "long [B,T]",
    "n_units": "long [B]",
}
BATCH_AUDIO_KEYS: dict[str, str] = {
    "wave": "float [B,N]  N = F·hop",
    "dur": "long [B,T]  frames per token, sum = n_frames",
    "n_frames": "long [B]",
    "f0": "float [B,F]  continuous F0 in semitones from the speaker median (interpolated)",
    "f0_trust": "float [B,F]  1: the frame is voiced and F0 is reliable",
    "energy": "float [B,F]  log-RMS (not normalized)",
    "unit_y": "float [B,U,Y_DIM]  normalized planner targets",
    "unit_mask": "float [B,U,Y_DIM]  1: the component enters the loss",
    "share": "float [B,T]  token's share of its unit's duration",
    "controls": "float [B,N_CONTROLS]  z-normalized controls from audio",
}
