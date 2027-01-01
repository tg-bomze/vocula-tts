"""Vocula training loop: step, validation, checkpoints, WSD branches, profiling."""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
import time
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.utils import parametrize
from torch.profiler import record_function

from .. import checkpoint
from ..config import DEFAULT_LOSS_WEIGHTS, Config, TrainConfig, same_weights
from ..data import leakage as leakage_check
from ..data.dataset import (
    MANIFEST,
    SpeechDataset,
    collate,
    eval_batches,
    load_stats,
    make_loader,
    row_language,
)
from ..frontend import encode, fingerprint, resolve_stress_mode
from ..frontend.fingerprint import same as same_frontend
from ..model.planner import host_to
from ..model.text import CONTROL_CLIP, build_text_batch
from ..model.vocula import TRAIN_ONLY, Vocula
from ..symbols import VOWEL_IDS
from ..types import Y_F0_A, Y_F0_B, Y_F0_C, Stats
from .critics import (
    STRESS_FIT_STEPS,
    Critics,
    FeatureExtractor,
    random_crops,
)
from .discriminators import (
    DiscOutput,
    Discriminators,
    disc_outputs,
    discriminator_loss,
    generator_gan_loss,
)
from .grow import Base, current_tables, extend_speakers, grow_state, read_base, saved_tables
from .losses import (
    SpectralLoss,
    crops,
    f0_loss,
    gan_scale,
    hf_band_distance,
    masked_mean,
    mel_head_loss,
)
from .samples import mel_image, sample_groups, sample_indices, sentence_group, write_wav
from .schedule import (
    EMA,
    critics_active,
    decay_start,
    gan_ramp,
    mel_weight,
    seed_everything,
    step_generator,
    tf_probability,
    wsd_factor,
    wsd_lr,
)
from .voice import (
    inherit_inference,
    is_voice_param,
    merge_stats,
    same_architecture,
    select_trainable,
    transfer_state,
)

CKPT = "ckpt"
LAST = "last"
TRAIN_STATE = "train.pt"
DEPLOY_RAW = "deploy-raw"
DEPLOY_EMA = "deploy-ema"
LOG = "log.jsonl"
RUN_INFO = "run.json"
SAMPLES = "samples"
STATE_FORMAT = 1
SECTION_PREFIX = "step/"  # step sections in the torch.profiler trace
AT_MAX = 0.99  # a factor counts as "at cap" if it is at least this share of the cap
DEADLINE_MARGIN_S = 300.0  # seconds before the deadline reserved for saving
# ``Vocula`` modules that ``compile_modules`` compiles in place: their ``forward`` is a pure
# network; the planner (CFM, SDEdit), upsampler and renderer with excitation are left alone
COMPILED_MODULES: tuple[str, ...] = ("accentor", "encoder", "decoder")
# Critics acting through the wave: their gradient is balanced like GAN's.
WAVE_CRITICS: tuple[str, ...] = ("critic_ssl", "critic_stress")
# Frozen critics (the stress detector does not learn after the pre-phase): their balance factor
# is fitted over the first critic steps and then stays constant, i.e. an ordinary loss weight.
FIXED_CRITICS: tuple[str, ...] = ("critic_stress",)
FIXED_SCALE_STEPS = 50  # steps used to fit the factor of a frozen critic
# log keys of an unpaired pass that would mix with those of the paired one
UNPAIRED_LOGS = {key: f"unpaired_{key}" for key in ("d_loss", "adv")}
_F0_DIMS: tuple[int, ...] = (Y_F0_A, Y_F0_B, Y_F0_C)
_VOWELS = np.array(sorted(VOWEL_IDS), dtype=np.int64)
_STRESS_FIT_SEED = 7919  # pre-phase seed offset: it leaves the main sampler alone
_ACCENT_TEXTS = 8  # phrases for unmarked stress eval, as a multiple of validation_size

Batch = dict[str, Any]


def step_name(step: int) -> str:
    return f"step-{step:07d}"


def find_last(output: str | Path) -> Path:
    """Directory of the run's last complete checkpoint (``last``, or ``last.bak`` if a write broke
    off)."""
    root = Path(output) / CKPT
    for name in (LAST, LAST + ".bak"):
        path = root / name
        if (path / checkpoint.META).is_file() and (path / TRAIN_STATE).is_file():
            return path
    raise FileNotFoundError(f"{root}: no checkpoint to resume from")


def _swap(tmp: Path, target: Path) -> None:
    """Replace directory ``target`` with the finished ``tmp``; the old one stays in ``.bak`` until
    the swap completes."""
    backup = target.with_name(target.name + ".bak")
    shutil.rmtree(backup, ignore_errors=True)
    if target.exists():
        os.replace(target, backup)
    os.replace(tmp, target)
    shutil.rmtree(backup, ignore_errors=True)


@contextmanager
def _frozen(module: nn.Module) -> Iterator[None]:
    """Keep the judge's weights from accumulating gradient during the generator step."""
    params = [p for p in module.parameters() if p.requires_grad]
    for p in params:
        p.requires_grad_(False)
    try:
        yield
    finally:
        for p in params:
            p.requires_grad_(True)


LIVE = "live_"  # log prefix of the "critic acted on this step" flag


def window_means(sums: Mapping[str, float], counts: Mapping[str, int]) -> dict[str, float]:
    """Log window means: sum over the number of steps in the window.

    Exception: ``scale_<critic>`` and ``scale_<critic>_at_max`` are divided by the sum of
    ``live_<critic>`` (steps where the critic acted), so steps without a verdict (factor 0) do not
    dilute the mean and the "at cap" share. A window without such steps omits these fields.
    """
    mean = {key: sums[key] / counts[key] for key in sums}
    for flag in [key for key in sums if key.startswith(LIVE)]:
        name, live = flag[len(LIVE) :], sums[flag]
        for key in (f"scale_{name}", f"scale_{name}_at_max"):
            if key not in mean:
                continue
            if live > 0:
                mean[key] = sums[key] / live
            else:
                del mean[key]
    return mean


def critic_balance(
    key: str,
    rec_grad: Tensor,
    grad: Tensor,
    ratio: float,
    scale_max: float,
    ramp: float,
    scales: dict[str, Tensor],
) -> Tensor:
    """Gradient factor of wave critic ``key`` (0-dim tensor); updates ``scales``.

    The reconstruction norm is taken on the samples where the critic produced gradient (its
    crops, the selected phrases), as for GAN: otherwise the critic's strength relative to
    reconstruction would depend on phrase lengths in the batch. A zero gradient (nothing to judge
    in the batch) gives factor 0 and leaves ``scales`` unchanged: the ``scale_max`` clamp must not
    settle into the factor of unpaired steps. Everything runs on the device with no host sync
    (branching via ``torch.where``).

    A trainable critic (SSL) is balanced every step, like GAN. A frozen one (``FIXED_CRITICS``)
    is not: its loss goes to zero once stress is audible, and renormalization would keep the push
    constant (up to ``scale_max`` times), inflating the margin on an unchanging classifier, a path
    to adversarial examples. Its factor is the geometric mean of the balance over the first
    ``FIXED_SCALE_STEPS`` steps, constant afterwards, so the gradient fades with the loss.
    ``ramp`` is applied after fitting.
    """
    norm = grad.norm()
    alive = norm > 0
    reference = (rec_grad * (grad != 0)).norm()
    base = gan_scale(reference, norm, ratio, scale_max, 1.0)
    zero = base.new_zeros(())
    if key in FIXED_CRITICS:
        count = scales.get(f"{key}_n", zero)
        mean = scales.get(f"{key}_log", zero)
        fit = alive & (count < FIXED_SCALE_STEPS)
        fitted = (mean * count + base.clamp_min(1e-12).log()) / (count + 1)
        scales[f"{key}_log"] = torch.where(fit, fitted, mean)
        scales[f"{key}_n"] = count + fit.to(count.dtype)
        base = scales[f"{key}_log"].exp()
    factor = torch.where(alive, ramp * base, zero)
    scales[key] = torch.where(alive, factor, scales.get(key, factor))
    return factor


def stress_dropout(
    batch: Batch, cfg: TrainConfig, generator: torch.Generator | None = None
) -> tuple[Batch, Tensor]:
    """Stress dropout: ``(batch with new given, hard bool [B])``.

    ``"word"``: each word with a mark and a choice (``given`` and ``n_cand > 1``) loses its mark
    with probability ``stress_drop_p``; ``"phrase"``: the whole phrase loses its marks with the
    same probability; ``"both"``: the whole phrase with probability ``stress_drop_p``, otherwise
    each word with probability ``stress_drop_words_p``.
    A phrase where something was dropped gets a hard hypothesis choice (straight-through) with
    probability ``stress_hard_p``. ``label`` is unchanged: it is the accentor loss target. The
    input batch is left intact.
    """
    given = batch["given"]
    n_batch, n_words = given.shape
    hard = torch.zeros(n_batch, dtype=torch.bool, device=given.device)
    word_p = cfg.stress_drop_words_p if cfg.stress_drop == "both" else 0.0
    if cfg.stress_drop == "none" or max(cfg.stress_drop_p, word_p) <= 0.0:
        return batch, hard
    draw = host_to(torch.rand((n_batch, n_words + 2), generator=generator), given.device)
    choice = given & (batch["n_cand"] > 1)
    if cfg.stress_drop == "word":
        drop = choice & (draw[:, :n_words] < cfg.stress_drop_p)
    elif cfg.stress_drop == "phrase":
        drop = choice & (draw[:, n_words : n_words + 1] < cfg.stress_drop_p)
    else:
        phrase = draw[:, n_words : n_words + 1] < cfg.stress_drop_p
        drop = choice & (phrase | (draw[:, :n_words] < word_p))
    hard = drop.any(dim=1) & (draw[:, n_words + 1] < cfg.stress_hard_p)
    return {**batch, "given": given & ~drop}, hard


@torch.no_grad()
def accent_without_marks(
    model: Vocula,
    texts: Sequence[str],
    *,
    mode: str = "dict",
    device: torch.device | str = "cpu",
    batch_size: int = 32,
) -> tuple[int, int, int]:
    """Stress accuracy on text WITHOUT marks: ``(correct, words, skipped phrases)``.

    ``texts`` are stress-marked phrases ("+", "ё"). The golden reference is their encoding with
    marks; checked is the encoding of the same text without "+": dictionary (``mode="dict"``) or
    nothing (``"none"``), with the accentor's hard choice for words lacking a reliable mark. For a
    model without an accentor, ``"dict"`` mode means the frontend's external accentor, as in
    synthesis (``resolve_stress_mode``).
    Counted are reference words with two or more vowels and exactly one stressed; phrases whose
    token layout diverged are skipped.
    """
    cfg = model.cfg.model
    mode = resolve_stress_mode(mode, cfg.smp)
    pairs = []
    skipped = 0
    for text in texts:
        try:
            ref = encode(
                text,
                stressed=True,
                max_cand=cfg.max_cand,
                language=cfg.language,
                languages=cfg.languages,
            )
            plain = encode(
                text.replace("+", ""),
                stressed=False,
                stress_mode=mode,
                max_cand=cfg.max_cand,
                language=cfg.language,
                languages=cfg.languages,
            )
        except ValueError:  # NotNormalized and NothingToPronounce are ValueErrors too
            skipped += 1
            continue
        if len(ref) != len(plain) or not np.array_equal(ref.word, plain.word):
            skipped += 1
            continue
        pairs.append((ref, plain))
    correct = total = 0
    for start in range(0, len(pairs), batch_size):
        part = pairs[start : start + batch_size]
        batch = build_text_batch([plain for _, plain in part], kind=cfg.plan_unit)
        batch = {key: value.to(device) for key, value in batch.items()}
        probs = model.text(batch, hard=True)[2]
        picks = probs.argmax(dim=-1).cpu().numpy()  # [B, W]
        for (ref, plain), pick in zip(part, picks, strict=True):
            in_word = plain.word >= 0
            chosen = pick[np.clip(plain.word, 0, None)]
            stress = np.where(
                in_word, plain.var_stress[np.arange(len(plain)), chosen], plain.stress
            )
            vowel = np.isin(ref.ids, _VOWELS)
            for word in range(ref.n_words):
                at = vowel & (ref.word == word)
                if at.sum() < 2 or ref.stress[at].sum() != 1:
                    continue
                total += 1
                correct += int(np.array_equal(stress[at], ref.stress[at]))
    return correct, total, skipped


class Profiler:
    """Step time by parts. Marks are always placed (cheap); with ``enabled`` each one waits for the
    CUDA queue, otherwise the time of asynchronous ops is attributed to another part."""

    SECTIONS: tuple[str, ...] = ("data", "forward", "dsp_losses", "disc", "backward")

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.enabled = False
        self.totals: dict[str, float] = {}
        self._last = 0.0
        self.reset()

    def reset(self) -> None:
        self.totals = dict.fromkeys(self.SECTIONS, 0.0)
        self._last = self._now()

    def _now(self) -> float:
        if self.enabled and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return time.perf_counter()

    def begin(self) -> None:
        self._last = self._now()

    def mark(self, section: str) -> None:
        now = self._now()
        self.totals[section] += now - self._last
        self._last = now

    def timed(self, fn: Callable[..., Any], source: str, target: str) -> Callable[..., Any]:
        """Wrapper: the time of ``fn`` is moved from part ``source`` to ``target``."""

        def wrapped(*args: Any, **kwargs: Any) -> Any:
            start = self._now()
            result = fn(*args, **kwargs)
            spent = self._now() - start
            self.totals[source] -= spent
            self.totals[target] += spent
            return result

        return wrapped


def _section(name: str) -> record_function:
    """Step section label for the torch.profiler trace (nearly free without a profiler)."""
    return record_function(SECTION_PREFIX + name)


def _start_trace(device: torch.device) -> Any:
    from torch.profiler import ProfilerActivity, profile

    activities = [ProfilerActivity.CPU]
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)
    profiler = profile(activities=activities)
    profiler.start()
    return profiler


def _write_trace(profiler: Any, out: Path, steps: int, device: torch.device) -> Path:
    """Stop the profiler and write ``profile.txt`` (``step/*`` sections in ms per step, top ops by
    device and by CPU) and ``profile.json`` (Chrome trace) to ``out``."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    profiler.stop()
    averages = profiler.key_averages()
    device_key = "self_cuda_time_total" if device.type == "cuda" else "self_cpu_time_total"
    sections = [e for e in averages if e.key.startswith(SECTION_PREFIX)]
    lines = [f"steps in trace: {steps}", "", "sections (time per step, ms):"]
    for event in sorted(sections, key=lambda e: -e.cpu_time_total):
        lines.append(f"  {event.key:<40} {event.cpu_time_total / 1000 / max(steps, 1):9.2f}")
    lines += ["", averages.table(sort_by=device_key, row_limit=40)]
    lines += ["", averages.table(sort_by="self_cpu_time_total", row_limit=25)]
    (out / "profile.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    profiler.export_chrome_trace(str(out / "profile.json"))
    return out / "profile.txt"


def _scalar(value: Any) -> float | None:
    """Number for TensorBoard, or ``None`` (strings, flags and non-finite values are skipped)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


class RunLog:
    """Run log: ``log.jsonl`` and TensorBoard.

    ``tensorboard``: ``"auto"`` uses it if the package is installed, ``"on"`` requires it (error
    without the package), ``"off"`` writes ``log.jsonl`` only. Only numbers go to TensorBoard:
    events such as ``stopped`` or ``resume`` with strings are written in full only to
    ``log.jsonl``.
    """

    def __init__(self, directory: Path, tensorboard: str = "auto") -> None:
        self.path = directory / LOG
        self._tb: Any = None
        if tensorboard == "off":
            return
        try:
            from torch.utils.tensorboard import SummaryWriter

            self._tb = SummaryWriter(str(directory / "tb"))
        except ImportError as err:
            if tensorboard == "on":
                raise RuntimeError(
                    "train.tensorboard=on, but the tensorboard package is missing"
                ) from err
            warnings.warn("tensorboard is not installed: logging to log.jsonl only", stacklevel=2)

    @property
    def tensorboard(self) -> bool:
        return self._tb is not None

    def write(self, step: int, kind: str, values: Mapping[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            line = json.dumps({"step": step, "kind": kind, **values}, ensure_ascii=False)
            handle.write(line + "\n")
        if self._tb is not None:
            for key, value in values.items():
                number = _scalar(value)
                if number is not None:
                    self._tb.add_scalar(f"{kind}/{key}", number, step)
            self._tb.flush()

    def audio(self, tag: str, audio: Tensor, step: int, sample_rate: int) -> None:
        if self._tb is not None:
            self._tb.add_audio(tag, audio.detach().float().cpu()[None], step, sample_rate)

    def image(self, tag: str, image: Tensor, step: int) -> None:
        if self._tb is not None:
            self._tb.add_image(tag, image, step, dataformats="CHW")

    def text(self, tag: str, text: str, step: int) -> None:
        if self._tb is not None:
            self._tb.add_text(tag, text, step)

    def flush(self) -> None:
        if self._tb is not None:
            self._tb.flush()

    def close(self) -> None:
        if self._tb is not None:
            self._tb.close()
            self._tb = None


def _load_optimizer(optimizer: torch.optim.Optimizer, state: dict[str, Any]) -> None:
    """Moments from ``state``; settings of the groups stay those of the current config."""
    own = [
        {key: group[key] for key in ("weight_decay", "betas", "lr_scale") if key in group}
        for group in optimizer.param_groups
    ]
    optimizer.load_state_dict(state)
    for group, settings in zip(optimizer.param_groups, own, strict=True):
        group.update(settings)


class Trainer:
    """Training of one model: ``Trainer(cfg, "runs/name").train()``.

    ``resume`` continues the run from ``<output>/ckpt/last``; ``branch_from`` is the trunk
    checkpoint directory for a cooldown branch (see README.md); ``init_from`` is a
    checkpoint directory (training or deliverable) from which only the model weights, ``Stats``
    and, if the source run passed ``gan_start``, the judges are taken: step, optimizers, sampler
    and schedules start afresh (fine-tuning on new data or with frozen parts, ``train.freeze``);
    ``extractor`` is a ready SSL model for the critics (a stub in tests), otherwise it is loaded
    from ``train.critic_ssl_model``; ``stress_fit_steps`` is the length of the stress detector
    pre-phase.
    """

    wave_critics: tuple[str, ...] = WAVE_CRITICS

    def __init__(
        self,
        cfg: Config,
        output: str | Path,
        *,
        device: str | torch.device = "cpu",
        resume: bool = False,
        branch_from: str | Path | None = None,
        init_from: str | Path | None = None,
        extractor: FeatureExtractor | None = None,
        stress_fit_steps: int = STRESS_FIT_STEPS,
        quiet: bool = False,
    ) -> None:
        if sum((resume, branch_from is not None, init_from is not None)) > 1:
            raise ValueError("resume, branch_from and init_from are mutually exclusive")
        self.cfg = cfg.validate()
        train = cfg.train
        self.output = Path(output)
        self.device = torch.device(device)
        self.quiet = quiet
        self.hop = cfg.audio.hop
        self.weights = {**DEFAULT_LOSS_WEIGHTS, **train.weights}
        (self.output / CKPT).mkdir(parents=True, exist_ok=True)
        seed_everything(train.seed)
        cuda = self.device.type == "cuda"
        if cuda:  # generator fp32 matmuls run on tensor cores (training only)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        source = find_last(self.output) if resume else branch_from
        loaded = self._read(Path(source)) if source is not None else None
        initial = self._read_init(Path(init_from)) if init_from is not None else None
        if initial is not None:
            self._adopt(initial.cfg, initial.stats.speakers)
        cfg = self.cfg  # with the voices and synthesis settings of the checkpoint
        stats = loaded[1] if loaded else initial.stats if initial else None
        # base model moved to another speaker list: voice Stats of new speakers come from data
        self.voice_transfer: dict[str, Any] | None = None
        self.grown: dict[str, Any] | None = None
        if loaded is None and initial is not None and initial.stats.speakers != cfg.model.speakers:
            data_stats = load_stats(cfg.data.prepared_dir)
            stats = merge_stats(initial.stats, data_stats, cfg.model.speakers)
        self.train_set = SpeechDataset(cfg, "train", stats=stats)
        self.stats: Stats = self.train_set.stats
        self.val_set: SpeechDataset | None = None
        try:
            # validation reads the same phrases at every eval: cache on first access
            self.val_set = SpeechDataset(cfg, "validation", stats=self.stats, cache=True)
        except FileNotFoundError:
            self._say("no validation split: evaluation during training is off")
        # before building the model: with data.leakage=error the refusal must be cheap
        self.leakage: dict[str, Any] | None = self._check_leakage() if train.check_leakage else None

        self.model = Vocula(cfg, self.stats).to(self.device)
        self.disc = Discriminators().to(self.device)
        if cuda and train.disc_channels_last:  # before the optimizer: its state uses this layout
            self.disc.use_channels_last()
        self.critics = self._build_critics(extractor).to(self.device)
        audio = cfg.audio
        self.spectral = SpectralLoss(
            audio.sample_rate, mel_fft=audio.mel_fft, hop=audio.hop, n_mels=audio.n_mels
        ).to(self.device)
        if initial is not None:
            self._init_weights(initial)
            if not self._judges_loaded and train.gan_start < initial.cfg.train.gan_start:
                warnings.warn(
                    f"{init_from}: the checkpoint has no judges (a deliverable or a step before "
                    f"gan_start), but train.gan_start={train.gan_start}: GAN will start with "
                    "random judges",
                    stacklevel=2,
                )
        self.frozen = self._freeze(train.freeze, train.trainable)

        # Weight decay only for matrices and conv kernels: there is no point pulling biases,
        # norms and renderer scalars to zero. Fused AdamW on CUDA is one kernel per group, with
        # the same state dict as the plain one.
        # Voice tables are a separate group: no decay (it pulls the voice to zero)
        # and their own LR (``lr_scale`` relative to the global one, train.voice_lr).
        named = [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]
        params = [p for n, p in named if not is_voice_param(n)]
        voice_scale = train.voice_lr / train.lr if train.voice_lr > 0 else 1.0
        groups = [
            {"params": [p for p in params if p.ndim >= 2], "weight_decay": train.weight_decay},
            {"params": [p for p in params if p.ndim < 2], "weight_decay": 0.0},
            {
                "params": [p for n, p in named if is_voice_param(n)],
                "weight_decay": 0.0,
                "lr_scale": voice_scale,
            },
        ]
        betas = (float(train.betas[0]), float(train.betas[1]))
        # ``fused`` is passed only on CUDA: an explicit ``fused=False`` imports torch._dynamo
        fused: dict[str, Any] = {"fused": True} if cuda else {}
        self.opt_g = torch.optim.AdamW(
            [group for group in groups if group["params"]], lr=train.lr, betas=betas, **fused
        )
        self.d_params: list[nn.Parameter] = [
            *self.disc.parameters(),
            *self.critics.d_parameters(),
        ]
        self.opt_d = torch.optim.AdamW(
            self.d_params, lr=train.d_lr, betas=betas, weight_decay=0.0, **fused
        )

        self.amp_dtype: torch.dtype | None = None
        if train.amp != "off" and cuda:
            self.amp_dtype = torch.bfloat16 if train.amp == "bf16" else torch.float16
        elif train.amp != "off":
            self._say(f"AMP ({train.amp}) works only on CUDA: computing in float32")
        # discriminators have their own precision: the generator may run in float32, judges in bf16
        self.disc_dtype: torch.dtype | None = (
            torch.bfloat16 if train.disc_amp == "bf16" and cuda else None
        )
        self.scaler = torch.amp.GradScaler(
            self.device.type, enabled=self.amp_dtype == torch.float16
        )

        self.ema = EMA(self.model, train.ema)

        self.step_index = 0
        self.batches = 0  # batches taken from the loader (for the sampler state)
        self.scales: dict[str, Tensor] = {}  # balance factors of the last paired step
        self.critic_since: int | None = None  # step from which the critics are active
        self.last_val: dict[str, float] = {}
        self.last_val_step: int | None = None
        # On CUDA the step does not wait for the GPU: metrics and the non-finite flag stay on the
        # device until logging.
        self.defer = cuda
        self._nonfinite = torch.zeros((), dtype=torch.bool, device=self.device)
        self._rng: dict[str, Any] | None = None
        if train.preload:
            started = time.perf_counter()
            rows = self.train_set.preload()
            self._say(f"train in memory: {rows} rows in {time.perf_counter() - started:.1f} s")
        self.loader = make_loader(self.train_set, cfg, train=True)
        self.sampler: Any = self.loader.batch_sampler
        if self.train_set.crops:
            self._say(f"short sentence crops: {self.train_set.crops}")
        if self.sampler.fixed is not None:
            pool = len(self.train_set.lengths) - self.sampler.fixed
            self._say(
                f"replay {cfg.data.replay:.0%}: an epoch is {self.sampler.fixed} voice rows and "
                f"{self.sampler.quota} from the base pool ({pool} rows)"
            )
        self._iter: Iterator[Batch] | None = None
        if loaded is not None:
            self._restore(loaded[0], loaded[2], branch=branch_from is not None)

        self.forward: Callable[..., dict[str, Tensor]] = self.model
        if train.compile:
            self.forward = torch.compile(self.model)
        elif train.compile_modules:
            for name in COMPILED_MODULES:
                module = getattr(self.model, name, None)
                if module is not None:
                    module.compile(dynamic=True)
        if cuda and train.compile_disc:
            # judges are back-propagated twice (wave gradient and D step): without this flag
            # compile fails on donated buffers
            import torch._functorch.config as functorch_config

            functorch_config.donated_buffer = False
            self.disc.compile(dynamic=True)
        self.profiler = Profiler(self.device)
        self.log = RunLog(self.output, train.tensorboard)
        cfg.save(self.output / checkpoint.CONFIG)
        self._record_start(resume, branch_from, init_from, loaded, initial)
        self._sample_rows = self._pick_samples()
        if self.critics.needs_stress_fit:
            self._fit_stress(stress_fit_steps)

    # ----------------------------------------------------------------------------------------
    # utilities
    # ----------------------------------------------------------------------------------------

    def _build_critics(self, extractor: FeatureExtractor | None) -> Critics:
        """Critics of the run. A subclass may add its own wave losses to ``g_losses``: name them
        in ``wave_critics`` and give them a weight in ``self.weights``."""
        return Critics(self.cfg, extractor)

    def _say(self, message: str) -> None:
        if not self.quiet:
            print(f"[{self.cfg.name}] {message}", file=sys.stderr, flush=True)

    def _autocast(self) -> torch.autocast:
        return torch.autocast(
            self.device.type, dtype=self.amp_dtype, enabled=self.amp_dtype is not None
        )

    def _to_device(self, batch: Batch) -> Batch:
        out = {
            key: value.to(self.device, non_blocking=True) if isinstance(value, Tensor) else value
            for key, value in batch.items()
        }
        # lengths on the host: crop size and other shapes are computed without a GPU sync
        out["n_frames_list"] = [int(n) for n in batch["n_frames"].tolist()]
        return out

    def _disc(self, wave: Tensor) -> list[DiscOutput]:
        """Discriminator pass in their precision (``train.disc_amp``), outputs in float32."""
        return disc_outputs(self.disc, wave, self.disc_dtype)

    def _disc_cache(self) -> Any:
        """weight_norm cache for one pass of the judges; not used with ``compile_disc``."""
        if self.cfg.train.compile_disc and self.device.type == "cuda":
            return nullcontext()
        return parametrize.cached()

    def _flag(self, value: Tensor) -> None:
        """Deferred check: a non-finite value raises the flag on the device."""
        self._nonfinite |= ~torch.isfinite(value.detach()).all()

    def _raise_nonfinite(self, step: int) -> None:
        """Check the accumulated flag (one sync); called before logging, eval, saving and
        stopping, so a broken step never reaches a checkpoint."""
        if self.defer and bool(self._nonfinite):
            raise FloatingPointError(
                f"loss or gradient norm is non-finite at step {step} or earlier; "
                "continue from the last checkpoint (--resume)"
            )

    def _next_batch(self) -> Batch:
        if self._iter is None:
            self._iter = iter(self.loader)
            # Creating the iterator itself draws a number from the global generator, so the saved
            # state is restored after it, as it would be in an uninterrupted run.
            self._restore_rng()
        batch = next(self._iter)
        self.batches += 1
        return self._to_device(batch)

    def _rng_state(self) -> dict[str, Any]:
        cuda = self.device.type == "cuda"
        return {
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if cuda else [],
        }

    def _restore_rng(self) -> None:
        state, self._rng = self._rng, None
        if state is None:
            return
        torch.set_rng_state(state["torch"])
        if state["cuda"] and self.device.type == "cuda":
            torch.cuda.set_rng_state_all(state["cuda"])

    def _fit_stress(self, steps: int) -> None:
        """Stress critic pre-phase on recordings (batches before stress dropout), once per run."""
        loader = make_loader(
            self.train_set,
            self.cfg,
            train=True,
            seed=self.cfg.train.seed + _STRESS_FIT_SEED,
            num_workers=0,
        )
        loss, accuracy = self.critics.fit_stress((self._to_device(b) for b in loader), steps)
        self.log.write(self.step_index, "stress_fit", {"loss": loss, "accuracy": accuracy})
        self._say(f"stress detector: {steps} steps, loss {loss:.3f}, accuracy {accuracy:.3f}")

    # ----------------------------------------------------------------------------------------
    # checkpoints
    # ----------------------------------------------------------------------------------------

    def _adopt(self, saved: Config, speakers: Sequence[str]) -> None:
        """Voices (with ``train.voice_extend``) and synthesis settings of the checkpoint the run
        starts from or continues."""
        cfg = self.cfg
        if cfg.train.voice_extend:  # its voices plus new ones from model.speakers, by name
            names = extend_speakers(speakers, cfg.model.speakers)
            cfg = cfg.replace(model={"speakers": list(names)}).validate()
        self.cfg = inherit_inference(cfg, saved)

    def _read(self, source: Path) -> tuple[dict[str, Tensor], Stats, dict[str, Any]]:
        model, saved, stats, meta = checkpoint.load(source, "cpu", deploy=False)
        raw = json.loads((source / checkpoint.CONFIG).read_text(encoding="utf-8"))
        if saved_tables(meta, raw["model"]) != current_tables(self.cfg.model.languages):
            # optimizer and EMA state have the old size: resuming is impossible
            raise ValueError(
                f"{source}: checkpoint with an old frontend inventory: resume and branches need "
                "code with the same inventory; for a new inventory use --init-from (tables grow)"
            )
        self._adopt(saved, stats.speakers)
        if not same_weights(saved.model, self.cfg.model) or saved.audio != self.cfg.audio:
            raise ValueError(
                f"{source}: the checkpoint model and audio sections differ from the config"
            )
        path = source / TRAIN_STATE
        if not path.is_file():
            raise FileNotFoundError(f"{source}: no {TRAIN_STATE}: not a training checkpoint")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state.get("format") != STATE_FORMAT:
            raise ValueError(f"{path}: state format {state.get('format')!r}")
        return model.state_dict(), stats, state

    def _read_init(self, source: Path) -> Base:
        """Checkpoint for ``init_from`` without building the model: weights, ``Stats``, train state.

        The base model's frontend inventory may be older or have fewer languages: the
        vocabulary tables then grow by name in ``_init_weights`` (``train.grow``)."""
        base = read_base(source, self.cfg.model.languages)
        saved = base.cfg
        if not same_architecture(saved.model, self.cfg.model) or saved.audio != self.cfg.audio:
            raise ValueError(
                f"{source}: the checkpoint model and audio sections differ from the config (beyond "
                "the speaker list and vocabulary sizes): the weights will not fit this model"
            )
        path = source / TRAIN_STATE
        if path.is_file():
            base.state = torch.load(path, map_location="cpu", weights_only=True)
        return base

    def _init_weights(self, base: Base) -> None:
        """Model weights from the ``init_from`` checkpoint; judges if that run passed gan_start.

        Vocabulary tables of an old inventory grow by name (``grow_state``), voice tables are
        rebuilt by speaker names (``transfer_state``). A training-only module (mel head) stays
        random when loading a deliverable checkpoint.
        """
        weights, base_stats, state, saved = base.weights, base.stats, base.state, base.cfg
        if base.grows:
            weights, self.grown = grow_state(weights, base.tables, base.target)
            self._say(
                "base vocabularies grew: "
                + ", ".join(
                    f"{kind} +{len(self.grown[kind])}"
                    for kind in ("symbols", "chars", "art")
                    if self.grown[kind]
                )
            )
        if base_stats.speakers != self.stats.speakers:
            weights, self.voice_transfer = transfer_state(
                weights, base_stats, self.stats, self.cfg.train.voice_init
            )
            new = self.voice_transfer["new"]
            self._say(
                f"voices: {len(self.voice_transfer['kept'])} from the base, {len(new)} new "
                f"(initialized from {self.cfg.train.voice_init})"
            )
        missing, unexpected = self.model.load_state_dict(weights, strict=False)
        fresh = tuple(f"{name}." for name in TRAIN_ONLY)
        bad = [key for key in missing if not key.startswith(fresh)]
        if bad or unexpected:
            raise ValueError(f"init_from weights do not match the model: {(bad + unexpected)[:5]}")
        self._judges_loaded = False
        if state is None or int(state.get("step", 0)) < saved.train.gan_start:
            return
        self.disc.load_state_dict(state["disc"])
        if set(state["critics"]) == set(self.critics.state_dict()):
            self.critics.load_state_dict(state["critics"])
            if self.critics.stress is not None and bool(self.critics.stress.fitted):
                self.critics.stress.freeze()
        self._judges_loaded = True

    def _freeze(self, prefixes: Sequence[str], trainable: Sequence[str] = ()) -> list[str]:
        """``train.freeze``: parameters with these name prefixes are not trained;
        ``train.trainable``: only parameters matching these patterns (fnmatch) are trained."""
        names = [name for name, _ in self.model.named_parameters()]
        frozen: list[str] = []
        if trainable:
            keep = set(select_trainable(names, trainable))
            frozen += [name for name in names if name not in keep]
        for prefix in prefixes:
            matched = [n for n in names if n == prefix or n.startswith(prefix.rstrip(".") + ".")]
            if not matched:
                raise ValueError(f"train.freeze: no model parameters with the prefix {prefix!r}")
            frozen += matched
        params = dict(self.model.named_parameters())
        for name in frozen:
            params[name].requires_grad_(False)
        return sorted(set(frozen))

    def _check_leakage(self) -> dict[str, Any]:
        """Texts shared by train ↔ held-out splits and ``data.testsets`` (``data.leakage``)."""
        testsets = self.cfg.data.testsets
        if testsets and not Path(testsets).is_dir():
            self._say(f"WARNING, data.testsets: no directory {testsets}, leaks into it not checked")
            testsets = ""
        report = leakage_check.check_training_sets(self.cfg, testsets=testsets or None)
        leakage_check.enforce(report, self.cfg.data.leakage, "training set", self._say)
        return report

    def _data_info(self) -> list[dict[str, Any]]:
        """Run datasets: directory, frontend fingerprint, split rows, repeat."""
        valid = {root: rows for root, rows, _ in self.val_set.passes} if self.val_set else {}
        info = []
        for root, rows, repeat in self.train_set.passes:
            manifest = json.loads((Path(root) / MANIFEST).read_text(encoding="utf-8"))
            info.append(
                {
                    "dir": root,
                    "frontend": manifest.get("frontend"),
                    "drift": not same_frontend(manifest.get("frontend"), self.cfg.model.languages),
                    "train": rows,
                    "validation": valid.get(root, 0),
                    "repeat": repeat,
                }
            )
        return info

    def _leakage_info(self) -> dict[str, Any] | None:
        """Leakage check summary for ``run.json`` and the log; ``None`` if the check is off."""
        if self.leakage is None:
            return None
        return {
            "mode": self.cfg.data.leakage,
            "leaks": int(self.leakage.get("leaks", 0)),
            "pairs": dict(self.leakage.get("pairs", {})),
            "examples": list(self.leakage.get("examples", []))[:5],
        }

    def _record_start(
        self,
        resume: bool,
        branch_from: str | Path | None,
        init_from: str | Path | None,
        loaded: Any,
        initial: Any,
    ) -> None:
        """``run.json`` on a fresh start; an event in the log when continuing."""
        now = datetime.now().astimezone().isoformat(timespec="seconds")
        data = self._data_info()
        repeats = {item["dir"]: item["repeat"] for item in data if item["repeat"] != 1}
        if self.leakage is not None and self.leakage.get("leaks"):
            self.log.write(self.step_index, "leakage", self._leakage_info() or {})
        if resume or branch_from is not None:
            kind = "resume" if resume else "branch"
            values: dict[str, Any] = {"time": now, "from": str(branch_from or "last")}
            values["frontend"] = fingerprint(self.cfg.model.languages)
            self.log.write(self.step_index, kind, values)
            return
        info = {
            "name": self.cfg.name,
            "started": now,
            "device": str(self.device),
            "frontend": fingerprint(self.cfg.model.languages),
            "data": data,
            "init_from": str(init_from) if init_from is not None else None,
            # with train.trainable there are hundreds of frozen names: run.json keeps only the count
            "freeze": len(self.frozen) if self.cfg.train.trainable else self.frozen,
            "trainable": list(self.cfg.train.trainable),
            "voice_transfer": self.voice_transfer,
            "grown": self.grown,
            "leakage": self._leakage_info(),
            "versions": _versions(),
        }
        (self.output / RUN_INFO).write_text(
            json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        if initial is not None:
            judges = getattr(self, "_judges_loaded", False)
            values = {"from": str(init_from), "judges": judges}
            if self.voice_transfer is not None:
                values["new_voices"] = len(self.voice_transfer["new"])
            if self.grown is not None:
                values["grown"] = {k: len(self.grown[k]) for k in ("symbols", "chars", "art")}
            self.log.write(0, "init_from", values)
        if repeats:
            self.log.write(0, "data", {"repeat": repeats})

    def _restore(self, weights: dict[str, Tensor], state: dict[str, Any], *, branch: bool) -> None:
        train = self.cfg.train
        step = int(state["step"])
        saved = state["config"]["train"]
        if branch:
            expected = decay_start(train.steps, train.decay_frac)
            if step != expected:
                raise ValueError(
                    f"a {train.steps}-step branch starts at step {expected} "
                    f"(schedule.trunk_steps), but the checkpoint was taken at step {step}"
                )
            if step > decay_start(int(saved["steps"]), float(saved["decay_frac"])):
                raise ValueError(
                    "the trunk is already cooling down at this step: branch from the plateau"
                )
        else:
            changed = sorted(k for k, v in self.cfg.to_dict()["train"].items() if saved.get(k) != v)
            if changed:
                self._say(f"resuming with a changed train section: {', '.join(changed)}")
        self.model.load_state_dict(weights)
        self.ema.load_state_dict(state["ema"])
        _load_optimizer(self.opt_g, state["opt_g"])
        self.disc.load_state_dict(state["disc"])
        same_critics = set(state["critics"]) == set(self.critics.state_dict())
        if same_critics:
            self.critics.load_state_dict(state["critics"])
            if self.critics.stress is not None and bool(self.critics.stress.fitted):
                self.critics.stress.freeze()
        if same_critics or not self.critics.d_parameters():
            try:
                _load_optimizer(self.opt_d, state["opt_d"])
            except ValueError:
                same_critics = False
        if not same_critics:
            self._say("the critic set differs from the checkpoint: critics start from scratch")
        if self.scaler.is_enabled() and state["scaler"]:
            self.scaler.load_state_dict(state["scaler"])
        self.sampler.load_state(state["sampler"])
        self.batches = int(state["sampler"]["drawn"])
        self._rng = state["rng"]
        self.scales = {
            key: torch.tensor(float(value), device=self.device)
            for key, value in state["scales"].items()
        }
        self.critic_since = state["critic_since"]
        self.last_val = dict(state.get("last_val", {}))
        self.last_val_step = state.get("last_val_step")
        self.step_index = step

    def _state(self) -> dict[str, Any]:
        return {
            "format": STATE_FORMAT,
            "step": self.step_index,
            "config": self.cfg.to_dict(),
            "ema": self.ema.state_dict(),
            "opt_g": self.opt_g.state_dict(),
            "opt_d": self.opt_d.state_dict(),
            "disc": self.disc.state_dict(),
            "critics": self.critics.state_dict(),
            "scaler": self.scaler.state_dict(),
            "sampler": self.sampler.state(self.batches),
            "rng": self._rng if self._rng is not None else self._rng_state(),
            "scales": _floats(self.scales),
            "critic_since": self.critic_since,
            "last_val": dict(self.last_val),
            "last_val_step": self.last_val_step,
        }

    def _dur_scale(self, prefix: str, current: Tensor) -> float | None:
        """Duration factor for the deliverable from the last eval: ``current / syn_dur_ratio``
        (raw weights and EMA have different biases). ``None`` if nothing to calibrate or off."""
        if not self.cfg.train.calibrate_durations:
            return None
        ratio = self.last_val.get(f"{prefix}syn_dur_ratio")
        if ratio is None or not math.isfinite(ratio) or ratio <= 0.0:
            return None
        return float(current) / float(ratio)

    def _write(self, target: Path, state: dict[str, Any], *, deploy: bool) -> Path:
        tmp = target.with_name(target.name + ".tmp")
        shutil.rmtree(tmp, ignore_errors=True)
        step, extra = self.step_index, {"val": self.last_val}
        checkpoint.save(tmp, self.model, self.cfg, self.stats, step=step, extra=extra)
        torch.save(state, tmp / TRAIN_STATE)
        if deploy:
            raw = {key: value.detach() for key, value in self.model.state_dict().items()}
            for name, weights, prefix in (
                (DEPLOY_RAW, raw, ""),
                (DEPLOY_EMA, self.ema.shadow, "ema/"),
            ):
                info: dict[str, Any] = {**extra, "weights": "raw" if not prefix else "ema"}
                scale = self._dur_scale(prefix, weights["dur_scale"])
                if scale is not None:
                    # tempo correction applies only to deliverable copies; the trained model never
                    # sees it
                    weights = {**weights, "dur_scale": weights["dur_scale"].new_tensor(scale)}
                    info["dur_scale"] = scale
                    info["dur_scale_from_step"] = self.last_val_step
                checkpoint.save(
                    tmp / name,
                    self.model,
                    self.cfg,
                    self.stats,
                    step=step,
                    extra=info,
                    deploy=True,
                    state=weights,
                )
        _swap(tmp, target)
        return target

    def save(self, *, pinned: bool = False) -> Path:
        """Save ``last``; with ``pinned`` also ``step-XXXXXXX`` with the deliverable export.

        The deferred non-finite flag is checked before writing. A deliverable with tempo
        calibration needs an eval at this step: if there was none (the branch step is not a
        multiple of ``eval_every``), it is run here.
        """
        self._raise_nonfinite(self.step_index)
        calibrate = pinned and self.cfg.train.calibrate_durations and self.val_set is not None
        if calibrate and self.last_val_step != self.step_index:
            self.validate()
        state = self._state()
        root = self.output / CKPT
        target = self._write(root / LAST, state, deploy=False)
        if pinned:
            target = self._write(root / step_name(self.step_index), state, deploy=True)
        return target

    # ----------------------------------------------------------------------------------------
    # step
    # ----------------------------------------------------------------------------------------

    def _set_lr(self, step: int) -> tuple[float, float]:
        train = self.cfg.train
        lr = wsd_lr(step, train)
        # discriminators switch on mid-training, already on the plateau: they need no warmup
        d_lr = train.d_lr * wsd_factor(step, train, warmup=1)
        for group in self.opt_g.param_groups:
            group["lr"] = lr * group.get("lr_scale", 1.0)
        for group in self.opt_d.param_groups:
            group["lr"] = d_lr
        return lr, d_lr

    def _clip(self, params: Sequence[nn.Parameter] | Iterator[nn.Parameter]) -> Tensor:
        # With GradScaler an infinite gradient is a normal case (the step is skipped and the scale
        # drops); without it this is a failure, and silently training on is not allowed. In
        # deferred mode the check does not wait for the GPU: the flag is raised here and the error
        # at the next log.
        scaled = self.scaler.is_enabled()
        norm = torch.nn.utils.clip_grad_norm_(
            params, self.cfg.train.grad_clip, error_if_nonfinite=not (scaled or self.defer)
        )
        if self.defer and not scaled:
            self._flag(norm)
        return norm

    def _mel_target(self, wave: Tensor) -> Tensor:
        """Log-mel of the recording for the mel head ``[B, F, n_mels]``.

        ``LogMel`` centers frame ``f`` at sample ``f·hop``, while a decoder frame covers samples
        ``[f·hop, (f+1)·hop)``; a half-frame shift puts the window at its middle.
        """
        half = self.hop // 2
        with torch.no_grad():
            return self.spectral.logmel(F.pad(wave[:, half:], (0, half)))

    def _drop_stress(self, batch: Batch, generator: torch.Generator) -> tuple[Batch, Tensor | bool]:
        if self.model.accentor is None or self.cfg.train.stress_drop == "none":
            return batch, False
        return stress_dropout(batch, self.cfg.train, generator)

    def _critics_on(self, step: int) -> bool:
        if not critics_active(step, self.cfg.train):
            return False
        if self.critic_since is None:
            self.critic_since = step
        return True

    def _critic_ramp(self, step: int) -> float:
        """Critic ramp-up over ``critic_ramp`` steps from switch-on (in a branch, from its
        start)."""
        since = step if self.critic_since is None else self.critic_since
        return min(1.0, (step - since + 1) / max(self.cfg.train.critic_ramp, 1))

    def _plan_sample(
        self, inputs: Batch, hard: Tensor | bool, generator: torch.Generator
    ) -> Tensor:
        """Planner sample with gradient: input of the monotony critic in a paired step.

        Conditions as in synthesis: controls predicted from text, temperature 1. Encoder and
        accentor run without gradient: the prosody critic trains only the planner.
        """
        model = self.model
        with self._autocast():
            with torch.no_grad():
                h, stress_exp, _, _, mask = model.text(inputs, hard=hard)
                values = model.controls.predict(h, mask).float()
                values = values.clamp(-CONTROL_CLIP, CONTROL_CLIP)
            c = model.controls.embed(values, inputs["speaker"])
            g = model.planner.condition(h, stress_exp, inputs, c)
            return model.planner.sample(g, inputs["n_units"], temperature=1.0, generator=generator)

    def _d_step(self) -> None:
        """Judges' step (on the last microbatch, before the generator loss). The weight_norm cache
        of their pass is closed by now: otherwise the generator would see stale weights."""
        self.scaler.unscale_(self.opt_d)
        self._clip(self.d_params)
        self.scaler.step(self.opt_d)
        self.opt_d.zero_grad(set_to_none=True)

    def _wave_grad(
        self, loss: Tensor, wave: Tensor, *, allow_unused: bool = False
    ) -> Tensor | None:
        """Gradient of a judge loss w.r.t. the wave. Under fp16 the judge runs in half precision
        and a small gradient would underflow, so the loss is scaled as in a plain ``backward``."""
        grad = torch.autograd.grad(self.scaler.scale(loss), wave, allow_unused=allow_unused)[0]
        return None if grad is None else grad / self.scaler.get_scale()

    def _check(self, total: Tensor, step: int, logs: dict[str, Tensor]) -> None:
        if self.defer:
            self._flag(total)
            return
        if not bool(torch.isfinite(total)):
            values = {key: float(value) for key, value in logs.items()}
            raise FloatingPointError(f"step {step}: non-finite loss: {values}")

    def _adversarial(
        self,
        batch: Batch,
        inputs: Batch,
        hard: Tensor | bool,
        wave: Tensor,
        rec_grad: Tensor,
        step: int,
        generator: torch.Generator,
        share: float,
        last: bool,
        logs: dict[str, Tensor],
    ) -> tuple[Tensor, Tensor]:
        """GAN and critics of a paired step: ``(addition to the wave gradient, loss bypassing the
        wave)``.

        ``rec_grad`` is the reconstruction gradient **with the mel weight before decay**
        (``weights["mel"]``): the balance is measured against it. Otherwise GAN would shrink along
        with the mel weight, and the 10 → 3 decay would not strengthen GAN relative to the
        spectral loss.
        """
        train, w = self.cfg.train, self.weights
        lengths = batch["n_frames"] * self.hop
        fake, real, index = crops(
            wave,
            batch["wave"],
            lengths,
            train.crop_samples,
            train.crops,
            generator,
            min_length=min(batch["n_frames_list"]) * self.hop,
        )
        critics_on = self._critics_on(step)
        plan_y: Tensor | None = None
        if critics_on and self.critics.monotony is not None:
            plan_y = self._plan_sample(inputs, hard, generator)

        with self._disc_cache():
            d_loss = discriminator_loss(self._disc(real), self._disc(fake.detach()))
        d_total = d_loss
        if critics_on:
            for key, value in self.critics.d_losses(
                batch, wave, plan_y, generator=generator
            ).items():
                d_total = d_total + value
                logs[f"d_{key}"] = value.detach()
        logs["d_loss"] = d_loss.detach()
        self.scaler.scale(d_total * share).backward()
        if last:
            self._d_step()

        with _frozen(self.disc), self._disc_cache():
            with torch.no_grad():
                reference = self._disc(real)
            adv, matching = generator_gan_loss(reference, self._disc(fake))
        gan_grad = self._wave_grad(adv + w["feature_matching"] * matching, wave)
        assert gan_grad is not None
        # norms on the crop samples: the discriminators did not see the rest of the wave
        rec_norm = rec_grad.gather(1, index).norm()
        gan_norm = gan_grad.gather(1, index).norm()
        scale = gan_scale(
            rec_norm, gan_norm, train.gan_ratio, train.gan_scale_max, gan_ramp(step, train)
        )
        extra = scale * gan_grad
        direct = wave.new_zeros(())
        self.scales["gan"] = scale
        logs |= {
            "adv": adv.detach(),
            "fm": matching.detach(),
            "gan_scale": scale,
            # share of steps in the log window where the factor hit the cap
            "gan_scale_at_max": (scale >= AT_MAX * train.gan_scale_max).float(),
            "rec_grad": rec_norm,
            "gan_grad": gan_norm,
        }
        if critics_on:
            ramp = self._critic_ramp(step)
            terms = self.critics.g_losses(inputs, wave, plan_y, paired=True, generator=generator)
            for key in self.wave_critics:
                if key not in terms:
                    continue
                grad = self._wave_grad(terms[key], wave, allow_unused=True)
                logs[f"g_{key}"] = terms[key].detach()
                if grad is None:
                    continue
                factor = critic_balance(
                    key,
                    rec_grad,
                    grad,
                    train.gan_ratio * w[key],
                    train.critic_scale_max,
                    ramp,
                    self.scales,
                )
                extra = extra + factor * grad
                # A step where the critic had nothing to judge (or the ramp is still 0) is left out
                # of the ``scale_*`` window means: they are divided by ``live_<critic>``
                # (window_means).
                live = factor > 0
                logs[f"scale_{key}"] = factor
                ceiling = AT_MAX * ramp * train.critic_scale_max
                logs[f"scale_{key}_at_max"] = ((factor >= ceiling) & live).float()
                logs[f"{LIVE}{key}"] = live.float()
            if "critic_monotony" in terms:
                direct = w["critic_monotony"] * ramp * terms["critic_monotony"]
                logs["g_critic_monotony"] = terms["critic_monotony"].detach()
        return extra, direct

    def _paired(
        self, batch: Batch, step: int, generator: torch.Generator, share: float, last: bool
    ) -> dict[str, Tensor]:
        train, prof = self.cfg.train, self.profiler
        inputs, hard = self._drop_stress(batch, generator)
        tf_prob = tf_probability(step, train)
        with _section("forward"), self._autocast():
            out = self.forward(inputs, tf_prob=tf_prob, hard_stress=hard, generator=generator)
        prof.mark("forward")
        with _section("dsp_losses"):
            wave, grad, reference, side, logs = self._reconstruction(batch, out, step)
        prof.mark("dsp_losses")
        if step >= train.gan_start:
            with _section("disc"):
                extra, direct = self._adversarial(
                    batch, inputs, hard, wave, reference, step, generator, share, last, logs
                )
            grad, side = grad + extra, side + direct
            prof.mark("disc")
        self._check(logs["loss"] + side.detach(), step, logs)
        with _section("backward"):
            self.scaler.scale((side + (wave * grad).sum()) * share).backward()
        return logs

    def _reconstruction(
        self, batch: Batch, out: dict[str, Tensor], step: int
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, dict[str, Tensor]]:
        """Paired-step losses bypassing the judges: ``(wave, reconstruction gradient w.r.t. it,
        the same with the mel weight before decay (the balance reference), sum of other losses,
        log)``."""
        train, w = self.cfg.train, self.weights
        wave, mask = out["wave"], out["frame_mask"]
        terms = self.spectral.terms(wave, batch["wave"], batch["n_frames"] * self.hop)
        w_mel = mel_weight(step, train)
        rest = w["stft"] * terms["stft"] + w["outlier"] * terms["outlier"]
        if w["spread"] > 0.0:  # over-smoothing penalty; logged either way
            rest = rest + w["spread"] * terms["spread"]
        rec = rest + w_mel * terms["mel"]
        parts = {
            "mel_head": mel_head_loss(out["mel_head"], self._mel_target(batch["wave"]), mask),
            "f0": f0_loss(out["f0_st"], batch["f0"], batch["f0_trust"], mask),
            "accent": out["loss_accent"],
            "controls": out["loss_controls"],
            "plan": out["loss_plan"],
            "share": out["loss_share"],
        }
        side = sum((w[key] * value.float() for key, value in parts.items()), wave.new_zeros(()))
        if w_mel == w["mel"]:
            grad = torch.autograd.grad(rec, wave)[0]
            reference = grad
        else:
            # mel weight decay: GAN and critic balance is measured against reconstruction with the
            # original weight
            mel_grad = torch.autograd.grad(terms["mel"], wave, retain_graph=True)[0]
            rest_grad = torch.autograd.grad(rest, wave)[0]
            grad = rest_grad + w_mel * mel_grad
            reference = rest_grad + w["mel"] * mel_grad
        # ratio < 1 after decay: this is how much stronger GAN and critics are vs reconstruction
        logs: dict[str, Tensor] = {key: value.detach() for key, value in (terms | parts).items()}
        logs["rec_ratio"] = grad.norm() / reference.norm().clamp_min(1e-12)
        logs["loss"] = (rec + side).detach()
        logs["accent_acc"] = out["accent_acc"].detach()
        logs["tf_true"] = out["tf_true"].detach()
        logs |= {k: v.detach() for k, v in out.items() if k.startswith(("plan_", "pitch_"))}
        logs["audio_s"] = batch["n_frames"].sum() * (self.hop / self.cfg.audio.sample_rate)
        return wave, grad, reference, side, logs

    def _unpaired(
        self, batch: Batch, step: int, generator: torch.Generator, share: float, last: bool
    ) -> dict[str, Tensor]:
        prof = self.profiler
        inputs, hard = self._drop_stress(batch, generator)
        with _section("forward"), self._autocast():
            out = self.model.unpaired(
                inputs, temperature=1.0, hard_stress=hard, generator=generator
            )
        prof.mark("forward")
        with _section("disc"):
            total, logs = self._unpaired_losses(batch, inputs, out, step, generator, share, last)
        prof.mark("disc")
        self._check(total.detach(), step, logs)
        with _section("backward"):
            self.scaler.scale(total * share).backward()
        return logs

    def _unpaired_losses(
        self,
        batch: Batch,
        inputs: Batch,
        out: dict[str, Tensor],
        step: int,
        generator: torch.Generator,
        share: float,
        last: bool,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Judges' step and adversarial terms of an unpaired step: ``(generator loss, log)``."""
        train, w = self.cfg.train, self.weights
        wave, frames = out["wave"], out["n_frames"]
        real_len, fake_len = batch["n_frames"] * self.hop, frames * self.hop
        # crop no longer than the shortest phrase on both sides: zero padding would give away the
        # synthesis (synthesis lengths are known only on the device, so this sync is unavoidable)
        shortest = min(batch["n_frames_list"]) * self.hop
        size = max(1, min(train.crop_samples, shortest, int(fake_len.min())))
        (real,) = random_crops([batch["wave"]], real_len, size, train.crops, generator)
        (fake,) = random_crops([wave], fake_len, size, train.crops, generator)
        critics_on = self._critics_on(step)
        plan_y = out["unit_y"] if critics_on and self.critics.monotony is not None else None
        logs: dict[str, Tensor] = {"unpaired": wave.new_ones(())}

        with self._disc_cache():
            d_loss = discriminator_loss(self._disc(real), self._disc(fake.detach()))
        d_total = d_loss
        if critics_on:
            synth = {"n_frames": frames, "n_units": batch["n_units"]}
            for value in self.critics.d_losses(
                batch, wave, plan_y, fake_batch=synth, generator=generator
            ).values():
                d_total = d_total + value
        logs["d_loss"] = d_loss.detach()
        self.scaler.scale(d_total * share).backward()
        if last:
            self._d_step()

        with _frozen(self.disc), self._disc_cache():
            logits = [item[0].float() for item in self._disc(fake)]
        adv = sum(((x - 1).square().mean() for x in logits), wave.new_zeros(())) / len(logits)
        total = self.scales["gan"] * adv
        logs["adv"] = adv.detach()
        if critics_on:
            ramp = self._critic_ramp(step)
            synth_batch = {**inputs, "dur": out["dur"], "n_frames": frames}
            terms = self.critics.g_losses(
                synth_batch, wave, plan_y, paired=False, generator=generator
            )
            for key in self.wave_critics:
                if key in terms and key in self.scales:
                    total = total + self.scales[key] * terms[key]
            if "critic_monotony" in terms:
                total = total + w["critic_monotony"] * ramp * terms["critic_monotony"]
        return total, logs

    def _step(self) -> dict[str, Tensor | float]:
        """One optimizer step without waiting for the GPU: metrics are tensors on the device."""
        train, prof = self.cfg.train, self.profiler
        step = self.step_index
        started = time.perf_counter()
        before = dict(prof.totals)
        prof.begin()
        lr, _ = self._set_lr(step)
        self.opt_g.zero_grad(set_to_none=True)
        self.opt_d.zero_grad(set_to_none=True)
        accum = max(1, train.grad_accum)
        sums: dict[str, Tensor] = {}
        counts: dict[str, int] = {}
        for micro in range(accum):
            with _section("data"):
                batch = self._next_batch()
            prof.mark("data")
            generator = step_generator(train.seed, step, micro)
            unpaired = (
                train.unpaired_frac > 0.0
                and step >= train.gan_start
                and (critics_active(step, train) or not train.critics)
                and float(torch.rand((), generator=generator)) < train.unpaired_frac
            )
            share, final = 1.0 / accum, micro == accum - 1
            parts = [self._paired(batch, step, generator, share, final and not unpaired)]
            if unpaired:
                extra = self._unpaired(batch, step, generator, share * train.unpaired_weight, final)
                parts.append({UNPAIRED_LOGS.get(key, key): value for key, value in extra.items()})
            for part in parts:
                for key, value in part.items():
                    sums[key] = sums[key] + value if key in sums else value
                    counts[key] = counts.get(key, 0) + 1
        with _section("optimizer"):
            self.scaler.unscale_(self.opt_g)
            norm = self._clip(self.model.parameters())
            self.scaler.step(self.opt_g)
            self.scaler.update()
            self.ema.update(self.model)
        prof.mark("backward")
        self.step_index += 1

        logs: dict[str, Tensor | float] = {key: value / counts[key] for key, value in sums.items()}
        logs |= {
            "grad_norm": norm,
            "lr": lr,
            "tf_prob": tf_probability(step, train),
            "mel_weight": mel_weight(step, train),
            "data_s": prof.totals["data"] - before["data"],
            "step_s": time.perf_counter() - started,
        }
        return logs

    def _resolve(self, values: Mapping[str, Tensor | float]) -> dict[str, float]:
        """Metric tensors → numbers in a single sync (``stack().tolist()``)."""
        tensors = {key: v for key, v in values.items() if isinstance(v, Tensor)}
        host: dict[str, float] = {}
        if tensors:
            flat = [v.detach().float().reshape(()).to(self.device) for v in tensors.values()]
            host = dict(zip(tensors, torch.stack(flat).tolist(), strict=True))
        return {key: host[key] if key in host else float(v) for key, v in values.items()}

    def step(self) -> dict[str, float]:
        """One optimizer step (``grad_accum`` microbatches); returns losses and measurements."""
        logs = self._step()
        self._raise_nonfinite(self.step_index)
        return window_means(self._resolve(logs), dict.fromkeys(logs, 1))

    # ----------------------------------------------------------------------------------------
    # validation
    # ----------------------------------------------------------------------------------------

    def _val_indices(self, count: int) -> list[int]:
        """Fixed selection: ``count`` phrases spread evenly over the split."""
        assert self.val_set is not None
        size = len(self.val_set)
        picked = np.linspace(0, size - 1, min(count, size)).round().astype(int)
        return sorted(set(picked.tolist()))

    def _val_batches(self) -> Iterator[Batch]:
        assert self.val_set is not None
        train = self.cfg.train
        indices = self._val_indices(train.validation_size)
        lengths = [self.val_set.lengths[i] for i in indices]
        budget = int(train.batch_seconds * self.cfg.audio.frame_rate)
        for rows in eval_batches(lengths, budget, train.max_batch):
            items = [self.val_set[indices[row]] for row in rows]
            yield self._to_device(collate(items, self.cfg))

    def _evaluate(self) -> dict[str, float]:
        """Metrics of the current model weights on the validation selection (model in ``eval``)."""
        assert self.val_set is not None
        cfg, model, audio = self.cfg, self.model, self.cfg.audio
        generator = torch.Generator().manual_seed(cfg.train.seed)
        sums: dict[str, float] = {}
        weight = 0
        f0_dims = list(_F0_DIMS)
        for batch in self._val_batches():
            count = int(batch["speaker"].shape[0])
            lengths = batch["n_frames"] * self.hop
            # 1) ground-truth prosody at the decoder input
            with self._autocast():
                out = model(batch, tf_prob=1.0, generator=generator)
            terms = self.spectral.terms(out["wave"], batch["wave"], lengths, outlier_db=None)
            mask = out["frame_mask"]
            row = {
                "tf_mel": terms["mel"],
                "tf_stft": terms["stft"],
                "tf_spread": terms["spread"],
                "tf_f0_st": masked_mean(
                    (out["f0_st"] - batch["f0"]).abs(), mask * batch["f0_trust"]
                ),
                "tf_mel_head": mel_head_loss(
                    out["mel_head"], self._mel_target(batch["wave"]), mask
                ),
                "plan": out["loss_plan"],
                "share": out["loss_share"],
                "controls": out["loss_controls"],
                "accent_marked": out["accent_acc"],
            }
            # 2) prosody refined by the planner; durations from the alignment
            with self._autocast():
                out = model(batch, tf_prob=0.0, generator=generator)
            terms = self.spectral.terms(out["wave"], batch["wave"], lengths, outlier_db=None)
            row |= {"pp_mel": terms["mel"], "pp_stft": terms["stft"], "pp_spread": terms["spread"]}
            # 3) full synthesis from text: own durations and prosody, no noise
            with self._autocast():
                syn = model.synthesize(batch, temperature=0.0, seed=cfg.train.seed)
            speech = (batch["tok_unit"] >= 0).float()
            error = ((syn["dur"] - batch["dur"]).abs() * speech).sum() / speech.sum().clamp_min(1)
            voiced = batch["unit_mask"][..., f0_dims]
            y_pred, y_true = syn["unit_y"][..., f0_dims], batch["unit_y"][..., f0_dims]
            hf, mel_lt = [], []
            for b in range(count):
                fake = syn["wave"][b : b + 1, : int(syn["n_samples"][b])]
                real = batch["wave"][b : b + 1, : int(lengths[b])]
                hf.append(hf_band_distance(fake, real, audio.sample_rate, aligned=False))
                spectra = [self.spectral.logmel(x).mean(dim=1) for x in (fake, real)]
                mel_lt.append((spectra[0] - spectra[1]).abs().mean())
            row |= {
                "syn_dur_ratio": syn["n_frames"].sum() / batch["n_frames"].sum(),
                "syn_dur_err_ms": error * (1000.0 / audio.frame_rate),
                "syn_f0_st": masked_mean((y_pred - y_true).abs(), voiced) * self.stats.f0_scale_st,
                "syn_f0_spread": _masked_std(y_pred, voiced) / _masked_std(y_true, voiced),
                "syn_hf_db": torch.cat(hf).mean(),
                "syn_mel_lt": torch.stack(mel_lt).mean(),
            }
            for key, value in row.items():
                sums[key] = sums.get(key, 0.0) + float(value) * count
            weight += count
        metrics = {key: value / max(weight, 1) for key, value in sums.items()}

        # 4) stress on unmarked text: what a user who does not type "+" will hear
        rows = self.val_set.rows
        picked = self._val_indices(_ACCENT_TEXTS * cfg.train.validation_size)
        texts = [rows[i]["text"] for i in picked if rows[i].get("stressed", True)]
        for mode in ("dict", "none"):
            correct, total, _ = accent_without_marks(model, texts, mode=mode, device=self.device)
            if total:
                metrics[f"accent_{mode}"] = correct / total
        return metrics

    @torch.no_grad()
    def validate(self) -> dict[str, float]:
        """Evaluate raw weights and EMA; EMA keys get the ``ema/`` prefix.

        ``tf_*``: ground-truth prosody; ``pp_*``: planner prosody with durations from the
        alignment; ``syn_*``: full synthesis from text (duration error, F0 points, F0 spread,
        long-term spectra: it is not in sync with the recording); ``accent_marked``: accentor
        accuracy on marks; ``accent_dict`` / ``accent_none``: stress on unmarked text with and
        without the dictionary. With ``train.samples`` also audio of fixed phrases
        (``<run>/samples``, TensorBoard); its failure does not stop training.
        """
        if self.val_set is None:
            return {}
        self._raise_nonfinite(self.step_index)
        rng = self._rng_state()  # eval must not shift the training randomness
        self.model.eval()
        try:
            raw = self._evaluate()
            self._listen("raw")
            with self.ema.swap(self.model):
                averaged = self._evaluate()
                self._listen("ema")
        finally:
            self.model.train()
            torch.set_rng_state(rng["torch"])
            if rng["cuda"]:
                torch.cuda.set_rng_state_all(rng["cuda"])
        self.log.write(self.step_index, "val", raw)
        self.log.write(self.step_index, "val_ema", averaged)
        self.last_val = raw | {f"ema/{key}": value for key, value in averaged.items()}
        self.last_val_step = self.step_index
        self._say(
            f"step {self.step_index}: val mel {raw.get('tf_mel', float('nan')):.3f}"
            f" / ema {averaged.get('tf_mel', float('nan')):.3f}"
        )
        return self.last_val

    # ----------------------------------------------------------------------------------------
    # audio of validation phrases
    # ----------------------------------------------------------------------------------------

    def _pick_samples(self) -> list[int]:
        """Indices of validation phrases to listen to: cycling statement / question /
        exclamation, within a group starting from the median length."""
        count = self.cfg.train.samples
        if count <= 0 or self.val_set is None:
            return []
        rows = self.val_set.rows
        return sample_indices(self.val_set.lengths, count, sample_groups(rows))

    def _listen(self, weights: str) -> None:
        """Synthesize the ``_sample_rows`` phrases with the current weights (``weights``: raw /
        ema), with marks and without "+"; WAV to ``<run>/samples/step-…/``, audio and log-mel to
        TensorBoard."""
        if not self._sample_rows or self.val_set is None:
            return
        try:
            self._listen_rows(weights)
        except Exception as err:  # listening is no reason to crash training
            warnings.warn(
                f"samples of step {self.step_index} were not written: {err}", stacklevel=2
            )

    def _listen_rows(self, weights: str) -> None:
        assert self.val_set is not None
        cfg, step, rate = self.cfg, self.step_index, self.cfg.audio.sample_rate
        root = self.output / SAMPLES
        folder = root / step_name(step)
        mode = resolve_stress_mode("dict", cfg.model.smp)
        index_path = folder / "index.json"
        index: dict[str, Any] = {"step": step, "phrases": []}
        if index_path.is_file():
            index = json.loads(index_path.read_text(encoding="utf-8"))
        first = not (root / "reference").is_dir()
        phrases = []
        for slot, row_index in enumerate(self._sample_rows):
            row = self.val_set.rows[row_index]
            text, tag = str(row["text"]), f"sample_{slot}"
            if first:
                item = self.val_set[row_index]
                reference = torch.from_numpy(item["wave"])
                write_wav(root / "reference" / f"{slot:02d}.wav", reference, rate)
                self.log.audio(f"{tag}/reference", reference, step, rate)
                self._log_mel(f"{tag}/reference_mel", reference, step)
                self.log.text(f"{tag}/text", text, step)
            speaker = cfg.model.speakers.index(row["speaker"])
            language = row_language(cfg.model, row)
            marked = encode(
                text,
                stressed=row.get("stressed", True),
                max_cand=cfg.model.max_cand,
                language=language,
                languages=cfg.model.languages,
            )
            plain = encode(
                text.replace("+", ""),
                stressed=False,
                stress_mode=mode,
                max_cand=cfg.model.max_cand,
                language=language,
                languages=cfg.model.languages,
            )
            files = {}
            for variant, utt in ((weights, marked), (f"{weights}-plain", plain)):
                batch = build_text_batch([utt], [speaker], cfg.model.plan_unit)
                batch = {k: v.to(self.device) for k, v in batch.items()}
                with self._autocast():
                    out = self.model.synthesize(batch, temperature=0.0, seed=cfg.train.seed)
                audio = out["wave"][0, : int(out["n_samples"][0])].float()
                path = write_wav(folder / variant / f"{slot:02d}.wav", audio, rate)
                files[variant] = path.relative_to(root).as_posix()
                self.log.audio(f"{tag}/{variant}", audio.clamp(-1.0, 1.0), step, rate)
                self._log_mel(f"{tag}/{variant}_mel", audio, step)
            phrases.append(
                {"slot": slot, "id": row["id"], "text": text, "group": sentence_group(text)}
                | {"files": files}
            )
        known = {p["slot"]: p for p in index["phrases"]}
        for phrase in phrases:
            merged = known.get(phrase["slot"], phrase)
            merged["files"] = {**merged.get("files", {}), **phrase["files"]}
            known[phrase["slot"]] = merged
        index["phrases"] = [known[slot] for slot in sorted(known)]
        index["cooled"] = step >= decay_start(cfg.train.steps, cfg.train.decay_frac)
        index_path.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
        self.log.flush()

    def _log_mel(self, tag: str, audio: Tensor, step: int) -> None:
        if not self.log.tensorboard:
            return
        mel = self.spectral.logmel(audio.to(self.device).float()[None])[0]
        self.log.image(tag, mel_image(mel), step)

    # ----------------------------------------------------------------------------------------
    # loop
    # ----------------------------------------------------------------------------------------

    def train(
        self,
        until: int | None = None,
        *,
        deadline: float | None = None,
        stop_file: str | Path | None = None,
        deadline_margin: float = DEADLINE_MARGIN_S,
        profile_trace: tuple[int, int] | None = None,
    ) -> Path:
        """Train up to ``train.steps``; returns the directory of the last pinned checkpoint.

        ``until`` stops earlier, at that step, saving ``last`` (the schedule is still computed
        from ``train.steps``): a planned break after which the run continues with ``resume``.
        The ``last`` directory is returned then.

        ``deadline`` (Unix time) and ``stop_file`` stop on GPU rental expiry or when the file
        appears: after the step at which the deadline minus ``deadline_margin`` seconds has passed
        or the file has appeared, ``last`` is saved (not a pinned checkpoint, so ``keep_steps``
        branch steps are not confused), a ``stopped`` event is logged and ``last`` is returned. If
        the deadline has already passed before the start, ``ValueError``.

        ``profile_trace=(A, B)``: torch.profiler trace of steps ``A..B-1`` (from zero) to
        ``<run>/profile.txt`` and ``profile.json``.
        """
        train = self.cfg.train
        stop = train.steps if until is None else min(int(until), train.steps)
        if deadline is not None and time.time() >= deadline - deadline_margin:
            raise ValueError("the deadline has passed (or is closer than the saving margin)")
        keep = set(train.keep_steps)
        window: dict[str, tuple[Tensor | float, int]] = {}
        started, counted = time.perf_counter(), 0
        tracer: Any = None
        trace_from, trace_to = profile_trace if profile_trace is not None else (-1, -1)
        traced = profile_trace is None or self.step_index >= trace_to
        self.model.train()
        while self.step_index < stop:
            if not traced and tracer is None and self.step_index >= trace_from:
                tracer, trace_from = _start_trace(self.device), self.step_index
            for key, value in self._step().items():
                total, count = window.get(key, (0.0, 0))
                window[key] = (total + value, count + 1)
            counted += 1
            step = self.step_index
            if tracer is not None:
                tracer.step()
                if step >= trace_to:
                    path = _write_trace(tracer, self.output, step - trace_from, self.device)
                    self.log.write(step, "profile_trace", {"from": trace_from, "file": str(path)})
                    tracer, traced = None, True
            done = step == train.steps
            if step % max(train.log_every, 1) == 0 or done:
                self._raise_nonfinite(step)
                sums = self._resolve({key: total for key, (total, _) in window.items()})
                mean = window_means(sums, {key: count for key, (_, count) in window.items()})
                mean["steps_per_s"] = counted / max(time.perf_counter() - started, 1e-9)
                self.log.write(step, "train", mean)
                nan = float("nan")
                self._say(
                    f"step {step}/{train.steps}: loss {mean.get('loss', nan):.3f}"
                    f" mel {mean.get('mel', nan):.3f} lr {mean['lr']:.2e}"
                    f" {mean['steps_per_s']:.2f} steps/s"
                )
                window, started, counted = {}, time.perf_counter(), 0
            if done or (train.eval_every > 0 and step % train.eval_every == 0):
                self.validate()
            pinned = done or step in keep
            saved = False
            if pinned or (train.save_every > 0 and step % train.save_every == 0):
                self.save(pinned=pinned)
                saved = True
            elif step == stop:
                self.save()
                saved = True
            reason = None
            if stop_file is not None and Path(stop_file).exists():
                reason = "stop_file"
            elif deadline is not None and time.time() >= deadline - deadline_margin:
                reason = "deadline"
            if reason is not None and not done:
                if not saved:
                    self.save()
                when = datetime.now().astimezone().isoformat(timespec="seconds")
                self.log.write(step, "stopped", {"reason": reason, "time": when})
                self._say(f"stopped at step {step} ({reason}); to continue: --resume")
                if tracer is not None:
                    tracer.stop()
                return self.output / CKPT / LAST
        if tracer is not None:
            tracer.stop()
        if stop < train.steps:
            return self.output / CKPT / LAST
        return self.output / CKPT / step_name(train.steps)

    def profile(self, steps: int = 20, warmup: int = 3) -> dict[str, float]:
        """Speed measurement: seconds per step by part, steps per second, peak memory.

        These are real training steps (the run state advances). To measure the GAN or critic
        phase, enable them from step zero via config overrides (``train.gan_start=0``,
        ``train.critic_start_frac=0``). Parts: ``data`` is the batch and transfer to the device;
        ``forward`` is the generator network; ``dsp_losses`` is the renderer, spectral and other
        losses and their gradient w.r.t. the wave; ``disc`` is discriminators and critics (both of
        their steps); ``backward`` is the generator backward pass, optimizer, EMA. With
        ``train.compile`` the renderer is not separated from the network (``dsp_split = 0``), and
        its time stays in ``forward``.

        ``warmup_s`` is the wall time of the warmup steps (including compilation, if enabled),
        ``recompiles`` is how many times torch._dynamo rebuilt the graph during this measurement
        (difference of the process counter before and after: earlier measurements in the same
        process are not included).
        """
        recompiled = _recompiles()
        self.model.train()
        warm_started = time.perf_counter()
        for _ in range(warmup):
            self.step()
        warmup_s = time.perf_counter() - warm_started
        prof, renderer = self.profiler, self.model.renderer
        split = not self.cfg.train.compile
        names = ("excitation", "filter") if split else ()
        for name in names:
            setattr(renderer, name, prof.timed(getattr(renderer, name), "forward", "dsp_losses"))
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.reset_peak_memory_stats(self.device)
        prof.enabled = True
        prof.reset()
        audio = 0.0
        started = prof._now()
        try:
            for _ in range(steps):
                audio += self.step().get("audio_s", 0.0)
            elapsed = prof._now() - started
        finally:
            prof.enabled = False
            for name in names:
                delattr(renderer, name)
        if cuda:
            peak = torch.cuda.max_memory_allocated(self.device) / 2**20
        else:  # process peak RSS: bytes on macOS, kilobytes on Linux
            import resource

            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            peak = rss / (2**20 if sys.platform == "darwin" else 2**10)
        result = {f"{name}_s": prof.totals[name] / steps for name in Profiler.SECTIONS}
        result |= {
            "step_s": elapsed / steps,
            "steps_per_s": steps / elapsed,
            "audio_s_per_step": audio / steps,
            "peak_mem_mb": peak,
            "dsp_split": float(split),
            "warmup_s": warmup_s,
            "recompiles": float(_recompiles() - recompiled),
        }
        self.log.write(self.step_index, "profile", result)
        return result

    def close(self) -> None:
        self.log.close()
        self._iter = None


def _floats(values: Mapping[str, Tensor | float]) -> dict[str, float]:
    """Balance factors as numbers for ``train.pt`` (one sync per save)."""
    out: dict[str, float] = {}
    tensors: dict[str, Tensor] = {}
    for key, value in values.items():
        if isinstance(value, Tensor):
            tensors[key] = value.detach().float().reshape(()).cpu()
        else:
            out[key] = float(value)
    if tensors:
        out |= dict(zip(tensors, torch.stack(list(tensors.values())).tolist(), strict=True))
    return out


def _recompiles() -> int:
    """Number of torch._dynamo recompilations in this process (0 if nothing was compiled)."""
    try:
        from torch._dynamo.utils import counters
    except ImportError:
        return 0
    return int(sum(counters["recompiles"].values()))


def _versions() -> dict[str, Any]:
    """Environment versions and code commit for ``run.json``."""
    import platform
    import subprocess

    from .. import __version__

    commit = None
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        commit = result.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        commit = None
    cuda = torch.version.cuda if torch.cuda.is_available() else None
    return {
        "vocula": __version__,
        "git": commit,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": cuda,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "numpy": np.__version__,
    }


def _masked_std(value: Tensor, mask: Tensor) -> Tensor:
    weight = mask.float()
    count = weight.sum().clamp_min(1.0)
    mean = (value * weight).sum() / count
    return (((value - mean).square() * weight).sum() / count).sqrt().clamp_min(1e-6)


def train(cfg: Config, output: str | Path, **kwargs: Any) -> Path:
    """Build a ``Trainer`` (same arguments) and train to the end; return the checkpoint."""
    trainer = Trainer(cfg, output, **kwargs)
    try:
        return trainer.train()
    finally:
        trainer.close()
