"""Speech critics: SSL critic, stress critic, anti-monotony critic."""

from __future__ import annotations

import importlib
import inspect
import math
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Protocol, Self

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm

from ..model.planner import host_to
from ..symbols import VOWEL_IDS
from ..types import Y_F0_A, Y_F0_C, Y_PAUSE_AFTER, Y_PAUSE_BEFORE
from ..units import unit_valid
from .discriminators import DiscOutput, discriminator_loss, generator_gan_loss

if TYPE_CHECKING:
    from ..config import Config

SSL_RATE = 16000  # input sample rate of SSL models
CRITIC_NAMES: tuple[str, ...] = ("ssl", "stress", "monotony")
# Default length of the stress detector pre-phase. Only projections and the scorer are trained
# (~0.4–0.5M) on top of ready-made features; the step count was not tuned on real recordings.
STRESS_FIT_STEPS = 500
_VOWELS = tuple(sorted(VOWEL_IDS))


def _fp32(reference: Tensor) -> torch.autocast:
    return torch.autocast(device_type=reference.device.type, enabled=False)


def _rand(
    shape: tuple[int, ...], generator: torch.Generator | None, device: torch.device
) -> Tensor:
    """Uniform random numbers; the generator may live on another device (as in ``losses.crops``)."""
    where = generator.device if generator is not None else device
    return host_to(torch.rand(shape, generator=generator, device=where), device)


@contextmanager
def _no_param_grad(module: nn.Module) -> Iterator[None]:
    """Generator step: the gradient flows through the critic to its input but not into its weights.

    The graph built inside does not contain critic weights as leaves: even if the trainer
    forgets ``requires_grad_(False)``, the generator step leaves no garbage in the critic's
    ``.grad``.
    """
    params = [p for p in module.parameters() if p.requires_grad]
    for p in params:
        p.requires_grad_(False)
    try:
        yield
    finally:
        for p in params:
            p.requires_grad_(True)


# ============================================================================================
# Resampler 24 kHz → 16 kHz
# ============================================================================================


class Resampler(nn.Module):
    """Differentiable polyphase resampler with a fixed kernel (windowed sinc, Kaiser window).

    For 24k → 16k: ``up = 2``, ``down = 3``. Output ``m = up·q + p`` sits at input time
    ``down·q + p·down/up``, so the ``up`` kernel phases are ``up`` channels of one convolution
    with stride ``down``; the channels are then interleaved. Output length is
    ``ceil(N·up/down)``. The filter cutoff is ``rolloff`` of the lower Nyquist frequency:
    everything above 8 kHz is suppressed before decimation and does not alias into the SSL
    model's band.
    """

    kernel: Tensor

    def __init__(
        self,
        source: int = 24000,
        target: int = SSL_RATE,
        zeros: int = 24,
        rolloff: float = 0.92,
        beta: float = 9.0,
    ) -> None:
        super().__init__()
        divisor = math.gcd(source, target)
        self.up, self.down = target // divisor, source // divisor
        cutoff = rolloff * min(1.0, self.up / self.down)  # as a fraction of input Nyquist
        reach = zeros / cutoff  # kernel half-width in input samples
        self.half = math.ceil(reach)
        size = 2 * self.half + 1 + math.ceil((self.up - 1) * self.down / self.up)
        shift = torch.arange(self.up, dtype=torch.float64)[:, None] * self.down / self.up
        t = torch.arange(size, dtype=torch.float64)[None] - self.half - shift  # [up, size]
        inside = (t.abs() <= reach).to(t.dtype)
        window = torch.special.i0(beta * (1 - (t / reach).square()).clamp_min(0).sqrt()) * inside
        kernel = cutoff * torch.sinc(cutoff * t) * window
        # each phase sums to 1: DC and low frequencies pass without per-phase ripple
        kernel = kernel / kernel.sum(-1, keepdim=True)
        self.register_buffer("kernel", kernel.float()[:, None], persistent=False)

    def length(self, n: Tensor) -> Tensor:
        """Lengths after resampling (long)."""
        return torch.div(n * self.up + self.down - 1, self.down, rounding_mode="floor")

    def forward(self, wave: Tensor) -> Tensor:
        if self.up == self.down:
            return wave
        with _fp32(wave):
            x = wave.float()
            n = x.shape[-1]
            size = -(-n * self.up // self.down)
            steps = -(-size // self.up)
            right = max(0, (steps - 1) * self.down + self.kernel.shape[-1] - self.half - n)
            x = F.pad(x[:, None], (self.half, right))
            y = F.conv1d(x, self.kernel, stride=self.down)  # [B, up, >= steps]
            return y.transpose(1, 2).reshape(x.shape[0], -1)[:, :size]


# ============================================================================================
# Frozen SSL features
# ============================================================================================


class FeatureExtractor(Protocol):
    """Frozen SSL model: 16 kHz waveform ``[B, N]`` → features of several early layers.

    Each tensor is ``[B, L, D]`` with the same ``L``. Weights are frozen and in eval mode, but
    the gradient must flow to the INPUT. ``lengths`` (in 16 kHz samples) is for attention
    models, so that batch padding does not affect the features; a model without attention may
    ignore it. ``SSLFeatures`` measures the frame rate and layer widths itself with a probe run.
    """

    def __call__(self, wave: Tensor, lengths: Tensor | None = None) -> list[Tensor]: ...


def _takes_lengths(extractor: Any) -> bool:
    """Whether the extractor accepts a second ``lengths`` argument (test stubs do not need it)."""
    target = extractor.forward if isinstance(extractor, nn.Module) else extractor
    try:
        params = list(inspect.signature(target).parameters.values())
    except (TypeError, ValueError):
        return True
    if any(p.kind is p.VAR_POSITIONAL or p.name == "lengths" for p in params):
        return True
    return sum(p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) for p in params) >= 2


class Wav2Vec2Features(nn.Module):
    """First layers of wav2vec2 from ``transformers`` (50 Hz). The aligner model is already
    downloaded.

    Input normalization (zero mean, unit variance per utterance) is done here, in the graph:
    the transformers processor works on numpy and would cut the gradient.
    """

    def __init__(self, model: nn.Module, layers: Sequence[int]) -> None:
        super().__init__()
        self.layers = tuple(layers)
        depth = len(model.encoder.layers)
        if not self.layers or min(self.layers) < 1 or max(self.layers) > depth:
            raise ValueError(f"layers {self.layers} out of range 1..{depth}")
        model.encoder.layers = model.encoder.layers[: max(self.layers)]  # skip the rest
        # models with feat_extract_norm="layer" (lv-60) require an attention mask
        self.use_mask = getattr(model.config, "feat_extract_norm", "group") == "layer"
        self.model = model.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True) -> Self:
        return super().train(False)  # dropout, layerdrop and SpecAugment always off

    def forward(self, wave: Tensor, lengths: Tensor | None = None) -> list[Tensor]:
        x = wave.float()
        if lengths is None:
            valid = torch.ones_like(x, dtype=torch.bool)
        else:
            valid = torch.arange(x.shape[-1], device=x.device)[None] < lengths[:, None]
        weight = valid.to(x.dtype)
        count = weight.sum(-1, keepdim=True).clamp_min(1.0)
        mean = (x * weight).sum(-1, keepdim=True) / count
        var = ((x - mean).square() * weight).sum(-1, keepdim=True) / count
        x = (x - mean) / (var + 1e-7).sqrt() * weight
        mask = valid.long() if self.use_mask and lengths is not None else None
        out = self.model(x, attention_mask=mask, output_hidden_states=True)
        # hidden_states[0] is the conv encoder output, [i] is after the i-th transformer block
        return [out.hidden_states[i] for i in self.layers]


def _load_wav2vec2(name: str) -> nn.Module:
    try:
        from transformers import Wav2Vec2Model
    except ImportError as error:
        raise ImportError(
            "the wav2vec2 SSL critic needs transformers: pip install 'transformers>=4.44'"
        ) from error
    return Wav2Vec2Model.from_pretrained(name)


def load_extractor(
    name: str,
    layers: Sequence[int] = (2, 4, 6),
    *,
    aligner: str = "facebook/wav2vec2-lv-60-espeak-cv-ft",
) -> nn.Module:
    """Load a frozen extractor by its ``train.critic_ssl_model`` name.

    ``"wav2vec2-aligner"``: the first layers of the ``aligner`` model via transformers;
    ``"module:factory"``: a model of your own, ``factory(layers)`` returns a ``FeatureExtractor``
    (e.g. a speech model that knows your language better). ``layers`` are block numbers (from 1)
    whose outputs go to the critics; deeper blocks are not computed.
    """
    if name == "wav2vec2-aligner":
        return Wav2Vec2Features(_load_wav2vec2(aligner), layers)
    module, sep, factory = name.partition(":")
    if not sep:
        raise ValueError(
            f"unknown SSL model {name!r}: expected 'wav2vec2-aligner' or 'module:factory'"
        )
    return getattr(importlib.import_module(module), factory)(layers)


class SSLFeatures(nn.Module):
    """Model waveform (24 kHz) → frozen SSL model features; shared input of two critics.

    The extractor is kept in a tuple rather than as a submodule: that keeps it out of
    ``parameters()`` and ``state_dict()``, and ``train()`` does not take it out of eval.
    ``_apply`` moves it together with the critic (``.to(device)``).
    """

    def __init__(self, extractor: FeatureExtractor, sample_rate: int = 24000) -> None:
        super().__init__()
        self.sample_rate = sample_rate
        self.resample = Resampler(sample_rate, SSL_RATE)
        if isinstance(extractor, nn.Module):
            extractor.requires_grad_(False).eval()
        self._frozen = (extractor,)
        self._with_lengths = _takes_lengths(extractor)
        self.dims, self.frame_rate = self._probe()

    @property
    def extractor(self) -> FeatureExtractor:
        return self._frozen[0]

    def _apply(self, fn: Callable[..., Any], recurse: bool = True) -> Self:
        if isinstance(self.extractor, nn.Module):
            self.extractor._apply(fn)
        return super()._apply(fn, recurse)

    @torch.no_grad()
    def _probe(self) -> tuple[tuple[int, ...], float]:
        """Layer widths and frame rate from a probe run, without trusting the model docs.

        Rate = growth in frame count per second of audio (50 for wav2vec2):
        the difference of two lengths does not depend on convolution edge effects.
        """
        extractor = self.extractor
        params = extractor.parameters() if isinstance(extractor, nn.Module) else iter(())
        device = next((p.device for p in params), torch.device("cpu"))
        noise = 0.1 * torch.randn(1, 2 * SSL_RATE, generator=torch.Generator().manual_seed(0))
        short = extractor(noise[:, :SSL_RATE].to(device))
        long = extractor(noise.to(device))
        if not short or any(f.dim() != 3 or f.shape[1] != short[0].shape[1] for f in short):
            raise ValueError(
                "the extractor must return a non-empty list of [B, L, D] with a common L"
            )
        rate = float(long[0].shape[1] - short[0].shape[1])
        if rate <= 0:
            raise ValueError("the extractor does not change the frame count with the audio length")
        return tuple(int(f.shape[-1]) for f in short), rate

    def frames(self, lengths: Tensor) -> Tensor:
        """How many feature frames correspond to ``lengths`` samples of the source waveform."""
        # in integers (the rate was measured as a difference of frame counts, so it is whole):
        # in float32, 24000·(50/24000) would give 51, and MPS has no float64
        rate = round(self.frame_rate)
        return torch.div(
            lengths * rate + self.sample_rate - 1, self.sample_rate, rounding_mode="floor"
        )

    def forward(self, wave: Tensor, lengths: Tensor | None = None) -> list[Tensor]:
        """``wave [B, N]`` at the model rate; ``lengths`` in the same samples."""
        resampled = self.resample(wave)
        if lengths is None or not self._with_lengths:
            return [f.float() for f in self.extractor(resampled)]
        lengths = self.resample.length(lengths).clamp(max=resampled.shape[-1])
        return [f.float() for f in self.extractor(resampled, lengths)]


def _rms_norm(feature: Tensor, mask: Tensor | None = None) -> Tensor:
    """Scale a layer to unit RMS over the utterance (time × channels).

    Layer scales of SSL models differ by orders of magnitude. Per-utterance rather than
    per-frame normalization: per-frame would erase loudness, which is a cue both for stress
    and for "dirt".
    """
    square = feature.square().mean(-1)  # [B, L]
    if mask is None:
        power = square.mean(-1)
    else:
        weight = mask.to(square.dtype)
        power = (square * weight).sum(-1) / weight.sum(-1).clamp_min(1.0)
    return feature / (power[:, None, None] + 1e-8).sqrt()


def random_crops(
    waves: Sequence[Tensor],
    lengths: Tensor,
    size: int,
    n_crops: int = 1,
    generator: torch.Generator | None = None,
) -> list[Tensor]:
    """Crops ``[B·n, size]`` at the same places in all ``waves`` (a synthesis–recording pair).

    Unlike ``losses.crops``, the size does not shrink to the shortest utterance: the SSL model
    needs ~0.8 s of context. An utterance shorter than ``size`` is taken from the start and
    zero-padded, identically for recording and synthesis, so it gives the critic no hint.
    """
    room = (lengths - size).clamp_min(0)[:, None]
    draw = _rand((lengths.shape[0], n_crops), generator, lengths.device)
    start = torch.minimum((draw * (room + 1)).long(), room)
    index = start[..., None] + torch.arange(size, device=lengths.device)  # [B, n, size]
    out: list[Tensor] = []
    for wave in waves:
        limit = lengths.clamp(max=wave.shape[-1])[:, None, None]
        picked = wave.gather(1, index.clamp(max=wave.shape[-1] - 1).flatten(1)).view(index.shape)
        out.append((picked * (index < limit)).flatten(0, 1))
    return out


# ============================================================================================
# SSL critic
# ============================================================================================


class _SSLHead(nn.Module):
    """Per-layer head: 1×1 projection and two temporal convolutions; one logit per feature frame."""

    def __init__(self, dim: int, channels: int, kernel: int = 5) -> None:
        super().__init__()
        pad = kernel // 2
        self.layers = nn.ModuleList(
            [
                weight_norm(nn.Conv1d(dim, channels, 1)),
                weight_norm(nn.Conv1d(channels, channels, kernel, padding=pad)),
                weight_norm(nn.Conv1d(channels, channels, kernel, padding=2 * pad, dilation=2)),
            ]
        )
        self.output = weight_norm(nn.Conv1d(channels, 1, 3, padding=1))

    def forward(self, feature: Tensor) -> DiscOutput:
        x = feature.transpose(1, 2)
        maps = [x]  # the SSL features themselves also take part in feature matching
        for layer in self.layers:
            x = F.leaky_relu(layer(x), 0.1)
            maps.append(x)
        return self.output(x), maps


class SSLCritic(nn.Module):
    """LSGAN "recording / synthesis" critic on early layers of a frozen SSL model.

    ``lengths`` everywhere are utterance lengths in model waveform samples. With three layers of
    width 1024 and ``channels=192`` the heads have ~1.7M parameters.
    """

    def __init__(
        self,
        features: SSLFeatures,
        channels: int = 192,
        crop_seconds: float = 0.8,
        n_crops: int = 1,
        fm_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.features = features
        self.crop_samples = round(crop_seconds * features.sample_rate)
        self.n_crops, self.fm_weight = n_crops, fm_weight
        self.heads = nn.ModuleList(_SSLHead(dim, channels) for dim in features.dims)

    def forward(self, wave: Tensor) -> list[DiscOutput]:
        """Crops ``[B, S]`` → one ``(logits, feature maps)`` per SSL model layer."""
        layers = [_rms_norm(f) for f in self.features(wave)]
        return [head(layer) for head, layer in zip(self.heads, layers, strict=True)]

    def _crops(
        self, waves: Sequence[Tensor], lengths: Tensor, generator: torch.Generator | None
    ) -> list[Tensor]:
        return random_crops(waves, lengths, self.crop_samples, self.n_crops, generator)

    def d_loss(
        self,
        real_wave: Tensor,
        fake_wave: Tensor,
        lengths: Tensor,
        fake_lengths: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Critic step. ``fake_lengths`` is set for an unpaired step (synthesis of other text)."""
        fake_wave = fake_wave.detach()
        if fake_lengths is None:
            real, fake = self._crops([real_wave, fake_wave], lengths, generator)
        else:
            (real,) = self._crops([real_wave], lengths, generator)
            (fake,) = self._crops([fake_wave], fake_lengths, generator)
        return discriminator_loss(self(real), self(fake))

    def g_loss(
        self,
        fake_wave: Tensor,
        real_wave: Tensor | None,
        lengths: Tensor,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Generator step: the adversarial term, plus feature matching for a paired recording.

        ``real_wave=None`` is the unpaired mode (text outside the corpus): nothing to compare to.
        """
        with _no_param_grad(self):
            if real_wave is None:
                (fake,) = self._crops([fake_wave], lengths, generator)
                logits = [out[0].float() for out in self(fake)]
                return sum((x - 1).square().mean() for x in logits) / len(logits)
            fake, real = self._crops([fake_wave, real_wave], lengths, generator)
            with torch.no_grad():
                reference = self(real)
            adversarial, matching = generator_gan_loss(reference, self(fake))
            return adversarial + self.fm_weight * matching


# ============================================================================================
# Stress critic
# ============================================================================================


def _word_sum(value: Tensor, index: Tensor, n_words: int) -> Tensor:
    """Sum of ``value [B, T]`` over words → ``[B, W]``."""
    return value.new_zeros(value.shape[0], n_words).scatter_add(1, index, value)


class StressDetector(nn.Module):
    """Which vowel of a word is stressed: a score per vowel, softmax over the word's vowels.

    Layer features are projected and summed, a convolution adds neighboring context
    (transitions to consonants), then they are averaged over the vowel segment. The scorer gets
    both the vowel vector and its difference from the mean over the word's vowels: stress is a
    relative property. Durations from the alignment are NOT an input: the detector must hear
    stress in the audio, otherwise the critic gives no gradient into the waveform.
    """

    def __init__(self, dims: Sequence[int], hidden: int = 128, kernel: int = 5) -> None:
        super().__init__()
        self.proj = nn.ModuleList(nn.Linear(dim, hidden) for dim in dims)
        self.context = nn.Conv1d(hidden, hidden, kernel, padding=kernel // 2)
        self.score = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(
        self, features: Sequence[Tensor], pool: Tensor, word: Tensor, vowel: Tensor, n_words: int
    ) -> Tensor:
        """Scores ``[B, T]`` (meaningful only on vowels).

        ``features``: layers ``[B, L, D_i]``; ``pool [B, T, L]``: frame-to-token averaging
        weights; ``word [B, T]``: word index (>= 0); ``vowel``: bool ``[B, T]``.
        """
        x = sum(proj(f) for proj, f in zip(self.proj, features, strict=True))
        x = F.gelu(x)
        x = F.gelu(x + self.context(x.transpose(1, 2)).transpose(1, 2))
        h = (pool @ x) * vowel[..., None]  # [B, T, H]
        index = word[..., None].expand_as(h)
        total = h.new_zeros(h.shape[0], n_words, h.shape[-1]).scatter_add(1, index, h)
        count = _word_sum(vowel.to(h.dtype), word, n_words).clamp_min(1.0)
        mean = (total / count[..., None]).gather(1, index)
        return self.score(torch.cat([h, h - mean], dim=-1)).squeeze(-1)


class StressCritic(nn.Module):
    """Stressed-vowel detector: learns on recordings (a short pre-phase), then judges synthesis.

    Trainer workflow: ``train_step(batch["wave"], batch)`` for a few hundred steps →
    ``freeze()`` → ``g_loss(fake_wave, batch)`` in the generator step. The batch provides
    ``ids``, ``word``, ``stress``, ``dur``, ``n_frames`` and (if present) ``given``; words with
    ``given=0`` are skipped. Hence the stress dropout rule: ``train_step`` gets the batch BEFORE
    dropout (the mark is reliable, the recording contains it), ``g_loss`` gets the batch as the
    model saw it, AFTER dropout: where the accentor chose the stress, the model was "not told",
    so there is nothing to demand.
    In an unpaired step ``dur`` and ``n_frames`` are those the waveform was synthesized with.
    """

    fitted: Tensor

    def __init__(
        self,
        features: SSLFeatures,
        hop: int = 256,
        hidden: int = 128,
        lr: float = 1e-3,
        max_utts: int = 8,
        smoothing: float = 0.1,
    ) -> None:
        super().__init__()
        self.features = features
        self.hop, self.lr, self.max_utts, self.smoothing = hop, lr, max_utts, smoothing
        self.detector = StressDetector(features.dims, hidden)
        self.register_buffer("fitted", torch.zeros((), dtype=torch.bool))
        self._optimizer: torch.optim.Optimizer | None = None

    # --- labels: which words we check ----------------------------------------------------

    @staticmethod
    def _targets(batch: dict[str, Tensor]) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """``(word [B,T] >= 0, vowel [B,T], marked [B,T], valid [B,W])``.

        Words are checked where there is a choice and the answer is known: at least two vowels,
        exactly one marked as stressed, a reliable mark. Clitics belong to the host's phonetic
        word.
        """
        ids, word = batch["ids"], batch["word"]
        vowel = torch.isin(ids, torch.tensor(_VOWELS, device=ids.device)) & (word >= 0)
        n_words = batch["given"].shape[1] if "given" in batch else int(word.max().item()) + 1
        n_words = max(n_words, 1)
        index = word.clamp_min(0)
        marked = vowel & (batch["stress"] == 1)
        valid = (_word_sum(vowel.float(), index, n_words) >= 2) & (
            _word_sum(marked.float(), index, n_words) == 1
        )
        if "given" in batch:
            valid = valid & batch["given"].bool()
        return index, vowel, marked, valid

    def _pool(self, dur: Tensor, vowel: Tensor, n_feat: int) -> Tensor:
        """Weights ``[B, T, L]``: the share of each feature frame inside the vowel segment
        (sums to 1).

        Segments come from durations (93.75 Hz frames) and are mapped to SSL model frames
        (50 or 25 Hz). Fractional overlap keeps a one-frame vowel (10.7 ms) from vanishing.
        """
        scale = self.features.frame_rate * self.hop / self.features.sample_rate
        end = dur.cumsum(1).float() * scale
        start = end - dur.float() * scale
        start = start.clamp(max=n_feat - 1.0)  # the utterance tail is shorter than the feature grid
        end = torch.maximum(end.clamp(max=float(n_feat)), start + 1e-3)
        grid = torch.arange(n_feat, device=dur.device, dtype=start.dtype)
        overlap = torch.minimum(end[..., None], grid + 1) - torch.maximum(start[..., None], grid)
        overlap = overlap.clamp_min(0) * vowel[..., None]
        return overlap / overlap.sum(-1, keepdim=True).clamp_min(1e-6)

    def _score(
        self, wave: Tensor, batch: dict[str, Tensor], smoothing: float = 0.0
    ) -> tuple[Tensor, Tensor, Tensor]:
        """``(CE, accuracy, number of checked words)`` of the detector on waveform ``[B, N]``.

        ``smoothing`` is label smoothing (pre-phase only): without it logits grow without bound
        on easy words, and CE on synthesis with a wrong stress would be huge.
        """
        word, vowel, marked, valid = self._targets(batch)
        lengths = batch["n_frames"] * self.hop
        layers = self.features(wave, lengths)
        with _fp32(wave):
            n_feat = layers[0].shape[1]
            frames = self.features.frames(lengths).clamp(1, n_feat)
            mask = torch.arange(n_feat, device=wave.device)[None] < frames[:, None]
            layers = [_rms_norm(f, mask) for f in layers]
            pool = self._pool(batch["dur"], vowel, n_feat)
            scores = self.detector(layers, pool, word, vowel, valid.shape[1]).float()
            # logsumexp over the word's vowels via scatter; the max shift is a constant
            lowest = torch.finfo(scores.dtype).min
            masked = scores.detach().masked_fill(~vowel, lowest)
            top = masked.new_full(valid.shape, lowest).scatter_reduce(1, word, masked, "amax")
            shifted = (scores - top.gather(1, word)).masked_fill(~vowel, lowest)
            log_total = top + _word_sum(shifted.exp(), word, valid.shape[1]).clamp_min(1e-30).log()
            target = _word_sum(scores * marked, word, valid.shape[1])
            wanted = target
            if smoothing > 0:
                n_vowels = _word_sum(vowel.float(), word, valid.shape[1]).clamp_min(1.0)
                average = _word_sum(scores * vowel, word, valid.shape[1]) / n_vowels
                wanted = (1 - smoothing) * target + smoothing * average
            weight = valid.float()
            count = weight.sum()
            loss = ((log_total - wanted) * weight).sum() / count.clamp_min(1.0)
            hit = (target >= top - 1e-6).float()
            accuracy = (hit * weight).sum() / count.clamp_min(1.0)
        return loss, accuracy.detach(), count

    # --- pre-phase on recordings ---------------------------------------------------------

    def train_step(self, real_wave: Tensor, batch: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        """One detector training step on a recording: ``(loss, accuracy)``, both without graph.

        It has its own optimizer (AdamW): the pre-phase is short, and the detector must not fall
        under the main training schedules.
        """
        if bool(self.fitted):
            raise RuntimeError("the stress detector is already frozen (freeze())")
        if self._optimizer is None:
            self._optimizer = torch.optim.AdamW(self.detector.parameters(), lr=self.lr)
        self.detector.requires_grad_(True)
        loss, accuracy, count = self._score(real_wave.detach(), batch, self.smoothing)
        if count > 0:
            self._optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self._optimizer.step()
            self._optimizer.zero_grad(set_to_none=True)
        return loss.detach(), accuracy

    @torch.no_grad()
    def evaluate(self, wave: Tensor, batch: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
        """``(loss, accuracy)`` without training: detector check and synthesis stress metric."""
        loss, accuracy, _ = self._score(wave, batch)
        return loss, accuracy

    def freeze(self) -> None:
        """Finish the pre-phase: from now on the detector only judges."""
        self.fitted.fill_(True)
        self.detector.requires_grad_(False)
        self._optimizer = None

    # --- generator step ------------------------------------------------------------------

    def g_loss(
        self,
        fake_wave: Tensor,
        batch: dict[str, Tensor],
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """CE "the indicated vowel sounds stressed" on synthesis; the gradient flows into the wave.

        Computed on at most ``max_utts`` random utterances of the batch that have something to
        check: the SSL model on whole utterances with gradient is the costliest part of the
        critics.
        """
        if not bool(self.fitted):
            raise RuntimeError(
                "the stress detector is not trained: call train_step(...) and freeze() first"
            )
        *_, valid = self._targets(batch)
        rows = valid.any(1).nonzero().squeeze(1)
        if rows.numel() == 0:
            return fake_wave.sum() * 0.0  # zero loss, but in the waveform graph
        if rows.numel() > self.max_utts:
            order = torch.randperm(rows.numel(), generator=generator)[: self.max_utts]
            rows = rows[order.to(rows.device)]
        keys = ("ids", "word", "stress", "dur", "n_frames", "given")
        part = {key: batch[key][rows] for key in keys if key in batch}
        size = min(int(part["n_frames"].max().item()) * self.hop, fake_wave.shape[-1])
        with _no_param_grad(self):
            loss, _, _ = self._score(fake_wave[rows, :size], part)
        return loss


# ============================================================================================
# Anti-monotony critic
# ============================================================================================


def flatten_prosody(
    y: Tensor,
    n_units: Tensor | None = None,
    generator: torch.Generator | None = None,
    max_keep: float = 0.6,
) -> Tensor:
    """A "corrupted negative": real prosody ``[B, U, 7]`` made monotonous.

    F0 points are pulled toward the utterance mean (a fraction of the range from
    ``[0, max_keep]`` remains), and pauses are compressed the same way. Per utterance one of
    three is chosen: F0 only, pauses only, or both; otherwise the critic would learn a single,
    easier cue. If the utterance has no pauses, F0 is always flattened: the negative must
    differ from the original.
    Durations, energy and padding are unchanged; pauses stay non-negative.
    """
    batch, units, _ = y.shape
    if n_units is None:
        valid = torch.ones(batch, units, dtype=torch.bool, device=y.device)
    else:
        valid = unit_valid(n_units, units)
    draw = _rand((batch, 3), generator, y.device).to(y.dtype)
    f0 = y[..., Y_F0_A : Y_F0_C + 1]
    pause = y[..., Y_PAUSE_AFTER : Y_PAUSE_BEFORE + 1]
    weight = valid[..., None].to(y.dtype)
    count = weight.sum((1, 2), keepdim=True).clamp_min(1.0)
    mean = (f0 * weight).sum((1, 2), keepdim=True) / (3.0 * count)
    has_pause = ((pause.abs() > 1e-6) & valid[..., None]).any(-1).any(-1)
    mode = (draw[:, 2] * 3).long().clamp(max=2)  # 0: F0, 1: pauses, 2: both
    one = torch.ones_like(draw[:, 0])
    keep_f0 = torch.where((mode != 1) | ~has_pause, draw[:, 0] * max_keep, one)[:, None, None]
    keep_pause = torch.where(mode != 0, draw[:, 1] * max_keep, one)[:, None, None]
    flat_f0 = torch.where(valid[..., None], mean + keep_f0 * (f0 - mean), f0)
    return torch.cat(
        [y[..., :Y_F0_A], flat_f0, y[..., Y_F0_C + 1 : Y_PAUSE_AFTER], pause * keep_pause], dim=-1
    )


class MonotonyCritic(nn.Module):
    """Convolutional LSGAN critic over unit-rate prosody ``[B, U, 7]``; one logit per unit.

    It sees all components: duration, three F0 points, energy, pauses. After two convolutions,
    the utterance-level mean and spread of hidden features are appended to each unit: monotony
    is a property of the whole utterance (narrow range) and invisible to a local window. This is
    a critic, not a frame-rate model, so an utterance-wide operation is allowed here.
    """

    keep: Tensor

    def __init__(self, channels: int = 64, kernel: int = 5, max_keep: float = 0.6) -> None:
        super().__init__()
        self.max_keep = max_keep
        pad = kernel // 2
        dim = Y_PAUSE_BEFORE + 1
        self.local = nn.ModuleList(
            [
                weight_norm(nn.Conv1d(dim, channels, kernel, padding=pad)),
                weight_norm(nn.Conv1d(channels, channels, kernel, padding=2 * pad, dilation=2)),
            ]
        )
        self.mix = weight_norm(nn.Conv1d(3 * channels, channels, 1))
        self.output = weight_norm(nn.Conv1d(channels, 1, 3, padding=1))
        # Y_PAUSE_BEFORE matters only for the first unit; for the rest the target is empty and
        # the planner writes anything there, so the critic must not look at it.
        keep = torch.ones(1, 2, dim)
        keep[0, 1, Y_PAUSE_BEFORE] = 0.0
        self.register_buffer("keep", keep, persistent=False)

    def forward(self, y: Tensor, n_units: Tensor) -> tuple[Tensor, Tensor]:
        """``(logits [B, U], mask [B, U])``."""
        units = y.shape[1]
        mask = unit_valid(n_units, units)
        weight = mask[:, None].float()  # [B, 1, U]
        first = torch.arange(units, device=y.device).clamp(max=1)
        x = (y.float() * self.keep[0, first]).transpose(1, 2) * weight
        for layer in self.local:
            x = F.leaky_relu(layer(x), 0.1) * weight
        count = weight.sum(-1, keepdim=True).clamp_min(1.0)
        mean = x.sum(-1, keepdim=True) / count
        spread = (((x - mean).square() * weight).sum(-1, keepdim=True) / count + 1e-6).sqrt()
        x = torch.cat([x, mean.expand_as(x), spread.expand_as(x)], dim=1)
        x = F.leaky_relu(self.mix(x), 0.1) * weight
        return self.output(x).squeeze(1), mask

    def _lsgan(self, y: Tensor, n_units: Tensor, target: float) -> Tensor:
        logits, mask = self(y, n_units)
        weight = mask.float()
        return ((logits - target).square() * weight).sum() / weight.sum().clamp_min(1.0)

    def d_loss(
        self,
        real_y: Tensor,
        fake_y: Tensor | None,
        n_units: Tensor,
        fake_n_units: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Recording → 1; planner sample and flattened recording → 0 (the fakes share weight 1).

        ``fake_y=None``: train on flattened recordings only. ``fake_n_units``: lengths of the
        planner sample if it comes from other text (unpaired step).
        """
        real_y = real_y.detach()
        spoiled = flatten_prosody(real_y, n_units, generator, self.max_keep)
        fakes = [(spoiled, n_units)]
        if fake_y is not None:
            fakes.append((fake_y.detach(), n_units if fake_n_units is None else fake_n_units))
        fake_term = sum(self._lsgan(y, n, 0.0) for y, n in fakes) / len(fakes)
        return self._lsgan(real_y, n_units, 1.0) + fake_term

    def g_loss(self, fake_y: Tensor, n_units: Tensor) -> Tensor:
        """Generator step: the planner sample should look like live prosody."""
        with _no_param_grad(self):
            return self._lsgan(fake_y, n_units, 1.0)


# ============================================================================================
# All together
# ============================================================================================


class Critics(nn.Module):
    """The set of critics from ``cfg.train.critics`` with uniform inputs for the trainer.

    Loss keys are ``critic_ssl``, ``critic_stress``, ``critic_monotony`` (as in
    ``TrainConfig.weights``); only computed ones are returned. An empty set builds nothing
    and does not load the SSL model. ``state_dict()`` holds the heads, the stress detector and
    the ``stress.fitted`` flag; the frozen SSL model is not in it.

    Critic step:    ``d_losses(batch, wave, plan_y)`` → sum → optimizer over ``d_parameters()``.
    Generator step: ``g_losses(batch, wave, plan_y)`` → weight with ``cfg.train.weights``.
    Pre-phase:      ``fit_stress(batches, steps)`` before the first ``g_losses`` (otherwise
                    RuntimeError); needed while ``needs_stress_fit``. Critics are active from
                    step ``start_step``.
    """

    def __init__(self, cfg: Config, extractor: FeatureExtractor | None = None) -> None:
        super().__init__()
        self.names = tuple(dict.fromkeys(cfg.train.critics))
        unknown = set(self.names) - set(CRITIC_NAMES)
        if unknown:
            raise ValueError(f"unknown critics: {sorted(unknown)}")
        self.hop = cfg.audio.hop
        self.start_step = int(cfg.train.critic_start_frac * cfg.train.steps)
        self.ssl: SSLCritic | None = None
        self.stress: StressCritic | None = None
        self.monotony: MonotonyCritic | None = None
        if {"ssl", "stress"} & set(self.names):
            if extractor is None:
                extractor = load_extractor(cfg.train.critic_ssl_model, aligner=cfg.data.aligner)
            features = SSLFeatures(extractor, cfg.audio.sample_rate)
            if "ssl" in self.names:
                self.ssl = SSLCritic(features)
            if "stress" in self.names:
                self.stress = StressCritic(features, hop=cfg.audio.hop)
        if "monotony" in self.names:
            self.monotony = MonotonyCritic()

    def active(self, step: int) -> bool:
        """Whether critics are enabled at this step (``train.critic_start_frac``)."""
        return bool(self.names) and step >= self.start_step

    @property
    def needs_stress_fit(self) -> bool:
        """The stress detector is not trained yet (the flag is restored from a checkpoint)."""
        return self.stress is not None and not bool(self.stress.fitted)

    def fit_stress(
        self, batches: Iterable[dict[str, Tensor]], steps: int = STRESS_FIT_STEPS
    ) -> tuple[float, float]:
        """Stress critic pre-phase: ``steps`` steps on recordings, then freeze.

        ``batches``: batches of recordings (``wave`` and labels) on the right device; at most
        ``steps`` of them are used. Returns mean ``(loss, accuracy)`` over the last quarter of
        steps; accuracy near ``1 / number of vowels`` means the detector did not learn.
        """
        if self.stress is None:
            raise RuntimeError("the stress critic is not enabled in train.critics")
        history: list[tuple[float, float]] = []
        for _, batch in zip(range(steps), batches, strict=False):
            loss, accuracy = self.stress.train_step(batch["wave"], batch)
            history.append((float(loss), float(accuracy)))
        if not history:
            raise ValueError("stress critic pre-phase: no batches")
        self.stress.freeze()
        tail = history[-max(1, len(history) // 4) :]
        return sum(x for x, _ in tail) / len(tail), sum(x for _, x in tail) / len(tail)

    def d_parameters(self) -> list[nn.Parameter]:
        """Weights for the critic optimizer. The stress detector learns in its own pre-phase."""
        modules = [m for m in (self.ssl, self.monotony) if m is not None]
        return [p for m in modules for p in m.parameters()]

    def d_losses(
        self,
        batch: dict[str, Tensor],
        wave: Tensor | None = None,
        plan_y: Tensor | None = None,
        *,
        fake_batch: dict[str, Tensor] | None = None,
        generator: torch.Generator | None = None,
    ) -> dict[str, Tensor]:
        """Critic losses. ``batch``: recordings (``wave``, ``n_frames``, ``unit_y``, ``n_units``).

        ``wave``: synthesis ``[B, N]``; ``plan_y``: planner sample ``[B, U, 7]`` (both detached
        here). ``fake_batch``: the text batch the synthesis was made from, if it is not
        ``batch`` (unpaired step); ``n_frames`` and ``n_units`` are taken from it.
        """
        out: dict[str, Tensor] = {}
        if self.ssl is not None and wave is not None:
            fake_lengths = None if fake_batch is None else fake_batch["n_frames"] * self.hop
            out["critic_ssl"] = self.ssl.d_loss(
                batch["wave"], wave, batch["n_frames"] * self.hop, fake_lengths, generator
            )
        if self.monotony is not None:
            fake_units = None if fake_batch is None else fake_batch["n_units"]
            out["critic_monotony"] = self.monotony.d_loss(
                batch["unit_y"], plan_y, batch["n_units"], fake_units, generator
            )
        return out

    def g_losses(
        self,
        batch: dict[str, Tensor],
        wave: Tensor | None = None,
        plan_y: Tensor | None = None,
        *,
        paired: bool = True,
        generator: torch.Generator | None = None,
    ) -> dict[str, Tensor]:
        """Generator losses. ``batch``: the text batch the synthesis was made from.

        It must contain the synthesis ``n_frames`` and ``dur`` (in a paired step they match the
        recording) and ``n_units``. ``paired=True``: ``batch["wave"]`` is a recording of the
        same text with the same durations, and the SSL critic adds feature matching.
        """
        out: dict[str, Tensor] = {}
        if wave is not None:
            if self.ssl is not None:
                real = batch["wave"] if paired else None
                out["critic_ssl"] = self.ssl.g_loss(
                    wave, real, batch["n_frames"] * self.hop, generator
                )
            if self.stress is not None:
                out["critic_stress"] = self.stress.g_loss(wave, batch, generator)
        if self.monotony is not None and plan_y is not None:
            out["critic_monotony"] = self.monotony.g_loss(plan_y, batch["n_units"])
        return out
