"""Waveform discriminators for the GAN phase (training only, not part of the model checkpoint)."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm

# Output of one discriminator: (logits, per-layer feature maps).
DiscOutput = tuple[Tensor, list[Tensor]]

_LEAK = 0.1  # leaky ReLU slope between judge convolutions
_PERIODS = (2, 3, 5, 7, 11)
_RESOLUTIONS = ((512, 128), (1024, 256), (2048, 512))  # (n_fft, hop)
_MPD_WIDTHS = (32, 96, 192, 384)
_MRD_WIDTH = 48
# MRD layers: (frame kernel, bin kernel, bin stride); padding is half the kernel.
_MRD_PLAN = ((3, 9, 1), (3, 9, 2), (3, 9, 2), (3, 9, 2), (3, 3, 1))


def _normed_conv(
    c_in: int,
    c_out: int,
    kernel: tuple[int, int],
    stride: tuple[int, int] = (1, 1),
    padding: tuple[int, int] = (0, 0),
) -> nn.Module:
    """``Conv2d`` under weight normalization (parameters ``original0``/``original1``)."""
    conv = nn.Conv2d(c_in, c_out, kernel_size=kernel, stride=stride, padding=padding)
    return weight_norm(conv)


class _ConvJudge(nn.Module):
    """Shared part of the judges: image ``[B, C, H, W]`` → conv stack → logit map.

    A subclass fills ``layers`` and ``output``; its ``forward`` turns the waveform into an image
    and passes it to ``judge``.
    """

    layers: nn.ModuleList
    output: nn.Module

    def __init__(self) -> None:
        super().__init__()
        self.channels_last = False

    def judge(self, x: Tensor) -> DiscOutput:
        if self.channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        maps: list[Tensor] = []
        for conv in self.layers:
            x = F.leaky_relu(conv(x), negative_slope=_LEAK)
            maps.append(x)
        return self.output(x), maps


class PeriodDiscriminator(_ConvJudge):
    """The waveform is folded into ``[B, 1, N/p, p]``; convolutions run along time only."""

    def __init__(self, period: int, channels: Sequence[int] = _MPD_WIDTHS) -> None:
        super().__init__()
        self.period = int(period)
        convs: list[nn.Module] = []
        c_in = 1
        for c_out in channels:  # kernel 5, stride 3 along time; no convolution across the period
            convs.append(_normed_conv(c_in, c_out, (5, 1), stride=(3, 1), padding=(2, 0)))
            c_in = c_out
        self.layers = nn.ModuleList(convs)
        self.output = _normed_conv(c_in, 1, (3, 1), padding=(1, 0))

    def forward(self, wave: Tensor) -> DiscOutput:
        short = -wave.shape[-1] % self.period
        if short:
            wave = F.pad(wave, (0, short))
        return self.judge(wave.unflatten(-1, (-1, self.period)).unsqueeze(1))


class ResolutionDiscriminator(_ConvJudge):
    """Complex STFT of one resolution as an image ``[B, 2, frames, bins]``."""

    window: Tensor

    def __init__(self, fft: int, hop: int, channels: int = _MRD_WIDTH) -> None:
        super().__init__()
        self.fft, self.hop = fft, hop
        hann = torch.hann_window(fft)
        self.register_buffer("window", hann, persistent=False)
        convs: list[nn.Module] = []
        c_in = 2  # Re and Im
        for k_time, k_freq, stride in _MRD_PLAN:
            pad = (k_time // 2, k_freq // 2)
            convs.append(_normed_conv(c_in, channels, (k_time, k_freq), (1, stride), pad))
            c_in = channels
        self.layers = nn.ModuleList(convs)
        self.output = _normed_conv(channels, 1, (3, 3), padding=(1, 1))

    def forward(self, wave: Tensor) -> DiscOutput:
        # STFT is always float32: bf16/fp16 zeroes out quiet bins. Zero padding instead of
        # reflection works on crops shorter than the window. normalized=True (division by
        # sqrt(fft)) equalizes input scale across resolutions.
        with torch.autocast(device_type=wave.device.type, enabled=False):
            spec = torch.stft(
                wave.float(),
                n_fft=self.fft,
                hop_length=self.hop,
                window=self.window,
                center=True,
                pad_mode="constant",
                normalized=True,
                return_complex=True,
            )
            # [B, bins, frames] complex → [B, 2, frames, bins]
            picture = torch.view_as_real(spec).movedim(-1, 1).transpose(2, 3)
        return self.judge(picture)


class MultiPeriodDiscriminator(nn.Module):
    def __init__(
        self, periods: Sequence[int] = _PERIODS, channels: Sequence[int] = _MPD_WIDTHS
    ) -> None:
        super().__init__()
        self.discriminators = nn.ModuleList(PeriodDiscriminator(p, channels) for p in periods)

    def forward(self, wave: Tensor) -> list[DiscOutput]:
        return [judge(wave) for judge in self.discriminators]


class MultiResolutionDiscriminator(nn.Module):
    def __init__(
        self,
        resolutions: Sequence[tuple[int, int]] = _RESOLUTIONS,
        channels: int = _MRD_WIDTH,
    ) -> None:
        super().__init__()
        self.discriminators = nn.ModuleList(
            ResolutionDiscriminator(fft, hop, channels) for fft, hop in resolutions
        )

    def forward(self, wave: Tensor) -> list[DiscOutput]:
        return [judge(wave) for judge in self.discriminators]


class Discriminators(nn.Module):
    """MPD + MRD. Input: waveform crops ``[B, S]``; output: a list of ``(logits, features)``.

    With default sizes, about 3.0M parameters (MPD 2.39M + MRD 0.63M).
    """

    def __init__(
        self,
        periods: Sequence[int] = _PERIODS,
        resolutions: Sequence[tuple[int, int]] = _RESOLUTIONS,
        mpd_channels: Sequence[int] = _MPD_WIDTHS,
        mrd_channels: int = _MRD_WIDTH,
    ) -> None:
        super().__init__()
        self.mpd = MultiPeriodDiscriminator(periods, mpd_channels)
        self.mrd = MultiResolutionDiscriminator(resolutions, mrd_channels)

    def forward(self, wave: Tensor) -> list[DiscOutput]:
        return self.mpd(wave) + self.mrd(wave)

    def use_channels_last(self) -> None:
        """Convolutions in NHWC (tensor cores under bf16): same numbers up to summation order
        and the same state dict."""
        self.to(memory_format=torch.channels_last)  # type: ignore[call-overload]
        for module in self.modules():
            if isinstance(module, _ConvJudge):
                module.channels_last = True


def disc_outputs(
    disc: nn.Module, wave: Tensor, dtype: torch.dtype | None = None
) -> list[DiscOutput]:
    """Run the judges: with ``dtype``, under autocast at that precision, outputs in float32.

    ``dtype=None`` disables autocast for the pass: the judges run in float32 even if the
    surrounding generator runs in bf16. The MRD STFT is always float32 on its own.
    """
    with torch.autocast(wave.device.type, dtype=dtype, enabled=dtype is not None):
        outputs: list[DiscOutput] = disc(wave)
    if dtype is None:
        return outputs
    return [(score.float(), [f.float() for f in features]) for score, features in outputs]


def _average(terms: Sequence[Tensor], like: Tensor) -> Tensor:
    """Mean of scalars in float32; an empty list gives zero."""
    if not terms:
        return like.new_zeros((), dtype=torch.float32)
    return torch.stack(list(terms)).mean()


def discriminator_loss(real: Sequence[DiscOutput], fake: Sequence[DiscOutput]) -> Tensor:
    """LSGAN for the discriminators: real → 1, synthesis → 0; averaged over discriminators."""
    per_judge = [
        (genuine.float() - 1.0).square().mean() + forged.float().square().mean()
        for (genuine, _), (forged, _) in zip(real, fake, strict=True)
    ]
    return _average(per_judge, real[0][0])


def feature_matching(real_maps: Sequence[Tensor], fake_maps: Sequence[Tensor]) -> list[Tensor]:
    """L1 between synthesis feature maps and the (frozen) maps of the real waveform."""
    return [
        (forged.float() - genuine.detach().float()).abs().mean()
        for genuine, forged in zip(real_maps, fake_maps, strict=True)
    ]


def generator_gan_loss(
    real: Sequence[DiscOutput], fake: Sequence[DiscOutput]
) -> tuple[Tensor, Tensor]:
    """Generator losses ``(adversarial, feature_matching)``, each the mean of its terms.

    Real-waveform features are constant (detach): only the synthesis is pulled.
    """
    pull = [(logits.float() - 1.0).square().mean() for logits, _ in fake]
    l1: list[Tensor] = []
    for (_, genuine_maps), (_, forged_maps) in zip(real, fake, strict=True):
        l1.extend(feature_matching(genuine_maps, forged_maps))
    anchor = fake[0][0]
    return _average(pull, anchor), _average(l1, anchor)
