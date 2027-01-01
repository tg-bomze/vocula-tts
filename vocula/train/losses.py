"""Vocula training losses: spectral, outlier, mel head, F0, HF statistics, crops, GAN balance."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..model.layers import length_mask
from ..model.planner import host_to

LOG_FLOOR = 1e-5  # floor under the logarithm; shared by losses and data preparation
_DB_PER_LOG = 10.0 / math.log(10.0)  # dB per unit of natural log of POWER


def _fp32(reference: Tensor) -> torch.autocast:
    return torch.autocast(device_type=reference.device.type, enabled=False)


def masked_mean(value: Tensor, mask: Tensor) -> Tensor:
    """Mean of ``value`` weighted by ``mask`` (bool or float; missing axes added on the right)."""
    weight = mask.to(value.dtype)
    while weight.dim() < value.dim():
        weight = weight.unsqueeze(-1)
    weight = weight.expand_as(value)
    return (value * weight).sum() / weight.sum().clamp_min(1e-8)


def magnitude(wave: Tensor, fft: int, hop: int, window: Tensor) -> Tensor:
    """STFT magnitude ``[B, fft//2+1, 1 + N//hop]``; frame ``k`` is centered on sample ``k·hop``.

    Zero padding (not reflection) so that arbitrarily short signals work and the zero tail of a
    batch is indistinguishable from the edge of a standalone utterance.
    """
    z = torch.stft(
        wave.float(),
        n_fft=fft,
        hop_length=hop,
        window=window,
        center=True,
        pad_mode="constant",
        return_complex=True,
    )
    # 1e-9 under the root: |z| has no gradient at zero
    return torch.sqrt(z.real.square() + z.imag.square() + 1e-9)


# Slaney mel scale: linear up to 1 kHz (3 mel per 200 Hz), logarithmic above, 27 mel per
# 6.4-fold increase in frequency.
_SLANEY_HZ_PER_MEL = 200.0 / 3.0
_SLANEY_BREAK_HZ = 1000.0
_SLANEY_BREAK_MEL = _SLANEY_BREAK_HZ / _SLANEY_HZ_PER_MEL
_SLANEY_LOG_STEP = math.log(6.4) / 27.0


def _hz_to_mel(hz: float) -> float:
    if hz <= _SLANEY_BREAK_HZ:
        return hz / _SLANEY_HZ_PER_MEL
    return _SLANEY_BREAK_MEL + math.log(hz / _SLANEY_BREAK_HZ) / _SLANEY_LOG_STEP


def _mel_to_hz(mel: Tensor) -> Tensor:
    above = _SLANEY_BREAK_HZ * torch.exp(_SLANEY_LOG_STEP * (mel - _SLANEY_BREAK_MEL))
    return torch.where(mel >= _SLANEY_BREAK_MEL, above, _SLANEY_HZ_PER_MEL * mel)


def mel_filterbank(sample_rate: int, n_fft: int, n_mels: int) -> Tensor:
    """Triangular mel filters ``[n_mels, n_fft//2+1]`` with Slaney scale and normalization.

    Matches the default ``librosa.filters.mel(sr, n_fft, n_mels)`` without librosa.
    Filter ``m`` rests on three adjacent points of a uniform mel grid (left, peak, right) and
    is normalized to unit area: height ``2 / (right − left)``.
    """
    nyquist = sample_rate / 2
    grid = torch.linspace(0.0, _hz_to_mel(nyquist), n_mels + 2, dtype=torch.float64)
    left, peak, right = _mel_to_hz(grid).unfold(0, 3, 1).unbind(1)  # over [n_mels]
    freqs = torch.linspace(0.0, nyquist, n_fft // 2 + 1, dtype=torch.float64)[None]
    up = (freqs - left[:, None]) / (peak - left)[:, None]
    down = (right[:, None] - freqs) / (right - peak)[:, None]
    height = (2.0 / (right - left))[:, None]
    return (height * torch.minimum(up, down).clamp_min(0.0)).to(torch.float32)


class LogMel(nn.Module):
    """Waveform ``[B, N]`` → log-mel ``[B, F, n_mels]``, ``F = ceil(N / hop)``.

    Convention (data preparation follows it too): Hann window ``n_fft``, ``center=True`` with
    zero padding, frame ``f`` centered on sample ``f·hop``; the extra last frame of torch.stft
    is dropped. ``power=1`` is log amplitude, ``2`` log power; floor 1e-5.
    """

    window: Tensor
    filters: Tensor

    def __init__(
        self,
        sample_rate: int = 24000,
        n_fft: int = 1024,
        hop: int = 256,
        n_mels: int = 80,
        power: float = 1.0,
        floor: float = LOG_FLOOR,
    ) -> None:
        super().__init__()
        self.n_fft, self.hop, self.n_mels = n_fft, hop, n_mels
        self.power, self.floor = power, floor
        bank = mel_filterbank(sample_rate, n_fft, n_mels)
        for name, value in (("window", torch.hann_window(n_fft)), ("filters", bank)):
            self.register_buffer(name, value, persistent=False)

    def forward(self, wave: Tensor) -> Tensor:
        if wave.dim() == 1:
            wave = wave[None]
        frames = -(-wave.shape[-1] // self.hop)
        with _fp32(wave):
            spec = magnitude(wave, self.n_fft, self.hop, self.window)[..., :frames]
            if self.power != 1.0:
                spec = spec.pow(self.power)
            return (self.filters @ spec).clamp_min(self.floor).log().transpose(1, 2)


def outlier_loss(
    pred_logmel: Tensor,
    target_logmel: Tensor,
    mask: Tensor,
    threshold_db: float = 3.0,
    *,
    block_frames: int = 8,
    power: float = 1.0,
) -> Tensor:
    """Outlier loss: penalizes only cell energy errors beyond ``threshold_db``.

    A cell is one mel band × ``block_frames`` frames (8 frames = 85 ms); cell energy is the mean
    power over its real frames. The 3 dB dead zone lets the GAN fill in details but keeps it
    from "overexposing" a single harmonic.
    Returns the mean excess in dB. ``power`` is the exponent the log-mel was computed with.
    """
    pred, target = pred_logmel.float(), target_logmel.float()
    valid = mask.to(pred.dtype)
    if block_frames > 1:
        pad = (-pred.shape[1]) % block_frames

        def cells(logmel: Tensor) -> Tensor:
            # mask and clamp before exp: otherwise garbage in the padding gives inf·0 = NaN
            energy = torch.exp((logmel * (2.0 / power)).clamp(max=80.0)) * valid[..., None]
            energy = F.pad(energy, (0, 0, 0, pad)).unflatten(1, (-1, block_frames)).sum(2)
            return energy.clamp_min(1e-12).log()

        # the "frames per cell" divisor is shared by prediction and target and cancels out
        delta_db = _DB_PER_LOG * (cells(pred) - cells(target))
        valid = F.pad(valid, (0, pad)).unflatten(1, (-1, block_frames)).amax(2)
    else:
        delta_db = _DB_PER_LOG * (2.0 / power) * (pred - target)
    return masked_mean((delta_db.abs() - threshold_db).clamp_min(0), valid)


SPREAD_BAND = 5  # mel bins of the local mean in the formant contrast of ``spread_loss``


def spread_loss(pred_logmel: Tensor, target_logmel: Tensor, mask: Tensor) -> Tensor:
    """Over-smoothing penalty on two spread statistics of log-mel ``[B, F, n_mels]``.

    * Formant contrast: per frame, the RMS over bins of the log-mel minus its moving average over
      ``SPREAD_BAND`` bins (peaks and valleys of the envelope); L1 to the recording's, frame by
      frame.
    * Per-bin variance over time (global variance of statistical synthesis): per phrase and bin,
      the standard deviation of the log-mel over real frames; L1 to the recording's.

    A mel L1 is minimized by the conditional mean, which flattens both; matching the statistics
    pulls them back without asking for the exact frames. ``mask [B, F]`` marks real frames.
    """
    pred, target = pred_logmel.float(), target_logmel.float()
    valid = mask.to(pred.dtype)
    pad = SPREAD_BAND // 2

    def contrast(logmel: Tensor) -> Tensor:
        flat = logmel.reshape(-1, 1, logmel.shape[-1])
        local = F.avg_pool1d(F.pad(flat, (pad, pad), mode="replicate"), SPREAD_BAND, stride=1)
        detail = flat - local
        return detail.square().mean(dim=(1, 2)).clamp_min(1e-8).sqrt().reshape(logmel.shape[:2])

    frame_term = masked_mean((contrast(pred) - contrast(target)).abs(), valid)
    count = valid.sum(dim=1).clamp_min(1.0)[:, None]  # [B, 1]

    def deviation(logmel: Tensor) -> Tensor:
        mean = (logmel * valid[..., None]).sum(dim=1) / count
        var = ((logmel - mean[:, None]).square() * valid[..., None]).sum(dim=1) / count
        return var.clamp_min(1e-8).sqrt()  # [B, n_mels]

    phrases = (valid.sum(dim=1) > 1).to(pred.dtype)
    gv_term = masked_mean((deviation(pred) - deviation(target)).abs(), phrases)
    return frame_term + gv_term


class SpectralLoss(nn.Module):
    """Multi-resolution STFT (convergence + log-magnitude L1) and mel L1 on the waveform.

    Masked by utterance lengths in samples: both waveform tails are zeroed and frames centered
    past the end of the utterance are ignored, so batch padding does not affect the loss.
    """

    def __init__(
        self,
        sample_rate: int = 24000,
        fft_sizes: Sequence[int] = (256, 512, 1024, 2048),
        mel_fft: int = 1024,
        hop: int = 256,
        n_mels: int = 80,
    ) -> None:
        super().__init__()
        self.fft_sizes = tuple(fft_sizes)
        self.logmel = LogMel(sample_rate, mel_fft, hop, n_mels)
        # Hann windows per DFT size: buffers, so they follow the module to the device
        for size in sorted(set(self.fft_sizes)):
            self.register_buffer(self._window_name(size), torch.hann_window(size), False)

    @staticmethod
    def _window_name(size: int) -> str:
        return f"hann{size}"

    def _resolution_term(
        self, predicted: Tensor, target: Tensor, lengths: Tensor, size: int
    ) -> Tensor:
        """One STFT resolution (hop = window / 4): log-magnitude L1 + spectral convergence."""
        hop = size // 4
        window = self.get_buffer(self._window_name(size))
        p_mag = magnitude(predicted, size, hop, window)
        t_mag = magnitude(target, size, hop, window)
        live = length_mask(lengths, p_mag.shape[-1], hop)[:, None].float()  # [B, 1, K]
        log_gap = p_mag.clamp_min(LOG_FLOOR).log() - t_mag.clamp_min(LOG_FLOOR).log()
        log_l1 = masked_mean(log_gap.abs(), live)
        # vector_norm rather than sqrt(sum): its gradient at zero is 0, not inf.
        # The denominator is at least 1, so a quiet target does not inflate the loss.
        error = torch.linalg.vector_norm((p_mag - t_mag) * live, dim=(1, 2))
        scale = torch.linalg.vector_norm(t_mag * live, dim=(1, 2)).clamp_min(1.0)
        return log_l1 + (error / scale).mean()

    def terms(
        self,
        predicted: Tensor,
        target: Tensor,
        lengths: Tensor,
        *,
        outlier_db: float | None = 3.0,
        outlier_block: int = 8,
    ) -> dict[str, Tensor]:
        """``{"stft", "mel", "spread"[, "outlier"]}``; keys match ``TrainConfig.weights``.

        ``predicted``, ``target``: ``[B, N]``; ``lengths``: long ``[B]``, lengths in samples.
        """
        with _fp32(predicted):
            size = min(predicted.shape[-1], target.shape[-1])
            keep = length_mask(lengths, size)
            predicted = predicted[:, :size].float() * keep
            target = target[:, :size].float() * keep
            stft = predicted.new_zeros(())
            for n_fft in self.fft_sizes:
                stft = stft + self._resolution_term(predicted, target, lengths, n_fft)
            p_mel, t_mel = self.logmel(predicted), self.logmel(target)
            frames = length_mask(lengths, p_mel.shape[1], self.logmel.hop)
            out = {
                "stft": stft / len(self.fft_sizes),
                "mel": masked_mean((p_mel - t_mel).abs(), frames),
                "spread": spread_loss(p_mel, t_mel, frames),
            }
            if outlier_db is not None:
                out["outlier"] = outlier_loss(
                    p_mel, t_mel, frames, outlier_db, block_frames=outlier_block
                )
            return out

    def forward(self, predicted: Tensor, target: Tensor, lengths: Tensor) -> tuple[Tensor, Tensor]:
        out = self.terms(predicted, target, lengths, outlier_db=None)
        return out["stft"], out["mel"]


def mel_head_loss(pred: Tensor, target: Tensor, mask: Tensor) -> Tensor:
    """Auxiliary mel head L1: ``pred``, ``target`` are ``[B, F, n_mels]``, ``mask [B, F]``."""
    return masked_mean((pred.float() - target.float()).abs(), mask)


def f0_loss(
    pred_st: Tensor,
    target_st: Tensor,
    trust: Tensor,
    mask: Tensor | None = None,
    untrusted_weight: float = 0.1,
) -> Tensor:
    """F0 L1 in semitones, ``[B, F]``; frame weight is ``trust`` (1 = voiced and reliable).

    Given a ``mask`` of real frames, unreliable frames get weight ``untrusted_weight``: the
    target is interpolated there, and a weak anchor keeps the contour from jumping on unvoiced
    frames. Without ``mask`` padding is indistinguishable from an unvoiced frame, so only
    ``trust`` counts.
    """
    weight = trust.float()
    if mask is not None:
        weight = mask.float() * (weight + untrusted_weight * (1.0 - weight))
    return masked_mean((pred_st.float() - target_st.float()).abs(), weight)


# --------------------------------------------------------------------------------------------
# HF statistics 4–12 kHz: automatic scores work at 16 kHz and miss buzzing above 8 kHz.
# --------------------------------------------------------------------------------------------


def _band_power(
    wave: Tensor, sample_rate: int, lo: float, hi: float, n_bands: int, n_fft: int, hop: int
) -> Tensor:
    """Power ``[B, F, n_bands]`` in equal-width bands between ``lo`` and ``hi`` (Hz)."""
    if wave.dim() == 1:
        wave = wave[None]
    with _fp32(wave):
        window = torch.hann_window(n_fft, device=wave.device)
        z = torch.stft(
            wave.float(), n_fft, hop, window=window, center=True, pad_mode="constant",
            return_complex=True,
        )  # fmt: skip
        frames = -(-wave.shape[-1] // hop)
        power = torch.view_as_real(z).square().sum(-1)[..., :frames]  # [B, bins, F]
        freq = torch.arange(n_fft // 2 + 1, device=wave.device) * (sample_rate / n_fft)
        hi = min(hi, sample_rate / 2)
        index = ((freq - lo) / (hi - lo) * n_bands).floor().clamp(0, n_bands - 1).long()
        inside = (freq >= lo) & (freq <= hi)
        bands = (F.one_hot(index, n_bands) * inside[:, None]).to(power.dtype)  # [bins, n_bands]
        # normalization: the sum over all bands up to Nyquist = mean square of the signal
        return (power.transpose(1, 2) @ bands) * (2.0 / (n_fft * window.square().sum()))


def hf_band_energy(
    wave: Tensor,
    sample_rate: int,
    lo: float = 4000.0,
    hi: float = 12000.0,
    *,
    n_bands: int = 8,
    n_fft: int = 1024,
    hop: int = 256,
    floor_db: float = -80.0,
) -> Tensor:
    """Per-frame HF band energy in dB relative to full scale: ``[B, F, n_bands]``.

    The floor ``floor_db`` is added to the power: in silence both waveforms give the same
    number, and recording noise below the floor does not enter the distance.
    """
    power = _band_power(wave, sample_rate, lo, hi, n_bands, n_fft, hop)
    return _DB_PER_LOG * torch.log(power + 10.0 ** (floor_db / 10.0))


def hf_band_distance(
    wave_a: Tensor,
    wave_b: Tensor,
    sample_rate: int,
    lo: float = 4000.0,
    hi: float = 12000.0,
    *,
    lengths: Tensor | None = None,
    aligned: bool = True,
    n_bands: int = 8,
    n_fft: int = 1024,
    hop: int = 256,
    floor_db: float = -80.0,
) -> Tensor:
    """HF metric: mean |difference| of band energies ``lo``–``hi`` in dB, one per utterance ``[B]``.

    Bands are wide (1 kHz by default), so two realizations of the same noise match, while extra
    or missing energy ("buzzing", "sand") shows up.
    ``aligned=True``: the waveforms are in sync (teacher forcing), compared frame by frame;
    ``lengths`` are the shared lengths in samples. ``aligned=False``: free synthesis, long-term
    band spectra (power averaged over time) are compared; waveform lengths may differ.
    """
    floor = 10.0 ** (floor_db / 10.0)
    if aligned:
        size = min(wave_a.shape[-1], wave_b.shape[-1])
        wave_a, wave_b = wave_a[..., :size], wave_b[..., :size]
    a = _band_power(wave_a, sample_rate, lo, hi, n_bands, n_fft, hop)
    b = _band_power(wave_b, sample_rate, lo, hi, n_bands, n_fft, hop)
    if not aligned:
        delta = torch.log(a.mean(1) + floor) - torch.log(b.mean(1) + floor)
        return _DB_PER_LOG * delta.abs().mean(-1)
    delta = _DB_PER_LOG * (torch.log(a + floor) - torch.log(b + floor)).abs().mean(-1)  # [B, F]
    if lengths is None:
        return delta.mean(1)
    valid = length_mask(lengths, delta.shape[1], hop).to(delta.dtype)
    return (delta * valid).sum(1) / valid.sum(1).clamp_min(1.0)


# --------------------------------------------------------------------------------------------
# Discriminator crops and GAN gradient balancing
# --------------------------------------------------------------------------------------------


def crops(
    wave_pred: Tensor,
    wave_true: Tensor,
    lengths: Tensor,
    crop_samples: int,
    n_crops: int,
    generator: torch.Generator | None = None,
    *,
    min_length: int | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Random matched crops: ``(pred [B·n, S], true [B·n, S], index [B, n·S])``.

    ``min_length`` is ``int(lengths.min())`` if already known on the host (a CPU copy of the
    batch lengths): then the crop size is computed without a GPU sync.

    Both waveforms are cut at the same places, entirely inside the utterance. ``S`` shrinks to
    the shortest utterance in the batch. ``index`` holds sample indices (for ``gather`` along
    axis 1); the same index cuts the waveform gradient for GAN balancing. Rows are grouped by
    utterance: crop ``j`` of utterance ``b`` is row ``b·n + j``.
    """
    limit = min(wave_pred.shape[-1], wave_true.shape[-1])
    lengths = lengths.clamp(max=limit)
    shortest = int(lengths.min()) if min_length is None else min(int(min_length), limit)
    size = max(1, min(crop_samples, shortest))
    room = (lengths - size).clamp_min(0)[:, None]  # largest allowed start
    draw = torch.rand(
        (len(lengths), n_crops),
        generator=generator,
        device=generator.device if generator is not None else lengths.device,
    )
    draw = host_to(draw, lengths.device)
    start = torch.minimum((draw * (room + 1)).long(), room)
    offsets = torch.arange(size, device=lengths.device)
    index = (start.unsqueeze(-1) + offsets).reshape(len(lengths), -1)  # [B, n·S]

    def cut(wave: Tensor) -> Tensor:
        return torch.gather(wave, 1, index).reshape(-1, size)

    return cut(wave_pred), cut(wave_true), index


def grad_norm(
    loss: Tensor,
    params: Tensor | Iterable[Tensor],
    retain_graph: bool = True,
    index: Tensor | None = None,
) -> Tensor:
    """Gradient norm of ``loss`` w.r.t. ``params`` (one tensor or a set), without writing ``.grad``.

    For GAN balancing ``params`` is the synthesized waveform ``[B, N]`` and ``index`` the crop
    indices from ``crops``: the reconstruction gradient is taken only at the samples the
    discriminators saw, otherwise the norms are not comparable.
    """
    wrt = [params] if isinstance(params, Tensor) else [p for p in params if p.requires_grad]
    grads = torch.autograd.grad(loss, wrt, retain_graph=retain_graph, allow_unused=True)
    total = loss.new_zeros((), dtype=torch.float32)
    for grad in grads:
        if grad is None:
            continue
        if index is not None:
            grad = grad.gather(1, index)
        total = total + grad.detach().float().square().sum()
    return total.sqrt()


def gan_scale(
    rec_grad_norm: Tensor | float,
    gan_grad_norm: Tensor | float,
    ratio: float = 0.7,
    scale_max: float = 2000.0,
    ramp: float = 1.0,
) -> Tensor:
    """GAN loss multiplier: its gradient norm becomes ``ratio·ramp`` of the reconstruction one.

    Raw GAN and spectral gradients differ by orders of magnitude and drift during training; the
    multiplier keeps their ratio constant. ``ramp`` ∈ [0, 1] is a smooth ramp-up after
    ``gan_start``; ``scale_max`` guards against blow-up when the GAN gradient is near zero.
    """
    rec = torch.as_tensor(rec_grad_norm, dtype=torch.float32)
    gan = torch.as_tensor(gan_grad_norm, dtype=torch.float32).to(rec.device)
    return (ratio * ramp * rec / gan.clamp_min(1e-12)).clamp(max=scale_max).detach()
