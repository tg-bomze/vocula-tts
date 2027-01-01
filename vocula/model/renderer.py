"""Renderer: linear heads and parameter-free DSP."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor, nn

if TYPE_CHECKING:
    from ..config import AudioConfig, ModelConfig

BAND_LIMIT = 0.47  # top pulse harmonic, fraction of the sample rate (margin below Nyquist)
JITTER_DEPTH = 0.01  # max relative period deviation at jitter = 1
CREAK_DEPTH = 0.2  # max relative period deviation of the creaky train
ENV_INIT = -7.0  # initial log-power bias: quiet (RMS ≈ 0.03)
ENV_PAD = -30.0  # log-power on padding: silence
ENV_MAX = 10.0  # log-power cap: exp does not overflow if training diverges
POWER_EPS = 1e-12  # inside the noise gain sqrt: finite gradient at zero power
NOISE_AM_MAX = 0.5  # max depth of noise AM by pulse phase
# Maximum voiced frequency prior: aperiodicity logit below ap_init_hz[0] and above
# ap_init_hz[1]; sigmoid(−2) ≈ 0.12 is nearly harmonic, sigmoid(4) ≈ 0.98 nearly noise.
AP_INIT_LOW = -2.0
AP_INIT_HIGH = 4.0
# Envelope sharpening (``model.env_sharpen``): the smoothing window along frequency, in bins of
# the harmonic STFT (40 Hz at 24 kHz / 600): ~600 Hz, narrower than formant spacing.
SHARPEN_BINS = 15

_MASK32 = 0xFFFFFFFF
_FIX_BITS = 40  # integer phase: step of 2^-40 period, int64 headroom covers hours of audio
_FIX = float(1 << _FIX_BITS)
_STREAM_NOISE, _STREAM_JITTER, _STREAM_CREAK = 0, 1, 2


@dataclass
class FilterParams:
    """Per-frame filter. All fields are ``[B, F, harm_bins]``.

    ``env`` is the log power envelope ``E``; ``ap`` is the aperiodicity logit ``a`` (with
    ``renderer="dual_gain"``, the noise branch log-power); ``phase`` is phase rotation, radians.
    """

    env: Tensor
    ap: Tensor
    phase: Tensor

    def slice(self, start: int, end: int) -> FilterParams:
        """Frames ``[start, end)``: the parameter window for a chunk."""
        return FilterParams(self.env[:, start:end], self.ap[:, start:end], self.phase[:, start:end])


# ============================================================================================
# STFT / iSTFT. Real (re, im) pairs instead of complex tensors: for export these two
# functions can be replaced with a convolutional implementation without touching the rest.
# ============================================================================================


def stft(x: Tensor, window: Tensor, hop: int) -> tuple[Tensor, Tensor]:
    """``x [B, (J−1)·hop + W]`` → ``(re, im)``, each ``[B, J, W/2+1]``. No edge padding."""
    spec = torch.view_as_real(torch.fft.rfft(x.unfold(1, window.numel(), hop) * window, dim=-1))
    return spec[..., 0], spec[..., 1]


def istft(re: Tensor, im: Tensor, window: Tensor, hop: int) -> Tensor:
    """``(re, im) [B, J, W/2+1]`` → overlap-added windows ``[B, (J−1)·hop + W]``, unnormalized."""
    size = window.numel()
    frames = torch.fft.irfft(torch.complex(re, im), n=size, dim=-1) * window
    length = (frames.shape[1] - 1) * hop + size
    return F.fold(frames.transpose(1, 2), (1, length), (1, size), stride=(1, hop))[:, 0, 0]


# ============================================================================================
# Stateless generator and phase
# ============================================================================================


def _hash32(x: Tensor) -> Tensor:
    """Hash a 32-bit counter (int64 holding values < 2³²).

    Multipliers are below 2³¹, so the product stays within int64 and the result is the same in
    any environment (PyTorch, ONNX, JS).
    """
    x = x ^ (x >> 16)
    x = (x * 0x21F0AAAD) & _MASK32
    x = x ^ (x >> 15)
    x = (x * 0x735A2D97) & _MASK32
    return x ^ (x >> 15)


def _hash32_i32(x: Tensor) -> Tensor:
    """``_hash32`` in int32: the same 32 bits (two's complement), half the memory.

    int32 multiplication and addition wrap modulo 2³² (like uint32); the logical shift is an
    arithmetic shift with the high bits masked. GPU synthesis is bound by these elementwise ops
    over all samples; bit-exact agreement with int64 is checked by tests.
    """
    x = x ^ ((x >> 16) & 0xFFFF)
    x = x * 0x21F0AAAD
    x = x ^ ((x >> 15) & 0x1FFFF)
    x = x * 0x735A2D97
    return x ^ ((x >> 15) & 0x1FFFF)


def _key_i32(key: Tensor) -> Tensor:
    """Key ``[0, 2³²)`` (int64) → int32 with the same 32 bits."""
    key = key & _MASK32
    return torch.where(key >= 1 << 31, key - (1 << 32), key).to(torch.int32)


def _uniform(key: Tensor, index: Tensor) -> Tensor:
    """Uniform noise on ``[-1, 1)``; the value depends only on the (key, index) pair.

    A counter-based generator instead of ``torch.Generator``: the result depends neither on
    padding length, nor on batch position, nor on device, and can be reproduced outside
    PyTorch. Computed in int32 (``_hash32_i32``), bit-exact with
    ``_hash32((index + key) & _MASK32) >> 8`` for ``0 <= index < 2³¹`` (sample and period indices).
    """
    index = index if index.dtype == torch.int32 else index.to(torch.int32)
    bits = (_hash32_i32(index + _key_i32(key)) >> 8) & 0xFFFFFF  # 24 bits, exact
    return bits.float() * (2.0**-23) - 1.0


def _accumulate(inc: Tensor) -> tuple[Tensor, Tensor]:
    """Cumulative phase of ``inc [B, N]`` (periods per sample) → (whole periods, fraction).

    The sum runs in fixed-point integers. A plain float32 cumsum loses precision by the end of a
    phrase (at the 3000th period the grid step is 2e-4 period, so upper harmonics get noisy) and
    depends on summation order, i.e. on device; the integer sum is exact and the same everywhere.
    """
    total = (inc * _FIX).round().long().cumsum(1)
    frac = ((total >> (_FIX_BITS - 24)) & 0xFFFFFF).float() * (2.0**-24)  # 24 bits, exact
    return total >> _FIX_BITS, frac


def _dirichlet(frac: Tensor, inc: Tensor) -> Tensor:
    """Band-limited impulse: ``frac`` is phase in periods, ``inc`` is periods per sample.

    Closed-form sum of ``cos(kθ)``, k = 1..K; K = BAND_LIMIT / inc. The fractional part of K fades
    in the top harmonic so moving F0 causes no clicks. The factor gives unit power at any F0:
    peak ≈ sqrt(T0), no DC component.
    """
    harmonics = (BAND_LIMIT / inc).clamp_min(1.0)
    whole = harmonics.floor()
    part = harmonics - whole
    theta = (2.0 * math.pi) * frac
    half = torch.sin(0.5 * theta)
    near = half.abs() < 1e-4  # 0/0 right at the impulse: take the limit
    safe = torch.where(near, torch.ones_like(half), half)
    core = torch.where(near, whole, torch.sin((whole + 0.5) * theta) / (2.0 * safe) - 0.5)
    wave = core + part * torch.cos((whole + 1.0) * theta)
    return wave * torch.sqrt(2.0 / (whole + part * part))


def _pulse_train(inc: Tensor, depth: Tensor | float | None, key: Tensor) -> tuple[Tensor, Tensor]:
    """Unit-power pulse train ``[B, N]`` at frequency ``inc`` (periods per sample)
    and its phase in periods ``[0, 1)`` (0 = impulse; no gradient).

    ``depth`` is irregularity: the max relative period deviation (first-order estimate; 0.2
    gives up to ~0.25). It enters as a small phase offset: one random number per period,
    linearly smoothed between midpoints of adjacent periods, so the frequency is constant within
    a period and changes away from the impulse. The offset is bounded: impulses "jitter" around
    their places without drifting, and the period count and mean F0 are preserved. The gradient
    flows only into ``depth`` (local, hence meaningful), not into frequency.
    """
    with torch.no_grad():
        count, frac = _accumulate(inc)
        if depth is not None:
            late = frac >= 0.5
            # span between period midpoints containing the impulse (int32 index for the hash)
            period = count.to(torch.int32) + late
            pos = frac + 0.5 - late.float()
            left = _uniform(key, period)
            slope = _uniform(key, period + 1) - left
            wobble = left + slope * pos
            inc = inc * (1.0 + depth * slope)  # instantaneous frequency, for the harmonic count
    if depth is not None:
        frac = frac + depth * wobble
        frac = frac - frac.detach().floor()
    return _dirichlet(frac, inc), frac.detach()


def _band_matrix(harm_win: int, noise_win: int) -> Tensor:
    """Matrix ``[noise_bins, harm_bins]``: per-bin power of the harmonic branch → noise branch.

    Each bin of the full (two-sided) spectrum splits its power between the two nearest bins of
    the coarse grid (triangular averaging); then the spectrum is folded in half using symmetry.
    Total power is preserved exactly, and with an integer window ratio rows sum to 1, so a flat
    envelope stays flat.
    """
    ratio = harm_win / noise_win
    k = torch.arange(harm_win)
    pos = k / ratio
    low = pos.floor().long()
    t = pos - low
    full = torch.zeros(noise_win, harm_win)
    full[low % noise_win, k] += (1.0 - t) / ratio
    full[(low + 1) % noise_win, k] += t / ratio
    half = harm_win // 2
    band = full[: noise_win // 2 + 1, : half + 1].clone()
    band[:, 1:half] += full[: noise_win // 2 + 1, half + 1 :].flip(1)
    return band


def ap_ramp(bins: int, window: int, sample_rate: int, low_hz: float, high_hz: float) -> Tensor:
    """Initial per-bin aperiodicity logit bias ``[bins]``.

    ``AP_INIT_LOW`` below ``low_hz``, ``AP_INIT_HIGH`` above ``high_hz``, raised-cosine in
    between: the classic maximum voiced frequency prior (MVF/HNM). Only a training start point;
    the model is free to move away from it.
    """
    freqs = torch.arange(bins, dtype=torch.float32) * (sample_rate / window)
    t = ((freqs - low_hz) / max(high_hz - low_hz, 1.0)).clamp(0.0, 1.0)
    rise = 0.5 * (1.0 - torch.cos(math.pi * t))
    return AP_INIT_LOW + (AP_INIT_HIGH - AP_INIT_LOW) * rise


def _ola_norm(window: Tensor, hop: int) -> Tensor:
    """``[hop]``: inverse periodic sum of squared windows, starting at the frame sample."""
    size = window.numel()
    padded = F.pad(window.square(), (0, -size % hop))
    return torch.roll(1.0 / padded.view(-1, hop).sum(0), -(size // 2 % hop))


# ============================================================================================
# Renderer
# ============================================================================================


class Renderer(nn.Module):
    """Filter heads and DSP. Only ``head`` is trainable: ``Linear(dec_dim → 3·harm_bins)``."""

    harm_window: Tensor
    noise_window: Tensor
    harm_norm: Tensor
    noise_norm: Tensor
    band: Tensor

    def __init__(self, audio: AudioConfig, model: ModelConfig) -> None:
        super().__init__()
        if audio.hop % 2 or audio.hop % audio.harm_hop or audio.hop % audio.noise_hop:
            raise ValueError("the frame hop must be even and divisible by the renderer hops")
        if model.renderer not in ("energy_ap", "dual_gain"):
            raise ValueError(f"renderer: {model.renderer!r}")
        self.sample_rate = audio.sample_rate
        self.hop = audio.hop
        self.harm_hop = audio.harm_hop
        self.noise_hop = audio.noise_hop
        self.bins = audio.harm_bins
        self.mode = model.renderer
        self.phase_head = model.phase_head
        self.jitter = model.jitter
        self.creak = model.creak
        self.creak_hz = model.creak_hz
        self.noise_am = model.noise_am
        self.sharpen = float(model.env_sharpen)
        window = torch.hann_window(SHARPEN_BINS + 2, periodic=False)[1:-1]
        self.register_buffer("sharpen_kernel", (window / window.sum()).view(1, 1, -1), False)
        # F0 outside these bounds is garbage (padding, planner failure); one-octave margin
        self.f0_low = 0.5 * audio.f0_min
        self.f0_high = min(2.0 * audio.f0_max, 0.25 * audio.sample_rate)

        self.head = nn.Linear(model.dec_dim, self.bins * (3 if self.phase_head else 2))
        nn.init.normal_(self.head.weight, std=0.01)
        nn.init.zeros_(self.head.bias)  # a = 0.5, zero phase
        quiet = self.bins * (2 if self.mode == "dual_gain" else 1)
        nn.init.constant_(self.head.bias[:quiet], ENV_INIT)
        low, high = model.ap_init_hz
        if self.mode == "energy_ap" and high > 0.0:
            with torch.no_grad():
                self.head.bias[self.bins : 2 * self.bins] = ap_ramp(
                    self.bins, audio.harm_win, audio.sample_rate, low, high
                )

        harm_window = torch.hann_window(audio.harm_win)
        noise_window = torch.hann_window(audio.noise_win)
        self.register_buffer("harm_window", harm_window, persistent=False)
        self.register_buffer("noise_window", noise_window, persistent=False)
        self.register_buffer("harm_norm", _ola_norm(harm_window, audio.harm_hop), persistent=False)
        self.register_buffer(
            "noise_norm", _ola_norm(noise_window, audio.noise_hop), persistent=False
        )
        self.register_buffer(
            "band", _band_matrix(audio.harm_win, audio.noise_win), persistent=False
        )
        self._margin = max(
            self._reach_frames(audio.harm_win, audio.harm_hop),
            self._reach_frames(audio.noise_win, audio.noise_hop),
        )

    def _reach_frames(self, size: int, sub_hop: int) -> int:
        """Parameter frames past the chunk edge needed by a branch with window ``size``."""
        span = (size // 2 - 1) // sub_hop * sub_hop  # farthest subframe touching the chunk
        left = -((-span - self.hop // 2) // self.hop)
        right = (span - self.hop // 2) // self.hop + 2
        return max(left, right)

    @property
    def margin_frames(self) -> int:
        """Chunk margin: ``filter(start, end)`` needs parameters for ``[start−m, end+m)``."""
        return self._margin

    # ------------------------------------------------------------------ heads
    def heads(self, h: Tensor, mask: Tensor) -> FilterParams:
        """``h [B, F, dec_dim]``, ``mask [B, F]`` → filter parameters; silence on padding."""
        parts = self.head(h).split(self.bins, dim=-1)
        keep = mask[..., None]
        sharp = self.sharpen != 1.0 and not self.training  # an inference knob
        log_env = self.sharpened(parts[0]) if sharp else parts[0]
        env = torch.where(keep, log_env, torch.full_like(log_env, ENV_PAD))
        if self.mode == "dual_gain":
            ap = torch.where(keep, parts[1], torch.full_like(parts[1], ENV_PAD))
        else:
            ap = parts[1] * keep
        # tanh bounds rotation to ±π: values repeat beyond it and only confuse the gradient
        phase = math.pi * torch.tanh(parts[2]) * keep if self.phase_head else torch.zeros_like(env)
        return FilterParams(env, ap, phase)

    def sharpened(self, env: Tensor) -> Tensor:
        """Formant postfilter on a log-power envelope ``[..., bins]`` (inference knob).

        ``smooth + env_sharpen·(env − smooth)``, ``smooth`` — a Hann window of ``SHARPEN_BINS``
        along frequency (edges replicated); then shifted so that each frame keeps its power
        (``logsumexp`` over bins). Per frame, so streaming is unaffected.
        """
        raw = env.float()
        flat = raw.reshape(-1, 1, raw.shape[-1])
        pad = SHARPEN_BINS // 2
        kernel = self.get_buffer("sharpen_kernel").to(raw.dtype)
        smooth = F.conv1d(F.pad(flat, (pad, pad), mode="replicate"), kernel).reshape(raw.shape)
        sharp = smooth + self.sharpen * (raw - smooth)
        power = torch.logsumexp(raw, dim=-1, keepdim=True)
        sharp = sharp + (power - torch.logsumexp(sharp, dim=-1, keepdim=True))
        return sharp.to(env.dtype)

    # ------------------------------------------------------------------ excitation
    def excitation(
        self,
        f0_hz: Tensor,
        creak: Tensor,
        jitter: Tensor,
        n_frames: Tensor,
        *,
        seed: int | Tensor = 0,
        noise_am: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Unit-power pulses and noise ``[B, F·hop]`` for the whole phrase; zeros past its end.

        ``f0_hz``, ``creak`` ∈ [0, 1], ``jitter`` ∈ [0, 1] are ``[B, F]``. ``seed``: a ``[B]``
        tensor gives each phrase its own seed (the result does not depend on batch contents); a
        number gives phrase ``b`` the seed ``seed + b``. The gradient flows into ``creak`` and
        ``jitter`` but not ``f0_hz``: the frequency derivative through accumulated phase is
        useless and would only spoil the prosody heads.

        ``noise_am [B, F]`` ∈ [0, 1] (only with ``ModelConfig.noise_am``): noise comes
        in bursts in step with the main pulse train, ``noise·(1 + d·cos θ)/sqrt(1 + d²/2)``,
        ``d = NOISE_AM_MAX·noise_am``, θ is the train phase before mixing with creak. Noise power
        stays unit; the gradient flows into ``noise_am`` but not into the phase.
        """
        batch, frames = f0_hz.shape
        device = f0_hz.device
        hop = self.hop
        with torch.autocast(device.type, enabled=False):
            if isinstance(seed, Tensor):
                seeds = seed.to(device=device, dtype=torch.long).reshape(-1).expand(batch)
            else:
                seeds = seed + torch.arange(batch, device=device)
            keys = _hash32((seeds[:, None] * 4 + torch.arange(3, device=device)) & _MASK32)
            n_frames = n_frames.to(device)
            # hold the last frame past the phrase end: batch neighbors do not affect its tail
            hold = torch.minimum(
                torch.arange(frames, device=device)[None], n_frames.clamp(1, frames)[:, None] - 1
            )

            def upsample(x: Tensor) -> Tensor:
                x = x.float().gather(1, hold)[:, None]
                return F.interpolate(x, scale_factor=hop, mode="linear", align_corners=False)[:, 0]

            inc = upsample(f0_hz.detach()).clamp(self.f0_low, self.f0_high) / self.sample_rate
            depth = JITTER_DEPTH * upsample(jitter).clamp(0.0, 1.0) if self.jitter else None
            pulse, phase = _pulse_train(inc, depth, keys[:, _STREAM_JITTER, None])
            if self.creak:
                # creaky train: sparse irregular impulses; equal-power mix (cos² + sin²)
                gate = upsample(creak).clamp(0.0, 1.0) * (0.5 * math.pi)
                slow = torch.full_like(inc, self.creak_hz / self.sample_rate)
                rough, _ = _pulse_train(slow, CREAK_DEPTH, keys[:, _STREAM_CREAK, None])
                pulse = gate.cos() * pulse + gate.sin() * rough
            index = torch.arange(frames * hop, device=device, dtype=torch.int32)[None]
            noise = math.sqrt(3.0) * _uniform(keys[:, _STREAM_NOISE, None], index)  # variance 1
            if self.noise_am and noise_am is not None:
                depth_am = NOISE_AM_MAX * upsample(noise_am).clamp(0.0, 1.0)
                swing = 1.0 + depth_am * torch.cos((2.0 * math.pi) * phase)
                noise = noise * swing / torch.sqrt(1.0 + 0.5 * depth_am * depth_am)
            valid = index < n_frames[:, None] * hop
            return pulse * valid, noise * valid

    # ------------------------------------------------------------------ filter
    def _gains(self, params: FilterParams) -> tuple[Tensor, Tensor]:
        """Per-frame amplitude gains: harmonic ``[B, P, 301]`` and noise ``[B, P, 61]``."""
        env = params.env.float().clamp(max=ENV_MAX)
        ap = params.ap.float()
        if self.mode == "dual_gain":
            log_harm, log_noise = env, ap.clamp(max=ENV_MAX)
        else:  # E·(1−a) and E·a in logs: no sqrt of zero, no loss of small a
            log_harm, log_noise = env + F.logsigmoid(-ap), env + F.logsigmoid(ap)
        noise_power = torch.exp(log_noise) @ self.band.T
        return torch.exp(0.5 * log_harm), torch.sqrt(noise_power + POWER_EPS)

    def _shape(
        self,
        source: Tensor,
        gain: Tensor,
        phase: Tensor | None,
        window: Tensor,
        norm: Tensor,
        sub_hop: int,
        start: int,
        end: int,
        first: int,
        last: Tensor,
    ) -> Tensor:
        """One branch for frames ``[start, end)``: STFT → gain (and phase) → iSTFT.

        ``gain``/``phase`` start at frame ``first``; ``last [B]`` is the last frame of the phrase.
        """
        hop, size = self.hop, window.numel()
        batch, samples = source.shape
        per_frame = hop // sub_hop
        reach = (size // 2 - 1) // sub_hop  # subframes past the chunk edge whose windows touch it
        j0, j1 = start * per_frame - reach, end * per_frame + reach
        low, high = j0 * sub_hop - size // 2, j1 * sub_hop + size // 2
        segment = source[:, max(low, 0) : min(high, samples)]
        segment = F.pad(segment, (max(-low, 0), max(high - samples, 0)))  # zeros past phrase edges
        re, im = stft(segment, window, sub_hop)

        # subframe position relative to frame centers, in integers so chunks match exactly
        offset = torch.arange(j0, j1 + 1, device=source.device) * sub_hop - hop // 2
        frame = torch.div(offset, hop, rounding_mode="floor")
        weight = ((offset - frame * hop).float() / hop)[None, :, None]
        rows = torch.arange(batch, device=source.device)[:, None]
        top = gain.shape[1] - 1
        a = (torch.minimum(frame.clamp_min(0)[None], last[:, None]) - first).clamp(0, top)
        b = (torch.minimum((frame + 1).clamp_min(0)[None], last[:, None]) - first).clamp(0, top)

        g = torch.lerp(gain[rows, a], gain[rows, b], weight)
        if phase is None:
            re, im = re * g, im * g
        else:
            angle = torch.lerp(phase[rows, a], phase[rows, b], weight)
            cos, sin = angle.cos() * g, angle.sin() * g
            re, im = re * cos - im * sin, re * sin + im * cos
        wave = istft(re, im, window, sub_hop)
        skip = reach * sub_hop + size // 2
        wave = wave[:, skip : skip + (end - start) * hop]
        return (wave.reshape(batch, -1, sub_hop) * norm).reshape(batch, -1)

    def filter(
        self,
        params: FilterParams,
        pulse: Tensor,
        noise: Tensor,
        start: int = 0,
        end: int | None = None,
        *,
        n_frames: Tensor | None = None,
    ) -> Tensor:
        """Waveform ``[B, (end−start)·hop]`` of frames ``[start, end)``: a full-render slice.

        ``pulse``/``noise`` is the whole-phrase excitation. ``params`` covers either the whole
        phrase or frames ``[start−m, end+m)`` clipped at the phrase edges (``m = margin_frames``).
        ``n_frames [B]`` is needed in a padded batch: a short phrase's tail holds its last frame,
        and samples past its end are zeroed. Stateless.
        """
        hop, margin = self.hop, self.margin_frames
        batch, samples = pulse.shape
        total = samples // hop
        end = total if end is None else end
        if samples != total * hop or noise.shape != pulse.shape:
            raise ValueError("excitation must be [B, F·hop] and of the same shape")
        if not 0 <= start < end <= total:
            raise ValueError(f"chunk [{start}, {end}) is outside a phrase of {total} frames")
        first, stop = max(0, start - margin), min(total, end + margin)
        given = params.env.shape[1]
        if given == total:
            params = params.slice(first, stop)
        elif given != stop - first:
            raise ValueError(
                f"parameters for {given} frames; need frames [{first}, {stop}) "
                f"or the whole phrase ({total})"
            )
        device = pulse.device
        with torch.autocast(device.type, enabled=False):
            if n_frames is None:
                last = torch.full((batch,), total - 1, device=device)
            else:
                last = n_frames.to(device).clamp(1, total) - 1
            gain_harm, gain_noise = self._gains(params)
            wave = self._shape(
                pulse.float(), gain_harm, params.phase.float(), self.harm_window,
                self.harm_norm, self.harm_hop, start, end, first, last,
            )  # fmt: skip
            wave = wave + self._shape(
                noise.float(), gain_noise, None, self.noise_window,
                self.noise_norm, self.noise_hop, start, end, first, last,
            )  # fmt: skip
            if n_frames is not None:
                index = torch.arange(start * hop, end * hop, device=device)[None]
                wave = wave * (index < n_frames.to(device)[:, None] * hop)
        return wave

    def forward(
        self,
        h: Tensor,
        mask: Tensor,
        f0_hz: Tensor,
        creak: Tensor,
        jitter: Tensor,
        n_frames: Tensor,
        seed: int | Tensor = 0,
        noise_am: Tensor | None = None,
    ) -> Tensor:
        """Whole phrase: ``h [B, F, dec_dim]``, excitation controls ``[B, F]`` → ``[B, F·hop]``."""
        params = self.heads(h, mask)
        pulse, noise = self.excitation(f0_hz, creak, jitter, n_frames, seed=seed, noise_am=noise_am)
        return self.filter(params, pulse, noise, 0, h.shape[1], n_frames=n_frames)
