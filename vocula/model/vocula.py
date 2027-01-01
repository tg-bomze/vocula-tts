"""Model assembly: ``Vocula`` for training (``forward``), synthesis and streaming rendering."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..config import Config
from ..types import Y_DIM, Y_LOGDUR, Y_PAUSE_AFTER, Y_PAUSE_BEFORE, Stats
from ..units import (
    energy_contour,
    f0_contour,
    f0_limits,
    pause_floor,
    pause_floor_frames,
    prosody_offsets,
    round_durations,
    smooth_f0,
    soft_limit_f0,
    speaker_f0_hz,
    token_durations,
    unit_valid,
)
from .acoustic import FrameDecoder, GaussianUpsampler
from .layers import apply_mask, length_mask
from .planner import Planner, counter_noise, host_to, scaled
from .question import (
    as_statement,
    guided_plans,
    needs_rise,
    raise_focus,
    raise_question,
    raise_word,
)
from .renderer import Renderer
from .text import (
    CONTROL_CLIP,
    Accentor,
    Controls,
    PhonemeEncoder,
    SMPEmbedding,
    accent_loss,
    hypothesis_probs,
    hypothesis_scores,
)

# Training-only modules: excluded from the shipped model and the parameter count.
TRAIN_ONLY: tuple[str, ...] = ("mel_head",)
# Prosody teacher forcing: the time t0 to which the truth is noised before refinement
# (x_t0 = (1 − t0)·noise + t0·y) is drawn uniformly from this interval. Below 0.3 less than a
# third of the recording's signal remains: the refined prosody is a nearly independent sample,
# and the reconstruction loss would teach the decoder to distrust its own F0 and energy input.
# Above 0.8 the result is almost the truth, and the decoder would not see the planner errors
# it has to live with at synthesis. The interval in between gives deviations of every
# quantity, from slight to noticeable.
TF_T0_MIN = 0.3
TF_T0_MAX = 0.8
# Unit vector components always taken from the alignment during training.
_DURATION_DIMS: tuple[int, ...] = (Y_LOGDUR, Y_PAUSE_AFTER, Y_PAUSE_BEFORE)
# Typical log-mel level of speech: the mel head bias starts there so its first loss steps are
# not spent fitting a constant.
_MEL_INIT = -5.0
_SEED_RANGE = 2**31 - 1


class _Contours(NamedTuple):
    """Per-frame control for the whole phrase, all ``[B, F]`` in float32."""

    spline: Tensor  # F0 from unit points, semitones from speaker median
    energy: Tensor  # Y_ENERGY-normalized
    residual: Tensor  # micro-head F0 residual, semitones
    creak: Tensor  # 0..1
    jitter: Tensor  # 0..1
    noise_am: Tensor | None = None  # 0..1, only with ModelConfig.noise_am


@dataclass
class Plan:
    """Everything computed at the phoneme and syllable rates, plus whole-phrase excitation.

    This is enough for ``Vocula.render`` to produce any frame span without state.
    """

    h: Tensor  # [B,T,enc_dim] encoder states
    c: Tensor  # [B,ctrl_dim] condition vector
    dur: Tensor  # long [B,T] frames per token
    n_tokens: Tensor  # long [B]
    n_frames: Tensor  # long [B]
    pause: Tensor  # bool [B,T] silent tokens
    prosody: Tensor  # [B,F,len(decoder.prosody_names)] decoder input
    pulse: Tensor  # [B,F·hop] pulse train
    noise: Tensor  # [B,F·hop] noise
    f0_hz: Tensor  # [B,F] excitation F0 (spline + residual)
    unit_y: Tensor  # [B,U,7] unit vectors
    probs: Tensor  # [B,W,K] stress hypothesis probabilities
    controls: Tensor  # [B,n_controls] controls in z-units, as fed to the model

    @property
    def frames(self) -> int:
        """F: frame count of the longest phrase in the batch."""
        return int(self.prosody.shape[1])


class TokenPlan(NamedTuple):
    """First plan stage (``Vocula._plan_tokens``): phoneme and syllable rates, before frames."""

    h: Tensor  # [B,T,enc_dim] encoder states
    c: Tensor  # [B,ctrl_dim] condition vector
    y: Tensor  # [B,U,7] unit vectors
    dur: Tensor  # long [B,T] frames per token
    n_frames: Tensor  # long [B]
    micro: Tensor  # [B,T,3|4] token-rate "micro" head
    probs: Tensor  # [B,W,K] stress hypothesis probabilities
    values: Tensor  # [B,n_controls] controls in z-units
    seeds: Tensor  # long [B] phrase seeds


def _draw_device(generator: torch.Generator | None) -> torch.device:
    return generator.device if generator is not None else torch.device("cpu")


class Vocula(nn.Module):
    """The full model. ``deploy=True`` omits ``TRAIN_ONLY`` modules (synthesis only)."""

    def __init__(self, cfg: Config, stats: Stats | None = None, *, deploy: bool = False) -> None:
        super().__init__()
        cfg.validate()
        model = cfg.model
        if stats is None:
            count = model.n_speakers
            base = Stats()
            stats = Stats(
                speakers=model.speakers,
                f0_ref_hz=base.f0_ref_hz * count,
                control_mean=base.control_mean * count,
                control_std=base.control_std * count,
            )
        if tuple(stats.speakers) != tuple(model.speakers):
            raise ValueError(
                f"Stats speakers {list(stats.speakers)} differ from model.speakers "
                f"{list(model.speakers)} (see vocula.data.dataset.align_stats)"
            )
        self.cfg = cfg
        self.stats = stats
        self.hop = cfg.audio.hop
        self.accentor = Accentor(model) if model.smp != "off" else None
        self.embedding = SMPEmbedding(model)
        self.encoder = PhonemeEncoder(model)
        self.controls = Controls(model)
        self.planner = Planner(model, stats)
        self.upsampler = GaussianUpsampler(model)
        self.decoder = FrameDecoder(model)
        self.renderer = Renderer(cfg.audio, model)
        self.mel_head: nn.Linear | None = None
        if not deploy:
            self.mel_head = nn.Linear(model.dec_dim, cfg.audio.n_mels)
            nn.init.constant_(self.mel_head.bias, _MEL_INIT)
        # Duration bias correction: duration is predicted in log space, and its
        # exponential is on average shorter than the truth. The factor is fitted on
        # validation (``calibrate_durations``) and stored with the weights.
        self.dur_scale: Tensor
        self.register_buffer("dur_scale", torch.ones(()))
        # Synthesis tables on the model device (not saved: built from ``stats`` and symbols,
        # so old checkpoints load as before). Synthesis stages only index them, with no host
        # copies, which are forbidden during CUDA graph capture (``vocula.engine``).
        self.f0_ref_table: Tensor
        self.f0_limit_table: Tensor
        self.pause_floor_table: Tensor
        ref = torch.tensor(stats.f0_ref_hz, dtype=torch.float32)
        self.register_buffer("f0_ref_table", ref, persistent=False)
        limits = torch.tensor(f0_limits(stats), dtype=torch.float32)
        self.register_buffer("f0_limit_table", limits, persistent=False)
        self.register_buffer("pause_floor_table", pause_floor_frames(), persistent=False)
        weights = cfg.train.weights
        # The regression head keeps the pitch-spread correction inside its loss; its weight
        # is relative to the planner loss weight, so the trainer multiplies the sum once.
        self._spread_weight = weights.get("pitch_spread", 2.0) / max(weights.get("plan", 1.0), 1e-8)

    def calibrate_durations(self, scale: float) -> None:
        """Set the predicted duration factor: usually ``true frames / predicted frames`` on
        validation at ``temperature=0``. Paired training steps do not see it."""
        if not scale > 0.0:
            raise ValueError("the duration multiplier must be positive")
        self.dur_scale.fill_(float(scale))

    def deploy_state_dict(self) -> dict[str, Tensor]:
        """Shipped weights: ``state_dict`` without ``TRAIN_ONLY`` modules."""
        return {k: v for k, v in self.state_dict().items() if k.split(".")[0] not in TRAIN_ONLY}

    # ----------------------------------------------------------------------------------------
    # phoneme rate
    # ----------------------------------------------------------------------------------------

    def text(
        self, batch: dict[str, Tensor], *, hard: bool | Tensor = False
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Accentor → hypothesis probabilities → SMP embedding → encoder.

        Returns ``(h [B,T,enc_dim], stress_exp [B,T], probs [B,W,K], scores [B,W,K],
        mask [B,T])``. ``hard`` means argmax instead of softmax for unlabeled words (a shared
        flag or ``bool [B]``); with ``smp="hard"`` it is always on. With ``smp="off"`` there is
        no accentor: ``probs`` is the one-hot label (hypothesis 0 if unlabeled), for reporting
        only, and the model input is the reference ``ids`` and ``stress``.
        """
        return self._text(batch, hard)

    def guided_text(
        self, batch: dict[str, Tensor], *, hard: bool | Tensor = False
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """``text`` with stress guidance (``cfg.model.stress_guidance``, inference).

        The phoneme states and the expected stress are extrapolated from the reading the accentor
        would choose to the marked one: ``lerp(unmarked, marked, w)``. The encoder takes both
        readings as one batch. With ``cfg.model.text_passes`` below 4 the encoder input is
        extrapolated instead: it is linear in the hypothesis probabilities, so the encoder runs
        once. A word whose mark matches the accentor's choice does not move; at 1 it is ``text``
        itself. The returned ``probs`` are the plain ones.
        """
        knobs = self.cfg.model
        return self._text(batch, hard, knobs.stress_guidance, twice=knobs.text_passes >= 4)

    def _text(
        self,
        batch: dict[str, Tensor],
        hard: bool | Tensor,
        guidance: float = 1.0,
        *,
        twice: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        mask = length_mask(batch["n_tokens"], batch["ids"].shape[1])
        n_cand = batch["n_cand"]
        if self.accentor is None:
            zeros = torch.zeros(batch["chars"].shape, device=mask.device)
            scores = hypothesis_scores(zeros, zeros, batch["cand_char"], batch["cand_yo"], n_cand)
            probs = hypothesis_probs(scores, batch["label"], torch.ones_like(n_cand).bool(), n_cand)
            x, stress_exp = self.embedding(batch)
        else:
            h_c, s, y = self.accentor(batch["chars"], batch["n_chars"])
            scores = hypothesis_scores(s, y, batch["cand_char"], batch["cand_yo"], n_cand)
            hard = True if self.cfg.model.smp == "hard" else hard
            probs = hypothesis_probs(scores, batch["label"], batch["given"], n_cand, hard=hard)
            read = probs
            if guidance != 1.0:
                none = torch.zeros_like(batch["given"])
                free = hypothesis_probs(scores, batch["label"], none, n_cand, hard=hard)
                if twice:
                    x, stress_exp = self.embedding(batch, probs, h_c)
                    x0, stress0 = self.embedding(batch, free, h_c)
                    both = self.encoder(torch.cat([x, x0]), torch.cat([mask, mask]))
                    h, h0 = both.chunk(2)
                    h = apply_mask(torch.lerp(h0, h, guidance), mask)
                    stress_exp = torch.lerp(stress0, stress_exp, guidance) * mask
                    return h, stress_exp, probs, scores, mask
                read = torch.lerp(free, probs, guidance)
            x, stress_exp = self.embedding(batch, read, h_c)
        return self.encoder(x, mask), stress_exp, probs, scores, mask

    @property
    def asks(self) -> bool:
        """Question intonation is raised (``cfg.model.question_rise``, ``question_focus``,
        ``question_word``): synthesis with the CFM planner only, training never sees it."""
        on = self.rises or self.cfg.model.marks_questions
        return on and self.planner.generative and not self.training

    @property
    def rises(self) -> bool:
        """The end of some yes/no questions is raised (``question_rise``), which takes another
        reading of the text, so ``cfg.model.text_passes`` of 1 turns it off."""
        return self.cfg.model.question_rise > 0.0 and self.cfg.model.text_passes > 1

    def raise_questions(
        self,
        y: Tensor,
        g: Tensor,
        c: Tensor,
        stress_exp: Tensor,
        batch: dict[str, Tensor],
        noise: Tensor,
        temperature: float | Tensor,
        steps: int | None = None,
        hard: bool | Tensor = False,
        rise: bool | None = None,
    ) -> Tensor:
        """Planner sample ``y`` with raised question intonation (``model.question``): the final
        rise of yes/no questions (``cfg.model.question_rise``), the peak on the word asked about
        (``cfg.model.question_focus``) or on the question word (``cfg.model.question_word``).
        ``noise`` is the noise of that sample, ``g`` and ``c`` its condition and controls.

        The final rise reads the text once more, as a statement, and samples the planner at
        several weights. ``rise`` says whether to do it, for the whole batch and with static
        shapes; by default only the phrases that need it (``needs_rise``) go through it."""
        scale, focus = self.stats.f0_scale_st, self.cfg.model.question_focus
        if focus > 0.0:
            y = raise_focus(y, stress_exp, batch, scale, focus)
        if (word := self.cfg.model.question_word) > 0.0:
            y = raise_word(y, stress_exp, batch, scale, word)
        if not self.rises:
            return y
        if rise is None:
            rows = needs_rise(batch).nonzero()[:, 0]
            if not rows.numel():
                return y
            whole, noise = y, scaled(temperature, noise.to(y))[rows]
            y, g, c, stress_exp = (value[rows] for value in (y, g, c, stress_exp))
            batch = {key: value[rows] for key, value in batch.items()}
        elif not rise:
            return y
        else:
            rows, whole, noise = None, y, scaled(temperature, noise.to(y))
        plain = as_statement(batch)
        h0, stress0, *_ = self.guided_text(plain, hard=hard)
        g0 = self.planner.condition(h0, stress0, plain, c)
        plans = guided_plans(self.planner, y, g, g0, batch["n_units"], noise, steps)
        y = raise_question(plans, stress_exp, batch, scale, self.cfg.model.question_rise)
        return y if rows is None else whole.index_copy(0, rows, y.to(whole.dtype))

    def _control_values(
        self, predicted: Tensor, controls: Tensor | None, shift: Tensor | None
    ) -> Tensor:
        """Synthesis controls in z-units: the prediction, overridden by user values
        (``NaN`` keeps the prediction), plus an additive shift."""
        z = predicted.float()
        if controls is not None:
            given = torch.as_tensor(controls, dtype=z.dtype, device=z.device).expand_as(z)
            z = torch.where(torch.isnan(given), z, given)
        if shift is not None:
            z = z + torch.as_tensor(shift, dtype=z.dtype, device=z.device).expand_as(z)
        return z.clamp(-CONTROL_CLIP, CONTROL_CLIP)

    def apply_prosody(self, y: Tensor, prosody: Tensor, n_units: Tensor) -> Tensor:
        """Per-word prosody on top of the planner sample.

        ``prosody [B,U,3] | [U,3]`` per unit: duration factor, F0 shift in semitones, log-RMS
        shift (``vocula.units.prosody_offsets``; ``vocula.markup.unit_prosody`` builds rows from
        words). Padding units get no offset; neutral rows ``(1, 0, 0)`` leave the plan
        bit-identical.
        """
        offsets = prosody_offsets(prosody.to(y.device), self.stats, self.cfg.model.plan_unit)
        offsets = offsets.expand_as(y) if offsets.ndim == 2 else offsets
        if offsets.shape != y.shape:
            raise ValueError(
                f"unit prosody {tuple(prosody.shape)} does not fit the plan {tuple(y.shape)}"
            )
        valid = unit_valid(n_units, y.shape[1])[..., None]
        return y + torch.where(valid, offsets, torch.zeros_like(offsets))

    def enhance_contours(self, contours: _Contours, speaker: Tensor) -> _Contours:
        """Soft limit of the F0 spline by speaker quantiles (``enhance`` flag).

        Applied before the excitation and the decoder input, so both see the same F0.
        The micro-head residual is untouched: it is already
        bounded by ``f0_residual_st``.
        """
        limited = soft_limit_f0(contours.spline, speaker, self.f0_limit_table)
        return contours._replace(spline=limited)

    # ----------------------------------------------------------------------------------------
    # from the phoneme and syllable rates to frames
    # ----------------------------------------------------------------------------------------

    def _contours(
        self,
        batch: dict[str, Tensor],
        y: Tensor,
        dur: Tensor,
        micro: Tensor,
        weights: Tensor,
        n_frames_max: int,
    ) -> _Contours:
        """F0 and energy contours from unit vectors, and the "micro" head upsampled to frames.

        All in float32 outside autocast: the duration exponential and spline knots lose frames
        in half precision. The creak and jitter sigmoid is taken at the token rate, before
        upsampling, so past the phrase end they are zero rather than 0.5.
        """
        model = self.cfg.model
        with torch.autocast(y.device.type, enabled=False):
            y = y.float()
            spline = f0_contour(y, dur, batch, n_frames_max, self.stats)
            energy = energy_contour(y, dur, batch, n_frames_max, self.stats)
            micro = micro.float()
            values = torch.cat([micro[..., :1], torch.sigmoid(micro[..., 1:])], dim=-1)
            raised = GaussianUpsampler.upsample_values(values, weights.float())
            zero = torch.zeros_like(spline)
            # micro() always returns creak and jitter; those disabled in the config are not read
            creak = raised[..., 1] if model.creak else zero
            jitter = raised[..., 2] if model.jitter else zero
            noise_am = raised[..., 3] if model.noise_am else None
        return _Contours(spline, energy, raised[..., 0], creak, jitter, noise_am)

    def _prosody(self, contours: _Contours) -> Tensor:
        """Decoder input ``[B,F,5]`` (``[B,F,6]`` with ``noise_am``) in
        ``decoder.prosody_names`` order, without gradient."""
        model = self.cfg.model
        columns = [
            contours.spline / self.stats.f0_scale_st,
            contours.energy,
            contours.residual / model.f0_residual_st,
            contours.creak,
            contours.jitter,
        ]
        if contours.noise_am is not None:
            columns.append(contours.noise_am)
        return torch.stack(columns, dim=-1).detach()

    def _excite(
        self,
        contours: _Contours,
        speaker: Tensor,
        n_frames: Tensor,
        seeds: Tensor,
        spline: Tensor | None = None,
        smoothing: int = 0,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """F0 in Hz and whole-phrase excitation: ``(f0_hz [B,F], pulse, noise [B,F·hop])``.

        ``spline`` is an F0 spline replacing ``contours.spline`` (training: the spline over true
        points, so excitation harmonics sit where they are in the recording). ``smoothing`` is
        the ``smooth_f0`` window (synthesis: ``ModelConfig.pitch_smoothing``; the decoder input
        is not smoothed).
        """
        spline = contours.spline if spline is None else spline
        f0_st = smooth_f0(spline + contours.residual, n_frames, smoothing)
        f0_hz = speaker_f0_hz(f0_st, speaker, self.f0_ref_table)
        pulse, noise = self.renderer.excitation(
            f0_hz, contours.creak, contours.jitter, n_frames, seed=seeds,
            noise_am=contours.noise_am,
        )  # fmt: skip
        return f0_hz, pulse, noise

    # ----------------------------------------------------------------------------------------
    # training
    # ----------------------------------------------------------------------------------------

    def _teacher_forced(
        self,
        g: Tensor,
        batch: dict[str, Tensor],
        tf_prob: float,
        generator: torch.Generator | None,
    ) -> tuple[Tensor, Tensor, bool]:
        """Prosody for the decoder: ``(y [B,U,7], use_true bool [B], all_true)``.

        With probability ``tf_prob`` a phrase gets the true ``unit_y``, otherwise the truth
        noised to ``t0 ~ U[TF_T0_MIN, TF_T0_MAX]`` and integrated on by the planner. Durations
        and pauses stay from the alignment. No gradient flows into the planner: its own loss
        trains it, not reconstruction. The third value equals ``use_true.all()`` but is computed
        on the host where the random numbers live, so the caller need not sync with the GPU to
        decide whether to compute a second spline.
        """
        y_true = batch["unit_y"].float()
        n_batch = y_true.shape[0]
        if tf_prob >= 1.0:
            return y_true, torch.ones(n_batch, dtype=torch.bool, device=y_true.device), True
        draw = torch.rand(2, n_batch, generator=generator, device=_draw_device(generator))
        # The "all phrases on truth" decision is made where the numbers live (usually CPU),
        # without a GPU sync; comparing the same numbers gives the same mask.
        use_true = draw[0] < tf_prob
        if bool(use_true.all()):
            return y_true, host_to(use_true, y_true.device), True
        draw = host_to(draw, y_true.device)
        use_true = host_to(use_true, y_true.device)
        t0 = torch.where(use_true, 1.0, TF_T0_MIN + (TF_T0_MAX - TF_T0_MIN) * draw[1])
        known = torch.zeros(Y_DIM, dtype=torch.bool, device=y_true.device)
        known[list(_DURATION_DIMS)] = True
        with torch.no_grad():
            refined = self.planner.refine(
                g.detach(),
                y_true,
                batch["n_units"],
                t0=t0,
                generator=generator,
                known_mask=known.expand_as(y_true),
            )
        return torch.where(use_true[:, None, None], y_true, refined), use_true, False

    def forward(
        self,
        batch: dict[str, Tensor],
        *,
        tf_prob: float = 1.0,
        hard_stress: bool | Tensor = False,
        generator: torch.Generator | None = None,
        render: bool = True,
    ) -> dict[str, Tensor]:
        """Paired training step (steps 1–10).

        ``tf_prob`` is the fraction of phrases with true prosody at the decoder input (for the
        rest see ``_teacher_forced``); ``hard_stress`` is a hard hypothesis choice for unlabeled
        words; ``generator`` is the source of all step randomness (on CPU). ``render=False``
        runs only the phoneme and syllable rates, with no decoder or renderer; the batch may
        then lack audio, and losses with nothing to compute from are zero.

        Returns: ``probs``, ``acc_scores``, ``controls_pred``; losses ``loss_accent``,
        ``loss_controls``, ``loss_plan``, ``loss_share``; logs ``accent_acc``, ``plan_*``,
        ``tf_true``. With ``render=True`` also ``wave [B,N]``, ``mel_head [B,F,n_mels]``,
        ``f0_st [B,F]`` (for the F0 loss), ``f0_hz``, ``unit_y`` (what the decoder got),
        ``frame_mask``.

        ``f0_st`` is the spline over **true** points plus the residual: the residual must learn
        to be microprosody around the spline, not to fix deviations of refined prosody from the
        recording. The excitation (``f0_hz``) is built from the same true spline, not from the
        refined one the decoder saw: the waveform is compared to the recording, and harmonics
        must sit at its pitch. Otherwise a filter unable to shift harmonics would mask the
        mismatch with noise (more aperiodicity, a hoarse voice). So the vocoder always gets the
        recording's F0. Refined prosody remains only a decoder input.
        """
        speaker = batch["speaker"]
        n_batch = speaker.shape[0]
        h, stress_exp, probs, scores, mask = self.text(batch, hard=hard_stress)
        zero = h.new_zeros((), dtype=torch.float32)
        out: dict[str, Tensor] = {"probs": probs, "acc_scores": scores}
        if self.accentor is None:
            out["loss_accent"], out["accent_acc"] = zero, zero + 1.0
        else:
            out["loss_accent"], out["accent_acc"] = accent_loss(
                scores, batch["label"], batch["n_cand"]
            )

        # The controls head reads the encoder but does not train it: over hundreds of epochs six
        # noisy phrase scalars would make the encoder memorize phrases, not phonemes.
        predicted = self.controls.predict(h.detach(), mask).float()
        out["controls_pred"] = predicted
        out["loss_controls"] = zero
        if "controls" in batch:
            if self.controls.enabled:
                target = batch["controls"].float().clamp(-CONTROL_CLIP, CONTROL_CLIP)
                out["loss_controls"] = F.smooth_l1_loss(predicted, target)
            drop = None
            if self.training:
                drop = self.controls.sample_drop(n_batch, _draw_device(generator), generator)
                drop = host_to(drop, speaker.device)
            c = self.controls.embed(batch["controls"], speaker, drop=drop)
        else:
            c = self.controls.embed(predicted.detach(), speaker)

        g = self.planner.condition(h, stress_exp, batch, c)
        share_logits = self.planner.share_logits(h, g, batch)
        out["loss_plan"], out["loss_share"] = zero, zero
        if "unit_y" in batch:
            out["loss_plan"], logs = self.planner.loss(
                g,
                batch["unit_y"],
                batch["unit_mask"],
                batch["n_units"],
                generator=generator,
                spread_weight=self._spread_weight,
            )
            out.update(logs)
            out["loss_share"] = Planner.share_loss(share_logits, batch["share"], batch)
        if not render:
            return out

        micro = self.planner.micro(h, g, batch)
        y_dec, use_true, all_true = self._teacher_forced(g, batch, tf_prob, generator)
        dur, n_frames, n_tokens = batch["dur"], batch["n_frames"], batch["n_tokens"]
        total = self._frames_max(batch)
        weights = self.upsampler.weights(h, dur, n_tokens, total)
        frames, feats, frame_mask = self.upsampler(
            h, dur, n_tokens, total, pause=batch["tok_unit"] < 0, weights=weights
        )
        contours = self._contours(batch, y_dec, dur, micro, weights, total)
        h_f = self.decoder(frames, feats, self._prosody(contours), frame_mask, c)
        if self.mel_head is not None:
            out["mel_head"] = apply_mask(self.mel_head(h_f).float(), frame_mask)

        spline_true = contours.spline
        if not all_true:
            with torch.autocast(h.device.type, enabled=False):
                spline_true = f0_contour(batch["unit_y"].float(), dur, batch, total, self.stats)
        seeds = torch.randint(
            _SEED_RANGE, (n_batch,), generator=generator, device=_draw_device(generator)
        )
        seeds = host_to(seeds, h.device)
        f0_hz, pulse, noise = self._excite(contours, speaker, n_frames, seeds, spline_true)
        params = self.renderer.heads(h_f, frame_mask)
        out["wave"] = self.renderer.filter(params, pulse, noise, 0, total, n_frames=n_frames)

        out["f0_st"] = (spline_true + contours.residual) * frame_mask
        out["f0_hz"] = f0_hz
        out["unit_y"] = y_dec
        out["frame_mask"] = frame_mask
        out["tf_true"] = use_true.float().mean()
        return out

    # ----------------------------------------------------------------------------------------
    # phrase plan: synthesis and unpaired steps
    # ----------------------------------------------------------------------------------------

    @staticmethod
    def _frames_max(batch: dict[str, Tensor]) -> int:
        """Frame count of the longest phrase in a paired batch, without a GPU sync.

        ``collate`` pads ``f0`` (and ``wave``) to exactly ``max(n_frames)``, so the length comes
        from the shape, which the host knows. A batch without ``f0`` takes the max of ``n_frames``.
        """
        if "f0" in batch:
            return int(batch["f0"].shape[1])
        return int(batch["n_frames"].max())

    @staticmethod
    def _seeds(seed: int | Tensor, n_batch: int, device: torch.device) -> Tensor:
        """Phrase seeds ``long [B]``: a number gives phrase ``b`` ``seed + b``, a tensor is kept."""
        if isinstance(seed, Tensor):
            return seed.to(device=device, dtype=torch.long).reshape(-1).expand(n_batch)
        return seed + torch.arange(n_batch, device=device)

    def _sample_units(
        self,
        g: Tensor,
        n_units: Tensor,
        temperature: float | Tensor,
        steps: int | None,
        seeds: Tensor,
        generator: torch.Generator | None,
        noise: Tensor | None = None,
    ) -> Tensor:
        """Planner sample. Without an external generator each phrase has its own noise from its
        seed: the result does not depend on batch neighbors (inference noise is fixed per
        sentence). The noise comes from the on-device counter-based generator (``counter_noise``),
        the same as the ONNX runtime's, with no per-phrase loop and no sync.
        ``noise [B,U,7]`` is precomputed noise; ``temperature`` is a number or a ``[B]`` tensor.
        ``generator`` (training) draws noise from ``torch.Generator`` as before.
        """
        if noise is not None:
            return self.planner.sample(
                g, n_units, temperature=temperature, steps=steps, noise=noise
            )
        scalar = not isinstance(temperature, Tensor)
        if generator is not None or not self.planner.generative or (scalar and temperature <= 0):
            return self.planner.sample(
                g, n_units, temperature=temperature, steps=steps, generator=generator
            )
        noise = counter_noise(seeds, g.shape[1])
        return self.planner.sample(g, n_units, temperature=temperature, steps=steps, noise=noise)

    def _plan_tokens(
        self,
        batch: dict[str, Tensor],
        *,
        temperature: float | Tensor,
        speed: float | Tensor,
        controls: Tensor | None,
        control_shift: Tensor | None,
        seed: int | Tensor,
        hard: bool | Tensor,
        steps: int | None,
        generator: torch.Generator | None,
        noise: Tensor | None = None,
        prosody: Tensor | None = None,
        enhance: bool = False,
        rise: bool | None = None,
    ) -> TokenPlan:
        """First plan stage: everything at the phoneme and syllable rates, before the frame count.

        By default the extra passes of questions run only for the phrases that need them. With
        ``rise`` (``raise_questions``) given there is no host sync and shapes depend only on the
        input, so the stage can be captured in a CUDA graph. ``speed`` and ``temperature`` are
        numbers or ``[B]`` tensors; for a tensor the caller checks ``speed > 0``.
        """
        if isinstance(speed, Tensor):
            rate: float | Tensor = speed.to(device=batch["speaker"].device, dtype=torch.float32)
            rate = rate.reshape(-1, 1)
        else:
            if speed <= 0.0:
                raise ValueError("speed must be positive")
            rate = speed
        model = self.cfg.model
        speaker = batch["speaker"]
        seeds = self._seeds(seed, speaker.shape[0], speaker.device)
        h, stress_exp, probs, _, mask = self.guided_text(batch, hard=hard)
        values = self._control_values(
            self.controls.predict(h, mask).detach(), controls, control_shift
        )
        c = self.controls.embed(values, speaker)
        g = self.planner.condition(h, stress_exp, batch, c)
        n_units = batch["n_units"]
        y = self._sample_units(g, n_units, temperature, steps, seeds, generator, noise)
        if self.asks and generator is None:
            drawn = counter_noise(seeds, g.shape[1]) if noise is None else noise
            y = self.raise_questions(
                y, g, c, stress_exp, batch, drawn, temperature, steps, hard, rise
            )
        if prosody is not None:
            y = self.apply_prosody(y, prosody, batch["n_units"])
        share_logits = self.planner.share_logits(h, g, batch)
        with torch.autocast(h.device.type, enabled=False):
            dur_f = token_durations(
                y.float(), share_logits.float(), batch, self.stats, model.plan_unit
            )
            dur_f = dur_f * (self.dur_scale.float() / rate)
            dur = round_durations(dur_f, batch)
            if enhance:
                dur = pause_floor(dur, dur_f, batch, self.pause_floor_table)
        micro = self.planner.micro(h, g, batch)
        return TokenPlan(
            h=h, c=c, y=y, dur=dur, n_frames=dur.sum(dim=1), micro=micro, probs=probs,
            values=values, seeds=seeds,
        )  # fmt: skip

    def _plan_frames(
        self, batch: dict[str, Tensor], tokens: TokenPlan, total: int, *, enhance: bool = False
    ) -> Plan:
        """Second plan stage: frames ``[0, total)``; upsampler weights, contours, excitation.

        ``total`` is at least the longest phrase in the batch; larger is fine too (engine frame
        buckets): past each phrase end the contours hold its last frame, and the
        excitation and waveform are zeros, so its frames do not depend on ``total``.
        """
        speaker = batch["speaker"]
        weights = self.upsampler.weights(tokens.h, tokens.dur, batch["n_tokens"], total)
        contours = self._contours(batch, tokens.y, tokens.dur, tokens.micro, weights, total)
        if enhance:
            contours = self.enhance_contours(contours, speaker)
        f0_hz, pulse, noise = self._excite(
            contours, speaker, tokens.n_frames, tokens.seeds,
            smoothing=self.cfg.model.pitch_smoothing,
        )  # fmt: skip
        return Plan(
            h=tokens.h,
            c=tokens.c,
            dur=tokens.dur,
            n_tokens=batch["n_tokens"],
            n_frames=tokens.n_frames,
            pause=batch["tok_unit"] < 0,
            prosody=self._prosody(contours),
            pulse=pulse,
            noise=noise,
            f0_hz=f0_hz,
            unit_y=tokens.y,
            probs=tokens.probs,
            controls=tokens.values,
        )

    def _plan(
        self,
        batch: dict[str, Tensor],
        *,
        temperature: float | Tensor,
        speed: float | Tensor,
        controls: Tensor | None,
        control_shift: Tensor | None,
        seed: int | Tensor,
        hard: bool | Tensor,
        steps: int | None,
        generator: torch.Generator | None,
        noise: Tensor | None = None,
        prosody: Tensor | None = None,
        enhance: bool = False,
    ) -> Plan:
        tokens = self._plan_tokens(
            batch,
            temperature=temperature,
            speed=speed,
            controls=controls,
            control_shift=control_shift,
            seed=seed,
            hard=hard,
            steps=steps,
            generator=generator,
            noise=noise,
            prosody=prosody,
            enhance=enhance,
        )
        # the only sync in synthesis: the frame count sets the second stage's shapes
        total = max(int(tokens.n_frames.max()), 1)
        return self._plan_frames(batch, tokens, total, enhance=enhance)

    def set_pitch_smoothing(self, width: int) -> None:
        """Excitation F0 smoothing window ``ModelConfig.pitch_smoothing`` (0 = off).

        Synthesis only: weights and the decoder input are unchanged; the config validates it.
        """
        self.cfg = self.cfg.replace(model={"pitch_smoothing": int(width)})

    def set_text_passes(self, passes: int) -> None:
        """How many times the text part may read a phrase, ``ModelConfig.text_passes``. Synthesis
        only: weights are unchanged; the config validates it."""
        self.cfg = self.cfg.replace(model={"text_passes": int(passes)})

    @torch.no_grad()
    def plan(
        self,
        batch: dict[str, Tensor],
        *,
        temperature: float | Tensor = 0.0,
        speed: float | Tensor = 1.0,
        controls: Tensor | None = None,
        control_shift: Tensor | None = None,
        seed: int | Tensor = 0,
        soft_stress: bool = False,
        steps: int | None = None,
        noise: Tensor | None = None,
        prosody: Tensor | None = None,
        enhance: bool = False,
    ) -> Plan:
        """Text → phrase plan: stress, controls, unit vectors, durations, excitation.

        ``temperature`` is the planner noise scale (0 = deterministic; a ``[B]`` tensor sets one
        per phrase); ``speed`` (a number or ``[B]``) divides all
        durations, pauses included (on top of the ``dur_scale`` calibration);
        ``controls [B,n] | [n]`` are z-unit values replacing the predicted ones (``NaN`` keeps
        the prediction); ``control_shift`` is added to them; ``seed`` is a number (phrase ``b``
        gets ``seed + b``) or ``long [B]``: planner noise, excitation noise and jitter.
        ``soft_stress`` mixes hypotheses for unlabeled words instead of taking argmax. ``steps``
        is the number of Euler steps (default ``cfg.model.cfm_steps``). ``noise [B,U,7]`` is
        standard planner noise replacing the seeded one (without it the counter-based generator
        ``counter_noise`` draws it, the same as the ONNX runtime's, so synthesis matches it even
        at ``temperature > 0``). ``prosody [B,U,3]`` is per-word unit prosody (``apply_prosody``).
        ``enhance`` is inference hygiene: a soft F0 limit by speaker quantiles and minimum pauses at
        punctuation; off by default.
        """
        return self._plan(
            batch,
            temperature=temperature,
            speed=speed,
            controls=controls,
            control_shift=control_shift,
            seed=seed,
            hard=not soft_stress,
            steps=steps,
            generator=None,
            noise=noise,
            prosody=prosody,
            enhance=enhance,
        )

    def _render(self, plan: Plan, start: int, end: int) -> Tensor:
        total = plan.frames
        if not 0 <= start < end <= total:
            raise ValueError(f"chunk [{start}, {end}) is outside a phrase of {total} frames")
        margin = self.renderer.margin_frames
        # the filter needs parameters for frames [first, last), the decoder needs input [lo, hi)
        first, last = max(0, start - margin), min(total, end + margin)
        lo, hi = self.decoder.window(first, last, total)
        weights = self.upsampler.weights(plan.h, plan.dur, plan.n_tokens, total, start=lo, end=hi)
        frames, feats, frame_mask = self.upsampler(
            plan.h, plan.dur, plan.n_tokens, total, start=lo, end=hi, pause=plan.pause,
            weights=weights,
        )  # fmt: skip
        h_f = self.decoder.decode_range(
            frames, feats, plan.prosody[:, lo:hi], frame_mask, plan.c, first, last, offset=lo
        )
        params = self.renderer.heads(h_f, frame_mask[:, first - lo : last - lo])
        return self.renderer.filter(
            params, plan.pulse, plan.noise, start, end, n_frames=plan.n_frames
        )

    @torch.no_grad()
    def render(self, plan: Plan, start: int, end: int) -> Tensor:
        """Frames ``[start, end)`` → waveform ``[B, (end − start)·hop]``. Stateless: a chunk equals
        a slice of full synthesis up to rounding (tests use a 1e-4 tolerance), including with the
        windowed attention block: decoder margins account for its window."""
        return self._render(plan, start, end)

    @torch.no_grad()
    def stream(
        self,
        plan: Plan,
        chunk_frames: int,
        *,
        growth: float = 1.0,
        max_chunk: int | None = None,
    ) -> Iterator[Tensor]:
        """Waveform in chunks: the first is ``chunk_frames`` frames, each next ``growth`` times
        longer but at most ``max_chunk`` (``growth=1`` makes all equal, the last
        shorter). Rendering is stateless, so the joined result does not depend on boundaries."""
        from ..export.runtime import chunk_spans

        for start, end in chunk_spans(plan.frames, chunk_frames, growth, max_chunk):
            yield self._render(plan, start, end)

    @torch.no_grad()
    def synthesize(
        self,
        batch: dict[str, Tensor],
        *,
        temperature: float | Tensor = 0.0,
        speed: float | Tensor = 1.0,
        controls: Tensor | None = None,
        control_shift: Tensor | None = None,
        seed: int | Tensor = 0,
        soft_stress: bool = False,
        steps: int | None = None,
        noise: Tensor | None = None,
        prosody: Tensor | None = None,
        enhance: bool = False,
    ) -> dict[str, Tensor]:
        """Full synthesis: ``plan`` + ``render(plan, 0, F)``. Arguments are as for ``plan``.

        Returns ``wave [B,N]`` (zeros past the phrase end), ``n_samples [B]``, ``n_frames [B]``,
        ``dur [B,T]``, ``f0_hz [B,F]``, ``probs [B,W,K]``, ``unit_y [B,U,7]``, ``controls [B,n]``.
        """
        plan = self._plan(
            batch,
            temperature=temperature,
            speed=speed,
            controls=controls,
            control_shift=control_shift,
            seed=seed,
            hard=not soft_stress,
            steps=steps,
            generator=None,
            noise=noise,
            prosody=prosody,
            enhance=enhance,
        )
        return self._result(plan, self._render(plan, 0, plan.frames))

    def _result(self, plan: Plan, wave: Tensor) -> dict[str, Tensor]:
        return {
            "wave": wave,
            "n_samples": plan.n_frames * self.hop,
            "n_frames": plan.n_frames,
            "dur": plan.dur,
            "f0_hz": plan.f0_hz,
            "probs": plan.probs,
            "unit_y": plan.unit_y,
            "controls": plan.controls,
        }

    def unpaired(
        self,
        batch: dict[str, Tensor],
        *,
        temperature: float = 1.0,
        hard_stress: bool | Tensor = False,
        generator: torch.Generator | None = None,
    ) -> dict[str, Tensor]:
        """Unpaired step (``train.unpaired_frac``): a full planner sample with its own
        durations, only for the GAN and critics. There is no recording to compare with.

        Gradient flows from the waveform into the decoder, filter heads, encoder and upsampler
        (and into creak and jitter through the excitation); from ``unit_y`` (monotony critic)
        into the planner. Controls are predicted from text, as in synthesis. Result keys are as
        for ``synthesize``.
        """
        device = batch["speaker"].device
        seeds = torch.randint(
            _SEED_RANGE,
            (batch["speaker"].shape[0],),
            generator=generator,
            device=_draw_device(generator),
        )
        seeds = host_to(seeds, device)
        plan = self._plan(
            batch,
            temperature=temperature,
            speed=1.0,
            controls=None,
            control_shift=None,
            seed=seeds,
            hard=hard_stress,
            steps=None,
            generator=generator,
        )
        return self._result(plan, self._render(plan, 0, plan.frames))
