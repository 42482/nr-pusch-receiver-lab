"""Shared neural receiver forward and supervised loss."""

import torch
from torch import nn
from torch.nn import functional as F

from ..config.schema import require_legacy_layout
from ..data.schema import ObservationBatch, ReceiverResult
from ..sionna_adapter import soft_detect
from ..turbo.receiver import SoftReceiverResult
from ..turbo.soft_bp import LLR_MAX, SoftBPDecoder
from ..turbo.symbols import mapper_llr_to_symbols
from .baseline import require_finite, validate_output


class NeuralReceiverNetwork(nn.Module):
    def __init__(self, components, outer=None, codec=None, inner=None, *, front="outer", md=None):
        super().__init__()
        if inner is not None:
            require_legacy_layout(components.adapter.layout_version, "B2/G-ECCT",
                                  "G-ECCT supports the 1T1R v1 layout only.")
        self.outer = outer
        self.inner = inner
        self.md = md
        if front not in ("outer", "soft_detection", "md") or (front == "md") != (md is not None):
            raise ValueError(f"Unknown neural receiver front end: {front!r}")
        self.front = front
        # The link owns its PHY modules and codec. Keep them out of the trainable module tree.
        object.__setattr__(self, "components", components)
        object.__setattr__(self, "codec", codec)
        # Set by the trainer for the outer/joint stages; 0 keeps the original Mapper-BCE objective.
        self.chest_loss_weight = 0.0
        self.last_chest_mse = None
        self.feedback_rounds = outer.config.feedback_rounds if outer is not None else 0
        # This decoder is fixed PHY state on the encoder device, outside the trainable module tree.
        if self.feedback_rounds:
            object.__setattr__(self, "feedback_bp", SoftBPDecoder(components.adapter))

    @torch.no_grad()
    def _pilot_ls(self, observation):
        no = observation.no
        if self.components.adapter.layout_version == 2 and no.ndim:
            no = no.reshape(len(observation.y), 1, 1)
        return self.components.receiver.channel_estimator(observation.y, no)

    def _outer_channel_estimate(self, observation):
        if self.outer.config.input_features == "ls":
            return self._pilot_ls(observation)
        return None, None

    def front_llr(self, observation):
        """Return mapper LLR, channel estimate and estimation error variance."""
        if self.md is not None:
            return self.md(observation)
        if self.front == "soft_detection":
            with torch.no_grad():
                return soft_detect(self.components, observation)
        if self.feedback_rounds:
            raise ValueError("Use turbo_rounds for a feedback-enabled network")
        h, err = self._outer_channel_estimate(observation)
        return self.outer(observation, h), h, err

    @torch.no_grad()
    def feedback_features(self, mapper_app):
        mean, variance = mapper_llr_to_symbols(mapper_app.detach(), self.components.adapter)
        return torch.stack((mean.real, mean.imag, variance), dim=2)

    def turbo_rounds(self, observation, *, decode=False, neutral_feedback=False, nonfinite_error=FloatingPointError):
        """Yield a round at a time so training can free its activations before the next forward."""
        if not self.feedback_rounds:
            raise ValueError("turbo_rounds requires a feedback-enabled network")
        self._check_observation(observation)
        h, err = self._outer_channel_estimate(observation)
        adapter = self.components.adapter
        neutral = self.feedback_features(observation.y.real.new_zeros(
            len(observation.y), adapter.num_tx, adapter.encoder.n))
        feedback = neutral
        for index in range(self.feedback_rounds):
            llr = self.outer(observation, h, feedback=feedback)
            result = None
            if decode:
                require_finite("neural LLR", llr, error=nonfinite_error)
                bits, crc, app = self.feedback_bp.decode_round(llr)
                require_finite("neural APP", app, error=nonfinite_error)
                validate_output(bits, crc, llr, len(observation.y), adapter.num_tx,
                                adapter.encoder.k, adapter.encoder.n)
                diagnostics = {
                    "input_saturation_rate": (llr.abs() >= LLR_MAX).float().mean(dim=-1),
                    "app_saturation_rate": (app.abs() >= LLR_MAX).float().mean(dim=-1),
                    "feedback_finite": feedback.isfinite().flatten(2).all(dim=-1),
                    "feedback_mean_power": feedback[:, :, :2].square().sum(dim=2).mean(dim=(-2, -1)),
                }
                result = SoftReceiverResult(bits, crc, llr, h, err, app=app, diagnostics=diagnostics)
            yield llr, result
            if index + 1 < self.feedback_rounds and not neutral_feedback:
                app = result.app if decode else self.feedback_bp.decode_app(llr.detach())
                feedback = self.feedback_features(app)

    def inner_output(self, code_llr):
        """Return corrected code LLR and error logits for a neural decoder."""
        return self.inner(code_llr, self.codec)

    def _decode(self, llr, decoded):
        if self.inner is None:
            return self.components.receiver.decoder(llr)
        return self.codec.to_tb(decoded)

    def chest_mse(self, batch):
        """Mapper LLR and mean |h_readout - h_true/scale|^2 over all REs (AWGN: the true channel is 1)."""
        observation = batch.observation
        with torch.no_grad():
            h, _ = self.components.receiver.channel_estimator(observation.y, observation.no)
        llr, chest, scale = self.outer(observation, h, return_chest=True)
        if batch.h_true is None:
            target = torch.ones_like(chest)
        else:
            if batch.h_true.shape[1:5] != (1, 1, 1, 1):
                raise ValueError("Channel supervision supports one receive antenna and one stream")
            target = batch.h_true[:, 0, 0, 0, 0].to(chest.dtype)
        return llr, (chest - target / scale).abs().square().mean()

    def loss(self, batch, decode=False, *, track_ues=False, front_output=None, llr_scale=1.):
        chest_mse = None
        if self.chest_loss_weight > 0:
            llr, chest_mse = self.chest_mse(batch)
            self.last_chest_mse = float(chest_mse.detach())
        else:
            llr, _, _ = self.front_llr(batch.observation) if front_output is None else front_output
        logits = llr if llr_scale == 1. else llr * llr_scale
        bit_loss = F.binary_cross_entropy_with_logits(logits, batch.labels.mapper_bits)
        loss = bit_loss if self.outer is not None or self.md is not None else llr.new_zeros(())
        if chest_mse is not None and self.training:
            # Training objective only; validation keeps loss = BCE and reports the MSE separately.
            loss = loss + self.chest_loss_weight * chest_mse
        decoded = None
        if self.inner is not None:
            codec = self.codec
            code_llr = codec.to_code_llr(llr)
            target_code = codec.code_labels(batch.labels.tb_bits)
            target_error = ((code_llr > 0).float() != target_code).float()
            decoded, error_logits = self.inner_output(code_llr)
            error_loss = F.binary_cross_entropy_with_logits(
                error_logits[:, ~codec.known_zero], target_error[:, ~codec.known_zero])
            loss = loss + error_loss
        output = self._decode(llr, decoded) if decode else None
        errors = (llr > 0) != batch.labels.mapper_bits.bool()
        mapper_errors = errors.sum(dim=(0, 2)) if track_ues else int(errors.sum())
        return loss, bit_loss, mapper_errors, output

    def _check_observation(self, observation):
        if observation.layout_id != self.components.adapter.layout_id:
            raise ValueError("Neural receiver layout mismatch")
        require_finite("Y", observation.y)
        require_finite("noise", observation.no)
        if not bool((observation.no > 0).all()):
            raise ValueError("Noise variance must be positive")

    def forward(self, observation: ObservationBatch) -> ReceiverResult | tuple[SoftReceiverResult, ...]:
        if self.feedback_rounds:
            return tuple(result for _, result in self.turbo_rounds(observation, decode=True))
        adapter = self.components.adapter
        self._check_observation(observation)
        llr, h, err = self.front_llr(observation)
        if self.md is not None:
            require_finite("MD h_hat", h)
            require_finite("MD err_var", err)
        require_finite("neural LLR", llr)
        decoded = None
        if self.inner is not None:
            decoded, _ = self.inner_output(self.codec.to_code_llr(llr))
        bits, crc = self._decode(llr, decoded)
        if adapter.layout_version == 2:
            validate_output(bits, crc, llr, len(observation.y), adapter.num_tx, adapter.encoder.k, adapter.encoder.n)
        return ReceiverResult(bits, crc, llr, h, err)


class NeuralReceiver:
    def __init__(self, network, checkpoint_provenance=None):
        self.network = network
        self.checkpoint_provenance = checkpoint_provenance

    def __call__(self, observation: ObservationBatch) -> ReceiverResult | tuple[SoftReceiverResult, ...]:
        return self.network(observation)
