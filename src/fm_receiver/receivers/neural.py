"""Shared neural receiver forward and supervised loss."""

import torch
from torch import nn
from torch.nn import functional as F

from ..data.schema import ObservationBatch, ReceiverResult
from ..sionna_adapter import soft_detect
from .baseline import require_finite


class NeuralReceiverNetwork(nn.Module):
    def __init__(self, components, outer=None, codec=None, inner=None, *, front="outer"):
        super().__init__()
        self.outer = outer
        self.inner = inner
        if front not in ("outer", "soft_detection"):
            raise ValueError(f"Unknown neural receiver front end: {front!r}")
        self.front = front
        # The link owns its PHY modules and codec. Keep them out of the trainable module tree.
        object.__setattr__(self, "components", components)
        object.__setattr__(self, "codec", codec)

    def front_llr(self, observation):
        """Return mapper LLR, channel estimate and estimation error variance."""
        with torch.no_grad():
            if self.front == "soft_detection":
                return soft_detect(self.components, observation)
            h, err = self.components.receiver.channel_estimator(observation.y, observation.no)
        return self.outer(observation, h), h, err

    def inner_output(self, code_llr):
        """Return corrected code LLR and error logits for a neural decoder."""
        return self.inner(code_llr, self.codec)

    def _decode(self, llr, decoded):
        if self.inner is None:
            return self.components.receiver.decoder(llr)
        return self.codec.to_tb(decoded)

    def loss(self, batch, decode=False):
        llr, _, _ = self.front_llr(batch.observation)
        bit_loss = F.binary_cross_entropy_with_logits(llr, batch.labels.mapper_bits)
        loss = bit_loss if self.outer is not None else llr.new_zeros(())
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
        mapper_errors = int(((llr > 0) != batch.labels.mapper_bits.bool()).sum())
        return loss, bit_loss, mapper_errors, output

    def forward(self, observation: ObservationBatch) -> ReceiverResult:
        if observation.layout_id != self.components.adapter.layout_id:
            raise ValueError("Neural receiver layout mismatch")
        require_finite("Y", observation.y)
        require_finite("noise", observation.no)
        if not bool((observation.no > 0).all()):
            raise ValueError("Noise variance must be positive")
        llr, h, err = self.front_llr(observation)
        require_finite("neural LLR", llr)
        decoded = None
        if self.inner is not None:
            decoded, _ = self.inner_output(self.codec.to_code_llr(llr))
        bits, crc = self._decode(llr, decoded)
        return ReceiverResult(bits, crc, llr, h, err)


class NeuralReceiver:
    def __init__(self, network, checkpoint_provenance=None):
        self.network = network
        self.checkpoint_provenance = checkpoint_provenance

    def __call__(self, observation: ObservationBatch) -> ReceiverResult:
        return self.network(observation)
