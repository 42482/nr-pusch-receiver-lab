"""Small FM-style outer receiver. Logits use log(P(1)/P(0))."""

import torch
from torch import nn

from ..config import OuterModelConfig
from ..config.schema import require_b1_layout
from ..decoders.tb import bp20_contract
from ..turbo.soft_bp import LLR_MAX


def feedback_contract(config):
    if config is None or not config.feedback_rounds:
        return None
    return {"rounds": config.feedback_rounds,
            "encoding": "unit-energy QPSK APP moments, UE-major Re(mu), Im(mu), 1-|mu|^2",
            "first_round_data": [0, 0, 1], "all_rounds_nondata": [0, 0, 0],
            "bce_weights": [1 / config.feedback_rounds] * config.feedback_rounds,
            "bp": {**bp20_contract(), "output": "C1 unclipped Mapper APP", "llr_max": LLR_MAX,
                   "cold_start": True, "detached": True}}


class OuterTransformer(nn.Module):
    def __init__(self, adapter, config: OuterModelConfig = OuterModelConfig()):
        super().__init__()
        self.config = config.validate()
        rg = adapter.resource_grid
        self.layout_id = adapter.layout_id
        self.multi_user = adapter.layout_version == 2
        self.num_tx = adapter.num_tx
        self.qm = adapter.qm if self.multi_user else 2
        if config.feedback_rounds and (not self.multi_user or adapter.pusch_config.tb.mcs_index != 9):
            raise ValueError("B1-turbo requires layout_version=2 and MCS 9")
        embedding = []
        in_channels = 5 if config.noise_feature else 4
        if self.multi_user:
            require_b1_layout(adapter.layout_version, self.num_tx, adapter.num_rx_ant)
            if config.chest_readout:
                raise ValueError("chest_readout is unsupported for B1 layout_version=2")
            in_channels = 2 * adapter.num_rx_ant * (1 + self.num_tx) + self.num_tx + int(config.noise_feature)
            if config.feedback_rounds:
                in_channels += 3 * self.num_tx
        for out_channels in config.embed_channels:
            embedding.extend((nn.Conv2d(in_channels, out_channels, config.kernel_size,
                                        padding=config.kernel_size // 2), nn.ReLU()))
            in_channels = out_channels
        self.embedding = nn.Sequential(*embedding)
        self.symbol_position = nn.Parameter(torch.randn(1, rg.num_ofdm_symbols, 1, config.d_model) * .02)
        self.frequency_position = nn.Parameter(torch.randn(1, 1, rg.fft_size, config.d_model) * .02)
        self.resource_embedding = nn.Embedding(4, config.d_model)
        # Rebuild the v2 layout buffers from the verified adapter when loading weights.
        self.register_buffer("types", adapter.type_grid[0, 0].long(), persistent=not self.multi_user)
        indices = adapter.data_re_indices
        self.register_buffer("data_indices", (indices[..., 0] * rg.fft_size + indices[..., 1]).long(),
                             persistent=not self.multi_user)
        if self.multi_user:
            pilot_res = adapter.type_grid[:, 0] == 1
            pilots = rg.pilot_pattern.pilots[:, 0].detach().cpu()
            pilot_mask = torch.zeros_like(pilot_res).masked_scatter_(pilot_res, pilots.ne(0))
            self.register_buffer("pilot_mask", pilot_mask, persistent=False)
        layer = nn.TransformerEncoderLayer(config.d_model, config.num_heads, config.ffn_dim,
                                           dropout=config.dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, config.num_layers, enable_nested_tensor=False)
        self.readout = nn.Linear(config.d_model, self.qm * self.num_tx)
        # Created only when enabled, so configurations without it keep identical parameters and RNG use.
        self.chest = nn.Linear(config.d_model, 2) if config.chest_readout else None

    def forward(self, observation, h_hat, return_chest=False, *, feedback=None):
        """Mapper LLR [B,U,bits]. For v1, return_chest also returns the normalized channel and RMS scale."""
        if observation.layout_id != self.layout_id:
            raise ValueError("Outer receiver layout mismatch")
        if (feedback is not None) != bool(self.config.feedback_rounds):
            raise ValueError("Outer feedback tensor must match the model's feedback configuration")
        if self.multi_user:
            if return_chest:
                raise ValueError("chest_readout is unsupported for B1 layout_version=2")
            return self._forward_v2(observation, h_hat, feedback)
        y, h = observation.y[:, 0, 0], h_hat[:, 0, 0, 0, 0]
        scale2 = y.abs().square().mean((-2, -1), keepdim=True).clamp_min(1e-8)
        scale = scale2.sqrt()
        y, h = y / scale, h / scale
        features = [y.real, y.imag, h.real, h.imag]
        if self.config.noise_feature:
            no = observation.no.reshape(-1, 1, 1)
            if no.numel() == 1:
                no = no.expand(len(y), 1, 1)
            noise = (no / scale2).clamp_min(1e-8).log10().expand_as(y.real)
            features.append(noise)
        features = torch.stack(features, dim=1)
        x = self._encode(features)
        llr = self.readout(x[:, self.data_indices]).reshape(len(y), 1, -1)
        if not return_chest:
            return llr
        if self.chest is None:
            raise ValueError("This outer receiver has no channel readout (chest_readout = false)")
        chest = self.chest(x).reshape(len(y), *y.shape[-2:], 2)
        return llr, torch.complex(chest[..., 0], chest[..., 1]), scale

    def _encode(self, features):
        x = self.embedding(features).permute(0, 2, 3, 1)
        x = x + self.symbol_position + self.frequency_position + self.resource_embedding(self.types)
        return self.transformer(x.flatten(1, 2))

    def _forward_v2(self, observation, h_hat, feedback=None):
        y = observation.y[:, 0]
        # Flatten [R,U] with antenna as the outer axis before interleaving real and imaginary parts.
        h = h_hat[:, 0, :, :, 0].flatten(1, 2)
        batch, _, symbols, carriers = y.shape
        scale2 = y.abs().square().mean((1, 2, 3), keepdim=True).clamp_min(torch.finfo(y.real.dtype).tiny)
        scale = scale2.sqrt()
        y, h = y / scale, h / scale
        features = [torch.stack((iq.real, iq.imag), dim=2).flatten(1, 2) for iq in (y, h)]
        features.append(self.pilot_mask.expand(batch, -1, -1, -1).to(y.real.dtype))
        if self.config.noise_feature:
            noise = (observation.no.reshape(-1, 1, 1, 1) / scale2).log10()
            features.append(noise.expand(batch, 1, symbols, carriers))
        if feedback is not None:
            if feedback.shape != (batch, self.num_tx, 3, symbols, carriers):
                raise ValueError("Expected feedback [B,U,3,14,48]")
            features.append(feedback.flatten(1, 2))
        x = self._encode(torch.cat(features, dim=1))
        # Each RE's output channels are [UE, bit]. Gather the layout's RE order independently for each UE.
        logits = self.readout(x).reshape(batch, symbols, carriers, self.num_tx, self.qm).permute(0, 3, 1, 2, 4)
        indices = self.data_indices[None, :, :, None].expand(batch, -1, -1, self.qm)
        return logits.flatten(2, 3).gather(2, indices).flatten(2)
