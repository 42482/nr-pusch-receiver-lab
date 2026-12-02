"""Small FM-style outer receiver. Logits use log(P(1)/P(0))."""

import torch
from torch import nn

from ..config import OuterModelConfig
from ..config.schema import require_legacy_layout


class OuterTransformer(nn.Module):
    def __init__(self, adapter, config: OuterModelConfig = OuterModelConfig()):
        super().__init__()
        require_legacy_layout(adapter.layout_version, "B1", "Multi-user B1 support is planned for M4.")
        self.config = config.validate()
        rg = adapter.resource_grid
        self.layout_id = adapter.layout_id
        embedding = []
        in_channels = 5 if config.noise_feature else 4
        for out_channels in config.embed_channels:
            embedding.extend((nn.Conv2d(in_channels, out_channels, config.kernel_size,
                                        padding=config.kernel_size // 2), nn.ReLU()))
            in_channels = out_channels
        self.embedding = nn.Sequential(*embedding)
        self.symbol_position = nn.Parameter(torch.randn(1, rg.num_ofdm_symbols, 1, config.d_model) * .02)
        self.frequency_position = nn.Parameter(torch.randn(1, 1, rg.fft_size, config.d_model) * .02)
        self.resource_embedding = nn.Embedding(4, config.d_model)
        self.register_buffer("types", adapter.type_grid[0, 0].long())
        self.register_buffer("data_indices", (adapter.data_re_indices[:, 0] * rg.fft_size +
                                             adapter.data_re_indices[:, 1]).long())
        layer = nn.TransformerEncoderLayer(config.d_model, config.num_heads, config.ffn_dim,
                                           dropout=config.dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(layer, config.num_layers, enable_nested_tensor=False)
        self.readout = nn.Linear(config.d_model, 2)
        # Created only when enabled, so configurations without it keep identical parameters and RNG use.
        self.chest = nn.Linear(config.d_model, 2) if config.chest_readout else None

    def forward(self, observation, h_hat, return_chest=False):
        """Mapper LLR [B,1,bits]; with return_chest also the channel readout on every RE (normalized by
        `scale`, the RMS of y that also normalizes the inputs) and that scale [B,1,1]."""
        if observation.layout_id != self.layout_id:
            raise ValueError("Outer receiver layout mismatch")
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
        x = self.embedding(features).permute(0, 2, 3, 1)
        x = x + self.symbol_position + self.frequency_position + self.resource_embedding(self.types)
        x = self.transformer(x.flatten(1, 2))
        llr = self.readout(x[:, self.data_indices]).reshape(len(y), 1, -1)
        if not return_chest:
            return llr
        if self.chest is None:
            raise ValueError("This outer receiver has no channel readout (chest_readout = false)")
        chest = self.chest(x).reshape(len(y), *y.shape[-2:], 2)
        return llr, torch.complex(chest[..., 0], chest[..., 1]), scale
