"""QPSK moments from scrambled Mapper LLRs."""

import math

import torch


def data_grid_indices(adapter):
    """Flat data positions in the adapter's per-UE, symbol-major order."""
    if adapter.layout_version != 2:
        raise ValueError("Soft iteration requires the layout-v2 PUSCH grid")
    if adapter.pusch_config.tb.mcs_index != 9:
        raise ValueError("C1 soft iteration requires MCS 9")
    coordinates = adapter.data_re_indices
    return coordinates[..., 0] * adapter.resource_grid.fft_size + coordinates[..., 1]


def mapper_llr_to_symbols(mapper_llr, adapter):
    """Return symbol means and variances on [B,U,14,48], with pilot positions zeroed."""
    indices = data_grid_indices(adapter).to(mapper_llr.device)
    if (mapper_llr.ndim != 3 or mapper_llr.shape[1:] != (adapter.num_tx, 2 * indices.shape[-1])
            or not mapper_llr.is_floating_point()):
        raise ValueError("Expected real QPSK Mapper LLR [B,U,1248]")

    components = torch.tanh(mapper_llr.unflatten(-1, (-1, 2)) / 2) * (-1 / math.sqrt(2))
    symbols = torch.complex(components[..., 0], components[..., 1])
    variance = (1 - components.square().sum(dim=-1)).clamp_min(0)
    shape = (adapter.resource_grid.num_ofdm_symbols, adapter.resource_grid.fft_size)
    grid_size = math.prod(shape)
    indices = indices.expand(len(mapper_llr), -1, -1)
    mean_grid = symbols.new_zeros(*symbols.shape[:-1], grid_size).scatter(-1, indices, symbols)
    var_grid = variance.new_zeros(*variance.shape[:-1], grid_size).scatter(-1, indices, variance)
    return mean_grid.unflatten(-1, shape), var_grid.unflatten(-1, shape)
