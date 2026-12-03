"""Explicit oracle-data entry for DA-CE followed by LMMSE and BP20."""

import torch

from ..builders import build_classical_receiver
from ..data.schema import ObservationBatch, ReceiverResult
from ..receivers.baseline import require_finite
from .da_ce import DataAidedChannelEstimator
from .receiver import SoftLMMSEReceiver


def rebuild_oracle_grid(adapter, tb_bits):
    """Reconstruct the privileged grid from label TBs at the caller."""
    if adapter.pusch_config.tb.mcs_index != 9:
        raise ValueError("C1 oracle-data requires MCS 9")
    tx_grid, _ = adapter.transmit(tb_bits.float())
    return tx_grid


class OracleDataReceiver(SoftLMMSEReceiver):
    def __init__(self, components):
        super().__init__(components)
        self.estimator = DataAidedChannelEstimator(self.adapter)
        robust = build_classical_receiver(components, "lmmse-robust", "lmmse")
        self.initial_estimator = robust.channel_estimator

    def __call__(self, observation):
        raise ValueError("Oracle data requires infer_oracle_data(observation, tx_grid)")

    @torch.inference_mode()
    def infer_oracle_data(self, observation: ObservationBatch, tx_grid: torch.Tensor) -> ReceiverResult:
        y = observation.y
        shape = (len(y), *self.adapter.type_grid.shape)
        if tx_grid.shape != shape or tx_grid.dtype != torch.complex64 or tx_grid.device != y.device:
            raise ValueError(f"Expected complex64 TX grid with shape {shape} on the observation device")
        require_finite("oracle TX grid", tx_grid)
        no = self._noise(observation)
        h_prev, err_prev = self.initial_estimator(y, no)
        x = tx_grid[:, :, 0]
        h, err, diagnostics = self.estimator(observation, x, torch.zeros_like(x.real), h_prev, err_prev)
        return self._decode_linear(y, no, h, err, diagnostics)
