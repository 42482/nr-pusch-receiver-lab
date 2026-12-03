"""Explicit oracle-data entry for DA-CE followed by LMMSE and BP20."""

import torch
from sionna.phy.ofdm import LinearDetector

from ..builders import build_classical_receiver
from ..data.schema import ObservationBatch, ReceiverResult
from ..receivers.baseline import require_finite
from .da_ce import DataAidedChannelEstimator


def rebuild_oracle_grid(adapter, tb_bits):
    """Reconstruct the privileged grid from label TBs at the caller."""
    tx_grid, _ = adapter.transmit(tb_bits)
    return tx_grid


class OracleDataReceiver:
    def __init__(self, components):
        self.adapter = adapter = components.adapter
        self.estimator = DataAidedChannelEstimator(adapter)
        robust = build_classical_receiver(components, "lmmse-robust", "lmmse")
        self.initial_estimator = robust.channel_estimator
        self.decoder = robust.decoder
        tx = adapter.transmitter
        self.detector = LinearDetector("lmmse", "bit", "maxlog", adapter.resource_grid, components.stream_management,
                                       "qam", 2, precision=tx.precision, device=tx.device)

    def __call__(self, observation):
        raise ValueError("Oracle data requires infer_oracle_data(observation, tx_grid)")

    @torch.inference_mode()
    def infer_oracle_data(self, observation: ObservationBatch, tx_grid: torch.Tensor) -> ReceiverResult:
        y, no = observation.y, observation.no
        batch = len(y)
        shape = (batch, *self.adapter.type_grid.shape)
        if tx_grid.shape != shape or tx_grid.dtype != torch.complex64 or tx_grid.device != y.device:
            raise ValueError(f"Expected complex64 TX grid with shape {shape} on the observation device")
        require_finite("oracle TX grid", tx_grid)
        if observation.layout_id != self.adapter.layout_id:
            raise ValueError("Observation and receiver resource layouts differ")
        if no.shape not in ((), (batch,), (batch, 1), (batch, 1, 1)):
            raise ValueError("Expected scalar or per-frame receiver noise variance")
        if no.ndim:
            no = no.reshape(batch, 1, 1)
        previous = self.initial_estimator(y, no) if self.adapter.num_tx > 1 else (None, None)
        x = tx_grid[:, :, 0]
        h, err, diagnostics = self.estimator(observation, x, torch.zeros_like(x.real), *previous)
        if bool((diagnostics["nonfinite"] | diagnostics["factorization_failed"]).any()):
            raise FloatingPointError("Oracle-data channel estimation failed")
        llr = self.detector(y, h, err, no).squeeze(2)
        require_finite("oracle-data LLR", llr)
        tb_hat, crc_ok = self.decoder(llr)
        return ReceiverResult(tb_hat, crc_ok, llr, h, err)
