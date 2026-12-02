"""Replay verified native NRX logits through the common PyTorch TB decoder."""

import numpy as np
import torch
from fm_receiver.config.schema import require_legacy_layout
from fm_receiver.data.schema import ReceiverResult


class NrxReplayReceiver:
    def __init__(self, components, frame_ids, y, llr, layout_id):
        require_legacy_layout(getattr(components.adapter, "layout_version", 1), "NRX replay",
                              "Multi-user NRX support is planned for M5.")
        self.components, self.layout_id = components, layout_id
        self.ids = np.asarray(frame_ids)
        self.y, self.llr = np.asarray(y), np.asarray(llr)
        if layout_id != components.adapter.layout_id or not np.isfinite(self.llr).all():
            raise ValueError("Invalid NRX predictions/layout")
        coded_bits = int(components.adapter.encoder.n)
        if self.ids.ndim != 1 or not (np.diff(self.ids) > 0).all() or self.llr.shape != (len(self.ids), 1, coded_bits):
            raise ValueError("NRX predictions require ordered unique frame IDs")

    def __call__(self, observation):
        ids = observation.frame_ids.cpu().numpy()
        index = np.searchsorted(self.ids, ids)
        if observation.layout_id != self.layout_id or (index >= len(self.ids)).any():
            raise ValueError("Unknown NRX observation")
        if not np.array_equal(self.ids[index], ids) or not np.array_equal(
                observation.y.detach().cpu().numpy(), self.y[index]):
            raise ValueError("NRX logits belong to different observations")
        llr = torch.from_numpy(self.llr[index]).to(observation.y.device)
        bits, crc = self.components.receiver.decoder(llr)
        return ReceiverResult(bits, crc, llr)
