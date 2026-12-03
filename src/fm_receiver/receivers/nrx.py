"""Replay verified native NRX logits through the common PyTorch TB decoder."""

import json

import numpy as np
import torch
from fm_receiver.config.schema import require_nrx_layout
from fm_receiver.data.schema import ReceiverResult
from fm_receiver.data.shards import MU_LAYOUT_FIELDS


class NrxReplayReceiver:
    def __init__(self, components, frame_ids, y, llr, layout_id, *, layout=None, no=None):
        adapter = components.adapter
        version = getattr(adapter, "layout_version", 1)
        users, antennas = getattr(adapter, "num_tx", 1), getattr(adapter, "num_rx_ant", 1)
        require_nrx_layout(version, users, antennas)
        self.components, self.layout_id = components, layout_id
        self.ids = np.asarray(frame_ids)
        self.y, self.llr = np.asarray(y), np.asarray(llr)
        self.no = None
        if version == 2:
            expected = adapter.metadata()
            expected["ue_table"] = json.loads(json.dumps(expected["ue_table"]))
            keys = MU_LAYOUT_FIELDS
            if "codec" in expected:
                keys += ("mcs_table", "mcs_index", "num_bits_per_symbol", "tb_size", "num_coded_bits", "codec", "ldpc")
            if layout is None or any(layout.get(key) != expected[key] for key in keys):
                raise ValueError("NRX prediction layout or ordered UE table differs")
            self.no = np.asarray(no)
            if self.no.shape != self.ids.shape:
                raise ValueError("NRX-MU replay requires per-frame noise")
        if layout_id != adapter.layout_id or not np.isfinite(self.llr).all():
            raise ValueError("Invalid NRX predictions/layout")
        coded_bits = int(adapter.encoder.n)
        if self.ids.ndim != 1 or not (np.diff(self.ids) > 0).all() or self.llr.shape != (
                len(self.ids), users, coded_bits):
            raise ValueError("NRX predictions require ordered unique frame IDs")

    def __call__(self, observation):
        ids = observation.frame_ids.cpu().numpy()
        index = np.searchsorted(self.ids, ids)
        if observation.layout_id != self.layout_id or (index >= len(self.ids)).any():
            raise ValueError("Unknown NRX observation")
        if not np.array_equal(self.ids[index], ids) or not np.array_equal(
                observation.y.detach().cpu().numpy(), self.y[index]):
            raise ValueError("NRX logits belong to different observations")
        if self.no is not None and not np.array_equal(
                observation.no.detach().cpu().numpy().reshape(-1), self.no[index]):
            raise ValueError("NRX logits belong to different observations")
        llr = torch.from_numpy(self.llr[index]).to(observation.y.device)
        bits, crc = self.components.receiver.decoder(llr)
        return ReceiverResult(bits, crc, llr)
