"""Contracts for the table-1 PUSCH allocations shared by both PHY runtimes."""

from dataclasses import asdict, dataclass
import hashlib
import json

import numpy as np


@dataclass(frozen=True)
class PuschMcs:
    qm: int
    tb_size: int
    rate_numerator: int
    base_graph: str
    lifting: int

    @property
    def codec(self):
        return {
            "tb_crc": "CRC16", "tb_crc_length": 16, "cb_crc_length": 0,
            "cb_size": self.tb_size + 16, "tb_padding": 0,
            "cw_lengths": [624 * self.qm], "scrambler_enabled": True,
        }

    @property
    def layout(self):
        coded_bits = 624 * self.qm
        rows, columns = (22, 68) if self.base_graph == "bg1" else (10, 52)
        return {
            "num_ofdm_symbols": 14, "fft_size": 48, "num_data_re": 624,
            "num_bits_per_symbol": self.qm, "tb_size": self.tb_size, "num_coded_bits": coded_bits,
            "target_coderate": self.rate_numerator / 1024,
            "effective_information_coderate": self.tb_size / coded_bits,
            "num_code_blocks": 1, "ldpc_base_graph": self.base_graph, "scrambler_enabled": True,
            "ldpc": {"k": self.tb_size + 16, "n": coded_bits, "k_ldpc": rows * self.lifting,
                     "n_ldpc": columns * self.lifting, "z": self.lifting},
        }


V2_MCS = {
    9: PuschMcs(2, 848, 679, "bg1", 40),
    16: PuschMcs(4, 1608, 658, "bg2", 176),
    22: PuschMcs(6, 2472, 666, "bg2", 256),
}


def mapper_order(qm):
    lanes = ",".join(f"{axis}{pair}" for pair in range(qm // 2) for axis in "IQ")
    return f"symbol-major, subcarrier-minor, zero-based; {qm} bits per RE [{lanes}]"


def v2_layout_id(system, ue_table, cp_samples, grid):
    mcs = V2_MCS[system.mcs_index]
    identity = {
        "layout_version": system.layout_version, "num_tx": system.num_tx, "num_rx_ant": system.num_rx_ant,
        "num_tx_ant": system.num_tx_ant, "num_layers": system.num_layers,
        "ue_table": [asdict(ue) for ue in ue_table],
        "grid": {"fft_size": 48, "num_ofdm_symbols": 14,
                 "subcarrier_spacing_hz": system.subcarrier_spacing_khz * 1000,
                 "cyclic_prefix_samples": cp_samples, "slot_number": system.slot_number,
                 "frame_number": system.frame_number, "n_cell_id": system.n_cell_id,
                 "mcs_table": system.mcs_table, "mcs_index": system.mcs_index,
                 "tb_size": mcs.tb_size, "coded_bits": 624 * mcs.qm},
    }
    if system.mcs_index != 9:
        identity.update(num_bits_per_symbol=mcs.qm, codec=mcs.codec,
                        ldpc_base_graph=mcs.base_graph, ldpc_lifting=mcs.lifting)
    # Historical order: compact sorted JSON, then C-order little-endian arrays.
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    for name, dtype in (("type_grid", "<i4"), ("pilots", "<c8"), ("data_re_indices", "<i8")):
        digest.update(np.asarray(grid[name], dtype=dtype).tobytes(order="C"))
    return digest.hexdigest()[:16]


def encoder_codec(encoder):
    """Read the codec fields exposed by both pinned Sionna versions."""
    return {
        "tb_crc": encoder.tb_crc_encoder.crc_degree,
        "tb_crc_length": int(encoder.tb_crc_encoder.crc_length),
        "cb_crc_length": 0 if encoder.cb_crc_encoder is None else int(encoder.cb_crc_encoder.crc_length),
        "cb_size": int(encoder.ldpc_encoder.k), "tb_padding": int(encoder.k_padding),
        "cw_lengths": [int(n) for n in encoder.cw_lengths], "scrambler_enabled": encoder.scrambler is not None,
    }


def validate_v2_codec(pc, encoder, mcs_index):
    expected = V2_MCS[mcs_index]
    ldpc = encoder.ldpc_encoder
    codec = encoder_codec(encoder)
    if ((pc.tb.mcs_table, pc.tb.mcs_index, int(pc.tb.num_bits_per_symbol), int(encoder.k), int(encoder.n),
         int(encoder.tb_size), int(encoder.num_cbs), float(pc.tb.target_coderate), ldpc._bg)
            != (1, mcs_index, expected.qm, expected.tb_size, 624 * expected.qm,
                expected.tb_size, 1, expected.rate_numerator / 1024, expected.base_graph)
            or {key: int(getattr(ldpc, key)) for key in ("k", "n", "k_ldpc", "n_ldpc", "z")}
            != expected.layout["ldpc"] or codec != expected.codec):
        raise ValueError(f"Sionna codec differs from the table-1 MCS {mcs_index} PUSCH contract")
    return codec
