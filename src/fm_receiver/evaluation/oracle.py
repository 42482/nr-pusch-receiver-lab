"""Check dataset integrity and optionally decode labels with the common BP decoder."""

from pathlib import Path

import numpy as np
import torch

from .metrics import ErrorCounts, ue_labels
from ..builders import build_pusch
from ..config.loader import link_from_dataset
from ..data import shards
from ..data.schema import ReceiverResult
from ..decoders.tb import decode_mapper_oracle
from ..paths import output_path, require_empty_output
from ..runtime import resolve_device, seed_all


def _check_layout(directory, manifest, adapter):
    expected = adapter.metadata()
    fields = ("layout_id", "num_ofdm_symbols", "fft_size", "num_bits_per_symbol", "tb_size",
              "num_coded_bits", "num_data_re")
    if "codec" in expected:
        fields += ("mcs_table", "mcs_index", "codec", "ldpc", "ldpc_base_graph", "data_re_order")
    if manifest["layout_id"] != adapter.layout_id or any(
            manifest["layout"].get(key) != expected[key] for key in fields):
        raise ValueError("Dataset layout metadata differs from the configured PUSCH layout")
    path = shards.verify_file(directory, manifest["layout_file"], manifest["layout_sha256"])
    grid = shards.load_npz(path)
    arrays = {"type_grid": adapter.type_grid, "pilots": adapter.resource_grid.pilot_pattern.pilots,
              "data_re_indices": adapter.data_re_indices}
    if any(not np.array_equal(grid.get(key), tensor.cpu().numpy()) for key, tensor in arrays.items()):
        raise ValueError("Dataset layout arrays differ from the configured PUSCH layout")


@torch.inference_mode()
def check_dataset(directory, output, *, oracle=False, device="cpu"):
    """Validate all shards and record the optional label-derived BP oracle counts."""
    directory, output = Path(directory), output_path(output, directory)
    require_empty_output(output)
    manifest = shards.read_manifest(directory)
    config = link_from_dataset(manifest["system_config"])
    device = resolve_device(device)
    seed_all(config.runtime.seed, device, config.runtime.cpu_threads)
    components = build_pusch(config, device)
    adapter = components.adapter
    _check_layout(directory, manifest, adapter)
    multi_user = adapter.layout_version == 2
    counts = ErrorCounts()
    for _, _, truth in shards.dataset(directory, with_labels=True):
        if oracle:
            for start in range(0, len(truth["tb_bits"]), 16):
                part = slice(start, start + 16)
                mapper_bits = torch.from_numpy(truth["mapper_bits"][part]).to(device)
                bits, crc = decode_mapper_oracle(components.receiver.decoder, mapper_bits)
                counts.update(torch.from_numpy(truth["tb_bits"][part]).to(device), ReceiverResult(bits, crc),
                              track_ues=multi_user)
    result = {"status": "completed", "kind": "dataset_check", "oracle": oracle,
              "dataset_sha256": shards.sha256(directory / "manifest.json"), "layout_id": manifest["layout_id"],
              "frames": manifest["frames"], "shards": len(manifest["shards"])}
    if multi_user:
        result.update({key: manifest[key] for key in shards.MU_LAYOUT_FIELDS})
    if oracle:
        result.update(llr_sign="log P(1)/P(0)", **counts.to_dict())
        if multi_user:
            labels = ue_labels(manifest["ue_table"])[1:]
            result["per_ue"] = [label | counter.to_dict(include_frames=True)
                                for label, counter in zip(labels, counts.per_ue, strict=True)]
        if counts.frames != manifest["frames"] or counts.total_blocks != manifest["frames"] * adapter.num_tx or any(
                (counts.bit_errors, counts.block_errors, counts.crc_failures)):
            result.update(status="failed", error="Oracle failed: LLR sign, mapper order or common decoder differs")
    with shards.empty_output(output):
        shards.write_json(output / "manifest.json", result)
    if result["status"] == "failed":
        raise ValueError(result["error"])
    return result
