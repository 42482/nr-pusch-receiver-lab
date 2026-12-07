#!/usr/bin/env python3
"""Compare C5's paired features through the production outer receiver."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

from fm_receiver.builders import build_pusch
from fm_receiver.config import load_experiment
from fm_receiver.config.loader import link_from_dataset
from fm_receiver.data import shards
from fm_receiver.data.schema import ObservationBatch
from fm_receiver.evaluation.paired import _check_layout
from fm_receiver.models.outer import OuterTransformer
from fm_receiver.paths import output_path
from fm_receiver.receivers.neural import NeuralReceiverNetwork
from fm_receiver.runtime import seed_all
from fm_receiver.sionna_adapter import verify_slot_override

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import c5_common as c5  # noqa: E402


def read_observation(directory, metadata, point, frames):
    parts = []
    for entry in metadata["shards"]:
        if (entry["channel"], entry["snr_db"]) != point:
            continue
        obs, _ = shards.read_shard(directory, metadata, entry)
        take = min(entry["frames"], frames)
        parts.append(tuple(obs[key][:take] for key in ("frame_ids", "y", "no")))
        frames -= take
        if frames == 0:
            break
    if frames:
        raise ValueError("Frozen dataset lacks the requested feature prefix")
    ids, y, no = (torch.from_numpy(np.concatenate(arrays)) for arrays in zip(*parts, strict=True))
    point_metadata = next(p for p in metadata["points"] if (p["channel"], p["snr_db"]) == point)
    if not torch.equal(ids, torch.arange(point_metadata["first_frame_id"],
                                        point_metadata["first_frame_id"] + len(ids))):
        raise ValueError("Feature input frame IDs differ from the dataset coordinates")
    return ObservationBatch(ids, y, no[:, None, None], metadata["layout_id"])


def require_same_bytes(first, second, field):
    if (first.shape != second.shape or first.dtype != second.dtype
            or not torch.equal(first.contiguous().view(torch.uint8), second.contiguous().view(torch.uint8))):
        raise ValueError(f"Paired C5 feature input differs: {field}")


@torch.inference_mode()
def compare_features(source, target, components, config):
    iq_count = 2 * components[0].adapter.num_rx_ant
    ls_end = iq_count + iq_count * components[0].adapter.num_tx
    checked = []
    for observation, link in zip((source, target), components, strict=True):
        outer = OuterTransformer(link.adapter, config).eval()
        network = NeuralReceiverNetwork(link, outer).eval()
        h_hat, _ = network._outer_channel_estimate(observation)
        y, scale2 = outer._v2_y_and_scale2(observation.y[:, 0])
        features = outer.v2_features(observation, h_hat)
        ls = features[:, iq_count:ls_end]
        if not torch.isfinite(ls).all():
            raise ValueError("C5 LS features are not finite")
        checked.append((y, scale2, features[:, :iq_count], features[:, ls_end:], ls))
    for left, right, field in zip(checked[0][:-1], checked[1][:-1],
                                  ("masked y", "scale2", "normalized y", "pilot masks and log-noise"), strict=True):
        require_same_bytes(left, right, field)
    return {"ls_max_abs_difference": float((checked[0][-1] - checked[1][-1]).abs().max())}


def check_features(binding_dirs):
    bindings = [c5.read_binding(path, seed) for path, seed in zip(binding_dirs, c5.SEEDS, strict=True)]
    seed_all(c5.SEEDS[0], "cpu")
    datasets = c5.datasets()
    observations, components, links, digests = [], [], [], {}
    for slot, directory in datasets.items():
        digest = shards.sha256(directory / "manifest.json")
        if any(c5.dataset_digest(binding, slot) != digest for binding in bindings):
            raise ValueError("Feature dataset does not match both frozen bindings")
        metadata = shards.read_manifest(directory)
        link = link_from_dataset(metadata["system_config"])
        if link.system.slot_number != slot:
            raise ValueError("Feature dataset slot differs")
        links.append(link)
        component = build_pusch(link, "cpu")
        _check_layout(directory, metadata, component.adapter)
        components.append(component)
        observations.append(read_observation(directory, metadata, c5.FEATURE_POINT, c5.FEATURE_FRAMES))
        digests[str(slot)] = digest
    verify_slot_override(links[0], components[0].adapter, links[1], components[1].adapter)
    require_same_bytes(observations[0].frame_ids, observations[1].frame_ids, "frame IDs")
    require_same_bytes(observations[0].no, observations[1].no, "noise variance")
    arms = {}
    for arm in c5.ARMS:
        experiment, _ = load_experiment(c5.experiment_path(arm))
        arms[arm] = compare_features(*observations, components, experiment.model.outer)
    return {"status": "completed", "kind": "c5_feature_check", "point": list(c5.FEATURE_POINT),
            "frames": c5.FEATURE_FRAMES, "dataset_sha256": digests, "arms": arms}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binding", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        output = output_path(args.output, *args.binding, *c5.datasets().values())
        record = check_features(args.binding)
        with shards.empty_output(output):
            shards.write_json(output / "manifest.json", record)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
