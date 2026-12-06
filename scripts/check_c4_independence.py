#!/usr/bin/env python3
"""Record and compare the effective CPU payload seeds of two C4 testsets."""

import argparse
from pathlib import Path
import sys

import numpy as np

from fm_receiver.builders import build_pusch
from fm_receiver.channels import mu_frame_seeds
from fm_receiver.config.loader import link_from_dataset
from fm_receiver.data import shards
from fm_receiver.data.coverage import testset_coverage
from fm_receiver.evaluation.oracle import _check_layout
from fm_receiver.paths import output_path
from fm_receiver.runtime import seed_all
from fm_receiver.sionna_adapter import verify_slot_override

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.check_c3_pairing import CHANNEL  # noqa: E402
from scripts.check_c4_fallback import GROUPS  # noqa: E402

PAYLOAD_MASK = 2**32 - 1


def payload_seeds(seed, first, frames):
    return [value & PAYLOAD_MASK for value in mu_frame_seeds(seed, first, frames)]


def _dataset_record(directory, metadata):
    coverage, groups = testset_coverage(metadata)
    seeds = set()
    points = []
    for point in coverage:
        start = point["first_frame_id"]
        for entry in groups[point["channel"], point["snr_db"]]:
            obs, _ = shards.read_shard(directory, metadata, entry, with_labels=True)
            end = start + entry["frames"]
            if not np.array_equal(obs["frame_ids"], np.arange(start, end, dtype=np.int64)):
                raise ValueError("Observed frame IDs differ from the testset coordinates")
            start = end
        low32 = payload_seeds(point["seed"], point["first_frame_id"], point["frames"])
        seeds.update(low32)
        points.append(point | {"last_frame_id": start - 1, "payload_seeds_low32": low32})
    return seeds, {"layout_id": metadata["layout_id"], "seed_base": metadata["testset"]["seed_base"],
                   "frames": metadata["frames"], "points": points}


def check_independence(source, target, *, qualification=None, group=None):
    directories = (source, target)
    digests = [shards.sha256(directory / "manifest.json") for directory in directories]
    manifests = [shards.read_manifest(directory) for directory in directories]
    if any(m.get("diagnostic") or m.get("formal") is False for m in manifests):
        raise ValueError("Independence requires formal testsets")
    seed_all(42, "cpu")
    links = [link_from_dataset(m["system_config"]) for m in manifests]
    adapters = [build_pusch(link, "cpu").adapter for link in links]
    for directory, metadata, adapter in zip(directories, manifests, adapters, strict=True):
        _check_layout(directory, metadata, adapter)
    override = verify_slot_override(links[0], adapters[0], links[1], adapters[1])
    if override["overrides"]["slot_number"] != {"source": 0, "target": 7}:
        raise ValueError("Expected the slot 0 to slot 7 comparison")
    if (qualification is None) != (group is None):
        raise ValueError("Specify both the qualification manifest and its selected group")
    binding = {}
    if qualification is not None:
        qualification_digest = shards.sha256(qualification)
        record = shards.read_json(qualification)
        users, mcs, seed = GROUPS[group]
        entry = record["groups"][group]
        if (record.get("kind") != "c4_fallback_qualification" or record.get("status") != "completed"
                or group not in record["selected"] or entry["source_dataset_sha256"] != digests[0]
                or entry["independent_seed_base"] != seed or manifests[1]["testset"]["seed_base"] != seed
                or (links[0].system.num_tx, links[0].system.num_rx_ant, links[0].system.mcs_index) != (users, 4, mcs)):
            raise ValueError("Independent dataset does not match the selected fallback and source binding")
        binding = {"qualification_sha256": qualification_digest, "group": group}
    (a, left), (b, right) = [_dataset_record(directory, m) for directory, m in zip(directories, manifests)]
    left_points = [(p["snr_db"], p["frames"]) for p in left["points"] if p["channel"] == CHANNEL]
    right_points = [(p["snr_db"], p["frames"]) for p in right["points"] if p["channel"] == CHANNEL]
    if (len(right_points) != len(right["points"]) or not right_points or left_points != right_points):
        raise ValueError("Independent target must cover the ordered source TDL-A points and frame counts")
    if digests != [shards.sha256(directory / "manifest.json") for directory in directories]:
        raise ValueError("Dataset manifest changed during independence check")
    overlap = sorted(a & b)
    return {"status": "completed", "kind": "c4_independence_check", "independent": not overlap,
            "overlapping_payload_seeds_low32": overlap, **override, **binding,
            "source_dataset_sha256": digests[0], "target_dataset_sha256": digests[1],
            "source": left, "target": right}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--qualification", type=Path, help="Fallback qualification manifest")
    parser.add_argument("--group", choices=GROUPS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        inputs = [args.source, args.target] + ([args.qualification] if args.qualification else [])
        output = output_path(args.output, *inputs)
        record = check_independence(args.source, args.target, qualification=args.qualification, group=args.group)
        with shards.empty_output(output):
            shards.write_json(output / "manifest.json", record)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    return int(not record["independent"])


if __name__ == "__main__":
    raise SystemExit(main())
