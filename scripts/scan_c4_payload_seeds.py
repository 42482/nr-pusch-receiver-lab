#!/usr/bin/env python3
"""Scan the C4 fallback payload coordinates against configured and archived datasets."""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, replace
from math import gcd
from pathlib import Path
import sys

import numpy as np

from fm_receiver.channels import mu_frame_seeds
from fm_receiver.config import load_experiment, load_testset
from fm_receiver.data.datasets import testset_coordinates
from fm_receiver.data.shards import read_json

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.check_c4_fallback import GROUPS  # noqa: E402
from scripts.check_c4_independence import PAYLOAD_MASK, payload_seeds  # noqa: E402

FROZEN_TESTSETS = {"u1r4": "b_u1r4_test", "mcs22": "mcs22_u2r4_test"}
FALLBACK_CONFIGS = {"c4_pilot_u1r4_indep_test", "c4_pilot_mcs22_u2r4_indep_test"}


@dataclass(frozen=True)
class SeedSpan:
    first: int
    stride: int
    count: int

    def overlaps(self, candidates):
        modulus = PAYLOAD_MASK + 1
        divisor = gcd(self.stride, modulus)
        period = modulus // divisor
        offset = (candidates - self.first) & PAYLOAD_MASK
        valid = offset % divisor == 0
        inverse = pow(self.stride // divisor, -1, period)
        index = ((offset // divisor) * np.uint64(inverse)) % period
        return bool(np.any(valid & (index < self.count)))


def test_span(version, seed, first, frames):
    if version == 2:
        start, second = mu_frame_seeds(seed, first, 2)
        return SeedSpan(start & PAYLOAD_MASK, second - start, frames)
    return SeedSpan((seed + 1) & PAYLOAD_MASK, 1, 1)


def split_span(version, kind, data, overfit, run_seed, batch, frames):
    if kind == "overfit":
        base = overfit["seed_base"]
    elif kind == "validation":
        base = data["validation_seed_base"]
    else:
        base = data["train_seed_base"] + run_seed * data["seed_stride"]
    if version == 2:
        return test_span(version, base, 0, frames)
    # The legacy training generator reseeds once per effective batch.
    return SeedSpan((base + 1) & PAYLOAD_MASK, batch, (frames + batch - 1) // batch)


def configured_spans(root):
    for path in sorted((root / "configs/testsets").glob("*.toml")):
        # These are the candidate coordinates being checked, not existing test coordinates.
        if path.stem in FALLBACK_CONFIGS:
            continue
        options, link, _ = load_testset(path)
        for point, (index, seed) in testset_coordinates(options).items():
            yield str(path), "test", test_span(link.system.layout_version, seed,
                                              index * options.frames_per_point, options.frames_per_point), point
    for path in sorted((root / "configs/experiments").rglob("*.toml")):
        experiment, _ = load_experiment(path, for_dataset_export=True)
        if experiment.training is None:
            continue
        version = experiment.link.system.layout_version
        overfit = asdict(experiment.training.overfit)
        for stage, options in experiment.training.stages.items():
            for seed in experiment.training.seeds:
                for kind, frames in (("train", options.steps * options.batch_size),
                                     ("validation", options.validation_frames), ("overfit", overfit["frames"])):
                    yield str(path), kind, split_span(version, kind, asdict(options.data), overfit, seed,
                                                      options.batch_size, frames), (stage, seed)


def archived_spans(runs):
    for path in sorted(runs.glob("*/jobs/*/output/manifest.json")):
        manifest = read_json(path)
        identity = manifest.get("identity", {})
        version, kind = manifest.get("layout_version", 1), identity.get("kind")
        if kind == "test":
            sizes = Counter()
            for shard in manifest["shards"]:
                sizes[shard["channel"], shard["snr_db"]] += shard["frames"]
            for point in manifest["points"]:
                coordinate = point["channel"], point["snr_db"]
                if sizes[coordinate]:
                    yield str(path), kind, test_span(version, point["seed"], point["first_frame_id"],
                                                     sizes[coordinate]), coordinate
        elif kind in ("train", "validation", "overfit"):
            options = identity["data"]
            frames = sum(shard["frames"] for shard in manifest["shards"])
            if frames:
                yield str(path), kind, split_span(version, kind, options["data"], options["overfit_config"],
                                                  identity["seed"], identity["batch_size"], frames), identity["seed"]


def scan(root, archives):
    candidates = {}
    for group, name in FROZEN_TESTSETS.items():
        options, _, _ = load_testset(root / "configs/testsets" / f"{name}.toml")
        options = replace(options, channels=("tdl-a",), seed_base=GROUPS[group][2])
        candidates[group] = np.array([
            value for index, seed in testset_coordinates(options).values()
            for value in payload_seeds(seed, index * options.frames_per_point, options.frames_per_point)
        ], dtype=np.uint64)
    conflicts = []
    if np.intersect1d(*candidates.values()).size:
        conflicts.append("Collision between the two fallback seed pools")
    counts = {}
    for name, spans in (("configured", configured_spans(root)), ("archived", archived_spans(archives))):
        counts[name] = Counter()
        # Multiple experiments can share the same physical data coordinates.
        checked = {}
        for path, kind, span, coordinate in spans:
            counts[name][kind] += 1
            if span not in checked:
                checked[span] = [group for group, seeds in candidates.items() if span.overlaps(seeds)]
            conflicts.extend(f"{group} overlaps {kind} {coordinate} in {path}" for group in checked[span])
    return counts, conflicts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, default=ROOT / "results/runs")
    args = parser.parse_args()
    counts, conflicts = scan(ROOT, args.archives)
    for name, kinds in counts.items():
        print(name, dict(kinds))
    for conflict in conflicts:
        print(conflict)
    print(f"{len(conflicts)} payload seed conflicts")
    return int(bool(conflicts))


if __name__ == "__main__":
    raise SystemExit(main())
