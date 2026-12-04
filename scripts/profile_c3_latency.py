#!/usr/bin/env python3
"""Measure the C3 arms sequentially on one device."""

import argparse
from pathlib import Path
import sys

from fm_receiver.config import load_experiment
from fm_receiver.data import shards
from fm_receiver.paths import output_path
from fm_receiver.runtime import prepare_cache, resolve_device

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import c3_common as c3, profile_b1_latency  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training", action="append", required=True, metavar="ARM-SEED=CHECK")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare_cache(ROOT)
    try:
        training = c3.parse_paths(args.training)
        arms = c3.A_ARMS + c3.D_ARMS
        expected = {f"{arm}-42" for arm in arms} | {f"{arm}-43" for arm in c3.D_ARMS[1:]}
        if set(training) != expected:
            raise ValueError("Expected one timing checkpoint per arm with fallback seeds for the new D arms")
        output = output_path(args.output, *training.values())
        device = resolve_device(args.device)
        results = {}
        for arm in arms:
            for seed in c3.SEEDS if arm in c3.D_ARMS[1:] else (42,):
                check, weight = c3.read_training(training[f"{arm}-{seed}"], arm, seed, smoke=args.smoke)
                if weight is not None:
                    experiment, _ = load_experiment(c3.experiment_path(arm))
                    settings = {"warmup": 1, "batches": 2} if args.smoke else {}
                    results[arm] = profile_b1_latency.profile_checkpoint(
                        experiment, weight, check["last_checkpoint_sha256"], device, 2. if arm in c3.A_ARMS else 12.,
                        **settings) | {"training_seed": seed}
                    break
            else:
                results[arm] = {"status": "unavailable", "reason": "Nonfinite training in both seeds"}
        with shards.empty_output(output):
            shards.write_json(output / "manifest.json", {"status": "completed", "kind": "c3_latency",
                                                        "smoke": args.smoke, "device": device, "arms": results})
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
