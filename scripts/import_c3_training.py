#!/usr/bin/env python3
"""Import a frozen B1 training run and verify its recorded checkpoint digest."""

import argparse
from pathlib import Path

from fm_receiver.config import load_experiment
from fm_receiver.data import shards
from fm_receiver.paths import output_path
from fm_receiver.training.verification import check_experiment_training, stage_checked_training


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("run", "check", "experiment", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True, choices=(42, 43))
    args = parser.parse_args()
    try:
        output = output_path(args.output, args.run, args.check)
        experiment, _ = load_experiment(args.experiment)
        check_file = args.check / "manifest.json"
        frozen_digest = shards.sha256(check_file)
        frozen = shards.read_json(check_file)
        verified = check_experiment_training(args.run, experiment, "outer", args.seed, 40000)
        if (frozen.get("status"), frozen.get("topology"), frozen.get("training_seed"), frozen.get("step"),
                frozen.get("formal_training"), frozen.get("b1_last_sha256")) != (
                "completed", "u2r4", args.seed, 40000, True, verified["last_checkpoint_sha256"]):
            raise ValueError("Frozen B1 training differs from the original training check")
        with shards.empty_output(output):
            result = stage_checked_training(args.run, output, verified, anchor=True)
            if shards.sha256(check_file) != frozen_digest:
                raise ValueError("Frozen training check changed during import")
            shards.write_json(output / "manifest.json", result | {"source_check_sha256": frozen_digest})
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
