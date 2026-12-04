#!/usr/bin/env python3
"""Verify local NRX cycle archives in place and record the imported manifest identities."""

import argparse
from pathlib import Path

from fm_receiver.data import shards
from fm_receiver.nrx.native import validate_cycle_inputs
from fm_receiver.paths import output_path


def import_data(experiment, seed, training, validation, output):
    paths = {"training": Path(training).resolve(), "validation": Path(validation).resolve()}
    output = output_path(output, experiment, *paths.values())
    descriptor = shards.read_json(experiment)
    identity = {f"{role}_data": shards.sha256(path / "manifest.json") for role, path in paths.items()}
    inputs = {role: shards.read_manifest(path) for role, path in paths.items()}
    binding = validate_cycle_inputs(descriptor, seed, identity, inputs, overfit=False, steps=None)
    if any(shards.sha256(path / "manifest.json") != identity[f"{role}_data"] for role, path in paths.items()):
        raise ValueError("NRX archive manifest changed during import")
    result = {"status": "completed", "training_seed": seed, "nrx_cycle": binding,
              "archives": {role: {"path": str(path), "frames": inputs[role]["frames"]}
                           for role, path in paths.items()}}
    with shards.empty_output(output):
        shards.write_json(output / "manifest.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("experiment", "training", "validation", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=(42, 43), required=True)
    args = parser.parse_args()
    try:
        import_data(args.experiment, args.seed, args.training, args.validation, args.output)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
