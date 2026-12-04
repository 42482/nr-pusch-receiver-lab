#!/usr/bin/env python3
"""Verify training artifacts for an experiment, M5 or C2."""

import argparse
from pathlib import Path
from shutil import copyfile

from fm_receiver.data import shards
from fm_receiver.paths import output_path
from fm_receiver.training.m5 import check_training


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b1", required=True, type=Path)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--nrx", type=Path)
    selection.add_argument("--b1-c2", choices=("mob", "turbo"))
    selection.add_argument("--experiment", type=Path)
    parser.add_argument("--steps", type=int, help="Expected final step for --experiment")
    parser.add_argument("--stage", default="outer", help="Training stage for --experiment")
    parser.add_argument("--stage-artifacts", action="store_true", help="Copy verified weights and validation history")
    parser.add_argument("--extension-anchor", type=Path, help="Verified source training import for an extension")
    parser.add_argument("--allow-instability", action="store_true", help="Publish recorded nonfinite training")
    parser.add_argument("--topology", choices=("u1r4", "u2r4"))
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--mcs", type=int, choices=(9, 16, 22), default=9)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.experiment is None and (args.topology is None or args.seed not in (42, 43)):
        parser.error("M5 and C2 checks require --topology and --seed 42 or 43")
    try:
        if args.experiment:
            from fm_receiver.config import load_experiment
            from fm_receiver.training.verification import check_experiment_training, stage_checked_training

            if args.steps is None:
                parser.error("--experiment requires --steps")
            output = output_path(args.output, args.b1, *([args.extension_anchor] if args.extension_anchor else []))
            experiment, _ = load_experiment(args.experiment)
            manifest = check_experiment_training(args.b1, experiment, args.stage, args.seed, args.steps,
                                                  smoke=args.smoke, allow_instability=args.allow_instability)
            if args.extension_anchor:
                anchor = shards.read_json(args.extension_anchor / "manifest.json")
                ext = manifest.get("training_extension", {})
                if (anchor["status"] != "completed" or anchor["formal_training"] is not True
                        or anchor["seed"] != args.seed or anchor["layout_id"] != manifest["layout_id"]
                        or anchor["step"] != 40000 or ext.get("start_step") != 40000
                        or ext.get("source_checkpoint_sha256") != anchor["last_checkpoint_sha256"]
                        or ext.get("steps") != {"source": 40000, "target": args.steps}
                        or ext.get("patience") != {"source": anchor["signature"]["stage_config"]["patience"],
                                                   "target": manifest["signature"]["stage_config"]["patience"]}):
                    raise ValueError("Training extension differs from the checked 40000-step anchor")
        elif args.b1_c2:
            from fm_receiver.training.c2 import check_c2_training

            if args.mcs != 9:
                parser.error("--b1-c2 requires MCS 9")
            output = output_path(args.output, args.b1)
            manifest = check_c2_training(args.b1, args.b1_c2, args.topology, args.seed, smoke=args.smoke)
        else:
            output = output_path(args.output, args.b1, args.nrx)
            manifest = check_training(args.b1, args.nrx, args.topology, args.seed, smoke=args.smoke, mcs=args.mcs)
        with shards.empty_output(output):
            if args.experiment and args.stage_artifacts:
                manifest = stage_checked_training(args.b1, output, manifest)
            if args.b1_c2:
                history = output / "history.jsonl"
                copyfile(args.b1 / "history.jsonl", history)
                if shards.sha256(history) != manifest["validation_history_sha256"]:
                    raise ValueError("Copied C2 validation history SHA256 differs")
            shards.write_json(output / "manifest.json", manifest)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
