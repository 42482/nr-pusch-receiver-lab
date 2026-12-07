#!/usr/bin/env python3
"""Evaluate a single checked C5 arm and its consistency receiver."""

import argparse
from pathlib import Path
import sys

from fm_receiver.data import shards
from fm_receiver.runtime import prepare_cache

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import c5_common as c5  # noqa: E402


def evaluate_arm(arm, seed, slot, dataset, binding_dir, feature_dir, training_dir, output, *,
                 device, smoke=False, points=None, frames_per_point=None, resume=False):
    from fm_receiver.evaluation.paired import evaluate
    from fm_receiver.paths import output_path
    from fm_receiver.receivers.registry import ReceiverSpec

    if smoke:
        if points != c5.SMOKE_POINTS[slot] or frames_per_point != c5.SMOKE_FRAMES:
            raise ValueError("C5 diagnostic coverage differs from the configured prefix")
    elif points is not None or frames_per_point is not None:
        raise ValueError("C5 evaluation subsets require --smoke")
    output = output_path(output, dataset, binding_dir, feature_dir, training_dir)
    binding = c5.read_binding(binding_dir, seed)
    c5.read_feature_check(feature_dir, [binding])
    digest = c5.dataset_digest(binding, slot)
    if dataset.resolve() != c5.datasets()[slot].resolve():
        raise ValueError("C5 evaluation requires the bound frozen dataset for this slot")
    _, weight, check_digest = c5.read_training(training_dir, arm, seed, smoke=smoke)
    specs = [ReceiverSpec(c5.REFERENCES[slot], **c5.REFERENCE_SPECS[slot])]
    if weight is not None:
        override = {"pilot_override": True, "pilot_source": c5.experiment_path(arm)} if slot == 7 else {}
        specs.append(ReceiverSpec(arm, "b1", reference=weight["path"], checkpoint_sha256=weight["sha256"],
                                  **override))
    columns = c5.evaluation_columns(arm, seed, slot, check_digest, nonfinite=weight is None)
    return evaluate(dataset, specs, output, ROOT, device=device, stop="fixed", per_frame=True, points=points,
                    frames_per_point=frames_per_point, dataset_sha256_expected=digest, columns=columns, resume=resume)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=c5.ARMS, required=True)
    parser.add_argument("--seed", type=int, choices=c5.SEEDS, required=True)
    parser.add_argument("--slot", type=int, choices=c5.SLOTS, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--binding", type=Path, required=True)
    parser.add_argument("--feature-check", type=Path, required=True)
    parser.add_argument("--training", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stop", choices=("fixed",), required=True)
    parser.add_argument("--per-frame", action="store_true", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--points")
    parser.add_argument("--frames-per-point", type=int)
    args = parser.parse_args()
    prepare_cache(ROOT)
    try:
        evaluate_arm(args.arm, args.seed, args.slot, args.dataset, args.binding, args.feature_check,
                     args.training, args.output, device=args.device, smoke=args.smoke,
                     points=shards.parse_points(args.points) if args.points else None,
                     frames_per_point=args.frames_per_point, resume=args.resume)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
