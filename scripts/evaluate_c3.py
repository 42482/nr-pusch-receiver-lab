#!/usr/bin/env python3
"""Evaluate C3 groups using the verified checkpoints and their source configurations."""

import argparse
from pathlib import Path
import sys

from fm_receiver.runtime import prepare_cache

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import c3_common as c3  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=("a", "pilot", "pilot-base", "d"), required=True)
    parser.add_argument("--seed", type=int, choices=c3.SEEDS)
    parser.add_argument("--training", action="append", default=[], metavar="ARM=CHECK")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--dataset-reference", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--stop", choices=("fixed",), required=True)
    parser.add_argument("--per-frame", action="store_true", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--points")
    parser.add_argument("--frames-per-point", type=int)
    args = parser.parse_args()
    prepare_cache(ROOT)
    from fm_receiver.data.shards import parse_points
    from fm_receiver.evaluation.paired import evaluate
    from fm_receiver.receivers.registry import ReceiverSpec

    try:
        training = c3.parse_paths(args.training)
        arms = {"a": c3.A_ARMS[1:], "pilot": c3.A_ARMS, "d": c3.D_ARMS[1:], "pilot-base": ()}[args.group]
        if set(training) != set(arms) or bool(arms) != (args.seed is not None):
            raise ValueError("Expected the training checks and seed for this evaluation group")
        if args.group == "pilot-base":
            specs = [ReceiverSpec("b0", "b0"), ReceiverSpec("robust-lmmse", **c3.ROBUST)]
        elif args.group == "pilot":
            specs = []
        else:
            specs = [ReceiverSpec(c3.INVARIANT, **c3.REFERENCE)]
        for arm in arms:
            manifest, weight = c3.read_training(training[arm], arm, args.seed, smoke=args.smoke)
            if weight is not None:
                override = {"pilot_override": True, "pilot_source": c3.experiment_path(arm)} if args.group == "pilot" else {}
                specs.append(ReceiverSpec(arm, "b1", reference=str(weight),
                                          checkpoint_sha256=manifest["last_checkpoint_sha256"], **override))
        columns = {"topology": "u2r4"}
        if args.seed is not None:
            columns["training_seed"] = args.seed
        if args.group == "d":
            columns["mcs_index"] = 22
        evaluate(args.dataset, specs, args.output, ROOT, device=args.device, resume=args.resume,
                 stop=args.stop, per_frame=args.per_frame, columns=columns, frames_per_point=args.frames_per_point,
                 points=parse_points(args.points) if args.points else None,
                 dataset_references=[args.dataset_reference] if args.dataset_reference else ())
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
