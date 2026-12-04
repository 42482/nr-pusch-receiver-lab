#!/usr/bin/env python3
"""Generate a persisted testset or a deterministic training dataset."""

import argparse
from dataclasses import replace
from pathlib import Path

from fm_receiver.config import load_experiment, load_testset
from fm_receiver.paths import data_path
from fm_receiver.runtime import prepare_cache, resolve_device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--testset", type=Path)
    source.add_argument("--experiment", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device")
    parser.add_argument("--points")
    parser.add_argument("--frames-per-point", type=int, help="Override the testset size for diagnostics")
    parser.add_argument("--preserve-point-coordinates", action="store_true",
                        help="Limit each point to a prefix while retaining the configured frame IDs")
    parser.add_argument("--frames", type=int, help="Limit the training export size for diagnostics")
    parser.add_argument("--stage")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--kind", choices=("overfit", "train", "validation"))
    args = parser.parse_args()
    if args.preserve_point_coordinates and (not args.testset or args.frames_per_point is None):
        parser.error("--preserve-point-coordinates requires --testset and --frames-per-point")
    root = Path(__file__).resolve().parents[1]
    prepare_cache(root)
    from fm_receiver.data.datasets import export_training, make_testset, parse_points

    try:
        output = data_path(args.output)
        if args.testset:
            if any(value is not None for value in (args.stage, args.seed, args.kind, args.frames)):
                parser.error("--stage, --seed, --kind and --frames are for training exports")
            testset, config, _ = load_testset(args.testset)
            if args.frames_per_point is not None and not args.preserve_point_coordinates:
                testset = replace(testset, frames_per_point=args.frames_per_point)
            make_testset(testset, config, output, resolve_device(args.device or config.runtime.device),
                         root, points=parse_points(args.points) if args.points is not None else None,
                         diagnostic=args.frames_per_point is not None,
                         frame_limit=args.frames_per_point if args.preserve_point_coordinates else None)
        else:
            if args.points is not None or args.frames_per_point is not None:
                parser.error("--points and --frames-per-point are for testsets")
            if any(value is None for value in (args.stage, args.seed, args.kind)):
                parser.error("--experiment requires --stage, --seed and --kind")
            experiment, _ = load_experiment(args.experiment, for_dataset_export=True)
            export_training(experiment, args.stage, args.seed, args.kind, output,
                            resolve_device(args.device or experiment.link.runtime.device), root, frames=args.frames)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
