#!/usr/bin/env python3
"""Evaluate receivers on the same persisted frames."""

import argparse
import json
from pathlib import Path

from fm_receiver.paths import data_path
from fm_receiver.runtime import prepare_cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--receiver", action="append", required=True, metavar="NAME=KIND[:key=value,...]")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, help="Project layout containing staged artifact registries")
    parser.add_argument("--points")
    parser.add_argument("--frames-per-point", type=int, help="Use only this many leading frames per point in a fixed diagnostic run")
    parser.add_argument("--dataset-sha256", help="Require this SHA256 for the dataset manifest")
    parser.add_argument("--dataset-reference", type=Path, action="append", default=[],
                        help="Completed evaluation manifest whose dataset SHA256 must match")
    parser.add_argument("--device")
    parser.add_argument("--stop", choices=("fixed", "adaptive"))
    parser.add_argument("--min-frames", type=int)
    parser.add_argument("--target-block-errors", type=int)
    parser.add_argument("--digest", choices=("batch", "shard"))
    parser.add_argument("--column", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--per-frame", action="store_true", help="Save paired error counts for each frame")
    parser.add_argument("--profile-detectors", action="store_true",
                        help="Measure warmed detector latency, CUDA memory and K-best list coverage")
    parser.add_argument("--mapper-metrics", action="store_true",
                        help="Save pre-BP BER and BCE per UE and bit lane on a v2 link")
    args = parser.parse_args()
    columns = {}
    for column in args.column:
        key, sep, value = column.partition("=")
        if not sep or not key.strip() or key in columns:
            parser.error("--column requires unique KEY=VALUE entries")
        try:
            parsed = json.loads(value)
        except ValueError:
            parsed = value
        columns[key] = parsed if type(parsed) in (str, int, float, bool, type(None)) else value

    root = Path(__file__).resolve().parents[1]
    prepare_cache(root)
    from fm_receiver.data.datasets import parse_points
    from fm_receiver.evaluation.paired import evaluate

    try:
        evaluate(args.dataset, args.receiver, data_path(args.output), root, device=args.device, resume=args.resume,
                 points=parse_points(args.points) if args.points is not None else None, columns=columns,
                 stop=args.stop, min_frames=args.min_frames, target_block_errors=args.target_block_errors,
                 digest=args.digest, artifact_root=args.artifact_root.resolve() if args.artifact_root else None,
                 per_frame=args.per_frame, frames_per_point=args.frames_per_point,
                 dataset_sha256_expected=args.dataset_sha256, dataset_references=args.dataset_reference,
                 profile_detectors=args.profile_detectors,
                 mapper_metrics=args.mapper_metrics)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
