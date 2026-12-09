#!/usr/bin/env python3
"""Evaluate one C6 arm, seed and dataset role."""

import argparse
from pathlib import Path
import sys

from fm_receiver.data import shards
from fm_receiver.runtime import prepare_cache

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import c6_common as c6  # noqa: E402


def evaluate_arm(arm, seed, role, dataset, binding_dir, feature_dir, training_dir, output, *,
                 device, smoke=False, points=None, frames_per_point=None, resume=False, study=c6):
    from fm_receiver.evaluation.paired import evaluate
    from fm_receiver.paths import output_path
    from fm_receiver.receivers.registry import ReceiverSpec

    label = study.MAIN_PIPELINE.split("_", 1)[0].upper()
    if smoke:
        if points != study.SMOKE_POINTS[role] or frames_per_point != study.SMOKE_FRAMES:
            raise ValueError(f"{label} diagnostic coverage differs from the configured prefix")
    elif points is not None or frames_per_point is not None:
        raise ValueError(f"{label} formal coverage is fixed for each dataset role")
    output = output_path(output, dataset, binding_dir, feature_dir, training_dir)
    if dataset.resolve() != study.datasets()[role].resolve():
        raise ValueError(f"{label} requires the frozen dataset for the selected role")
    binding = study.read_binding(binding_dir, seed)
    study.read_feature_check(feature_dir, [binding])
    digest = study.dataset_digest(binding, role)
    if not smoke:
        points = study.formal_points(role, shards.read_manifest(dataset))
    _, weight, check_digest = study.read_training(training_dir, arm, seed, smoke=smoke)
    specs = [ReceiverSpec(study.REFERENCES[role], **study.REFERENCE_SPECS[role])]
    if weight is not None:
        kind = "b1-turbo" if arm == "g2" else "b1"
        override = {"pilot_override": True, "pilot_source": study.experiment_path(arm)} if role == "pilot7" else {}
        specs.append(ReceiverSpec(arm, kind, reference=weight["path"], checkpoint_sha256=weight["sha256"],
                                  **override))
    columns = study.evaluation_columns(arm, seed, role, check_digest, nonfinite=weight is None)
    return evaluate(dataset, specs, output, ROOT, device=device, stop="fixed", per_frame=True, points=points,
                    frames_per_point=frames_per_point, dataset_sha256_expected=digest, columns=columns, resume=resume)


def main(*, study=c6, description=__doc__):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--arm", choices=study.ARMS, required=True)
    parser.add_argument("--seed", type=int, choices=study.SEEDS, required=True)
    parser.add_argument("--role", choices=study.ROLES, required=True)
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
        evaluate_arm(args.arm, args.seed, args.role, args.dataset, args.binding, args.feature_check,
                     args.training, args.output, device=args.device, smoke=args.smoke,
                     points=shards.parse_points(args.points) if args.points else None,
                     frames_per_point=args.frames_per_point, resume=args.resume, study=study)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
