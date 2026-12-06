#!/usr/bin/env python3
"""Evaluate C4 arms from checked frozen or newly trained endpoints."""

import argparse
from pathlib import Path
import sys

from fm_receiver.data import shards
from fm_receiver.runtime import prepare_cache

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import c3_common as c3, c4_common as c4  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=c4.GROUPS, required=True)
    parser.add_argument("--slot", type=int, choices=(0, 7), required=True)
    parser.add_argument("--seed", type=int, choices=c4.SEEDS, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--binding", type=Path, required=True)
    parser.add_argument("--training", action="append", default=[])
    parser.add_argument("--predictions", action="append", default=[])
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
    from fm_receiver.evaluation.paired import evaluate
    from fm_receiver.receivers.registry import ReceiverSpec

    try:
        group, seed, slot = args.group, args.seed, args.slot
        frozen = c4.read_binding(args.binding, group, seed)
        training, predictions = (c3.parse_paths(values) for values in (args.training, args.predictions))
        if (set(training) != (set(c4.NEW_ARMS) if group == "mcs22" else set())
                or set(predictions) != (set(c4.NRX_ARMS[group]) if slot == 7 else set())
                or (slot == 0 and group == "u1r4")):
            raise ValueError("Incorrect training or prediction inputs for C4 group and slot")
        points = shards.parse_points(args.points) if args.points else None
        if args.smoke:
            if points != c4.smoke_points(group, slot) or args.frames_per_point != c4.SMOKE_FRAMES:
                raise ValueError("C4 diagnostic coverage differs from the configured prefix")
        elif points is not None or args.frames_per_point is not None:
            raise ValueError("C4 evaluation subsets require --smoke")
        metadata = shards.read_manifest(args.dataset)
        if slot == 0 and group == "u2r4" and points is None:
            points = c4.evaluation_points(metadata, tdl_a=True)
        if slot == 0 or group == "u2r4":
            expected = c4.source_dataset(group) if slot == 0 else c4.archive("c3_formal", "testset_pilot")
            expected_sha = frozen["artifacts"][str(expected / "manifest.json")]
        else:
            expected_sha = None
        arm_names = c4.NEURAL_ARMS[group] if slot == 7 or group == "u2r4" else c4.NEW_ARMS
        specs = [ReceiverSpec(c3.INVARIANT, **c3.REFERENCE)] if slot == 0 or group == "u2r4" else []
        if slot == 7 and group != "u2r4":
            specs.extend([ReceiverSpec("b0", "b0"), ReceiverSpec("robust-lmmse", **c3.ROBUST)])
        for name in arm_names:
            weight = (c4.read_new_training(training[name], name, seed, smoke=args.smoke)[1]
                      if name in training else frozen["weights"][name])
            if weight is None:
                continue
            override = {"pilot_override": True, "pilot_source": c4.experiment_path(name)} if slot == 7 else {}
            specs.append(ReceiverSpec(name, "b1-turbo" if name == "b1t" else "b1", reference=weight["path"],
                                      checkpoint_sha256=weight["sha256"], **override))
        for name in c4.NRX_ARMS[group] if slot == 7 else ():
            specs.append(ReceiverSpec(name, "nrx", reference=str(predictions[name])))
        evaluate(args.dataset, specs, args.output, ROOT, device=args.device, resume=args.resume, stop=args.stop,
                 per_frame=args.per_frame, points=points, frames_per_point=args.frames_per_point,
                 dataset_sha256_expected=expected_sha, columns={"group": group, "slot": slot, "training_seed": seed})
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
