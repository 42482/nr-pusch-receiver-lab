#!/usr/bin/env python3
"""Thin training CLI; implementation lives in fm_receiver.training."""

import argparse
from dataclasses import replace
from pathlib import Path

from fm_receiver.runtime import prepare_cache, resolve_device


def main():
    root = Path(__file__).resolve().parents[1]
    prepare_cache(root)
    from fm_receiver.config import load_experiment
    from fm_receiver.training.stages import TrainOptions
    from fm_receiver.training.trainer import train, TrainingInstability
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--stage", required=True)
    parser.add_argument("--device")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--extend-from", type=Path, metavar="LAST_PT",
                        help="Extend a completed B1 v2 run, using its sibling manifest and resolved configuration")
    parser.add_argument("--allow-source-change", action="store_true")
    parser.add_argument("--overfit", action="store_true")
    parser.add_argument("--gate-smoke", action="store_true", help="Exercise the gate on a four-frame diagnostic fixture")
    parser.add_argument("--extension-smoke", action="store_true", help="Verify one update beyond a formal extension anchor")
    parser.add_argument("--record-instability", action="store_true", help="Publish observed nonfinite training for analysis")
    parser.add_argument("--init", action="append", default=[], metavar="NETWORK=PATH_OR_@REGISTRY/NAME",
                        help="Initialize outer or inner weights from a checkpoint. Repeat for both.")
    parser.add_argument("--artifact-root", type=Path, help="Project layout containing staged artifact registries")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--microbatch", type=int)
    parser.add_argument("--eval-interval", type=int)
    parser.add_argument("--validation-frames", type=int)
    parser.add_argument("--patience", type=int)
    parser.add_argument("--max-hours", type=float)
    args = parser.parse_args()
    init = {}
    for value in args.init:
        key, _, path = value.partition("=")
        if key not in ("outer", "inner") or not path:
            parser.error("--init requires outer=PATH or inner=PATH")
        if key in init:
            parser.error(f"--init was specified more than once for {key}")
        init[key] = path if path.startswith("@") else Path(path)
    from fm_receiver.paths import data_path
    data_path(args.output)
    if args.resume and args.extend_from:
        from fm_receiver.data import shards

        previous = shards.read_json(args.output / "manifest.json")
        extension = previous.get("training_extension", {})
        if extension.get("source_checkpoint_sha256") != shards.sha256(args.extend_from):
            parser.error("--resume and --extend-from require the original extension anchor")
        args.extend_from = None
    experiment, config_files = load_experiment(args.experiment)
    if args.gate_smoke:
        if not args.overfit or args.steps is None:
            parser.error("--gate-smoke requires --overfit and a diagnostic --steps limit")
        training = replace(experiment.training, overfit=replace(experiment.training.overfit, frames=4))
        experiment = replace(experiment, training=training)
    if args.record_instability and (args.overfit or experiment.receiver.kind not in ("b1", "b1-turbo")
                                    or args.stage != "outer"):
        parser.error("--record-instability requires non-overfit B1 or B1-turbo outer training")
    names = ("steps", "learning_rate", "batch_size", "microbatch", "eval_interval",
             "validation_frames", "patience", "max_hours")
    overrides = {name: getattr(args, name) for name in names if getattr(args, name) is not None}
    try:
        options = TrainOptions.from_experiment(experiment, args.stage, args.seed,
                                               overfit=args.overfit, **overrides)
    except ValueError as exc:
        parser.error(str(exc))
    device = resolve_device(args.device or experiment.link.runtime.device)
    runtime = replace(experiment.link.runtime, device=device)
    experiment = replace(experiment, link=replace(experiment.link, runtime=runtime))
    try:
        result = train(experiment, device, options, args.output, root, args.resume,
                       allow_source_change=args.allow_source_change, init=init, config_files=config_files,
                       artifact_root=args.artifact_root.resolve() if args.artifact_root else None,
                       extend_from=args.extend_from, extension_smoke=args.extension_smoke)
    except TrainingInstability as exc:
        if not args.record_instability:
            raise
        print(str(exc), flush=True)
        return 0
    if args.gate_smoke and result["status"] == "overfit_failed":
        return 0
    return 0 if result["status"] in ("completed", "early_stopped") else 2


if __name__ == "__main__":
    raise SystemExit(main())
