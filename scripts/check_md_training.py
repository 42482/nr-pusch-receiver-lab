#!/usr/bin/env python3
"""Verify a formal MD training run and its committed final checkpoint."""

import argparse
import json
import math
from pathlib import Path
import re
import sys

from fm_receiver.data import shards
from fm_receiver.decoders.tb import bp20_contract
from fm_receiver.paths import output_path
from fm_receiver.training.checkpoint import checkpoint_model_config, read_checkpoint


FINAL_STEP = 40000
BCE_TOLERANCE = 1e-4


def check_md_training(run, topology, variant, seed):
    run = Path(run)
    label = f"md_{variant}_{topology}"
    manifest = shards.read_json(run / "manifest.json")
    if (manifest.get("status") != "completed" or type(manifest.get("step")) is not int
            or manifest["step"] != FINAL_STEP or manifest.get("formal_training") is not True):
        raise ValueError(f"MD must be completed at step {FINAL_STEP} with formal_training=true")
    if (manifest.get("label") != label or manifest.get("stage") != "md"
            or type(manifest.get("seed")) is not int or manifest["seed"] != seed
            or manifest["model_config"]["md"]["variant"] != variant):
        raise ValueError("MD manifest topology, seed or variant differs")
    if manifest.get("bp_contract") != bp20_contract():
        raise ValueError("MD manifest BP20 contract differs")
    digest = manifest.get("last_checkpoint_sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("MD manifest is missing a valid last_checkpoint_sha256")
    checkpoint, actual = read_checkpoint(run / "last.pt", "cpu", manifest["layout_id"],
                                         bp_contract=bp20_contract(), model_kind="md", sha256=digest)
    signature = checkpoint["signature"]
    if (type(checkpoint.get("step")) is not int or checkpoint["step"] != FINAL_STEP
            or signature.get("label") != label or signature.get("stage") != "md"
            or type(signature.get("seed")) is not int or signature["seed"] != seed
            or signature.get("overfit") is not False or checkpoint_model_config(checkpoint).md.variant != variant
            or checkpoint["md_contract"] != manifest.get("md_contract")):
        raise ValueError("MD last.pt step, topology, seed, variant or initialization differs")
    with (run / "history.jsonl").open() as stream:
        history = [json.loads(line) for line in stream]
    steps = [row["step"] for row in history]
    if (not steps or steps[0] != 0 or steps[-1] != FINAL_STEP
            or any(type(step) is not int for step in steps) or steps != sorted(set(steps))):
        raise ValueError(f"MD history must contain strictly increasing validations from 0 through {FINAL_STEP}")
    initial, final = history[0]["mapper_bce"], history[-1]["mapper_bce"]
    if any(type(bce) not in (int, float) or not math.isfinite(bce) or bce < 0 for bce in (initial, final)):
        raise ValueError("MD validation Mapper BCE must be finite and nonnegative")
    validation = checkpoint["validation"]
    if (not validation or validation["step"] != FINAL_STEP or validation["metrics"] != manifest.get("validation")
            or validation["metrics"]["mapper_bce"] != final):
        raise ValueError("MD final history Mapper BCE differs from the committed validation")
    validation = checkpoint["initial_validation"]
    if not validation or validation["step"] != 0 or validation["metrics"]["mapper_bce"] != initial:
        raise ValueError("MD step-0 history Mapper BCE differs from the committed validation")
    if final > initial + BCE_TOLERANCE:
        raise ValueError(f"Mapper BCE at {FINAL_STEP} ({final:.9g}) exceeds step 0 ({initial:.9g}) + {BCE_TOLERANCE:g}")
    return {"status": "completed", "formal_training": True, "step": FINAL_STEP, "variant": variant,
            "topology": topology, "training_seed": seed, "last_checkpoint_sha256": actual,
            "mapper_bce_initial": initial, "mapper_bce_final": final, "mapper_bce_tolerance": BCE_TOLERANCE}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--md", type=Path, required=True, help="MD training output directory")
    parser.add_argument("--topology", choices=("u1r4", "u2r4"), required=True)
    parser.add_argument("--variant", choices=("cal", "pdp", "cnn"), required=True)
    parser.add_argument("--seed", type=int, choices=(42, 43), required=True)
    parser.add_argument("--output", type=Path, help="Write a verification manifest to this directory")
    args = parser.parse_args()
    output = output_path(args.output, args.md) if args.output is not None else None
    try:
        result = check_md_training(args.md, args.topology, args.variant, args.seed)
    except (OSError, RuntimeError, TypeError, ValueError, KeyError) as exc:
        result = {"status": "failed", "reason": str(exc)}
    if output is not None:
        with shards.empty_output(output):
            shards.write_json(output / "manifest.json", result)
    if result["status"] == "failed":
        print(result["reason"], file=sys.stderr)
        return 1
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
