#!/usr/bin/env python3
"""Verify a formal MD training run and its committed final checkpoint."""

import argparse
import json
import math
from pathlib import Path
import re
from shutil import copyfile
import sys

from fm_receiver.data import shards
from fm_receiver.builders import build_pusch
from fm_receiver.config import load_link_config
from fm_receiver.decoders.tb import bp20_contract
from fm_receiver.paths import output_path
from fm_receiver.training.checkpoint import checkpoint_model_config, read_checkpoint


FINAL_STEP = 40000
BCE_TOLERANCE = 1e-4
ROOT = Path(__file__).resolve().parents[1]


def check_md_training(run, topology, variant, seed, *, smoke=False, report_bce_failure=False, mcs=9):
    run = Path(run)
    final_step = 1 if smoke else FINAL_STEP
    formal = not smoke
    label = f"md_{variant}_{'' if mcs == 9 else f'mcs{mcs}_'}{topology}"
    manifest = shards.read_json(run / "manifest.json")
    if (manifest.get("status") != "completed" or type(manifest.get("step")) is not int
            or manifest["step"] != final_step or manifest.get("formal_training") is not formal
            or (formal and (manifest.get("diagnostic") or manifest.get("formal") is False))):
        raise ValueError(f"MD must be completed at step {final_step} with formal_training={str(formal).lower()}")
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
    if mcs != 9:
        link, _ = load_link_config(ROOT / f"configs/system/pusch_4prb_mcs{mcs}_{topology}.toml")
        layout = build_pusch(link, "cpu").adapter.layout_id
        checkpoint_config = json.loads(json.dumps(signature["config"]))
        expected_config = json.loads(json.dumps(link.to_dict()))
        if manifest["layout_id"] != layout or checkpoint_config != manifest["config"] or any(
                checkpoint_config[section] != expected_config[section]
                for section in ("system", "dmrs")):
            raise ValueError("MD checkpoint MCS or layout differs")
        if "kbest_validation" in manifest:
            raise ValueError("MD K-best migration validation is disabled for this MCS")
    if (type(checkpoint.get("step")) is not int or checkpoint["step"] != final_step
            or signature.get("label") != label or signature.get("stage") != "md"
            or type(signature.get("seed")) is not int or signature["seed"] != seed
            or signature.get("overfit") is not False or checkpoint_model_config(checkpoint).md.variant != variant
            or checkpoint["md_contract"] != manifest.get("md_contract")):
        raise ValueError("MD last.pt step, topology, seed, variant or initialization differs")
    with (run / "history.jsonl").open() as stream:
        history = [json.loads(line) for line in stream]
    steps = [row["step"] for row in history]
    if (not steps or steps[0] != 0 or steps[-1] != final_step
            or any(type(step) is not int for step in steps) or steps != sorted(set(steps))):
        raise ValueError(f"MD history must contain strictly increasing validations from 0 through {final_step}")
    initial, final = history[0]["mapper_bce"], history[-1]["mapper_bce"]
    if any(type(bce) not in (int, float) or not math.isfinite(bce) or bce < 0 for bce in (initial, final)):
        raise ValueError("MD validation Mapper BCE must be finite and nonnegative")
    validation = checkpoint["validation"]
    if (not validation or validation["step"] != final_step or validation["metrics"] != manifest.get("validation")
            or validation["metrics"]["mapper_bce"] != final):
        raise ValueError("MD final history Mapper BCE differs from the committed validation")
    initial_validation = checkpoint["initial_validation"]
    if not initial_validation or initial_validation["step"] != 0 or initial_validation["metrics"]["mapper_bce"] != initial:
        raise ValueError("MD step-0 history Mapper BCE differs from the committed validation")
    result = {"status": "completed", "formal_training": formal, "step": final_step, "variant": variant,
              "topology": topology, "training_seed": seed, "last_checkpoint_sha256": actual,
              "mapper_bce_initial": initial, "mapper_bce_final": final, "mapper_bce_tolerance": BCE_TOLERANCE,
              "bce_check_passed": final <= initial + BCE_TOLERANCE}
    if smoke:
        result.update(diagnostic=True, formal=False)
    if not result["bce_check_passed"]:
        reason = f"Mapper BCE at {final_step} ({final:.9g}) exceeds step 0 ({initial:.9g}) + {BCE_TOLERANCE:g}"
        if not report_bce_failure:
            raise ValueError(reason)
        result["bce_check_failure"] = reason
    if mcs != 9:
        result.update(mcs_index=mcs, layout_id=manifest["layout_id"])
    if mcs == 9 and variant in ("pdp", "cnn"):
        migration = manifest["kbest_validation"]
        if migration.get("det") != "kbest" or migration.get("llr_scale") != 1:
            raise ValueError("MD K-best validation contract differs")
        result["kbest_validation"] = {key: migration[key] for key in (
            "frames", "mapper_bce", "mapper_ber", "llr_saturation_rate", "per_ue")}
    if variant == "pdp":
        pdp = manifest["pdp"]
        if pdp.get("path") != "pdp.npz":
            raise ValueError("MD-PDP training artifact path differs")
        shards.verify_file(run, pdp["path"], pdp["sha256"])
        result["pdp"] = pdp | {"channel_mse_data_re_initial": initial_validation["metrics"]["channel_mse_data_re"],
                               "channel_mse_data_re_final": validation["metrics"]["channel_mse_data_re"]}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--md", type=Path, required=True, help="MD training output directory")
    parser.add_argument("--topology", choices=("u1r4", "u2r4"), required=True)
    parser.add_argument("--variant", choices=("cal", "pdp", "cnn"), required=True)
    parser.add_argument("--seed", type=int, choices=(42, 43), required=True)
    parser.add_argument("--mcs", type=int, choices=(9, 16, 22), default=9)
    parser.add_argument("--output", type=Path, help="Write a verification manifest to this directory")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--report-bce-failure", action="store_true",
                        help="Record a BCE check failure and allow the fixed-arm evaluation to continue")
    args = parser.parse_args()
    output = output_path(args.output, args.md) if args.output is not None else None
    try:
        result = check_md_training(args.md, args.topology, args.variant, args.seed, smoke=args.smoke,
                                   report_bce_failure=args.report_bce_failure, mcs=args.mcs)
    except (OSError, RuntimeError, TypeError, ValueError, KeyError) as exc:
        result = {"status": "failed", "reason": str(exc)}
    try:
        if output is not None:
            with shards.empty_output(output):
                if "pdp" in result:
                    pdp = result["pdp"]
                    copyfile(args.md / pdp["path"], output / pdp["path"])
                    shards.verify_file(output, pdp["path"], pdp["sha256"])
                shards.write_json(output / "manifest.json", result)
    except (OSError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return 1
    if result["status"] == "failed":
        print(result["reason"], file=sys.stderr)
        return 1
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
