#!/usr/bin/env python3
"""Check the main run's complete set of C4 pairing records before independent fallback."""

import argparse
import math
from pathlib import Path
import sys

from fm_receiver.data import shards
from fm_receiver.paths import output_path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.check_c3_pairing import INPUT_CHECKS, NUMERIC, TOLERANCE  # noqa: E402

GROUPS = {"u1r4": (1, 9, 107_000_000), "mcs22": (2, 22, 111_000_000)}


def check_fallback(main_run, pairs, selected):
    if set(pairs) != GROUPS.keys() or not selected or set(selected) - GROUPS.keys():
        raise ValueError("Supply both main-run pairings and select at least one C4 fallback group")
    main_run = main_run.resolve(strict=True)
    eligible, records = set(), {}
    for group, (job, source, target) in pairs.items():
        path = (main_run / "jobs" / job / "output" / "manifest.json").resolve()
        if Path(job).name != job or not path.is_relative_to(main_run / "jobs"):
            raise ValueError("Pairing job must identify an output inside the main run")
        if not target.resolve().is_relative_to(main_run / "jobs"):
            raise ValueError("Target dataset must come from the main run")
        digest = shards.sha256(path)
        record = shards.read_json(path)
        users, mcs, seed = GROUPS[group]
        bindings = {}
        for role, dataset, slot in (("source", source, 0), ("target", target, 7)):
            sha256 = shards.sha256(dataset / "manifest.json")
            metadata = shards.read_manifest(dataset)
            system = metadata["system_config"]["system"]
            if (record.get(f"{role}_dataset_sha256") != sha256
                    or record.get(role, {}).get("layout_id") != metadata["layout_id"]
                    or (system["num_tx"], system["num_rx_ant"], system["mcs_index"], system["slot_number"])
                    != (users, 4, mcs, slot)):
                raise ValueError(f"{group} {role} pairing dataset binding differs")
            bindings[f"{role}_dataset_sha256"] = sha256
        if (record.get("kind") != "c4_pairing_check" or record.get("status") != "completed"
                or record.get("smoke") is not False or record.get("relative_tolerance") != TOLERANCE
                or record.get("pilot_support_equal") is not True or record.get("pilot_values_differ") is not True
                or any(record.get("checks", {}).get(key) is not True for key in INPUT_CHECKS)):
            raise ValueError(f"{group} did not pass formal pairing input checks")
        expected_points = [{"channel": p["channel"], "snr_db": p["snr_db"], "seed": p["seed"],
                            "first_frame_id": p["first_frame_id"],
                            "frames": metadata["testset"]["frames_per_point"]} for p in metadata["points"]]
        if (record.get("points") != expected_points
                or record.get("checked_frames") != sum(p["frames"] for p in expected_points)):
            raise ValueError(f"{group} pairing record does not cover the target testset")
        differences = [record["differences"][key]["max_rel"] for key in NUMERIC]
        if any(not math.isfinite(value) or value < 0 for value in differences):
            raise ValueError(f"{group} pairing has invalid numerical differences")
        worst = max(differences)
        if record.get("pairing") == "failed" and record.get("failure_kind") == "numeric" and worst > TOLERANCE:
            eligible.add(group)
        elif (record.get("failure_kind") is not None or not 0 <= worst <= TOLERANCE
              or record.get("pairing") != ("exact" if worst == 0 else "numerically_equivalent")):
            raise ValueError(f"{group} pairing has an input error or inconsistent failure record")
        records[group] = bindings | {"pairing_manifest_sha256": digest, "independent_seed_base": seed}
    if eligible != set(selected):
        raise ValueError(f"Selected groups {sorted(selected)} differ from eligible groups {sorted(eligible)}")
    return {"status": "completed", "kind": "c4_fallback_qualification",
            "selected": sorted(eligible), "groups": records}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-run", type=Path, required=True)
    parser.add_argument("--pair", nargs=4, action="append", required=True, metavar=("GROUP", "JOB", "SOURCE", "TARGET"))
    parser.add_argument("--select", action="append", choices=GROUPS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pairs = {group: (job, Path(source), Path(target)) for group, job, source, target in args.pair}
    try:
        if len(pairs) != len(args.pair) or len(set(args.select)) != len(args.select):
            raise ValueError("Specify each pairing and selected group only once")
        output = output_path(args.output, args.main_run, *(p for _, a, b in pairs.values() for p in (a, b)))
        record = check_fallback(args.main_run, pairs, args.select)
        with shards.empty_output(output):
            shards.write_json(output / "manifest.json", record)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
