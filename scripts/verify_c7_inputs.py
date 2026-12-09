#!/usr/bin/env python3
"""Verify and bind the frozen C7 evaluations and their checkpoint identities."""

import argparse
from pathlib import Path
import sys

from fm_receiver.data import shards
from fm_receiver.paths import output_path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import analyze_c4 as analysis, c4_common as c4, c6_common as c6, c7_common as c7  # noqa: E402
from scripts.verify_c4_inputs import FrozenInputs, bind_c3_weight, check_receiver  # noqa: E402
from scripts.verify_c6_inputs import bind_m5_weight  # noqa: E402


def read_frozen_evaluations(seed, data, root=ROOT, *, weights):
    runs = {}
    for name, directory in c7.frozen_evaluations(seed, root).items():
        role = c7.FROZEN_ROLES[name]
        reference = c7.REFERENCES[role]
        has_reference = name in c7.FROZEN_REFERENCES[role]
        if name.startswith("g0_"):
            columns = c6.evaluation_columns("g0", seed, role, weights["g0"]["check_sha256"], nonfinite=False)
        elif name in ("slot0", "slot7"):
            columns = {"group": c7.TOPOLOGY, "slot": c7.SLOTS[role], "training_seed": seed}
        else:
            columns = {"topology": c7.TOPOLOGY}
            if name != "c2_base":
                columns["training_seed"] = seed
        runs[name] = analysis.read_eval(directory, data[role], columns, invariant=(reference,) if has_reference else (),
                                        points=c7.frozen_points(name, data[role][0]))
        if has_reference:
            check_receiver(runs[name].manifest, reference, c7.REFERENCE_SPECS[role])
            if runs[name].names[0] != reference:
                raise ValueError(f"Frozen consistency receiver is not first in {name}")

    for name in ("slot0", "g0_b", "a2_b"):
        analysis.verify_invariant(runs["b"], runs[name])
    analysis.verify_invariant(runs["slot7"], runs["g0_pilot7"])
    analysis.verify_invariant(runs["c2_base"], runs["g0_c2"], reference="b0", arm="b0")
    analysis.same_inputs(runs["slot7"], runs["pilot7"])
    analysis.same_inputs(runs["c2_base"], runs["c2_neural"])

    layout = data["b"][0]["layout_id"]
    for group, controls in c7.CURVE_SOURCES.items():
        slot = c7.SLOTS[c7.GROUP_ROLES[group]]
        for arm, (name, column) in controls.items():
            analysis.verify_b1(runs[name], column, weights[arm], slot=slot, source_layout=layout)
    return runs


def verify_frozen(seed, root=ROOT):
    store = FrozenInputs()
    states = {}
    for run, job in c7.frozen_archives(seed):
        if run not in states:
            states[run] = store.read(root / "results/runs" / run, "state.json")
        state = states[run]
        if (state["status"], state["formal"], state["smoke"], state["jobs"][job]["status"]) != (
                "completed", True, False, "completed"):
            raise ValueError(f"C7 input is outside a completed formal run: {run}/{job}")

    data = {}
    for role, path in c7.datasets(root).items():
        metadata, digest = data[role] = c4.read_dataset(path, c7.DATASET_CONFIGS[role])
        if len(c7.formal_points(role, metadata)) != {"b": 99, "pilot7": 33, "c2": 84}[role]:
            raise ValueError(f"Unexpected C7 coverage for {role}")
        store.bind(path / "manifest.json", digest)
        store.bind(path / metadata["layout_file"], metadata["layout_sha256"])
    pairing = store.read(c4.archive(*c7.PAIRING_JOB, root=root))
    if c4.verify_pairing(pairing, data["b"], data["pilot7"], legacy=True) != "exact":
        raise ValueError("C7 requires the exact C3 pairing record")
    layout = data["b"][0]["layout_id"]
    if (data["c2"][0]["layout_id"] != layout or data["c2"][1] == data["b"][1]
            or data["c2"][0]["testset"]["seed_base"] == data["b"][0]["testset"]["seed_base"]):
        raise ValueError("C2 must use the source layout and a separate frozen draw")

    paths = {name: c4.archive(*job, root=root) for name, job in c7.weight_jobs(seed).items()}
    g0_check = paths["g0_check"]
    record = store.read(g0_check)
    checked, g0, digest = c6.read_training(g0_check, "g0", seed, smoke=False)
    if record != checked or g0 is None:
        raise ValueError("C7 requires the checked formal G0 endpoint")
    store.bind(g0_check / "manifest.json", digest)
    for name, sha in checked["files"].items():
        store.bind(g0_check / name, sha)
    weights = {"a0": bind_m5_weight(store, seed, layout, paths, root),
               "a2": bind_c3_weight(store, "a2", seed, root), "g0": g0 | {"check_sha256": digest}}
    if any(weight["layout_id"] != layout for weight in weights.values()):
        raise ValueError("C7 frozen checkpoint layout differs")
    for name, path in c7.frozen_evaluations(seed, root).items():
        manifest = store.evaluation(path, data[c7.FROZEN_ROLES[name]])
        for entry in manifest["per_frame"]:
            store.bind(shards.verify_file(path, entry["path"], entry["sha256"]), entry["sha256"])
    read_frozen_evaluations(seed, data, root, weights=weights)
    for path, digest in store.digests.items():
        if shards.sha256(Path(path)) != digest:
            raise ValueError(f"Frozen C7 input changed during verification: {Path(path).name}")
    return {"kind": "c7_frozen_inputs", "status": "completed", "seed": seed, "pairing": "exact",
            "weights": {arm: weight | {"path": str(Path(weight["path"]).relative_to(root))}
                        for arm, weight in weights.items()},
            "artifacts": {str(Path(path).relative_to(root)): digest for path, digest in store.digests.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=c7.SEEDS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        output = output_path(args.output, *(ROOT / "results/runs" / run
                                            for run, _ in set(c7.frozen_archives(args.seed))))
        record = verify_frozen(args.seed)
        with shards.empty_output(output):
            shards.write_json(output / "manifest.json", record)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
