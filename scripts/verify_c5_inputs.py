#!/usr/bin/env python3
"""Bind C5's read-only datasets and frozen results for one seed."""

import argparse
from pathlib import Path
import sys

from fm_receiver.data import shards
from fm_receiver.paths import output_path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import c4_common as c4, c5_common as c5  # noqa: E402
from scripts import analyze_c4 as analysis  # noqa: E402
from scripts.verify_c4_inputs import FrozenInputs, bind_c3_weight, check_receiver  # noqa: E402


def read_frozen_evaluations(seed, data, root=ROOT):
    paths = c5.frozen_evaluations(seed, root)
    columns = c5.frozen_columns(seed)
    runs = {}
    for name, directory in paths.items():
        slot = 7 if name == "slot7" else 0
        runs[name] = analysis.read_eval(directory, data[slot], columns[name], invariant=(c5.REFERENCES[slot],))
        check_receiver(runs[name].manifest, c5.REFERENCES[slot], c5.REFERENCE_SPECS[slot])
    for name in ("d1", "slot0"):
        analysis.verify_invariant(runs["baseline"], runs[name])
    return runs


def verify_frozen(seed, root=ROOT):
    store = FrozenInputs()
    formal = root / "results/runs/c4_formal"
    state = store.read(formal, "state.json")
    jobs = (c5.binding_name(seed), "testset_slot7_mcs22", "check_pairing_mcs22", f"e1_check_{seed}",
            *(f"eval_slot{slot}_mcs22_{seed}" for slot in c5.SLOTS))
    if (state["status"] != "completed" or state["formal"] is not True or state["smoke"] is not False
            or any(state["jobs"][job]["status"] != "completed" for job in jobs)):
        raise ValueError("C4 inputs must come from the completed formal run")

    binding_dir = c4.archive("c4_formal", c5.binding_name(seed), root)
    store.bind(binding_dir / "manifest.json")
    inherited = c4.read_binding(binding_dir, c5.GROUP, seed)
    for path, digest in inherited["artifacts"].items():
        relative = Path(path).resolve().relative_to(root.resolve())
        store.bind(root / relative, digest)

    data = {slot: c4.read_dataset(directory, (c4.SOURCE_CONFIG if slot == 0 else c4.TARGET_CONFIG)[c5.GROUP])
            for slot, directory in c5.datasets(root).items()}
    for slot, directory in c5.datasets(root).items():
        metadata, digest = data[slot]
        store.bind(directory / "manifest.json", digest)
        store.bind(directory / metadata["layout_file"], metadata["layout_sha256"])
    pairing = store.read(c4.archive("c4_formal", "check_pairing_mcs22", root))
    if c4.verify_pairing(pairing, data[0], data[7]) != "exact":
        raise ValueError("C5 requires the exact formal C4 pairing")

    weights = {"d1": bind_c3_weight(store, "d1", seed, root)}
    if weights["d1"] != inherited["weights"]["d1"]:
        raise ValueError("D1 checkpoint differs from the C4 binding")
    e1_directory = c4.archive("c4_formal", f"e1_check_{seed}", root)
    e1 = store.read(e1_directory)
    checked, weights["e1"] = c4.read_new_training(e1_directory, "e1", seed, smoke=False)
    if e1 != checked or weights["e1"] is None:
        raise ValueError("C5 requires the checked formal E1 endpoint")
    for name, digest in e1["files"].items():
        store.bind(e1_directory / name, digest)
    for weight in weights.values():
        if weight["layout_id"] != data[0][0]["layout_id"]:
            raise ValueError("Frozen endpoint disagrees with the source layout")

    paths = c5.frozen_evaluations(seed, root)
    for name, directory in paths.items():
        manifest = store.evaluation(directory, data[7 if name == "slot7" else 0])
        for entry in manifest["per_frame"]:
            path = shards.verify_file(directory, entry["path"], entry["sha256"])
            store.bind(path, entry["sha256"])
    runs = read_frozen_evaluations(seed, data, root)
    for arm, slot0 in (("d1", "d1"), ("e1", "slot0")):
        for slot, name in ((0, slot0), (7, "slot7")):
            analysis.verify_b1(runs[name], arm, weights[arm], slot=slot, source_layout=data[0][0]["layout_id"])
    for name in c5.DESCRIPTIVE:
        check_receiver(runs["baseline"].manifest, name, inherited["options"][name])
    for path, digest in store.digests.items():
        if shards.sha256(Path(path)) != digest:
            raise ValueError(f"Frozen input changed during verification: {path}")
    return {"kind": "c5_frozen_inputs", "status": "completed", "seed": seed, "pairing": "exact",
            "artifacts": {str(Path(path).relative_to(root)): digest for path, digest in store.digests.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=c5.SEEDS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        output = output_path(args.output, ROOT / "results/runs/c4_formal",
                             ROOT / "results/runs/c3_formal", ROOT / "results/runs/multi_mcs_formal")
        record = verify_frozen(args.seed)
        with shards.empty_output(output):
            shards.write_json(output / "manifest.json", record)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
