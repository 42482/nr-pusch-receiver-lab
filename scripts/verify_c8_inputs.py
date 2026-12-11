#!/usr/bin/env python3
"""Verify and bind the frozen original, masked LS and H0 evaluations for C8."""

import argparse
from pathlib import Path
import sys

from fm_receiver.data import shards
from fm_receiver.paths import output_path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import analyze_c4 as analysis, c4_common as c4, c6_common as c6, c7_common as c7  # noqa: E402
from scripts import c8_common as c8  # noqa: E402
from scripts.verify_c4_inputs import FrozenInputs, check_receiver  # noqa: E402
from scripts.verify_c6_inputs import bind_c2_weights, bind_completed_jobs, bind_datasets, bind_evaluations  # noqa: E402


def read_frozen_evaluations(seed, data, root=ROOT, *, weights):
    runs = {}
    layout = data["b"][0]["layout_id"]
    for name, directory in c8.frozen_evaluations(seed, root).items():
        role = c8.FROZEN_ROLES[name]
        reference = c8.REFERENCES[role]
        invariant = (reference,) if name in c8.FROZEN_REFERENCES[role] else ()
        points = c8.frozen_points(name, data[role][0])
        spec = c8.ARCHIVED_MASKED.get(name)
        if spec:
            arm = spec[0]
            columns = c6.evaluation_columns(arm, seed, role, weights[arm]["check_sha256"], nonfinite=False)
        elif name in ("slot0", "slot7"):
            columns = {"group": c8.TOPOLOGY, "slot": c8.SLOTS[role], "training_seed": seed}
        else:
            columns = {"topology": c8.TOPOLOGY}
            if name == "c2_neural":
                columns["training_seed"] = seed
        expected_count = 132 if name in ("c2_base", "c2_neural") else 84 if role == "c2" else 33
        if len(points) != expected_count:
            raise ValueError(f"Unexpected C8 archive point set for {name}")
        run = runs[name] = analysis.read_eval(directory, data[role], columns, invariant=invariant, points=points)
        if invariant:
            check_receiver(run.manifest, reference, c8.REFERENCE_SPECS[role])
            if run.names[0] != reference:
                raise ValueError(f"Frozen consistency receiver is not first in {name}")
        if spec:
            logical = c6.logical_names(arm)
            if tuple(run.names) != (reference, *logical):
                raise ValueError(f"Frozen receiver order or coverage differs for {name}")
            kind = c6.receiver_kind(arm)
            for index, column in enumerate(logical, 1):
                analysis.verify_b1(run, column, weights[arm], slot=c8.SLOTS[role], source_layout=layout,
                                   kind=kind, round_index=index if kind == "b1-turbo" else None, trajectory=arm)
        elif name in c8.ORIGINAL_SOURCES.values():
            analysis.verify_b1(run, "b1mob", weights["b1mob"], slot=c8.SLOTS[role], source_layout=layout)
            for index, column in enumerate(c4.TURBO_ROUNDS, 1):
                analysis.verify_b1(run, column, weights["b1t"], slot=c8.SLOTS[role],
                                   source_layout=layout, kind="b1-turbo", round_index=index)
    analysis.same_inputs(runs["c2_base"], runs["c2_neural"])
    for role, (source, *masked) in c8.FROZEN_REFERENCES.items():
        reference = c8.REFERENCES[role]
        for name in masked:
            analysis.verify_invariant(runs[source], runs[name], reference=reference, arm=reference)
    return runs


def verify_frozen(seed, root=ROOT):
    store = FrozenInputs()
    bind_completed_jobs(store, c8.frozen_archives(seed), root, label="C8")
    data = bind_datasets(store, root, study=c8, label="C8")
    layout = data["b"][0]["layout_id"]
    paths = {name: c4.archive(*job, root=root) for name, job in c8.weight_jobs(seed).items()}
    _, weights = bind_c2_weights(store, seed, layout, paths)
    for arm, study in (("g1", c6), ("g2", c6), ("h0", c7)):
        directory = paths[f"{arm}_check"]
        record, weight, digest = study.read_training(directory, arm, seed, smoke=False)
        if weight is None or weight["layout_id"] != layout:
            raise ValueError(f"C8 requires the checked {arm} endpoint")
        store.bind(directory / "manifest.json", digest)
        for file, sha in record["files"].items():
            store.bind(directory / file, sha)
        weights[arm] = weight | {"check_sha256": digest}
    bind_evaluations(store, seed, data, root, study=c8, round_diagnostics=True)
    read_frozen_evaluations(seed, data, root, weights=weights)
    for path, digest in store.digests.items():
        if shards.sha256(Path(path)) != digest:
            raise ValueError(f"Frozen C8 input changed during verification: {Path(path).name}")
    return {"kind": "c8_frozen_inputs", "status": "completed", "seed": seed, "pairing": "exact",
            "weights": {arm: weight | {"path": str(Path(weight["path"]).relative_to(root))}
                        for arm, weight in weights.items()},
            "artifacts": {str(Path(path).relative_to(root)): sha for path, sha in store.digests.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=c8.SEEDS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        output = output_path(args.output, *(ROOT / "results/runs" / run
                                            for run, _ in set(c8.frozen_archives(args.seed))))
        record = verify_frozen(args.seed)
        with shards.empty_output(output):
            shards.write_json(output / "manifest.json", record)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
