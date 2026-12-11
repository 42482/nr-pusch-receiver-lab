#!/usr/bin/env python3
"""Bind and verify the archived C6 data, training identities and evaluations."""

import argparse
from pathlib import Path
import sys

from fm_receiver.config import load_experiment
from fm_receiver.data import shards
from fm_receiver.models.outer import feedback_contract
from fm_receiver.paths import output_path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import analyze_c4 as analysis, c4_common as c4, c6_common as c6  # noqa: E402
from scripts.verify_c4_inputs import FrozenInputs, bind_c3_weight, check_formal, check_receiver  # noqa: E402


def read_frozen_evaluations(seed, data, root=ROOT):
    columns = {"topology": c6.TOPOLOGY, "training_seed": seed}
    runs = {}
    for name, directory in c6.frozen_evaluations(seed, root).items():
        role = c6.FROZEN_ROLES[name]
        metadata, _ = data[role]
        if name in ("slot0", "slot7"):
            labels = {"group": c6.TOPOLOGY, "slot": c6.SLOTS[role], "training_seed": seed}
            points = c6.formal_points(role, metadata)
        else:
            labels = {"topology": c6.TOPOLOGY} if name == "c2_base" else columns
            points = None
        invariant = (c6.REFERENCES[role],) if name in ("b", *c6.FROZEN_REFERENCES.values()) else ()
        runs[name] = analysis.read_eval(directory, data[role], labels, invariant=invariant, points=points)
        if invariant:
            check_receiver(runs[name].manifest, invariant[0], c6.REFERENCE_SPECS[role])
            if runs[name].names[0] != invariant[0]:
                raise ValueError(f"Frozen consistency receiver is not first in {name}")
    analysis.verify_invariant(runs["b"], runs["slot0"])
    analysis.same_inputs(runs["pilot7"], runs["slot7"])
    analysis.same_inputs(runs["c2_base"], runs["c2_neural"])
    return runs


def bind_m5_weight(store, seed, layout, paths, root):
    m5 = store.read(paths["m5_check"])
    check_formal(m5, seed)
    digest = m5["b1_last_sha256"]
    origin = store.read(paths["m5_train"])
    origin_sha = store.digests[str(paths["m5_train"] / "manifest.json")]
    if (m5["topology"] != c6.TOPOLOGY or
            (origin["status"], origin["formal_training"], origin["seed"], origin["step"], origin["layout_id"],
             origin["last_checkpoint_sha256"]) != ("completed", True, seed, 40000, layout, digest)):
        raise ValueError("M5 training identity differs")
    weight = store.weights(paths["m5_train"] / "last.pt", digest, layout)
    for name in ("b_import", "c2_import"):
        directory = paths[name]
        imported = store.read(directory)
        check_formal(imported, seed)
        files = imported["files"]
        if (imported["topology"] != c6.TOPOLOGY or imported["b1_last_sha256"] != digest
                or files["b1/last.pt"] != digest or files["b1/manifest.json"] != origin_sha
                or store.read(directory, "train_check.json", files["train_check.json"]) != m5):
            raise ValueError(f"M5 source does not match its {name} copy")
        store.bind(directory / "b1/last.pt", digest)
        store.bind(directory / "b1/manifest.json", origin_sha)
    copied = bind_c3_weight(store, "a0", seed, root)
    c3_manifest = store.read(paths["c3_import"])
    source_manifest = c3_manifest["training_manifest_sha256"]
    if ((copied["sha256"], copied["layout_id"]) != (digest, layout)
            or source_manifest != origin_sha or c3_manifest["files"]["training/manifest.json"] != origin_sha):
        raise ValueError("C3 A0 does not descend from the checked M5 checkpoint")
    store.bind(paths["c3_import"] / "training/manifest.json", origin_sha)
    return weight


def bind_weights(store, seed, layout, root):
    paths = {name: c4.archive(*job, root=root) for name, job in c6.weight_jobs(seed).items()}
    weights = {"b1": bind_m5_weight(store, seed, layout, paths, root)}
    inherited, controls = bind_c2_weights(store, seed, layout, paths)
    if (inherited["weights"]["a0"]["sha256"], inherited["weights"]["a0"]["layout_id"]) != (
            weights["b1"]["sha256"], layout):
        raise ValueError("C4 A0 differs from the M5 checkpoint")
    return weights | controls


def bind_c2_weights(store, seed, layout, paths):
    inherited = store.read(paths["c4_binding"])
    if (inherited["kind"], inherited["status"], inherited["group"], inherited["seed"]) != (
            "c4_frozen_inputs", "completed", c6.TOPOLOGY, seed):
        raise ValueError("C4 control binding differs")
    weights = {}
    for variant, arm in (("mob", "b1mob"), ("turbo", "b1t")):
        check_dir, train_dir = paths[f"{variant}_check"], paths[f"{variant}_train"]
        checked = store.read(check_dir)
        check_formal(checked, seed)
        trained = store.read(train_dir)
        experiment, _ = load_experiment(c4.experiment_path(arm))
        contract = feedback_contract(experiment.model.outer)
        digest = checked["last_checkpoint_sha256"]
        if ((checked["label"], checked["layout_id"], checked["feedback_contract"]) !=
                (experiment.label, layout, contract)
                or (trained["status"], trained["formal_training"], trained["step"], trained["seed"],
                    trained["label"], trained["layout_id"], trained.get("feedback_contract"),
                    trained["last_checkpoint_sha256"]) !=
                ("completed", True, 40000, seed, experiment.label, layout, contract, digest)
                or (inherited["weights"][arm]["sha256"], inherited["weights"][arm]["layout_id"]) !=
                (digest, layout)):
            raise ValueError(f"C2 or C4 checkpoint identity differs for {arm}")
        weights[arm] = store.weights(train_dir / "last.pt", digest, layout)
        store.bind(check_dir / "history.jsonl", checked["validation_history_sha256"])
        store.bind(train_dir / "history.jsonl", checked["validation_history_sha256"])
    return inherited, weights


def bind_completed_jobs(store, archives, root, *, label):
    states = {}
    for run, job in archives:
        if run not in states:
            states[run] = store.read(root / "results/runs" / run, "state.json")
        state = states[run]
        if (state["status"], state["formal"], state["smoke"], state["jobs"][job]["status"]) != (
                "completed", True, False, "completed"):
            raise ValueError(f"{label} input is not part of a completed formal run: {run}/{job}")


def bind_datasets(store, root, *, study, label):
    data = {}
    for role, path in study.datasets(root).items():
        metadata, digest = data[role] = c4.read_dataset(path, study.DATASET_CONFIGS[role])
        if len(study.formal_points(role, metadata)) != (84 if role == "c2" else 33):
            raise ValueError(f"Unexpected {label} coverage for {role}")
        store.bind(path / "manifest.json", digest)
        store.bind(path / metadata["layout_file"], metadata["layout_sha256"])
    pairing = store.read(c4.archive(*study.PAIRING_JOB, root=root))
    if c4.verify_pairing(pairing, data["b"], data["pilot7"], legacy=True) != "exact":
        raise ValueError(f"{label} requires the exact C3 pairing record")
    if (data["c2"][0]["layout_id"] != data["b"][0]["layout_id"] or data["c2"][1] == data["b"][1]
            or data["c2"][0]["testset"]["seed_base"] == data["b"][0]["testset"]["seed_base"]):
        raise ValueError("C2 must use the source layout and a separate frozen draw")
    return data


def bind_evaluations(store, seed, data, root, *, study, round_diagnostics=False):
    for name, path in study.frozen_evaluations(seed, root).items():
        manifest = store.evaluation(path, data[study.FROZEN_ROLES[name]])
        for entry in c6.frame_files(manifest, round_diagnostics=round_diagnostics):
            store.bind(shards.verify_file(path, entry["path"], entry["sha256"]), entry["sha256"])


def verify_frozen(seed, root=ROOT):
    store = FrozenInputs()
    bind_completed_jobs(store, c6.frozen_archives(seed), root, label="C6")
    data = bind_datasets(store, root, study=c6, label="C6")
    layout = data["b"][0]["layout_id"]
    weights = bind_weights(store, seed, layout, root)
    bind_evaluations(store, seed, data, root, study=c6)
    runs = read_frozen_evaluations(seed, data, root)
    for name, column, slot in (("b", "b1", 0), ("c2_neural", "b1", 0), ("pilot7", "a0", 7)):
        analysis.verify_b1(runs[name], column, weights["b1"], slot=slot, source_layout=layout)
    for name, slot in (("slot0", 0), ("slot7", 7), ("c2_neural", 0)):
        analysis.verify_b1(runs[name], "b1mob", weights["b1mob"], slot=slot, source_layout=layout)
        for index, column in enumerate(c4.TURBO_ROUNDS, 1):
            analysis.verify_b1(runs[name], column, weights["b1t"], slot=slot,
                               source_layout=layout, kind="b1-turbo", round_index=index)
    for path, digest in store.digests.items():
        if shards.sha256(Path(path)) != digest:
            raise ValueError(f"Frozen C6 input changed during verification: {path}")
    return {"kind": "c6_frozen_inputs", "status": "completed", "seed": seed, "pairing": "exact",
            "artifacts": {str(Path(path).relative_to(root)): digest for path, digest in store.digests.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=c6.SEEDS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        output = output_path(args.output, *(ROOT / "results/runs" / run
                                            for run, _ in set(c6.frozen_archives(args.seed))))
        record = verify_frozen(args.seed)
        with shards.empty_output(output):
            shards.write_json(output / "manifest.json", record)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
