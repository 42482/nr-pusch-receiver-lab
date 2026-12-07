"""C5 coordinates and checked artifact readers."""

import hashlib
import json
from pathlib import Path

from fm_receiver.config import load_experiment
from fm_receiver.data import shards
from fm_receiver.jobs.graph import output_path as job_output

from scripts import c3_common as c3, c4_common as c4

ROOT = c4.ROOT
GROUP = "mcs22"
TOPOLOGY = "u2r4"
ARMS = ("f0", "f1")
SEEDS = c4.SEEDS
SLOTS = (0, 7)
TRAININGS = tuple((arm, seed) for arm in ARMS for seed in SEEDS)
CONTROLS = {"f0": "d1", "f1": "e1"}
DESCRIPTIVE = ("stats-kbest", "md-pdp")
REFERENCES = {0: c3.INVARIANT, 7: "b0"}
REFERENCE_SPECS = {0: c3.REFERENCE, 7: {"kind": "b0"}}
SMOKE_FRAMES = 16
FEATURE_POINT = ("tdl-a", 14.)
FEATURE_FRAMES = 64
SMOKE_POINTS = {0: (FEATURE_POINT, ("tdl-a", 20.), ("tdl-c300", 17.5), ("double-tdl", 17.5)),
                7: (FEATURE_POINT, ("tdl-a", 20.))}
MAIN_PIPELINE = "c5_mask"
FALLBACK_PIPELINE = "c5_mask_gate_fallback"
MAIN_RUN = Path("results/runs/c5_formal")
FEATURE_JOB = "check_c5_features"
ANALYSIS_JOB = "analyze_c5"
REPORT_JOB = "report"
QUALIFICATION_JOB = "check_c5_gate_failure"


def experiment_path(arm):
    return c3.EXPERIMENTS / "c5" / f"{arm}.toml"


def datasets(root=ROOT):
    return {0: c4.source_dataset(GROUP, root), 7: c4.archive("c4_formal", "testset_slot7_mcs22", root)}


def frozen_evaluations(seed, root=ROOT):
    return {"d1": c4.archive("c3_formal", f"eval_d_{seed}", root),
            "slot0": c4.archive("c4_formal", f"eval_slot0_mcs22_{seed}", root),
            "slot7": c4.archive("c4_formal", f"eval_slot7_mcs22_{seed}", root),
            "baseline": c4.frozen_baseline(GROUP, seed, root)}


def frozen_columns(seed):
    return {"d1": {"topology": TOPOLOGY, "training_seed": seed, "mcs_index": 22},
            "baseline": {"topology": TOPOLOGY, "training_seed": seed, "mcs_index": 22},
            **{f"slot{slot}": {"group": GROUP, "slot": slot, "training_seed": seed} for slot in SLOTS}}


def binding_name(seed):
    return f"import_frozen_mcs22_{seed}"


def training_name(arm, seed, stage="check"):
    return f"{arm}_{stage}_{seed}"


def evaluation_name(arm, seed, slot):
    return f"eval_{arm}_slot{slot}_{seed}"


def training_names(arm, seed):
    return {*(training_name(arm, seed, stage) for stage in ("gate", "train", "check")),
            *(evaluation_name(arm, seed, slot) for slot in SLOTS)}


def analysis_inputs(main_run, failed=()):
    """Return the outputs the analysis must consume, excluding gate-blocked branches."""
    names = [FEATURE_JOB, *(binding_name(seed) for seed in SEEDS)]
    stopped = set(failed)
    for arm, seed in TRAININGS:
        if (arm, seed) not in stopped:
            names.extend([training_name(arm, seed), *(evaluation_name(arm, seed, slot) for slot in SLOTS)])
    return {name: job_output(main_run, name) for name in names}


def report_inputs(main_run, failed=(), root=ROOT):
    stopped = set(failed)
    return ([job_output(main_run, evaluation_name(arm, seed, slot))
             for arm, seed in TRAININGS if (arm, seed) not in stopped for slot in SLOTS]
            or [frozen_evaluations(seed, root)["slot0"] for seed in SEEDS])


def read_binding(directory, seed, *, root=ROOT):
    binding = shards.read_json(directory / "manifest.json")
    if (binding["kind"], binding["status"], binding["seed"], binding["pairing"]) != (
            "c5_frozen_inputs", "completed", seed, "exact"):
        raise ValueError(f"Invalid C5 frozen input binding for seed {seed}")
    artifacts = binding["artifacts"]
    data_paths, evaluation_paths = datasets(root).values(), frozen_evaluations(seed, root).values()
    required = {p / "manifest.json" for p in (*data_paths, *evaluation_paths)}
    required.update(p / "metrics.json" for p in evaluation_paths)
    required.update((root / "results/runs/c4_formal/state.json",
                     c4.archive("c4_formal", binding_name(seed), root) / "manifest.json",
                     c4.archive("c4_formal", "check_pairing_mcs22", root) / "manifest.json",
                     c4.archive("c3_formal", f"d1_check_{seed}", root) / "manifest.json",
                     c4.archive("c4_formal", f"e1_check_{seed}", root) / "manifest.json"))
    if not {str(p.relative_to(root)) for p in required} <= artifacts.keys():
        raise ValueError("C5 binding is missing a required frozen input")
    for relative, digest in artifacts.items():
        shards.verify_file(root, relative, digest)
    for p in data_paths:
        manifest = shards.read_json(p / "manifest.json")
        if artifacts.get(str((p / manifest["layout_file"]).relative_to(root))) != manifest["layout_sha256"]:
            raise ValueError("C5 binding is missing the frozen resource layout")
    for p in evaluation_paths:
        for entry in shards.read_json(p / "manifest.json")["per_frame"]:
            relative = (p / entry["path"]).relative_to(root)
            if artifacts.get(str(relative)) != entry["sha256"]:
                raise ValueError("C5 binding is missing a frozen per-frame file")
    return binding


def dataset_digest(binding, slot, root=ROOT):
    name = (datasets(root)[slot] / "manifest.json").relative_to(root)
    return binding["artifacts"][str(name)]


def read_training(directory, arm, seed, *, smoke):
    experiment, _ = load_experiment(experiment_path(arm))
    return read_staged_training(directory, arm, seed, smoke=smoke, experiment=experiment)


def read_staged_training(directory, arm, seed, *, smoke, experiment):
    path = directory / "manifest.json"
    digest = shards.sha256(path)
    record, weight = c4.read_new_training(directory, arm, seed, smoke=smoke, experiment=experiment)
    if shards.sha256(path) != digest:
        raise ValueError("Training check changed during validation")
    source_digest = record["training_manifest_sha256"]
    training_manifest = shards.read_json(shards.verify_file(directory, "training_manifest.json", source_digest))
    if (record["files"].get("training_manifest.json") != source_digest
            or training_manifest["signature"] != record["signature"]
            or training_manifest["step"] != record["step"]
            or training_manifest["status"] != ("failed" if weight is None else "completed")
            or training_manifest.get("instability") != record["instability"]
            or record["signature"]["model_config"]["outer"] != json.loads(json.dumps(experiment.model.outer.to_dict()))):
        study = experiment.label.split("_", 1)[0].upper()
        raise ValueError(f"{study} staged training record differs for {arm}, seed {seed}")
    if weight is None and record["history_path"] is not None:
        history = record["history_path"]
        shards.verify_file(directory, history, record["files"][history])
    return record, weight, digest


def evaluation_columns(arm, seed, slot, check_digest, *, nonfinite):
    columns = {"group": GROUP, "arm": arm, "slot": slot, "training_seed": seed,
               "training_check_sha256": check_digest}
    if nonfinite:
        columns["candidate_missing"] = "nonfinite"
    return columns


def read_feature_check(directory, bindings):
    path = directory / "manifest.json"
    data = path.read_bytes()
    record = json.loads(data)
    if (record["kind"] != "c5_feature_check" or record["status"] != "completed"
            or record["point"] != list(FEATURE_POINT) or record["frames"] != FEATURE_FRAMES
            or set(record["arms"]) != set(ARMS)
            or any(record["dataset_sha256"] != {str(slot): dataset_digest(binding, slot) for slot in SLOTS}
                   for binding in bindings)):
        raise ValueError("Feature check does not certify the C5 data and arms")
    return hashlib.sha256(data).hexdigest()
