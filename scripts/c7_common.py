"""Coordinates, sources and verified artifact paths for C7."""

import hashlib
import json
from pathlib import Path

from fm_receiver.config import load_experiment
from fm_receiver.jobs.graph import output_path as job_output

from scripts import c3_common as c3, c4_common as c4, c6_common as c6
from scripts.c5_common import read_staged_training, training_name as training_name

ROOT = c6.ROOT
TOPOLOGY = c6.TOPOLOGY
SEEDS = c6.SEEDS
ARMS = ("h0",)
TRAININGS = tuple(("h0", seed) for seed in SEEDS)
ROLES = c6.ROLES
SLOTS = c6.SLOTS
REFERENCES = c6.REFERENCES
REFERENCE_SPECS = c6.REFERENCE_SPECS
DATASET_JOBS = c6.DATASET_JOBS
DATASET_CONFIGS = c6.DATASET_CONFIGS
PAIRING_JOB = c6.PAIRING_JOB
SMOKE_FRAMES = c6.SMOKE_FRAMES
FEATURE_POINT = c6.FEATURE_POINT
FEATURE_FRAMES = c6.FEATURE_FRAMES
SMOKE_POINTS = c6.SMOKE_POINTS | {"b": (*c6.SMOKE_POINTS["b"], ("tdl-c300", 4.), ("double-tdl", 8.))}
MAIN_PIPELINE = "c7_rawmask9"
FALLBACK_PIPELINE = "c7_rawmask9_gate_fallback"
MAIN_RUN = Path("results/runs/c7_formal")
FEATURE_JOB = "check_c7_features"
ANALYSIS_JOB = "analyze_c7"
REPORT_JOB = "report"
QUALIFICATION_JOB = "check_c7_gate_failure"

datasets = c6.datasets
binding_name = c6.binding_name
evaluation_name = c6.evaluation_name
logical_names = c6.logical_names
receiver_kind = c6.receiver_kind
training_names = c6.training_names
dataset_digest = c6.dataset_digest
evaluation_columns = c6.evaluation_columns

FROZEN_ROLES = c6.FROZEN_ROLES | {"a2_b": "b", **{f"g0_{role}": role for role in ROLES}}
FROZEN_REFERENCES = {
    "b": ("b", "a2_b", "slot0", "g0_b"),
    "pilot7": ("slot7", "g0_pilot7"),
    "c2": ("c2_base", "g0_c2"),
}
TDL_A_SOURCES = {"slot0", "slot7", "g0_b", "g0_pilot7"}

GROUP_ROLES = {"b/tdl-a": "b", "b/other": "b", "pilot7": "pilot7", "c2": "c2"}
B_CONTROLS = {"a0": ("b", "b1"), "a2": ("a2_b", "a2")}
CURVE_SOURCES = {
    "b/tdl-a": B_CONTROLS | {"g0": ("g0_b", "g0")},
    "b/other": B_CONTROLS,
    "pilot7": {"a0": ("pilot7", "a0"), "a2": ("pilot7", "a2"), "g0": ("g0_pilot7", "g0")},
    "c2": {"a0": ("c2_neural", "b1"), "g0": ("g0_c2", "g0")},
}
FEATURE_ASSERTIONS = ("raw_ls_before_scale", "scale_only_normalization", "masked_pilot_y",
                      "paired_y", "paired_scale2", "paired_noise", "unmasked_pilot_y")


def experiment_path(arm):
    return c3.EXPERIMENTS / "c7" / f"{arm}.toml"


def formal_points(role, metadata):
    if role == "c2":
        return c6.formal_points(role, metadata)
    return tuple((row["channel"], row["snr_db"]) for row in metadata["points"])


def frozen_points(source, metadata):
    if source in TDL_A_SOURCES:
        return tuple((row["channel"], row["snr_db"]) for row in metadata["points"] if row["channel"] == "tdl-a")
    if source == "g0_c2":
        return formal_points("c2", metadata)
    return tuple((row["channel"], row["snr_db"]) for row in metadata["points"])


def group_points(group, points):
    if group == "b/tdl-a":
        return tuple(point for point in points if point[0] == "tdl-a")
    if group == "b/other":
        return tuple(point for point in points if point[0] != "tdl-a")
    return tuple(points)


def frozen_jobs(seed):
    return c6.frozen_jobs(seed) | {
        "a2_b": ("c3_formal", f"eval_a_{seed}"),
        **{f"g0_{role}": ("c6_formal", evaluation_name("g0", seed, role)) for role in ROLES},
    }


def frozen_evaluations(seed, root=ROOT):
    return {name: c4.archive(*job, root=root) for name, job in frozen_jobs(seed).items()}


def weight_jobs(seed):
    m5 = c6.weight_jobs(seed)
    return {name: m5[name] for name in ("m5_check", "m5_train", "b_import", "c2_import", "c3_import")} | {
        "a2_check": ("c3_formal", training_name("a2", seed)),
        "g0_check": ("c6_formal", training_name("g0", seed)),
    }


def frozen_archives(seed):
    return (*DATASET_JOBS.values(), PAIRING_JOB, *frozen_jobs(seed).values(), *weight_jobs(seed).values())


def read_binding(directory, seed, *, root=ROOT):
    paths = {name: c4.archive(*job, root=root) for name, job in weight_jobs(seed).items()}
    files = [
        paths[name] / file
        for name, names in {
            "m5_train": ("last.pt",),
            "b_import": ("b1/last.pt", "b1/manifest.json", "train_check.json"),
            "c2_import": ("b1/last.pt", "b1/manifest.json", "train_check.json"),
            "c3_import": ("training/last.pt", "training/manifest.json"),
            "a2_check": ("last.pt",),
            "g0_check": ("last.pt", "training_manifest.json", "history.jsonl"),
        }.items()
        for file in names
    ]
    binding = c6.read_frozen_binding(
        directory, seed, "c7_frozen_inputs", root=root, archives=frozen_archives(seed),
        data_paths=datasets(root).values(), evaluations=frozen_evaluations(seed, root).values(), files=files,
    )
    artifacts = binding["artifacts"]
    weights = binding["weights"]
    layout = json.loads((datasets(root)["b"] / "manifest.json").read_bytes())["layout_id"]
    for arm, job in (("a0", "m5_train"), ("a2", "a2_check"), ("g0", "g0_check")):
        path = str((paths[job] / "last.pt").relative_to(root))
        if (weights[arm]["path"], weights[arm]["sha256"], weights[arm]["layout_id"]) != (path, artifacts[path], layout):
            raise ValueError(f"C7 frozen checkpoint binding differs for {arm}")
    if weights["g0"]["check_sha256"] != artifacts[str((paths["g0_check"] / "manifest.json").relative_to(root))]:
        raise ValueError("C7 frozen G0 training check binding differs")
    return binding


def read_feature_check(directory, bindings):
    data = (directory / "manifest.json").read_bytes()
    record = json.loads(data)
    if (record["kind"] != "c7_feature_check" or record["status"] != "completed"
            or record["point"] != list(FEATURE_POINT) or record["frames"] != FEATURE_FRAMES
            or record["arms"] != {"h0": dict.fromkeys(FEATURE_ASSERTIONS, True)}
            or any(record["dataset_sha256"] != {role: dataset_digest(binding, role) for role in ("b", "pilot7")}
                   for binding in bindings)):
        raise ValueError("Feature check does not certify the C7 inputs and H0 feature path")
    return hashlib.sha256(data).hexdigest()


def read_training(directory, arm, seed, *, smoke):
    experiment, _ = load_experiment(experiment_path(arm))
    return read_staged_training(directory, arm, seed, smoke=smoke, experiment=experiment)


def analysis_inputs(main_run, failed=()):
    names = [FEATURE_JOB, *(binding_name(seed) for seed in SEEDS)]
    for arm, seed in TRAININGS:
        if (arm, seed) not in failed:
            names.extend([training_name(arm, seed), *(evaluation_name(arm, seed, role) for role in ROLES)])
    return {name: job_output(main_run, name) for name in names}


def report_inputs(main_run, failed=(), root=ROOT):
    return ([job_output(main_run, evaluation_name(arm, seed, role))
             for arm, seed in TRAININGS if (arm, seed) not in failed for role in ROLES]
            or [frozen_evaluations(seed, root)["slot0"] for seed in SEEDS])
