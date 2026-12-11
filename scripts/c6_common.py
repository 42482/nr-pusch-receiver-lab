"""Coordinates and checked artifact readers for the three C6 dataset roles."""

import hashlib
import json
from pathlib import Path

from fm_receiver.config import load_experiment
from fm_receiver.config.schema import B1_TURBO_ROUNDS
from fm_receiver.data import shards
from fm_receiver.jobs.graph import output_path as job_output

from scripts import c3_common as c3, c4_common as c4
from scripts.c5_common import read_staged_training, training_name

ROOT = c4.ROOT
TOPOLOGY = "u2r4"
ARMS = ("g0", "g1", "g2")
RECEIVER_KINDS = {"g0": "b1", "g1": "b1", "g2": "b1-turbo"}
SEEDS = c4.SEEDS
ROLES = ("b", "pilot7", "c2")
SLOTS = {"b": 0, "pilot7": 7, "c2": 0}
TRAININGS = tuple((arm, seed) for arm in ARMS for seed in SEEDS)
CONTROLS = {"g0": "b1", "g1": "b1mob", **dict(zip(
    ("g2@1", "g2@2", "g2@3"), c4.TURBO_ROUNDS, strict=True))}
REFERENCES = {"b": c3.INVARIANT, "pilot7": c3.INVARIANT, "c2": "b0"}
REFERENCE_SPECS = {"b": c3.REFERENCE, "pilot7": c3.REFERENCE, "c2": {"kind": "b0"}}
DATASET_JOBS = {"b": ("b_detect_formal", "testset_u2r4"),
                "pilot7": ("c3_formal", "testset_pilot"), "c2": ("c2_formal", "testset_u2r4")}
DATASET_CONFIGS = {"b": "b_u2r4_test", "pilot7": "c3_pilot_u2r4_test", "c2": "c2_u2r4_test"}
PAIRING_JOB = ("c3_formal", "check_pilot_pairing")
SMOKE_FRAMES = 16
FEATURE_POINT = ("tdl-a", 2.)
FEATURE_FRAMES = 64
SMOKE_POINTS = {"b": (("tdl-a", 0.), ("tdl-a", 4.)),
                "pilot7": (("tdl-a", 0.), ("tdl-a", 4.)),
                "c2": (FEATURE_POINT, ("tdl-a-fast", 8.), ("tdl-c300", 4.), ("double-tdl", 8.))}
MAIN_PIPELINE = "c6_mask9"
FALLBACK_PIPELINE = "c6_mask9_gate_fallback"
MAIN_RUN = Path("results/runs/c6_formal")
FEATURE_JOB = "check_c6_features"
ANALYSIS_JOB = "analyze_c6"
REPORT_JOB = "report"
QUALIFICATION_JOB = "check_c6_gate_failure"


def experiment_path(arm):
    return c3.EXPERIMENTS / "c6" / f"{arm}.toml"


def datasets(root=ROOT):
    return {role: c4.archive(*job, root=root) for role, job in DATASET_JOBS.items()}


def formal_points(role, metadata):
    points = ((row["channel"], row["snr_db"]) for row in metadata["points"])
    if role != "c2":
        return tuple(point for point in points if point[0] == "tdl-a")
    return tuple((channel, snr) for channel, snr in points
                 if channel in ("tdl-a", "tdl-c300")
                 or channel in ("tdl-a-fast", "double-tdl") and 6 <= snr <= 10)


def frozen_jobs(seed):
    return {"b": ("b_detect_formal", f"eval_u2r4_{seed}"),
            "pilot7": ("c3_formal", f"eval_pilot_{seed}"),
            "slot0": ("c4_formal", f"eval_slot0_u2r4_{seed}"),
            "slot7": ("c4_formal", f"eval_slot7_u2r4_{seed}"),
            "c2_base": ("c2_formal", "eval_u2r4_base"),
            "c2_neural": ("c2_formal", f"eval_u2r4_{seed}_neural")}


FROZEN_ROLES = {"b": "b", "pilot7": "pilot7", "slot0": "b", "slot7": "pilot7",
                "c2_base": "c2", "c2_neural": "c2"}
FROZEN_REFERENCES = {"b": "slot0", "pilot7": "slot7", "c2": "c2_base"}


def frozen_evaluations(seed, root=ROOT):
    return {key: c4.archive(*job, root=root) for key, job in frozen_jobs(seed).items()}


def weight_jobs(seed):
    return {"m5_check": ("mu_baseline_formal", f"train_check_u2r4_{seed}"),
            "m5_train": ("mu_baseline_formal", f"b1_train_u2r4_{seed}"),
            "b_import": ("b_detect_formal", f"import_m5_u2r4_{seed}"),
            "c2_import": ("c2_formal", f"import_m5_u2r4_{seed}"),
            "c3_import": ("c3_formal", f"import_a0_{seed}"),
            **{f"{kind}_{stage}": ("c2_formal", f"b1{kind}_{stage}_u2r4_{seed}")
               for kind in ("mob", "turbo") for stage in ("check", "train")},
            "c4_binding": ("c4_formal", f"import_frozen_u2r4_{seed}")}


def frozen_archives(seed):
    return (*DATASET_JOBS.values(), PAIRING_JOB, *frozen_jobs(seed).values(), *weight_jobs(seed).values())


def binding_name(seed):
    return f"import_frozen_u2r4_{seed}"


def evaluation_name(arm, seed, role):
    return f"eval_{arm}_{role}_{seed}"


def receiver_kind(arm, *, kinds=RECEIVER_KINDS):
    return kinds.get(arm, "b1")


def logical_names(arm, *, kinds=RECEIVER_KINDS):
    if receiver_kind(arm, kinds=kinds) == "b1-turbo":
        return tuple(f"{arm}@{index}" for index in range(1, B1_TURBO_ROUNDS + 1))
    return (arm,)


def training_names(arm, seed):
    return {*(training_name(arm, seed, stage) for stage in ("gate", "train", "check")),
            *(evaluation_name(arm, seed, role) for role in ROLES)}


def analysis_inputs(main_run, failed=(), *, trainings=TRAININGS, feature_job=FEATURE_JOB):
    names = [feature_job, *(binding_name(seed) for seed in SEEDS)]
    stopped = set(failed)
    for arm, seed in trainings:
        if (arm, seed) not in stopped:
            names.extend([training_name(arm, seed), *(evaluation_name(arm, seed, role) for role in ROLES)])
    return {name: job_output(main_run, name) for name in names}


def report_inputs(main_run, failed=(), root=ROOT, *, trainings=TRAININGS, frozen=None):
    stopped = set(failed)
    frozen = frozen if frozen is not None else frozen_evaluations
    return ([job_output(main_run, evaluation_name(arm, seed, role))
             for arm, seed in trainings if (arm, seed) not in stopped for role in ROLES]
            or [frozen(seed, root)["slot0"] for seed in SEEDS])


def read_binding(directory, seed, *, root=ROOT):
    weights = {
        "m5_train": ("last.pt",), "b_import": ("b1/last.pt", "b1/manifest.json", "train_check.json"),
        "c2_import": ("b1/last.pt", "b1/manifest.json", "train_check.json"),
        "c3_import": ("training/last.pt", "training/manifest.json"),
        "mob_train": ("last.pt",), "turbo_train": ("last.pt",),
    }
    files = [c4.archive(*weight_jobs(seed)[name], root=root) / file
             for name, names in weights.items() for file in names]
    return read_frozen_binding(directory, seed, "c6_frozen_inputs", root=root, archives=frozen_archives(seed),
                               data_paths=datasets(root).values(), evaluations=frozen_evaluations(seed, root).values(),
                               files=files)


def frame_files(manifest, *, round_diagnostics=False):
    for entry in manifest["per_frame"]:
        yield entry
        if round_diagnostics and "round_diagnostics" in entry:
            yield entry["round_diagnostics"]


def read_frozen_binding(directory, seed, kind, *, root, archives, data_paths, evaluations, files,
                        round_diagnostics=False):
    binding = shards.read_json(directory / "manifest.json")
    label = kind.split("_", 1)[0].upper()
    if (binding["kind"], binding["status"], binding["seed"], binding["pairing"]) != (
            kind, "completed", seed, "exact"):
        raise ValueError(f"Invalid {label} frozen binding for seed {seed}")
    artifacts = binding["artifacts"]

    def require(path, digest=None):
        actual = artifacts.get(str(path.relative_to(root)))
        if actual is None or (digest is not None and digest != actual):
            raise ValueError(f"Incomplete {label} frozen binding for {path.name}")

    for relative, digest in artifacts.items():
        shards.verify_file(root, relative, digest)
    for run, job in archives:
        require(root / "results/runs" / run / "state.json")
        require(c4.archive(run, job, root) / "manifest.json")
    for file in files:
        require(file)
    for path in data_paths:
        manifest = shards.read_json(path / "manifest.json")
        require(path / manifest["layout_file"], manifest["layout_sha256"])
    for path in evaluations:
        require(path / "metrics.json")
        for entry in frame_files(shards.read_json(path / "manifest.json"), round_diagnostics=round_diagnostics):
            require(path / entry["path"], entry["sha256"])
    return binding


def dataset_digest(binding, role, root=ROOT):
    relative = (datasets(root)[role] / "manifest.json").relative_to(root)
    return binding["artifacts"][str(relative)]


def read_training(directory, arm, seed, *, smoke, config_path=experiment_path):
    experiment, _ = load_experiment(config_path(arm))
    return read_staged_training(directory, arm, seed, smoke=smoke, experiment=experiment)


def evaluation_columns(arm, seed, role, check_digest, *, nonfinite):
    columns = {"group": TOPOLOGY, "arm": arm, "role": role, "slot": SLOTS[role], "training_seed": seed,
               "training_check_sha256": check_digest}
    if nonfinite:
        columns["candidate_missing"] = "nonfinite"
    return columns


def read_feature_check(directory, bindings):
    path = directory / "manifest.json"
    data = path.read_bytes()
    record = json.loads(data)
    if (record["kind"] != "c6_feature_check" or record["status"] != "completed"
            or record["point"] != list(FEATURE_POINT) or record["frames"] != FEATURE_FRAMES
            or set(record["arms"]) != set(ARMS)
            or any(record["arms"][arm].get("feedback_rounds_checked") != B1_TURBO_ROUNDS
                   for arm in ARMS if receiver_kind(arm) == "b1-turbo")
            or any(record["dataset_sha256"] != {role: dataset_digest(binding, role) for role in ("b", "pilot7")}
                   for binding in bindings)):
        raise ValueError("Feature check does not certify the C6 inputs and arms")
    return hashlib.sha256(data).hexdigest()
