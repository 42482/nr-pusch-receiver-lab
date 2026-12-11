"""Coordinates, receiver identities and checked artifact readers for C8."""

import hashlib
import json
from functools import partial
from pathlib import Path

from fm_receiver.config.schema import B1_TURBO_ROUNDS

from scripts import c3_common as c3, c4_common as c4, c6_common as c6, c7_common as c7

ROOT = c6.ROOT
TOPOLOGY = c6.TOPOLOGY
SEEDS = c6.SEEDS
RECEIVER_KINDS = {"j2": "b1-turbo", "j1": "b1"}
ARMS = tuple(RECEIVER_KINDS)
TRAININGS = tuple((arm, seed) for arm in ARMS for seed in SEEDS)
ROLES = c6.ROLES
SLOTS = c6.SLOTS
REFERENCES = c6.REFERENCES
REFERENCE_SPECS = c6.REFERENCE_SPECS
DATASET_JOBS = c6.DATASET_JOBS
DATASET_CONFIGS = c6.DATASET_CONFIGS
PAIRING_JOB = c6.PAIRING_JOB
SMOKE_FRAMES = c6.SMOKE_FRAMES
SMOKE_POINTS = c6.SMOKE_POINTS
FEATURE_POINT = c6.FEATURE_POINT
FEATURE_FRAMES = c6.FEATURE_FRAMES
FEATURE_ASSERTIONS = c7.FEATURE_ASSERTIONS
TURBO_ASSERTIONS = {"feedback_rounds_checked": B1_TURBO_ROUNDS, "embedding_raw_ls": True,
                    "neutral_data_feedback": True, "interpolator_calls": 0, "empty_channel_estimates": True}

MAIN_PIPELINE = "c8_rawmask9"
FALLBACK_PIPELINE = "c8_rawmask9_gate_fallback"
MAIN_RUN = Path("results/runs/c8_formal")
FEATURE_JOB = "check_c8_features"
ANALYSIS_JOB = "analyze_c8"
REPORT_JOB = "report"
QUALIFICATION_JOB = "check_c8_gate_failure"

datasets = c6.datasets
formal_points = c6.formal_points
binding_name = c6.binding_name
evaluation_name = c6.evaluation_name
training_names = c6.training_names
training_name = c6.training_name
dataset_digest = c6.dataset_digest
evaluation_columns = c6.evaluation_columns
logical_names = partial(c6.logical_names, kinds=RECEIVER_KINDS)
receiver_kind = partial(c6.receiver_kind, kinds=RECEIVER_KINDS)
analysis_inputs = partial(c6.analysis_inputs, trainings=TRAININGS, feature_job=FEATURE_JOB)

CANDIDATES = {column: arm for arm in ARMS for column in logical_names(arm)}
ORIGINAL = dict(zip((*logical_names("j1"), *logical_names("j2")), ("b1mob", *c4.TURBO_ROUNDS), strict=True))
MASKED = dict(zip(ORIGINAL, (*c6.logical_names("g1"), *c6.logical_names("g2")), strict=True))
ARCHIVED_MASKED = {f"{arm}_{role}": (arm, role) for arm in ("g1", "g2") for role in ROLES}
ARCHIVED_MASKED["h0_c2"] = ("h0", "c2")

ORIGINAL_SOURCES = {"b": "slot0", "pilot7": "slot7", "c2": "c2_neural"}
FROZEN_ROLES = {name: role for name, role in c6.FROZEN_ROLES.items() if name not in ("b", "pilot7")} | {
    name: role for name, (_, role) in ARCHIVED_MASKED.items()}
FROZEN_REFERENCES = {role: (source, *(name for name, (_, group) in ARCHIVED_MASKED.items() if group == role))
                     for role, source in c6.FROZEN_REFERENCES.items()}
CURVE_SOURCES = {
    role: ({name: (ORIGINAL_SOURCES[role], name) for name in ORIGINAL.values()}
           | {name: (f"{name.split('@')[0]}_{role}", name) for name in MASKED.values()}
           | ({"h0": ("h0_c2", "h0")} if role == "c2" else {}))
    for role in ROLES
}


def experiment_path(arm):
    return c3.EXPERIMENTS / "c8" / f"{arm}.toml"


read_training = partial(c6.read_training, config_path=experiment_path)


def frozen_jobs(seed):
    original = c6.frozen_jobs(seed)
    return {name: original[name] for name in (*ORIGINAL_SOURCES.values(), "c2_base")} | {
        name: ("c7_formal" if arm == "h0" else "c6_formal", evaluation_name(arm, seed, role))
        for name, (arm, role) in ARCHIVED_MASKED.items()
    }


def frozen_evaluations(seed, root=ROOT):
    return {name: c4.archive(*job, root=root) for name, job in frozen_jobs(seed).items()}


def weight_jobs(seed):
    original = c6.weight_jobs(seed)
    return {name: original[name] for name in ("c4_binding", "mob_check", "mob_train", "turbo_check", "turbo_train")} | {
        f"{arm}_check": ("c7_formal" if arm == "h0" else "c6_formal", training_name(arm, seed))
        for arm in ("g1", "g2", "h0")
    }


def frozen_archives(seed):
    return (*DATASET_JOBS.values(), PAIRING_JOB, *frozen_jobs(seed).values(), *weight_jobs(seed).values())


def frozen_points(source, metadata):
    if source in ("c2_base", "c2_neural"):
        return tuple((row["channel"], row["snr_db"]) for row in metadata["points"])
    return formal_points(FROZEN_ROLES[source], metadata)


def report_inputs(main_run, failed=(), root=ROOT):
    return c6.report_inputs(main_run, failed, root, trainings=TRAININGS, frozen=frozen_evaluations)


def read_binding(directory, seed, *, root=ROOT):
    jobs = weight_jobs(seed)
    files = {name: ("last.pt", "history.jsonl") for name in ("mob_train", "turbo_train")}
    files |= {name: ("history.jsonl",) for name in ("mob_check", "turbo_check")}
    files |= {name: ("last.pt", "history.jsonl", "training_manifest.json")
              for name in ("g1_check", "g2_check", "h0_check")}
    required = [c4.archive(*jobs[name], root=root) / file for name, names in files.items() for file in names]
    binding = c6.read_frozen_binding(directory, seed, "c8_frozen_inputs", root=root, archives=frozen_archives(seed),
                                    data_paths=datasets(root).values(), evaluations=frozen_evaluations(seed, root).values(),
                                    files=required, round_diagnostics=True)
    sources = {"b1mob": "mob_train", "b1t": "turbo_train", "g1": "g1_check", "g2": "g2_check", "h0": "h0_check"}
    if set(binding["weights"]) != set(sources):
        raise ValueError("C8 frozen checkpoint identities are incomplete")
    for arm, job in sources.items():
        folder = c4.archive(*jobs[job], root=root).relative_to(root)
        weight = binding["weights"][arm]
        if (weight["path"] != str(folder / "last.pt")
                or weight["sha256"] != binding["artifacts"][weight["path"]]
                or job.endswith("_check") and weight["check_sha256"] !=
                binding["artifacts"][str(folder / "manifest.json")]):
            raise ValueError(f"C8 frozen checkpoint identity differs for {arm}")
    return binding


def read_feature_check(directory, bindings):
    data = (directory / "manifest.json").read_bytes()
    record = json.loads(data)
    if (record["kind"] != "c8_feature_check" or record["status"] != "completed"
            or record["point"] != list(FEATURE_POINT) or record["frames"] != FEATURE_FRAMES
            or set(record["arms"]) != set(ARMS)
            or any(record["dataset_sha256"] != {role: dataset_digest(binding, role) for role in ("b", "pilot7")}
                   for binding in bindings)):
        raise ValueError("Feature check does not certify the C8 inputs and arms")
    for arm in ARMS:
        expected = dict.fromkeys(FEATURE_ASSERTIONS, True)
        if receiver_kind(arm) == "b1-turbo":
            expected.update(TURBO_ASSERTIONS)
        if any(record["arms"][arm].get(key) != value for key, value in expected.items()):
            raise ValueError(f"Feature check does not certify all C8 assertions for {arm}")
    return hashlib.sha256(data).hexdigest()
