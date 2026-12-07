"""C4 experiment arms, frozen task mapping, and checked artifact readers."""

from dataclasses import asdict
import json
from pathlib import Path

from fm_receiver.config import load_experiment, load_testset
from fm_receiver.config.loader import link_from_dataset
from fm_receiver.data import shards

from scripts import c3_common as c3

ROOT = c3.ROOT
SEEDS = c3.SEEDS
GROUPS = ("u2r4", "u1r4", "mcs22")
NEW_GROUPS = ("u1r4", "mcs22")
SOURCE_CONFIG = {"u2r4": "b_u2r4_test", "u1r4": "b_u1r4_test", "mcs22": "mcs22_u2r4_test"}
TARGET_CONFIG = {"u2r4": "c3_pilot_u2r4_test", "u1r4": "c4_pilot_u1r4_test", "mcs22": "c4_pilot_mcs22_u2r4_test"}
SOURCE_RUN = {"u2r4": "b_detect_formal", "u1r4": "b_detect_formal", "mcs22": "multi_mcs_formal"}
SOURCE_JOB_TAG = {"u2r4": "u2r4", "u1r4": "u1r4", "mcs22": "mcs22_u2r4"}
MCS = {"u2r4": 9, "u1r4": 9, "mcs22": 22}
NRX_ARMS = {"u2r4": ("nrx-last", "nrx-best"), "u1r4": ("nrx-last",), "mcs22": ("nrx-last", "nrx-best")}
NEURAL_ARMS = {
    "u2r4": ("b1mob", "b1t"),
    "u1r4": ("b1",),
    "mcs22": (*c3.D_ARMS, "e0", "e1"),
}
TURBO_ROUNDS = ("b1t@1", "b1t@2", "b1t@3")
CLASSICAL = ("b0", "robust-lmmse")
Q1_ARMS = {
    "u2r4": ("a0", "a2", *CLASSICAL, *NRX_ARMS["u2r4"], "b1mob", *TURBO_ROUNDS),
    "u1r4": ("b1", *NRX_ARMS["u1r4"], *CLASSICAL),
    "mcs22": (*NEURAL_ARMS["mcs22"], *NRX_ARMS["mcs22"], *CLASSICAL),
}
NEW_ARMS = ("e0", "e1")
TRAINING_FIELDS = ("training_seed", "training_step", "checkpoint_selection", "checkpoint_identity")
SMOKE_FRAMES = 4
SMOKE_POINTS = {
    "u2r4": {"tdl-a": (-6., 0., 4., 10.)},
    "u1r4": {"tdl-a": (-6., 0., 4., 10.)},
    "mcs22": {"tdl-a": (4., 12., 16., 20.), "tdl-c300": (4., 17.5, 20.), "double-tdl": (17.5, 20.)},
}


def archive(run, job, root=ROOT):
    return Path(root) / "results/runs" / run / "jobs" / job / "output"


def source_dataset(group, root=ROOT):
    return archive(SOURCE_RUN[group], f"testset_{SOURCE_JOB_TAG[group]}", root)


def frozen_baseline(group, seed, root=ROOT):
    return archive(SOURCE_RUN[group], f"eval_{SOURCE_JOB_TAG[group]}_{seed}", root)


def nrx_paths(group, seed, arm, root=ROOT):
    """Map local copies explicitly because frozen manifests can refer to a worker path."""
    tag = SOURCE_JOB_TAG[group]
    mcs = MCS[group]
    if arm == "nrx-best":
        run = "nrx_long_formal"
        suffix = f"mcs{mcs}_{seed}"
        return {"descriptor": archive(run, f"nrx_prepare_mcs{mcs}", root) / "experiment.json",
                "checkpoint": archive(run, f"nrx_long_train_{suffix}", root),
                "check": archive(run, f"check_cycle_{suffix}", root),
                "evaluation": archive(run, f"eval_{suffix}_best", root),
                "prediction": archive(run, f"predict_{suffix}_best", root)}
    run = SOURCE_RUN[group]
    m5 = mcs == 9
    check = archive(run, f"{'import_m5' if m5 else 'train_check'}_{tag}_{seed}", root)
    return {"descriptor": archive(run, f"nrx_prepare_{tag}", root) / "experiment.json",
            "checkpoint": check / "nrx" if m5 else archive(run, f"nrx_train_{tag}_{seed}", root),
            "check": check, "evaluation": frozen_baseline(group, seed, root),
            "prediction": archive(run, f"nrx_predict_last_{tag}_{seed}", root)}


def experiment_path(arm):
    names = {"b1mob": "b1_mob_u2r4", "b1t": "b1_turbo_u2r4", "b1": "b1_mu_u1r4",
             "e0": "c4/e0", "e1": "c4/e1"}
    return c3.EXPERIMENTS / f"{names[arm]}.toml" if arm in names else c3.experiment_path(arm)


def read_dataset(directory, name, *, diagnostic=False, points=None):
    from fm_receiver.data.coverage import testset_coverage

    manifest = shards.read_manifest(directory)
    options, link, _ = load_testset(ROOT / "configs/testsets" / f"{name}.toml")
    expected = json.loads(json.dumps(asdict(options)))
    actual = link_from_dataset(manifest["system_config"])
    coverage, _ = testset_coverage(manifest)
    expected_points = tuple((channel, snr) for channel in options.channels for snr in options.snr_db)
    if diagnostic:
        expected_points = shards.select_points(expected_points, points)
    if (manifest["testset"] != expected or (actual.system, actual.dmrs, actual.tdl, actual.baseline)
            != (link.system, link.dmrs, link.tdl, link.baseline)
            or bool(manifest.get("diagnostic")) != diagnostic
            or tuple((p["channel"], p["snr_db"]) for p in coverage) != expected_points
            or any(p["frames"] != (SMOKE_FRAMES if diagnostic else options.frames_per_point) for p in coverage)):
        raise ValueError(f"Dataset differs from the configured C4 coordinates or layout: {name}")
    return manifest, shards.sha256(directory / "manifest.json")


def smoke_points(group, slot):
    return tuple((channel, snr) for channel, values in SMOKE_POINTS[group].items()
                 if channel == "tdl-a" or slot == 0 for snr in values)


def evaluation_points(metadata, *, tdl_a, group=None, slot=0):
    points = ((p["channel"], p["snr_db"]) for p in metadata["points"] if not tdl_a or p["channel"] == "tdl-a")
    return shards.select_points(points, smoke_points(group, slot) if group else None)


def read_new_training(directory, arm, seed, *, smoke, experiment=None):
    check = shards.read_json(directory / "manifest.json")
    if experiment is None:
        experiment, _ = load_experiment(experiment_path(arm))
    steps = 1 if smoke else experiment.training.stages["outer"].steps
    digest = check["last_checkpoint_sha256"]
    if (check["kind"] != "experiment_training_check" or check["status"] != "completed"
            or check["label"] != experiment.label or check["seed"] != seed or check["stage"] != "outer"
            or check["target_steps"] != steps or check["formal_training"] is not (not smoke)):
        raise ValueError(f"Invalid training check for {arm} seed {seed}")
    if digest is None:
        if check.get("instability") != "nonfinite_loss_or_gradient" or check.get("checkpoint_path") is not None:
            raise ValueError(f"Missing checked weights for {arm} seed {seed}")
        return check, None
    if (check["step"] != steps or check.get("instability") is not None
            or check["files"].get(check["checkpoint_path"]) != digest):
        raise ValueError(f"Invalid checked endpoint for {arm} seed {seed}")
    for name, file_digest in check["files"].items():
        shards.verify_file(directory, name, file_digest)
    path = directory / check["checkpoint_path"]
    return check, {"path": str(path), "sha256": digest, "layout_id": check["layout_id"]}


def read_binding(directory, group, seed):
    binding = shards.read_json(directory / "manifest.json")
    if (binding["kind"], binding["status"], binding["group"], binding["seed"]) != (
            "c4_frozen_inputs", "completed", group, seed):
        raise ValueError(f"Invalid frozen input binding for {group} seed {seed}")
    for path, digest in binding["artifacts"].items():
        if shards.sha256(Path(path)) != digest:
            raise ValueError(f"Frozen artifact changed after verification: {path}")
    return binding


def verify_pairing(record, source, target, *, legacy=False, smoke=False):
    from fm_receiver.data.coverage import testset_coverage

    source_metadata, source_sha = source
    target_metadata, target_sha = target
    expected, _ = testset_coverage(target_metadata)
    old = {(p["channel"], p["snr_db"]): p for p in testset_coverage(source_metadata)[0]}
    mode = record["pairing"]
    differences = record["differences"]
    if (record["status"] != "completed" or record["kind"] != ("c3_pairing_check" if legacy else "c4_pairing_check")
            or record["smoke"] is not smoke or record["source_dataset_sha256"] != source_sha
            or record["target_dataset_sha256"] != target_sha or record["source"]["layout_id"] != source_metadata["layout_id"]
            or record["target"]["layout_id"] != target_metadata["layout_id"]
            or record["relative_tolerance"] != 1e-5 or record["checked_frames"] != sum(p["frames"] for p in expected)
            or record["points"] != expected or record["pilot_support_equal"] is not True
            or record["pilot_values_differ"] is not True or mode not in ("exact", "numerically_equivalent")
            or any(not 0 <= d["max_rel"] <= 1e-5 or not 0 <= d["max_abs"] < float("inf")
                   for d in differences.values())
            or set(differences) != {"h_true", "noise_variance", "data_re_y"}
            or (mode == "exact") != all(d["max_abs"] == 0 for d in differences.values())
            or any(p | {"frames": old[p["channel"], p["snr_db"]]["frames"]} != old[p["channel"], p["snr_db"]]
                   for p in expected)):
        raise ValueError("Pairing record does not certify the selected C4 datasets")
    if not legacy and (record["failure_kind"] is not None
                       or record["checks"] != dict.fromkeys(("structure", "identity", "integrity"), True)):
        raise ValueError("C4 pairing input checks did not pass")
    return mode
