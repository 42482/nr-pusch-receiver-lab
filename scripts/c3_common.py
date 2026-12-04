"""Configuration and checked training artifact paths shared by C3 commands."""

from pathlib import Path

from fm_receiver.data import shards

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "configs/experiments"
A_ARMS = ("a0", "a1", "a2", "a3", "a4")
D_ARMS = ("d0", "d1", "d2", "d3", "d4")
SEEDS = (42, 43)
INVARIANT = "ls-lmmse"
REFERENCE = {"kind": "classical", "ce": "ls", "det": "lmmse"}
ROBUST = {"kind": "classical", "ce": "lmmse-robust", "det": "lmmse"}
SMOKE_POINTS = {
    "a": {"tdl-a": (-6., 0., 4., 10.), "tdl-c300": (-6., 10.), "double-tdl": (6., 10.)},
    "pilot": {"tdl-a": (-6., 0., 4., 10.)},
    "d": {"tdl-a": (4., 20.), "tdl-c300": (4., 17.5, 20.), "double-tdl": (17.5, 20.)},
}


def experiment_path(arm):
    if arm == "a0":
        return EXPERIMENTS / "b1_mu_u2r4.toml"
    if arm == "d0":
        return EXPERIMENTS / "b1_mu_mcs22_u2r4.toml"
    if arm in A_ARMS + D_ARMS:
        return EXPERIMENTS / "c3" / f"{arm}.toml"
    raise ValueError(f"Unknown C3 arm {arm!r}")


def parse_paths(items):
    paths = {}
    for item in items:
        key, separator, value = item.partition("=")
        if not separator or not key or not value or key in paths:
            raise ValueError("Expected unique NAME=PATH values")
        paths[key] = Path(value)
    return paths


def read_training(path, arm, seed, *, smoke):
    from fm_receiver.config import load_experiment

    manifest = shards.read_json(path / "manifest.json")
    baseline = arm in ("a0", "d0")
    experiment, _ = load_experiment(experiment_path(arm))
    formal = baseline or not smoke
    steps = experiment.training.stages["outer"].steps if formal else (40001 if arm == "d4" else 1)
    if (manifest["status"] != "completed" or manifest["kind"] != "experiment_training_check"
            or manifest["label"] != experiment.label or manifest["seed"] != seed
            or manifest["formal_training"] is not formal or manifest["target_steps"] != steps):
        raise ValueError(f"Unexpected training check for {arm}, seed {seed}")
    digest = manifest["last_checkpoint_sha256"]
    if digest is None:
        if (arm not in D_ARMS[1:] or manifest["instability"] != "nonfinite_loss_or_gradient"
                or manifest["checkpoint_path"] is not None):
            raise ValueError(f"Missing checked checkpoint for {arm}, seed {seed}")
        return manifest, None
    if manifest["step"] != steps or manifest["files"].get(manifest["checkpoint_path"]) != digest:
        raise ValueError(f"Unexpected endpoint for {arm}, seed {seed}")
    return manifest, shards.verify_file(path, manifest["checkpoint_path"], digest)
