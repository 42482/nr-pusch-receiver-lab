#!/usr/bin/env python3
"""Import the checked formal M5 last-step weights for one B topology and seed."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import re
from shutil import copyfile
from tempfile import TemporaryDirectory

from fm_receiver.config import load_experiment
from fm_receiver.data import shards
from fm_receiver.nrx.experiment import TOPOLOGY_FIELDS, experiment_fingerprint
from fm_receiver.paths import output_path
from fm_receiver.training.m5 import check_training

ROOT = Path(__file__).resolve().parents[1]
FINAL_STEP = 40000
NRX_PREFIX = f"last/ckpt-{FINAL_STEP}"
NRX_SHARD = re.compile(rf"{NRX_PREFIX}\.data-(\d+)-of-(\d+)")


def _copy_verified(source, destination, digest):
    destination.parent.mkdir(parents=True, exist_ok=True)
    copyfile(source, destination)
    if shards.sha256(destination) != digest:
        raise ValueError(f"M5 artifact SHA256 mismatch: {source}")


def import_weights(source, experiment_path, topology, seed, output):
    source = Path(source).resolve()
    experiment_path = Path(experiment_path) if experiment_path is not None else None
    output = output_path(output, source, *([experiment_path] if experiment_path else []))
    job_dirs = {kind: source / "jobs" / f"{kind}_{topology}_{seed}" / "output"
                for kind in ("b1_train", "nrx_train", "train_check")}
    check_path = job_dirs["train_check"] / "manifest.json"
    check_digest = shards.sha256(check_path)
    check = shards.read_json(check_path)
    if (check.get("status") != "completed" or check.get("topology") != topology
            or type(check.get("training_seed")) is not int or check["training_seed"] != seed
            or type(check.get("step")) is not int or check["step"] != FINAL_STEP
            or check.get("formal_training") is not True or check.get("diagnostic")
            or check.get("formal") is False):
        raise ValueError("M5 train_check must identify a formal completed step 40000 for this topology and seed")
    if experiment_path is None:
        return _import_b1(job_dirs["b1_train"], check_path, check, check_digest, source, output)
    nrx = check["nrx"]
    checkpoint = nrx["checkpoint_identity"]
    tf_hashes = checkpoint["file_sha256"]
    if (nrx.get("training_seed") != seed or nrx.get("training_step") != FINAL_STEP
            or nrx.get("checkpoint_selection") != "last" or checkpoint["prefix"] != NRX_PREFIX
            or f"{NRX_PREFIX}.index" not in tf_hashes or len(tf_hashes) < 2
            or any(not re.fullmatch(rf"{NRX_PREFIX}\.(index|data-\d+-of-\d+)", key) for key in tf_hashes)):
        raise ValueError("M5 train_check does not identify the formal NRX last checkpoint")
    parts = len(tf_hashes) - 1
    if sorted(tuple(map(int, match.groups())) for key in tf_hashes if (match := NRX_SHARD.fullmatch(key))) != [
            (index, parts) for index in range(parts)]:
        raise ValueError("M5 train_check has incomplete NRX checkpoint shards")
    weight_hashes = {"b1/last.pt": check["b1_last_sha256"],
                     **{f"nrx/{key}": value for key, value in tf_hashes.items()}}
    if any(not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
           for digest in weight_hashes.values()):
        raise ValueError("M5 train_check contains an invalid SHA256")

    experiment_digest = shards.sha256(experiment_path)
    descriptor = shards.read_json(experiment_path)
    label = f"nrx_mu_{topology}"
    experiment, _ = load_experiment(ROOT / "configs/experiments" / f"{label}.toml")
    system = experiment.link.system
    expected = (2, system.num_tx, system.num_rx_ant, json.loads(json.dumps(
        [asdict(ue) for ue in experiment.link.ue_table])))
    if (tuple(descriptor.get(key) for key in TOPOLOGY_FIELDS) != expected
            or descriptor.get("label") != label):
        raise ValueError("Prepared NRX experiment topology or ordered UE table differs")
    fingerprint = experiment_fingerprint(descriptor)

    files = {"b1/manifest.json": None, "nrx/manifest.json": None, "nrx/resume.json": None, **weight_hashes}
    with shards.empty_output(output), TemporaryDirectory(dir=output, prefix=".import-") as temporary:
        staging = Path(temporary)
        for relative, expected_digest in files.items():
            model, _, filename = relative.partition("/")
            original = job_dirs[f"{model}_train"] / filename
            digest = expected_digest or shards.sha256(original)
            _copy_verified(original, staging / relative, digest)
            files[relative] = digest
        _copy_verified(check_path, staging / "train_check.json", check_digest)

        b1, nrx_dir = staging / "b1", staging / "nrx"
        b1_manifest = shards.read_json(b1 / "manifest.json")
        b1_link = b1_manifest["config"]
        stats = ROOT / "configs/channel_stats" / f"tdl_a_100ns_3mps_{topology}.json"
        if (b1_manifest["layout_id"] != shards.read_json(stats)["layout_id"]
                or any(b1_link[key] != descriptor["system_config"][key] for key in ("system", "dmrs"))):
            raise ValueError("M5 B1 training system or DMRS topology differs")
        nrx_manifest = shards.read_json(nrx_dir / "manifest.json")
        if nrx_manifest["identity"]["experiment"] != fingerprint:
            raise ValueError("Prepared NRX experiment fingerprint differs from M5 training")
        checked = check_training(b1, nrx_dir, topology, seed)
        if (shards.read_json(staging / "train_check.json") != check
                or any(check.get(key) != value for key, value in checked.items())
                or shards.sha256(experiment_path) != experiment_digest):
            raise ValueError("Imported training identity differs from the M5 train_check or prepared experiment")
        for name in ("b1", "nrx", "train_check.json"):
            (staging / name).rename(output / name)
        result = {**checked, "source_run": str(source), "prepared_experiment_sha256": experiment_digest,
                  "nrx_experiment_fingerprint": fingerprint,
                  "files": {**files, "train_check.json": check_digest}}
        shards.write_json(output / "manifest.json", result)
        return result


def _import_b1(source, check_path, check, check_digest, source_run, output):
    from fm_receiver.training.m5 import check_b1_training

    digest = check["b1_last_sha256"]
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError("M5 train_check contains an invalid B1 SHA256")
    with shards.empty_output(output), TemporaryDirectory(dir=output, prefix=".import-") as temporary:
        staged = Path(temporary)
        manifest_digest = shards.sha256(source / "manifest.json")
        _copy_verified(source / "manifest.json", staged / "b1/manifest.json", manifest_digest)
        _copy_verified(source / "last.pt", staged / "b1/last.pt", digest)
        _copy_verified(check_path, staged / "train_check.json", check_digest)
        topology, seed = check["topology"], check["training_seed"]
        manifest, signature, actual = check_b1_training(staged / "b1", topology, seed)
        expected, _ = load_experiment(ROOT / f"configs/experiments/b1_mu_{topology}.toml")
        stats = ROOT / "configs/channel_stats" / f"tdl_a_100ns_3mps_{topology}.json"
        system = json.loads(json.dumps(expected.link.to_dict()))
        config = json.loads(json.dumps(signature["config"]))
        if (actual != digest or config != manifest["config"]
                or manifest["layout_id"] != shards.read_json(stats)["layout_id"]
                or any(config[key] != system[key] for key in ("system", "dmrs"))):
            raise ValueError("M5 B1 checkpoint hash, layout or system differs")
        for name in ("b1", "train_check.json"):
            (staged / name).rename(output / name)
        result = {key: value for key, value in check.items() if key != "nrx"}
        result.update(source_run=str(source_run), files={"b1/last.pt": actual,
                      "b1/manifest.json": manifest_digest, "train_check.json": check_digest})
        shards.write_json(output / "manifest.json", result)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Completed M5 run directory on the controller")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--experiment", type=Path, help="Prepared portable NRX descriptor")
    mode.add_argument("--b1-only", action="store_true", help="Import only the checked B1-MU artifact")
    parser.add_argument("--topology", choices=("u1r4", "u2r4"), required=True)
    parser.add_argument("--seed", type=int, choices=(42, 43), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        import_weights(args.source, args.experiment, args.topology, args.seed, args.output)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
