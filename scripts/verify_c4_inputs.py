#!/usr/bin/env python3
"""Verify C4's frozen references in place and publish their local digest bindings."""

import argparse
from pathlib import Path
import sys

from fm_receiver.config import load_experiment
from fm_receiver.data import shards
from fm_receiver.models.outer import feedback_contract
from fm_receiver.paths import output_path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import c3_common as c3, c4_common as c4  # noqa: E402


class FrozenInputs:
    def __init__(self):
        self.digests = {}

    def bind(self, path, expected=None):
        actual = shards.sha256(path)
        if (expected is not None and actual != expected) or self.digests.setdefault(str(path), actual) != actual:
            raise ValueError(f"Frozen file SHA256 differs: {path}")
        return actual

    def read(self, directory, file="manifest.json", expected=None):
        path = directory / file
        self.bind(path, expected)
        return shards.read_json(path)

    def evaluation(self, directory, dataset):
        record = self.read(directory)
        self.bind(directory / "metrics.json")
        if (record["status"] != "completed" or record["kind"] != "paired_evaluation"
                or record["dataset_sha256"] != dataset[1] or record["evaluation"]["stop"] != "fixed"
                or record.get("diagnostic") or record.get("formal") is False
                or any(record.get(k) != dataset[0][k] for k in shards.MU_LAYOUT_FIELDS)):
            raise ValueError(f"Frozen evaluation dataset identity differs: {directory}")
        return record

    def weights(self, path, digest, layout_id):
        self.bind(path, digest)
        return {"path": str(path), "sha256": digest, "layout_id": layout_id}


def check_receiver(evaluation, name, expected, *, top_only=False):
    actual = evaluation["receivers"][name]
    identity = evaluation["identity"]["receivers"][name]
    for key, value in expected.items():
        if actual.get(key) != value or (not top_only and identity.get(key) != value):
            raise ValueError(f"Receiver {name} differs on {key}")
    return actual


def check_formal(record, seed, *, step=40000):
    if (record["status"], record["formal_training"], record["training_seed"], record["step"]) != (
            "completed", True, seed, step) or record.get("diagnostic") or record.get("formal") is False:
        raise ValueError(f"Expected a formal checked endpoint for seed {seed}")


def bind_nrx(store, group, seed, arm, source, root):
    paths = c4.nrx_paths(group, seed, arm, root)
    descriptor, checkpoint = paths["descriptor"], paths["checkpoint"]
    descriptor_digest = store.bind(descriptor)
    saved = store.read(checkpoint)
    identity = saved["identity"]
    check = store.read(paths["check"])
    if (identity["seed"] != seed or identity["overfit"] is not False or saved["formal_training"] is not True
            or saved["status"] not in ("completed", "early_stopped") or identity.get("smoke")):
        raise ValueError("Frozen NRX checkpoint is not from the checked formal training run")
    m5 = c4.MCS[group] == 9 and arm == "nrx-last"
    if arm == "nrx-best":
        training = check["checkpoints"]["best"]
        if (check["status"] != "completed" or check["training_seed"] != seed
                or training["training_step"] != saved["best_step"] or check["best_step"] != saved["best_step"]
                or training.get("nrx_cycle") != identity["cycle"] or check.get("diagnostic")):
            raise ValueError("Frozen NRX best step or cycle identity differs")
        chosen = {"prefix": saved["best_checkpoint"], "file_sha256": saved["best_checkpoint_hashes"]}
    else:
        check_formal(check, seed)
        training = check["nrx"]
        resume = store.read(checkpoint, "resume.json")
        if resume["step"] != saved["step"] or resume["step"] != training["training_step"] or resume["step"] != 40000:
            raise ValueError("Frozen NRX last step differs")
        chosen = {"prefix": resume["checkpoint"], "file_sha256": resume["checkpoint_hashes"]}
    selection = arm.removeprefix("nrx-")
    if (chosen != training["checkpoint_identity"] or training["training_seed"] != seed
            or training["checkpoint_selection"] != selection
            or chosen["prefix"] != f"{selection}/ckpt-{training['training_step']}"):
        raise ValueError("Frozen NRX checkpoint selection or digests differ")
    count = len(chosen["file_sha256"]) - 1
    prefix = chosen["prefix"]
    if count < 1 or set(chosen["file_sha256"]) != {prefix + ".index", *(
            f"{prefix}.data-{i:05d}-of-{count:05d}" for i in range(count))}:
        raise ValueError("Frozen NRX checkpoint shards are incomplete")
    for name, digest in chosen["file_sha256"].items():
        store.bind(shards.verify_file(checkpoint, name, digest), digest)
    if m5:
        for name in ("train_check.json", "nrx/manifest.json", "nrx/resume.json",
                     *(f"nrx/{name}" for name in chosen["file_sha256"])):
            store.bind(paths["check"] / name, check["files"][name])
        original_check = store.read(paths["check"], "train_check.json")
        if (check["prepared_experiment_sha256"] != descriptor_digest or original_check["nrx"] != training
                or check["nrx_experiment_fingerprint"] != identity["experiment"]):
            raise ValueError("Frozen M5 descriptor or verified import differs")
    else:
        if (identity["layout_id"] != source[0]["layout_id"]
                or identity["pusch"] != shards.pusch_identity(source[0]["layout"])):
            raise ValueError("Frozen NRX source PUSCH layout differs")
    evaluation = store.evaluation(paths["evaluation"], source)
    prediction_ref = check_receiver(evaluation, "nrx", {"kind": "nrx"})
    prediction = store.read(paths["prediction"], expected=prediction_ref["sha256"])
    if (prediction["status"] != "completed" or prediction.get("diagnostic")
            or prediction["dataset_sha256"] != source[1]
            or any(prediction[k] != source[0][k] for k in shards.MU_LAYOUT_FIELDS)
            or any(prediction[k] != value for k, value in training.items())):
        raise ValueError("Frozen NRX evaluation-to-prediction digest or selected checkpoint differs")
    if selection == "best":
        check_receiver(evaluation, "nrx", {"nrx_training": training})
    return {"training": training, "source_descriptor_sha256": descriptor_digest,
            "source_experiment_fingerprint": identity["experiment"],
            **({"m5_import_sha256": store.digests[str(paths["check"] / "manifest.json")],
                "m5_train_check_sha256": check["files"]["train_check.json"]} if m5 else {})}


def bind_c3_weight(store, arm, seed, root):
    job = f"import_a0_{seed}" if arm == "a0" else f"{arm}_check_{seed}"
    directory = c4.archive("c3_formal", job, root)
    check, weight = c3.read_training(directory, arm, seed, smoke=False)
    store.bind(directory / "manifest.json")
    if weight is None:
        raise ValueError(f"Required frozen checkpoint missing: {arm}, seed {seed}")
    return store.weights(weight, check["last_checkpoint_sha256"], check["layout_id"])


def verify_frozen(group, seed, root=ROOT):
    store = FrozenInputs()
    path = c4.source_dataset(group, root)
    source = c4.read_dataset(path, c4.SOURCE_CONFIG[group])
    store.bind(path / "manifest.json", source[1])
    store.bind(path / source[0]["layout_file"], source[0]["layout_sha256"])
    layout = source[0]["layout_id"]
    baseline = store.evaluation(c4.frozen_baseline(group, seed, root), source)
    check_receiver(baseline, c3.INVARIANT, c3.REFERENCE | {"perfect_csi": False})
    check_receiver(baseline, "robust-lmmse", c3.ROBUST | {"perfect_csi": False})
    weights, options = {}, {}
    if group == "u2r4":
        c2_eval = store.read(c4.archive("c2_formal", f"eval_u2r4_{seed}_neural", root))
        for arm, kind in (("b1mob", "mob"), ("b1t", "turbo")):
            check = store.read(c4.archive("c2_formal", f"b1{kind}_check_u2r4_{seed}", root))
            check_formal(check, seed)
            experiment, _ = load_experiment(c4.experiment_path(arm))
            contract = feedback_contract(experiment.model.outer)
            if (check["label"] != experiment.label or check["layout_id"] != layout
                    or check["feedback_contract"] != contract):
                raise ValueError("Frozen C2 training check differs")
            path = c4.archive("c2_formal", f"b1{kind}_train_u2r4_{seed}", root) / "last.pt"
            weights[arm] = store.weights(path, check["last_checkpoint_sha256"], layout)
            for i, name in enumerate(c4.TURBO_ROUNDS if arm == "b1t" else (arm,), 1):
                rounds = {"iterations": 3, "iteration": i, "trajectory": "b1t"} if arm == "b1t" else {}
                check_receiver(c2_eval, name, {"kind": experiment.receiver.kind, "sha256": weights[arm]["sha256"]} | rounds)
        for arm in ("a0", "a2"):
            weights[arm] = bind_c3_weight(store, arm, seed, root)
        check_receiver(baseline, "b1", {"kind": "b1", "sha256": weights["a0"]["sha256"]})
        a = store.evaluation(c4.archive("c3_formal", f"eval_a_{seed}", root), source)
        check_receiver(a, "a2", {"kind": "b1", "sha256": weights["a2"]["sha256"]})
        target = c4.archive("c3_formal", "testset_pilot", root)
        pilot = c4.read_dataset(target, c4.TARGET_CONFIG[group])
        store.bind(target / "manifest.json", pilot[1])
        store.bind(target / pilot[0]["layout_file"], pilot[0]["layout_sha256"])
        c4.verify_pairing(store.read(c4.archive("c3_formal", "check_pilot_pairing", root)), source, pilot, legacy=True)
        old_pilot = store.evaluation(c4.archive("c3_formal", f"eval_pilot_{seed}", root), pilot)
        old_classical = store.evaluation(c4.archive("c3_formal", "eval_pilot_base", root), pilot)
        check_receiver(old_classical, "b0", {"kind": "b0"})
        check_receiver(old_classical, "robust-lmmse", c3.ROBUST)
        for arm in ("a0", "a2"):
            check_receiver(old_pilot, arm, {"kind": "b1", "sha256": weights[arm]["sha256"]})
    elif group == "u1r4":
        directory = c4.nrx_paths(group, seed, "nrx-last", root)["check"]
        check = store.read(directory)
        check_formal(check, seed)
        b1 = store.read(directory, "b1/manifest.json", check["files"]["b1/manifest.json"])
        if b1["layout_id"] != layout or b1["last_checkpoint_sha256"] != check["b1_last_sha256"]:
            raise ValueError("Frozen M5 B1 layout or checkpoint differs")
        weights["b1"] = store.weights(directory / "b1/last.pt", check["b1_last_sha256"], layout)
        check_receiver(baseline, "b1", {"kind": "b1", "sha256": weights["b1"]["sha256"]})
    else:
        run, tag = c4.SOURCE_RUN[group], c4.SOURCE_JOB_TAG[group]
        check = store.read(c4.archive(run, f"train_check_{tag}_{seed}", root))
        check_formal(check, seed)
        if check["layout_id"] != layout or check["pusch"] != shards.pusch_identity(source[0]["layout"]):
            raise ValueError("Frozen D0 PUSCH layout differs")
        directory = c4.archive(run, f"b1_train_{tag}_{seed}", root)
        saved = store.read(directory)
        if saved["layout_id"] != layout or saved["last_checkpoint_sha256"] != check["b1_last_sha256"]:
            raise ValueError("Frozen D0 training endpoint differs")
        weights["d0"] = store.weights(directory / "last.pt", check["b1_last_sha256"], layout)
        check_receiver(baseline, "b1", {"kind": "b1", "sha256": weights["d0"]["sha256"]})
        frozen_d = store.evaluation(c4.archive("c3_formal", f"eval_d_{seed}", root), source)
        for arm in c3.D_ARMS[1:]:
            weights[arm] = bind_c3_weight(store, arm, seed, root)
            check_receiver(frozen_d, arm, {"kind": "b1", "sha256": weights[arm]["sha256"]})
        md = store.read(c4.archive(run, f"md_pdp_check_{tag}_{seed}", root))
        check_formal(md, seed)
        if (md["variant"], md["layout_id"], md["mcs_index"]) != ("pdp", layout, 22):
            raise ValueError("Frozen MD-PDP training check differs")
        store.bind(c4.archive(run, f"md_pdp_train_{tag}_{seed}", root) / "last.pt", md["last_checkpoint_sha256"])
        options["md-pdp"] = {"kind": "md", "variant": "pdp", "det": "lmmse", "sha256": md["last_checkpoint_sha256"]}
        stats = ROOT / "configs/channel_stats/tdl_a_100ns_3mps_mcs22_u2r4.json"
        stats_record = store.read(stats.parent, stats.name)
        if stats_record["layout_id"] != layout:
            raise ValueError("Frozen K-best statistics layout differs")
        options["stats-kbest"] = {"kind": "classical", "ce": "lmmse-stats", "det": "kbest", "k": 256,
                                  "stats_sha256": store.bind(stats.with_suffix(".npz"))}
        for arm, expected in options.items():
            check_receiver(baseline, arm, expected)
    if any(w["layout_id"] != layout for w in weights.values()):
        raise ValueError("Frozen receiver weights disagree with the source layout")
    nrx = {arm: bind_nrx(store, group, seed, arm, source, root) for arm in c4.NRX_ARMS[group]}
    return {"status": "completed", "kind": "c4_frozen_inputs", "group": group, "seed": seed,
            "weights": weights, "nrx": nrx, "options": options, "artifacts": store.digests}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=c4.GROUPS, required=True)
    parser.add_argument("--seed", type=int, choices=c4.SEEDS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        output = output_path(args.output, ROOT / "results/runs/b_detect_formal",
                             ROOT / "results/runs/c2_formal", ROOT / "results/runs/c3_formal",
                             ROOT / "results/runs/multi_mcs_formal", ROOT / "results/runs/nrx_long_formal")
        result = verify_frozen(args.group, args.seed)
        with shards.empty_output(output):
            shards.write_json(output / "manifest.json", result)
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
