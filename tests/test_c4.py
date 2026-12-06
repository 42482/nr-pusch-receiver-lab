"""CPU tests for C4 pairing, fallback and explicit receiver overrides."""

from dataclasses import asdict, replace
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch

from fm_receiver.builders import build_pusch
from fm_receiver.config import load_experiment, load_testset
from fm_receiver.data import shards
from fm_receiver.data.datasets import make_testset
from fm_receiver.decoders.tb import bp20_contract
from fm_receiver.e2e_model import E2EModel
from fm_receiver.evaluation.paired import evaluate
from fm_receiver.models.outer import OuterTransformer, feedback_contract
from scripts import check_c3_pairing as pairing, check_c4_fallback as fallback, check_c4_independence as independent
from scripts.scan_c4_payload_seeds import split_span, test_span as seed_span

ROOT = Path(__file__).resolve().parents[1]
NRX = ROOT / ".conda/nrx-reference/bin/python"
EXPERIMENTS = ROOT / "configs/experiments"
RUNS = ROOT / "results/runs"


def tiny_testset(name="b_u2r4_test"):
    testset, link, _ = load_testset(ROOT / "configs/testsets" / f"{name}.toml")
    testset = replace(testset, channels=("tdl-a",), snr_db=(0., 4.), frames_per_point=4,
                      batch_size=2, shard_frames=2)
    return testset, link


def slot7(link, **fields):
    return replace(link, system=replace(link.system, slot_number=7, **fields))


@pytest.mark.parametrize(("case", "failure"), [
    ("pass", None), ("small", None), ("layout", "structure"), ("seed", "identity"), ("bits", "identity"),
    ("integrity", "integrity"), ("numeric", "numeric"), ("smoke", None),
])
def test_c4_pairing_and_c3_cli(tmp_path, monkeypatch, case, failure):
    options, link = tiny_testset()
    original = E2EModel.generate

    def generate(model, *args, **kwargs):
        batch = original(model, *args, **kwargs)
        if model.config.system.slot_number == 7:
            if case in ("numeric", "small"):
                batch.h_true.mul_(1.01 if case == "numeric" else 1.000001)
            if case == "bits":
                batch.labels.mapper_bits[0, 0, 0] = 1 - batch.labels.mapper_bits[0, 0, 0]
        return batch

    monkeypatch.setattr(E2EModel, "generate", generate)
    source, target = tmp_path / "source", tmp_path / "target"
    make_testset(replace(options, channels=("tdl-a", "tdl-c300")), link, source, "cpu", ROOT)
    target_options = replace(options, seed_base=options.seed_base + 1) if case == "seed" else options
    target_link = slot7(link, frame_number=1) if case == "layout" else slot7(link)
    smoke = case == "smoke"
    manifest = make_testset(target_options, target_link, target, "cpu", ROOT, diagnostic=smoke,
                            points=[("tdl-a", 4.)] if smoke else None, frame_limit=2 if smoke else None)
    if case == "integrity":
        with (target / manifest["shards"][0]["observations"]).open("ab") as stream:
            stream.write(b"bad")
    args = ["check_c3_pairing.py", "--source", str(source), "--target", str(target)]
    if smoke:
        args += ["--smoke"]
    output = tmp_path / "c4"
    monkeypatch.setattr(sys, "argv", args + ["--output", str(output), "--c4"])
    assert pairing.main() == int(failure is not None)
    record = shards.read_json(output / "manifest.json")
    assert record["failure_kind"] == failure
    assert record["source_dataset_sha256"] == shards.sha256(source / "manifest.json")
    assert record["target"]["seed_base"] == target_options.seed_base
    assert record["target"]["device"] == "cpu" and record["target"]["precision"] == "single"
    assert record["target"]["points"][-1]["frames"] == (2 if smoke else 4)
    if failure in (None, "numeric"):
        assert all(record["checks"].values())
        assert record["pairing"] == {"numeric": "failed", "small": "numerically_equivalent"}.get(case, "exact")
    if case == "numeric":
        old = tmp_path / "c3"
        monkeypatch.setattr(sys, "argv", args + ["--output", str(old)])
        assert pairing.main() is None
        legacy = shards.read_json(old / "manifest.json")
        assert legacy == pairing.check_pairing(source, target)
        assert legacy["kind"] == "c3_pairing_check" and legacy["pairing"] == "failed"
        assert "failure_kind" not in legacy and "checks" not in legacy


def test_c4_fallback_requires_all_records(tmp_path, monkeypatch):
    run = tmp_path / "main"
    pairs = {}
    original = E2EModel.generate

    def generate(model, *args, **kwargs):
        batch = original(model, *args, **kwargs)
        if model.config.system.slot_number == 7 and model.config.system.num_tx == 1:
            batch.h_true.mul_(1.01)
        return batch

    monkeypatch.setattr(E2EModel, "generate", generate)
    for group, name in (("u1r4", "b_u1r4_test"), ("mcs22", "mcs22_u2r4_test")):
        options, link = tiny_testset(name)
        source, target = tmp_path / f"source-{group}", run / "jobs" / f"testset-{group}" / "output"
        make_testset(options, link, source, "cpu", ROOT)
        make_testset(options, slot7(link), target, "cpu", ROOT)
        job = f"pair-{group}"
        pairs[group] = job, source, target
        shards.write_json(run / "jobs" / job / "output/manifest.json", pairing.check_c4_pairing(source, target))
    qualified = fallback.check_fallback(run, pairs, ["u1r4"])
    assert qualified["selected"] == ["u1r4"]
    assert qualified["groups"]["u1r4"]["independent_seed_base"] == 107_000_000
    with pytest.raises(ValueError, match="differ from eligible"):
        fallback.check_fallback(run, pairs, ["u1r4", "mcs22"])
    with pytest.raises(ValueError, match="both main-run pairings"):
        fallback.check_fallback(run, {"u1r4": pairs["u1r4"]}, ["u1r4"])
    second = run / "jobs/pair-mcs22/output/manifest.json"
    saved = shards.read_json(second)
    shards.write_json(second, saved | {"pairing": "failed", "failure_kind": "numeric",
                                     "differences": {"h_true": {"max_rel": .01}, **{
                                         key: saved["differences"][key] for key in ("noise_variance", "data_re_y")}}})
    assert fallback.check_fallback(run, pairs, ["mcs22", "u1r4"])["selected"] == ["mcs22", "u1r4"]
    with pytest.raises(ValueError, match="differ from eligible"):
        fallback.check_fallback(run, pairs, ["u1r4"])
    shards.write_json(second, saved | {"target_dataset_sha256": "0" * 64})
    with pytest.raises(ValueError, match="target pairing dataset binding differs"):
        fallback.check_fallback(run, pairs, ["u1r4"])
    shards.write_json(second, saved | {"checks": saved["checks"] | {"integrity": False}})
    with pytest.raises(ValueError, match="did not pass"):
        fallback.check_fallback(run, pairs, ["u1r4"])


def test_c4_independence_uses_observed_frame_coordinates(tmp_path, monkeypatch):
    options, link = tiny_testset("b_u1r4_test")
    source, target, overlap = (tmp_path / p for p in ("source", "target", "overlap"))
    make_testset(options, link, source, "cpu", ROOT)
    make_testset(options, slot7(link), overlap, "cpu", ROOT)
    make_testset(replace(options, seed_base=107_000_000), slot7(link), target, "cpu", ROOT)
    qualification = tmp_path / "qualification.json"
    shards.write_json(qualification, {"status": "completed", "kind": "c4_fallback_qualification",
                     "groups": {"u1r4": {"source_dataset_sha256": shards.sha256(source / "manifest.json"),
                                         "independent_seed_base": 107_000_000}}, "selected": ["u1r4"]})
    record = independent.check_independence(source, target, qualification=qualification, group="u1r4")
    assert record["independent"] and record["qualification_sha256"] == shards.sha256(qualification)
    for role in ("source", "target"):
        point = record[role]["points"][1]
        start = seed_span(2, point["seed"], 4, 4).first
        assert point["first_frame_id"] == 4 and point["last_frame_id"] == 7
        assert point["payload_seeds_low32"] == [(start + 4 * i) % 2**32 for i in range(4)]
    output = tmp_path / "collision"
    monkeypatch.setattr(sys, "argv", ["check_c4_independence.py", "--source", str(source),
                                     "--target", str(overlap), "--output", str(output)])
    assert independent.main() == 1
    failed = shards.read_json(output / "manifest.json")
    assert not failed["independent"] and len(failed["overlapping_payload_seeds_low32"]) == 8
    with pytest.raises(ValueError, match="selected fallback"):
        independent.check_independence(source, overlap, qualification=qualification, group="u1r4")


def test_c4_seed_scan_detects_known_collision():
    candidates = independent.payload_seeds(108_000_019, 19 * 2048, 2048)
    span = split_span(2, "train", {"train_seed_base": 1_000_000, "seed_stride": 1_000_000},
                      {}, 42, 16, 640_000)
    assert span.overlaps(np.asarray(candidates, dtype=np.uint64))
    assert not span.overlaps(np.asarray(independent.payload_seeds(111_000_019, 19 * 2048, 2048), dtype=np.uint64))


def test_turbo_cli_slot_override_all_rounds(tmp_path):
    experiment_path = EXPERIMENTS / "b1_turbo_u2r4.toml"
    experiment, _ = load_experiment(experiment_path)
    adapter = build_pusch(experiment.link, "cpu").adapter
    network = OuterTransformer(adapter, experiment.model.outer)
    contract = feedback_contract(experiment.model.outer)
    checkpoint = tmp_path / "training" / "weights.pt"
    checkpoint.parent.mkdir()
    value = {"format_version": 2, "layout_id": adapter.layout_id, "bp_contract": bp20_contract(),
             "model_kind": "outer", "outer": network.state_dict(),
             "model_config": {"outer": asdict(experiment.model.outer)},
             "signature": {"feedback_contract": contract}, "feedback_contract": contract}
    torch.save(value, checkpoint)
    options, _ = tiny_testset()
    target, invalid = tmp_path / "target", tmp_path / "invalid"
    metadata = make_testset(options, slot7(experiment.link), target, "cpu", ROOT)
    make_testset(options, slot7(experiment.link, frame_number=1), invalid, "cpu", ROOT)
    digest = shards.sha256(checkpoint)
    spec = (f"b1t=b1-turbo:checkpoint={checkpoint},checkpoint_sha256={digest},"
            f"pilot_override=true,pilot_source={experiment_path}")
    output = tmp_path / "eval"
    cli = [sys.executable, str(ROOT / "scripts/evaluate.py"), "--device", "cpu", "--stop", "fixed",
           "--per-frame", "--frames-per-point", "2", "--points", "tdl-a:0"]
    result = subprocess.run(cli + ["--dataset", str(target), "--output", str(output), "--receiver", spec],
                            capture_output=True, text=True, timeout=90)
    assert result.returncode == 0, result.stderr
    manifest = shards.read_json(output / "manifest.json")
    record = manifest["identity"]["checkpoint_provenance"]["b1t"]["pilot_override"]
    assert record["source_checkpoint_sha256"] == digest and record["target_layout_id"] == metadata["layout_id"]
    assert record["source_layout_id"] == adapter.layout_id
    assert all(manifest["receivers"][f"b1t@{i}"]["pilot_override"] == record for i in range(1, 4))
    with pytest.raises(ValueError, match="requested receiver kind"):
        evaluate(target, [spec.replace("=b1-turbo:", "=b1:")], tmp_path / "bad-kind", ROOT, device="cpu")
    with pytest.raises(ValueError, match="identical v2 PUSCH structure"):
        evaluate(invalid, [spec], tmp_path / "bad-layout", ROOT, device="cpu")
    with pytest.raises(ValueError, match="Checkpoint SHA256 mismatch"):
        evaluate(target, [spec.replace(digest, "0" * 64)], tmp_path / "bad-hash", ROOT, device="cpu")
    torch.save(value | {"feedback_contract": None}, checkpoint)
    with pytest.raises(ValueError, match="feedback contract mismatch"):
        evaluate(target, [spec.replace(digest, shards.sha256(checkpoint))], tmp_path / "bad-feedback", ROOT, device="cpu")


@pytest.fixture(scope="module")
def nrx_env():
    if not NRX.is_file() or not (NRX.parents[1] / ".nrx-reference-locks").is_file():
        pytest.skip("Locked NRX environment is absent")
    validation = subprocess.run([str(NRX), "-I", str(ROOT / "src/fm_receiver/nrx/environment.py"), str(ROOT)],
                                text=True, capture_output=True, timeout=30)
    if validation.returncode and "PackageNotFoundError" in validation.stderr:
        pytest.skip("Locked NRX dependencies are absent")
    assert validation.returncode == 0, validation.stderr


@pytest.fixture
def archived_nrx(nrx_env):
    b = RUNS / "b_detect_formal/jobs"
    descriptor = b / "nrx_prepare_u2r4/output/experiment.json"
    checkpoint = b / "import_m5_u2r4_42/output/nrx"
    source = b / "testset_u2r4/output"
    target = RUNS / "c3_formal/jobs/testset_pilot/output"
    if not all(p.is_file() for p in (descriptor, checkpoint / "resume.json", source / "manifest.json",
                                     target / "manifest.json")):
        pytest.skip("Frozen M5 NRX checkpoint or paired data is absent")
    return descriptor, checkpoint, source, target


def run_nrx(descriptor, checkpoint, source, target, output, *args, selection="last"):
    return subprocess.run([str(NRX), "-IB", str(ROOT / "scripts/nrx_worker.py"), "predict",
                           "--experiment", str(descriptor), "--checkpoint-dir", str(checkpoint),
                           "--checkpoint", selection, "--pilot-override-source", str(source),
                           "--dataset", str(target), "--output", str(output), "--device", "cpu",
                           "--diagnostic-prefix", "--frames-per-point", "4", "--points", "tdl-a:0,tdl-a:4", *args],
                          env=os.environ | {"CUDA_VISIBLE_DEVICES": "-1", "TF_CPP_MIN_LOG_LEVEL": "2"},
                          text=True, capture_output=True, timeout=180)


def test_nrx_formal_m5_slot7_prefix_and_replay(tmp_path, archived_nrx):
    descriptor, checkpoint, source, target = archived_nrx
    frozen = RUNS / "b_detect_formal/jobs/nrx_predict_last_u2r4_42/output/manifest.json"
    frozen_eval = RUNS / "b_detect_formal/jobs/eval_u2r4_42/output/manifest.json"
    if not frozen.is_file() or not frozen_eval.is_file():
        pytest.skip("Frozen M5 evaluation or prediction manifest is absent")
    predictions = tmp_path / "predictions"
    digest = shards.sha256(target / "manifest.json")
    process = run_nrx(*archived_nrx, predictions, "--dataset-sha256", digest)
    assert process.returncode == 0, process.stderr
    manifest = shards.read_json(predictions / "manifest.json")
    recorded = manifest["pilot_override"]
    assert recorded["m5_import_sha256"] == shards.sha256(checkpoint.parent / "manifest.json")
    assert recorded["source_descriptor_sha256"] == shards.sha256(descriptor)
    assert recorded["source_dataset_sha256"] == shards.sha256(source / "manifest.json")
    assert recorded["target_dataset_sha256"] == digest
    assert manifest["diagnostic"] and not manifest["formal"]
    assert manifest["coverage"] == {"points": [["tdl-a", 0.], ["tdl-a", 4.]], "frames_per_point": 4}
    assert shards.read_json(frozen_eval)["receivers"]["nrx"]["sha256"] == shards.sha256(frozen)
    frozen_prediction = shards.read_json(frozen)
    assert all(recorded[key] == frozen_prediction[key] for key in (
        "training_seed", "training_step", "checkpoint_selection", "checkpoint_identity"))
    assert recorded["source_layout_id"] == frozen_prediction["layout_id"]
    for entry in manifest["shards"]:
        assert entry["frames"] == 4 and entry["layout_id"] == recorded["target_layout_id"] == manifest["layout_id"]
        assert shards.load_npz(predictions / entry["predictions"])["layout_id"] == manifest["layout_id"]
    spec = [f"nrx=nrx:predictions={predictions}"]
    evaluate(target, spec, tmp_path / "replay", ROOT, device="cpu", stop="fixed", per_frame=True,
             points=(("tdl-a", 0.), ("tdl-a", 4.)), frames_per_point=4)
    replay = shards.read_json(tmp_path / "replay/manifest.json")
    assert replay["receivers"]["nrx"]["pilot_override"] == recorded
    assert replay["diagnostic"] and not replay["formal"] and len(replay["per_frame"]) == 2
    with pytest.raises(ValueError, match="prefix differs"):
        evaluate(target, spec, tmp_path / "wrong-prefix", ROOT, device="cpu", stop="fixed", per_frame=True,
                 points=(("tdl-a", 0.),), frames_per_point=4)
    shards.write_json(predictions / "manifest.json", manifest | {"dataset_sha256": "0" * 64})
    with pytest.raises(ValueError, match="another/incomplete dataset"):
        evaluate(target, spec, tmp_path / "wrong-dataset", ROOT, device="cpu", stop="fixed", per_frame=True,
                 points=(("tdl-a", 0.), ("tdl-a", 4.)), frames_per_point=4)
    shards.write_json(predictions / "manifest.json", manifest | {
        "pilot_override": recorded | {"target_dataset_sha256": "0" * 64}})
    with pytest.raises(ValueError, match="override target dataset or layout differs"):
        evaluate(target, spec, tmp_path / "wrong-binding", ROOT, device="cpu", stop="fixed", per_frame=True,
                 points=(("tdl-a", 0.), ("tdl-a", 4.)), frames_per_point=4)


def test_nrx_mcs22_cycle_best_slot7(tmp_path, nrx_env):
    run = RUNS / "nrx_long_formal/jobs"
    descriptor = run / "nrx_prepare_mcs22/output/experiment.json"
    checkpoint = run / "nrx_long_train_mcs22_42/output"
    source = RUNS / "multi_mcs_formal/jobs/testset_mcs22_u2r4/output"
    frozen = run / "predict_mcs22_42_best/output/manifest.json"
    if not all(p.is_file() for p in (descriptor, checkpoint / "manifest.json", source / "manifest.json", frozen)):
        pytest.skip("Frozen MCS 22 cycle artifacts are absent")
    options, link = tiny_testset("mcs22_u2r4_test")
    target = tmp_path / "slot7"
    metadata = make_testset(options, slot7(link), target, "cpu", ROOT)
    predictions = tmp_path / "predictions"
    process = run_nrx(descriptor, checkpoint, source, target, predictions, selection="best")
    assert process.returncode == 0, process.stderr
    manifest = shards.read_json(predictions / "manifest.json")
    expected = shards.read_json(frozen)
    assert manifest["pusch"] == expected["pusch"] == shards.pusch_identity(metadata["layout"])
    for key in ("training_step", "checkpoint_identity", "nrx_cycle"):
        assert manifest["pilot_override"][key] == manifest[key] == expected[key]
    assert manifest["pilot_override"]["checkpoint_selection"] == "best"
    evaluate(target, [f"nrx=nrx:predictions={predictions}"], tmp_path / "replay", ROOT, device="cpu", stop="fixed",
             per_frame=True, frames_per_point=4)


@pytest.mark.parametrize(("case", "message"), [
    ("fingerprint", "Inference experiment differs"), ("checkpoint", "files or digests differ"),
    ("layout", "identical v2 PUSCH structure"), ("digest", "target dataset manifest SHA256 differs"),
    ("m5-descriptor", "M5 import does not bind the descriptor"), ("seed", "seed differs from the training seed"),
])
def test_nrx_slot_override_rejects_unbound_inputs(tmp_path, archived_nrx, case, message):
    descriptor, checkpoint, source, target = archived_nrx
    args = ()
    if case in ("fingerprint", "m5-descriptor"):
        value = shards.read_json(descriptor)
        descriptor = tmp_path / "bad-experiment.json"
        changes = {"label": "different"} if case == "fingerprint" else {"implementation": {}}
        shards.write_json(descriptor, value | changes)
    elif case == "checkpoint":
        copied = tmp_path / "checkpoint"
        shutil.copytree(checkpoint, copied)
        checkpoint = copied
        pointer = checkpoint / "resume.json"
        value = shards.read_json(pointer)
        name = next(iter(value["checkpoint_hashes"]))
        value["checkpoint_hashes"][name] = "0" * 64
        shards.write_json(pointer, value)
    elif case == "layout":
        options, link = tiny_testset()
        target = tmp_path / "bad-layout"
        make_testset(options, slot7(link, frame_number=1), target, "cpu", ROOT)
    elif case == "digest":
        args = ("--dataset-sha256", "0" * 64)
    else:
        args = ("--seed", "43")
    output = tmp_path / "out"
    process = run_nrx(descriptor, checkpoint, source, target, output, *args)
    assert process.returncode != 0 and message in process.stderr
    assert not output.exists()
