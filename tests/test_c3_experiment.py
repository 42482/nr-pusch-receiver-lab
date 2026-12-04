"""CPU checks for the C3 experiment definitions, data contract and job graph."""

from dataclasses import replace
from pathlib import Path
import sys

import pytest
import torch

from fm_receiver.config import load_experiment, load_testset
from fm_receiver.data.datasets import make_testset
from fm_receiver.e2e_model import E2EModel
from fm_receiver.jobs.graph import load_pipeline
from fm_receiver.models.outer import OuterTransformer
from fm_receiver.training.stages import TrainOptions
from fm_receiver.training.trainer import TrainingInstability
from fm_receiver.training.verification import check_experiment_training
from scripts import analyze_c3, c3_common as c3, check_c3_pairing
from scripts.train import main as train_main

from .test_c3 import tiny_toml

ROOT = Path(__file__).resolve().parents[1]


def test_c3_experiment_configs_and_parameter_counts():
    counts = {}
    for arm in c3.A_ARMS + c3.D_ARMS:
        experiment, _ = load_experiment(c3.experiment_path(arm))
        base, _ = load_experiment(c3.experiment_path(arm[0] + "0"))
        if arm.startswith("a"):
            mode = dict(zip(c3.A_ARMS, ("ls", "cdm-ls", "raw-ls", "pilot-symbols", "y-only"), strict=True))[arm]
            expected = replace(base, label=experiment.label, model=replace(base.model, outer=replace(
                base.model.outer, input_features=mode)))
        elif arm in ("d1", "d2", "d3"):
            structure = {"d1": {"num_layers": 4}, "d2": {"num_layers": 6},
                         "d3": {"num_layers": 4, "d_model": 256, "embed_channels": (128, 256), "ffn_dim": 1024}}
            expected = replace(base, label=experiment.label, model=replace(base.model, outer=replace(
                base.model.outer, **structure[arm])))
        elif arm == "d4":
            outer = replace(base.training.stages["outer"], steps=80000, patience=321)
            expected = replace(base, training=replace(base.training, stages={"outer": outer}))
        else:
            expected = base
        assert experiment == expected
        TrainOptions.from_experiment(experiment, "outer", 42)
        adapter = E2EModel(experiment.link, "cpu", 42).components.adapter
        model = OuterTransformer(adapter, experiment.model.outer)
        counts[arm] = sum(p.numel() for p in model.parameters())
    print("C3 trainable parameters", counts)
    assert counts["a0"] == counts["a1"] == counts["a2"]
    assert counts["a0"] - counts["a3"] == 12 * 64 * 9
    assert counts["a0"] - counts["a4"] == 16 * 64 * 9
    assert counts["d0"] == counts["d4"]
    assert counts["d0"] < counts["d1"] < counts["d2"] < counts["d3"]
    assert counts["d1"] - counts["d0"] == counts["d2"] - counts["d1"]


def test_c3_slot7_configs():
    old, old_link, _ = load_testset(ROOT / "configs/testsets/b_u2r4_test.toml")
    new, new_link, _ = load_testset(ROOT / "configs/testsets/c3_pilot_u2r4_test.toml")
    assert new == replace(old, name=new.name, system=new.system, channels=("tdl-a",))
    assert new_link == replace(old_link, system=replace(old_link.system, slot_number=7))
    assert len(new.snr_db) == 33 and new.frames_per_point == 2048 and new.store_channel


@pytest.mark.parametrize("change,pairing", [("exact", "exact"), ("small", "numerically_equivalent"),
                                            ("large", "failed"), ("bits", "failed"), ("smoke", "exact")])
def test_persisted_pairing(tmp_path, monkeypatch, change, pairing):
    testset, source, _ = load_testset(ROOT / "configs/testsets/b_u2r4_test.toml")
    target = replace(source, system=replace(source.system, slot_number=7))
    testset = replace(testset, channels=("tdl-a",), snr_db=(0., 4.), frames_per_point=4,
                      batch_size=2, shard_frames=2)
    original = E2EModel.generate

    def generate(model, *args, **kwargs):
        batch = original(model, *args, **kwargs)
        if model.config.system.slot_number == 7:
            if change == "small":
                batch.observation.y.mul_(1.000001)
            elif change == "large":
                batch.h_true.mul_(1.002)
            elif change == "bits":
                batch.labels.mapper_bits[0, 0, 0] = 1 - batch.labels.mapper_bits[0, 0, 0]
        return batch

    monkeypatch.setattr(E2EModel, "generate", generate)
    frozen, new = tmp_path / "frozen", tmp_path / "new"
    make_testset(testset, source, frozen, "cpu", ROOT)
    smoke = change == "smoke"
    make_testset(testset, target, new, "cpu", ROOT, diagnostic=smoke, frame_limit=2 if smoke else None,
                 points=[("tdl-a", 4.)] if smoke else None)
    result = check_c3_pairing.check_pairing(frozen, new, smoke=smoke)
    assert result["status"] == "completed" and result["pairing"] == pairing
    assert result["source"]["device"] == result["target"]["device"] == "cpu"
    assert result["source"]["precision"] == result["target"]["precision"] == "single"
    if change == "small":
        assert 0 < result["differences"]["data_re_y"]["max_rel"] <= 1e-5
    if change == "large":
        assert result["differences"]["h_true"]["max_rel"] > 1e-5 and result["checked_frames"] == 8
    if change == "bits":
        assert "mapper_bits" in result["reason"]
    if smoke:
        assert result["points"] == [{"channel": "tdl-a", "snr_db": 4., "seed": 99000001,
                                     "first_frame_id": 4, "frames": 2}]


def test_analysis_and_stability():
    analyze_c3.self_test()
    rows = [{"step": step, "mapper_bce": bce} for step, bce in enumerate([.5, .61, .62, .61, .6, .62, .64,
                                                                        .65, .62, .61])]
    assert analyze_c3.stability(rows[:9], None) == (None, None)
    assert analyze_c3.stability(rows, None) == ("five_validations_above_prior_best_by_20pct", 9)


def test_nonfinite_capacity_training_is_a_checked_unavailable_endpoint(tmp_path, monkeypatch):
    path = tiny_toml(tmp_path, mode="ls")
    run = tmp_path / "run"

    def fail(*args):
        raise TrainingInstability("Nonfinite training loss")

    monkeypatch.setattr("fm_receiver.training.trainer.optimizer_step", fail)
    monkeypatch.setattr(sys, "argv", ["train.py", "--experiment", str(path), "--stage", "outer", "--device", "cpu",
                                     "--seed", "42", "--output", str(run), "--record-instability"])
    assert train_main() == 0
    experiment, _ = load_experiment(path)
    with pytest.raises(ValueError, match="Expected completed formal training"):
        check_experiment_training(run, experiment, "outer", 42, 1)
    result = check_experiment_training(run, experiment, "outer", 42, 1, allow_instability=True)
    assert result["instability"] == "nonfinite_loss_or_gradient" and result["last_checkpoint_sha256"] is None


def test_pipeline_renders_and_preserves_local_data_dependencies():
    graph = load_pipeline(ROOT / "configs/pipelines/c3_ablation.toml")
    assert len(graph.jobs) == 62
    expected_local = {"check_pilot_pairing", "latency", "analyze_c3", "report"} | {
        f"{prefix}_{seed}" for seed in c3.SEEDS for prefix in ("import_a0", "import_d0", "eval_a", "eval_d")}
    assert {name for name, task in graph.jobs.items() if task.local_only} == expected_local
    assert graph.jobs["check_pilot_pairing"].deps == ("testset_pilot",)
    assert not graph.jobs["check_pilot_pairing"].gpu
    for name, job in graph.jobs.items():
        for smoke in (False, True):
            argv, _, _ = graph.render(name, ROOT, ROOT / "results/runs/c3-test", smoke=smoke)
            assert all("{" not in arg and "}" not in arg for arg in argv)
        if name.startswith("eval_"):
            assert "--per-frame" in job.command and "fixed" in job.command
    for seed in c3.SEEDS:
        name = f"d4_train_{seed}"
        assert graph.references[name] == {f"import_d0_{seed}"}
        assert "--allow-source-change" in graph.jobs[name].command
        assert "40001" in graph.jobs[name].smoke_args
        assert f"import_d0_{seed}" in graph.dependencies[f"d4_check_{seed}"]
        for arm in c3.A_ARMS[1:] + c3.D_ARMS[1:-1]:
            assert graph.jobs[f"{arm}_train_{seed}"].deps == (f"{arm}_gate_{seed}",)
