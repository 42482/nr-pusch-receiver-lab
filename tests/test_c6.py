"""CPU acceptance checks for the C6 masking and role-based workflow."""

from dataclasses import replace
import hashlib
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fm_receiver.builders import build_pusch
from fm_receiver.config import OuterModelConfig, load_experiment
from fm_receiver.data import shards
from fm_receiver.data.schema import ObservationBatch
from fm_receiver.e2e_model import E2EModel
from fm_receiver.evaluation import paired
from fm_receiver.evaluation.compare import load_mu_evaluation
from fm_receiver.jobs.graph import load_pipeline
from fm_receiver.models.outer import OuterTransformer
from fm_receiver.receivers.neural import NeuralReceiverNetwork
from fm_receiver.receivers.registry import ReceiverSpec, build_pilot_override_receiver, build_receiver
from fm_receiver.runtime import seed_all
from fm_receiver.training import trainer
from fm_receiver.training.stages import TrainOptions
from fm_receiver.training.verification import check_experiment_training, stage_checked_training
from scripts import analyze_c6 as analysis, c4_common as c4, c6_common as c6
from scripts import generate_c6_pipelines as generated, train as train_cli
from scripts.analyze_c3 import Curves
from scripts.check_c6_features import check_features, compare_turbo_features
from scripts.check_c6_gate_failure import qualify, read_qualification
from scripts.evaluate_c6 import evaluate_arm
from scripts.verify_c6_inputs import verify_frozen

CONTROL_PATHS = {arm: c6.ROOT / "configs/experiments" / f"b1_{variant}_u2r4.toml"
                 for arm, variant in zip(c6.ARMS, ("mu", "mob", "turbo"), strict=True)}


def for_cpu(experiment):
    return replace(experiment, link=replace(experiment.link, runtime=replace(experiment.link.runtime, device="cpu")))


def target_link(link):
    return replace(link, system=replace(link.system, slot_number=7))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@pytest.mark.parametrize("arm,parameters", [("g0", 494980), ("g1", 494980), ("g2", 498436)])
def test_experiment_coordinates_and_parameter_counts(arm, parameters):
    old, _ = load_experiment(CONTROL_PATHS[arm])
    exp, _ = load_experiment(c6.experiment_path(arm))
    assert exp == replace(old, label=f"c6_{arm}_u2r4", model=replace(
        old.model, outer=replace(old.model.outer, zero_pilot_y=True)))
    source = build_pusch(exp.link, "cpu")
    for config in (old.model.outer, exp.model.outer):
        outer = OuterTransformer(source.adapter, config)
        assert sum(p.numel() for p in outer.parameters()) == parameters


def test_unmasked_turbo_baseline_identity_and_remaining_guards():
    exp, _ = load_experiment(CONTROL_PATHS["g2"])
    seed_all(42, "cpu")
    model = E2EModel(exp.link, "cpu", 42)
    outer = OuterTransformer(model.components.adapter, exp.model.outer)
    network = NeuralReceiverNetwork(model.components, outer)
    with torch.inference_mode():
        observation = model.generate(2, "awgn", 2.).observation
        h_hat, _ = network._pilot_ls(observation)
        feedback = network.feedback_features(torch.zeros((2, 2, model.components.adapter.encoder.n)))
        feature = outer.v2_features(observation, h_hat, feedback)
    assert hashlib.sha256(feature.numpy().tobytes()).hexdigest() == (
        "eadce176a7416a4318e33d68e2f2d30a78c9c7bdcae8d2b15bf8a80ffcce2595")
    assert digest(exp.to_dict()) == "66e673dba57fc4483a5459307bd376c9bf848c2a7aa7a0e96ee0721f773e32c1"
    assert digest(trainer.training_signature(exp, TrainOptions.from_experiment(exp, "outer", 42))) == (
        "1a3afd28453c73e3426c8e3d2340de87e72247bccfe45a981b38ecdb28e6269f")
    masked = OuterModelConfig(zero_pilot_y=True, feedback_rounds=3)
    assert masked.validate(layout_version=2) == masked
    with pytest.raises(ValueError):
        masked.validate(layout_version=1)
    for change in ({"dropout": .1}, {"chest_readout": True}, {"feedback_rounds": 2}, {"input_features": "raw-ls"}):
        with pytest.raises(ValueError):
            replace(masked, **change).validate(layout_version=2)
    link = replace(exp.link, system=replace(exp.link.system, mcs_index=22))
    with pytest.raises(ValueError, match="MCS 9"):
        OuterTransformer(build_pusch(link, "cpu").adapter, masked)


def test_turbo_real_rounds_and_slot_correct_synthetic_ls():
    exp, _ = load_experiment(c6.experiment_path("g2"))
    seed_all(42, "cpu")
    components = [build_pusch(link, "cpu") for link in (exp.link, target_link(exp.link))]
    channel = (1 + torch.arange(8).reshape(4, 2)).to(torch.complex64) / 8 + .3j
    observations = []
    for component in components:
        adapter = component.adapter
        rx = torch.einsum("au,utf->atf", channel, adapter.pilot_grid)
        rx = torch.where(adapter.pilot_mask.any(0), rx, 1.2 + .2j)
        observations.append(ObservationBatch(torch.arange(1), rx[None, None], torch.ones(1, 1, 1),
                                             adapter.layout_id))
    report = compare_turbo_features(*observations, components, exp.model.outer)
    assert report["feedback_rounds_checked"] == 3 and report["ls_max_abs_difference"] < 2e-6
    for component in components:
        network = NeuralReceiverNetwork(component, OuterTransformer(component.adapter, exp.model.outer))
        h_hat, _ = network._pilot_ls(observations[1])
        ls = h_hat[0, 0, :, :, 0]
        expected = channel[..., None, None].expand_as(ls)
        if component is components[1]:
            torch.testing.assert_close(ls, expected, atol=2e-6, rtol=0)
        else:
            assert not torch.allclose(ls, expected)


@pytest.fixture(scope="module")
def staged_checkpoints(tmp_path_factory):
    exp, _ = load_experiment(c6.experiment_path("g2"))
    exp = for_cpu(exp)
    options = TrainOptions.from_experiment(exp, "outer", 42, steps=1, validation_frames=4)
    folder = tmp_path_factory.mktemp("c6-endpoints")
    run, stage = folder / "trained", folder / "checked"
    result = trainer.train(exp, "cpu", options, run, c6.ROOT)
    assert result["step"] == 1 and result["status"] == "completed"
    rounds = [row["mapper_bce"] for row in result["validation"]["rounds"]]
    assert result["validation"]["mapper_bce"] == rounds[-1]
    assert result["validation"]["loss"] == sum(rounds) / 3
    record = check_experiment_training(run, exp, "outer", 42, 1, smoke=True, allow_instability=True)
    stage.mkdir()
    shards.write_json(stage / "manifest.json", stage_checked_training(run, stage, record))
    return stage


def test_turbo_checkpoint_normal_and_pilot_override(staged_checkpoints):
    exp, _ = load_experiment(c6.experiment_path("g2"))
    source, target = build_pusch(exp.link, "cpu"), build_pusch(target_link(exp.link), "cpu")
    weights = staged_checkpoints / "last.pt"
    digest = shards.sha256(weights)
    normal = build_receiver("b1-turbo", source, checkpoint=weights, device="cpu", hashes={},
                            checkpoint_sha256=digest)
    spec = ReceiverSpec("g2", "b1-turbo", str(weights), checkpoint_sha256=digest,
                        pilot_override=True, pilot_source=c6.experiment_path("g2"))
    moved = build_pilot_override_receiver(spec, weights, digest, target_link(exp.link), target, "cpu", {})
    assert normal.network.outer.config == moved.network.outer.config == exp.model.outer
    assert moved.network.outer.layout_id == target.adapter.layout_id
    with pytest.raises(ValueError):
        build_pilot_override_receiver(replace(spec, pilot_source=CONTROL_PATHS["g2"]), weights, digest,
                                      target_link(exp.link), target, "cpu", {})
    frozen = c4.archive("c2_formal", "b1turbo_train_u2r4_42") / "last.pt"
    if frozen.is_file():
        old = build_receiver("b1-turbo", source, checkpoint=frozen, device="cpu", hashes={})
        old_config, _ = load_experiment(CONTROL_PATHS["g2"])
        assert old.network.outer.config == old_config.model.outer


@pytest.mark.parametrize("fault", ("llr", "app", "bce1", "bce2", "input_y", "input_no"))
def test_masked_turbo_validation_instability_is_local_to_model_outputs(monkeypatch, fault):
    exp, _ = load_experiment(c6.experiment_path("g2"))
    options = TrainOptions.from_experiment(exp, "outer", 42, steps=1, validation_frames=1)
    model, _, network = trainer.build_training(exp, "cpu", options)
    sample = model.generate(1, "awgn", 2.)
    if fault == "llr":
        network.outer.register_forward_hook(lambda module, args, value: torch.full_like(value, float("nan")))
    elif fault == "app":
        decode = network.feedback_bp.decode_round

        def invalid_app(llr):
            bits, crc, app = decode(llr)
            return bits, crc, torch.full_like(app, float("inf"))

        monkeypatch.setattr(network.feedback_bp, "decode_round", invalid_app)
    elif fault.startswith("bce"):
        bce = trainer.F.binary_cross_entropy_with_logits
        calls = iter((1, 2, 3))

        def invalid_bce(*args, **kwargs):
            value = bce(*args, **kwargs)
            return torch.full_like(value, float("nan")) if next(calls) == int(fault[-1]) else value

        monkeypatch.setattr(trainer.F, "binary_cross_entropy_with_logits", invalid_bce)
    else:
        field = fault.removeprefix("input_")
        sample = replace(sample, observation=replace(sample.observation, **{
            field: torch.full_like(getattr(sample.observation, field), float("nan"))}))
    expected = FloatingPointError if fault.startswith("input_") else trainer.TrainingInstability
    with pytest.raises(expected) as exc:
        trainer.validate(SimpleNamespace(model=model, batch=lambda *a, **kw: sample), network, options)
    assert type(exc.value) is expected


def test_cli_records_unstable_g2_without_publishable_checkpoint(monkeypatch, tmp_path):
    output = tmp_path / "unstable"
    monkeypatch.setattr(sys, "argv", ["train.py", "--experiment", str(c6.experiment_path("g2")), "--stage",
                                    "outer", "--seed", "42", "--device", "cpu", "--steps", "1",
                                    "--validation-frames", "4", "--record-instability", "--output", str(output)])

    def bad_validation(*args, **kwargs):
        raise trainer.TrainingInstability("Nonfinite B1-turbo validation Mapper BCE")

    monkeypatch.setattr(trainer, "validate", bad_validation)
    assert train_cli.main() == 0
    exp, _ = load_experiment(c6.experiment_path("g2"))
    check = check_experiment_training(output, exp, "outer", 42, 1, smoke=True, allow_instability=True)
    assert check["instability"] == "nonfinite_loss_or_gradient"
    stage = tmp_path / "stage"
    stage.mkdir()
    shards.write_json(stage / "manifest.json", stage_checked_training(output, stage, check))
    assert c6.read_training(stage, "g2", 42, smoke=True)[1] is None
    assert not (stage / "last.pt").exists()


@pytest.fixture(scope="module")
def frozen(tmp_path_factory):
    if any(not path.is_dir() for path in c6.datasets().values()):
        pytest.skip("Frozen C6 datasets are unavailable")
    directories = [tmp_path_factory.mktemp(f"c6-binding-{seed}") for seed in c6.SEEDS]
    for seed, directory in zip(c6.SEEDS, directories, strict=True):
        shards.write_json(directory / "manifest.json", verify_frozen(seed))
    features = tmp_path_factory.mktemp("c6-features")
    shards.write_json(features / "manifest.json", check_features(directories))
    return directories, features


def test_frozen_formal_subset_and_required_metrics(frozen, tmp_path):
    bindings, features = frozen
    binding = c6.read_binding(bindings[0], 42)
    assert c6.read_feature_check(features, (binding,))
    selected = c6.formal_points("c2", shards.read_manifest(c6.datasets()["c2"]))
    assert len(selected) == 84 and selected.count(("tdl-a-fast", 6.)) == 1
    assert ("tdl-a-fast", 5.5) not in selected
    metrics = str((c6.frozen_evaluations(42)["c2_neural"] / "metrics.json").relative_to(c6.ROOT))
    del binding["artifacts"][metrics]
    shards.write_json(tmp_path / "manifest.json", binding)
    with pytest.raises(ValueError, match="Incomplete C6 frozen binding"):
        c6.read_binding(tmp_path, 42)


def test_actual_g2_smoke_evaluation_preserves_round_identity(frozen, staged_checkpoints, tmp_path):
    bindings, features = frozen
    role = "pilot7"
    dataset = c6.datasets()[role]
    output = tmp_path / "evaluation"
    evaluate_arm("g2", 42, role, dataset, bindings[0], features, staged_checkpoints, output,
                 device="cpu", smoke=True, points=c6.SMOKE_POINTS[role], frames_per_point=c6.SMOKE_FRAMES)
    run = load_mu_evaluation(output, invariant_receivers=c6.logical_names("g2"))
    assert run.names == ["ls-lmmse", "g2@1", "g2@2", "g2@3"]
    assert set(run.points.values()) == {16}
    binding = c6.read_binding(bindings[0], 42)
    data = shards.read_manifest(dataset), c6.dataset_digest(binding, role)
    checked = c6.read_training(staged_checkpoints, "g2", 42, smoke=True)
    analysis.read_candidate(output, data, binding, checked, "g2", 42, role, smoke=True)
    manifest = shards.read_json(output / "manifest.json")
    for index, name in enumerate(c6.logical_names("g2"), 1):
        assert manifest["receivers"][name]["iteration"] == index
        assert manifest["receivers"][name]["trajectory"] == "g2"
        assert manifest["receivers"][name]["sha256"] == checked[1]["sha256"]


def test_c2_formal_evaluator_has_no_frame_limit_and_keeps_reference_on_instability(
        monkeypatch, frozen, tmp_path):
    bindings, features = frozen
    dataset = c6.datasets()["c2"]
    checkpoint_dir = tmp_path / "check"
    check_sha = "0" * 64
    monkeypatch.setattr(c6, "read_training", lambda *args, **kw: ({}, None, check_sha))

    def capture(directory, specs, output, root, **kwargs):
        assert directory == dataset
        assert [spec.name for spec in specs] == ["b0"]
        assert kwargs["stop"] == "fixed" and kwargs["per_frame"]
        assert kwargs["frames_per_point"] is None and len(kwargs["points"]) == 84
        assert kwargs["columns"] == c6.evaluation_columns("g2", 42, "c2", check_sha, nonfinite=True)

    monkeypatch.setattr(paired, "evaluate", capture)
    evaluate_arm("g2", 42, "c2", dataset, bindings[0], features, checkpoint_dir, tmp_path / "eval", device="cpu")


def test_role_pairing_and_formal_classification():
    a_grid = [("tdl-a", snr / 2) for snr in range(-12, 21)]
    grids = {"b": a_grid, "pilot7": a_grid, "c2": [*a_grid,
             *(("tdl-c300", snr / 2) for snr in range(-12, 21)),
             *((scene, snr / 2) for scene in ("tdl-a-fast", "double-tdl") for snr in range(12, 21))]}
    keys = [(seed, arm) for seed in c6.SEEDS for arm in (*c6.CONTROLS, *c6.CONTROLS.values())]
    curves = {}
    for role, grid in grids.items():
        ids, errors = {}, {}
        for index, point in enumerate(grid):
            ids[point] = np.arange(32) + index * 32
            flags = np.zeros((len(keys), 32, 2), dtype=bool)
            if point[1] < 2:
                flags[:, :16] = True
            if role == "pilot7":
                for row, (_, arm) in enumerate(keys):
                    if arm == "b1":
                        flags[row] = True
            errors[point] = flags
        curves[role] = Curves(ids, keys, errors)
    np.testing.assert_array_equal(curves["b"].ids[a_grid[0]], curves["c2"].ids[a_grid[0]])
    with pytest.raises(ValueError, match="certified"):
        analysis.difference({}, "bad pairing", analysis.A_X10, [(1, "b", "g0"), (-1, "c2", "b1")],
                            seed=42, a="g0", b="b1")
    rows = [{"arm": arm, "seed": seed, "status": "completed"} for arm, seed in c6.TRAININGS]
    tables, decision = analysis.summarize(curves, rows, replicates=25)
    assert all(row["adoption"] == "no-cost replacement" and row["high_speed_retained"] and row["tdl_c_retained"]
               for row in decision.values())
    change = next(row for row in tables["differences"] if row["effect"] == "difference of slot changes"
                  and row["a"] == "(g0@7 - g0@0)" and row["metric"] == "x10")
    assert change["estimate_kind"] == "censored" and change["delta_lo"] == -np.inf
    assert any(row["effect"] == "descriptive" and row["a"] == "g2@3" and row["b"] == "g2@1"
               for row in tables["differences"])
    assert analysis.summarize(curves, rows, smoke=True, replicates=5)[1] is None


@pytest.mark.parametrize("slot,cost,label", [
    ("improvement", (0., .04), "slot invariance not established (slot 7 improves)"),
    ("degradation", (0., .04), "slot dependence remains"),
    ("observationally equivalent", (.11, .2), "slot invariant with cost"),
    ("observationally equivalent", (.05, np.inf), "slot invariant, cost undetermined"),
    ("seed disagreement", (0., .04), "slot invariance not established"),
])
def test_adoption_boundaries_and_missing_seed(slot, cost, label):
    rows = {seed: dict(ci_lo=cost[0], ci_hi=cost[1]) for seed in c6.SEEDS}
    assert analysis.adoption(dict.fromkeys(c6.SEEDS, "completed"), slot, rows, rows) == label
    assert analysis.adoption({42: "completed"}, slot, rows, rows) == "unavailable"


@pytest.mark.parametrize("name,build", [(c6.MAIN_PIPELINE, generated.main_graph),
                                        (c6.FALLBACK_PIPELINE, generated.fallback_graph)])
def test_c6_graph_order_and_coordinates(name, build, tmp_path):
    path = generated.PIPELINES / f"{name}.toml"
    assert path.read_text() == generated.render(name, build(), generator="scripts/generate_c6_pipelines.py", nrx=False)
    graph = load_pipeline(path)
    for task in graph.jobs.values():
        for smoke in (False, True):
            argv, _, _ = graph.render(task.name, c6.ROOT, tmp_path, smoke=smoke, resume=True)
            assert all("{job:" not in arg for arg in argv)
    if name == c6.FALLBACK_PIPELINE:
        assert list(graph.dependencies) == [c6.QUALIFICATION_JOB, c6.ANALYSIS_JOB, c6.REPORT_JOB]
        assert all(not task.gpu and task.local_only for task in graph.jobs.values())
        return
    assert len(graph.jobs) == 41
    assert list(graph.dependencies)[:6] == [c6.training_name("g2", seed, stage)
                                           for seed in c6.SEEDS for stage in ("gate", "train", "check")]
    evaluations = 0
    for arm, seed in c6.TRAININGS:
        for stage in ("gate", "train", "check"):
            task = graph.jobs[c6.training_name(arm, seed, stage)]
            assert (task.local_only, task.prefer, task.gpu) == (
                arm == "g2", "local" if arm == "g2" else "remote", stage != "check")
        train = graph.jobs[c6.training_name(arm, seed, "train")]
        assert "--record-instability" in train.command and train.smoke_args[:2] == ("--steps", "1")
        for role in c6.ROLES:
            task = graph.jobs[c6.evaluation_name(arm, seed, role)]
            assert task.gpu and task.local_only and task.prefer == "local"
            assert set(task.deps) == {c6.binding_name(seed), c6.FEATURE_JOB, c6.training_name(arm, seed)}
            assert task.smoke_args[:3] == ("--smoke", "--frames-per-point", "16")
            assert shards.parse_points(task.smoke_args[-1]) == c6.SMOKE_POINTS[role]
            evaluations += 1
    assert evaluations == 18


@pytest.mark.parametrize("case", ("single", "all", "mixed"))
def test_c6_gate_fallback(tmp_path, monkeypatch, case):
    failed = c6.TRAININGS if case == "all" else (("g2", 42),)
    graph = load_pipeline(generated.PIPELINES / f"{c6.MAIN_PIPELINE}.toml")
    jobs = {name: {"status": "completed"} for name in graph.jobs}
    for name in (c6.ANALYSIS_JOB, c6.REPORT_JOB):
        jobs[name]["status"] = "blocked_dependency"
    for arm, seed in failed:
        gate = c6.training_name(arm, seed, "gate")
        for name in c6.training_names(arm, seed) - {gate}:
            jobs[name]["status"] = "blocked_dependency"
        jobs[gate].update(status="overfit_failed", dispatch="test", exit_code=2)
        parent = tmp_path / "jobs" / gate
        output = parent / "output"
        output.mkdir(parents=True)
        shards.write_json(parent / "job-test.status.json", jobs[gate])
        exp, _ = load_experiment(c6.experiment_path(arm))
        exp = for_cpu(exp)
        options = TrainOptions.from_experiment(exp, "outer", seed, overfit=True)
        shards.write_json(output / "manifest.json", dict(
            device="cpu", status="overfit_failed", formal_training=False, options={"overfit": True},
            overfit_passed=False, step=options.steps, signature=trainer.training_signature(exp, options),
            label=exp.label, seed=seed))
    if case == "mixed":
        jobs[c6.evaluation_name("g0", 42, "b")]["status"] = "interrupted"
    shards.write_json(tmp_path / "state.json", dict(status="failed", formal=True, smoke=False, jobs=jobs,
                                                   pipeline={"name": graph.name, "sha256": graph.sha256}))
    if case == "mixed":
        with pytest.raises(ValueError, match="Unexpected main job status"):
            qualify(tmp_path)
        return
    frozen = {seed: tmp_path / f"frozen-{seed}" for seed in c6.SEEDS}
    monkeypatch.setattr(c6, "frozen_evaluations", lambda seed, root: {"slot0": frozen[seed]})
    reports = c6.report_inputs(tmp_path, failed)
    for directory in {*c6.analysis_inputs(tmp_path, failed).values(), *reports}:
        directory.mkdir(parents=True)
        shards.write_json(directory / "manifest.json", {"status": "completed"})
        if directory in reports:
            shards.write_json(directory / "metrics.json", [])
    record = qualify(tmp_path)
    assert {tuple(row) for row in record["failed_gates"]} == set(failed)
    assert len(record["blocked_jobs"]) == 5 * len(failed) + 2
    qualification = tmp_path / "qualification.json"
    shards.write_json(qualification, record)
    assert read_qualification(tmp_path, qualification) == list(failed)
    shards.write_json(reports[0] / "metrics.json", ["changed"])
    with pytest.raises(ValueError, match="changed"):
        read_qualification(tmp_path, qualification)
