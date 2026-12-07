"""CPU checks for C5 feature masking, frozen analysis and gate recovery."""

from dataclasses import replace
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fm_receiver.builders import build_pusch
from fm_receiver.config import LinkConfig, OuterModelConfig, load_experiment
from fm_receiver.data import shards
from fm_receiver.data.schema import ObservationBatch
from fm_receiver.decoders.tb import bp20_contract
from fm_receiver.e2e_model import E2EModel
from fm_receiver.evaluation.paired import BATCH_SIZE
from fm_receiver.jobs.graph import load_pipeline
from fm_receiver.models.outer import OuterTransformer
from fm_receiver.receivers.neural import NeuralReceiverNetwork
from fm_receiver.receivers.registry import ReceiverSpec, build_pilot_override_receiver, build_receiver
from fm_receiver.runtime import seed_all
from fm_receiver.training.stages import TrainOptions
from fm_receiver.training.trainer import training_signature
from scripts import analyze_c4, analyze_c5 as analysis, c5_common as c5, generate_c5_pipelines as generated
from scripts.analyze_c3 import Curves
from scripts.check_c5_features import check_features, compare_features
from scripts.check_c5_gate_failure import qualify, read_qualification
from scripts.evaluate_c5 import evaluate_arm
from scripts.verify_c5_inputs import verify_frozen

CONTROL_PATHS = {"f0": c5.ROOT / "configs/experiments/c3/d1.toml", "f1": c5.ROOT / "configs/experiments/c4/e1.toml"}
CONTROL_DIGESTS = {
    "f0": ("3973a69a538ea34fb1683fce45b6b861bf3d4362e4b98e7a46e8b2652d1d5b25",
           "d28e2bc9a8b151fc6ad6d6ba4f24a5055bdf39b333eb641a38f849bbc3cabcde",
           "977beb0ccc5f353c80f693361fe6a18491796ac0e0427b95001cbbfb66b4e86d"),
    "f1": ("93f1140068a2165afd064914f3ace54f588116c002633b6de8c28b0f014533f8",
           "72fa8323aa9b11f77b88e04ba6f2c734afbe3bb9f62ced7d96909a5be5fb5b03",
           "e2d0ff8b8db79a2330664a40d47f4d207c842042228b65d7f81e2b7a6bdef485"),
}


def identity_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def target_link(link):
    return replace(link, system=replace(link.system, slot_number=7))


@pytest.mark.parametrize("arm", c5.ARMS)
def test_experiment_and_unchanged_control(arm):
    control, _ = load_experiment(CONTROL_PATHS[arm])
    experiment, _ = load_experiment(c5.experiment_path(arm))
    assert experiment.label == f"c5_{arm}_mcs22_u2r4"
    assert experiment == replace(control, label=experiment.label, model=replace(
        control.model, outer=replace(control.model.outer, zero_pilot_y=True)))
    seed_all(42, "cpu")
    model = E2EModel(control.link, "cpu", 42)
    outer = OuterTransformer(model.components.adapter, control.model.outer)
    network = NeuralReceiverNetwork(model.components, outer)
    with torch.inference_mode():
        observation = model.generate(2, "awgn", 14.).observation
        h_hat, _ = network._outer_channel_estimate(observation)
        features = outer.v2_features(observation, h_hat)
    signature = training_signature(control, TrainOptions.from_experiment(control, "outer", 42))
    assert (hashlib.sha256(features.numpy().tobytes()).hexdigest(), identity_digest(control.to_dict()),
            identity_digest(signature)) == CONTROL_DIGESTS[arm]
    masked = OuterTransformer(model.components.adapter, experiment.model.outer)
    counts = [sum(p.numel() for p in module.parameters()) for module in (outer, masked)]
    assert counts == [892556, 892556]
    assert list(outer.state_dict()) == list(masked.state_dict())
    assert "zero_pilot_y" not in control.to_dict()["model"]["outer"]
    assert training_signature(experiment, TrainOptions.from_experiment(
        experiment, "outer", 42))["model_config"]["outer"]["zero_pilot_y"] is True


@pytest.mark.parametrize("mode", ("ls", "cdm-ls", "raw-ls"))
def test_mask_preserves_observation_and_ls_before_scaling(mode):
    experiment, _ = load_experiment(c5.experiment_path("f0"))
    seed_all(42, "cpu")
    model = E2EModel(experiment.link, "cpu", 42)
    adapter = model.components.adapter
    config = replace(experiment.model.outer, input_features=mode)
    outer = OuterTransformer(adapter, config)
    control = OuterTransformer(adapter, replace(config, zero_pilot_y=False))
    observation = model.generate(2, "awgn", 14.).observation
    before = observation.y.clone()
    h_hat, _ = NeuralReceiverNetwork(model.components, outer)._outer_channel_estimate(observation)
    mask = adapter.pilot_mask.any(0)
    expected_y = before[:, 0].masked_fill(mask, 0)
    expected_scale2 = expected_y.abs().square().mean((1, 2, 3), keepdim=True)
    y, scale2 = outer._v2_y_and_scale2(observation.y[:, 0])
    assert torch.equal(y, expected_y) and torch.equal(scale2, expected_scale2)
    assert mask.sum() == 48 and not y[..., mask].any()
    feature = outer.v2_features(observation, h_hat)
    old = control.v2_features(observation, h_hat)
    normalized_y = expected_y / expected_scale2.sqrt()
    assert torch.equal(feature[:, :8], torch.stack((normalized_y.real, normalized_y.imag), dim=2).flatten(1, 2))
    noise = (observation.no.reshape(-1, 1, 1, 1) / expected_scale2).log10()
    assert torch.equal(feature[:, 26:], noise.expand_as(feature[:, 26:]))
    _, unmasked_scale2 = control._v2_y_and_scale2(before[:, 0])
    torch.testing.assert_close(feature[:, 8:24] * expected_scale2.sqrt(),
                               old[:, 8:24] * unmasked_scale2.sqrt(), rtol=2e-6, atol=1e-7)
    assert torch.equal(observation.y, before)


@pytest.mark.parametrize("overrides", [{"input_features": "y-only"}, {"input_features": "pilot-symbols"},
                                       {"feedback_rounds": 3}, {"zero_pilot_y": 1}])
def test_mask_config_rejects_invalid_combinations(tmp_path, overrides):
    path = tmp_path / "configs" / "experiment.toml"
    path.parent.mkdir()
    spec = c5.experiment_path("f0").read_text().replace("../../system/pusch_4prb_mcs22_u2r4.toml", "system.toml")
    path.with_name("system.toml").write_text((c5.ROOT / "configs/system/pusch_4prb_mcs22_u2r4.toml").read_text())
    options = {"zero_pilot_y": True} | overrides
    fields = "\n".join(f"{k} = {json.dumps(v)}" for k, v in options.items())
    path.write_text(spec.replace("zero_pilot_y = true", fields))
    with pytest.raises(ValueError, match="zero_pilot_y"):
        load_experiment(path)
    with pytest.raises(ValueError, match="zero_pilot_y"):
        OuterModelConfig(**options).validate(layout_version=2)


def test_mask_config_rejects_layout_v1(tmp_path):
    path = tmp_path / "configs" / "experiment.toml"
    path.parent.mkdir()
    path.write_text(c5.experiment_path("f0").read_text().replace("../../system/pusch_4prb_mcs22_u2r4.toml", "link.toml"))
    path.with_name("link.toml").write_text((c5.ROOT / "configs/system/pusch_4prb_mcs9.toml").read_text())
    with pytest.raises(ValueError, match="zero_pilot_y"):
        load_experiment(path)
    with pytest.raises(ValueError, match="zero_pilot_y"):
        OuterTransformer(build_pusch(LinkConfig(), "cpu").adapter, OuterModelConfig(zero_pilot_y=True))


@pytest.mark.parametrize("arm", c5.ARMS)
def test_known_channel_recovery_and_paired_features(arm):
    experiment, _ = load_experiment(c5.experiment_path(arm))
    components = [build_pusch(link, "cpu") for link in (experiment.link, target_link(experiment.link))]
    channel = (1 + torch.arange(8).reshape(4, 2)).to(torch.complex64) / 8 + 0.3j
    observations = []
    for part in components:
        adapter = part.adapter
        rx = torch.einsum("au,utf->atf", channel, adapter.pilot_grid)
        rx = torch.where(adapter.pilot_mask.any(0), rx, 1.2 + 0.2j)
        observations.append(ObservationBatch(torch.arange(1), rx[None, None], torch.ones(1, 1, 1),
                                             adapter.layout_id))
    config = experiment.model.outer
    result = compare_features(*observations, components, config)
    assert result["ls_max_abs_difference"] < 1e-6
    target = components[1]
    wrong = components[0]
    for part in (target, wrong):
        outer = OuterTransformer(part.adapter, config)
        network = NeuralReceiverNetwork(part, outer)
        observation = observations[1]
        h_hat, _ = network._outer_channel_estimate(observation)
        feature = outer.v2_features(observation, h_hat)
        ls = torch.complex(feature[:, 8:24:2], feature[:, 9:24:2]).unflatten(1, (4, 2))
        _, scale2 = outer._v2_y_and_scale2(observation.y[:, 0])
        expected = channel[None, :, :, None, None].expand_as(ls) / scale2.sqrt()[:, None]
        if config.input_features == "raw-ls":
            expected = expected.masked_fill(~target.adapter.pilot_mask, 0)
        if part is target:
            torch.testing.assert_close(ls, expected, atol=2e-6, rtol=0)
        else:
            assert not torch.allclose(ls, expected, atol=2e-6, rtol=0)


@pytest.mark.parametrize("arm", c5.ARMS)
def test_old_and_masked_checkpoint_load_and_override(tmp_path, arm):
    old, _ = load_experiment(CONTROL_PATHS[arm])
    new, _ = load_experiment(c5.experiment_path(arm))
    source, target = build_pusch(old.link, "cpu"), build_pusch(target_link(old.link), "cpu")
    for experiment, path, wrong in ((old, CONTROL_PATHS[arm], c5.experiment_path(arm)),
                                    (new, c5.experiment_path(arm), CONTROL_PATHS[arm])):
        config = experiment.model.outer
        weights = tmp_path / f"{experiment.label}.pt"
        archive = c5.ROOT / "results/runs" / ("c3_formal" if arm == "f0" else "c4_formal")
        frozen = archive / "jobs" / f"{c5.CONTROLS[arm]}_check_42" / "output" / "last.pt"
        if experiment is old and frozen.is_file():
            weights = frozen
        else:
            outer = OuterTransformer(source.adapter, config)
            torch.save({"format_version": 2, "layout_id": source.adapter.layout_id, "bp_contract": bp20_contract(),
                        "model_kind": "outer", "model_config": {"outer": config.to_dict()},
                        "outer": outer.state_dict()}, weights)
        digest = shards.sha256(weights)
        normal = build_receiver("b1", source, checkpoint=weights, device="cpu", hashes={}, checkpoint_sha256=digest)
        assert normal.network.outer.config == config
        spec = ReceiverSpec(arm, "b1", reference=str(weights), checkpoint_sha256=digest,
                            pilot_override=True, pilot_source=path)
        overridden = build_pilot_override_receiver(spec, weights, digest, target_link(old.link), target, "cpu", {})
        assert overridden.network.outer.config == config
        assert overridden.network.outer.layout_id == target.adapter.layout_id
        with pytest.raises(ValueError, match="original B1 experiment"):
            build_pilot_override_receiver(replace(spec, pilot_source=wrong), weights, digest,
                                          target_link(old.link), target, "cpu", {})


@pytest.fixture(scope="module")
def frozen_bindings(tmp_path_factory):
    if not (c5.ROOT / "results/runs/c4_formal/state.json").is_file():
        pytest.skip("Frozen C4 inputs are unavailable")
    paths = []
    for seed in c5.SEEDS:
        path = tmp_path_factory.mktemp("c5-binding")
        shards.write_json(path / "manifest.json", verify_frozen(seed))
        paths.append(path)
    return paths


def test_frozen_binding_tamper_and_real_feature_check(tmp_path, frozen_bindings):
    report = check_features(frozen_bindings)
    assert report["frames"] == 64 and set(report["arms"]) == set(c5.ARMS)
    for alteration in ("hash", "missing"):
        binding = shards.read_json(frozen_bindings[0] / "manifest.json")
        relative = str((c5.frozen_evaluations(42)["slot0"] / "metrics.json").relative_to(c5.ROOT))
        if alteration == "hash":
            binding["artifacts"][relative] = "0" * 64
        else:
            del binding["artifacts"][relative]
        shards.write_json(tmp_path / "manifest.json", binding)
        with pytest.raises(ValueError, match="digest|required frozen input"):
            c5.read_binding(tmp_path, 42)


def test_formal_batch_prefix_and_frame_alignment(frozen_bindings):
    frozen_data = c5.datasets()[0]
    metadata = shards.read_manifest(frozen_data)
    point = c5.FEATURE_POINT
    prefixes = analyze_c4.input_prefixes(frozen_data, metadata, [point], frames=c5.SMOKE_FRAMES)
    path = c5.frozen_evaluations(42)["slot0"]
    manifest = shards.read_json(path / "manifest.json")
    entry = next(e for e in manifest["per_frame"] if (e["channel"], e["snr_db"]) == point)
    frozen = shards.load_npz(path / entry["path"])
    assert c5.SMOKE_FRAMES == BATCH_SIZE
    assert prefixes[point] != (entry["input_sha256"], entry["observation_sha256"])
    fields = {key: val for key, val in frozen.items() if key.startswith("ls-lmmse/")}
    archived = SimpleNamespace(ids={point: frozen["frame_ids"]}, invariant_flags={point: fields},
                               digests={point: (entry["input_sha256"], entry["observation_sha256"])})
    candidate = SimpleNamespace(ids={point: frozen["frame_ids"][:16].copy()}, digests=prefixes,
                                 invariant_flags={point: {key: value[:16] for key, value in fields.items()}})
    analyze_c4.verify_invariant(archived, candidate, prefix_digests=prefixes)
    candidate.ids[point][[0, 1]] = candidate.ids[point][[1, 0]]
    with pytest.raises(ValueError, match="frame IDs"):
        analyze_c4.verify_invariant(archived, candidate, prefix_digests=prefixes)


def test_nonfinite_arm_evaluates_reference_only(tmp_path, monkeypatch, frozen_bindings):
    from fm_receiver.evaluation import paired

    training = tmp_path / "training"
    training.mkdir()
    experiment, _ = load_experiment(c5.experiment_path("f0"))
    signature = training_signature(experiment, TrainOptions.from_experiment(experiment, "outer", 42))
    layout_id = shards.read_manifest(c5.datasets()[0])["layout_id"]
    source = {"status": "failed", "signature": signature, "step": 10, "instability": "nonfinite_loss_or_gradient"}
    shards.write_json(training / "training_manifest.json", source)
    source_sha = shards.sha256(training / "training_manifest.json")
    record = {"status": "completed", "kind": "experiment_training_check", "label": experiment.label,
              "seed": 42, "stage": "outer", "target_steps": 40000, "formal_training": True, "step": 10,
              "checkpoint_path": None, "last_checkpoint_sha256": None, "instability": source["instability"],
              "layout_id": layout_id, "training_manifest_sha256": source_sha, "signature": signature,
              "files": {"training_manifest.json": source_sha}, "history_path": None}
    shards.write_json(training / "manifest.json", record)
    features = tmp_path / "features"
    features.mkdir()
    binding = c5.read_binding(frozen_bindings[0], 42)
    shards.write_json(features / "manifest.json", {
        "status": "completed", "kind": "c5_feature_check", "point": list(c5.FEATURE_POINT),
        "frames": c5.FEATURE_FRAMES, "arms": dict.fromkeys(c5.ARMS),
        "dataset_sha256": {str(slot): c5.dataset_digest(binding, slot) for slot in c5.SLOTS},
    })
    monkeypatch.setattr("fm_receiver.paths.DATA_ROOT", tmp_path)
    captured = {}

    def fake_evaluate(dataset, specs, output, root, **kwargs):
        captured.update(specs=specs, **kwargs)

    monkeypatch.setattr(paired, "evaluate", fake_evaluate)
    evaluate_arm("f0", 42, 7, c5.datasets()[7], frozen_bindings[0], features, training,
                 tmp_path / "evaluation", device="cpu")
    assert [spec.name for spec in captured["specs"]] == ["b0"]
    assert captured["dataset_sha256_expected"] == c5.dataset_digest(binding, 7)
    assert captured["columns"] == c5.evaluation_columns("f0", 42, 7, shards.sha256(training / "manifest.json"),
                                                        nonfinite=True)
    shards.write_json(training / "training_manifest.json", source | {"step": 11})
    with pytest.raises(ValueError, match="digest"):
        c5.read_training(training, "f0", 42, smoke=False)


@pytest.mark.parametrize("name", (c5.MAIN_PIPELINE, c5.FALLBACK_PIPELINE))
def test_generated_c5_graph(name, tmp_path):
    path = generated.PIPELINES / f"{name}.toml"
    assert path.read_text() == generated.render(name, dict(generated.configurations())[name],
                                               generator="scripts/generate_c5_pipelines.py", nrx=False)
    graph = load_pipeline(path)
    for task in graph.jobs.values():
        assert task.local_only == (task.command[0] not in ("scripts/train.py", "scripts/check_training.py"))
        for smoke in (False, True):
            argv, _, _ = graph.render(task.name, c5.ROOT, tmp_path, smoke=smoke, resume=True)
            assert all("{job:" not in token for token in argv)
    if name == c5.MAIN_PIPELINE:
        assert len(graph.jobs) == 25
        for arm, seed in c5.TRAININGS:
            train = graph.jobs[c5.training_name(arm, seed, "train")]
            assert train.deps == (c5.training_name(arm, seed, "gate"),)
            assert "--record-instability" in train.command and train.smoke_args[:2] == ("--steps", "1")
            check = graph.jobs[c5.training_name(arm, seed)]
            assert not check.gpu and "--allow-instability" in check.command
            for slot in c5.SLOTS:
                evaluation = graph.jobs[c5.evaluation_name(arm, seed, slot)]
                assert evaluation.gpu and evaluation.local_only
                assert set(evaluation.deps) == {check.name, c5.FEATURE_JOB, c5.binding_name(seed)}
                assert evaluation.smoke_args[:3] == ("--smoke", "--frames-per-point", "16")
                assert "tdl-a:14" in evaluation.smoke_args[-1]
    else:
        assert set(graph.jobs) == {c5.QUALIFICATION_JOB, c5.ANALYSIS_JOB, c5.REPORT_JOB}
        assert all(not task.gpu for task in graph.jobs.values())
        assert graph.jobs[c5.ANALYSIS_JOB].deps == (c5.QUALIFICATION_JOB,)
        assert set(graph.jobs[c5.REPORT_JOB].deps) == {c5.QUALIFICATION_JOB, c5.ANALYSIS_JOB}


def gate_failure_fixture(tmp_path, failed):
    main = tmp_path / "main"
    main.mkdir()
    pipeline = load_pipeline(generated.PIPELINES / f"{c5.MAIN_PIPELINE}.toml")
    jobs = {name: {"status": "completed"} for name in pipeline.jobs}
    for name in (c5.ANALYSIS_JOB, c5.REPORT_JOB):
        jobs[name]["status"] = "blocked_dependency"
    for arm, seed in failed:
        gate = c5.training_name(arm, seed, "gate")
        for name in c5.training_names(arm, seed) - {gate}:
            jobs[name]["status"] = "blocked_dependency"
        jobs[gate] = {"status": "overfit_failed", "dispatch": "123abc", "exit_code": 2}
        directory = main / "jobs" / gate / "output"
        directory.mkdir(parents=True)
        shards.write_json(directory.parent / "job-123abc.status.json", jobs[gate])
        experiment, _ = load_experiment(c5.experiment_path(arm))
        runtime = replace(experiment.link.runtime, device="cuda:0")
        experiment = replace(experiment, link=replace(experiment.link, runtime=runtime))
        options = TrainOptions.from_experiment(experiment, "outer", seed, overfit=True)
        shards.write_json(directory / "manifest.json", {
            "device": "cuda:0", "status": "overfit_failed", "formal_training": False,
            "options": {"overfit": True}, "overfit_passed": False, "step": options.steps,
            "signature": training_signature(experiment, options), "label": experiment.label, "seed": seed,
        })
    state = {"status": "failed", "formal": True, "smoke": False,
             "pipeline": {"name": pipeline.name, "sha256": pipeline.sha256}, "jobs": jobs}
    shards.write_json(main / "state.json", state)
    for directory in c5.analysis_inputs(main, failed).values():
        directory.mkdir(parents=True)
        shards.write_json(directory / "manifest.json", {"status": "completed"})
        if directory in c5.report_inputs(main, failed):
            shards.write_json(directory / "metrics.json", [])
    return main, state


@pytest.mark.parametrize("case", ("single", "all", "mixed"))
def test_gate_fallback_uses_exact_failed_branch_and_dispatch(tmp_path, monkeypatch, case):
    frozen = {seed: tmp_path / f"frozen-{seed}" for seed in c5.SEEDS}
    for path in frozen.values():
        path.mkdir()
        shards.write_json(path / "manifest.json", {})
        shards.write_json(path / "metrics.json", [])
    monkeypatch.setattr(c5, "frozen_evaluations", lambda seed, root: {"slot0": frozen[seed]})
    failed = c5.TRAININGS if case == "all" else (c5.TRAININGS[0],)
    main, state = gate_failure_fixture(tmp_path, failed)
    if case == "mixed":
        state["jobs"][c5.evaluation_name("f1", 43, 0)]["status"] = "interrupted"
        shards.write_json(main / "state.json", state)
        with pytest.raises(ValueError, match="Unexpected main job status"):
            qualify(main)
        return
    record = qualify(main)
    assert {tuple(pair) for pair in record["failed_gates"]} == set(failed)
    assert {c5.ANALYSIS_JOB, c5.REPORT_JOB} <= set(record["blocked_jobs"])
    assert len(record["blocked_jobs"]) == 4 * len(failed) + 2
    qualification = tmp_path / "qualification.json"
    shards.write_json(qualification, record)
    assert read_qualification(main, qualification) == list(failed)
    if case == "all":
        assert c5.report_inputs(main, failed) == list(frozen.values())
    selected = c5.report_inputs(main, failed)[0]
    shards.write_json(selected / "metrics.json", [{"changed": True}])
    with pytest.raises(ValueError, match="changed since"):
        read_qualification(main, qualification)


def synthetic_curves():
    grid = [("tdl-a", x / 2) for x in range(20, 33)]
    shift = {0: [*grid, *(("tdl-c300", x / 2) for x in range(35, 41)),
                 *(("double-tdl", x / 2) for x in range(35, 41))], 7: grid}
    curves = {}
    for slot, points in shift.items():
        arms = (*c5.ARMS, "d1", "e1", *(c5.DESCRIPTIVE if slot == 0 else ()))
        keys = [(seed, arm) for seed in c5.SEEDS for arm in arms]
        ids, errors = {}, {}
        for point in points:
            ids[point] = np.arange(64)
            count = 32 if point[0] == "tdl-a" and point[1] < 12.5 else 1
            flags = np.zeros((len(keys), 64, 2), dtype=bool)
            flags[:, :count] = True
            if slot == 7:
                for i, (_, arm) in enumerate(keys):
                    if arm == "d1":
                        flags[i] = True
            errors[point] = flags
        curves[slot] = Curves(ids, keys, errors)
    return curves


def test_summary_has_censored_slot_interaction_and_smoke_has_no_recommendation():
    training = [{"arm": arm, "seed": seed, "status": "completed"} for arm, seed in c5.TRAININGS]
    curves = synthetic_curves()
    tables, outcome = analysis.summarize(curves, training, replicates=25)
    assert outcome["arm"] == "f0" and outcome["tdl_c_preserved"]
    row = next(row for row in tables["differences"] if row["effect"] == "difference of slot changes"
               and row["a"] == "(f0@7 - f0@0)" and row["metric"] == "x10")
    assert row["estimate_kind"] == "censored" and row["delta_lo"] == -np.inf and row["delta_hi"] < 0
    assert any(row["effect"] == "descriptive baseline" for row in tables["differences"])
    diagnostic, outcome = analysis.summarize(curves, training, smoke=True, replicates=6)
    assert outcome is None and diagnostic["classifications"] == []
    training[0]["status"] = "unstable"
    assert analysis.summarize(curves, training, replicates=6)[1]["arm"] == "f1"
    for row in training:
        row["status"] = "gate_failed"
    tables, outcome = analysis.summarize(curves, training, replicates=6)
    assert outcome["arm"] is None
    assert "No arm qualifies for recommendation." in analysis.report_lines(tables, outcome, smoke=False)


def test_summary_rejects_checked_arm_missing_from_curves():
    training = [{"arm": arm, "seed": seed, "status": "completed", "checkpoint_sha256": "0" * 64}
                for arm, seed in c5.TRAININGS]
    curves = synthetic_curves()
    assert analysis.summarize(curves, training, replicates=6)[1]["arm"] == "f0"
    # Candidate columns keyed (arm, seed) instead of (seed, arm) must not silently become unavailable.
    swapped = {slot: Curves(curve.ids, [(key[1], key[0]) if key[1] in c5.ARMS else key for key in curve.keys],
                            curve.errors) for slot, curve in curves.items()}
    with pytest.raises(ValueError, match="missing from the paired curves"):
        analysis.summarize(swapped, training, replicates=6)


@pytest.mark.parametrize(("gap", "expected"), [(0.00499, "f0"), (0.005, "f1"), (0.00501, "f1")])
def test_recommendation_tie_boundary_and_finite_budget(gap, expected):
    statuses = [{"arm": arm, "seed": seed, "status": "completed"} for arm, seed in c5.TRAININGS]
    labels = dict.fromkeys(c5.ARMS, "observationally equivalent")
    losses = {arm: {seed: {"ci_hi": 0.25} for seed in c5.SEEDS} for arm in c5.ARMS}
    windows = {arm: ({seed: {"delta": 0.01, "snr_points": 9} for seed in c5.SEEDS},
                     {seed: {"delta": 0.1 + (gap if arm == "f0" else 0.), "snr_points": 6}
                      for seed in c5.SEEDS}) for arm in c5.ARMS}
    retention = {arm: {seed: {"ci_hi": 0.01} for seed in c5.SEEDS} for arm in c5.ARMS}
    assert analysis.recommendation(statuses, labels, losses, windows, retention)["arm"] == expected
    losses[expected][42]["ci_hi"] = np.inf
    assert analysis.recommendation(statuses, labels, losses, windows, retention)["arm"] != expected
