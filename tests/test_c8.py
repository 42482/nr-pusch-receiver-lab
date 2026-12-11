"""CPU acceptance tests for C8 and the unchanged default LS turbo path."""

from dataclasses import replace
import fcntl
import hashlib
from itertools import combinations, product
import json
import subprocess

import numpy as np
import pytest
import torch

from fm_receiver.builders import build_pusch
from fm_receiver.config import OuterModelConfig, load_experiment
from fm_receiver.data import shards
from fm_receiver.e2e_model import E2EModel
from fm_receiver.evaluation import paired
from fm_receiver.evaluation.compare import load_mu_evaluation
from fm_receiver.jobs.graph import load_pipeline, output_path as job_output
from fm_receiver.models.outer import OuterTransformer
from fm_receiver.receivers.neural import NeuralReceiverNetwork
from fm_receiver.receivers.registry import ReceiverSpec, build_pilot_override_receiver, build_receiver
from fm_receiver.runtime import seed_all
from fm_receiver.training import trainer
from fm_receiver.training.stages import TrainOptions
from fm_receiver.training.verification import check_experiment_training, stage_checked_training
from scripts import analyze_c4 as c4_analysis, analyze_c6 as c6_analysis, analyze_c8 as analysis
from scripts import c4_common as c4, c6_common as c6, c8_common as c8
from scripts import check_c8_gate_failure as gates, generate_c8_pipelines as generated
from scripts.analyze_c3 import Curves
from scripts.check_c8_features import check_features
from scripts.evaluate_c8 import evaluate_arm
from scripts.generate_c4_pipelines import PIPELINES
from scripts.report_c8 import report
from scripts.verify_c8_inputs import read_frozen_evaluations, verify_frozen
from tests.test_c6 import digest, for_cpu, target_link


@pytest.mark.parametrize("arm,control,count", [("j1", "g1", 494980), ("j2", "g2", 498436)])
def test_exact_experiment_changes_and_parameter_counts(arm, control, count):
    experiment, _ = load_experiment(c8.experiment_path(arm))
    base, _ = load_experiment(c6.experiment_path(control))
    assert experiment == replace(base, label=f"c8_{arm}_u2r4",
                                 model=replace(base.model, outer=replace(base.model.outer, input_features="raw-ls")))
    components = build_pusch(experiment.link, "cpu")
    assert sum(p.numel() for p in OuterTransformer(components.adapter, experiment.model.outer).parameters()) == count


def test_schema_opens_only_raw_ls_feedback():
    config = OuterModelConfig(feedback_rounds=3, input_features="raw-ls")
    assert config.validate(layout_version=2) == config
    with pytest.raises(ValueError, match="layout_version=2"):
        config.validate(layout_version=1)
    for features in ("cdm-ls", "pilot-symbols", "y-only"):
        with pytest.raises(ValueError, match="feedback"):
            replace(config, input_features=features).validate(layout_version=2)
    for override in ({"feedback_rounds": 2}, {"chest_readout": True}, {"dropout": .1}):
        with pytest.raises(ValueError, match="B1-turbo"):
            replace(config, **override).validate(layout_version=2)


def test_default_ls_turbo_matches_pre_change_forward_bytes_and_signature():
    experiment, _ = load_experiment(c4.experiment_path("b1t"))
    seed_all(42, "cpu")
    model = E2EModel(experiment.link, "cpu", 42)
    outer = OuterTransformer(model.components.adapter, experiment.model.outer).eval()
    network = NeuralReceiverNetwork(model.components, outer).eval()
    features = []
    handle = outer.embedding.register_forward_pre_hook(lambda _, inputs: features.append(inputs[0]))
    try:
        with torch.inference_mode():
            observation = model.generate(2, "awgn", 2.).observation
            rounds = tuple(network.turbo_rounds(observation, decode=True))
    finally:
        handle.remove()
    assert [hashlib.sha256(t.numpy().tobytes()).hexdigest() for t in features] == [
        "eadce176a7416a4318e33d68e2f2d30a78c9c7bdcae8d2b15bf8a80ffcce2595",
        "c254d71da86b3a6ddc11dd86f342393c9858beea9cbe0c79d44e337492d74052",
        "288234d92e7f3ba3f31e277059899bb56c0f2ec0059f467d127de91a61753b14",
    ]
    assert [hashlib.sha256(t.numpy().tobytes()).hexdigest() for t, _ in rounds] == [
        "61f30975093acacc572ec532e95d3e582af12b49c0a82d6d7168cfe96bd9e151",
        "b5839635d84cb0f3fd515de828ec8d5074e55eae909f2219f0ce96787662ebfa",
        "68a08078eff03ae31c84a7520ce2bb18f153e4fb7c119cf75e880ad82e038f94",
    ]
    assert all(result.h_hat is not None and result.err_var is not None for _, result in rounds)
    options = TrainOptions.from_experiment(experiment, "outer", 42)
    assert digest(experiment.to_dict()) == "66e673dba57fc4483a5459307bd376c9bf848c2a7aa7a0e96ee0721f773e32c1"
    assert digest(trainer.training_signature(experiment, options)) == (
        "1a3afd28453c73e3426c8e3d2340de87e72247bccfe45a981b38ecdb28e6269f")


def test_default_ls_checkpoint_still_loads_unchanged():
    checkpoint = c4.archive("c2_formal", "b1turbo_train_u2r4_42") / "last.pt"
    if not checkpoint.is_file():
        pytest.skip("Frozen B1-turbo checkpoint is unavailable")
    experiment, _ = load_experiment(c4.experiment_path("b1t"))
    expected = "bf0da843261a84fdb75097e15572b7b8824b865418be919624c15c50b62ae8f0"
    assert shards.sha256(checkpoint) == expected
    components = build_pusch(experiment.link, "cpu")
    receiver = build_receiver("b1-turbo", components, checkpoint=checkpoint, device="cpu", hashes={},
                              checkpoint_sha256=expected)
    assert receiver.network.outer.config == experiment.model.outer
    assert shards.sha256(checkpoint) == expected


@pytest.mark.parametrize("adoption,speed,tdl_c,gain,p5,result", [
    ("no-cost replacement", True, True, True, ("improvement", "observationally equivalent"), "A"),
    ("no-cost replacement", True, True, None, ("seed disagreement", "inconclusive"), "A"),
    ("no-cost replacement", False, True, True, ("inconclusive", "improvement"), "B"),
    ("no-cost replacement", True, False, True, ("improvement", "improvement"), "B"),
    ("no-cost replacement", True, True, False, ("improvement", "improvement"), "B"),
    ("slot invariant with cost", False, False, False, ("inconclusive", "observationally equivalent"), "C"),
    ("slot invariant, cost undetermined", True, True, True, ("improvement", "seed disagreement"), "C"),
    ("slot dependence remains", True, True, True, ("improvement", "improvement"), "D"),
    ("slot invariance not established (slot 7 improves)", True, True, True, ("improvement", "improvement"), "D"),
    ("slot invariance not established", True, True, True, ("improvement", "improvement"), "D"),
    ("unavailable", True, True, True, ("improvement", "improvement"), "D"),
    ("no-cost replacement", True, True, True, ("degradation", "observationally equivalent"), "D"),
    ("no-cost replacement", False, True, True, ("improvement", "degradation"), "D"),
    ("slot invariant with cost", True, True, True, ("improvement", "strong degradation"), "D"),
])
def test_family_decisions(adoption, speed, tdl_c, gain, p5, result):
    decision, missing = analysis.family_decision(adoption, speed=speed, tdl_c=tdl_c, rounds=gain, p5=p5)
    assert decision == result
    assert missing == [label for label, flag in (("高速保持", speed), ("TDL-C 保持", tdl_c), ("三轮较首轮有收益", gain))
                       if flag is False]


@pytest.mark.parametrize("mob,turbo", product("ABCD", repeat=2))
def test_unified_input(mob, turbo):
    result = analysis.unified_input({"j1": {"decision": mob}, "j2": {"decision": turbo}})
    if mob == turbo == "A":
        assert result == {"status": "统一输入成立", "recommended_configs": analysis.RECOMMENDED_CONFIGS}
    else:
        assert result == {"status": "统一输入待定",
                          "individual_candidates": [arm for arm, code in (("j1", mob), ("j2", turbo)) if code == "A"]}


def training_rows(missing=(), unstable=()):
    return [{"arm": arm, "seed": seed, "has_weights": (arm, seed) not in missing,
             "status": "unstable" if (arm, seed) in (*missing, *unstable) else "completed"}
            for arm, seed in c8.TRAININGS]


def synthetic_curves(*, smoke=False, missing=(), censored=(), fewer_speed_points=False):
    a = [("tdl-a", i / 2) for i in range(-12, 21)]
    c = [("tdl-c300", snr) for _, snr in a]
    speed = [(ch, i / 2) for ch in ("tdl-a-fast", "double-tdl") for i in range(12, 21)]
    grids = c8.SMOKE_POINTS if smoke else {"b": a, "pilot7": a, "c2": a + c + speed}
    curves = {}
    for seed in c8.SEEDS:
        curves[seed] = {}
        for role, grid in grids.items():
            ids, errors = {}, {}
            names = (*c8.CURVE_SOURCES[role], *(name for name, arm in c8.CANDIDATES.items()
                                               if (arm, seed) not in missing))
            for index, point in enumerate(grid):
                if fewer_speed_points and point == ("tdl-a-fast", 6.):
                    continue
                ids[point] = np.arange(32) + index * 32
                flags = np.zeros((len(names), 32, 2), dtype=bool)
                for arm_index, name in enumerate(names):
                    crossing = 3. if name in ("j2@1", "b1t@1", "g2@1") else 2.
                    n_bad = 4 if point[1] < crossing else 2
                    flags[arm_index, :n_bad] = True
                    if (seed, role, name) in censored:
                        flags[arm_index] = True
                errors[point] = flags
            curves[seed][role] = Curves(ids, [(seed, name) for name in names], errors)
    return curves


def test_fixed_single_rng_order_and_missing_arm(monkeypatch):
    calls = []
    real_sample = analysis.common.sample_counts

    def sample(ids, errors, *, replicates, rng):
        calls.append((rng, len(ids), rng.bit_generator.state))
        return real_sample(ids, errors, replicates=replicates, rng=rng)

    monkeypatch.setattr(analysis.common, "sample_counts", sample)
    full = synthetic_curves()
    complete, _ = analysis.summarize(full, training_rows(), replicates=19)
    first = calls[:]
    assert len(first) == 4 and all(rng is first[0][0] for rng, *_ in first)
    assert [size for _, size, _ in first] == [33, 84, 33, 84]
    assert len({state["state"]["state"] for *_, state in first}) == 4
    assert first[0][2] == np.random.default_rng(20261210).bit_generator.state
    calls.clear()
    missing = (("j2", 42), ("j1", 43))
    partial, _ = analysis.summarize(synthetic_curves(missing=missing), training_rows(missing), replicates=19)
    assert [state for *_, state in first] == [state for *_, state in calls]
    for metric in ("x10", "window_bler"):
        assert [row for row in complete[metric] if row["receiver"] not in c8.CANDIDATES] == [
            row for row in partial[metric] if row["receiver"] not in c8.CANDIDATES]


def test_only_predeclared_classifications_combine_two_seeds_and_p1_window(monkeypatch):
    original = c4_analysis.classify
    calls = []

    def classify(rows, *, tolerance, window):
        assert list(rows) == [42, 43] and tolerance == .1
        example = rows[42]
        calls.append((example["effect"], example["role"], example["a"]))
        if example["effect"] == "P1":
            assert list(window) == [42, 43]
            assert all(row["snr_points"] == 9 and row["metric"] == "window_bler" for row in window.values())
        else:
            assert window is None
        return original(rows, tolerance=tolerance, window=window)

    monkeypatch.setattr(c4_analysis, "classify", classify)
    tables, _ = analysis.summarize(synthetic_curves(), training_rows(), replicates=15)
    expected = [(item.number, item.role, item.a) for item in analysis.COMPARISONS
                if item.definition == analysis.A_X10 and (item.number, item.role) in analysis.CLASSIFIED]
    assert calls == expected and len(calls) == len(tables["classifications"]) == 16


def test_cost_uses_four_confidence_upper_bounds_and_any_lower_bound():
    statuses = dict.fromkeys(c8.SEEDS, "completed")
    p3 = {seed: dict(ci_lo=-.05, ci_hi=.1, delta=.9) for seed in c8.SEEDS}
    p4 = {seed: row.copy() for seed, row in p3.items()}

    def adopt():
        return c6_analysis.adoption(statuses, "observationally equivalent", p3, p4)

    assert adopt() == "no-cost replacement"
    p4[43]["ci_hi"] = np.inf
    assert adopt() == "slot invariant, cost undetermined"
    p4[43]["ci_lo"] = .10001
    assert adopt() == "slot invariant with cost"
    statuses[42] = "unstable"
    assert adopt() == "unavailable"


def test_high_speed_requires_nine_points_and_feedback_gain_on_both_seeds():
    curves = synthetic_curves()
    tables, _ = analysis.summarize(curves, training_rows(), replicates=12)
    contrasts = {}
    for item, row in zip(analysis.COMPARISONS * 2, tables["differences"], strict=True):
        contrasts.setdefault((*item.key, item.a), {})[row["seed"]] = row
    for rows in contrasts.values():
        for row in rows.values():
            row.update(ci_lo=0., ci_hi=0., estimate_kind="exact")
    gain = contrasts["D1", "c2", analysis.A_X10, "j2@3"]
    gain[42]["ci_hi"] = gain[43]["ci_hi"] = -.001

    def decide(rows=None):
        return analysis.formal_decisions(tables, contrasts, rows or training_rows())["families"]

    assert decide()["j2"]["decision"] == "A"
    # Seed stability is descriptive, even for an A decision.
    next(row for row in tables["x10"] if row["receiver"] == "j2@3" and row["channel"] == "tdl-c300")["kind"] = (
        "censored")
    assert decide()["j2"]["decision"] == "A" and not decide()["j2"]["tdl_c_seed_stable"]
    gain[43]["ci_hi"] = 0.
    assert not decide()["j2"]["three_rounds_gain"] and decide()["j2"]["decision"] == "B"
    assert decide(training_rows(unstable=(("j2", 42),)))["j2"]["adoption"] == "unavailable"
    speed = contrasts["P3", "c2", analysis.HIGH_WINDOWS[0], "j1"]
    speed[42]["snr_points"] = 8
    assert not decide()["j1"]["high_speed_retained"] and decide()["j1"]["decision"] == "B"
    with pytest.raises(ValueError, match="grid is incomplete"):
        analysis.summarize(synthetic_curves(fewer_speed_points=True), training_rows(), replicates=5)


@pytest.mark.parametrize("missing_arm", ("j1", "j2"))
def test_all_predeclared_rows_and_legal_missing_or_censored_bounds(missing_arm):
    missing = ((missing_arm, 42),)
    curves = synthetic_curves(missing=missing, censored=((43, "c2", "j2@3"),))
    tables, decision = analysis.summarize(curves, training_rows(missing), replicates=19)
    assert decision["families"][missing_arm]["decision"] == "D"
    assert len(tables["differences"]) == 128
    assert {row["effect"] for row in tables["differences"]} == {"P1", "P2", "P3", "P4", "P5", "D1", "D2", "D3"}
    for item, row in zip(analysis.COMPARISONS * 2, tables["differences"], strict=True):
        assert (row["effect"], row["a"], row["b"]) == (item.number, item.a, item.b)
        missing_operand = row["seed"] == 42 and any(
            c8.CANDIDATES.get(column) == missing_arm for _, _, column in item.terms)
        if missing_operand:
            assert row["estimate_kind"] == "unavailable" and row["coverage_status"] == "no_weights"
            assert all(row[key] is None for key in ("delta", "delta_lo", "delta_hi", "ci_lo", "ci_hi"))
        elif row["seed"] == 43 and item.definition in (analysis.A_X10, analysis.C_X10) and any(
                role == "c2" and column == "j2@3" for _, role, column in item.terms):
            assert row["estimate_kind"] == "censored" and row["delta"] is None
            assert all(row[key] is not None for key in ("delta_lo", "delta_hi", "ci_lo", "ci_hi"))
        else:
            assert row["delta"] is not None
    with pytest.raises(ValueError, match="curve column"):
        analysis.summarize(curves, training_rows(), replicates=5)
    smoke, decision = analysis.summarize(synthetic_curves(smoke=True), training_rows(), replicates=5, smoke=True)
    assert decision is None and not smoke["classifications"]
    windows = [row for row in smoke["differences"] if row["metric"] == "window_bler"]
    assert all(row["coverage_status"] == "insufficient_points" and row["delta"] is None for row in windows)
    assert smoke["diagnostic_bler"]


def test_weighted_instability_uses_final_round_mapper_bce(tmp_path):
    arm, seed = "j2", 42
    history = tmp_path / "history.jsonl"
    rows = [{"step": step * 1000, "mapper_bce": bce, "loss": .5, "elapsed_seconds": step}
            for step, bce in enumerate((.5, .61, .61, .61, .61, .61), 1)]
    history.write_text("".join(json.dumps(row) + "\n" for row in rows))
    record = {"history_path": history.name, "files": {history.name: shards.sha256(history)},
              "signature": {"stage_config": {"eval_interval": 1000}}, "step": 6000,
              "instability": None, "elapsed_seconds": 6, "trainable_parameters": 498436}
    summary, _ = analysis._training_tables({(arm, seed): tmp_path}, {(arm, seed): record}, history_metrics=("loss",))
    assert summary[0]["instability"] == "five_validations_above_prior_best_by_20pct"
    assert summary[0]["instability_step"] == 6000 and not summary[0]["nonfinite_loss_or_gradient"]


@pytest.fixture(scope="module")
def frozen(tmp_path_factory):
    if any(not directory.is_dir() for directory in (*c8.datasets().values(), *c8.frozen_evaluations(42).values())):
        pytest.skip("Frozen C8 datasets or evaluations are unavailable")
    dirs = {seed: tmp_path_factory.mktemp(f"c8-binding-{seed}") for seed in c8.SEEDS}
    for seed, directory in dirs.items():
        shards.write_json(directory / "manifest.json", verify_frozen(seed))
    feature = tmp_path_factory.mktemp("c8-features")
    shards.write_json(feature / "manifest.json", check_features(dirs.values()))
    return dirs, feature


def test_frozen_archive_coverage_pairing_references_and_features(frozen, tmp_path, monkeypatch):
    dirs, features = frozen
    binding = c8.read_binding(dirs[42], 42)
    assert c8.read_feature_check(features, [binding])
    assertions = shards.read_json(features / "manifest.json")["arms"]
    assert all(assertions["j1"][key] is True for key in c8.FEATURE_ASSERTIONS)
    assert {key: assertions["j2"][key] for key in c8.TURBO_ASSERTIONS} == c8.TURBO_ASSERTIONS
    data = {role: (shards.read_manifest(path), c8.dataset_digest(binding, role))
            for role, path in c8.datasets().items()}
    runs = read_frozen_evaluations(42, data, weights=binding["weights"])
    assert len(runs["c2_base"].ids) == len(runs["c2_neural"].ids) == 132
    assert "b0" not in runs["c2_neural"].names
    assert all(len(runs[name].ids) == 84 for name in ("g1_c2", "g2_c2", "h0_c2"))
    assert len(c8.formal_points("c2", data["c2"][0])) == 84
    assert ("double-tdl", 5.5) in runs["c2_base"].ids and ("double-tdl", 5.5) not in runs["h0_c2"].ids
    pair = c4.archive(*c8.PAIRING_JOB) / "manifest.json"
    pairing = shards.read_json(pair)
    assert (pairing["source_dataset_sha256"], pairing["target_dataset_sha256"]) == (data["b"][1], data["pilot7"][1])
    assert runs["h0_c2"].manifest["receivers"]["h0"]["sha256"] == binding["weights"]["h0"]["sha256"]
    for extra in (c8.datasets()["b"] / "manifest.json", pair,
                  c4.archive(*c8.weight_jobs(42)["h0_check"]) / "manifest.json",
                  c8.ROOT / "results/runs/c7_formal/state.json"):
        relative = str(extra.relative_to(c8.ROOT))
        assert binding["artifacts"][relative] == shards.sha256(extra)
        bad = binding | {"artifacts": {key: sha for key, sha in binding["artifacts"].items() if key != relative}}
        shards.write_json(tmp_path / "manifest.json", bad)
        with pytest.raises(ValueError, match="Incomplete C8 frozen binding"):
            c8.read_binding(tmp_path, 42)

    old_reader = c4_analysis.read_eval

    def bad_reference(directory, *args, **kwargs):
        run = old_reader(directory, *args, **kwargs)
        if directory == c8.frozen_evaluations(42)["h0_c2"]:
            point = next(iter(run.ids))
            run.invariant_flags[point]["b0/crc_ok"][0, 0] ^= True
        return run

    monkeypatch.setattr(c4_analysis, "read_eval", bad_reference)
    with pytest.raises(ValueError, match="Consistency receiver crc_ok differs"):
        read_frozen_evaluations(42, data, weights=binding["weights"])


def stage_training(run, arm, seed, *, smoke):
    experiment, _ = load_experiment(c8.experiment_path(arm))
    output = job_output(run, c8.training_name(arm, seed, "train"))
    stage = job_output(run, c8.training_name(arm, seed))
    record = check_experiment_training(output, experiment, "outer", seed, 1 if smoke else 40000,
                                       smoke=smoke, allow_instability=True)
    stage.mkdir(parents=True)
    shards.write_json(stage / "manifest.json", stage_checked_training(output, stage, record))
    return stage


def gate_artifact(run, arm, seed, *, failed, smoke=False):
    options = {"steps": 2, "eval_interval": 1, "batch_size": 4, "microbatch": 4} if smoke else {}
    experiment, _ = load_experiment(c8.experiment_path(arm))
    experiment = for_cpu(experiment)
    training = TrainOptions.from_experiment(experiment, "outer", seed, overfit=True, **options)
    directory = job_output(run, c8.training_name(arm, seed, "gate"))
    directory.mkdir(parents=True)
    manifest = dict(device="cpu", status="overfit_failed" if failed else "completed", formal_training=False,
                    options={"overfit": True}, overfit_passed=not failed, step=training.steps,
                    signature=trainer.training_signature(experiment, training), label=experiment.label, seed=seed)
    if smoke:
        manifest.update(diagnostic=True, formal=False)
    shards.write_json(directory / "manifest.json", manifest)
    return directory


@pytest.fixture(scope="module")
def smoke_run(frozen, tmp_path_factory):
    run = tmp_path_factory.mktemp("c8-smoke")
    dirs, feature = frozen
    graph = load_pipeline(PIPELINES / f"{c8.MAIN_PIPELINE}.toml")
    shards.write_json(run / "state.json", dict(smoke=True, formal=False, jobs={
        name: {"status": "completed"} for name in graph.jobs if name not in (c8.ANALYSIS_JOB, c8.REPORT_JOB)}))
    for seed, directory in dirs.items():
        dst = job_output(run, c8.binding_name(seed))
        dst.mkdir(parents=True)
        (dst / "manifest.json").write_bytes((directory / "manifest.json").read_bytes())
    output = job_output(run, c8.FEATURE_JOB)
    output.mkdir(parents=True)
    (output / "manifest.json").write_bytes((feature / "manifest.json").read_bytes())
    for arm, seed in c8.TRAININGS:
        # A diagnostic gate may exit zero on a scientific gate failure.
        gate_artifact(run, arm, seed, failed=True, smoke=True)
        experiment, _ = load_experiment(c8.experiment_path(arm))
        experiment = for_cpu(experiment)
        options = TrainOptions.from_experiment(experiment, "outer", seed, steps=1, validation_frames=4)
        trained = job_output(run, c8.training_name(arm, seed, "train"))
        manifest = trainer.train(experiment, "cpu", options, trained, c8.ROOT)
        if arm == "j2":
            rounds = [round_["mapper_bce"] for round_ in manifest["validation"]["rounds"]]
            assert manifest["validation"]["mapper_bce"] == rounds[-1]
            assert manifest["validation"]["loss"] == sum(rounds) / 3
        staged = stage_training(run, arm, seed, smoke=True)
        for role, dataset in c8.datasets().items():
            evaluate_arm(arm, seed, role, dataset, dirs[seed], feature, staged,
                         job_output(run, c8.evaluation_name(arm, seed, role)), device="cpu", smoke=True,
                         points=c8.SMOKE_POINTS[role], frames_per_point=16)
    return run


def test_all_four_cpu_smoke_chains_and_report(smoke_run, tmp_path, monkeypatch):
    run = smoke_run
    # C2's archived detector ran on CUDA. Generate an independent same-device
    # B0 prefix for this CPU integration test, after validating the real archives.
    dataset = c8.datasets()["c2"]
    cpu_reference = tmp_path / "cpu-b0"
    paired.evaluate(dataset, [ReceiverSpec("b0", "b0")], cpu_reference, c8.ROOT, device="cpu",
                    stop="fixed", per_frame=True, points=c8.SMOKE_POINTS["c2"], frames_per_point=16)
    cpu_b0 = load_mu_evaluation(cpu_reference, invariant_receivers=("b0",))
    prefixes = c4_analysis.input_prefixes(dataset, shards.read_manifest(dataset), c8.SMOKE_POINTS["c2"], frames=16)
    assert cpu_b0.digests == prefixes

    def matched_device_reference(*args, **kwargs):
        frozen = read_frozen_evaluations(*args, **kwargs)
        return frozen | {"c2_base": cpu_b0}

    monkeypatch.setattr(analysis, "read_frozen_evaluations", matched_device_reference)
    recorded = analysis.analyze(run, tmp_path / "analysis", smoke=True)
    assert recorded["smoke_acceptance"] == "passed" and recorded["adoption"] is None
    assert len(recorded["report_evaluations"]) == 12
    for arm, seed in c8.TRAININGS:
        check = job_output(run, c8.training_name(arm, seed))
        record, weights, _ = c8.read_training(check, arm, seed, smoke=True)
        assert weights is not None and record["trainable_parameters"] == (498436 if arm == "j2" else 494980)
        for role in c8.ROLES:
            directory = job_output(run, c8.evaluation_name(arm, seed, role))
            manifest = shards.read_json(directory / "manifest.json")
            assert list(manifest["receivers"]) == [c8.REFERENCES[role], *c8.logical_names(arm)]
            assert all(point["frames"] == 16 for point in manifest["points"])
            if arm == "j2":
                for index, name in enumerate(c8.logical_names(arm), 1):
                    receiver = manifest["receivers"][name]
                    assert (receiver["sha256"], receiver["trajectory"], receiver["iteration"]) == (
                        weights["sha256"], "j2", index)
                    if role == "pilot7":
                        assert receiver["pilot_override"]["overrides"] == {"slot_number": {"source": 0, "target": 7}}
    report(run, tmp_path / "analysis", tmp_path / "report")
    assert "C8 MCS 9 raw LS and pilot IQ masking" in (tmp_path / "report/README.md").read_text()


def test_j2_checkpoint_configuration_survives_slot_override(smoke_run):
    arm, seed = "j2", 42
    experiment, _ = load_experiment(c8.experiment_path(arm))
    stage = job_output(smoke_run, c8.training_name(arm, seed))
    _, weight, _ = c8.read_training(stage, arm, seed, smoke=True)
    path, sha = stage / "last.pt", weight["sha256"]
    kind = c8.receiver_kind(arm)
    source = build_receiver(kind, build_pusch(experiment.link, "cpu"), checkpoint=path, device="cpu",
                            hashes={}, checkpoint_sha256=sha)
    target = target_link(experiment.link)
    spec = ReceiverSpec(arm, kind, str(path), checkpoint_sha256=sha,
                        pilot_override=True, pilot_source=c8.experiment_path(arm))
    moved = build_pilot_override_receiver(spec, path, sha, target, build_pusch(target, "cpu"), "cpu", {})
    assert source.network.outer.config == moved.network.outer.config == experiment.model.outer
    assert moved.network.outer.config.input_features == "raw-ls" and moved.network.outer.config.zero_pilot_y
    assert moved.network.outer.layout_id != source.network.outer.layout_id


def test_cpu_candidate_reader_rejects_missing_round_and_both_bad_prefixes(smoke_run, frozen, monkeypatch):
    bindings, _ = frozen
    role, arm, seed = "pilot7", "j2", 42
    binding = c8.read_binding(bindings[seed], seed)
    data = shards.read_manifest(c8.datasets()[role]), c8.dataset_digest(binding, role)
    checked = c8.read_training(job_output(smoke_run, c8.training_name(arm, seed)), arm, seed, smoke=True)
    directory = job_output(smoke_run, c8.evaluation_name(arm, seed, role))
    run = analysis.read_candidate(directory, data, binding, checked, arm, seed, role, smoke=True)
    prefix = c4_analysis.input_prefixes(c8.datasets()[role], data[0], c8.SMOKE_POINTS[role], frames=16)
    assert run.digests == prefix
    assert all(left != right for left, right in prefix.values())

    dataset_data = {group: (shards.read_manifest(path), c8.dataset_digest(binding, group))
                    for group, path in c8.datasets().items()}
    frozen_run = read_frozen_evaluations(seed, dataset_data, weights=binding["weights"])["slot7"]
    point = c8.SMOKE_POINTS[role][0]
    for index in (0, 1):
        corrupt = list(prefix[point])
        corrupt[index] = "0" * 64
        with pytest.raises(ValueError, match="input digest or frame IDs"):
            c4_analysis.verify_invariant(frozen_run, run, prefix_digests=prefix | {point: tuple(corrupt)})
    monkeypatch.setattr(c4_analysis, "read_eval", lambda *args, **kwargs: replace(run, names=run.names[:-1]))
    with pytest.raises(ValueError, match="receiver order or coverage"):
        analysis.read_candidate(directory, data, binding, checked, arm, seed, role, smoke=True)


@pytest.fixture(scope="module")
def formal_no_weights(tmp_path_factory):
    run = tmp_path_factory.mktemp("c8-formal-no-weights")
    arm, seed = "j2", 43
    output = job_output(run, c8.training_name(arm, seed, "train"))
    experiment, _ = load_experiment(c8.experiment_path(arm))
    experiment = for_cpu(experiment)
    options = TrainOptions.from_experiment(experiment, "outer", seed)

    def fail(*args, **kwargs):
        raise trainer.TrainingInstability("Nonfinite B1-turbo training loss")

    with pytest.MonkeyPatch.context() as patcher:
        patcher.setattr(trainer, "optimizer_step", fail)
        with pytest.raises(trainer.TrainingInstability):
            trainer.train(experiment, "cpu", options, output, c8.ROOT)
    return stage_training(run, arm, seed, smoke=False)


def test_no_weights_keeps_only_reference_for_affected_arm(frozen, formal_no_weights, tmp_path, monkeypatch):
    bindings, features = frozen
    assert c8.read_training(formal_no_weights, "j2", 43, smoke=False)[1] is None
    assert not (formal_no_weights / "last.pt").exists()
    assert analysis.smoke_acceptance(training_rows((("j2", 43),))) == "no_weights"
    with pytest.raises(ValueError, match="all four training chains"):
        analysis.smoke_acceptance(training_rows()[:-1])

    def capture(dataset, specs, output, root, **kwargs):
        assert dataset == c8.datasets()["c2"] and [spec.name for spec in specs] == ["b0"]
        assert len(kwargs["points"]) == 84 and kwargs["frames_per_point"] is None
        assert kwargs["columns"]["candidate_missing"] == "nonfinite"

    monkeypatch.setattr(paired, "evaluate", capture)
    evaluate_arm("j2", 43, "c2", c8.datasets()["c2"], bindings[43], features, formal_no_weights,
                 tmp_path / "reference", device="cpu")


@pytest.mark.parametrize("name,builder", [(c8.MAIN_PIPELINE, generated.main_graph),
                                         (c8.FALLBACK_PIPELINE, generated.fallback_graph)])
def test_pipeline_jobs_and_flags(name, builder, tmp_path):
    path = PIPELINES / f"{name}.toml"
    assert path.read_bytes() == generated.shared.render(
        name, builder(), generator="scripts/generate_c8_pipelines.py", nrx=False).encode()
    graph = load_pipeline(path)
    assert all(task.local_only and task.prefer == "local" for task in graph.jobs.values())
    for job in graph.jobs.values():
        for smoke in (False, True):
            argv, _, _ = graph.render(job.name, c8.ROOT, tmp_path, smoke=smoke, resume=True)
            assert all("{job:" not in arg for arg in argv)
    if name == c8.FALLBACK_PIPELINE:
        assert list(graph.dependencies) == [c8.QUALIFICATION_JOB, c8.ANALYSIS_JOB, c8.REPORT_JOB]
        assert all(not task.gpu for task in graph.jobs.values())
        assert graph.jobs[c8.ANALYSIS_JOB].deps == (c8.QUALIFICATION_JOB,)
        assert graph.jobs[c8.REPORT_JOB].deps == (c8.ANALYSIS_JOB, c8.QUALIFICATION_JOB)
        return
    assert len(graph.jobs) == 29
    assert list(graph.jobs)[:12] == [c8.training_name(arm, seed, stage) for arm, seed in c8.TRAININGS
                                     for stage in ("gate", "train", "check")]
    for arm, seed in c8.TRAININGS:
        gate, train, check = (graph.jobs[c8.training_name(arm, seed, stage)] for stage in ("gate", "train", "check"))
        assert gate.gpu and not gate.deps and "--overfit" in gate.command
        assert "--record-instability" not in gate.command
        assert train.gpu and train.deps == (gate.name,) and "--record-instability" in train.command
        assert not check.gpu and check.deps == (train.name,)
        assert {"--allow-instability", "--stage-artifacts"} <= set(check.command)
        for role in c8.ROLES:
            job = graph.jobs[c8.evaluation_name(arm, seed, role)]
            assert job.gpu and job.deps == (check.name, c8.binding_name(seed), c8.FEATURE_JOB)
            assert {"--stop", "fixed", "--per-frame"} <= set(job.command)
            assert job.smoke_args[:3] == ("--smoke", "--frames-per-point", "16")
            assert shards.parse_points(job.smoke_args[-1]) == c8.SMOKE_POINTS[role]
    assert graph.jobs[c8.FEATURE_JOB].deps == tuple(map(c8.binding_name, c8.SEEDS))
    assert set(graph.jobs[c8.ANALYSIS_JOB].deps) == set(c8.analysis_inputs(tmp_path))
    assert graph.jobs[c8.REPORT_JOB].deps == (c8.ANALYSIS_JOB,)


def test_all_ten_historical_pipeline_bytes():
    result = subprocess.run(["git", "cat-file", "-e", "216b9fa^{commit}"], cwd=c8.ROOT, capture_output=True)
    if result.returncode:
        pytest.skip("Git revision 216b9fa is unavailable")
    files = sorted(path for stage in range(4, 8) for path in PIPELINES.glob(f"c{stage}_*.toml"))
    assert len(files) == 10
    for path in files:
        original = subprocess.check_output(["git", "show", f"216b9fa:{path.relative_to(c8.ROOT)}"], cwd=c8.ROOT)
        assert path.read_bytes() == original, path.name


GATE_SUBSETS = [subset for n in range(1, 5) for subset in combinations(c8.TRAININGS, n)]


def gate_run(run, failed, monkeypatch, *, failed_eval=None, no_weights=None):
    graph = load_pipeline(PIPELINES / f"{c8.MAIN_PIPELINE}.toml")
    jobs = {name: {"status": "completed"} for name in graph.jobs}
    for name in (c8.ANALYSIS_JOB, c8.REPORT_JOB):
        jobs[name]["status"] = "blocked_dependency"
    for arm, seed in c8.TRAININGS:
        gate = c8.training_name(arm, seed, "gate")
        is_failed = (arm, seed) in failed
        directory = gate_artifact(run, arm, seed, failed=is_failed)
        jobs[gate].update(status="overfit_failed" if is_failed else "completed", dispatch=f"dispatch{seed}",
                          exit_code=2 if is_failed else 0)
        shards.write_json(directory.parent / f"job-dispatch{seed}.status.json", jobs[gate])
        if is_failed:
            for name in c8.training_names(arm, seed) - {gate}:
                jobs[name]["status"] = "blocked_dependency"
    if failed_eval:
        jobs[failed_eval]["status"] = "budget_exhausted"
    state = dict(status="failed", formal=True, smoke=False, jobs=jobs,
                 pipeline={"name": graph.name, "sha256": graph.sha256})
    shards.write_json(run / "state.json", state)
    slots = {seed: run / f"slot0-{seed}" for seed in c8.SEEDS}
    monkeypatch.setattr(c8, "frozen_evaluations", lambda seed, root: {"slot0": slots[seed]})
    reports = c8.report_inputs(run, failed)
    for directory in {*c8.analysis_inputs(run, failed).values(), *reports}:
        directory.mkdir(parents=True)
        if no_weights and directory == job_output(run, c8.training_name("j2", 43)):
            for p in no_weights.iterdir():
                (directory / p.name).write_bytes(p.read_bytes())
        else:
            shards.write_json(directory / "manifest.json", {"status": "completed"})
        if directory in reports:
            shards.write_json(directory / "metrics.json", [])
    return state, reports, slots


@pytest.mark.parametrize("failed", GATE_SUBSETS)
def test_gate_qualification_for_every_nonempty_subset(failed, tmp_path, monkeypatch):
    _, reports, slots = gate_run(tmp_path, failed, monkeypatch)
    assert gates.inspect(tmp_path)["status"] == "fallback_eligible"
    result = gates.qualify(tmp_path)
    assert result["failed_gates"] == [list(key) for key in failed]
    assert len(result["blocked_jobs"]) == 5 * len(failed) + 2
    assert len(reports) == (12 - 3 * len(failed) or 2)
    if len(failed) == 4:
        assert reports == list(slots.values())
    qualification = tmp_path / "qualification.json"
    shards.write_json(qualification, result)
    assert gates.read_qualification(tmp_path, qualification) == list(failed)
    shards.write_json(reports[0] / "metrics.json", ["changed"])
    with pytest.raises(ValueError, match="changed since C8"):
        gates.read_qualification(tmp_path, qualification)


def test_gate_failure_plus_another_chain_eval_timeout_is_mixed(tmp_path, monkeypatch):
    gate_run(tmp_path, (("j1", 42),), monkeypatch, failed_eval=c8.evaluation_name("j2", 42, "c2"))
    assert gates.inspect(tmp_path)["status"] == "mixed_failure"
    with pytest.raises(ValueError, match="Unexpected main job status"):
        gates.qualify(tmp_path)


def test_gate_failure_plus_checked_no_weights_qualifies(tmp_path, monkeypatch, formal_no_weights):
    failed = (("j1", 42),)
    _, reports, _ = gate_run(tmp_path, failed, monkeypatch, no_weights=formal_no_weights)
    assert c8.read_training(job_output(tmp_path, c8.training_name("j2", 43)), "j2", 43, smoke=False)[1] is None
    assert all(job_output(tmp_path, c8.evaluation_name("j2", 43, role)) in reports for role in c8.ROLES)
    assert gates.inspect(tmp_path)["status"] == "fallback_eligible"
    assert gates.qualify(tmp_path)["failed_gates"] == [["j1", 42]]


def test_gate_qualification_requires_controller_exit_and_current_dispatch(tmp_path, monkeypatch):
    state, _, _ = gate_run(tmp_path, (("j2", 42),), monkeypatch)
    with (tmp_path / "controller.lock").open("wb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(ValueError, match="controller exits"):
            gates.qualify(tmp_path)
    state["jobs"]["j2_gate_42"]["dispatch"] = "later42"
    shards.write_json(tmp_path / "state.json", state)
    assert gates.inspect(tmp_path)["status"] == "unconfirmed"
    with pytest.raises(OSError):
        gates.qualify(tmp_path)
