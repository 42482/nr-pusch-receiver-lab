"""CPU conformance checks for the C4 configurations, job graphs and inference rules."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from fm_receiver.builders import build_pusch
from fm_receiver.config import load_experiment, load_testset
from fm_receiver.config.loader import load_link_config
from fm_receiver.data import shards
from fm_receiver.jobs.graph import load_pipeline
from fm_receiver.models.outer import OuterTransformer
from scripts import analyze_c4 as analysis, c3_common as c3, c4_common as c4
from scripts import generate_c4_pipelines as generated
from scripts.analyze_c3 import Curves
from scripts.verify_c4_inputs import verify_frozen

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(("group", "slot0_file", "seed"), [
    ("u1r4", "pusch_4prb_mcs9_u1r4", 107_000_000), ("mcs22", "pusch_4prb_mcs22_u2r4", 111_000_000),
])
def test_c4_testset_configs(group, slot0_file, seed):
    systems = ROOT / "configs/system"
    source, _ = load_link_config(systems / f"{slot0_file}.toml")
    target, _ = load_link_config(systems / f"{slot0_file}_slot7.toml")
    assert target == replace(source, system=replace(source.system, slot_number=7))
    testsets = ROOT / "configs/testsets"
    a, _, _ = load_testset(testsets / f"{c4.SOURCE_CONFIG[group]}.toml")
    b, link, _ = load_testset(testsets / f"{c4.TARGET_CONFIG[group]}.toml")
    independent_name = c4.TARGET_CONFIG[group].removesuffix("_test") + "_indep_test"
    indep, indep_link, _ = load_testset(testsets / f"{independent_name}.toml")
    assert b == replace(a, channels=("tdl-a",), name=b.name, system=b.system)
    assert indep == replace(b, name=indep.name, seed_base=seed)
    assert link == indep_link == target
    assert len(b.snr_db) == 33 and b.frames_per_point == 2048


@pytest.mark.parametrize(("arm", "baseline", "expected"), [("e0", "d0", 496012), ("e1", "d1", 892556)])
def test_c4_experiment_identity_and_size(arm, baseline, expected):
    exp, _ = load_experiment(c4.experiment_path(arm))
    original, _ = load_experiment(c3.experiment_path(baseline))
    assert exp == replace(original, label=exp.label,
                          model=replace(original.model, outer=replace(original.model.outer, input_features="raw-ls")))
    adapter = build_pusch(exp.link, "cpu").adapter
    parameters = sum(p.numel() for p in OuterTransformer(adapter, exp.model.outer).parameters())
    print(f"C4 {arm.upper()} trainable parameters: {parameters:,}")
    assert parameters == expected


def rendered(graph, name, tmp_path, *, smoke):
    argv, _, _ = graph.render(name, ROOT, tmp_path, smoke=smoke, resume=True)
    for token in argv:
        assert "{job:" not in token
    return argv


def option(argv, name):
    return argv[argv.index(name) + 1]


@pytest.mark.parametrize("name", [name for name, _ in generated.configurations()])
def test_c4_generated_graph(name, tmp_path):
    path = generated.PIPELINES / f"{name}.toml"
    jobs = dict(generated.configurations())[name]
    assert path.read_text() == generated.render(name, jobs)
    graph = load_pipeline(path)
    for job in graph.jobs.values():
        for smoke in (False, True):
            rendered(graph, job.name, tmp_path, smoke=smoke)
        if (job.command[0] in {"scripts/train.py", "scripts/check_training.py"}
                or job.command[0] == "scripts/make_dataset.py" and name == "c4_pilot"):
            assert not job.local_only
        else:
            assert job.local_only
        assert job.gpu == (job.command[0] in {"scripts/train.py", "scripts/make_dataset.py",
                                              "scripts/nrx_worker.py", "scripts/evaluate_c4.py"})
    if name == "c4_pilot":
        pairings = {f"check_pairing_{g}" for g in c4.NEW_GROUPS}
        assert pairings <= graph.dependencies["analyze_c4"]
        assert all(f"eval_slot7_{g}_{seed}" in graph.references["analyze_c4"]
                   for g in c4.GROUPS for seed in c4.SEEDS)
        for name, job in graph.jobs.items():
            if name.startswith("eval_slot7_"):
                group = name.split("_")[2]
                assert pairings & graph.dependencies[name] == ({f"check_pairing_{group}"} & pairings)
            if name.startswith(("eval_slot0_", "predict_", "import_", "e0_", "e1_")):
                assert not pairings & graph.dependencies[name]
            if name.startswith("predict_"):
                assert all(dep.startswith(("import_frozen_", "testset_slot7_")) for dep in job.deps)
                _, _, group, _, seed = name.split("_")
                prediction = rendered(graph, name, tmp_path, smoke=True)
                evaluation = rendered(graph, f"eval_slot7_{group}_{seed}", tmp_path, smoke=True)
                assert "--diagnostic-prefix" in prediction and "--smoke" not in prediction
                assert all(option(prediction, flag) == option(evaluation, flag) for flag in ("--points", "--frames-per-point"))
        assert len(graph.jobs) == 44
    else:
        suffix = name.rsplit("_", 1)[-1]
        selected = c4.NEW_GROUPS if suffix == "both" else (suffix,)
        assert next(iter(graph.jobs)) == "check_fallback"
        check = graph.jobs["check_fallback"].command
        assert check.count("--pair") == 2 and check.count("--select") == len(selected)
        assert all("check_fallback" in graph.dependencies[job] for job in graph.jobs if job != "check_fallback")
        expected = {f"eval_slot7_{g}_{seed}" for g in selected for seed in c4.SEEDS}
        assert {job for job in graph.jobs if job.startswith("eval_")} == expected
        assert all(f"check_independence_{job.split('_')[2]}" in graph.dependencies[job]
                   for job in graph.jobs if job.startswith("predict_"))
        assert expected <= graph.references["analyze_c4"]
        assert expected <= graph.dependencies["analyze_c4"]
        argv = rendered(graph, "analyze_c4", tmp_path, smoke=False)
        assert argv.count("--independent") == len(selected)
        assert argv.count("--main-run") == 1 and "results/runs/c4_formal" in option(argv, "--main-run")


@pytest.mark.parametrize(("first", "second", "expected"), [
    ((-.05, .05, "exact"), (-.10, .10, "exact"), "observationally equivalent"),
    ((2.4, np.inf, "censored"), (1.1, np.inf, "censored"), "degradation"),
    ((-np.inf, -1., "censored"), (-2., -.2, "exact"), "improvement"),
    ((-.3, -.2, "exact"), (.1, np.inf, "censored"), "seed disagreement"),
    ((-np.inf, np.inf, "censored"), (1., np.inf, "censored"), "inconclusive"),
    ((-.3, .04, "exact"), (-.1, .12, "exact"), "inconclusive"),
    ((0., .08, "censored"), (.02, .09, "exact"), "inconclusive"),
])
def test_c4_classification(first, second, expected):
    x10 = {seed: dict(zip(("ci_lo", "ci_hi", "estimate_kind"), interval, strict=True))
           for seed, interval in zip(c4.SEEDS, (first, second), strict=True)}
    assert analysis.classify(x10, tolerance=.1)[0] == expected


def test_c4_classification_priority_and_recommendation():
    assert analysis.classify({}, tolerance=.1)[0] == "inconclusive"
    window = {seed: {"delta": .51} for seed in c4.SEEDS}
    assert analysis.classify({}, tolerance=.1, window=window)[0] == "strong degradation"
    window[42]["delta"] = .5
    assert analysis.classify({}, tolerance=.1, window=window)[0] == "inconclusive"
    equivalent = "observationally equivalent"
    budget = {42: {"ci_hi": .25}, 43: {"ci_hi": .2}}
    assert analysis.recommendation(equivalent, budget)
    assert not analysis.recommendation("improvement", budget)
    assert not analysis.recommendation(equivalent, budget | {43: {"ci_hi": .251}})
    assert not analysis.recommendation(equivalent, {42: budget[42]})


def test_c4_paired_and_independent_bootstrap():
    p = ("tdl-a", 4.)
    ids = np.arange(16)
    flags = (ids % 3 == 0)[None, :, None]
    left = Curves({p: ids}, [(42, "a"), (43, "a")], {p: np.concatenate((flags, flags))})
    right = Curves({p: ids}, [(42, "a")], {p: flags})
    for paired in (True, False):
        draws = analysis.sample_group({0: left, 7: right}, paired=paired,
                                      rng=np.random.default_rng(20261210), replicates=128)
        assert np.array_equal(draws[0][p][:, 0], draws[0][p][:, 1])
        assert np.array_equal(draws[0][p][:, 0], draws[7][p][:, 0]) is paired
    moved = replace(right, ids={p: ids + 1})
    with pytest.raises(ValueError, match="matching ordered frame IDs"):
        analysis.sample_group({0: left, 7: moved}, paired=True, rng=np.random.default_rng(), replicates=2)


def test_c4_synthetic_summary_runs_both_sampling_modes():
    channels = {"tdl-a": (0., 4., 12., 16., 20.), "tdl-c300": (0., 17.5, 20.), "double-tdl": (17.5, 20.)}
    curves = {}
    for group in c4.GROUPS:
        curves[group] = {}
        for slot in (0, 7):
            arms = c4.Q1_ARMS[group] + (("stats-kbest", "md-pdp") if group == "mcs22" and slot == 0 else ())
            keys = [(seed, arm) for seed in c4.SEEDS for arm in arms]
            ids, errors = {}, {}
            for i, (channel, snr) in enumerate((c, x) for c, snrs in channels.items() if slot == 0 or c == "tdl-a"
                                              for x in snrs):
                ids[channel, snr] = np.arange(10 * i, 10 * (i + 1))
                flags = np.full((len(keys), 10, 2), snr < 12.)
                if slot == 7 and group == "u2r4":
                    flags[keys.index((42, "a0"))] = True
                    flags[keys.index((43, "a0"))] = True
                errors[channel, snr] = flags
            curves[group][slot] = Curves(ids, keys, errors)
    modes = dict(zip(c4.GROUPS, ("exact", "independent", "exact"), strict=True))
    tables, recommend = analysis.summarize(curves, modes, smoke=False, replicates=6)
    assert recommend
    assert next(r["classification"] for r in tables["classifications"]
                if r["group"] == "u2r4" and r["a"] == "a0") == "degradation"
    assert all(not row["paired"] for row in tables["differences"] if row["group"] == "u1r4")
    assert all(row["paired"] for row in tables["differences"] if row["effect"] == "64QAM raw-LS")
    assert any(row["effect"] == "cross-slot loss budget" for row in tables["differences"])
    diagnostic, outcome = analysis.summarize(curves, modes, smoke=True, replicates=6)
    assert outcome is None and "classifications" not in diagnostic


@pytest.mark.parametrize("change", ("none", "crc_ok", "bit_errors", "tb_error", "digest"))
def test_c4_consistency_prefix(change):
    point = ("tdl-a", 4.)
    left = SimpleNamespace(ids={point: np.arange(8)}, digests={point: ("full-input", "full-observation")},
                           invariant_flags={point: {f"b0/{field}": np.zeros((8, 2), dtype=bool)
                                                    for field in ("tb_error", "crc_ok", "bit_errors")}})
    right = SimpleNamespace(ids={point: np.arange(4)}, digests={point: ("prefix-input", "prefix-observation")},
                            invariant_flags={point: {f"ls-lmmse/{field}": np.zeros((4, 2), dtype=bool)
                                                     for field in ("tb_error", "crc_ok", "bit_errors")}})
    expected = right.digests.copy()
    if change == "none":
        analysis.verify_invariant(left, right, reference="b0", prefix_digests=expected)
        return
    if change == "digest":
        right.digests[point] = ("wrong", "wrong")
    else:
        right.invariant_flags[point][f"ls-lmmse/{change}"][0, 0] = True
    with pytest.raises(ValueError, match=f"Consistency receiver .*{change}"):
        analysis.verify_invariant(left, right, reference="b0", prefix_digests=expected)


@pytest.mark.parametrize("group", c4.GROUPS)
def test_c4_frozen_bindings_and_evaluation(group):
    required = (c4.source_dataset(group), c4.frozen_baseline(group, 42),
                c4.archive("c3_formal", "eval_pilot_base"), c4.archive("c2_formal", "b1turbo_check_u2r4_42"),
                c4.archive("nrx_long_formal", "eval_mcs9_42_best"))
    if not all((directory / "manifest.json").is_file() for directory in required):
        pytest.skip("Frozen C4 input runs are unavailable")
    data = c4.read_dataset(c4.source_dataset(group), c4.SOURCE_CONFIG[group])
    bound = verify_frozen(group, 42)
    assert bound["nrx"]["nrx-last"]["training"]["training_step"] == 40000
    columns = {"topology": "u1r4" if group == "u1r4" else "u2r4", "training_seed": 42}
    if group == "mcs22":
        columns["mcs_index"] = 22
    run = analysis.read_eval(c4.frozen_baseline(group, 42), data, columns, invariant=(c3.INVARIANT,))
    assert run.manifest["dataset_sha256"] == data[1]
    source_path = c4.source_dataset(group)
    assert bound["artifacts"][str(source_path / "manifest.json")] == shards.sha256(source_path / "manifest.json")
    if group != "u1r4":
        best = analysis.read_eval(c4.nrx_paths(group, 42, "nrx-best")["evaluation"], data,
                                  columns | {"mcs_index": c4.MCS[group], "checkpoint_selection": "best"})
        analysis.same_inputs(run, best)
