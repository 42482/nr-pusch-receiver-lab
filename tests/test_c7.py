"""CPU acceptance and regression tests for C7."""

import csv
from dataclasses import replace
import json
import shutil
import subprocess
import tomllib
from types import SimpleNamespace

import numpy as np
import pytest

from fm_receiver.builders import build_pusch
from fm_receiver.config import load_experiment
from fm_receiver.data import shards
from fm_receiver.evaluation import paired
from fm_receiver.jobs.graph import load_pipeline, output_path as job_output
from fm_receiver.models.outer import OuterTransformer
from fm_receiver.training import trainer
from fm_receiver.training.stages import TrainOptions
from fm_receiver.training.verification import check_experiment_training, stage_checked_training
from scripts import analyze_c4, analyze_c7 as analysis, c2_analysis_common as common, c3_common as c3
from scripts import c7_common as c7, check_c7_gate_failure as gates, generate_c7_pipelines as generated
from scripts.check_c7_features import check_features
from scripts.evaluate_c7 import evaluate_arm
from scripts.verify_c7_inputs import read_frozen_evaluations, verify_frozen

PIPELINES = c7.ROOT / "configs/pipelines"
HISTORICAL_PIPELINES = (
    "c4_pilot", "c4_pilot_indep_u1r4", "c4_pilot_indep_mcs22", "c4_pilot_indep_both",
    "c5_mask", "c5_mask_gate_fallback", "c6_mask9", "c6_mask9_gate_fallback",
)


def test_h0_config_and_parameter_count():
    path = c7.experiment_path("h0")
    h0 = tomllib.loads(path.read_text())
    a2_path = c3.experiment_path("a2")
    a2 = tomllib.loads(a2_path.read_text())
    assert h0.pop("label") == "c7_h0_u2r4"
    assert h0["model"]["outer"].pop("zero_pilot_y") is True
    del a2["label"]
    assert h0 == a2
    h0, _ = load_experiment(path)
    a2, _ = load_experiment(a2_path)
    component = build_pusch(h0.link, "cpu")
    for exp in (a2, h0):
        model = OuterTransformer(component.adapter, exp.model.outer)
        assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 494980


def test_historical_pipelines_match_frozen_git_bytes():
    if shutil.which("git") is None or subprocess.run(
        ["git", "cat-file", "-e", "043d7f9^{commit}"], cwd=c7.ROOT, capture_output=True,
    ).returncode:
        pytest.skip("Git revision 043d7f9 is unavailable")
    for name in HISTORICAL_PIPELINES:
        path = PIPELINES / f"{name}.toml"
        frozen = subprocess.check_output(["git", "show", f"043d7f9:{path.relative_to(c7.ROOT)}"], cwd=c7.ROOT)
        assert path.read_bytes() == frozen, path.name


def training_rows(*, missing=(), status="unstable"):
    return [{"arm": "h0", "seed": seed, "has_weights": seed not in missing,
             "status": status if seed in missing else "completed"} for seed in c7.SEEDS]


def role_points(smoke):
    snrs = [snr / 2 for snr in range(-12, 21)]
    a = [("tdl-a", snr) for snr in snrs]
    c = [("tdl-c300", snr) for snr in snrs]
    double = [("double-tdl", snr) for snr in snrs]
    fast = [("tdl-a-fast", snr) for snr in snrs]
    return c7.SMOKE_POINTS if smoke else {"b": [*a, *c, *double], "pilot7": a,
                                           "c2": [*a, *(p for p in fast if p[1] >= 6), *c,
                                                  *(p for p in double if p[1] >= 6)]}


def synthetic_curves(*, smoke=False, missing=(), censored=False):
    points = role_points(smoke)
    coverage = {role: dict.fromkeys(grid, 16) for role, grid in points.items()}
    channels = ("tdl-a", "tdl-a-fast", "tdl-c300", "double-tdl")

    def evaluation(role, grid, columns):
        ids, errors = {}, {}
        for scene, snr in grid:
            start = (10000 if role == "c2" else 0) + 1600 * channels.index(scene) + 32 * int(2 * (snr + 6))
            ids[scene, snr] = start + np.arange(16)
            flags = np.zeros((len(columns), 16, 2), dtype=bool)
            for index, name in enumerate(columns):
                if name == "a0" and role == "pilot7" or name == "h0" and censored:
                    flags[index] = True
                elif snr < 2:
                    flags[index, :8] = True
            errors[scene, snr] = flags
        return SimpleNamespace(names=list(columns), ids=ids, errors=errors)

    frozen_columns = {}
    for sources in c7.CURVE_SOURCES.values():
        for source, column in sources.values():
            frozen_columns.setdefault(source, set()).add(column)
    frozen = {}
    for source, columns in frozen_columns.items():
        role = c7.FROZEN_ROLES[source]
        grid = c7.group_points("b/tdl-a", points[role]) if source in c7.TDL_A_SOURCES else points[role]
        frozen[source] = evaluation(role, grid, sorted(columns))
    return {seed: analysis.assemble_curves(
        seed, frozen, {role: evaluation(role, grid, ("h0",)) for role, grid in points.items() if seed not in missing},
        coverage,
    ) for seed in c7.SEEDS}


def test_curve_groups_fixed_draw_order_and_seed_independence(monkeypatch):
    original = common.sample_counts
    calls = []

    def record(ids, errors, *, replicates, rng):
        calls.append((len(ids), tuple(sorted({point[0] for point in ids})), rng))
        return original(ids, errors, replicates=replicates, rng=rng)

    monkeypatch.setattr(common, "sample_counts", record)
    curves = synthetic_curves()
    for seed in c7.SEEDS:
        assert {group: (len(curve.ids), set(curve.arms(seed))) for group, curve in curves[seed].items()} == {
            "b/tdl-a": (33, {"h0", "a0", "a2", "g0"}), "b/other": (66, {"h0", "a0", "a2"}),
            "pilot7": (33, {"h0", "a0", "a2", "g0"}), "c2": (84, {"h0", "a0", "g0"}),
        }
    full, _ = analysis.summarize(curves, training_rows(), replicates=20)
    missing, decision = analysis.summarize(synthetic_curves(missing=(42,)), training_rows(missing=(42,)),
                                           replicates=20)
    expected_order = [(33, ("tdl-a",)), (66, ("double-tdl", "tdl-c300")),
                      (84, ("double-tdl", "tdl-a", "tdl-a-fast", "tdl-c300"))] * 2
    assert [(count, channels) for count, channels, _ in calls] == expected_order * 2
    for run in (calls[:6], calls[6:]):
        assert all(rng is run[0][2] for _, _, rng in run)
    for name in ("differences", "x10", "window_bler"):
        assert [row for row in full[name] if row["seed"] == 43] == [row for row in missing[name] if row["seed"] == 43]
    assert decision["adoption"] == "unavailable"
    assert all(row["estimate_kind"] == "unavailable" for row in missing["differences"] if row["seed"] == 42)


def test_pairing_uses_identical_positions_only_for_paired_groups():
    curves = synthetic_curves()[42]
    left = curves["b/tdl-a"]
    right = curves["pilot7"]
    draws = analysis.sample_roles(curves, rng=np.random.default_rng(11), replicates=20)
    for point in right.ids:
        np.testing.assert_array_equal(draws["b/tdl-a"][point][:, left.arms(42).index("h0")],
                                      draws["pilot7"][point][:, right.arms(42).index("h0")])
    point = ("tdl-a", 1.)
    assert not np.array_equal(draws["b/tdl-a"][point][:, left.arms(42).index("h0")],
                              draws["c2"][point][:, curves["c2"].arms(42).index("h0")])


def estimate(bounds, *, kind="exact", boot=None):
    return bounds[0], kind, np.asarray(bounds), np.tile(bounds if boot is None else boot, (10, 1))


def test_four_contrast_shapes_and_csv_bound_columns(tmp_path):
    contrast = next(spec for spec in analysis.COMPARISONS if spec.number == "P2" and spec.b.startswith("a0"))
    exact = estimate((2., 2.))
    right_tail = estimate((10., np.inf), kind="gt")
    rows = []
    for h7, a7, present in ((estimate((2., 2.), boot=(2., np.inf)), exact, True),
                            (exact, right_tail, True), (right_tail, right_tail, True), (None, exact, False)):
        stats = {("b/tdl-a", analysis.A_X10): ({"h0": exact, "a0": exact}, 33),
                 ("pilot7", analysis.A_X10): ({"h0": h7, "a0": a7}, 33)}
        rows.append(analysis.difference(stats, 42, contrast, operands_present=present, smoke=False))

    assert [row["estimate_kind"] for row in rows] == ["exact", "censored", "censored", "unavailable"]
    assert [row["estimate_shape"] for row in rows] == ["exact", "one_sided", "unbounded", "unavailable"]
    assert [row["ci_shape"] for row in rows] == ["one_sided", "one_sided", "unbounded", "unavailable"]
    assert [tuple(row[k] for k in analysis.BOUNDS) for row in rows] == [
        (0., 0., 0., np.inf), (-np.inf, -8., -np.inf, -8.), (-np.inf, np.inf, -np.inf, np.inf),
        (None, None, None, None),
    ]
    folder = tmp_path / "all-missing"
    common.write_analysis(folder, {}, {"differences": rows[-1:]}, [])
    with (folder / "differences.csv").open() as stream:
        stored = next(csv.DictReader(stream))
    assert {key: stored[key] for key in analysis.BOUNDS} == dict.fromkeys(analysis.BOUNDS, "")


def test_classifies_only_five_predeclared_comparisons(monkeypatch):
    original = analyze_c4.classify
    windows = []

    def record(rows, *, tolerance, window=None):
        windows.append(window)
        return original(rows, tolerance=tolerance, window=window)

    monkeypatch.setattr(analyze_c4, "classify", record)
    tables, decision = analysis.summarize(synthetic_curves(), training_rows(), replicates=20)
    assert [(row["effect"], row["role"]) for row in tables["classifications"]] == [
        ("P1", "b/pilot7"), ("P3", "c2"), ("P5", "c2"), ("P5", "b"), ("P6", "b"),
    ]
    assert all(row["snr_points"] == 9 for row in windows[0].values())
    assert windows[1:] == [None] * 4
    assert decision["adoption"] == "no-cost replacement" and decision["mapping_row"] == 1
    differences = [row for row in tables["differences"] if row["seed"] == 42]
    assert len(differences) == 18
    assert {row["channel"] for row in differences if row["effect"] == "P3" and row["metric"] == "window_bler"} == {
        "tdl-a-fast", "double-tdl",
    }
    assert sum(row["effect"] == "P2" for row in differences) == 2


@pytest.mark.parametrize("adoption,retained,p6,row,returns_a2", [
    ("no-cost replacement", True, "observationally equivalent", 1, False),
    ("no-cost replacement", False, "observationally equivalent", 2, False),
    ("slot invariant, cost undetermined", True, "degradation", 3, False),
    ("slot invariant with cost", True, "degradation", 4, True),
    ("slot invariant with cost", True, "strong degradation", 4, False),
    ("slot invariant with cost", False, "inconclusive", 4, False),
    ("unavailable", False, "degradation", 5, False),
    ("slot dependence remains", False, "inconclusive", 5, False),
    ("slot invariance not established", False, "inconclusive", 5, False),
    ("slot invariance not established (slot 7 improves)", False, "degradation", 5, False),
])
def test_adoption_mapping(adoption, retained, p6, row, returns_a2):
    selected, text = analysis.mapping(adoption, retained, p6)
    assert selected == row
    assert ("候选退回 A2" in text) is returns_a2


def test_tdl_c_stability_requires_exact_crossings():
    rows = {42: {"kind": "exact", "value": 0.}, 43: {"kind": "exact", "value": .3}}
    assert analysis.tdl_c_seed_stable(rows)
    assert not analysis.tdl_c_seed_stable(rows | {43: {"kind": "gt", "value": .1}})
    assert not analysis.tdl_c_seed_stable(rows | {43: {"kind": "le", "value": .1}})
    assert not analysis.tdl_c_seed_stable(rows | {43: {"kind": "exact", "value": .301}})
    assert not analysis.tdl_c_seed_stable({42: rows[42]})


def test_smoke_availability_and_sparse_metrics(monkeypatch):
    monkeypatch.setattr(analyze_c4, "classify", lambda *args, **kwargs: pytest.fail("classified a diagnostic grid"))
    tables, decision = analysis.summarize(synthetic_curves(smoke=True, censored=True),
                                          training_rows(), smoke=True, replicates=10)
    assert decision is None and not tables["classifications"]
    assert analysis.smoke_acceptance(tables["training"]) == "passed"
    assert {row["coverage_status"] for row in tables["differences"]} == {"legal_censoring", "insufficient_points"}
    assert all(row["operands_present"] for row in tables["differences"])
    assert all(row["value"] is None for row in tables["window_bler"])
    assert all(row["delta"] is None for row in tables["differences"] if row["metric"] == "window_bler")

    curves = synthetic_curves(smoke=True, missing=(42,))
    tables, _ = analysis.summarize(curves, training_rows(missing=(42,)), smoke=True, replicates=10)
    assert analysis.smoke_acceptance(tables["training"]) == "no_weights"
    assert all(row["coverage_status"] == "no_weights" for row in tables["differences"] if row["seed"] == 42)
    with pytest.raises(analysis.CandidateColumnError, match="Missing C7 comparison column") as exc:
        analysis.summarize(curves, training_rows(), smoke=True, replicates=10)
    assert exc.value.status == "missing_column"


@pytest.fixture(scope="module")
def frozen(tmp_path_factory):
    files = [c7.ROOT / "results/runs" / run / "state.json" for run, _ in c7.frozen_archives(42)]
    if any(not path.is_file() for path in files):
        pytest.skip("Frozen C7 archives are unavailable")
    directories = [tmp_path_factory.mktemp(f"c7-binding-{seed}") for seed in c7.SEEDS]
    for seed, directory in zip(c7.SEEDS, directories, strict=True):
        shards.write_json(directory / "manifest.json", verify_frozen(seed))
    features = tmp_path_factory.mktemp("c7-features")
    shards.write_json(features / "manifest.json", check_features(directories))
    return directories, features


def test_frozen_binding_and_same_observation_feature_bytes(frozen, tmp_path):
    dirs, features = frozen
    binding = c7.read_binding(dirs[0], 42)
    assert set(binding["weights"]) == {"a0", "a2", "g0"}
    assert c7.read_feature_check(features, (binding,))
    record = shards.read_json(features / "manifest.json")
    assert record["point"] == ["tdl-a", 2.] and record["frames"] == 64
    assert record["arms"]["h0"] == dict.fromkeys(c7.FEATURE_ASSERTIONS, True)
    relative = (c7.frozen_evaluations(42)["g0_c2"] / "metrics.json").relative_to(c7.ROOT)
    del binding["artifacts"][str(relative)]
    shards.write_json(tmp_path / "manifest.json", binding)
    with pytest.raises(ValueError, match="Incomplete C7 frozen binding"):
        c7.read_binding(tmp_path, 42)


def test_frozen_reference_33_points_and_two_16_frame_prefixes(frozen, monkeypatch):
    dirs, _ = frozen
    binding = c7.read_binding(dirs[0], 42)
    datasets = c7.datasets()
    data = {role: (shards.read_manifest(path), c7.dataset_digest(binding, role)) for role, path in datasets.items()}
    archived = read_frozen_evaluations(42, data, weights=binding["weights"])
    assert {name: len(run.points) for name, run in archived.items()} == {
        "b": 99, "a2_b": 99, "slot0": 33, "pilot7": 33, "slot7": 33, "c2_base": 132, "c2_neural": 132,
        "g0_b": 33, "g0_pilot7": 33, "g0_c2": 84,
    }
    expected = {("tdl-a", 0.), ("tdl-a", 4.)}
    original = analyze_c4.verify_invariant
    checked = []

    def record(frozen_run, current, **kwargs):
        if frozen_run is archived["slot0"]:
            checked.append({point: len(current.ids[point]) for point in kwargs["points"]})
        return original(frozen_run, current, **kwargs)

    monkeypatch.setattr(analyze_c4, "verify_invariant", record)
    source = archived["a2_b"]
    analysis.verify_references(archived, source, "b")
    assert len(checked[0]) == 33 and set(checked[0].values()) == {2048}
    points = c7.SMOKE_POINTS["b"]
    prefixes = analyze_c4.input_prefixes(datasets["b"], data["b"][0], points, frames=16)
    current = replace(source, ids={p: source.ids[p][:16] for p in points}, digests=prefixes,
                      invariant_flags={p: {key: value[:16] for key, value in source.invariant_flags[p].items()}
                                       for p in points})
    analysis.verify_references(archived, current, "b", prefix_digests=prefixes)
    assert checked[1] == dict.fromkeys(expected, 16)
    bad_digest = current.digests | {("tdl-a", 4.): ("0" * 64, "1" * 64)}
    with pytest.raises(ValueError, match="input digest or frame IDs differ"):
        analysis.verify_references(archived, replace(current, digests=bad_digest), "b", prefix_digests=prefixes)


def test_evaluator_fixed_role_coordinates_and_no_weights(frozen, monkeypatch, tmp_path):
    dirs, features = frozen
    monkeypatch.setattr(c7, "read_training", lambda *args, **kw: ({}, None, "0" * 64))
    calls = []

    def capture(directory, specs, output, root, **kwargs):
        calls.append((directory, tuple(spec.name for spec in specs), kwargs))

    monkeypatch.setattr(paired, "evaluate", capture)
    for role, dataset in c7.datasets().items():
        for smoke in (False, True):
            args = {"points": c7.SMOKE_POINTS[role], "frames_per_point": 16} if smoke else {}
            evaluate_arm("h0", 42, role, dataset, dirs[0], features, tmp_path / "training", tmp_path / "evaluation",
                         device="cpu", smoke=smoke, **args)
            path, names, options = calls[-1]
            assert path == dataset and names == (c7.REFERENCES[role],)
            assert options["stop"] == "fixed" and options["per_frame"]
            assert options["columns"]["candidate_missing"] == "nonfinite"
            assert options["frames_per_point"] == (16 if smoke else None)
            if smoke:
                assert options["points"] == c7.SMOKE_POINTS[role]
            else:
                assert len(options["points"]) == {"b": 99, "pilot7": 33, "c2": 84}[role]


def test_h0_cpu_smoke_evaluates_slot7_on_bound_prefix(frozen, tmp_path):
    dirs, features = frozen
    exp, _ = load_experiment(c7.experiment_path("h0"))
    exp = replace(exp, link=replace(exp.link, runtime=replace(exp.link.runtime, device="cpu")))
    options = TrainOptions.from_experiment(exp, "outer", 42, steps=1, validation_frames=4)
    trained, training, output = (tmp_path / name for name in ("trained", "training", "eval"))
    trainer.train(exp, "cpu", options, trained, c7.ROOT)
    record = check_experiment_training(trained, exp, "outer", 42, 1, smoke=True, allow_instability=True)
    training.mkdir()
    shards.write_json(training / "manifest.json", stage_checked_training(trained, training, record))
    role = "pilot7"
    dataset = c7.datasets()[role]
    evaluate_arm("h0", 42, role, dataset, dirs[0], features, training, output, device="cpu",
                 smoke=True, points=c7.SMOKE_POINTS[role], frames_per_point=16)
    binding = c7.read_binding(dirs[0], 42)
    data = shards.read_manifest(dataset), c7.dataset_digest(binding, role)
    checked = c7.read_training(training, "h0", 42, smoke=True)
    run = analysis.read_candidate(output, data, binding, checked, "h0", 42, role, smoke=True)
    prefixes = analyze_c4.input_prefixes(dataset, data[0], c7.SMOKE_POINTS[role], frames=16)
    assert run.names == ["ls-lmmse", "h0"] and run.digests == prefixes
    assert set(run.points.values()) == {16}


@pytest.mark.parametrize("pipeline,build", [(c7.MAIN_PIPELINE, generated.main_graph),
                                            (c7.FALLBACK_PIPELINE, generated.fallback_graph)])
def test_all_c7_tasks_are_local_with_expected_gpu_and_deps(pipeline, build, tmp_path):
    path = PIPELINES / f"{pipeline}.toml"
    assert path.read_bytes() == generated.shared.render(
        pipeline, build(), generator="scripts/generate_c7_pipelines.py", nrx=False,
    ).encode("utf-8")
    graph = load_pipeline(path)
    for task in graph.jobs.values():
        assert task.local_only and task.prefer == "local"
        for smoke in (False, True):
            argv, _, _ = graph.render(task.name, c7.ROOT, tmp_path, smoke=smoke, resume=True)
            assert all("{job:" not in arg for arg in argv)
    if pipeline == c7.FALLBACK_PIPELINE:
        expected = {c7.QUALIFICATION_JOB: (False, ()),
                    c7.ANALYSIS_JOB: (False, (c7.QUALIFICATION_JOB,)),
                    c7.REPORT_JOB: (False, (c7.ANALYSIS_JOB, c7.QUALIFICATION_JOB))}
    else:
        bindings = tuple(c7.binding_name(seed) for seed in c7.SEEDS)
        expected = {name: (False, ()) for name in bindings} | {c7.FEATURE_JOB: (False, bindings)}
        checks, evaluations = [], []
        for arm, seed in c7.TRAININGS:
            gate, train, check = (c7.training_name(arm, seed, stage) for stage in ("gate", "train", "check"))
            expected.update({gate: (True, ()), train: (True, (gate,)), check: (False, (train,))})
            assert "--record-instability" in graph.jobs[train].command
            checks.append(check)
            for role in c7.ROLES:
                name = c7.evaluation_name(arm, seed, role)
                evaluations.append(name)
                expected[name] = True, (check, c7.binding_name(seed), c7.FEATURE_JOB)
                assert graph.jobs[name].smoke_args[:3] == ("--smoke", "--frames-per-point", "16")
                assert shards.parse_points(graph.jobs[name].smoke_args[-1]) == c7.SMOKE_POINTS[role]
        expected[c7.ANALYSIS_JOB] = False, (*bindings, c7.FEATURE_JOB, *checks, *evaluations)
        expected[c7.REPORT_JOB] = False, (c7.ANALYSIS_JOB,)
        assert len(expected) == 17
    assert {name: (task.gpu, task.deps) for name, task in graph.jobs.items()} == expected


@pytest.mark.parametrize("case", ("single", "both", "mixed", "unconfirmed", "unrecorded", "missing_dispatch", "clean"))
def test_gate_end_state_and_current_dispatch(case, tmp_path, monkeypatch):
    graph = load_pipeline(PIPELINES / f"{c7.MAIN_PIPELINE}.toml")
    failed = (42, 43) if case == "both" else (() if case == "clean" else (42,))
    jobs = {name: {"status": "completed"} for name in graph.jobs}
    if failed:
        jobs[c7.ANALYSIS_JOB]["status"] = jobs[c7.REPORT_JOB]["status"] = "blocked_dependency"
    for arm, seed in c7.TRAININGS:
        gate = c7.training_name(arm, seed, "gate")
        status = "overfit_failed" if seed in failed else "completed"
        exit_code = 2 if seed in failed else 0
        jobs[gate].update(status=status, dispatch=f"test{seed}", exit_code=exit_code)
        if seed in failed:
            for name in c7.training_names(arm, seed) - {gate}:
                jobs[name]["status"] = "blocked_dependency"
        folder = job_output(tmp_path, gate)
        folder.mkdir(parents=True)
        shards.write_json(folder.parent / f"job-test{seed}.status.json", jobs[gate])
        exp, _ = load_experiment(c7.experiment_path(arm))
        exp = replace(exp, link=replace(exp.link, runtime=replace(exp.link.runtime, device="cpu")))
        options = TrainOptions.from_experiment(exp, "outer", seed, overfit=True)
        manifest = dict(device="cpu", status=status, formal_training=False, options={"overfit": True},
                        overfit_passed=seed not in failed, step=options.steps, seed=seed, label=exp.label,
                        signature=trainer.training_signature(exp, options))
        if case == "unconfirmed" and seed == 42:
            manifest["status"] = "completed"
        shards.write_json(folder / "manifest.json", manifest)
    state = dict(status="failed" if failed else "completed", formal=True, smoke=False,
                 jobs=jobs, pipeline={"name": graph.name, "sha256": graph.sha256})
    if case == "mixed":
        jobs[c7.evaluation_name("h0", 43, "c2")]["status"] = "interrupted"
    if case in ("unconfirmed", "unrecorded", "missing_dispatch"):
        jobs[c7.training_name("h0", 42, "gate")]["status"] = "unknown"
    if case == "missing_dispatch":
        del jobs[c7.training_name("h0", 42, "gate")]["dispatch"]
    shards.write_json(tmp_path / "state.json", state)

    failed_keys = [("h0", seed) for seed in failed]
    fallback_sources = {seed: tmp_path / f"frozen-{seed}" for seed in c7.SEEDS}
    monkeypatch.setattr(c7, "frozen_evaluations", lambda seed, root: {"slot0": fallback_sources[seed]})
    reports = c7.report_inputs(tmp_path, failed_keys)
    for folder in {*c7.analysis_inputs(tmp_path, failed_keys).values(), *reports}:
        folder.mkdir(parents=True, exist_ok=True)
        shards.write_json(folder / "manifest.json", {"status": "completed"})
        if folder in reports:
            shards.write_json(folder / "metrics.json", [])
    if case == "both":
        assert reports == list(fallback_sources.values())

    result = gates.inspect(tmp_path)
    assert result["status"] == {
        "single": "fallback_eligible", "both": "fallback_eligible", "mixed": "mixed_failure",
        "unconfirmed": "unconfirmed", "unrecorded": "mixed_failure", "missing_dispatch": "unconfirmed",
        "clean": "no_overfit_failed",
    }[case]
    if case in ("single", "both"):
        record = gates.qualify(tmp_path)
        assert len(record["blocked_jobs"]) == 5 * len(failed) + 2
        qualification = tmp_path / "qualification.json"
        shards.write_json(qualification, record)
        assert gates.read_qualification(tmp_path, qualification) == failed_keys
        (reports[0] / "metrics.json").write_text(json.dumps(["changed"]))
        with pytest.raises(ValueError, match="changed"):
            gates.read_qualification(tmp_path, qualification)
