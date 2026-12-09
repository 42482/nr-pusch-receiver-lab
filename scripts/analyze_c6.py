#!/usr/bin/env python3
"""Analyze C6 with paired frame draws restricted to the certified dataset roles."""

import argparse
import math
from pathlib import Path
import sys

import numpy as np

from fm_receiver.data import shards
from fm_receiver.paths import output_path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import analyze_c4 as c4_analysis, c2_analysis_common as common, c4_common as c4  # noqa: E402
from scripts import c6_common as c6  # noqa: E402
from scripts.analyze_c3 import _ci, _contrast, _curves, _estimates, _training_tables  # noqa: E402
from scripts.analyze_c5 import evaluation_digests, metric_context  # noqa: E402
from scripts.check_c6_gate_failure import read_qualification  # noqa: E402
from scripts.verify_c4_inputs import check_receiver  # noqa: E402
from scripts.verify_c6_inputs import read_frozen_evaluations  # noqa: E402

BOOTSTRAP_SEED = 20261208
REPLICATES = 2000
TOLERANCE = 0.1
HIGH_SPEED_MARGIN = 0.005
A_X10 = ("tdl-a", "x10", None)
A_WINDOW = ("tdl-a", "window_bler", (0., 4.))
C_X10 = ("tdl-c300", "x10", None)
HIGH_WINDOWS = tuple((channel, "window_bler", (6., 10.)) for channel in ("tdl-a-fast", "double-tdl"))
SLOT_METRICS = (A_X10, A_WINDOW)
COST_METRICS = (A_X10, C_X10, *HIGH_WINDOWS)
METRICS = {"b": SLOT_METRICS, "pilot7": SLOT_METRICS, "c2": (*COST_METRICS, A_WINDOW)}
FAMILY_COLUMNS = {"g0": "g0", "g1": "g1", "g2": "g2@3"}


def read_candidate(directory, data, binding, training, arm, seed, role, *, smoke, study=c6,
                   column_error=ValueError):
    record, weight, digest = training
    metadata, dataset_sha = data
    label = study.MAIN_PIPELINE.split("_", 1)[0].upper()
    if dataset_sha != study.dataset_digest(binding, role):
        raise ValueError(f"{label} evaluation data changed after binding")
    reference = study.REFERENCES[role]
    columns = study.evaluation_columns(arm, seed, role, digest, nonfinite=weight is None)
    points = study.SMOKE_POINTS[role] if smoke else study.formal_points(role, metadata)
    run = c4_analysis.read_eval(directory, data, columns, invariant=(reference,), smoke=smoke,
                                points=points, prefix_frames=study.SMOKE_FRAMES)
    expected = (reference, *study.logical_names(arm)) if weight is not None else (reference,)
    if tuple(run.names) != expected:
        raise column_error(f"{label} receiver order or coverage differs for {arm}, seed {seed}, role {role}")
    check_receiver(run.manifest, reference, study.REFERENCE_SPECS[role])
    if weight is not None:
        kind = "b1-turbo" if arm == "g2" else "b1"
        for index, name in enumerate(study.logical_names(arm), 1):
            c4_analysis.verify_b1(run, name, weight, slot=study.SLOTS[role], source_layout=record["layout_id"],
                                  kind=kind, round_index=index if arm == "g2" else None, trajectory=arm)
            if role == "pilot7":
                actual = run.manifest["identity"]["receivers"][name]["pilot_source"]
                if Path(actual).resolve() != study.experiment_path(arm).resolve():
                    raise ValueError(f"{label} checkpoint uses an unexpected pilot source for {arm}")
    return run


def load_curves(inputs, failed, *, smoke):
    bindings = {seed: c6.read_binding(inputs[c6.binding_name(seed)], seed) for seed in c6.SEEDS}
    c6.read_feature_check(inputs[c6.FEATURE_JOB], bindings.values())
    datasets = c6.datasets()
    data = {role: (shards.read_manifest(path), shards.sha256(path / "manifest.json"))
            for role, path in datasets.items()}
    if any(data[role][1] != c6.dataset_digest(binding, role)
           for binding in bindings.values() for role in c6.ROLES):
        raise ValueError("C6 frozen dataset digest differs")
    pairs = shards.read_json(c4.archive(*c6.PAIRING_JOB) / "manifest.json")
    if c4.verify_pairing(pairs, data["b"], data["pilot7"], legacy=True) != "exact":
        raise ValueError("C6 across-slot comparison requires certified pairing")
    if data["c2"][1] in {data["b"][1], data["pilot7"][1]}:
        raise ValueError("C6 requires a separate C2 draw")
    points = {role: dict.fromkeys(c6.SMOKE_POINTS[role] if smoke else c6.formal_points(role, metadata),
                                  c6.SMOKE_FRAMES if smoke else metadata["testset"]["frames_per_point"])
              for role, (metadata, _) in data.items()}
    prefixes = ({role: c4_analysis.input_prefixes(datasets[role], data[role][0], points[role],
                                                  frames=c6.SMOKE_FRAMES)
                 for role in c6.ROLES} if smoke else {})
    selected = {role: {} for role in c6.ROLES}
    training, train_paths = {}, {}
    for seed in c6.SEEDS:
        frozen = read_frozen_evaluations(seed, data)
        for role, a0_source, a0_column, others in (
                ("b", "b", "b1", "slot0"), ("pilot7", "pilot7", "a0", "slot7"),
                ("c2", "c2_neural", "b1", "c2_neural")):
            c4_analysis.selected_arm(selected[role], frozen[a0_source], a0_column, (seed, "b1"), points[role])
            for control in ("b1mob", *c4.TURBO_ROUNDS):
                c4_analysis.selected_arm(selected[role], frozen[others], control, (seed, control), points[role])
        for arm in c6.ARMS:
            key = arm, seed
            if key in failed:
                continue
            train_paths[key] = inputs[c6.training_name(arm, seed)]
            checked = c6.read_training(train_paths[key], arm, seed, smoke=smoke)
            record, weight, _ = checked
            if record["layout_id"] != data["b"][0]["layout_id"]:
                raise ValueError("C6 training checkpoint has the wrong source layout")
            training[key] = record
            for role in c6.ROLES:
                run = read_candidate(inputs[c6.evaluation_name(arm, seed, role)], data[role], bindings[seed],
                                     checked, arm, seed, role, smoke=smoke)
                reference = c6.REFERENCES[role]
                c4_analysis.verify_invariant(frozen[c6.FROZEN_REFERENCES[role]], run, reference=reference,
                                             arm=reference, prefix_digests=prefixes.get(role))
                if weight is not None:
                    for name in c6.logical_names(arm):
                        c4_analysis.selected_arm(selected[role], run, name, (seed, name), points[role])
    rows, history = _training_tables(train_paths, training, history_metrics=("loss",))
    last_loss = {(row["arm"], row["seed"]): row["loss"] for row in history}
    for row in rows:
        key = row["arm"], row["seed"]
        record = training[key]
        row.update(status="unstable" if row["unstable"] else "completed", formal_training=record["formal_training"],
                   checkpoint_sha256=record["last_checkpoint_sha256"], last_validation_loss=last_loss.get(key))
    rows.extend({"arm": arm, "seed": seed, "status": "gate_failed", "instability": "overfit_failed"}
                for arm, seed in failed)
    return {role: _curves(arms) for role, arms in selected.items()}, sorted(
        rows, key=lambda row: (row["arm"], row["seed"])), history


def sample_roles(curves, *, rng, replicates):
    paired = c4_analysis.sample_group({0: curves["b"], 7: curves["pilot7"]},
                                      paired=True, rng=rng, replicates=replicates)
    independent = curves["c2"]
    return {"b": paired[0], "pilot7": paired[7],
            "c2": common.sample_counts(independent.ids, independent.errors, replicates=replicates, rng=rng)}


def difference(estimates, effect, definition, terms, *, seed, a, b):
    roles = {role for _, role, _ in terms}
    if not roles or not (roles <= {"b", "pilot7"} or roles == {"c2"}):
        raise ValueError("C6 contrasts require the same role or the certified b/pilot7 pair")
    stats = [(sign, estimates[role, definition][0].get(arm)) for sign, role, arm in terms]
    count = min(estimates[role, definition][1] for _, role, _ in terms)
    role_label = "/".join(role for role in c6.ROLES if role in roles)
    return _contrast({"seed": seed, "role": role_label} | metric_context(definition, count),
                     effect, a, b, stats, paired=True)


def upper_ok(rows, bound, *, points=None):
    return set(rows) == set(c6.SEEDS) and all(
        row.get("ci_hi") is not None and math.isfinite(row["ci_hi"]) and row["ci_hi"] <= bound
        and (points is None or row["snr_points"] == points) for row in rows.values())


def adoption(statuses, slot_class, cost, budget):
    if any(statuses.get(seed) != "completed" for seed in c6.SEEDS):
        return "unavailable"
    if slot_class in ("strong degradation", "degradation"):
        return "slot dependence remains"
    if slot_class == "improvement":
        return "slot invariance not established (slot 7 improves)"
    if slot_class != "observationally equivalent":
        return "slot invariance not established"
    if upper_ok(cost, TOLERANCE) and upper_ok(budget, TOLERANCE):
        return "no-cost replacement"
    if any(row.get("ci_lo") is not None and row["ci_lo"] > TOLERANCE
           for rows in (cost, budget) for row in rows.values()):
        return "slot invariant with cost"
    return "slot invariant, cost undetermined"


def formal_decisions(tables, comparisons, training_rows):
    statuses = {(row["arm"], row["seed"]): row["status"] for row in training_rows}
    slot_classes = {}
    for (effect, definition, a, b), rows in comparisons.items():
        if definition != A_X10 or effect not in ("slot change", "slot 0 masking cost"):
            continue
        window = comparisons[effect, A_WINDOW, a, b] if effect == "slot change" else None
        label, reason = c4_analysis.classify(rows, tolerance=TOLERANCE, window=window)
        tables["classifications"].append({"effect": effect, "a": a, "b": b, "classification": label,
                                          "reason": reason})
        if effect == "slot change":
            slot_classes[a.removesuffix("@7")] = label
    result = {}
    for arm, candidate in FAMILY_COLUMNS.items():
        control = c6.CONTROLS[candidate]
        costs = comparisons["slot 0 masking cost", A_X10, candidate, control]
        budget = comparisons["cross-slot loss budget", A_X10, f"{candidate}@7", f"{control}@0"]
        label = adoption({seed: statuses.get((arm, seed)) for seed in c6.SEEDS},
                         slot_classes[candidate], costs, budget)
        speed = all(upper_ok(comparisons["slot 0 masking cost", window, candidate, control],
                             HIGH_SPEED_MARGIN, points=9) for window in HIGH_WINDOWS)
        tdl_c = upper_ok(comparisons["slot 0 masking cost", C_X10, candidate, control], TOLERANCE)
        result[arm] = {"adoption": label, "slot_classification": slot_classes[candidate],
                       "high_speed_retained": speed, "tdl_c_retained": tdl_c}
        tables["classifications"].append({"effect": "adoption", "a": candidate, "b": control,
                                          "classification": label,
                                          "high_speed_retained": speed, "tdl_c_retained": tdl_c})
    return result


def summarize(curves, training_rows, *, smoke=False, replicates=REPLICATES):
    draws = sample_roles(curves, rng=np.random.default_rng(BOOTSTRAP_SEED), replicates=replicates)
    tables = {name: [] for name in ("x10", "window_bler", "differences", "classifications")}
    tables["training"] = training_rows
    comparisons = {}
    names = tuple(c6.CONTROLS) + tuple(c6.CONTROLS.values())
    for seed in c6.SEEDS:
        estimates = {}
        for role, definitions in METRICS.items():
            for definition in definitions:
                channel, metric, window = definition
                covered = any(p[0] == channel and (window is None or window[0] <= p[1] <= window[1])
                              for p in curves[role].ids)
                values, count = _estimates(curves[role], draws[role], seed, None, *definition) if covered else ({}, 0)
                estimates[role, definition] = values, count
                for name in names:
                    row = {"seed": seed, "role": role, "slot": c6.SLOTS[role], "receiver": name}
                    if name in values:
                        value, kind, bounds, samples = values[name]
                        row.update(value=value, kind=kind, lo=float(bounds[0]), hi=float(bounds[1]), **_ci(samples))
                    else:
                        row.update(value=None, kind="unavailable", lo=None, hi=None, ci_lo=None, ci_hi=None)
                    tables[metric].append(row | metric_context(definition, count))

        def add(effect, definition, terms, a, b):
            row = difference(estimates, effect, definition, terms, seed=seed, a=a, b=b)
            tables["differences"].append(row)
            comparisons.setdefault((effect, definition, a, b), {})[seed] = row

        for candidate, control in c6.CONTROLS.items():
            shift = [(1, "pilot7", candidate), (-1, "b", candidate)]
            control_shift = [(-1, "pilot7", control), (1, "b", control)]
            for definition in SLOT_METRICS:
                add("slot change", definition, shift, f"{candidate}@7", f"{candidate}@0")
                add("difference of slot changes", definition, shift + control_shift,
                    f"({candidate}@7 - {candidate}@0)", f"({control}@7 - {control}@0)")
            add("cross-slot loss budget", A_X10, [(1, "pilot7", candidate), (-1, "b", control)],
                f"{candidate}@7", f"{control}@0")
            for definition in COST_METRICS:
                add("slot 0 masking cost", definition, [(1, "c2", candidate), (-1, "c2", control)],
                    candidate, control)
        for a, b in (("g2@3", "g2@1"), ("g2@3", "g1"), ("g1", "g0")):
            for definition in METRICS["c2"]:
                add("descriptive", definition, [(1, "c2", a), (-1, "c2", b)], a, b)
    return tables, None if smoke else formal_decisions(tables, comparisons, training_rows)


def report_lines(decision, *, smoke):
    lines = ["# C6 pilot IQ masking at MCS 9", "",
             "G0, G1 and G2 retrain the two-UE, four-antenna B1 receivers with pilot IQ masking and masked-grid "
             "normalization. The interpolated LS input uses the pilots from the observed slot.",
             "", "The slot contrast uses matched frames. C2 uses a separate draw. Each seed has its own "
             "whole-frame bootstrap intervals. The CSVs retain censored x10 bounds and all three G2 rounds.", ""]
    if smoke:
        return [*lines, "The diagnostic frame prefix omits formal adoption and retention decisions."]
    lines.extend(["| Arm | Adoption | High-speed retained | TDL-C retained |", "| --- | --- | --- | --- |"])
    for arm, row in decision.items():
        speed = "Established" if row["high_speed_retained"] else "Unestablished"
        tdl_c = "Established" if row["tdl_c_retained"] else "Unestablished"
        lines.append(f"| {arm.upper()} | {row['adoption']} | {speed} | {tdl_c} |")
    return lines


def analyze(main_run, output, *, smoke=False, qualification=None):
    if smoke and qualification is not None:
        raise ValueError("C6 gate fallback requires a formal run")
    main_run = main_run.resolve()
    failed = [] if qualification is None else read_qualification(main_run, qualification)
    paths = c6.analysis_inputs(main_run, failed)
    reports = c6.report_inputs(main_run, failed)
    output = output_path(output, *paths.values(), *reports, *c6.datasets().values(),
                         *((main_run,) if qualification is not None else ()))
    digests = {name: shards.sha256(path / "manifest.json") for name, path in paths.items()}
    report_digests = evaluation_digests(reports)
    curves, training_rows, history = load_curves(paths, failed, smoke=smoke)
    tables, decision = summarize(curves, training_rows, smoke=smoke)
    tables["training_history"] = history
    if (any(shards.sha256(path / "manifest.json") != digests[name] for name, path in paths.items())
            or evaluation_digests(reports) != report_digests):
        raise ValueError("C6 inputs changed during analysis")
    manifest = {"status": "completed", "kind": "c6_analysis", "topology": c6.TOPOLOGY,
                "smoke": smoke, "diagnostic": smoke, "formal": not smoke, "pairing": "exact",
                "paired_roles": ["b", "pilot7"], "independent_role": "c2",
                "bootstrap_seed": BOOTSTRAP_SEED, "replicates": REPLICATES, "failed_gates": failed,
                "input_manifest_sha256": digests, "report_evaluations": report_digests, "adoption": decision}
    return common.write_analysis(output, manifest, tables, report_lines(decision, smoke=smoke))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--qualification", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    try:
        analyze(args.main_run, args.output, smoke=args.smoke, qualification=args.qualification)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
