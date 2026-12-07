#!/usr/bin/env python3
"""Validate C5 inputs and analyze paired slot changes and masking costs."""

import argparse
import math
from pathlib import Path
from statistics import mean
import sys

import numpy as np

from fm_receiver.data import shards
from fm_receiver.paths import output_path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import analyze_c4 as c4_analysis, c2_analysis_common as common, c5_common as c5  # noqa: E402
from scripts.analyze_c3 import _ci, _contrast, _curves, _estimates, _training_tables  # noqa: E402
from scripts.check_c5_gate_failure import read_qualification  # noqa: E402
from scripts.verify_c4_inputs import check_receiver  # noqa: E402
from scripts.verify_c5_inputs import read_frozen_evaluations  # noqa: E402

BOOTSTRAP_SEED = 20261207
REPLICATES = 2000
TOLERANCE = 0.25
TDL_C_MARGIN = 0.01
TDL_C_TIE = 0.005
A_X10, _, C_WINDOW, _ = c4_analysis.Q2_METRICS
A_WINDOW = ("tdl-a", "window_bler", (12., 16.))
Q1_METRICS = (A_X10, A_WINDOW)
Q2_METRICS = c4_analysis.Q2_METRICS
Q2_PAIRS = (("f0", "d1"), ("f1", "e1"), ("f0", "f1"), ("f1", "d1"))


def read_candidate(directory, data, binding, training, arm, seed, slot, *, smoke):
    record, weight, digest = training
    _, dataset_sha = data
    if dataset_sha != c5.dataset_digest(binding, slot):
        raise ValueError("C5 evaluation data changed after binding")
    reference = c5.REFERENCES[slot]
    columns = c5.evaluation_columns(arm, seed, slot, digest, nonfinite=weight is None)
    run = c4_analysis.read_eval(directory, data, columns, invariant=(reference,), smoke=smoke,
                                points=c5.SMOKE_POINTS[slot] if smoke else None, prefix_frames=c5.SMOKE_FRAMES)
    expected = (reference, arm) if weight is not None else (reference,)
    if tuple(run.names) != expected:
        raise ValueError(f"C5 receiver order or coverage differs for {arm}, seed {seed}, slot {slot}")
    check_receiver(run.manifest, reference, c5.REFERENCE_SPECS[slot])
    if weight is not None:
        c4_analysis.verify_b1(run, arm, weight, slot=slot, source_layout=record["layout_id"])
        if slot == 7:
            actual = run.manifest["identity"]["receivers"][arm]["pilot_source"]
            if Path(actual).resolve() != c5.experiment_path(arm).resolve():
                raise ValueError(f"C5 checkpoint uses an unexpected pilot source for {arm}")
    return run


def load_curves(inputs, failed, *, smoke):
    binding_paths = {seed: inputs[c5.binding_name(seed)] for seed in c5.SEEDS}
    bindings = {seed: c5.read_binding(directory, seed) for seed, directory in binding_paths.items()}
    c5.read_feature_check(inputs[c5.FEATURE_JOB], bindings.values())
    datasets = c5.datasets()
    data = {slot: (shards.read_manifest(directory), shards.sha256(directory / "manifest.json"))
            for slot, directory in datasets.items()}
    if any(data[slot][1] != c5.dataset_digest(binding, slot)
           for binding in bindings.values() for slot in c5.SLOTS):
        raise ValueError("C5 frozen dataset digest differs")
    points = {slot: dict.fromkeys(c5.SMOKE_POINTS[slot] if smoke else common.point_starts(metadata),
                                  c5.SMOKE_FRAMES if smoke else metadata["testset"]["frames_per_point"])
              for slot, (metadata, _) in data.items()}
    prefixes = ({slot: c4_analysis.input_prefixes(datasets[slot], data[slot][0], points[slot],
                                                  frames=c5.SMOKE_FRAMES)
                 for slot in c5.SLOTS} if smoke else {})
    selected = {slot: {} for slot in c5.SLOTS}
    trainings, train_paths = {}, {}
    for seed in c5.SEEDS:
        frozen = read_frozen_evaluations(seed, data)
        for slot, names in ((0, {"d1": "d1", "e1": "slot0", **dict.fromkeys(c5.DESCRIPTIVE, "baseline")}),
                            (7, {"d1": "slot7", "e1": "slot7"})):
            for arm, name in names.items():
                c4_analysis.selected_arm(selected[slot], frozen[name], arm, (seed, arm), points[slot])
        for arm in c5.ARMS:
            key = arm, seed
            if key in failed:
                continue
            train_paths[key] = inputs[c5.training_name(arm, seed)]
            training = c5.read_training(train_paths[key], arm, seed, smoke=smoke)
            record, weight, _ = training
            if record["layout_id"] != data[0][0]["layout_id"]:
                raise ValueError("C5 training checkpoint has the wrong source layout")
            trainings[key] = record
            for slot in c5.SLOTS:
                run = read_candidate(inputs[c5.evaluation_name(arm, seed, slot)], data[slot], bindings[seed],
                                     training, arm, seed, slot, smoke=smoke)
                reference = c5.REFERENCES[slot]
                c4_analysis.verify_invariant(frozen[f"slot{slot}"], run, reference=reference, arm=reference,
                                             prefix_digests=prefixes.get(slot))
                if weight is not None:
                    c4_analysis.selected_arm(selected[slot], run, arm, (seed, arm), points[slot])
    training_rows, _ = _training_tables(train_paths, trainings)
    for row in training_rows:
        key = row["arm"], row["seed"]
        record = trainings[key]
        row.update(status="unstable" if row["unstable"] else "completed", formal_training=record["formal_training"],
                   checkpoint_sha256=record["last_checkpoint_sha256"])
    training_rows.extend({"arm": arm, "seed": seed, "status": "gate_failed", "instability": "overfit_failed"}
                         for arm, seed in failed)
    return {slot: _curves(arms) for slot, arms in selected.items()}, sorted(
        training_rows, key=lambda row: (row["arm"], row["seed"]))


def recommendation(training_rows, slot_class, losses, windows, c_differences):
    training = {(row["arm"], row["seed"]): row["status"] for row in training_rows}

    def complete(rows, points):
        return set(rows) == set(c5.SEEDS) and all(
            row.get("delta") is not None and math.isfinite(row["delta"]) and row["snr_points"] == points
            for row in rows.values())

    def upper_ok(rows, bound):
        return set(rows) == set(c5.SEEDS) and all(
            row.get("ci_hi") is not None and math.isfinite(row["ci_hi"]) and row["ci_hi"] <= bound
            for row in rows.values())

    eligible, reasons = [], {}
    tdl_c_complete = 6
    for arm in c5.ARMS:
        a_windows, c_windows = windows[arm]
        issues = []
        if any(training.get((arm, seed)) != "completed" for seed in c5.SEEDS):
            issues.append("training unavailable or unstable")
        if slot_class[arm] != "observationally equivalent":
            issues.append("slot change did not establish observational equivalence")
        if not complete(a_windows, 9) or not complete(c_windows, tdl_c_complete):
            issues.append("incomplete formal BLER windows")
        if not upper_ok(losses[arm], TOLERANCE):
            issues.append("cross-slot loss budget not established")
        if not issues:
            eligible.append(arm)
        reasons[arm] = issues
    recommended = eligible[0] if eligible else None
    if len(eligible) == 2:
        averages = {arm: mean(row["delta"] for row in windows[arm][1].values()) for arm in eligible}
        gap = abs(averages["f0"] - averages["f1"])
        # Allow floating-point roundoff at the open tie boundary.
        if gap >= TDL_C_TIE or math.isclose(gap, TDL_C_TIE, rel_tol=0., abs_tol=1e-15):
            recommended = min(averages, key=averages.get)
    return {"arm": recommended, "eligible": eligible, "ineligible_reasons": reasons,
            "tdl_c_preserved": None if recommended is None else upper_ok(c_differences[recommended], TDL_C_MARGIN)}


def summarize(curves, training_rows, *, smoke=False, replicates=REPLICATES):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = c4_analysis.sample_group(curves, paired=True, rng=rng, replicates=replicates)
    tables = {name: [] for name in ("x10", "window_bler", "differences", "classifications")}
    tables["training"] = training_rows
    comparison_rows = {}
    for seed in c5.SEEDS:
        estimates = {}
        metrics = {0: (A_WINDOW, *Q2_METRICS), 7: Q1_METRICS}
        for slot, definitions in metrics.items():
            arms = (*c5.ARMS, "d1", "e1", *(c5.DESCRIPTIVE if slot == 0 else ()))
            for definition in definitions:
                channel, metric, window = definition
                available = any(p[0] == channel and (window is None or window[0] <= p[1] <= window[1])
                                for p in curves[slot].ids)
                values, count = _estimates(curves[slot], draws[slot], seed, None, *definition) if available else ({}, 0)
                estimates[slot, definition] = values, count
                for arm in arms:
                    row = {"seed": seed, "slot": slot, "receiver": arm} | metric_context(definition, count)
                    if arm in values:
                        value, kind, bounds, samples = values[arm]
                        row.update(value=value, kind=kind, lo=float(bounds[0]), hi=float(bounds[1]), **_ci(samples))
                    else:
                        row.update(value=None, kind="unavailable", lo=None, hi=None, ci_lo=None, ci_hi=None)
                    tables[metric].append(row)

        for row in training_rows:
            if row["seed"] == seed and row.get("checkpoint_sha256") is not None and any(
                    row["arm"] not in estimates[slot, definition][0] for slot, definition in ((0, A_X10), (7, A_X10))):
                raise ValueError(f"Checked C5 arm {row['arm']} seed {seed} is missing from the paired curves")

        def difference(effect, definition, terms, *, a, b):
            stats = [(sign, estimates[slot, definition][0].get(arm)) for sign, slot, arm in terms]
            count = min(estimates[slot, definition][1] for _, slot, _ in terms)
            context = {"seed": seed} | metric_context(definition, count)
            row = _contrast(context, effect, a, b, stats, paired=True)
            tables["differences"].append(row)
            comparison_rows.setdefault((effect, definition, a, b), {})[seed] = row

        for arm in c5.ARMS:
            control = c5.CONTROLS[arm]
            for definition in Q1_METRICS:
                difference("slot change", definition, [(1, 7, arm), (-1, 0, arm)], a=f"{arm}@7", b=f"{arm}@0")
                difference("difference of slot changes", definition,
                           [(1, 7, arm), (-1, 0, arm), (-1, 7, control), (1, 0, control)],
                           a=f"({arm}@7 - {arm}@0)", b=f"({control}@7 - {control}@0)")
            difference("cross-slot loss budget", A_X10, [(1, 7, arm), (-1, 0, "d1")], a=f"{arm}@7", b="d1@0")
        for a, b in Q2_PAIRS:
            for definition in Q2_METRICS:
                difference("slot 0 masking cost", definition, [(1, 0, a), (-1, 0, b)], a=a, b=b)
        for a in c5.ARMS:
            for b in c5.DESCRIPTIVE:
                for definition in Q2_METRICS:
                    difference("descriptive baseline", definition, [(1, 0, a), (-1, 0, b)], a=a, b=b)

    if smoke:
        return tables, None
    slot_class, windows, losses, c_differences = {}, {}, {}, {}
    for (effect, definition, a, b), rows in comparison_rows.items():
        if definition != A_X10 or effect not in ("slot change", "slot 0 masking cost"):
            continue
        window_rows = comparison_rows[effect, A_WINDOW, a, b] if effect == "slot change" else None
        label, reason = c4_analysis.classify(rows, tolerance=TOLERANCE, window=window_rows)
        tables["classifications"].append({"effect": effect, "a": a, "b": b, "classification": label,
                                          "reason": reason})
        if effect == "slot change":
            slot_class[a.split("@")[0]] = label
    for arm in c5.ARMS:
        windows[arm] = (comparison_rows["slot change", A_WINDOW, f"{arm}@7", f"{arm}@0"],
                        {row["seed"]: row | {"delta": row["value"]} for row in tables["window_bler"]
                         if row["slot"] == 0 and row["channel"] == "tdl-c300" and row["receiver"] == arm})
        losses[arm] = comparison_rows["cross-slot loss budget", A_X10, f"{arm}@7", "d1@0"]
        c_differences[arm] = comparison_rows["slot 0 masking cost", C_WINDOW, arm, "d1"]
    return tables, recommendation(training_rows, slot_class, losses, windows, c_differences)


def metric_context(definition, count):
    channel, metric, window = definition
    return {"channel": channel, "metric": metric, "snr_points": count,
            "window_lo": window[0] if window else None, "window_hi": window[1] if window else None}


def report_lines(tables, decision, *, smoke):
    lines = ["# C5 pilot IQ masking", "",
             "This experiment covers two UEs, four receive antennas, MCS 22 and TDL-A training. "
             "Slot 7 covers TDL-A only.",
             "F0 uses interpolated LS and F1 uses raw LS. Both remove pilot IQ from the received-grid channels "
             "and normalize using the masked grid. Relative to D1 and E1, the contrasts include both changes.", "",
             "Intervals use paired whole-frame bootstrap draws within each SNR point. They describe "
             "test-frame uncertainty separately for each training seed. Censored x10 crossings retain their bounds.", ""]
    if smoke:
        lines.extend(["This diagnostic prefix omits the formal classifications and recommendation.", ""])
    else:
        arm = decision["arm"]
        lines.extend([f"The recommended arm is {arm.upper()}." if arm else "No arm qualifies for recommendation.", ""])
        if arm:
            label = "established" if decision["tdl_c_preserved"] else "not established"
            lines.extend([f"TDL-C retention relative to D1 at slot 0 was {label}.", ""])
        for key, issues in decision["ineligible_reasons"].items():
            if issues:
                lines.append(f"- {key.upper()} did not qualify ({', '.join(issues)}).")
        if tables["classifications"]:
            lines.extend(["", "| Comparison | Classification |", "| --- | --- |"])
            for row in tables["classifications"]:
                lines.append(f"| {row['a']} - {row['b']} | {row['classification']} |")
        lines.append("")
    lines.extend(["## Training endpoints", "", "| Arm | Seed | Status | Steps |", "| --- | ---: | --- | ---: |"])
    for row in tables["training"]:
        lines.append(f"| {row['arm']} | {row['seed']} | {row['status']} | {row.get('step', 'NA')} |")
    lines.extend(["", "Per-seed estimates, contrasts and interval bounds are in the accompanying CSV files."])
    return lines


def evaluation_digests(directories):
    return {str(directory.resolve()): {name: shards.sha256(directory / name)
                                       for name in ("manifest.json", "metrics.json")}
            for directory in directories}


def analyze(main_run, output, *, smoke=False, qualification=None):
    if smoke and qualification is not None:
        raise ValueError("C5 gate fallback requires a formal run")
    main_run = main_run.resolve()
    failed = [] if qualification is None else read_qualification(main_run, qualification)
    paths = c5.analysis_inputs(main_run, failed)
    reports = c5.report_inputs(main_run, failed)
    output = output_path(output, *paths.values(), *reports, *c5.datasets().values(),
                         *((main_run,) if qualification is not None else ()))
    digests = {name: shards.sha256(path / "manifest.json") for name, path in paths.items()}
    report_digests = evaluation_digests(reports)
    curves, training_rows = load_curves(paths, failed, smoke=smoke)
    tables, decision = summarize(curves, training_rows, smoke=smoke)
    if (any(shards.sha256(path / "manifest.json") != digests[name] for name, path in paths.items())
            or evaluation_digests(reports) != report_digests):
        raise ValueError("C5 inputs changed during analysis")
    manifest = {"status": "completed", "kind": "c5_analysis", "topology": c5.TOPOLOGY,
                "smoke": smoke, "diagnostic": smoke, "formal": not smoke, "pairing": "exact",
                "bootstrap_seed": BOOTSTRAP_SEED, "replicates": REPLICATES, "failed_gates": failed,
                "input_manifest_sha256": digests, "report_evaluations": report_digests, "recommendation": decision}
    return common.write_analysis(output, manifest, tables, report_lines(tables, decision, smoke=smoke))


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
