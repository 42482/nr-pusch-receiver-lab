#!/usr/bin/env python3
"""Verify and compare C4 receivers with whole-frame bootstrap draws."""

import argparse
from collections import defaultdict
import hashlib
import math
from pathlib import Path
import sys

import numpy as np

from fm_receiver.data import shards
from fm_receiver.data.coverage import testset_coverage
from fm_receiver.evaluation import compare
from fm_receiver.evaluation.paired import BATCH_SIZE, _digest_update, _observation_digest_update
from fm_receiver.paths import output_path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import c2_analysis_common as common, c3_common as c3, c4_common as c4  # noqa: E402
from scripts.analyze_c3 import _ci, _contrast, _curves, _estimates  # noqa: E402
from scripts.check_c4_fallback import check_fallback  # noqa: E402
from scripts.check_c4_independence import payload_seeds  # noqa: E402
from scripts.verify_c4_inputs import check_receiver  # noqa: E402

BOOTSTRAP_SEED = 20261210
REPLICATES = 2000
Q2_PAIRS = (("e0", "d0"), ("e1", "d1"), ("e1", "e0"), ("e1", "stats-kbest"), ("e1", "md-pdp"))
Q2_METRICS = (("tdl-a", "x10", None), ("tdl-c300", "x10", None),
              ("tdl-c300", "window_bler", (17.5, 20.)), ("double-tdl", "window_bler", (17.5, 20.)))


def read_eval(directory, data, columns, *, invariant=(), smoke=False, points=None, prefix_frames=c4.SMOKE_FRAMES):
    metadata, digest = data
    coverage = common.point_starts(metadata)
    points = tuple(coverage) if points is None else points
    run = compare.load_mu_evaluation(directory, invariant_receivers=invariant)
    common.validate_run(run, metadata, digest, {p: coverage[p] for p in points}, columns,
                        frames=prefix_frames if smoke else metadata["testset"]["frames_per_point"],
                        smoke=smoke, prefix=smoke, legacy_pusch=metadata["system_config"]["system"]["mcs_index"] == 9)
    if any(run.manifest["identity"].get(k) != value for k, value in run.layout.items()):
        raise ValueError(f"Evaluation layout identity differs: {directory}")
    return run


def input_prefixes(directory, metadata, points, *, frames=c4.SMOKE_FRAMES):
    """Calculate the evaluator's input and observation digests for the same frame prefix."""
    grouped = defaultdict(list)
    for entry in metadata["shards"]:
        grouped[entry["channel"], entry["snr_db"]].append(entry)
    results = {}
    for point in points:
        remaining = frames
        parts = []
        for entry in grouped[point]:
            obs, truth = shards.read_shard(directory, metadata, entry, with_labels=True)
            take = min(entry["frames"], remaining)
            parts.append(tuple(array[:take] for array in
                               (obs["frame_ids"], obs["y"], obs["no"], truth["tb_bits"])))
            remaining -= take
            if remaining == 0:
                break
        if remaining:
            raise ValueError("Frozen dataset is missing the diagnostic frame prefix")
        inp, obs_digest = hashlib.sha256(), hashlib.sha256()
        if metadata["testset"]["evaluation"]["digest"] == "shard":
            for _, y, _, tb in parts:
                _digest_update(inp, y, tb)
        arrays = [np.concatenate(values) for values in zip(*parts, strict=True)]
        for start in range(0, frames, BATCH_SIZE):
            ids, y, no, tb = (array[start:start + BATCH_SIZE] for array in arrays)
            if metadata["testset"]["evaluation"]["digest"] == "batch":
                _digest_update(inp, y, tb)
            _observation_digest_update(obs_digest, metadata["layout_id"], ids, y, no, tb)
        results[point] = inp.hexdigest(), obs_digest.hexdigest()
    return results


def verify_invariant(frozen, current, *, reference=c3.INVARIANT, arm=c3.INVARIANT, prefix_digests=None, points=None):
    for point in current.ids if points is None else points:
        ids = current.ids[point]
        n = len(ids)
        expected = (frozen.digests if prefix_digests is None else prefix_digests)[point]
        if not np.array_equal(frozen.ids[point][:n], ids) or current.digests[point] != expected:
            raise ValueError(f"Consistency receiver input digest or frame IDs differ at {point}")
        for field in ("tb_error", "crc_ok", "bit_errors"):
            if not np.array_equal(frozen.invariant_flags[point][f"{reference}/{field}"][:n],
                                  current.invariant_flags[point][f"{arm}/{field}"]):
                raise ValueError(f"Consistency receiver {field} differs at {point}")


def same_inputs(left, right):
    if left.digests != right.digests or any(not np.array_equal(left.ids[p], right.ids[p]) for p in left.ids):
        raise ValueError("Frozen evaluations disagree on frame IDs or input digests")


def verify_b1(run, column, weight, *, slot, source_layout, kind="b1", round_index=None, trajectory="b1t"):
    expected = {"kind": kind, "sha256": weight["sha256"]}
    if round_index is not None:
        expected |= {"iterations": 3, "iteration": round_index, "trajectory": trajectory, "perfect_csi": False}
    record = check_receiver(run.manifest, column, expected)
    if slot == 7:
        binding = {"source_layout_id": source_layout, "target_layout_id": run.layout["layout_id"],
                   "overrides": {"slot_number": {"source": 0, "target": 7}},
                   "source_checkpoint_sha256": weight["sha256"]}
        arm = trajectory if round_index is not None else column
        if (record.get("pilot_override") != binding
                or run.manifest["identity"]["checkpoint_provenance"][arm].get("pilot_override") != binding):
            raise ValueError(f"Slot 7 B1 override identity differs for {column}")
    elif record.get("pilot_override") is not None:
        raise ValueError(f"Unexpected slot override for {column}")


def verify_nrx(run, target, source, group, seed, arm, expected, directory, *, smoke):
    selection = arm.removeprefix("nrx-")
    evaluation = run.manifest
    record = check_receiver(evaluation, arm, {"kind": "nrx"})
    prediction_dir = directory.parent.parent / f"predict_slot7_{group}_{selection}_{seed}" / "output"
    predicted = shards.read_json(shards.verify_file(prediction_dir, "manifest.json", record["sha256"]))
    training = expected["training"]
    binding = {key: value for key, value in expected.items() if key != "training"}
    target_metadata = target[0]
    override = binding | training | {
        "source_layout_id": source[0]["layout_id"], "target_layout_id": target_metadata["layout_id"],
        "source_dataset_sha256": source[1], "target_dataset_sha256": target[1],
        "overrides": {"slot_number": {"source": 0, "target": 7}},
    }
    coverage = {"points": [list(p) for p in run.points], "frames_per_point": c4.SMOKE_FRAMES} if smoke else None
    if (predicted["status"] != "completed" or predicted["dataset_sha256"] != target[1]
            or predicted.get("coverage") != coverage or bool(predicted.get("diagnostic")) != smoke
            or (predicted.get("formal") is False) != smoke
            or any(predicted[k] != target_metadata[k] for k in shards.MU_LAYOUT_FIELDS)
            or predicted["pusch"] != shards.pusch_identity(target_metadata["layout"])
            or any(predicted[key] != value for key, value in training.items())
            or predicted["pilot_override"] != override):
        raise ValueError(f"Frozen and slot 7 NRX checkpoint or prediction coverage differs for {group}/{arm}/{seed}")
    check_receiver(evaluation, arm, {"pilot_override": override})
    return record["sha256"]


def check_independent_record(path, group, source, target, qualification):
    record = shards.read_json(path)
    if (record.get("status") != "completed" or record.get("kind") != "c4_independence_check"
            or record.get("group") != group or record.get("qualification_sha256") != qualification
            or record.get("source_dataset_sha256") != source[1] or record.get("target_dataset_sha256") != target[1]
            or record.get("overrides") != {"slot_number": {"source": 0, "target": 7}}
            or record.get("independent") is not True or record.get("overlapping_payload_seeds_low32") != []):
        raise ValueError("Independence record does not bind the evaluated C4 datasets")
    seeds = {}
    for sign, (metadata, _) in zip(("source", "target"), (source, target), strict=True):
        coverage, _ = testset_coverage(metadata)
        points = [p | {"last_frame_id": p["first_frame_id"] + p["frames"] - 1,
                       "payload_seeds_low32": payload_seeds(p["seed"], p["first_frame_id"], p["frames"])}
                  for p in coverage]
        if (record[sign] != {"layout_id": metadata["layout_id"], "seed_base": metadata["testset"]["seed_base"],
                             "frames": metadata["frames"], "points": points}
                or record[f"{sign}_layout_id"] != metadata["layout_id"]):
            raise ValueError("Independence record coordinates or payload seeds differ")
        seeds[sign] = {seed for p in points for seed in p["payload_seeds_low32"]}
    if not seeds["source"].isdisjoint(seeds["target"]):
        raise ValueError("Independent C4 payload seeds overlap")


def selected_arm(selected, run, name, key, points):
    ids = {point: run.ids[point][:n] for point, n in points.items()}
    if any(len(ids[p]) != n for p, n in points.items()):
        raise ValueError(f"Missing requested C4 evaluation frame prefix for {key}")
    selected[key] = run, name, ids


def read_group(group, artifacts, source, target, dataset_paths, *, smoke):
    source_dir, target_dir = dataset_paths
    mcs = c4.MCS[group]
    topology = "u1r4" if group == "u1r4" else "u2r4"
    points = {
        slot: dict.fromkeys(c4.evaluation_points(data[0], tdl_a=slot == 7 or group != "mcs22",
                                                group=group if smoke else None, slot=slot),
                            c4.SMOKE_FRAMES if smoke else data[0]["testset"]["frames_per_point"])
        for slot, data in ((0, source), (7, target))
    }
    diagnostic_digests = ({slot: input_prefixes(directory, data[0], points[slot])
                           for slot, directory, data in ((0, source_dir, source), (7, target_dir, target))}
                          if smoke else {})
    selected = {0: {}, 7: {}}
    training_rows, prediction_hashes = [], {}
    if group == "u2r4":
        old_classical = read_eval(c4.archive("c3_formal", "eval_pilot_base"), target, {"topology": topology},
                                  invariant=("b0",))
        check_receiver(old_classical.manifest, "b0", {"kind": "b0"})
        check_receiver(old_classical.manifest, "robust-lmmse", c3.ROBUST)
        for seed in c4.SEEDS:
            for arm in c4.CLASSICAL:
                selected_arm(selected[7], old_classical, arm, (seed, arm), points[7])
    for seed in c4.SEEDS:
        bound = c4.read_binding(artifacts[f"import_frozen_{group}_{seed}"], group, seed)
        weights = bound["weights"].copy()
        columns = {"topology": topology, "training_seed": seed}
        if group == "mcs22":
            columns["mcs_index"] = 22
        baseline = read_eval(c4.frozen_baseline(group, seed), source, columns, invariant=(c3.INVARIANT,))
        check_receiver(baseline.manifest, c3.INVARIANT, c3.REFERENCE)
        check_receiver(baseline.manifest, "robust-lmmse", c3.ROBUST)
        for arm, column in (("b0", c3.INVARIANT), ("robust-lmmse", "robust-lmmse"), ("nrx-last", "nrx")):
            if column == "nrx":
                check_receiver(baseline.manifest, column, {"kind": "nrx"})
            selected_arm(selected[0], baseline, column, (seed, arm), points[0])
        if group == "u1r4":
            verify_b1(baseline, "b1", weights["b1"], slot=0, source_layout=baseline.layout["layout_id"])
            selected_arm(selected[0], baseline, "b1", (seed, "b1"), points[0])
        else:
            path = c4.nrx_paths(group, seed, "nrx-best")["evaluation"]
            long = read_eval(path, source, columns | {"mcs_index": mcs, "checkpoint_selection": "best"})
            same_inputs(baseline, long)
            check_receiver(long.manifest, "nrx", {"kind": "nrx", "nrx_training": bound["nrx"]["nrx-best"]["training"]})
            selected_arm(selected[0], long, "nrx", (seed, "nrx-best"), points[0])
        if group == "u2r4":
            a = read_eval(c4.archive("c3_formal", f"eval_a_{seed}"), source, columns, invariant=(c3.INVARIANT,))
            verify_invariant(baseline, a)
            a7 = read_eval(c4.archive("c3_formal", f"eval_pilot_{seed}"), target, columns)
            same_inputs(old_classical, a7)
            for arm, reference, column in (("a0", baseline, "b1"), ("a2", a, "a2")):
                verify_b1(reference, column, weights[arm], slot=0, source_layout=baseline.layout["layout_id"])
                verify_b1(a7, arm, weights[arm], slot=7, source_layout=baseline.layout["layout_id"])
                selected_arm(selected[0], reference, column, (seed, arm), points[0])
                selected_arm(selected[7], a7, arm, (seed, arm), points[7])
        if group == "mcs22":
            d = read_eval(c4.archive("c3_formal", f"eval_d_{seed}"), source, columns, invariant=(c3.INVARIANT,))
            verify_invariant(baseline, d)
            for arm in c3.D_ARMS:
                reference, column = (baseline, "b1") if arm == "d0" else (d, arm)
                verify_b1(reference, column, weights[arm], slot=0, source_layout=baseline.layout["layout_id"])
                selected_arm(selected[0], reference, column, (seed, arm), points[0])
            for arm in ("stats-kbest", "md-pdp"):
                check_receiver(baseline.manifest, arm, bound["options"][arm])
                selected_arm(selected[0], baseline, arm, (seed, arm), points[0])
            for arm in c4.NEW_ARMS:
                check, weights[arm] = c4.read_new_training(artifacts[f"{arm}_check_{seed}"], arm, seed, smoke=smoke)
                if check["layout_id"] != baseline.layout["layout_id"]:
                    raise ValueError(f"C4 {arm} training layout differs")
                training_rows.append({"arm": arm, "seed": seed, "step": check["step"],
                                      "formal_training": check["formal_training"], "instability": check["instability"],
                                      "sha256": check["last_checkpoint_sha256"],
                                      "parameters": check["trainable_parameters"], "elapsed_seconds": check["elapsed_seconds"]})
        for slot in (0, 7) if group != "u1r4" else (7,):
            name = f"eval_slot{slot}_{group}_{seed}"
            data = source if slot == 0 else target
            invariant = (c3.INVARIANT,) if slot == 0 or group == "u2r4" else ()
            run = read_eval(artifacts[name], data, {"group": group, "slot": slot, "training_seed": seed},
                            invariant=invariant, smoke=smoke, points=tuple(points[slot]))
            if slot == 0 or group == "u2r4":
                check_receiver(run.manifest, c3.INVARIANT, c3.REFERENCE)
                verify_invariant(baseline if slot == 0 else old_classical, run,
                                 reference=c3.INVARIANT if slot == 0 else "b0",
                                 prefix_digests=diagnostic_digests.get(slot))
            expected_columns = set(invariant)
            if slot == 7 and group != "u2r4":
                check_receiver(run.manifest, "b0", {"kind": "b0"})
                check_receiver(run.manifest, "robust-lmmse", c3.ROBUST)
                expected_columns.update(c4.CLASSICAL)
                for arm in c4.CLASSICAL:
                    selected_arm(selected[7], run, arm, (seed, arm), points[7])
            if slot == 7:
                for arm in c4.NRX_ARMS[group]:
                    prediction_hashes[f"{group}/{arm}/{seed}"] = verify_nrx(
                        run, target, source, group, seed, arm, bound["nrx"][arm], artifacts[name], smoke=smoke)
                    selected_arm(selected[7], run, arm, (seed, arm), points[7])
                expected_columns.update(c4.NRX_ARMS[group])
            arms = c4.NEURAL_ARMS[group] if slot == 7 or group == "u2r4" else c4.NEW_ARMS
            for arm in arms:
                weight = weights[arm]
                if weight is None:
                    continue
                kind = "b1-turbo" if arm == "b1t" else "b1"
                for index, column in enumerate(c4.TURBO_ROUNDS if arm == "b1t" else (arm,), 1):
                    verify_b1(run, column, weight, slot=slot, source_layout=baseline.layout["layout_id"],
                              kind=kind, round_index=index if arm == "b1t" else None)
                    selected_arm(selected[slot], run, column, (seed, column), points[slot])
                    expected_columns.add(column)
            if set(run.names) != expected_columns:
                raise ValueError(f"Unexpected C4 receiver coverage in {name}")
    return {slot: _curves(arms) for slot, arms in selected.items()}, training_rows, prediction_hashes


def sample_group(curves, *, paired, rng, replicates):
    left, right = curves[0], curves[7]
    if not paired:
        return {slot: common.sample_counts(curve.ids, curve.errors, replicates=replicates, rng=rng)
                for slot, curve in curves.items()}
    if any(point not in left.ids or not np.array_equal(ids, left.ids[point]) for point, ids in right.ids.items()):
        raise ValueError("Paired C4 bootstrap requires matching ordered frame IDs")
    errors = {point: np.concatenate((values, right.errors[point])) if point in right.ids else values
              for point, values in left.errors.items()}
    counts = common.sample_counts(left.ids, errors, replicates=replicates, rng=rng)
    cut = len(left.keys)
    return {0: {p: values[:, :cut] for p, values in counts.items()},
            7: {p: counts[p][:, cut:] for p in right.ids}}


def classify(x10, *, tolerance, window=None):
    """Apply the C4 priority rule to the two seed-specific estimates and intervals."""
    if (window is not None and set(window) == set(c4.SEEDS)
            and all(row.get("delta") is not None and row["delta"] > 0.5 for row in window.values())):
        return "strong degradation", ""
    if set(x10) != set(c4.SEEDS) or any(row.get("ci_lo") is None or row.get("ci_hi") is None for row in x10.values()):
        return "inconclusive", "missing seed or estimate"
    rows = list(x10.values())
    if all(row["estimate_kind"] == "exact" and -tolerance <= row["ci_lo"] <= row["ci_hi"] <= tolerance
           for row in rows):
        return "observationally equivalent", ""
    direction = [1 if row["ci_lo"] > 0 else -1 if row["ci_hi"] < 0 else 0 for row in rows]
    if direction == [1, 1]:
        return "degradation", ""
    if direction == [-1, -1]:
        return "improvement", ""
    if set(direction) == {-1, 1}:
        return "seed disagreement", ""
    if any(row["ci_lo"] == -math.inf and row["ci_hi"] == math.inf for row in rows):
        return "inconclusive", "unbounded censored difference"
    return "inconclusive", "interval crosses or touches zero outside the equivalence rule"


def recommendation(slot_class, total_loss):
    return (slot_class == "observationally equivalent" and set(total_loss) == set(c4.SEEDS)
            and all(row.get("ci_hi") is not None and row["ci_hi"] <= 0.25 for row in total_loss.values()))


def summarize(curves, modes, *, smoke, replicates=REPLICATES):
    tables = defaultdict(list)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    comparisons = {}
    for group in c4.GROUPS:
        paired = modes[group] != "independent"
        draws = sample_group(curves[group], paired=paired, rng=rng, replicates=replicates)
        estimates = {}

        def get(seed, slot, metric):
            key = seed, slot, metric
            if key not in estimates:
                channel, kind, window = metric
                run = curves[group][slot]
                if not any(p[0] == channel and (window is None or window[0] <= p[1] <= window[1]) for p in run.ids):
                    estimates[key] = {}, 0
                else:
                    estimates[key] = _estimates(run, draws[slot], seed, None, channel, kind, window)
            return estimates[key]

        def context(seed, metric, n):
            channel, kind, window = metric
            return {"group": group, "seed": seed, "channel": channel, "metric": kind, "snr_points": n,
                    "window_lo": window[0] if window else None, "window_hi": window[1] if window else None}

        def difference(seed, metric, effect, a, b, left, right):
            lhs, left_n = get(seed, left, metric)
            rhs, right_n = get(seed, right, metric)
            label_a, label_b = f"{a}@{left}", f"{b}@{right}"
            row = _contrast(context(seed, metric, min(left_n, right_n)), effect, label_a, label_b,
                            ((1, lhs.get(a)), (-1, rhs.get(b))), paired=paired or left == right)
            tables["differences"].append(row)
            comparisons.setdefault((group, effect, a, b, metric), {})[seed] = row

        window = (12., 16.) if group == "mcs22" else (0., 4.)
        q1 = (("tdl-a", "x10", None), ("tdl-a", "window_bler", window))
        for seed in c4.SEEDS:
            for slot in (0, 7):
                definitions = tuple(dict.fromkeys(q1 + (Q2_METRICS if group == "mcs22" and slot == 0 else ())))
                for metric in definitions:
                    values, n = get(seed, slot, metric)
                    arms = (c4.Q1_ARMS[group] + ("stats-kbest", "md-pdp")
                            if group == "mcs22" and slot == 0 else c4.Q1_ARMS[group])
                    for arm in arms:
                        row = context(seed, metric, n) | {"slot": slot, "receiver": arm}
                        if arm in values:
                            value, kind, bounds, samples = values[arm]
                            row |= {"value": value, "kind": kind, "lo": float(bounds[0]), "hi": float(bounds[1])} | _ci(samples)
                        else:
                            row |= {"value": None, "kind": "unavailable"}
                        tables[metric[1]].append(row)
            for arm in c4.Q1_ARMS[group]:
                for metric in q1:
                    difference(seed, metric, "slot change", arm, arm, 7, 0)
            if group == "mcs22":
                for a, b in Q2_PAIRS:
                    for metric in Q2_METRICS:
                        difference(seed, metric, "64QAM raw-LS", a, b, 0, 0)
                difference(seed, Q2_METRICS[0], "cross-slot loss budget", "e1", "d1", 7, 0)

    recommend = None
    if not smoke:
        classifications = {}
        for group, effect, a, b, metric in comparisons:
            if metric != ("tdl-a", "x10", None) or effect == "cross-slot loss budget":
                continue
            rows = comparisons[group, effect, a, b, metric]
            window = (12., 16.) if group == "mcs22" else (0., 4.)
            windows = (comparisons[group, effect, a, b, ("tdl-a", "window_bler", window)]
                       if effect == "slot change" else None)
            label, reason = classify(rows, tolerance=0.25 if group == "mcs22" else 0.1, window=windows)
            classifications[group, effect, a, b] = label
            tables["classifications"].append({"group": group, "effect": effect, "a": a, "b": b,
                                               "classification": label, "reason": reason})
        total_loss = comparisons["mcs22", "cross-slot loss budget", "e1", "d1", Q2_METRICS[0]]
        recommend = recommendation(classifications["mcs22", "slot change", "e1", "e1"], total_loss)
    return tables, recommend


def qualify_fallback(main, selected, qualification, artifacts):
    pairs = {g: (f"check_pairing_{g}", c4.source_dataset(g),
                 main / "jobs" / f"testset_slot7_{g}" / "output") for g in c4.NEW_GROUPS}
    record = shards.read_json(qualification)
    if check_fallback(main, pairs, selected) != record:
        raise ValueError("Main run pairing records changed after fallback qualification")
    for name, directory in artifacts.items():
        selected_output = any(name == f"testset_slot7_{g}" or name == f"check_independence_{g}"
                              or name.startswith(f"eval_slot7_{g}_") for g in selected)
        is_original = directory.resolve() == main.resolve() / "jobs" / name / "output"
        if selected_output == is_original:
            raise ValueError(f"Wrong main or fallback output for {name}")
    return shards.sha256(qualification)


def report_lines(tables, modes, recommendation_result, *, smoke):
    lines = ["# C4 pilot dependence and 64QAM raw-LS", "",
             f"This analysis uses {'diagnostic prefixes' if smoke else 'formal testsets'}.",
             f"The frame bootstrap uses {REPLICATES:,} replicates (seed {BOOTSTRAP_SEED}). "
             "Intervals reflect test-frame uncertainty. Training seeds are reported individually.", "",
             "| Group | Across-slot sampling |", "| --- | --- |"]
    lines += [f"| {group} | {mode} |" for group, mode in modes.items()]
    lines += ["", "## Tables", "",
              "- [x10](x10.csv) is the sustained 10% BLER crossing in dB. Censored crossings retain their bound.",
              "- [Window BLER](window_bler.csv) weights the SNR points equally and pools TBs across UEs.",
              "- [Differences](differences.csv) uses A minus B. Censored differences retain bounds and have no point estimate.",
              "- [Training](training.csv) records the endpoints and any missing E-series weights.",
              "", "The primary B1-turbo comparison uses round 3. All three rounds are included."]
    if smoke:
        lines += ["", "This diagnostic report contains prefix estimates only."]
    else:
        lines += ["", "## Classifications", "", "| Group | Comparison | Classification | Reason |",
                  "| --- | --- | --- | --- |"]
        lines.extend(f"| {row['group']} | {row['effect']} ({row['a']} vs. {row['b']}) | "
                     f"{row['classification']} | {row['reason']} |" for row in tables["classifications"])
        lines += ["", "## E1 deployment criterion", "",
                  ("Both deployment criteria passed." if recommendation_result else "E1 recommendation withheld."),
                  "The limit is +0.25 dB on the upper interval endpoint of E1 at slot 7 minus D1 at slot 0 "
                  "for each seed. E1 must also be observationally equivalent across slots.",
                  "The conclusion applies to the tested MCS 22, two-UE, four-antenna TDL-A configuration."]
    return lines


def analyze(artifacts, output, *, smoke, selected=(), main_run=None, qualification=None):
    if (bool(selected) != bool(main_run) or bool(selected) != bool(qualification)
            or (selected and smoke) or len(set(selected)) != len(selected)):
        raise ValueError("Independent C4 analysis requires a formal fallback qualification")
    output = output_path(output, *artifacts.values(), *(c4.source_dataset(g) for g in c4.GROUPS),
                         c4.archive("c3_formal", "testset_pilot"))
    input_hashes = {name: shards.sha256(path / "manifest.json") for name, path in artifacts.items()}
    qualified = qualify_fallback(main_run, selected, qualification, artifacts) if selected else None
    modes, curves, digests, training_rows, predictions = {}, {}, {}, [], {}
    for group in c4.GROUPS:
        source_dir = c4.source_dataset(group)
        target_dir = c4.archive("c3_formal", "testset_pilot") if group == "u2r4" else artifacts[f"testset_slot7_{group}"]
        source = c4.read_dataset(source_dir, c4.SOURCE_CONFIG[group])
        target_name = c4.TARGET_CONFIG[group]
        if group in selected:
            target_name = target_name.removesuffix("_test") + "_indep_test"
        diagnostic = smoke and group != "u2r4"
        target = c4.read_dataset(target_dir, target_name, diagnostic=diagnostic,
                                 points=c4.smoke_points(group, 7) if diagnostic else None)
        digests[group] = {"slot0": source[1], "slot7": target[1]}
        if group in selected:
            check_independent_record(artifacts[f"check_independence_{group}"] / "manifest.json",
                                     group, source, target, qualified)
            modes[group] = "independent"
        else:
            pair = (c4.archive("c3_formal", "check_pilot_pairing") if group == "u2r4"
                    else artifacts[f"check_pairing_{group}"])
            modes[group] = c4.verify_pairing(shards.read_json(pair / "manifest.json"), source, target,
                                             legacy=group == "u2r4", smoke=diagnostic)
        curves[group], trained, predicted = read_group(group, artifacts, source, target, (source_dir, target_dir), smoke=smoke)
        training_rows.extend(trained)
        predictions.update(predicted)
    tables, recommend = summarize(curves, modes, smoke=smoke)
    tables["training"] = training_rows
    if any(shards.sha256(path / "manifest.json") != input_hashes[name] for name, path in artifacts.items()):
        raise ValueError("C4 evaluation or input manifests changed during analysis")
    manifest = {"status": "completed", "kind": "c4_analysis", "topology": "u2r4", "smoke": smoke,
                "diagnostic": smoke, "formal": not smoke, "dataset_sha256": digests,
                "input_manifest_sha256": input_hashes, "prediction_manifest_sha256": predictions,
                "qualification_sha256": qualified, "pairing": modes, "bootstrap_seed": BOOTSTRAP_SEED,
                "replicates": REPLICATES, "recommend_e1": recommend}
    return common.write_analysis(output, manifest, tables, report_lines(tables, modes, recommend, smoke=smoke))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", action="append", required=True, metavar="NAME=OUTPUT")
    parser.add_argument("--main-run", type=Path)
    parser.add_argument("--qualification", type=Path)
    parser.add_argument("--independent", action="append", choices=c4.NEW_GROUPS, default=[])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        analyze(c3.parse_paths(args.artifact), args.output, smoke=args.smoke, selected=args.independent,
                main_run=args.main_run, qualification=args.qualification)
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
