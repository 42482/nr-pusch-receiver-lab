#!/usr/bin/env python3
"""Analyze the C3 input, pilot and capacity experiments using whole-frame bootstrap draws."""

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from statistics import median
import sys

import numpy as np

from fm_receiver.config import load_testset
from fm_receiver.config.loader import link_from_dataset
from fm_receiver.data import shards
from fm_receiver.evaluation import compare
from fm_receiver.evaluation.metrics import ue_labels
from fm_receiver.paths import output_path
from fm_receiver.runtime import prepare_cache

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import c2_analysis_common as common, c3_common as c3, check_c3_pairing  # noqa: E402

BOOTSTRAP_SEED = 20261208
REPLICATES = 2000
FROZEN_D = ("md-pdp", "stats-kbest", "genie-kbest")
CLASSICAL_PILOT = ("b0", "robust-lmmse")
A_PAIRS = tuple(zip(c3.A_ARMS[1:], c3.A_ARMS[:-1], strict=True))
D_PAIRS = (("d1", "d0"), ("d2", "d0"), ("d3", "d1"), ("d3", "d0"), ("d4", "d0"),
           *((arm, ref) for arm in c3.D_ARMS for ref in ("stats-kbest", "md-pdp")))
DATASETS = {"a": "b_u2r4_test", "d": "mcs22_u2r4_test", "pilot": "c3_pilot_u2r4_test"}


@dataclass
class Curves:
    ids: dict
    keys: list
    errors: dict

    def arms(self, seed):
        return [arm for row_seed, arm in self.keys if seed == row_seed]


def _dataset(directory, group, *, smoke):
    manifest = shards.read_manifest(directory)
    test, link, _ = load_testset(ROOT / "configs/testsets" / f"{DATASETS[group]}.toml")
    settings = json.loads(json.dumps(asdict(test)))
    configured = link_from_dataset(manifest["system_config"])
    diagnostic = smoke and group == "pilot"
    frames = 4 if diagnostic else test.frames_per_point
    grid = {(channel, snr): (test.seed_base + ci * test.channel_seed_stride + si,
                             (ci * len(test.snr_db) + si) * test.frames_per_point)
            for ci, channel in enumerate(test.channels) for si, snr in enumerate(test.snr_db)}
    if diagnostic:
        grid = {key: value for key, value in grid.items() if key[1] in c3.SMOKE_POINTS[group].get(key[0], ())}
    expected = [{"channel": channel, "snr_db": snr, "seed": seed, "first_frame_id": start}
                for (channel, snr), (seed, start) in grid.items()]
    sizes = defaultdict(int)
    for shard in manifest["shards"]:
        sizes[shard["channel"], shard["snr_db"]] += shard["frames"]
    if (manifest["testset"] != settings or configured.system != link.system or configured.dmrs != link.dmrs
            or configured.tdl != link.tdl or configured.baseline != link.baseline
            or bool(manifest.get("diagnostic")) != diagnostic or manifest["points"] != expected
            or dict(sizes) != dict.fromkeys(grid, frames)):
        raise ValueError(f"C3 {group} dataset differs from its configured layout or coordinates")
    return manifest, shards.sha256(directory / "manifest.json")


def _evaluation(path, metadata, digest, group, *, prefix=False, invariant=False):
    run = compare.load_mu_evaluation(path, invariant_receivers=(c3.INVARIANT,) if invariant else ())
    points = common.point_starts(metadata)
    if prefix:
        points = {point: start for point, start in points.items() if point[1] in c3.SMOKE_POINTS[group][point[0]]}
    frames = 4 if prefix else metadata["testset"]["frames_per_point"]
    manifest = run.manifest
    identity = manifest["identity"]
    pusch = shards.pusch_identity(metadata["layout"])
    if (run.layout != {key: metadata[key] for key in shards.MU_LAYOUT_FIELDS}
            or manifest["dataset_sha256"] != digest or manifest["tb_size"] != pusch["tb_size"]
            or any(record.get("pusch", pusch if group != "d" else None) != pusch for record in (manifest, identity))
            or manifest["evaluation"] != metadata["testset"]["evaluation"]
            or identity.get("evaluation") != manifest["evaluation"] or manifest["evaluation"]["stop"] != "fixed"
            or identity.get("batch_size") != 16 or identity.get("per_frame") is not True
            or identity.get("frames_per_point") != (4 if prefix else None)
            or bool(manifest.get("diagnostic")) != prefix
            or list(run.points.items()) != list(dict.fromkeys(points, frames).items())):
        raise ValueError(f"C3 {group} evaluation dataset or fixed point coverage differs")
    if any(not np.array_equal(run.ids[point], np.arange(start, start + frames)) for point, start in points.items()):
        raise ValueError(f"C3 {group} evaluation frame IDs or order differ")
    if invariant:
        common.receiver_identity(run, c3.INVARIANT, c3.REFERENCE)
    return run


def verify_invariant(frozen, current, *, prefix=False):
    for point, ids in current.ids.items():
        if (point not in frozen.ids or not np.array_equal(frozen.ids[point][:len(ids)], ids)
                or (not prefix and frozen.digests[point] != current.digests[point])):
            raise ValueError(f"Frozen and C3 evaluation frames or input digests differ at {point}")
        for field, flags in current.invariant_flags[point].items():
            if not np.array_equal(frozen.invariant_flags[point][field][:len(ids)], flags):
                raise ValueError(f"Consistency receiver {field} differs at {point}")


def _curves(selected):
    # Each entry carries the evaluated prefix or an aligned prefix of a frozen run.
    ids = next(iter(selected.values()))[2]
    for _, _, other in selected.values():
        if other.keys() != ids.keys() or any(not np.array_equal(other[p], ids[p]) for p in ids):
            raise ValueError("Evaluation groups have different frame IDs or coverage")
    indexed = [(run, run.names.index(name)) for run, name, _ in selected.values()]
    return Curves(ids, list(selected), {point: np.stack([run.errors[point][i, :len(frames)] for run, i in indexed])
                                       for point, frames in ids.items()})


def _load_curves(datasets, evaluations, frozen, training, *, smoke):
    data = {key: _dataset(path, key, smoke=smoke) for key, path in datasets.items()}
    selected = {key: {} for key in data}
    for group in ("a", "d"):
        for seed in c3.SEEDS:
            reference = _evaluation(frozen[group, seed], *data[group], group, invariant=True)
            run = _evaluation(evaluations[group, seed], *data[group], group, prefix=smoke, invariant=True)
            verify_invariant(reference, run, prefix=smoke)
            base = f"{group}0"
            common.receiver_identity(reference, "b1", {"kind": "b1", "sha256": training[base, seed]["last_checkpoint_sha256"]})
            selected[group][seed, base] = reference, "b1", run.ids
            if group == "a":
                common.receiver_identity(reference, "robust-lmmse", c3.ROBUST)
                selected[group][seed, "b0"] = reference, c3.INVARIANT, run.ids
                selected[group][seed, "robust-lmmse"] = reference, "robust-lmmse", run.ids
                arms = c3.A_ARMS[1:]
            else:
                for arm in FROZEN_D:
                    selected[group][seed, arm] = reference, arm, run.ids
                common.receiver_identity(reference, "md-pdp", {"kind": "md", "variant": "pdp", "det": "lmmse"})
                for arm, ce in (("stats-kbest", "lmmse-stats"), ("genie-kbest", "genie")):
                    common.receiver_identity(reference, arm, {"kind": "classical", "ce": ce, "det": "kbest", "k": 256})
                arms = c3.D_ARMS[1:]
            available = [arm for arm in arms if training[arm, seed]["last_checkpoint_sha256"] is not None]
            if set(run.names) != {c3.INVARIANT, *available}:
                raise ValueError(f"Unexpected C3 {group} receiver coverage for seed {seed}")
            for arm in available:
                common.receiver_identity(run, arm, {"kind": "b1", "sha256": training[arm, seed]["last_checkpoint_sha256"]})
                selected[group][seed, arm] = run, arm, run.ids
    base = _evaluation(evaluations["pilot", None], *data["pilot"], "pilot", prefix=smoke)
    if set(base.names) != set(CLASSICAL_PILOT):
        raise ValueError("Missing classical pilot receivers")
    common.receiver_identity(base, "b0", {"kind": "b0"})
    common.receiver_identity(base, "robust-lmmse", c3.ROBUST)
    for seed in c3.SEEDS:
        run = _evaluation(evaluations["pilot", seed], *data["pilot"], "pilot", prefix=smoke)
        if set(run.names) != set(c3.A_ARMS) or run.digests != base.digests:
            raise ValueError("Pilot evaluation arms or paired input digests differ")
        for arm in CLASSICAL_PILOT:
            selected["pilot"][seed, arm] = base, arm, base.ids
        for arm in c3.A_ARMS:
            check = training[arm, seed]
            record = common.receiver_identity(run, arm, {"kind": "b1", "sha256": check["last_checkpoint_sha256"]})
            override = {"source_layout_id": check["layout_id"], "target_layout_id": run.layout["layout_id"],
                        "source_checkpoint_sha256": check["last_checkpoint_sha256"],
                        "overrides": {"slot_number": {"source": 0, "target": 7}}}
            if (record.get("pilot_override") != override
                    or run.manifest["identity"]["checkpoint_provenance"][arm].get("pilot_override") != override):
                raise ValueError("Pilot evaluation is missing the verified slot override")
            selected["pilot"][seed, arm] = run, arm, run.ids
    return {group: _curves(curves) for group, curves in selected.items()}, data


def _pairing_mode(pairing, data, curves, *, smoke):
    source, target = data["a"], data["pilot"]
    mode = pairing.get("pairing")
    if (pairing.get("status") != "completed" or pairing.get("kind") != "c3_pairing_check"
            or pairing.get("smoke") is not smoke or mode not in ("exact", "numerically_equivalent", "failed")
            or pairing.get("source_dataset_sha256") != source[1] or pairing.get("target_dataset_sha256") != target[1]):
        raise ValueError("Pairing verdict differs from the evaluated datasets")
    if mode != "failed":
        ids = curves["pilot"].ids
        frames = {point: len(values) for point, values in ids.items()}
        expected = [point | {"frames": frames[point["channel"], point["snr_db"]]} for point in target[0]["points"]]
        if (pairing.get("points") != expected or pairing.get("checked_frames") != sum(frames.values())
                or pairing.get("pilot_support_equal") is not True or pairing.get("pilot_values_differ") is not True
                or any(not np.array_equal(values, curves["a"].ids[point]) for point, values in ids.items())):
            raise ValueError("Pairing verdict does not cover the evaluated frames")
        differences = pairing.get("differences", {})
        if (pairing.get("relative_tolerance") != check_c3_pairing.TOLERANCE
                or differences.keys() != set(check_c3_pairing.NUMERIC)
                or any(not (0 <= value["max_rel"] <= check_c3_pairing.TOLERANCE and
                            0 <= value["max_abs"] < math.inf) for value in differences.values())
                or (mode == "exact") != all(value["max_abs"] == 0 for value in differences.values())):
            raise ValueError("Pairing verdict disagrees with its measured differences")
    return mode


def _samples(curves, paired, replicates):
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    a, pilot, d = (curves[name] for name in ("a", "pilot", "d"))
    if paired:
        if any(point not in a.ids or not np.array_equal(a.ids[point], ids) for point, ids in pilot.ids.items()):
            raise ValueError("Across-slot bootstrap requires matching frame IDs")
        arrays = {point: np.concatenate((errors, pilot.errors[point])) if point in pilot.ids else errors
                  for point, errors in a.errors.items()}
        counts = common.sample_counts(a.ids, arrays, replicates=replicates, rng=rng)
        cut = len(a.keys)
        a_samples = {point: values[:, :cut] for point, values in counts.items()}
        pilot_samples = {point: counts[point][:, cut:] for point in pilot.ids}
    else:
        a_samples = common.sample_counts(a.ids, a.errors, replicates=replicates, rng=rng)
        pilot_samples = common.sample_counts(pilot.ids, pilot.errors, replicates=replicates, rng=rng)
    return {"a": a_samples, "pilot": pilot_samples,
            "d": common.sample_counts(d.ids, d.errors, replicates=replicates, rng=rng)}


def _estimates(curve, draws, seed, ue, channel, metric, window):
    points = sorted(point for point in curve.ids if point[0] == channel and
                    (not window or window[0] <= point[1] <= window[1]))
    indices = [i for i, key in enumerate(curve.keys) if key[0] == seed]
    counts, samples, totals = common.point_counts(points, curve.ids, curve.errors, draws, indices, ue)
    if metric == "x10":
        snr = [snr for _, snr in points]
        values, kinds = compare.x10(snr, counts, totals)
        bounds = compare.x10_bounds(values, kinds)
        sampled = compare.x10_bounds(*compare.x10(snr, samples, totals))
    else:
        values, samples = (counts / totals).mean(axis=-1), (samples / totals).mean(axis=-1)
        kinds = ["exact"] * len(indices)
        bounds = np.stack((values, values), axis=-1)
        sampled = np.stack((samples, samples), axis=-1)
    estimates = {curve.keys[idx][1]: (float(value), str(kind), bound, boot)
                 for idx, value, kind, bound, boot in zip(indices, values, kinds, bounds, sampled.swapaxes(0, 1), strict=True)}
    return estimates, len(points)


def _ci(samples):
    return {"ci_lo": compare.percentile_bound(samples[:, 0], 2.5, "lower"),
            "ci_hi": compare.percentile_bound(samples[:, 1], 97.5, "higher")}


def _contrast(context, effect, a, b, terms, *, paired):
    if any(value is None for _, value in terms):
        return context | {"effect": effect, "a": a, "b": b, "paired": paired, "delta": None,
                          "estimate_kind": "unavailable"}
    lo = hi = 0.
    draws = np.zeros_like(terms[0][1][3])
    for sign, (_, _, bounds, boot) in terms:
        lo += sign * bounds[0 if sign > 0 else 1]
        hi += sign * bounds[1 if sign > 0 else 0]
        draws += sign * (boot if sign > 0 else boot[:, ::-1])
    exact = all(term[1] == "exact" for _, term in terms)
    return context | {"effect": effect, "a": a, "b": b, "paired": paired,
                      "delta": float(lo) if exact else None, "delta_lo": float(lo), "delta_hi": float(hi),
                      "estimate_kind": "exact" if exact else "censored", **_ci(draws)}


def summarize(curves, labels, pairing, *, replicates=REPLICATES):
    paired = pairing != "failed"
    samples = _samples(curves, paired, replicates)
    definitions = {"a": (("tdl-a", "x10", None), ("tdl-c300", "x10", None),
                         ("double-tdl", "window_bler", (6., 10.))),
                   "pilot": (("tdl-a", "x10", None), ("tdl-a", "window_bler", (0., 4.))),
                   "d": (("tdl-a", "x10", None), ("tdl-c300", "x10", None),
                         ("tdl-c300", "window_bler", (17.5, 20.)), ("double-tdl", "window_bler", (17.5, 20.)))}
    tables = defaultdict(list)
    for group, metrics in definitions.items():
        for channel, metric, window in metrics:
            for seed in c3.SEEDS:
                for label in labels:
                    ue = label["ue"]
                    estimates, points = _estimates(curves[group], samples[group], seed, ue, channel, metric, window)
                    context = label | dict(group=group, seed=seed, channel=channel, metric=metric, snr_points=points,
                                           window_lo=window[0] if window else None, window_hi=window[1] if window else None)
                    arms = (c3.A_ARMS if group == "a" else c3.A_ARMS + CLASSICAL_PILOT if group == "pilot"
                            else c3.D_ARMS + FROZEN_D)
                    for arm in arms:
                        if arm not in estimates:
                            tables[metric].append(context | {"receiver": arm, "value": None, "kind": "unavailable"})
                            continue
                        value, kind, bounds, draws = estimates[arm]
                        tables[metric].append(context | {"receiver": arm, "value": value, "kind": kind,
                                                         "lo": float(bounds[0]), "hi": float(bounds[1]), **_ci(draws)})
                    if group == "pilot":
                        source, _ = _estimates(curves["a"], samples["a"], seed, ue, channel, metric, window)
                        for arm in arms:
                            tables["differences"].append(_contrast(context, "slot change", f"{arm}@7", f"{arm}@0",
                                [(1, estimates[arm]), (-1, source[arm])], paired=paired))
                        tables["differences"].append(_contrast(context, "pilot dependence", "(a4 − a3)@7", "(a4 − a3)@0",
                            [(1, estimates["a4"]), (-1, estimates["a3"]), (-1, source["a4"]), (1, source["a3"])],
                            paired=paired))
                        continue
                    for a, b in (A_PAIRS if group == "a" else D_PAIRS):
                        tables["differences"].append(_contrast(context, "arm comparison", a, b,
                            [(1, estimates.get(a)), (-1, estimates.get(b))], paired=True))
    return tables


def stability(rows, instability):
    best = math.inf
    consecutive = 0
    for row in rows:
        bce = row["mapper_bce"]
        if not math.isfinite(bce):
            return "nonfinite_loss_or_gradient", row["step"]
        consecutive = consecutive + 1 if bce > 1.2 * best else 0
        if consecutive == 5:
            return "five_validations_above_prior_best_by_20pct", row["step"]
        best = min(best, bce)
    return instability, None


def _training_tables(paths, training, *, history_metrics=()):
    summaries, history = [], []
    for (arm, seed), record in training.items():
        name = record["history_path"]
        rows = [] if name is None else [json.loads(line) for line in
                shards.verify_file(paths[arm, seed], name, record["files"][name]).read_text().splitlines()]
        steps = [row["step"] for row in rows]
        expected = list(range(record["signature"]["stage_config"]["eval_interval"], record["step"] + 1,
                              record["signature"]["stage_config"]["eval_interval"]))
        if record["instability"]:
            if expected and expected[-1] == record["step"]:
                expected.pop()
        elif record["step"] not in expected:
            expected.append(record["step"])
        if steps != expected:
            raise ValueError(f"Validation history does not match the schedule for {arm}, seed {seed}")
        for row in rows:
            history.append({"arm": arm, "seed": seed, "step": row["step"], "mapper_bce": row["mapper_bce"],
                            "elapsed_seconds": row["elapsed_seconds"],
                            **{name: row[name] for name in history_metrics}})
        by_step = {row["step"]: row["mapper_bce"] for row in rows}
        finite = [(row["mapper_bce"], row["step"]) for row in rows if math.isfinite(row["mapper_bce"])]
        best, best_step = min(finite) if finite else (None, None)
        reason, at_step = stability(rows, record["instability"])
        elapsed = record["elapsed_seconds"]
        extended_from = record.get("training_extension", {}).get("source_elapsed_seconds", 0.)
        marks = (10000, 20000, 30000, 40000, 60000, 80000) if arm == "d4" else (10000, 20000, 30000, 40000)
        summaries.append({"arm": arm, "seed": seed, "step": record["step"], "unstable": reason is not None,
                          "instability": reason, "instability_step": at_step or (record["step"] if reason else None),
                          "nonfinite_loss_or_gradient": record["instability"] is not None,
                          "best_bce": best, "best_step": best_step, "parameters": record["trainable_parameters"],
                          "elapsed_seconds": elapsed, "job_elapsed_seconds": elapsed - extended_from,
                          **{f"bce_{step // 1000}k": by_step.get(step) for step in marks}})
    return summaries, history


def _latency_tables(path, training, *, smoke):
    manifest = shards.read_json(path / "manifest.json")
    if (manifest.get("status") != "completed" or manifest.get("kind") != "c3_latency"
            or manifest.get("smoke") is not smoke or set(manifest["arms"]) != set(c3.A_ARMS + c3.D_ARMS)):
        raise ValueError("Unexpected C3 latency manifest")
    devices, rows = set(), []
    warmup, batches = (1, 2) if smoke else (20, 50)
    for arm, record in manifest["arms"].items():
        if record.get("status") == "unavailable":
            if any(training[arm, seed]["last_checkpoint_sha256"] is not None for seed in c3.SEEDS):
                raise ValueError(f"Missing C3 timing for available arm {arm}")
            rows.append({"arm": arm, "status": "unavailable"})
            continue
        seed = record["training_seed"]
        check = training[arm, seed]
        devices.add((record["device"], record["gpu_model"]))
        if (record.get("status"), record.get("checkpoint_sha256"), record.get("layout_id"), record.get("precision"),
                record.get("timer"), record.get("batch_size"), record.get("warmup_batches"),
                record.get("timed_batches"), record.get("tf32")) != (
                "completed", check["last_checkpoint_sha256"], check["layout_id"], "fp32", "cuda_events",
                16, warmup, batches, False):
            raise ValueError(f"Timing protocol or checked checkpoint differs for {arm}")
        row = {"arm": arm, "status": "completed", "seed": seed, "gpu_model": record["gpu_model"],
               "batch_size": 16, "precision": "fp32", "warmup_batches": warmup, "timed_batches": batches}
        for boundary in ("network", "frontend"):
            samples = record[boundary]["samples_ms"]
            if (len(samples) != batches or any(not math.isfinite(value) or value <= 0 for value in samples)
                    or record[boundary]["median_ms"] != median(samples)):
                raise ValueError(f"Invalid timing samples for {arm}")
            row[f"{boundary}_ms"] = record[boundary]["median_ms"]
        rows.append(row)
    if len(devices) != 1 or next(iter(devices))[0] != manifest["device"]:
        raise ValueError("C3 latency must use one device")
    return rows


def _display(value):
    return "NA" if value is None else f"{value:.5g}"


def _readme(tables, pairing, *, smoke):
    lines = ["# C3 B1 input and capacity ablations", ""]
    if smoke:
        lines += ["Diagnostic coverage uses four frames at selected points and one training update per new arm.", ""]
    lines += ["Overall BLER pools transport blocks across UEs. Window BLER weights every measured SNR point equally.",
              "Each seed is reported separately. Intervals use 2,000 whole-frame resamples within each scenario and SNR. "
              "Arms and seeds share draws on the same frames. Scenarios are sampled independently.",
              "The x10 crossing uses the sustained 10% threshold. The symbols ≤ and > mark left and right censoring. "
              "Differences involving censored crossings are not estimable.", "",
              f"Across-slot pairing verdict is **{pairing['pairing']}**. " +
              ("Each slot is resampled independently." if pairing["pairing"] == "failed"
               else "Across-slot contrasts share resampled frame positions."), "",
              "A0–A4 measure input representation. The original slot permits learning the fixed pilot sequence "
              "through position. Input widths change the first convolution by less than 2% of B1's total parameters. "
              "The pilot result applies to slot 7.",
              "Capacity comparisons use the original B1 optimizer recipe. Conclusions apply to the measured "
              "architectures and budgets.", "",
              "## Overall metrics", "", "| Seed | Group | Scene | Metric | Arm | Estimate | 95% CI |",
              "| --- | --- | --- | --- | --- | ---: | --- |"]
    for row in (*tables["x10"], *tables["window_bler"]):
        if row["ue"] is not None:
            continue
        marker = {"le": "≤ ", "gt": "> "}.get(row["kind"], "")
        arm = row["receiver"] + (" (unstable)" if row["unstable"] else "")
        lines.append(f"| {row['seed']} | {row['group']} | {row['channel']} | {row['metric']} | {arm} | "
                     f"{marker}{_display(row['value'])} | {common.show_interval(row.get('ci_lo'), row.get('ci_hi'))} |")
    lines += ["", "## Prespecified contrasts", "", "| Seed | Group | Scene | Metric | Contrast | Difference | 95% CI |",
              "| --- | --- | --- | --- | --- | ---: | --- |"]
    for row in tables["differences"]:
        if row["ue"] is not None:
            continue
        value = _display(row["delta"]) if row["delta"] is not None else row["estimate_kind"]
        a = row["a"] + (" (unstable)" if row["a_unstable"] else "")
        b = row["b"] + (" (unstable)" if row["b_unstable"] else "")
        lines.append(f"| {row['seed']} | {row['group']} | {row['channel']} | {row['metric']} | {a} − {b} | "
                     f"{value} | {common.show_interval(row.get('ci_lo'), row.get('ci_hi'))} |")
    lines += ["", "## Training", "", "D4 elapsed time includes D0. The job elapsed column isolates the extension.", "",
              "| Seed | Arm | Parameters | Elapsed h | Job h | Best BCE step | Stability |",
              "| --- | --- | ---: | ---: | ---: | ---: | --- |"]
    for row in tables["training"]:
        lines.append(f"| {row['seed']} | {row['arm']} | {row['parameters']} | {row['elapsed_seconds'] / 3600:.3f} | "
                     f"{row['job_elapsed_seconds'] / 3600:.3f} | {_display(row['best_step'])} | "
                     f"{row['instability'].replace('_', ' ') if row['unstable'] else 'stable'} |")
    lines += ["", "## Inference latency", "", "| Arm | Seed | Device | Network ms | Front-end ms |",
              "| --- | --- | --- | ---: | ---: |"]
    for row in tables["latency"]:
        lines.append(f"| {row['arm']} | {_display(row.get('seed'))} | {row.get('gpu_model', 'Unavailable')} | "
                     f"{_display(row.get('network_ms'))} | {_display(row.get('frontend_ms'))} |")
    lines += ["", "Network latency starts with assembled features. Front-end latency includes feature assembly and "
              "any estimation the arm actually performs. Both end before BP.", ""]
    return lines + [f"- [{name.replace('_', ' ').capitalize()}]({name}.csv)" for name in tables]


def analyze(datasets, evaluations, frozen, paths, pairing_path, latency_path, output, *, smoke=False):
    output = output_path(output, *datasets.values(), *evaluations.values(), *frozen.values(), *paths.values(),
                         pairing_path, latency_path)
    training = {(arm, seed): c3.read_training(path, arm, seed, smoke=smoke)[0] for (arm, seed), path in paths.items()}
    curves, data = _load_curves(datasets, evaluations, frozen, training, smoke=smoke)
    pairing = shards.read_json(pairing_path / "manifest.json")
    mode = _pairing_mode(pairing, data, curves, smoke=smoke)
    tables = summarize(curves, ue_labels(data["a"][0]["ue_table"]), mode)
    tables["training"], tables["training_validation"] = _training_tables(paths, training)
    unstable = {(row["seed"], row["arm"]) for row in tables["training"] if row["unstable"]}
    for table in ("x10", "window_bler"):
        for row in tables[table]:
            row["unstable"] = (row["seed"], row["receiver"]) in unstable
    for row in tables["differences"]:
        row["a_unstable"] = (row["seed"], row["a"]) in unstable
        row["b_unstable"] = (row["seed"], row["b"]) in unstable
    tables["latency"] = _latency_tables(latency_path, training, smoke=smoke)
    return common.write_analysis(output, {"status": "completed", "kind": "c3_analysis", "topology": "u2r4", "smoke": smoke,
        "bootstrap_seed": BOOTSTRAP_SEED, "replicates": REPLICATES, "slot_pairing": mode,
        "dataset_sha256": {group: digest for group, (_, digest) in data.items()},
        "pairing_manifest_sha256": shards.sha256(pairing_path / "manifest.json"),
        "latency_manifest_sha256": shards.sha256(latency_path / "manifest.json"),
        "evaluations": {f"{source}-{group}-{seed}": shards.sha256(path / "manifest.json")
                        for source, group_paths in (("c3", evaluations), ("frozen", frozen))
                        for (group, seed), path in group_paths.items()},
        "training_checks": {f"{arm}-{seed}": shards.sha256(path / "manifest.json") for (arm, seed), path in paths.items()},
    }, tables, _readme(tables, pairing, smoke=smoke))


def self_test():
    from types import SimpleNamespace

    def synthetic(group, arms):
        points = [(channel, snr) for channel, snrs in c3.SMOKE_POINTS[group].items() for snr in snrs]
        keys = [(seed, arm) for seed in c3.SEEDS for arm in arms]
        ids = {point: np.arange(16 * i, 16 * (i + 1)) for i, point in enumerate(points)}
        values = {}
        for point in points:
            flags = np.ones((len(keys), 16, 2), dtype=bool)
            for i, (_, arm) in enumerate(keys):
                if arm != "a4":
                    flags[i, 4 if point[1] < 0 else 1:] = False
            values[point] = flags
        return Curves(ids, keys, values)

    curves = {"a": synthetic("a", c3.A_ARMS + CLASSICAL_PILOT),
              "pilot": synthetic("pilot", c3.A_ARMS + CLASSICAL_PILOT),
              "d": synthetic("d", c3.D_ARMS + FROZEN_D)}
    pairing = {"status": "completed", "kind": "c3_pairing_check", "smoke": True, "pairing": "failed",
               "source_dataset_sha256": "a", "target_dataset_sha256": "b"}
    mode = _pairing_mode(pairing, {"a": ({}, "a"), "pilot": ({}, "b")}, curves, smoke=True)
    tables = summarize(curves, [{"ue": None}], mode, replicates=32)
    assert any(row["receiver"] == "a4" and row["kind"] == "gt" for row in tables["x10"])
    contrasts = [row for row in tables["differences"] if row["effect"] == "pilot dependence"]
    assert all(not row["paired"] for row in contrasts)
    assert all(row["delta"] is None for row in contrasts if row["metric"] == "x10")
    assert all(row["delta"] == 0 for row in contrasts if row["metric"] == "window_bler")
    assert not np.array_equal(_samples(curves, True, 32)["pilot"]["tdl-a", -6.],
                              _samples(curves, False, 32)["pilot"]["tdl-a", -6.])
    point = "tdl-a", 0.
    reference = SimpleNamespace(ids={point: np.arange(2)}, digests={point: ("a", "b")},
                                invariant_flags={point: {"ls-lmmse/tb_error": np.zeros((2, 2), dtype=bool)}})
    wrong = SimpleNamespace(**(vars(reference) | {"invariant_flags": {point: {
        "ls-lmmse/tb_error": np.ones((2, 2), dtype=bool)}}}))
    try:
        verify_invariant(reference, wrong)
    except ValueError as exc:
        assert "Consistency receiver" in str(exc)
    else:
        raise AssertionError("Expected mismatched consistency receiver flags to be rejected")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    for key in ("b-run", "multi-mcs-run", "pilot-dataset", "pilot-base", "pairing", "latency", "output"):
        parser.add_argument(f"--{key}", type=Path)
    for key in ("eval-a", "eval-pilot", "eval-d", "training"):
        parser.add_argument(f"--{key}", action="append", default=[])
    args = parser.parse_args()
    prepare_cache(ROOT)
    try:
        if args.self_test:
            self_test()
            print("C3 analysis self-test passed")
            return
        if None in (args.b_run, args.multi_mcs_run, args.pilot_dataset, args.pilot_base, args.pairing, args.latency, args.output):
            raise ValueError("Provide both frozen runs, the pilot dataset and base evaluation, pairing, latency and output")
        b, m = args.b_run / "jobs", args.multi_mcs_run / "jobs"
        datasets = {"a": b / "testset_u2r4/output", "pilot": args.pilot_dataset,
                    "d": m / "testset_mcs22_u2r4/output"}
        frozen = {("a", seed): b / f"eval_u2r4_{seed}/output" for seed in c3.SEEDS} | {
                  ("d", seed): m / f"eval_mcs22_u2r4_{seed}/output" for seed in c3.SEEDS}
        evaluations = {("pilot", None): args.pilot_base}
        for group in ("a", "pilot", "d"):
            values = c3.parse_paths(getattr(args, f"eval_{group}"))
            if set(values) != {str(seed) for seed in c3.SEEDS}:
                raise ValueError(f"Expected both seed evaluations for {group}")
            evaluations.update({(group, int(seed)): value for seed, value in values.items()})
        parsed = c3.parse_paths(args.training)
        paths = {(arm, seed): parsed[f"{arm}-{seed}"] for arm in c3.A_ARMS + c3.D_ARMS for seed in c3.SEEDS}
        if len(paths) != len(parsed):
            raise ValueError("Unexpected C3 training check")
        analyze(datasets, evaluations, frozen, paths, args.pairing, args.latency, args.output, smoke=args.smoke)
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
