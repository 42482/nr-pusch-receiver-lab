#!/usr/bin/env python3
"""Analyze C2 high-SNR windows, sustained crossings and paired round diagnostics."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

import numpy as np

from fm_receiver.config import load_testset
from fm_receiver.data import shards
from fm_receiver.evaluation import compare, paired
from fm_receiver.evaluation.metrics import ue_labels
from fm_receiver.paths import output_path
from fm_receiver.runtime import prepare_cache
from fm_receiver.config.schema import B1_TURBO_ROUNDS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import analyze_b as b, analyze_c as c, c2_analysis_common as common  # noqa: E402

TOPOLOGIES = ("u1r4", "u2r4")
HIGH_CHANNELS = ("tdl-a-fast", "double-tdl")
LOW_CHANNELS = ("tdl-a", "tdl-c300")
HIGH_SNRS = c.HIGH_SNRS
REPLICATES = common.REPLICATES
SEEDS = common.SEEDS


def _trajectory(label, kind, rounds, variant=None):
    return {f"{label}@{step}": dict(kind=kind, trajectory=label, variant=variant, iterations=rounds,
                                    iteration=step, perfect_csi=variant == "genie-t1")
            for step in range(1, rounds + 1)}


GROUPS = {
    "base": {"b0": {"kind": "b0"}, c.ROBUST: b.CLASSICAL[c.ROBUST], c.GENIE: b.CLASSICAL[c.GENIE],
             "oracle-data": {"kind": "oracle-data"}},
    "t2": {name: spec for arm in ("t2", "t2-2d") for name, spec in _trajectory(arm, "turbo", 4, arm).items()},
    "t3": {name: spec for arm in ("t3", "t3-2d", "genie-t1") for name, spec in _trajectory(arm, "turbo", 4, arm).items()},
}
NEURAL = {"b1": {"kind": "b1"}, "b1mob": {"kind": "b1"}, **_trajectory("b1t", "b1-turbo", B1_TURBO_ROUNDS)}
ATTRIBUTION = {
    "training channel distribution": (("b1mob", "b1"),),
    "complete B1-turbo design": (("b1t@3", "b1mob"),),
    "closed-loop iteration with shared weights": (("b1t@3", "b1t@1"),),
    "first-round channels and joint training": (("b1t@1", "b1mob"),),
}
IDEAL = {"ideal CSI reference": (("b1t@3", "genie-t1@4"),)}
COMPARISONS = {
    **{scene: ATTRIBUTION | {"primary": (("b1t@3", "t2-2d@4"),),
                             "same number of rounds": (("b1t@3", "t2-2d@3"),)} | IDEAL for scene in HIGH_CHANNELS},
    "tdl-a": ATTRIBUTION | {"primary": (("b1t@3", "b1"),)} | IDEAL,
    "tdl-c300": ATTRIBUTION | {"primary": (("b1t@3", "t3@4"), ("b1t@3", "b1"))} | IDEAL,
}


def _checked_weights(topology, checks, layout_id, *, smoke):
    hashes, validation, history_hashes, speed_hashes = {}, [], {}, set()
    for seed in SEEDS:
        imported = shards.read_json(checks["m5", seed] / "manifest.json")
        if (imported.get("status"), imported.get("topology"), imported.get("training_seed"),
                imported.get("step"), imported.get("formal_training")) != ("completed", topology, seed, 40000, True):
            raise ValueError("Expected the checked last M5 B1-MU checkpoint for this topology and seed")
        hashes[seed] = {"b1": imported["b1_last_sha256"]}
        for variant, label, rounds in (("mob", "b1mob", 1), ("turbo", "b1t", B1_TURBO_ROUNDS)):
            path = checks[variant, seed]
            record = shards.read_json(path / "manifest.json")
            if (record.get("status"), record.get("label"), record.get("training_seed"), record.get("layout_id"),
                    record.get("step"), record.get("formal_training")) != (
                    "completed", f"b1_{variant}_{topology}", seed, layout_id, 1 if smoke else 40000, not smoke):
                raise ValueError("C2 training check differs from the analysis identity")
            digest = record["validation_history_sha256"]
            history = shards.verify_file(path, "history.jsonl", digest)
            history_hashes[f"{variant}-{seed}"] = digest
            speed_hashes.add(record["validation_speed_sha256"])
            hashes[seed].update({label if rounds == 1 else f"{label}@{i}": record["last_checkpoint_sha256"]
                                 for i in range(1, rounds + 1)})
            rows = [json.loads(line) for line in history.read_text().splitlines()]
            if [row["step"] for row in rows] != ([1] if smoke else list(range(1000, 40001, 1000))):
                raise ValueError("C2 validation history does not cover its configured schedule")
            for row in rows:
                for iteration, metrics in enumerate(row.get("rounds", [row]), 1):
                    for ue in [metrics, *metrics["per_ue"]]:
                        values = {key: ue[key] for key in (
                            "mapper_bce", "mapper_ber", "frames", "bler", "block_errors", "crc_failures",
                            "input_saturation_rate", "app_saturation_rate", "wrong_to_right", "right_to_wrong",
                            "feedback_nonfinite_frames") if key in ue}
                        if not all(math.isfinite(value) for value in values.values()):
                            raise ValueError("C2 validation history contains nonfinite metrics")
                        validation.append(dict(seed=seed, receiver=label, step=row["step"], iteration=iteration,
                                               ue=ue.get("ue"), **values))
    if len(speed_hashes) != 1:
        raise ValueError("C2 training jobs did not record the same validation frames and speeds")
    if any(not re.fullmatch("[0-9a-f]{64}", digest) for arms in hashes.values() for digest in arms.values()):
        raise ValueError("Invalid C2 checkpoint SHA256")
    return hashes, validation, history_hashes


def load_runs(dataset, topology, evaluations, checks, *, smoke):
    if set(evaluations) != GROUPS.keys() | set(SEEDS):
        raise ValueError("Expected three classical evaluation groups and two seed-specific neural evaluations")
    testset, link, _ = load_testset(ROOT / "configs/testsets" / f"c2_{topology}_test.toml")
    metadata, digest, channel_index, reads = b._dataset_contract(
        dataset, testset, link, smoke=smoke, high_snrs=HIGH_SNRS, high_channels=HIGH_CHANNELS)
    weights, validation, history_hashes = _checked_weights(topology, checks, metadata["layout_id"], smoke=smoke)
    points = common.point_starts(metadata)
    runs = {key: compare.load_mu_evaluation(path, invariant_receivers=tuple(
                name for name in (GROUPS[key] if key in GROUPS else NEURAL) if "@" in name))
            for key, path in evaluations.items()}
    for key, run in runs.items():
        neural = key in SEEDS
        columns = {"topology": topology} | ({"training_seed": key} if neural else {})
        common.validate_run(run, metadata, digest, points, columns, frames=4 if smoke else 2048,
                            smoke=smoke, prefix=smoke, legacy_pusch=not neural)
        specs = NEURAL if neural else GROUPS[key]
        if list(run.names) != list(specs) or run.digests != runs["base"].digests:
            raise ValueError(f"C2 receiver coverage or paired input/observation digests differ in group {key}")
        for name, spec in specs.items():
            common.receiver_identity(run, name, spec | ({"sha256": weights[key][name]} if neural else {}))
        if key in ("base", "t3"):
            if (run.manifest.get("channel_reads") != reads
                    or any(record.get("channel_index_sha256") != channel_index or record.get("perfect_csi") is not True
                           for record in (run.manifest, run.manifest["identity"]))):
                raise ValueError("C2 ideal CSI group differs from the stored channel index")
    return runs, validation, history_hashes, digest


def summarize(runs, *, replicates=REPLICATES):
    ids = runs["base"].ids
    classical = [name for group in GROUPS for name in runs[group].names]
    names_by_seed = {seed: classical + runs[seed].names for seed in SEEDS}
    offsets = {seed: [*range(len(classical)), *range(len(classical) + i * len(NEURAL),
                                                     len(classical) + (i + 1) * len(NEURAL))]
               for i, seed in enumerate(SEEDS)}
    errors = {point: np.concatenate([runs[key].errors[point] for key in (*GROUPS, *SEEDS)]) for point in ids}
    sampled = common.sample_counts(ids, errors, replicates=replicates)
    labels = ue_labels(runs["base"].layout["ue_table"])
    tables = defaultdict(list)
    for seed, names in names_by_seed.items():
        for channel, comparisons in COMPARISONS.items():
            high = channel in HIGH_CHANNELS
            grid = sorted(point for point in ids if point[0] == channel and (not high or point[1] in HIGH_SNRS))
            for label in labels:
                actual, draws, denominators = common.point_counts(grid, ids, errors, sampled, offsets[seed], label["ue"])
                context = dict(label, seed=seed, channel=channel, metric="window_bler" if high else "x10",
                               snr_points=len(grid), snr_min=grid[0][1], snr_max=grid[-1][1])
                if not high:
                    xs, differences = compare.summarize(seed, channel, names, [snr for _, snr in grid],
                                                        denominators, actual, draws, comparisons)
                    tables["x10"].extend(context | row for row in xs)
                    tables["paired_differences"].extend(context | row for row in differences)
                    continue
                actual, draws = (actual / denominators).mean(axis=-1), (draws / denominators).mean(axis=-1)
                robust, genie = names.index(c.ROBUST), names.index(c.GENIE)
                for name, value, samples in zip(names, actual, draws.T, strict=True):
                    lo, hi = c._interval(samples)
                    tables["window_bler"].append(dict(context, receiver=name, bler=float(value), ci_lo=lo, ci_hi=hi))
                    tables["window_recovery"].append(dict(context, receiver=name) | c._recovery(
                        actual[robust], actual[genie], value, draws[:, robust], draws[:, genie], samples))
                for effect, pairs in comparisons.items():
                    for a, b_arm in pairs:
                        i, j = names.index(a), names.index(b_arm)
                        lo, hi = c._interval(draws[:, i] - draws[:, j])
                        tables["paired_differences"].append(dict(context, effect=effect, a=a, b=b_arm,
                            delta=float(actual[i] - actual[j]), ci_lo=lo, ci_hi=hi))
    return tables, sampled


def round_tables(evaluations, runs, sampled):
    point_rows, flips = [], []
    indices = {(key, name): index for index, (key, name) in enumerate(
        (key, name) for key in (*GROUPS, *SEEDS) for name in runs[key].names)}
    for key, run in runs.items():
        if key == "base":
            for entry in run.manifest["per_frame"]:
                point = entry["channel"], entry["snr_db"]
                paired.read_round_diagnostics(evaluations[key], entry, run.ids[point], run.layout["num_tx"])
            continue
        labels = ue_labels(run.layout["ue_table"])
        for entry in run.manifest["per_frame"]:
            point = entry["channel"], entry["snr_db"]
            diag = paired.read_round_diagnostics(evaluations[key], entry, run.ids[point], run.layout["num_tx"])
            for name in (name for name in run.names if "@" in name):
                arm, iteration = name.split("@")
                context = dict(seed=key if key in SEEDS else None, channel=point[0], snr_db=point[1],
                               receiver=arm, iteration=int(iteration))
                flags = run.invariant_flags[point]
                error, crc = (flags[f"{name}/{field}"] for field in ("tb_error", "crc_ok"))
                rates = {field: diag[f"{name}/{field}"] for field in c.SATURATION}
                if any(not ((array >= 0) & (array <= 1)).all() for array in rates.values()):
                    raise ValueError(f"Invalid round LLR saturation rate for {name} at {point}")
                if int(iteration) > 1:
                    previous_name = f"{arm}@{int(iteration) - 1}"
                    previous = flags[f"{previous_name}/tb_error"]
                    wrong_to_right, right_to_wrong = previous & ~error, ~previous & error
                    for field, expected in (("wrong_to_right", wrong_to_right), ("right_to_wrong", right_to_wrong)):
                        values = diag[f"{name}/{field}"]
                        if values.dtype != np.bool_ or not np.array_equal(values, expected):
                            raise ValueError(f"Round flip flags differ for {name} at {point}")
                    samples = sampled[point][:, indices[key, name]] - sampled[point][:, indices[key, previous_name]]
                for label in labels:
                    select = slice(None) if label["ue"] is None else label["ue"]
                    values = error[:, select]
                    point_rows.append(context | label | dict(frames=len(values), total_blocks=values.size,
                        tb_errors=int(values.sum()), bler=float(values.mean()), crc_failures=int((~crc[:, select]).sum()),
                        **{field: float(array[:, select].mean()) for field, array in rates.items()}))
                    if int(iteration) > 1:
                        before = int(previous[:, select].sum())
                        improves, regresses = (int(array[:, select].sum()) for array in (wrong_to_right, right_to_wrong))
                        draws = samples[:, select].reshape(len(samples), -1).mean(axis=1) / len(values)
                        lo, hi = c._interval(draws)
                        flips.append(context | label | dict(total_blocks=values.size, previous_wrong=before,
                            previous_right=values.size - before, wrong_to_right=improves, right_to_wrong=regresses,
                            delta_bler=(regresses - improves) / values.size, ci_lo=lo, ci_hi=hi,
                            nonincreasing=regresses <= improves, increase_ci_above_zero=lo > 0))
    grouped = defaultdict(list)
    keys = ("seed", "channel", "receiver", "iteration", "ue", "port", "rnti")
    for row in flips:
        if row["channel"] in LOW_CHANNELS or row["snr_db"] in HIGH_SNRS:
            grouped[tuple(row[key] for key in keys)].append(row)
    summary = []
    for key, rows in grouped.items():
        totals = {field: sum(row[field] for row in rows) for field in (
            "total_blocks", "previous_wrong", "previous_right", "wrong_to_right", "right_to_wrong")}
        summary.append(dict(zip(keys, key, strict=True)) | totals | dict(
            snr_points=len(rows), increasing_points=sum(not row["nonincreasing"] for row in rows),
            increasing_points_ci_above_zero=sum(row["increase_ci_above_zero"] for row in rows),
            wrong_to_right_rate=totals["wrong_to_right"] / totals["previous_wrong"] if totals["previous_wrong"] else None,
            right_to_wrong_rate=totals["right_to_wrong"] / totals["previous_right"] if totals["previous_right"] else None))
    return point_rows, flips, summary


def _validation_summary(validation):
    groups = defaultdict(list)
    keys = ("seed", "receiver", "iteration", "ue")
    for row in validation:
        groups[tuple(row[key] for key in keys)].append(row)
    result = []
    for key, rows in groups.items():
        first, last = rows[0], rows[-1]
        best = min(rows, key=lambda row: (row.get("mapper_bce", math.inf), row["step"]))
        result.append(dict(zip(keys, key, strict=True), validations=len(rows), first_step=first["step"],
                           last_step=last["step"], first_mapper_bce=first.get("mapper_bce"),
                           last_mapper_bce=last.get("mapper_bce"), best_bce_step=best["step"] if "mapper_bce" in best else None,
                           best_mapper_bce=best.get("mapper_bce"), first_bler=first["bler"], last_bler=last["bler"],
                           first_mapper_ber=first["mapper_ber"], last_mapper_ber=last["mapper_ber"]))
    return result


def _readme(topology, tables, *, smoke):
    lines = [f"# C2 feedback experiment · {topology}", ""]
    if smoke:
        lines += ["Diagnostic coverage uses four frames per selected point.", ""]
    lines += [
        "The high-SNR metric averages BLER equally over the tested 6–10 dB points. "
        "Formal runs use nine points. The 8.5–10 dB points exceed the training SNR range.",
        "Intervals use 2,000 whole-frame bootstrap draws within each scene and SNR. Arms, UEs and seeds share "
        "draws at a point. Each seed is reported separately.",
        "The fixed 500 Hz classic 2D prior is used on TDL-A-fast (approximately 350 Hz).", "",
        "| Seed | Scene | Arm | BLER | 95% CI | Recovered % | Recovery 95% CI |",
        "| --- | --- | --- | ---: | --- | ---: | --- |",
    ]
    recovery = {(row["seed"], row["channel"], row["receiver"]): row
                for row in tables["window_recovery"] if row["ue"] is None}
    for row in tables["window_bler"]:
        if row["ue"] is None and row["receiver"] in ("b1", "b1mob", "b1t@3", "t2-2d@4", c.ROBUST, c.GENIE):
            key = row["seed"], row["channel"], row["receiver"]
            recovered = recovery[key]
            pct = recovered["recovery_pct"]
            rendered = f"{pct:.4g}" if isinstance(pct, (float, np.floating)) else pct
            interval = (common.show_interval(recovered["recovery_pct_ci_lo"], recovered["recovery_pct_ci_hi"])
                        if rendered != "NA" else "NA")
            lines.append(f"| {key[0]} | {key[1]} | {key[2]} | {row['bler']:.4g} | "
                         f"{common.show_interval(row['ci_lo'], row['ci_hi'])} | {rendered} | {interval} |")
    lines += ["", "## Prespecified paired differences", "",
              "| Seed | Scene | Metric | Comparison | Difference | 95% CI |",
              "| --- | --- | --- | --- | --- | --- |"]
    for row in tables["paired_differences"]:
        if row["ue"] is None:
            delta = row["delta"]
            effect = f"{delta:.4g}" if delta is not None else common.show_interval(row["delta_lo"], row["delta_hi"])
            lines.append(f"| {row['seed']} | {row['channel']} | {row['metric']} | {row['a']} − {row['b']} | "
                         f"{effect} | {common.show_interval(row['ci_lo'], row['ci_hi'])} |")
    lines += ["", "The complete B1-turbo design changes the feedback input, first layer and joint training objective. "
              "The shared-weight round comparison measures the effect of enabling closed-loop iteration.",
              "Genie-T1 is the ideal CSI reference. T2, T3-2D and genie trajectories are in the round tables.", ""]
    lines.extend(f"- [{name.replace('_', ' ').capitalize()}]({name}.csv)" for name in tables)
    return lines


def analyze(dataset, topology, evaluations, checks, output, *, smoke=False):
    output = output_path(output, dataset, *evaluations.values(), *checks.values())
    runs, validation, history_hashes, digest = load_runs(dataset, topology, evaluations, checks, smoke=smoke)
    tables, sampled = summarize(runs)
    tables["round_diagnostics"], tables["monotonicity"], tables["flip_summary"] = round_tables(evaluations, runs, sampled)
    tables["training_validation"] = validation
    tables["training_validation_summary"] = _validation_summary(validation)
    return common.write_analysis(output, dict(status="completed", kind="c2_analysis", topology=topology,
        smoke=smoke, dataset_sha256=digest, replicates=REPLICATES, bootstrap_seed=common.BOOTSTRAP_SEED,
        evaluations={str(key): shards.sha256(path / "manifest.json") for key, path in evaluations.items()},
        validation_history=history_hashes), tables, _readme(topology, tables, smoke=smoke))


def self_test():
    from scripts import c2_analysis_fixtures as fixture

    prepare_cache(ROOT)
    with TemporaryDirectory(dir=ROOT / ".cache/tmp") as temporary:
        fixture.check_c2(Path(temporary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--topology", choices=TOPOLOGIES)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output", type=Path)
    for key in (*GROUPS, *SEEDS):
        parser.add_argument(f"--eval-{key}", type=Path)
    for kind in ("m5", "mob", "turbo"):
        for seed in SEEDS:
            parser.add_argument(f"--{kind}-{seed}", type=Path)
    args = parser.parse_args()
    try:
        if args.self_test:
            self_test()
            print("C2 analysis self-test passed")
            return
        evaluations = {key: getattr(args, f"eval_{key}") for key in (*GROUPS, *SEEDS)}
        checks = {(kind, seed): getattr(args, f"{kind}_{seed}") for kind in ("m5", "mob", "turbo") for seed in SEEDS}
        if None in (args.topology, args.dataset, args.output, *evaluations.values(), *checks.values()):
            parser.error("Provide the topology, dataset, output, five evaluations and six weight checks")
        analyze(args.dataset, args.topology, evaluations, checks, args.output, smoke=args.smoke)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
