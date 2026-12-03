#!/usr/bin/env python3
"""Analyze C1 trajectories with paired historical B evaluations on the CPU."""

import argparse
from collections import defaultdict
import hashlib
from pathlib import Path

import numpy as np

from fm_receiver.data import shards
from fm_receiver.evaluation import compare, paired
from fm_receiver.evaluation.artifacts import write_csv
from fm_receiver.evaluation.metrics import ue_labels
from fm_receiver.paths import output_path
from fm_receiver.turbo.receiver import DATA_AIDED_VARIANTS, PILOT_2D_VARIANTS, VARIANTS

TOPOLOGIES = ("u1r4", "u2r4")
SEEDS = (42, 43)
CHANNELS = ("tdl-a", "tdl-c300", "double-tdl")
SNRS = tuple(i / 2 for i in range(-12, 21))
HIGH_SNRS = SNRS[-9:]
BOOTSTRAP_SEED = 20261205
REPLICATES = 2000
ROBUST, GENIE = "robust-lmmse", "genie-lmmse"
BASELINES = ("b0", ROBUST, GENIE)
B_ARMS = {"b1": "b1", "md-pdp": "md-pdp", "b-robust-lmmse": ROBUST}
GROUPS = {
    "base": (*BASELINES, "t0-2d", "oracle-data"),
    "t1": tuple(f"{arm}@{i}" for arm in ("t1", "genie-t1") for i in range(1, 5)),
    "t2": tuple(f"t2@{i}" for i in range(1, 5)),
    "t3": tuple(f"t3@{i}" for i in range(1, 5)),
    "2d": tuple(f"{arm}@{i}" for arm in PILOT_2D_VARIANTS for i in range(1, 5)),
}
COMPARISONS = {
    "estimator": (("t0-2d", ROBUST), ("t2@2", "t0-2d"), ("t3@2", "t2@2")),
    "iterations": tuple((f"{arm}@{i}", f"{arm}@1") for arm in VARIANTS for i in range(2, 5)),
    "final": (("t3@4", "t2@4"), ("t3@4", "t1@4"), ("t3@4", "oracle-data"),
              ("t3@4", "b1"), ("genie-t1@4", GENIE), ("t2-2d@4", "b1")),
    "initialization": (("t2-2d@4", "t2@4"), ("t3-2d@4", "t3@4")),
}
DA_FIELDS = ("effective_data_re", "nonfinite", "nonfinite_data_re", "factorization_failed",
             "factorization_failures", "loading_retries", "diagonal_loading", "fallback_used", "posterior_out_of_bounds")
SATURATION = ("input_saturation_rate", "app_saturation_rate")


def _prefix_digests(dataset, metadata, entries, point, frames, rule):
    """Reconstruct the full B and short C digest using the original shard and batch boundaries."""
    arrays = [[], [], [], []]
    subarrays = []
    for entry in entries:
        obs, truth = shards.read_shard(dataset, metadata, entry, with_labels=True)
        y, tb = obs["y"], truth["tb_bits"]
        subarrays.append((y, tb))
        for parts, array in zip(arrays, (obs["frame_ids"], y, obs["no"], tb), strict=True):
            parts.append(array)
    ids, y, no, tb = (np.concatenate(parts) for parts in arrays)

    def digests(limit):
        inputs, observations = hashlib.sha256(), hashlib.sha256()
        if rule == "shard":
            remaining = limit
            for shard_y, shard_tb in subarrays:
                if remaining == 0:
                    break
                used = min(remaining, len(shard_y))
                paired._digest_update(inputs, shard_y[:used], shard_tb[:used])
                remaining -= used
        for start in range(0, limit, paired.BATCH_SIZE):
            part = slice(start, min(start + paired.BATCH_SIZE, limit))
            if rule == "batch":
                paired._digest_update(inputs, y[part], tb[part])
            paired._observation_digest_update(observations, metadata["layout_id"], ids[part], y[part], no[part], tb[part])
        return inputs.hexdigest(), observations.hexdigest()

    if len(ids) < frames:
        raise ValueError(f"Dataset is shorter than the evaluation at {point}")
    return digests(len(ids)), digests(frames)


def load_runs(dataset, topology, evaluations, historical, *, smoke):
    if topology not in TOPOLOGIES or set(evaluations) != GROUPS.keys() or set(historical) != set(SEEDS):
        raise ValueError(f"Expected C groups {', '.join(GROUPS)} and B seeds 42 and 43 for one supported topology")
    metadata = shards.read_manifest(dataset)
    dataset_hash = shards.sha256(Path(dataset) / "manifest.json")
    layout = {key: metadata[key] for key in shards.MU_LAYOUT_FIELDS}
    if (layout["num_tx"], layout["num_rx_ant"], metadata["layout"]["tb_size"]) != (int(topology[1]), 4, 848):
        raise ValueError("Dataset layout differs from the requested topology")
    point_entries = {(entry["channel"], entry["snr_db"]): entry for entry in metadata["points"]}
    full_frames = metadata["testset"]["frames_per_point"]
    grid = [(channel, snr) for channel in CHANNELS for snr in SNRS]
    if list(point_entries) != grid or full_frames != 2048:
        raise ValueError("Expected the full B dataset grid with 2048 frames per point")

    b_names = {}
    b_runs = {}
    for seed, directory in historical.items():
        manifest = shards.read_json(Path(directory) / "manifest.json")
        # B0 was published as ls-lmmse in the B formal run.
        b0 = "b0" if "b0" in manifest["receivers"] else "ls-lmmse"
        b_names[seed] = b0
        b_runs[seed] = compare.load_mu_evaluation(directory, invariant_receivers=(b0, ROBUST, GENIE))
        if (manifest["identity"]["columns"] != {"topology": topology, "training_seed": seed}
                or not set(B_ARMS.values()) <= set(b_runs[seed].names)):
            raise ValueError(f"Expected B receiver coverage and training seed {seed}")
    c_runs = {group: compare.load_mu_evaluation(evaluations[group], invariant_receivers=GROUPS[group])
              for group in GROUPS}
    base = c_runs["base"]
    points = list(base.points)
    if smoke:
        if (not set(points) < set(grid) or any(sum(p[0] == channel for p in points) < 2 for channel in CHANNELS[:2])
                or not any(c == CHANNELS[2] and s in HIGH_SNRS for c, s in points)):
            raise ValueError("Smoke requires a subset covering TDL-A, TDL-C and Double-TDL at 6–10 dB")
    elif points != grid:
        raise ValueError("Formal analysis requires the full B point grid")

    def validate(run, expected, *, diagnostic):
        manifest = run.manifest
        identity = manifest["identity"]
        if (run.layout != layout or manifest["tb_size"] != metadata["layout"]["tb_size"]
                or manifest["dataset_sha256"] != dataset_hash or list(run.points.items()) != list(expected.items())
                or manifest["evaluation"]["stop"] != "fixed" or identity["batch_size"] != paired.BATCH_SIZE
                or (manifest.get("diagnostic") is True or manifest.get("formal") is False) != diagnostic):
            raise ValueError("Evaluation dataset SHA256, ordered UE layout, point coverage or fixed batch contract differs")
        for point, size in expected.items():
            start = point_entries[point]["first_frame_id"]
            if not np.array_equal(run.ids[point], np.arange(start, start + size)):
                raise ValueError(f"Evaluation frame IDs or order differ at {point}")

    full = dict.fromkeys(grid, full_frames)
    selected = dict.fromkeys(points, 4 if smoke else full_frames)
    for run in b_runs.values():
        validate(run, full, diagnostic=False)
    for group, run in c_runs.items():
        validate(run, selected, diagnostic=smoke)
        if set(run.names) != set(GROUPS[group]) or run.digests != base.digests:
            raise ValueError(f"C {group} receiver coverage or paired input digests differ")
        expected_baselines = {
            "b0": {"kind": "b0"},
            ROBUST: {"kind": "classical", "ce": "lmmse-robust", "det": "lmmse", "perfect_csi": False},
            GENIE: {"kind": "classical", "ce": "genie", "det": "lmmse", "perfect_csi": True},
            "t0-2d": {"kind": "t0-2d"},
            "oracle-data": {"kind": "oracle-data"},
        }
        for name in run.names:
            if "@" in name:
                variant, step = name.split("@")
                expected = dict(kind="turbo", variant=variant, trajectory=variant, iterations=4, iteration=int(step),
                                perfect_csi=variant == "genie-t1")
            else:
                expected = expected_baselines[name]
            records = (run.manifest["receivers"][name], run.manifest["identity"]["receivers"][name])
            if any(record.get(field) != value for record in records for field, value in expected.items()):
                raise ValueError(f"C receiver identity differs for {name}")

    b_ref = b_runs[SEEDS[0]]
    if any(run.digests != b_ref.digests for run in b_runs.values()):
        raise ValueError("B paired input digests differ between seeds")
    if smoke:
        by_point = defaultdict(list)
        for entry in metadata["shards"]:
            by_point[entry["channel"], entry["snr_db"]].append(entry)
        for point, size in selected.items():
            historical_digest, smoke_digest = _prefix_digests(
                dataset, metadata, by_point[point], point, size, b_ref.manifest["evaluation"]["digest"])
            if historical_digest != b_ref.digests[point] or smoke_digest != base.digests[point]:
                raise ValueError(f"C/B input digests do not match the dataset frame prefix at {point}")
    elif base.digests != b_ref.digests:
        raise ValueError("C/B paired input digests differ")
    return c_runs, b_runs, b_names, dataset_hash


def _replay_differences(c_runs, b_runs, b_names):
    base = c_runs["base"]
    pairs = [(base, arm, run, b_names[seed] if arm == "b0" else arm, seed)
             for seed, run in b_runs.items() for arm in BASELINES]
    references = {"genie-t1@1": GENIE, **{f"{variant}@1": "t0-2d" for variant in PILOT_2D_VARIANTS}}
    pairs.extend((c_runs[group], arm, base, references.get(arm, ROBUST), None)
                 for group, arms in GROUPS.items() for arm in arms if arm.endswith("@1"))
    for left, arm, right, reference, seed in pairs:
        for point, ids in base.ids.items():
            for field in paired._FRAME_FIELDS:
                actual = left.invariant_flags[point][f"{arm}/{field}"]
                expected = right.invariant_flags[point][f"{reference}/{field}"][:len(ids)]
                for frame, ue in zip(*np.nonzero(actual != expected)):
                    yield dict(seed=seed, channel=point[0], snr_db=point[1], arm=arm, reference=reference,
                               frame_id=int(ids[frame]), ue=int(ue), field=field,
                               actual=int(actual[frame, ue]), expected=int(expected[frame, ue]))


def _joint_views(c_runs, b_runs):
    base = c_runs["base"]
    c_names = [name for group in GROUPS.values() for name in group]
    names = c_names + [f"{arm}/{seed}" for seed in SEEDS for arm in B_ARMS]
    errors = {}
    for point, ids in base.ids.items():
        c_errors = [run.errors[point][run.names.index(name)] for group, run in c_runs.items() for name in GROUPS[group]]
        b_errors = [b_runs[seed].errors[point][b_runs[seed].names.index(name), :len(ids)]
                    for seed in SEEDS for name in B_ARMS.values()]
        errors[point] = np.stack(c_errors + b_errors)
    views = {seed: (c_names + list(B_ARMS),
                    [names.index(name) for name in c_names + [f"{arm}/{seed}" for arm in B_ARMS]])
             for seed in SEEDS}
    return errors, views


def _interval(values):
    return tuple(map(float, np.percentile(values, (2.5, 97.5))))


def _recovery(robust, genie, arm, robust_draws, genie_draws, arm_draws):
    difference = robust - arm
    draws = robust_draws - arm_draws
    denominator = robust - genie
    draw_denominators = robust_draws - genie_draws
    denominator_lo, denominator_hi = _interval(draw_denominators)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = draws / draw_denominators
    finite = np.isfinite(ratios)
    finite_rate = float(finite.mean())
    reasons = []
    if denominator <= 0 or denominator_lo <= 0:
        reasons.append("denominator or its interval lower bound is nonpositive")
    if finite_rate < .99:
        reasons.append("fewer than 99% finite replicates")
    available = not reasons
    lo, hi = _interval(ratios[finite]) if available else (None, None)
    abs_lo, abs_hi = _interval(draws)
    return dict(robust_minus_arm=float(difference), difference_ci_lo=abs_lo, difference_ci_hi=abs_hi,
                robust_minus_genie=float(denominator), denominator_ci_lo=denominator_lo,
                denominator_ci_hi=denominator_hi, finite_ratio_rate=finite_rate,
                recovered_fraction=float(difference / denominator) if available else None,
                recovery_ci_lo=lo, recovery_ci_hi=hi, recovery_pct=100 * difference / denominator if available else "NA",
                recovery_pct_ci_lo=100 * lo if available else "NA", recovery_pct_ci_hi=100 * hi if available else "NA",
                na_reason=", ".join(reasons))


def _platform(seed, names, actual, draws):
    i, j = names.index(ROBUST), names.index(GENIE)
    bler_rows, recovery_rows, deltas = [], [], []
    for arm, value, samples in zip(names, actual, draws.T, strict=True):
        lo, hi = _interval(samples)
        bler_rows.append(dict(seed=seed, receiver=arm, bler=float(value), ci_lo=lo, ci_hi=hi))
        recovery_rows.append(dict(seed=seed, receiver=arm) |
                             _recovery(actual[i], actual[j], value, draws[:, i], draws[:, j], samples))
    for effect, pairs in COMPARISONS.items():
        for a, b in pairs:
            i, j = names.index(a), names.index(b)
            lo, hi = _interval(draws[:, i] - draws[:, j])
            deltas.append(dict(seed=seed, channel=CHANNELS[2], metric="bler", effect=effect, a=a, b=b,
                               delta=float(actual[i] - actual[j]), ci_lo=lo, ci_hi=hi))
    return bler_rows, recovery_rows, deltas


def summarize(ids, errors, views, labels, replicates):
    # Every point consumes its own independent draw. All arms, UEs and seeds
    # share a draw within that point, and the C arms are resampled only once.
    sampled = compare.bootstrap_counts({0: ids}, {0: errors}, replicates,
                                       seed=np.random.default_rng(BOOTSTRAP_SEED))[0]
    tables = defaultdict(list)
    for seed, (names, indices) in views.items():
        for channel in CHANNELS:
            grid = sorted(p for p in ids if p[0] == channel and (channel != CHANNELS[2] or p[1] in HIGH_SNRS))
            snrs = [p[1] for p in grid]
            frames = np.array([len(ids[p]) for p in grid])
            counts = np.stack([errors[p][indices].sum(axis=1) for p in grid], axis=-1)
            draws = np.stack([sampled[p][:, indices] for p in grid], axis=-1)
            for label in labels:
                ue = label["ue"]
                if ue is None:
                    actual, resampled, totals = counts.sum(axis=1), draws.sum(axis=2), frames * errors[grid[0]].shape[-1]
                else:
                    actual, resampled, totals = counts[:, ue], draws[:, :, ue], frames
                if channel == CHANNELS[2]:
                    rows = _platform(seed, names, (actual / totals).mean(axis=-1), (resampled / totals).mean(axis=-1))
                    for table, values in zip(("platform_bler", "platform_recovery", "paired_differences"), rows, strict=True):
                        tables[table].extend(row | label | dict(snr_points=len(snrs), snr_min=snrs[0], snr_max=snrs[-1])
                                             for row in values)
                else:
                    xs, deltas = compare.summarize(seed, channel, names, snrs, totals, actual, resampled, COMPARISONS)
                    tables["x10"].extend(row | label for row in xs)
                    tables["paired_differences"].extend(row | label | {"metric": "x10"} for row in deltas)
    return tables, sampled


def round_tables(evaluations, c_runs, sampled, c_names, labels):
    rounds, adjacent = [], []
    users = len(labels) - 1
    for group, run in c_runs.items():
        for entry in run.manifest["per_frame"]:
            point = entry["channel"], entry["snr_db"]
            flags = run.invariant_flags[point]
            diag = paired.read_round_diagnostics(evaluations[group], entry, run.ids[point], users)
            for name in run.names:
                if name in BASELINES:
                    continue
                variant, _, step = name.partition("@")
                iteration = int(step) if step else 1
                previous = f"{variant}@{iteration - 1}" if iteration > 1 else None
                error = flags[f"{name}/tb_error"]
                crc = flags[f"{name}/crc_ok"]
                da = (name in ("t0-2d", "oracle-data") or variant in PILOT_2D_VARIANTS
                      or (variant in DATA_AIDED_VARIANTS and previous is not None))
                fields = SATURATION + (DA_FIELDS if da else ())
                values = {field: diag[f"{name}/{field}"] for field in fields}
                reference = {}
                if da and run.manifest.get("diagnostic"):
                    checked = diag[f"{name}/reference_checked"]
                    rel_error = diag[f"{name}/reference_relative_error"]
                    if checked.dtype != np.bool_ or not (np.isfinite(rel_error) & (rel_error >= 0)).all():
                        raise ValueError(f"Invalid DA reference check for {name} at {point}")
                    if (rel_error[checked] >= 1e-3).any():
                        raise ValueError(f"DA complex64 relative error against complex128 exceeds 1e-3 for {name} at {point}")
                    reference = {"checked": checked, "relative_error": rel_error}
                for field in SATURATION:
                    if not ((values[field] >= 0) & (values[field] <= 1)).all():
                        raise ValueError(f"Invalid {field} for {name} at {point}")
                if previous:
                    before = flags[f"{previous}/tb_error"]
                    flips = {"wrong_to_right": before & ~error, "right_to_wrong": ~before & error}
                    if any(not np.array_equal(diag[f"{name}/{field}"], array) for field, array in flips.items()):
                        raise ValueError(f"Saved error flips differ for {name} at {point}")
                    current_counts = sampled[point][:, c_names.index(name)]
                    previous_counts = sampled[point][:, c_names.index(previous)]
                for label in labels:
                    ue = label["ue"]
                    part = slice(None) if ue is None else ue
                    row = dict(label, channel=point[0], snr_db=point[1], receiver=name, iteration=iteration,
                               frames=len(error), tb_errors=int(error[:, part].sum()), bler=float(error[:, part].mean()),
                               crc_failures=int((~crc[:, part]).sum()), crc_ok_rate=float(crc[:, part].mean()))
                    for field, array in values.items():
                        data = array[:, part]
                        if field in SATURATION or field == "diagonal_loading":
                            row[field] = float(data.mean())
                        else:
                            row[field] = int(data.sum())
                    if da:
                        row["effective_data_re_fraction"] = float(values["effective_data_re"][:, part].mean() / 624)
                        row["max_diagonal_loading"] = float(values["diagonal_loading"][:, part].max())
                    if reference:
                        checked = reference["checked"][:, part]
                        row["reference_checks"] = int(checked.sum())
                        row["max_reference_relative_error"] = (
                            float(reference["relative_error"][:, part][checked].max()) if checked.any() else None)
                    rounds.append(row)
                    if previous:
                        delta_draws = (current_counts[:, part] - previous_counts[:, part]).reshape(len(current_counts), -1)
                        delta_draws = delta_draws.mean(axis=-1) / len(error)
                        lo, hi = _interval(delta_draws)
                        counts = {field: int(array[:, part].sum()) for field, array in flips.items()}
                        delta = (counts["right_to_wrong"] - counts["wrong_to_right"]) / error[:, part].size
                        adjacent.append(row | counts | dict(previous=previous, delta_bler=delta, ci_lo=lo, ci_hi=hi,
                                                            increase_ci_above_zero=lo > 0))
    return rounds, adjacent


def _readme(topology, smoke, replicates, tables, differences):
    lines = [f"# C1 iterative receivers · {topology}", "",
             "Smoke analysis on four frames per point." if smoke else "Formal analysis on 2,048 frames per point.",
             f"Paired whole-frame bootstrap with {replicates:,} replicates and seed {BOOTSTRAP_SEED}. "
             "Draws are independent across points and shared across arms and the two historical B seed views.", "",
             f"Historical and first-round replay differences (frame, UE, field) — {differences:,}."]
    if differences:
        lines.append("[Replay differences](replay_differences.csv)")
    lines.extend(("", "Double-TDL BLER gives equal weight to the SNR points in 6–10 dB. "
                  "Overall BLER uses the total number of erroneous TBs across UEs. The recovery fraction is "
                  "(robust − arm) / (robust − genie), evaluated after averaging BLER. The recovery table records "
                  "the reason when the percentage is NA.",
                  "TDL-A and TDL-C use the sustained 10% BLER crossing with B’s interpolation and censoring rules.",
                  "T1 with one UE is a negative control for the fixed-CSI detection feedback.",
                  "", "DA-CE shares the observation covariance across receive antennas by averaging interference "
                  "power and previous estimation error over those antennas. Its 500 Hz Jakes prior differs from "
                  "400/100 Hz in Double-TDL and about 35 Hz in TDL-A and TDL-C.",
                  "", "## Tables", ""))
    for key, label in (("platform_bler", "Double-TDL plateau BLER"), ("platform_recovery", "Platform recovery"),
                       ("x10", "TDL-A and TDL-C x10"), ("paired_differences", "Prespecified paired differences"),
                       ("round_diagnostics", "Per-round diagnostics"), ("monotonicity", "Adjacent-round diagnostics")):
        lines.append(f"- [{label}]({key}.csv)")
    increases = sum(row["increase_ci_above_zero"] for row in tables["monotonicity"])
    lines.extend(("", f"Adjacent-round BLER increases with intervals above zero occur in {increases:,} "
                  "point and UE-scope rows.", ""))
    return "\n".join(lines)


def analyze(dataset, topology, evaluations, historical, output, *, smoke=False):
    output = output_path(output, dataset, *evaluations.values(), *historical.values())
    c_runs, b_runs, b_names, dataset_hash = load_runs(dataset, topology, evaluations, historical, smoke=smoke)
    base = c_runs["base"]
    differences = list(_replay_differences(c_runs, b_runs, b_names))
    replicates = REPLICATES
    manifest = dict(kind="c_turbo_analysis", topology=topology, dataset_sha256=dataset_hash, smoke=smoke,
                    replicates=replicates, bootstrap_seed=BOOTSTRAP_SEED, replay_differences=len(differences),
                    b0_historical_names=b_names,
                    evaluations={key: shards.sha256(Path(path) / "manifest.json") for key, path in evaluations.items()},
                    historical={seed: shards.sha256(Path(path) / "manifest.json") for seed, path in historical.items()})
    with shards.empty_output(output):
        if differences:
            write_csv(output / "replay_differences.csv", differences)
            if not smoke:
                shards.write_json(output / "manifest.json", manifest | {"status": "failed"})
                raise ValueError(f"Replay differs in {len(differences)} frame/UE/field comparisons. "
                                 f"See {output / 'replay_differences.csv'} and replay with B's RTX 3090 node, "
                                 "software, precision and batch size 16.")
        errors, views = _joint_views(c_runs, b_runs)
        labels = ue_labels(base.layout["ue_table"])
        tables, sampled = summarize(base.ids, errors, views, labels, replicates)
        tables["round_diagnostics"], tables["monotonicity"] = round_tables(
            evaluations, c_runs, sampled, views[SEEDS[0]][0], labels)
        for name, rows in tables.items():
            write_csv(output / f"{name}.csv", rows)
        (output / "README.md").write_text(_readme(topology, smoke, replicates, tables, len(differences)))
        shards.write_json(output / "manifest.json", manifest | {"status": "completed"})
    return manifest


def self_test():
    """Check pairing, censoring, equal-SNR weighting and the ratio rules without a GPU."""
    robust = np.full(100, .4)
    genie = np.full(100, .1)
    for value, expected in ((.5, -1 / 3), (.25, .5), (0., 4 / 3)):
        result = _recovery(.4, .1, value, robust, genie, np.full(100, value))
        np.testing.assert_allclose(result["recovered_fraction"], expected)
    assert _recovery(.4, .4, 0., robust, robust, genie)["recovered_fraction"] is None
    assert _recovery(.4, .1, 0., robust, np.r_[robust[:3], genie[3:]], genie)["recovered_fraction"] is None
    values, kinds = compare.x10([-6, 0, 10], np.array([[0, 4, 0], [0, 0, 0], [4, 0, 4]]), 4)
    np.testing.assert_allclose(values, [9, -6, 10])
    assert tuple(kinds) == ("exact", "le", "gt")
    points = [(c, s) for c in CHANNELS for s in (6., 10.)]
    ids = {p: np.arange(16 * i, 16 * i + 16) for i, p in enumerate(points)}
    names = [name for group in GROUPS.values() for name in group] + list(B_ARMS)
    views = {seed: (names, list(range(len(names)))) for seed in SEEDS}
    views[43][1][names.index("b1")] = len(names)
    labels = [{"ue": None}, {"ue": 0}, {"ue": 1}]
    errors = {p: np.zeros((len(names) + 1, 16, 2), dtype=bool) for p in points}
    counts_at_six = {"t2@4": 4, "t3@4": 8, "t2-2d@4": 2, "t3-2d@4": 3, "b1": 6}
    for p in points:
        errors[p][names.index(ROBUST), :8 if p[1] == 6 else 4] = True
        errors[p][names.index("t2@2"), :4] = True
        if p[1] == 6:
            for arm, count in counts_at_six.items():
                errors[p][names.index(arm), :count] = True
            errors[p][-1, :8] = True  # B1 for seed 43
    tables, sampled = summarize(ids, errors, views, labels, 100)
    recovery = {(row["seed"], row["receiver"]): row["recovered_fraction"]
                for row in tables["platform_recovery"] if row["ue"] is None}
    deltas = {(row["seed"], row["channel"], row["metric"], row["a"], row["b"]): row["delta"]
              for row in tables["paired_differences"] if row["ue"] is None}
    for seed in SEEDS:
        np.testing.assert_allclose([recovery[seed, arm] for arm in ("t2@2", "t2-2d@4", "t3-2d@4")],
                                   [1 / 3, 5 / 6, 3 / 4])
        counts = counts_at_six if seed == 42 else counts_at_six | {"b1": 8}
        for a, b in (("t2-2d@4", "t2@4"), ("t3-2d@4", "t3@4"), ("t2-2d@4", "b1")):
            np.testing.assert_allclose(deltas[seed, "double-tdl", "bler", a, b], (counts[a] - counts[b]) / 32)
            for channel in CHANNELS[:2]:
                np.testing.assert_allclose(deltas[seed, channel, "x10", a, b], 6.4 * (1 / counts[b] - 1 / counts[a]))
    np.testing.assert_array_equal(sampled[points[0]][:, names.index(ROBUST), 0],
                                  sampled[points[0]][:, names.index(ROBUST), 1])
    assert not np.array_equal(sampled[points[0]], sampled[points[2]])
    print("C analysis self-test passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--topology", choices=TOPOLOGIES)
    parser.add_argument("--output", type=Path)
    for group in GROUPS:
        parser.add_argument(f"--eval-{group}", type=Path)
    for seed in SEEDS:
        parser.add_argument(f"--b-{seed}", type=Path)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    evaluations = {group: getattr(args, f"eval_{group}") for group in GROUPS}
    historical = {seed: getattr(args, f"b_{seed}") for seed in SEEDS}
    if any(value is None for value in (args.topology, args.dataset, args.output, *evaluations.values(), *historical.values())):
        parser.error(f"Analysis requires a topology, dataset, output, C groups {', '.join(GROUPS)} and both B evaluations")
    try:
        analyze(args.dataset, args.topology, evaluations, historical, args.output, smoke=args.smoke)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
