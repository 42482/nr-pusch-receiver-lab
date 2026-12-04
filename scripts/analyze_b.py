#!/usr/bin/env python3
"""Analyze one B-stage topology from its dataset and two paired evaluations on CPU."""

import argparse
from collections import defaultdict
from dataclasses import asdict, replace
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np

from fm_receiver.config import load_testset
from fm_receiver.config.loader import link_from_dataset
from fm_receiver.data import shards
from fm_receiver.evaluation import compare
from fm_receiver.evaluation.artifacts import write_csv
from fm_receiver.evaluation.metrics import ue_labels
from fm_receiver.paths import output_path, require_empty_output
from fm_receiver.provenance import collect
from fm_receiver.runtime import prepare_cache

ROOT = Path(__file__).resolve().parents[1]
TOPOLOGIES = ("u1r4", "u2r4")
SEEDS = (42, 43)
CHANNELS = ("tdl-a", "tdl-c300", "double-tdl")
HIGH_SNRS = tuple(i / 2 for i in range(12, 21))
BOOTSTRAP_SEED = 20261204
REPLICATES = 2000
SMOKE_REPLICATES = 100
CES = {"ls": "ls", "robust": "lmmse-robust", "stats": "lmmse-stats", "genie": "genie"}
DETECTORS = ("lmmse", "kbest")
CLASSICAL = {f"{name}-{det}": {"kind": "classical", "ce": ce, "det": det, "perfect_csi": ce == "genie"}
             for name, ce in CES.items() for det in DETECTORS}
MD = {name: {"kind": "md", "variant": variant, "det": det} for name, variant, det in (
    ("md-cal", "cal", "lmmse"), ("md-pdp-init", "pdp-init", "lmmse"), ("md-pdp", "pdp", "lmmse"),
    ("md-cnn", "cnn", "lmmse"), ("md-pdp-kbest", "pdp", "kbest"), ("md-cnn-kbest", "cnn", "kbest"))}
RECEIVERS = CLASSICAL | MD | {name: {"kind": name} for name in ("b1", "nrx")}
INVARIANTS = (*CLASSICAL, "md-pdp-init")
B0, ROBUST, STATS, ANCHOR = "ls-lmmse", "robust-lmmse", "stats-lmmse", "stats-kbest"
Q1 = {f"Q1 {det} CE ladder": tuple((f"{a}-{det}", f"{b}-{det}") for a, b in (
    ("robust", "ls"), ("stats", "robust"), ("genie", "stats"))) for det in DETECTORS}
Q1.update({"Q1 detector gain": tuple((f"{ce}-kbest", f"{ce}-lmmse") for ce in CES),
           "Q1 anchors": (("b1", ANCHOR), ("nrx", ANCHOR))})
Q2 = {"Q2 main": (("md-cal", B0), ("md-pdp", "md-pdp-init"), ("md-pdp", B0), ("md-pdp", STATS),
                   ("md-cnn", B0), ("md-cnn", "md-cal"), ("md-cnn", "md-pdp"),
                   ("b1", "md-pdp"), ("b1", "md-cnn")),
      "Q2 K-best transfer": (("md-pdp-kbest", ANCHOR), ("md-cnn-kbest", ANCHOR))}
COMPARISONS = Q1 | Q2
RECOVERY = ("md-cal", "md-pdp", "md-cnn", ROBUST, STATS)
OOD_ARMS = (STATS, "md-pdp", "md-cnn", "b1", "nrx")


def _json_ready(obj):
    return json.loads(json.dumps(obj))


def _check_mode(manifest, smoke):
    diagnostic = manifest.get("diagnostic") is True and manifest.get("formal") is False
    if smoke and not diagnostic:
        raise ValueError("--smoke requires diagnostic artifacts")
    if not smoke and (manifest.get("diagnostic") or manifest.get("formal") is False):
        raise ValueError("Formal analysis rejects diagnostic artifacts")


def _stats_path(topology):
    return ROOT / "configs/channel_stats" / f"tdl_a_100ns_3mps_{topology}.npz"


def _dataset_contract(dataset, testset, config, *, smoke, high_snrs=HIGH_SNRS, high_channels=("double-tdl",)):
    from fm_receiver.channels import mu_channel_identity

    manifest = shards.read_manifest(dataset)
    _check_mode(manifest, smoke)
    identity = manifest["identity"]
    grid = [(channel, snr) for channel in testset.channels for snr in testset.snr_db]
    points = [(point["channel"], point["snr_db"]) for point in manifest["points"]]
    selected = set(points)
    if smoke:
        high = [{snr for channel, snr in selected if channel == scene and snr in high_snrs}
                for scene in high_channels]
        if (not selected <= set(grid) or selected == set(grid)
                or {channel for channel, _ in selected} != set(testset.channels)
                or any(sum(channel == scene for channel, _ in points) < 2 for scene in ("tdl-a", "tdl-c300"))
                or any(not snrs for snrs in high)
                or len(high_channels) == 1 and not high[0] <= {snr for c, snr in selected if c == "tdl-a"}):
            raise ValueError("Smoke analysis needs all configured channels and the high-SNR window")
        testset = replace(testset, frames_per_point=4)
    elif points != grid:
        raise ValueError("Expected the formal 33-point grid per channel")
    frames = testset.frames_per_point
    if points != [point for point in grid if point in selected] or manifest["frames"] != len(points) * frames:
        raise ValueError("Dataset point order or frame count differs")
    settings = _json_ready(asdict(testset))
    actual = link_from_dataset(manifest["system_config"])
    if (identity.get("kind") != "test" or identity.get("testset") != settings or manifest.get("testset") != settings
            or identity.get("points") != _json_ready(points) or identity.get("frames") != manifest["frames"]
            or (actual.system, actual.dmrs, actual.tdl) != (config.system, config.dmrs, config.tdl)
            or identity["channel_model"] != mu_channel_identity(config.tdl, config.system.num_tx,
                                                               scenarios=testset.channels)):
        raise ValueError("Dataset identity differs from the frozen testset")
    index_hash = shards.read_channel_index(dataset, manifest)
    dataset_hash = shards.sha256(dataset / "manifest.json")
    grouped = defaultdict(list)
    for entry in manifest["shards"]:
        grouped[entry["channel"], entry["snr_db"]].append(entry)
    if list(grouped) != points:
        raise ValueError("Dataset shard points differ")
    expected_reads = []
    for point, record in zip(points, manifest["points"], strict=True):
        channel, snr = point
        ci, si = testset.channels.index(channel), testset.snr_db.index(snr)
        first_id = (ci * len(testset.snr_db) + si) * frames
        point_seed = testset.seed_base + ci * testset.channel_seed_stride + si
        if record.get("seed") != point_seed or record.get("first_frame_id") != first_id:
            raise ValueError(f"Dataset point seed or first frame ID differs at {point}")
        reads = []
        next_id = first_id
        for shard in grouped[point]:
            csi = shard["csi"]
            size = shard["frames"]
            if csi["first_frame_id"] != next_id or csi["last_frame_id"] != next_id + size - 1:
                raise ValueError(f"Channel index frame IDs differ at {point}")
            next_id += size
            reads.append(csi | {"frames": size, "observation_sha256": shard["observation_sha256"]})
        if next_id != first_id + frames:
            raise ValueError(f"Dataset point frame count differs at {point}")
        expected_reads.append({"channel": channel, "snr_db": snr, "shards": reads})
    return manifest, dataset_hash, index_hash, expected_reads


def load_runs(evaluations, topology, dataset, *, smoke):
    if set(evaluations) != set(SEEDS):
        raise ValueError("Provide evaluations for seeds 42 and 43")
    for path in evaluations.values():
        _check_mode(shards.read_json(path / "manifest.json"), smoke)
    testset, config, _ = load_testset(ROOT / "configs/testsets" / f"b_{topology}_test.toml")
    metadata, dataset_hash, index_hash, reads = _dataset_contract(dataset, testset, config, smoke=smoke)
    runs = compare.load_mu_evaluations({seed: evaluations[seed] for seed in SEEDS},
                                      invariant_receivers=INVARIANTS)
    expected_layout = {key: metadata[key] for key in shards.MU_LAYOUT_FIELDS}
    frames = metadata["testset"]["frames_per_point"]
    expected_points = {(point["channel"], point["snr_db"]): frames for point in metadata["points"]}
    stats = _stats_path(topology)
    stats_digest = shards.sha256(stats)
    stats_metadata = shards.read_json(stats.with_suffix(".json"))
    if stats_digest != stats_metadata["sha256"]:
        raise ValueError("B channel statistics SHA256 mismatch")
    if expected_layout["layout_id"] != stats_metadata["layout_id"]:
        raise ValueError("Dataset layout differs from the calibrated topology")
    for seed, run in runs.items():
        manifest = run.manifest
        identity = manifest["identity"]
        columns = {"topology": topology, "training_seed": seed}
        if run.layout != expected_layout or manifest["tb_size"] != metadata["layout"]["tb_size"]:
            raise ValueError(f"Evaluation layout or ordered UE table differs from the dataset for seed {seed}")
        if (manifest["dataset_sha256"] != dataset_hash or list(run.points.items()) != list(expected_points.items())
                or manifest["evaluation"]["stop"] != "fixed"):
            raise ValueError(f"Evaluation dataset identity, fixed frame counts or grid differs for seed {seed}")
        if (manifest.get("channel_index_sha256") != index_hash or identity.get("channel_index_sha256") != index_hash
                or manifest.get("perfect_csi") is not True or identity.get("perfect_csi") is not True
                or manifest.get("channel_reads") != reads):
            raise ValueError(f"Genie channel index hash or shard reads differ for seed {seed}")
        if set(run.names) != RECEIVERS.keys() or identity["receivers"].keys() != RECEIVERS.keys():
            raise ValueError(f"Expected all 16 B receivers for seed {seed}")
        for name, spec in RECEIVERS.items():
            description = dict(spec)
            if name.startswith("stats-"):
                description["stats_sha256"] = stats_digest
            record = manifest["receivers"][name]
            if (any(source.get(key) != value for source in (record, identity["receivers"][name])
                    for key, value in description.items())
                    or record.get("sha256") != identity["receivers"][name].get("sha256")):
                raise ValueError(f"Receiver identity differs for {name}, seed {seed}")
            if name not in INVARIANTS and not re.fullmatch(r"[0-9a-f]{64}", record.get("sha256") or ""):
                raise ValueError(f"Missing checkpoint or prediction SHA256 for {name}, seed {seed}")
        for variant in ("pdp", "cnn"):
            if manifest["receivers"][f"md-{variant}"]["sha256"] != manifest["receivers"][f"md-{variant}-kbest"]["sha256"]:
                raise ValueError(f"MD K-best variant checkpoint differs for {variant}, seed {seed}")
        if (identity["columns"] != columns or any(row.get(key) != value for rows in run.rows.values()
                for row in rows for key, value in (columns | {"kind": RECEIVERS[row["receiver"]]["kind"]}).items())):
            raise ValueError(f"Evaluation topology, training_seed or kind columns differ for seed {seed}")
        for point in metadata["points"]:
            key = point["channel"], point["snr_db"]
            start = point["first_frame_id"]
            if not np.array_equal(run.ids[key], np.arange(start, start + frames)):
                raise ValueError(f"Evaluation frame IDs differ from the dataset at {key}, seed {seed}")
    return runs, dataset_hash, index_hash, stats_digest


def sample_runs(runs, replicates):
    """Use the root RNG for TDL-A and explicit independent child streams for the OOD channels."""
    draws = {seed: {} for seed in runs}
    for i, channel in enumerate(CHANNELS):
        ids = {seed: {point: ids for point, ids in run.ids.items()
                      if point[0] == channel and (i < 2 or point[1] in HIGH_SNRS)}
               for seed, run in runs.items()}
        errors = {seed: {point: run.errors[point] for point in ids[seed]} for seed, run in runs.items()}
        rng_seed = BOOTSTRAP_SEED if i == 0 else np.random.SeedSequence(BOOTSTRAP_SEED, spawn_key=(i,))
        for seed, points in compare.bootstrap_counts(ids, errors, replicates, seed=rng_seed).items():
            draws[seed].update(points)
    return draws


def _effect(point, draws):
    lo, hi = map(float, point)
    ci_lo = compare.percentile_bound(draws[:, 0], 2.5, "lower")
    ci_hi = compare.percentile_bound(draws[:, 1], 97.5, "higher")
    return {"delta": lo if lo == hi else None, "delta_lo": lo, "delta_hi": hi,
            "ci_lo": ci_lo, "ci_hi": ci_hi, "censored": bool(np.isinf([lo, hi, ci_lo, ci_hi]).any())}


def _bounds(values):
    return np.stack((values, values), axis=-1)


def _recovery(values, kinds, draws, draw_kinds, *, tolerance=0., return_draws=False):
    """Inputs are in B0, B1, X order, with replicates on the leading draw axis."""
    actual = compare.x10_bounds(values, kinds)
    sampled = compare.x10_bounds(draws, draw_kinds)
    numerator = _effect(compare.difference_bounds(actual[0], actual[2]),
                        compare.difference_bounds(sampled[:, 0], sampled[:, 2]))
    denominator = _effect(compare.difference_bounds(actual[0], actual[1]),
                          compare.difference_bounds(sampled[:, 0], sampled[:, 1]))
    den = draws[:, 0] - draws[:, 1]
    exact = (draw_kinds == "exact").all(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = 100 * ((draws[:, 0] - draws[:, 2]) / den)
    finite = exact & np.isfinite(ratios) & (np.abs(den) > tolerance)
    fraction = float(finite.mean())
    reasons = []
    point_den = values[0] - values[1]
    if (kinds != "exact").any():
        reasons.append("point crossing censored")
    elif abs(point_den) <= tolerance:
        reasons.append("point denominator is zero" if tolerance == 0 else "point denominator is near zero")
    if denominator["ci_lo"] <= tolerance:
        reasons.append("paired denominator interval is not strictly positive" if tolerance == 0
                       else "paired denominator interval reaches or falls below the near-zero tolerance")
    if fraction < .99:
        reasons.append("fewer than 99% finite replicates")
    if reasons:
        ratio = lo = hi = "NA"
    else:
        ratio = 100 * (values[0] - values[2]) / point_den
        lo, hi = map(float, np.percentile(ratios[finite], [2.5, 97.5]))
    result = {"recovery_pct": ratio, "recovery_pct_ci_lo": lo, "recovery_pct_ci_hi": hi,
            "na_reason": ", ".join(reasons), "finite_replicate_fraction": fraction,
            "joint_exact_fraction": float(exact.mean()), "zero_denominator_fraction": float((exact & (den == 0)).mean()),
            **{f"{name}_{key}": result[key] for name, result in (("numerator", numerator), ("denominator", denominator))
               for key in ("delta", "delta_lo", "delta_hi", "ci_lo", "ci_hi")}}
    if return_draws:
        return result, np.where(finite & (not reasons), ratios, np.nan)
    return result


def _counts(run, sampled, points, ue):
    frames = np.array([len(run.ids[point]) for point in points])
    actual = np.stack([run.errors[point].sum(axis=1) for point in points], axis=-1)
    draws = np.stack([sampled[point] for point in points], axis=-1)
    if ue is None:
        return actual.sum(axis=1), draws.sum(axis=2), frames * run.layout["num_tx"]
    return actual[:, ue], draws[:, :, ue], frames


def summarize(runs, sampled):
    """Compute each crossing once per seed, label and replicate, then share it across effects."""
    tables = {filename: [] for filename in ("x10", "high_snr_average", "paired_differences", "recovery", "ood",
                                            "two_repeats", "curves")}
    for seed, run in runs.items():
        arm = {name: i for i, name in enumerate(run.names)}
        for point in run.points:
            tables["curves"].extend(run.rows[point])
        for label in ue_labels(run.layout["ue_table"]):
            common = {"seed": seed, **label}
            point_bounds, draw_bounds, high_point, high_draws = {}, {}, {}, {}
            for channel in CHANNELS:
                points = sorted(point for point in sampled[seed] if point[0] == channel)
                if channel != "double-tdl":
                    snrs = [snr for _, snr in points]
                    actual, draws, frames = _counts(run, sampled[seed], points, label["ue"])
                    values, kinds = compare.x10(snrs, actual, frames)
                    sample_values, sample_kinds = compare.x10(snrs, draws, frames)
                    bounds = point_bounds[channel] = compare.x10_bounds(values, kinds)
                    draw_bounds[channel] = compare.x10_bounds(sample_values, sample_kinds)
                    for name, i in arm.items():
                        lo, hi = bounds[i]
                        tables["x10"].append(dict(common, channel=channel, receiver=name, x10=float(values[i]),
                                                  kind=str(kinds[i]), x10_lo=float(lo), x10_hi=float(hi)))
                    for name in RECOVERY:
                        indices = [arm[B0], arm["b1"], arm[name]]
                        result = _recovery(values[indices], kinds[indices], sample_values[:, indices],
                                           sample_kinds[:, indices])
                        tables["recovery"].append(dict(common, channel=channel, receiver=name, **result))

            # Use the same high-SNR points for both sides of the Double-TDL contrast.
            high_snrs = sorted(snr for channel, snr in sampled[seed] if channel == "double-tdl")
            for channel in ("tdl-a", "double-tdl"):
                actual, draws, frames = _counts(run, sampled[seed], [(channel, snr) for snr in high_snrs], label["ue"])
                high_point[channel] = (actual / frames).mean(axis=-1)
                high_draws[channel] = (draws / frames).mean(axis=-1)
            for name, i in arm.items():
                lo, hi = np.percentile(high_draws["double-tdl"][:, i], [2.5, 97.5])
                tables["high_snr_average"].append(dict(common, channel="double-tdl", receiver=name,
                                                      points=len(high_snrs), mean_bler=float(high_point["double-tdl"][i]),
                                                      ci_lo=float(lo), ci_hi=float(hi)))
            point_bounds["double-tdl"] = _bounds(high_point["double-tdl"])
            draw_bounds["double-tdl"] = _bounds(high_draws["double-tdl"])
            for channel in CHANNELS:
                metric = "mean BLER" if channel == "double-tdl" else "x10 (dB)"
                for group, pairs in COMPARISONS.items():
                    for a, b in pairs:
                        i, j = arm[a], arm[b]
                        effect = _effect(compare.difference_bounds(point_bounds[channel][i], point_bounds[channel][j]),
                                         compare.difference_bounds(draw_bounds[channel][:, i], draw_bounds[channel][:, j]))
                        tables["paired_differences"].append(dict(common, channel=channel, metric=metric,
                                                                 group=group, a=a, b=b, **effect))

            j = arm[ROBUST]
            for name in OOD_ARMS:
                i = arm[name]
                c = compare.difference_bounds(point_bounds["tdl-c300"][i], point_bounds["tdl-c300"][j])
                a = compare.difference_bounds(point_bounds["tdl-a"][i], point_bounds["tdl-a"][j])
                c_draws = compare.difference_bounds(draw_bounds["tdl-c300"][:, i], draw_bounds["tdl-c300"][:, j])
                a_draws = compare.difference_bounds(draw_bounds["tdl-a"][:, i], draw_bounds["tdl-a"][:, j])
                # Censoring bounds may be unbounded on either side of both within-scene contrasts.
                effect = _effect(compare.difference_bounds(c, a), compare.difference_bounds(c_draws, a_draws))
                tables["ood"].append(dict(common, channel="tdl-c300", metric="x10 (dB)", a=name, b=ROBUST, **effect))
                d = ((high_point["double-tdl"][i] - high_point["double-tdl"][j])
                     - (high_point["tdl-a"][i] - high_point["tdl-a"][j]))
                draws = ((high_draws["double-tdl"][:, i] - high_draws["double-tdl"][:, j])
                         - (high_draws["tdl-a"][:, i] - high_draws["tdl-a"][:, j]))
                tables["ood"].append(dict(common, channel="double-tdl", metric="mean BLER", a=name, b=ROBUST,
                                          **_effect(_bounds(d), _bounds(draws))))

    groups = defaultdict(list)
    keys = ("channel", "metric", "a", "b", "ue", "port", "rnti")
    for table in ("paired_differences", "ood"):
        for row in tables[table]:
            groups[(row.get("group", "Q3 relative degradation"), *(row[key] for key in keys))].append(row)
    for (group, *values), rows in groups.items():
        tables["two_repeats"].append(dict(zip(keys, values, strict=True), group=group,
                                         two_repeats_detected=compare.two_repeats_detected(rows)))
    return tables


def _training_tables(md_checks, topology, runs, stats_digest, *, smoke):
    training, migration, diagnostics, hashes = [], [], [], {}
    artifacts = {}
    stats = _stats_path(topology)
    with np.load(shards.verify_file(stats.parent, stats.name, stats_digest), allow_pickle=False) as data:
        reference = data["R_f"]
    seen = set()
    for path in md_checks:
        manifest = shards.read_json(path / "manifest.json")
        _check_mode(manifest, smoke)
        seed, variant = manifest["training_seed"], manifest["variant"]
        if (seed not in SEEDS or variant not in ("cal", "pdp", "cnn") or (seed, variant) in seen
                or manifest["topology"] != topology or manifest["status"] != "completed"
                or manifest["step"] != (1 if smoke else 40000)
                or manifest["formal_training"] is not (not smoke)
                or manifest["last_checkpoint_sha256"] != runs[seed].manifest["receivers"][f"md-{variant}"]["sha256"]):
            raise ValueError(f"MD training check identity differs: {path}")
        seen.add((seed, variant))
        hashes[f"{variant}/{seed}"] = {"manifest.json": shards.sha256(path / "manifest.json")}
        common = {"seed": seed, "variant": variant}
        training.append(dict(common, passed=manifest["bce_check_passed"], reason=manifest.get("bce_check_failure", ""),
                             **{key: manifest[key] for key in ("mapper_bce_initial", "mapper_bce_final",
                                                               "mapper_bce_tolerance")}))
        if variant in ("pdp", "cnn"):
            check = manifest["kbest_validation"]
            migration.append(dict(common, ue=None, **{key: check[key] for key in (
                "frames", "mapper_bce", "mapper_ber", "llr_saturation_rate")}))
            migration.extend(dict(common, **{key: row[key] for key in ("ue", "port", "rnti", "frames", "mapper_ber")})
                             for row in check["per_ue"])
        if variant == "pdp":
            record = manifest["pdp"]
            pdp = shards.load_npz(shards.verify_file(path, record["path"], record["sha256"]))
            covariance = pdp["R_f"]
            if (covariance.shape != reference.shape or not np.isfinite(covariance).all()
                    or pdp["power"].shape != (64,) or pdp["delays_s"].shape != (64,)):
                raise ValueError("Learned PDP or effective covariance layout differs")
            hashes[f"{variant}/{seed}"][record["path"]] = record["sha256"]
            filename = f"pdp_seed_{seed}.npz"
            artifacts[filename] = pdp | {"tdl_a_R_f": reference}
            diagnostics.append(dict(common, artifact=filename,
                                    covariance_rmse=float(np.sqrt(np.mean(np.abs(covariance - reference) ** 2))),
                                    **{key: record[key] for key in ("delay_mean_s", "delay_second_moment_s2",
                                                                    "channel_mse_data_re_initial",
                                                                    "channel_mse_data_re_final")}))
    if md_checks and seen != {(seed, variant) for seed in SEEDS for variant in ("cal", "pdp", "cnn")}:
        raise ValueError("Provide all six MD training checks")
    return {"md_training": training, "md_kbest_validation": migration, "pdp_diagnostics": diagnostics}, hashes, artifacts


def _value(number):
    if number is None:
        return "NA"
    return f"{number:.5g}" if isinstance(number, (float, int)) else str(number)


def _interval(lo, hi):
    return f"[{_value(lo)}, {_value(hi)}]"


def _delta(row):
    bounds = _value(row["delta"]) if row["delta"] is not None else _interval(row["delta_lo"], row["delta_hi"])
    return f"{bounds} {_interval(row['ci_lo'], row['ci_hi'])}"


def _readme(topology, tables, *, smoke, replicates):
    marker = " · diagnostic smoke run" if smoke else ""
    description = ("One UE uses the TDL-B link (100 ns, 400 Hz)." if topology == "u1r4" else
                   "UE0 uses TDL-B (100 ns, 400 Hz) and UE1 uses TDL-C (300 ns, 100 Hz).")
    lines = [f"# B-stage model-driven detection · {topology}{marker}", "",
             "Eight classical arms and MD-PDP-init matched across training seeds in every count and per-frame flag.",
             "Overall BLER pools UE transport blocks at each SNR before computing metrics.",
             "B0 is LS + LMMSE. Robust and TDL-A statistics arms use Sionna f-t CE. Genie supplies ideal CSI "
             "to the specified detector and BP20. K-best uses all 4^U candidates and max-log.", "",
             "TDL-C300 represents low-speed delay-profile mismatch. Double-TDL represents joint mismatch. " + description,
             "The statistics prior comes from TDL-A calibration. Both topologies share the UE0 calibration samples.",
             "B1 and NRX reuse the M5 40,000-step weights. NRX retains the original M5 training budget.", "",
             f"The bootstrap uses {replicates} frame resamples per point. All arms, UEs and training seeds share "
             "indices within each point. TDL-A uses NumPy default_rng(20261204). TDL-C300 and Double-TDL use "
             "independent child seed sequences with spawn keys (1,) and (2,). Intervals describe uncertainty "
             "over the test frames for these weights.", "",
             "- [Sustained x10 for TDL-A and TDL-C300](x10.csv) with exact, left-censored (le) and right-censored (gt) results",
             "- [Double-TDL high-SNR average](high_snr_average.csv) with bootstrap intervals and [all counts and curves](curves.csv)",
             "- [Per-UE Q1 and Q2 differences](paired_differences.csv), [recovery](recovery.csv), and [Q3](ood.csv)",
             "- [Agreement across training seeds](two_repeats.csv). Both intervals must exclude zero in the same direction.",
             ""]
    if smoke:
        lines += ["High-SNR smoke summaries average the selected 6–10 dB points in both scenes.", ""]
    else:
        lines += ["High-SNR summaries average the nine equally weighted Es/N0 points from 6 to 10 dB.", ""]
    if tables["md_training"]:
        lines += ["## MD training checks", "",
                  "[BCE checks](md_training.csv) · [K-best validation](md_kbest_validation.csv) · "
                  "[PDP diagnostics and effective covariance artifacts](pdp_diagnostics.csv)", ""]
        for row in tables["md_training"]:
            if not row["passed"]:
                lines.append(f"- MD-{row['variant'].upper()}, seed {row['seed']} **failed** the BCE check. {row['reason']}.")
        lines.append("")
    for heading, table in (("Q1 and Q2 paired differences", "paired_differences"), ("Q3 relative degradation", "ood")):
        lines += [f"## {heading}", "",
                  "Values show the effect and its 95% interval. BLER differences are absolute proportions.",
                  ""]
        if table == "ood":
            lines += ["Each contrast subtracts the corresponding TDL-A difference relative to robust + LMMSE.", ""]
        else:
            lines += ["A negative A − B difference favors arm A.", ""]
        lines += ["| Channel | Metric | Comparison | Seed 42 | Seed 43 |", "| --- | --- | --- | --- | --- |"]
        pairs = defaultdict(dict)
        for row in tables[table]:
            if row["ue"] is None:
                pairs[(row["channel"], row["metric"], row.get("group"), row["a"], row["b"])][row["seed"]] = _delta(row)
        for (channel, metric, group, a, b), values in pairs.items():
            comparison = f"{group} ({a} − {b})" if group else f"{a} − {b}"
            lines.append(f"| {channel} | {metric} | {comparison} | {values[42]} | {values[43]} |")
        lines.append("")
    lines += ["## Q2 x10 recovery", "",
              "The numerator is x10(B0) − x10(X) and the denominator is x10(B0) − x10(B1).",
              "Censored point crossings, a denominator interval touching or below zero, or fewer than 99% finite "
              "replicates produce NA.", "",
              "| Channel | Arm | Seed | Numerator (dB) | Denominator (dB) | Recovery % (95%) | Finite draws |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for row in tables["recovery"]:
        if row["ue"] is None:
            numerator = _interval(row["numerator_ci_lo"], row["numerator_ci_hi"])
            denominator = _interval(row["denominator_ci_lo"], row["denominator_ci_hi"])
            ratio = (f"NA ({row['na_reason']})" if row["na_reason"] else
                     f"{_value(row['recovery_pct'])} {_interval(row['recovery_pct_ci_lo'], row['recovery_pct_ci_hi'])}")
            lines.append(f"| {row['channel']} | {row['receiver']} | {row['seed']} | "
                         f"{_value(row['numerator_delta'])} {numerator} | "
                         f"{_value(row['denominator_delta'])} {denominator} | {ratio} | "
                         f"{row['finite_replicate_fraction']:.1%} |")
    return "\n".join(lines) + "\n"


def analyze(evaluations, topology, dataset, output, *, smoke=False, md_checks=()):
    evaluations = {seed: Path(directory) for seed, directory in evaluations.items()}
    dataset = Path(dataset)
    md_checks = tuple(map(Path, md_checks))
    output = output_path(output, dataset, *evaluations.values(), *md_checks)
    require_empty_output(output)
    runs, dataset_hash, index_hash, stats_digest = load_runs(evaluations, topology, dataset, smoke=smoke)
    diagnostics, md_hashes, arrays = _training_tables(md_checks, topology, runs, stats_digest, smoke=smoke)
    replicates = SMOKE_REPLICATES if smoke else REPLICATES
    tables = summarize(runs, sample_runs(runs, replicates)) | diagnostics
    with shards.empty_output(output):
        for filename, pdp in arrays.items():
            shards.save_npz(output / filename, **pdp)
        for name, rows in tables.items():
            if rows:
                write_csv(output / f"{name}.csv", [{"topology": topology, **row} for row in rows])
        (output / "README.md").write_text(_readme(topology, tables, smoke=smoke, replicates=replicates))
        result = {"status": "completed", "topology": topology, "training_seeds": list(SEEDS),
                  "formal": not smoke, "diagnostic": smoke, "dataset_sha256": dataset_hash,
                  "channel_index_sha256": index_hash, "channel_stats_sha256": stats_digest,
                  "bootstrap": {"seed": BOOTSTRAP_SEED, "replicates": replicates, "rng": "NumPy default_rng / PCG64",
                                "numpy_version": np.__version__, "unit": "whole frames within each scene and SNR",
                                "paired_over": ["receiver", "ue", "training_seed"], "percentiles": [2.5, 97.5],
                                "scene_spawn_keys": {"tdl-a": None, "tdl-c300": [1], "double-tdl": [2]},
                                "high_snr_db": sorted(snr for channel, snr in runs[42].points
                                                      if channel == "double-tdl" and snr in HIGH_SNRS)},
                  "evaluations": {seed: {name: shards.sha256(directory / name)
                                         for name in ("manifest.json", "metrics.json")}
                                  | {"per_frame": {entry["path"]: entry["sha256"]
                                                   for entry in runs[seed].manifest["per_frame"]}}
                                  for seed, directory in evaluations.items()},
                  "md_checks": md_hashes, "provenance": collect(ROOT)}
        shards.write_json(output / "manifest.json", result)
        return result


def _synthetic_inputs(root, *, smoke=True, topology="u2r4"):
    """Write the persisted analysis interfaces without generating a link or invoking a receiver."""
    from fm_receiver.channels import mu_channel_identity
    from fm_receiver.data.datasets import _system_metadata

    testset, config, _ = load_testset(ROOT / "configs/testsets" / f"b_{topology}_test.toml")
    frames = 4 if smoke else testset.frames_per_point
    users = config.system.num_tx
    stats = _stats_path(topology)
    stats_metadata = shards.read_json(stats.with_suffix(".json"))
    layout = dict(layout_version=2, num_tx=users, num_rx_ant=4, layout_id=stats_metadata["layout_id"],
                  ue_table=_json_ready([asdict(ue) for ue in config.ue_table]))
    grid = [(channel, snr) for channel in testset.channels for snr in testset.snr_db]
    smoke_snrs = {"tdl-a": {-6, 0, 6, 8, 10}, "tdl-c300": {-6, 0, 10}, "double-tdl": {6, 8, 10}}
    points = [(index, channel, snr) for index, (channel, snr) in enumerate(grid)
              if not smoke or snr in smoke_snrs[channel]]
    tb_size = 848
    settings = _json_ready(asdict(replace(testset, frames_per_point=frames)))
    flags = {"diagnostic": smoke, "formal": not smoke}
    point_records, shard_records, reads = [], [], []
    for index, channel, snr in points:
        ci, si = divmod(index, len(testset.snr_db))
        point = {"channel": channel, "snr_db": snr}
        point_records.append(dict(point, seed=testset.seed_base + ci * testset.channel_seed_stride + si,
                                  first_frame_id=index * frames))
        csi = {"path": f"channels/{index:06d}.npz", "sha256": "a" * 64,
               "first_frame_id": index * frames, "last_frame_id": (index + 1) * frames - 1}
        shard_records.append(dict(point, frames=frames, observations=f"{index:06d}.obs.npz",
                                  observation_sha256="b" * 64, csi=csi))
        reads.append(dict(point, shards=[dict(csi, frames=frames, observation_sha256="b" * 64)]))
    dataset = root / "dataset"
    layout_file = dataset / "layout.npz"
    shards.save_npz(layout_file, fixture=np.array([1]))
    system_config = _system_metadata(config, "cpu")
    dataset_manifest = dict(layout, schema_version=shards.MU_SCHEMA, status="completed", testset=settings,
                            system_config=system_config, frames=len(points) * frames, points=point_records,
                            shards=shard_records, layout_file=layout_file.name, layout_sha256=shards.sha256(layout_file),
                            layout=dict(layout, tb_size=tb_size, num_ofdm_symbols=14, fft_size=48, num_coded_bits=1248),
                            identity=dict(kind="test", layout=layout, system_config=system_config, testset=settings,
                                          frames=len(points) * frames, points=[[c, s] for _, c, s in points],
                                          channel_model=mu_channel_identity(config.tdl, users, scenarios=CHANNELS)),
                            **flags)
    index_path = dataset / shards.CHANNEL_INDEX_PATH
    shards.write_json(index_path, shards.channel_index(dataset_manifest))
    index_hash = shards.sha256(index_path)
    dataset_manifest["channel_index"] = {"path": shards.CHANNEL_INDEX_PATH, "sha256": index_hash}
    shards.write_json(dataset / "manifest.json", dataset_manifest)
    paired = {"dataset_sha256": shards.sha256(dataset / "manifest.json"), "channel_index_sha256": index_hash,
              "perfect_csi": True}
    evaluations = {}
    for seed in SEEDS:
        directory = evaluations[seed] = root / str(seed)
        columns = {"topology": topology, "training_seed": seed}
        records = {name: dict(record) for name, record in RECEIVERS.items()}
        for name in records:
            if name.startswith("stats-"):
                records[name]["stats_sha256"] = stats_metadata["sha256"]
            if name not in INVARIANTS:
                records[name]["sha256"] = shards.fingerprint([seed, name.removesuffix("-kbest")])
        rows, entries = [], []
        for index, channel, snr in points:
            point = {"channel": channel, "snr_db": snr, "frames": frames}
            arrays = {"frame_ids": np.arange(index * frames, (index + 1) * frames, dtype=np.int64)}
            digests = {"input_sha256": shards.fingerprint(["input", index]),
                       "observation_sha256": shards.fingerprint(["observation", index])}
            for name in records:
                if name == "genie-lmmse":
                    fractions = (0., 1.)
                elif (name == STATS and snr in (6, 8)) or channel == "double-tdl":
                    fractions = (.25, .5)
                else:
                    threshold = {"b1": 0, "md-pdp": 6, "md-cnn": 6, ROBUST: 6}.get(name, 8)
                    fractions = (.5, .25) if snr < threshold else (0., 0.)
                errors = np.arange(frames)[:, None] < np.asarray(fractions[:users]) * frames
                arrays.update({f"{name}/tb_error": errors, f"{name}/crc_ok": ~errors,
                               f"{name}/bit_errors": errors.astype(np.int32)})
                for label in ue_labels(layout["ue_table"]):
                    ue = label["ue"]
                    blocks = frames * users if ue is None else frames
                    count = int(errors.sum() if ue is None else errors[:, ue].sum())
                    row = dict(point, **columns, **label, **digests, receiver=name, kind=records[name]["kind"],
                               total_blocks=blocks, total_bits=blocks * tb_size, block_errors=count,
                               bit_errors=count, crc_failures=count, bler=count / blocks, ber=count / (blocks * tb_size))
                    if ue is None:
                        row["frame_block_error_histogram"] = np.bincount(errors.sum(axis=1), minlength=users + 1).tolist()
                    rows.append(row)
            filename = f"{index:06d}.npz"
            shards.save_npz(directory / filename, **arrays)
            entries.append(dict(point, **digests, path=filename, sha256=shards.sha256(directory / filename)))
        shards.write_json(directory / "metrics.json", rows)
        shards.write_json(directory / "manifest.json", {
            **layout, **flags, **paired, "status": "completed", "paired_observations": True,
            "channel_reads": reads, "receivers": records, "evaluation": {"stop": "fixed"},
            "identity": {**layout, **paired, "receiver_order": list(records), "receivers": records,
                         "columns": columns, "points": [[c, s] for _, c, s in points]},
            "tb_size": tb_size, "rows": len(rows), "points": [{k: e[k] for k in ("channel", "snr_db", "frames")}
                                                             for e in entries],
            "per_frame": entries,
        })
    return evaluations, dataset


def self_test():
    import csv

    with TemporaryDirectory(prefix="b-self-test-", dir=ROOT / ".cache/tmp") as temporary:
        root = Path(temporary)
        evaluations, dataset = _synthetic_inputs(root)
        output = root / "analysis"
        analyze(evaluations, "u2r4", dataset, output, smoke=True)
        with (output / "x10.csv").open() as stream:
            crossings = {(row["receiver"], row["ue"]): row["kind"] for row in csv.DictReader(stream)
                         if row["channel"] == "tdl-a"}
        assert crossings["genie-lmmse", "0"] == "le" and crossings["genie-lmmse", "1"] == "gt"
        with (output / "paired_differences.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == 414 and any(row["delta_hi"] == "inf" for row in rows)

        # Equal frame patterns in two scenes still have independently sampled counts.
        runs, *_ = load_runs(evaluations, "u2r4", dataset, smoke=True)
        draws = sample_runs(runs, SMOKE_REPLICATES)
        name = runs[42].names.index(STATS)
        for index, channel in enumerate(CHANNELS):
            seed = BOOTSTRAP_SEED if index == 0 else np.random.SeedSequence(BOOTSTRAP_SEED, spawn_key=(index,))
            rng = np.random.default_rng(seed)
            for point in sorted(p for p in draws[42] if p[0] == channel):
                indices = rng.integers(4, size=(SMOKE_REPLICATES, 4))
                expected = runs[42].errors[point][name][indices].sum(axis=1)
                for training_seed in SEEDS:
                    np.testing.assert_array_equal(draws[training_seed][point][:, name], expected)
        assert not np.array_equal(draws[42]["tdl-a", 6][:, name], draws[42]["double-tdl", 6][:, name])

        values = np.array([2., 2. - 1e-8, 1.])
        cases = np.tile(values, (2000, 1))
        kinds = np.full(3, "exact")
        draw_kinds = np.tile(kinds, (len(cases), 1))
        cases[:100, 1] = 2. + 1e-8
        recovery = _recovery(values, kinds, cases, draw_kinds)
        assert recovery["recovery_pct"] == "NA" and "denominator interval" in recovery["na_reason"]
        cases[:, 1] = 1.5
        values[1] = 1.5
        recovery = _recovery(values, kinds, cases, draw_kinds)
        assert recovery["recovery_pct"] == 200 and recovery["recovery_pct_ci_lo"] == 200
        cases[:, 2] = values[2] = 2.5
        assert _recovery(values, kinds, cases, draw_kinds)["recovery_pct"] == -100
        draw_kinds[:21, 2] = "gt"
        recovery = _recovery(values, kinds, cases, draw_kinds)
        assert recovery["recovery_pct"] == "NA" and recovery["finite_replicate_fraction"] == .9895

        with np.testing.assert_raises_regex(ValueError, "rejects diagnostic"):
            load_runs(evaluations, "u2r4", dataset, smoke=False)
        manifest_path = evaluations[43] / "manifest.json"
        original = manifest_path.read_bytes()
        manifest = shards.read_json(manifest_path)
        manifest["ue_table"].reverse()
        manifest["identity"]["ue_table"].reverse()
        shards.write_json(manifest_path, manifest)
        with np.testing.assert_raises_regex(ValueError, "ordered UE"):
            load_runs(evaluations, "u2r4", dataset, smoke=True)
        manifest_path.write_bytes(original)
        manifest = shards.read_json(manifest_path)
        manifest["channel_index_sha256"] = "0" * 64
        shards.write_json(manifest_path, manifest)
        with np.testing.assert_raises_regex(ValueError, "Genie channel index hash"):
            load_runs(evaluations, "u2r4", dataset, smoke=True)
        manifest_path.write_bytes(original)
        manifest = shards.read_json(manifest_path)
        first = manifest["per_frame"][0]
        frame_path = evaluations[43] / first["path"]
        arrays = shards.load_npz(frame_path)
        rolled = {key: np.roll(value, 1, axis=0) if key.startswith(B0 + "/") else value
                  for key, value in arrays.items()}
        for changed, message in ((dict(arrays, frame_ids=arrays["frame_ids"][::-1]), "frame IDs"),
                                 (rolled, "Classical receiver per-frame")):
            shards.save_npz(frame_path, **changed)
            first["sha256"] = shards.sha256(frame_path)
            shards.write_json(manifest_path, manifest)
            with np.testing.assert_raises_regex(ValueError, message):
                load_runs(evaluations, "u2r4", dataset, smoke=True)
    print("B analysis self-test passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topology", choices=TOPOLOGIES)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--eval-42", type=Path)
    parser.add_argument("--eval-43", type=Path)
    parser.add_argument("--md-check", action="append", type=Path, default=[])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    prepare_cache(ROOT)
    if args.self_test:
        self_test()
        return
    if any(value is None for value in (args.topology, args.dataset, args.eval_42, args.eval_43, args.output)):
        parser.error("Provide --topology, --dataset, --eval-42, --eval-43 and --output")
    try:
        analyze({42: args.eval_42, 43: args.eval_43}, args.topology, args.dataset, args.output,
                smoke=args.smoke, md_checks=args.md_check)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
