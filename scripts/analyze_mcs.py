#!/usr/bin/env python3
"""Analyze the frozen MCS 9 B evaluations and the MCS 9/16/22 fixed per-frame comparisons."""

import argparse
from collections import defaultdict
from dataclasses import dataclass, replace
from itertools import combinations
from pathlib import Path
import re
import sys

import numpy as np

from fm_receiver.config import load_testset
from fm_receiver.config.pusch import V2_MCS
from fm_receiver.data import shards
from fm_receiver.evaluation import compare
from fm_receiver.evaluation.artifacts import write_csv
from fm_receiver.evaluation.metrics import ue_labels
from fm_receiver.paths import output_path, require_empty_output
from fm_receiver.provenance import collect

# The job runner launches scripts in isolated Python mode.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import analyze_b as b  # noqa: E402

MCS_VALUES = (9, 16, 22)
HIGH_SNRS = {mcs: tuple(i / 2 for i in range(end - 8, end + 1))
             for mcs, end in zip(MCS_VALUES, (20, 30, 40), strict=True)}
KBEST = {9: (4, 16), 16: (16, 256), 22: (64, 256)}
BOOTSTRAP_SEED = 20261206
RECOVERY_TOLERANCE_DB = .01
FROZEN_B_SHA256 = {
    "u1r4": "bd4ef42e46941d5ae5a914eda987d312f282bda5c704b00ddd5b70b68220b4b6",
    "u2r4": "be2e1d0512e4cbedef8281f3c18af3cd06a5cad7e7bfed5c9e375cef34e9e0b3",
}
EP = {"kind": "ep", "l": 10, "beta": .9}
RECEIVERS = b.CLASSICAL | {name: b.RECEIVERS[name] for name in ("md-pdp-init", "md-pdp", "b1", "nrx")} | {"ep": EP}
INVARIANTS = (*b.INVARIANTS, "ep")
Q2 = {"Q2": (("md-pdp", "md-pdp-init"), ("md-pdp", b.B0), ("md-pdp", b.STATS),
             ("b1", "md-pdp"), ("b1", b.ANCHOR), ("nrx", b.ANCHOR), ("ep", b.B0))}
COMPARISONS = {name: pairs for name, pairs in b.Q1.items() if name != "Q1 anchors"} | Q2
DETECTOR_FIELDS = ("k", "l", "beta", "microbatch", "re_chunk", "candidate_chunk")


def _validate_evaluation(run, metadata, dataset_hash, points, spec, columns, *, mcs, smoke, prefix=False,
                         index_hash=None, reads=None):
    manifest = run.manifest
    identity = manifest["identity"]
    b._check_mode(manifest, smoke)
    layout = {key: metadata[key] for key in shards.MU_LAYOUT_FIELDS}
    pusch = shards.pusch_identity(metadata["layout"], mcs_index=mcs)
    frames = 4 if prefix else metadata["testset"]["frames_per_point"]
    rule = metadata["testset"]["evaluation"]
    if (run.layout != layout or manifest["tb_size"] != pusch["tb_size"]
            or manifest.get("pusch") != pusch or identity.get("pusch") != pusch
            or manifest["dataset_sha256"] != dataset_hash or manifest["evaluation"] != rule
            or identity.get("evaluation") != rule or rule["stop"] != "fixed"
            or identity.get("per_frame") is not True or identity.get("batch_size") != 16
            or identity.get("frames_per_point") != (4 if prefix else None)
            or list(run.points.items()) != [(point, frames) for point in points]):
        raise ValueError(f"Evaluation MCS {mcs}, layout, dataset identity, or fixed frame coverage differs")
    if reads is not None and (manifest.get("perfect_csi") is not True or identity.get("perfect_csi") is not True
                              or manifest.get("channel_index_sha256") != index_hash
                              or identity.get("channel_index_sha256") != index_hash
                              or manifest.get("channel_reads") != reads):
        raise ValueError("Evaluation genie channel reads differ from the testset")
    if (set(run.names) != spec.keys() or identity["receivers"].keys() != spec.keys()
            or identity["columns"] != columns):
        raise ValueError("Evaluation receivers or MCS/topology/seed columns differ")
    for name, expected in spec.items():
        record, committed = manifest["receivers"][name], identity["receivers"][name]
        for source in (record, committed):
            if (any(source.get(key) != value for key, value in expected.items())
                    or any(source.get(key) != expected.get(key) for key in DETECTOR_FIELDS)):
                raise ValueError(f"Receiver identity differs for {name}")
        if (record.get("sha256") != committed.get("sha256")
                or (name not in INVARIANTS and not re.fullmatch(r"[0-9a-f]{64}", record.get("sha256") or ""))):
            raise ValueError(f"Receiver checkpoint or predictions SHA256 differs for {name}")
    for point, start in points.items():
        if not np.array_equal(run.ids[point], np.arange(start, start + frames)):
            raise ValueError(f"Evaluation frame IDs differ from the testset at {point}")
        if any(row.get(key) != value for row in run.rows[point]
               for key, value in (columns | {"kind": spec[row["receiver"]]["kind"]}).items()):
            raise ValueError(f"Evaluation metric columns differ at {point}")


def load_new_runs(mcs, topology, dataset, evaluations, *, smoke):
    if set(evaluations) != set(b.SEEDS):
        raise ValueError("Provide evaluations for training seeds 42 and 43")
    for directory in evaluations.values():
        b._check_mode(shards.read_json(directory / "manifest.json"), smoke)
    testset, config, _ = load_testset(ROOT / "configs/testsets" / f"mcs{mcs}_{topology}_test.toml")
    metadata, digest, index_hash, reads = b._dataset_contract(
        dataset, testset, config, smoke=smoke, high_snrs=HIGH_SNRS[mcs])
    points = {(entry["channel"], entry["snr_db"]): entry["first_frame_id"] for entry in metadata["points"]}
    stats = ROOT / "configs/channel_stats" / f"tdl_a_100ns_3mps_mcs{mcs}_{topology}.npz"
    stats_metadata = shards.read_json(stats.with_suffix(".json"))
    stats_hash = shards.sha256(stats)
    if (stats_metadata["sha256"] != stats_hash or stats_metadata["layout_id"] != metadata["layout_id"]
            or stats_metadata.get("mcs_index") != mcs or stats_metadata.get("topology") != topology):
        raise ValueError("Channel statistics SHA256, layout, or PUSCH identity differs")
    k = KBEST[mcs][b.TOPOLOGIES.index(topology)]
    specs = {name: record | ({"k": k} if name.endswith("-kbest") else {})
             | ({"stats_sha256": stats_hash} if name.startswith("stats-") else {})
             for name, record in RECEIVERS.items()}
    runs = compare.load_mu_evaluations(evaluations, invariant_receivers=INVARIANTS)
    for seed, run in runs.items():
        _validate_evaluation(run, metadata, digest, points, specs,
                             {"mcs_index": mcs, "topology": topology, "training_seed": seed},
                             mcs=mcs, smoke=smoke, index_hash=index_hash, reads=reads)
    return runs


def _merge_ep(run, ep, *, smoke):
    """Append EP to a B evaluation using the same frozen frames and ordered UE layout."""
    if (run.layout != ep.layout or run.manifest["dataset_sha256"] != ep.manifest["dataset_sha256"]
            or "ep" in run.names or ep.names != ["ep"]
            or (not smoke and run.points != ep.points) or not ep.points.keys() <= run.points.keys()):
        raise ValueError("MCS 9 EP dataset, layout, receivers, or point coverage differs from B")
    for point, frames in ep.points.items():
        if (not np.array_equal(run.ids[point][:frames], ep.ids[point])
                or (not smoke and run.digests[point] != ep.digests[point])):
            raise ValueError(f"MCS 9 EP paired frame IDs or input digests differ at {point}")
    return replace(run, names=[*run.names, "ep"], points=ep.points, ids=ep.ids,
                   errors={point: np.concatenate((run.errors[point][:, :frames], ep.errors[point]), axis=0)
                           for point, frames in ep.points.items()})


def load_mcs9_runs(b_run, topology, ep_directory, *, smoke):
    jobs = b_run / "jobs"
    dataset = jobs / f"testset_{topology}" / "output"
    digest = FROZEN_B_SHA256[topology]
    shards.verify_file(dataset, "manifest.json", digest)
    evaluations = {seed: jobs / f"eval_{topology}_{seed}" / "output" for seed in b.SEEDS}
    runs, _, _, _ = b.load_runs(evaluations, topology, dataset, smoke=False)
    metadata = shards.read_manifest(dataset)
    ep = compare.load_mu_evaluation(ep_directory)
    points = {(entry["channel"], entry["snr_db"]): entry["first_frame_id"] for entry in metadata["points"]}
    if smoke:
        points = {point: first for point, first in points.items() if point in ep.points}
        window = {snr for channel, snr in points if channel == "double-tdl"}
        if (len(points) >= len(metadata["points"]) or not window or not window <= set(HIGH_SNRS[9])
                or not window <= {snr for channel, snr in points if channel == "tdl-a"}
                or any(sum(channel == scene for channel, _ in points) < 2 for scene in b.CHANNELS[:2])):
            raise ValueError("MCS 9 diagnostic EP needs a subset with all three scenes and matched high-SNR points")
    _validate_evaluation(ep, metadata, digest, points, {"ep": EP}, {"mcs_index": 9, "topology": topology},
                         mcs=9, smoke=smoke, prefix=smoke)
    # For the diagnostic prefix, the frozen dataset SHA and exact leading frame IDs match.
    # Full-run digests include the other 2044 frames, so only formal runs compare those digests.
    merged = {seed: _merge_ep(run, ep, smoke=smoke) for seed, run in runs.items()}
    return merged, evaluations, runs, ep


def sample_runs(runs, mcs, topology, replicates):
    sampled = {seed: {} for seed in runs}
    offset = (b.TOPOLOGIES.index(topology) * len(MCS_VALUES) + MCS_VALUES.index(mcs)) * len(b.CHANNELS)
    streams = np.random.default_rng(BOOTSTRAP_SEED).spawn(offset + len(b.CHANNELS))[offset:]
    for channel, rng in zip(b.CHANNELS, streams, strict=True):
        ids = {seed: {point: ids for point, ids in run.ids.items() if point[0] == channel
                      and (channel != "double-tdl" or point[1] >= HIGH_SNRS[mcs][0] - 1)}
               for seed, run in runs.items()}
        errors = {seed: {point: run.errors[point] for point in ids[seed]} for seed, run in runs.items()}
        for seed, points in compare.bootstrap_counts(ids, errors, replicates, seed=rng).items():
            sampled[seed].update(points)
    return sampled


@dataclass(frozen=True)
class Estimate:
    bounds: np.ndarray
    draws: np.ndarray

    @classmethod
    def exact(cls, point, draws):
        return cls(b._bounds(point), b._bounds(draws))

    def __sub__(self, other):
        if self is other:
            return self.exact(0., np.zeros(len(self.draws)))
        return Estimate(compare.difference_bounds(self.bounds, other.bounds),
                        compare.difference_bounds(self.draws, other.draws))

    def effect(self):
        # Recovery is defined only on jointly finite, uncensored replicates.
        valid = ~np.isnan(self.draws).any(axis=1)
        if not valid.any():
            return dict(delta=None, delta_lo=None, delta_hi=None, ci_lo=None, ci_hi=None, censored=False)
        return b._effect(self.bounds, self.draws[valid])


def _windows(mcs, points, *, smoke):
    high = HIGH_SNRS[mcs]
    available = set(points)
    if smoke:
        yield 0., tuple(snr for snr in high if ("double-tdl", snr) in available)
    else:
        for shift in (0., -.5, -1.):
            yield shift, tuple(snr + shift for snr in high)


def _mean_bler(run, sampled, label, channel, snrs):
    actual, draws, frames = b._counts(run, sampled, [(channel, snr) for snr in snrs], label["ue"])
    means, replicates = (actual / frames).mean(axis=-1), (draws / frames).mean(axis=-1)
    return {name: Estimate.exact(means[i], replicates[:, i]) for i, name in enumerate(run.names)}


def _q3(ood, matched, name):
    return (ood[name] - ood[b.ROBUST]) - (matched[name] - matched[b.ROBUST])


def summarize(runs, sampled, mcs, *, smoke):
    tables = {name: [] for name in ("x10", "high_snr_average", "paired_differences", "recovery", "ood",
                                   "window_sensitivity", "two_repeats")}
    cross = {}
    for seed, run in runs.items():
        arm = {name: i for i, name in enumerate(run.names)}
        for label in ue_labels(run.layout["ue_table"]):
            common = {"seed": seed, **label}
            effects = cross[seed, label["ue"]] = {}

            def record(metric, channel, name, estimate):
                effects[metric, channel, name] = estimate
                return estimate.effect()

            by_scene = {}
            for channel in b.CHANNELS[:2]:
                points = sorted(point for point in run.points if point[0] == channel)
                snrs = [snr for _, snr in points]
                actual, draws, frames = b._counts(run, sampled[seed], points, label["ue"])
                values, kinds = compare.x10(snrs, actual, frames)
                draw_values, draw_kinds = compare.x10(snrs, draws, frames)
                bounds, draw_bounds = compare.x10_bounds(values, kinds), compare.x10_bounds(draw_values, draw_kinds)
                scene = by_scene[channel] = {name: Estimate(bounds[i], draw_bounds[:, i]) for name, i in arm.items()}
                for name, i in arm.items():
                    interval = scene[name].effect()
                    tables["x10"].append(dict(common, channel=channel, receiver=name, x10=float(values[i]),
                                              kind=str(kinds[i]), x10_lo=interval["delta_lo"], x10_hi=interval["delta_hi"],
                                              ci_lo=interval["ci_lo"], ci_hi=interval["ci_hi"],
                                              censored=interval["censored"]))
                    record("delta_x10_db", channel, name, scene[name] - scene[b.B0])
                    indices = [arm[b.B0], arm["b1"], i]
                    result, ratios = b._recovery(values[indices], kinds[indices], draw_values[:, indices],
                                                 draw_kinds[:, indices], tolerance=RECOVERY_TOLERANCE_DB,
                                                 return_draws=True)
                    tables["recovery"].append(dict(common, channel=channel, receiver=name, **result))
                    value = result["recovery_pct"]
                    record("recovery_pct", channel, name, Estimate.exact(np.nan if value == "NA" else value, ratios))

            for shift, snrs in _windows(mcs, run.points, smoke=smoke):
                matched = _mean_bler(run, sampled[seed], label, "tdl-a", snrs)
                high = _mean_bler(run, sampled[seed], label, "double-tdl", snrs)
                if shift == 0.:
                    primary_high, primary_matched = high, matched
                    by_scene["double-tdl"] = high
                for name in arm:
                    window = dict(common, receiver=name, points=len(snrs), snr_min_db=snrs[0], snr_max_db=snrs[-1])
                    for channel, estimates in (("tdl-a", matched), ("double-tdl", high)):
                        if shift == 0.:
                            result = record("mean_bler", channel, name, estimates[name])
                            tables["high_snr_average"].append(dict(window, channel=channel, mean_bler=result["delta"],
                                                                   ci_lo=result["ci_lo"], ci_hi=result["ci_hi"]))
                        elif channel == "double-tdl":
                            rows = tables["window_sensitivity"]
                            for metric, estimate in (("mean BLER", high[name] - primary_high[name]),
                                                     ("Q3 relative degradation", _q3(high, matched, name)
                                                      - _q3(primary_high, primary_matched, name))):
                                rows.append(dict(window, channel=channel, metric=metric, shift_db=shift,
                                                 **estimate.effect()))

            for channel, scene in by_scene.items():
                metric = "mean BLER" if channel == "double-tdl" else "x10 (dB)"
                for group, pairs in COMPARISONS.items():
                    for a, other in pairs:
                        tables["paired_differences"].append(dict(common, channel=channel, metric=metric,
                            group=group, a=a, b=other, **(scene[a] - scene[other]).effect()))
                if channel == "tdl-a":
                    continue
                matched = primary_matched if channel == "double-tdl" else by_scene["tdl-a"]
                for name in arm:
                    result = record("relative_degradation", channel, name, _q3(scene, matched, name))
                    tables["ood"].append(dict(common, channel=channel, metric=metric, a=name, b=b.ROBUST, **result))

    groups = defaultdict(list)
    keys = ("channel", "metric", "a", "b", "ue", "port", "rnti")
    for name in ("paired_differences", "ood"):
        for row in tables[name]:
            groups[row.get("group", "Q3 relative degradation"), *(row[key] for key in keys)].append(row)
    for (group, *values), rows in groups.items():
        tables["two_repeats"].append(dict(zip(keys, values, strict=True), group=group,
                                         two_repeats_detected=compare.two_repeats_detected(rows)))
    return tables, cross


def cross_mcs_tables(results, ue_table):
    wide, contrasts = [], []
    labels = {label["ue"]: label for label in ue_labels(ue_table)}
    for seed, ue in results[9]:
        sets = {mcs: results[mcs][seed, ue] for mcs in MCS_VALUES}
        common = {"seed": seed, **labels[ue]}
        for key in sorted(set().union(*(effects.keys() for effects in sets.values()))):
            metric, channel, receiver = key
            row = dict(common, metric=metric, channel=channel, receiver=receiver)
            base = row.copy()
            available = {mcs: effects[key] for mcs, effects in sets.items() if key in effects}
            for mcs in MCS_VALUES:
                effect = available[mcs].effect() if mcs in available else {}
                for field in ("delta", "delta_lo", "delta_hi", "ci_lo", "ci_hi", "censored"):
                    value = effect.get(field)
                    row[f"mcs{mcs}_{field}"] = "NA" if value is None else value
            wide.append(row)
            for low, high in combinations(available, 2):
                # Replicate positions combine independent draws from the two MCS datasets.
                effect = (available[high] - available[low]).effect()
                contrasts.append(dict(base, mcs_a=high, mcs_b=low, **effect))
    return wide, contrasts


def mapper_rows(directory, run, mcs, seed):
    entries = run.manifest.get("mapper_metrics")
    if entries is None:
        return []
    qm = V2_MCS[mcs].qm
    labels = {(row["ue"], row["port"], row["rnti"]) for row in ue_labels(run.layout["ue_table"])[1:]}
    expected = {(name, *label, lane) for name in run.names for label in labels for lane in range(qm)}
    rows = []
    for entry, record in zip(run.manifest["per_frame"], entries, strict=True):
        if entry.get("mapper_metrics") != record:
            raise ValueError("Mapper diagnostic index differs from the per-frame index")
        point = entry["channel"], entry["snr_db"]
        document = shards.read_json(shards.verify_file(directory, record["path"], record["sha256"]))
        values = document["rows"]
        keys = {(row["receiver"], row["ue"], row["port"], row["rnti"], row["bit_lane"]) for row in values}
        bits = V2_MCS[mcs].layout["num_data_re"] * run.points[point]
        if ((document["channel"], document["snr_db"]) != point or len(values) != len(expected) or keys != expected
                or any(row["mapper_total_bits"] != bits or type(row["mapper_bit_errors"]) is not int
                       or not 0 <= row["mapper_bit_errors"] <= bits
                       or not np.isclose(row["mapper_ber"], row["mapper_bit_errors"] / bits)
                       or not np.isfinite(row["mapper_bce"]) or row["mapper_bce"] < 0 for row in values)):
            raise ValueError(f"Mapper diagnostics do not match MCS {mcs} and point {point}")
        rows.extend(dict(row, seed=seed, channel=point[0], snr_db=point[1],
                         lane_name=f'{"IQ"[row["bit_lane"] % 2]}{row["bit_lane"] // 2}') for row in values)
    return rows


def _md_training(paths, topology, loaded, *, smoke):
    checks = {}
    for directory in paths:
        manifest = shards.read_json(directory / "manifest.json")
        b._check_mode(manifest, smoke)
        mcs, seed = manifest["mcs_index"], manifest["training_seed"]
        if mcs not in (16, 22) or seed not in b.SEEDS or (mcs, seed) in checks:
            raise ValueError("Unexpected or repeated MD-PDP check MCS or seed")
        run = loaded[mcs][seed]
        if (manifest["status"] != "completed" or manifest["topology"] != topology or manifest["variant"] != "pdp"
                or manifest["step"] != (1 if smoke else 40000) or manifest["formal_training"] is not (not smoke)
                or manifest["layout_id"] != run.layout["layout_id"]
                or manifest["last_checkpoint_sha256"] != run.manifest["receivers"]["md-pdp"]["sha256"]):
            raise ValueError("MD-PDP check identity differs from the evaluated checkpoint")
        checks[mcs, seed] = dict(mcs_index=mcs, seed=seed, bce_check_passed=manifest["bce_check_passed"],
                                 mapper_bce_initial=manifest["mapper_bce_initial"],
                                 mapper_bce_final=manifest["mapper_bce_final"],
                                 reason=manifest.get("bce_check_failure", ""),
                                 sha256=shards.sha256(directory / "manifest.json"))
    if paths and set(checks) != {(mcs, seed) for mcs in (16, 22) for seed in b.SEEDS}:
        raise ValueError("Provide all four MD-PDP checks for this topology")
    return list(checks.values())


def _mcs_contracts(topology):
    rows = []
    for mcs in MCS_VALUES:
        spec = V2_MCS[mcs]
        pusch = shards.pusch_identity(spec.layout, mcs_index=mcs)
        rows.append(dict(mcs_index=mcs, qm=spec.qm, tbs=spec.tb_size, e=pusch["num_coded_bits"],
                         target_rate=pusch["target_coderate"], tbs_over_e=pusch["effective_information_coderate"],
                         effective_rate=pusch["effective_coderate_with_crc"], bg=spec.base_graph.upper(),
                         z=spec.lifting, k=KBEST[mcs][b.TOPOLOGIES.index(topology)],
                         high_snr_min_db=HIGH_SNRS[mcs][0], high_snr_max_db=HIGH_SNRS[mcs][-1]))
    return rows


def _readme(topology, tables, replicates, smoke):
    lines = [f"# Multi-MCS receiver comparison ({topology})", ""]
    if smoke:
        lines.extend(["**Diagnostic smoke run.** Four leading frames per point on a reduced grid.", ""])
    lines.extend([
        "[MCS 9 / 16 / 22 estimates](cross_mcs.csv) · [Independent cross-MCS contrasts](cross_mcs_differences.csv)",
        "",
        "| MCS | Qm | TBS/E | Target rate | TBS/E rate | (TBS+16)/E | Sionna BG/Z | K-best k | High Es/N0 (dB) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ])
    for row in tables["mcs_parameters"]:
        lines.append("| {mcs_index} | {qm} | {tbs}/{e} | {target_rate:.5f} | {tbs_over_e:.5f} | "
                     "{effective_rate:.5f} | {bg}/{z} | {k} | {high_snr_min_db:g}–{high_snr_max_db:g} |".format(**row))
    lines.extend([
        "",
        "This system comparison varies the modulation, TBS, LDPC base graph, lifting and rate matching.",
        "For base-graph selection, TS 38.212 uses payload size and the MCS-indicated target rate. "
        "Sionna's LDPC encoder uses the CRC-inclusive input length and the associated rate after rate matching. "
        "At MCS 9 those rules yield BG2 and BG1 respectively. "
        "[TS 38.212 §6.2.2](https://www.etsi.org/deliver/etsi_ts/138200_138299/138212/19.01.00_60/ts_138212v190100p.pdf#page=34)",
        "",
        f"Intervals use {replicates} whole-frame bootstrap draws per MCS, paired within each scene and SNR over "
        "receivers, UEs and training repeats. The MCS and scene streams are independent. "
        "MCS 9 uses the original B per-frame results plus one EP evaluation shared by both repeats.",
        "Δx10 is x10(X) − x10(B0), so negative values favor X. Censored crossings and differences retain their "
        "bounds. Recovery is 100 × (x10(B0) − x10(X)) / (x10(B0) − x10(B1)). The recovery table gives the "
        f"numerator, denominator and any reason for NA, including the {RECOVERY_TOLERANCE_DB:g} dB denominator tolerance.",
        "Q3 is the X − robust/LMMSE gap in the shifted scene minus the same gap in matched TDL-A. "
        "Double-TDL uses the high-SNR window mean BLER on both sides. Double-TDL changes the spectrum, delay "
        "and Doppler together.",
        "",
        "[Crossings](x10.csv) · [Q1/Q2 paired effects](paired_differences.csv) · [Recovery](recovery.csv) · "
        "[High-SNR means](high_snr_average.csv) · [Q3 degradation](ood.csv) · [Two repeats](two_repeats.csv)",
    ])
    if topology == "u1r4":
        lines.extend(["", "For u1r4 the Double-TDL scene uses only the TDL-B link."])
    else:
        lines.extend(["", "For MCS 22 u2r4, k=256 truncates the 4096-candidate constellation."])
    for name, label in (("window_sensitivity", "Window shifts"), ("mapper_lanes", "Mapper BER/BCE by UE and bit lane"),
                        ("md_training", "MD-PDP training checks")):
        if tables[name]:
            lines.extend(["", f"[{label}]({name}.csv)"])
    for row in tables["md_training"]:
        if not row["bce_check_passed"]:
            lines.append(f"- MCS {row['mcs_index']}, seed {row['seed']} failed the validation BCE check. {row['reason']}")
    return "\n".join(lines) + "\n"


def _evaluation_digests(directory, run):
    return {name: shards.sha256(directory / name) for name in ("manifest.json", "metrics.json")} | {
        "per_frame": {entry["path"]: entry["sha256"] for entry in run.manifest["per_frame"]},
        "mapper_metrics": {entry["path"]: entry["sha256"] for entry in run.manifest.get("mapper_metrics", ())},
    }


def analyze(topology, b_run, ep_directory, datasets, evaluations, output, *, smoke=False, md_checks=()):
    output = output_path(output, b_run, ep_directory, *datasets.values(), *md_checks,
                         *(path for paths in evaluations.values() for path in paths.values()))
    require_empty_output(output)
    b._check_mode(shards.read_json(ep_directory / "manifest.json"), smoke)
    mcs9, b_evaluations, b_runs, ep = load_mcs9_runs(b_run, topology, ep_directory, smoke=smoke)
    loaded = {9: mcs9, **{mcs: load_new_runs(mcs, topology, datasets[mcs], evaluations[mcs], smoke=smoke)
                         for mcs in (16, 22)}}
    ue_table = mcs9[42].layout["ue_table"]
    if (len({runs[42].manifest["dataset_sha256"] for runs in loaded.values()}) != len(MCS_VALUES)
            or any(run.layout["ue_table"] != ue_table for runs in loaded.values() for run in runs.values())):
        raise ValueError("Cross-MCS analysis needs independent datasets with the same ordered UEs")
    replicates = b.SMOKE_REPLICATES if smoke else b.REPLICATES
    tables, summaries, digests = defaultdict(list), {}, {}
    for mcs, runs in loaded.items():
        mcs_tables, summaries[mcs] = summarize(runs, sample_runs(runs, mcs, topology, replicates), mcs, smoke=smoke)
        for name, rows in mcs_tables.items():
            tables[name].extend(dict(row, mcs_index=mcs) for row in rows)
        paths, sources = (b_evaluations, b_runs) if mcs == 9 else (evaluations[mcs], runs)
        digests[mcs] = {seed: _evaluation_digests(paths[seed], run) for seed, run in sources.items()}
        for seed, run in sources.items():
            tables["mapper_lanes"].extend(dict(row, mcs_index=mcs) for row in mapper_rows(paths[seed], run, mcs, seed))
    tables["mapper_lanes"].extend(dict(row, mcs_index=9) for row in mapper_rows(ep_directory, ep, 9, None))
    tables["cross_mcs"], tables["cross_mcs_differences"] = cross_mcs_tables(summaries, ue_table)
    tables["mcs_parameters"] = _mcs_contracts(topology)
    tables["md_training"] = _md_training(md_checks, topology, loaded, smoke=smoke)
    result = {"status": "completed", "kind": "multi_mcs_analysis", "topology": topology,
              "formal": not smoke, "diagnostic": smoke, "mcs_indices": list(MCS_VALUES), "training_seeds": list(b.SEEDS),
              "dataset_sha256": {mcs: runs[42].manifest["dataset_sha256"] for mcs, runs in loaded.items()},
              "layout_id": {mcs: runs[42].layout["layout_id"] for mcs, runs in loaded.items()},
              "evaluations": digests, "ep_mcs9": _evaluation_digests(ep_directory, ep),
              "bootstrap": {"seed": BOOTSTRAP_SEED, "replicates": replicates, "rng": "NumPy default_rng / PCG64",
                            "numpy_version": np.__version__, "unit": "whole frames within each scene and SNR",
                            "independent_over": ["topology", "MCS", "channel"],
                            "paired_over": ["receiver", "UE", "training_seed"], "percentiles": [2.5, 97.5],
                            "high_snr_db": {mcs: list(next(_windows(mcs, runs[42].points, smoke=smoke))[1])
                                            for mcs, runs in loaded.items()},
                            "recovery_denominator_tolerance_db": RECOVERY_TOLERANCE_DB},
              "provenance": collect(ROOT)}
    with shards.empty_output(output):
        for name, rows in tables.items():
            if rows:
                write_csv(output / f"{name}.csv", [dict(row, topology=topology) for row in rows])
        (output / "README.md").write_text(_readme(topology, tables, replicates, smoke))
        shards.write_json(output / "manifest.json", result)
    return result


def self_test():
    from tempfile import TemporaryDirectory

    def rejects(call, message):
        try:
            call()
        except ValueError as exc:
            if message not in str(exc):
                raise
        else:
            raise AssertionError(f"Expected rejection: {message}")

    with TemporaryDirectory() as temp:
        evaluations, dataset = b._synthetic_inputs(Path(temp), smoke=True)
        runs, digest, _, _ = b.load_runs(evaluations, "u2r4", dataset, smoke=True)
        run = runs[42]
        metadata = shards.read_manifest(dataset)
        metadata["layout"].update(V2_MCS[9].layout)
        points = {(row["channel"], row["snr_db"]): row["first_frame_id"] for row in metadata["points"]}
        pusch = shards.pusch_identity(metadata["layout"])
        rule = metadata["testset"]["evaluation"]
        records = {"ep": EP}
        columns = {"mcs_index": 9, "topology": "u2r4"}
        # Build a single-arm supplement with the same IDs and digests as the B fixture.
        ep = replace(run, names=["ep"], errors={point: values[:1] for point, values in run.errors.items()},
                     rows={point: [{**row, **columns, "receiver": "ep", "kind": "ep"}
                                   for row in rows if row["receiver"] == run.names[0]]
                           for point, rows in run.rows.items()},
                     manifest={**run.manifest, "pusch": pusch, "evaluation": rule, "receivers": records,
                               "identity": {"pusch": pusch, "evaluation": rule, "receivers": records, "per_frame": True,
                                            "batch_size": 16, "columns": columns}})
        _validate_evaluation(ep, metadata, digest, points, records, columns, mcs=9, smoke=True)
        rejects(lambda: _validate_evaluation(ep, metadata, digest, points, records, columns, mcs=16, smoke=True),
                "Evaluation MCS 16")
        rejects(lambda: _validate_evaluation(ep, metadata, digest, points, records, columns, mcs=9, smoke=False),
                "rejects diagnostic artifacts")
        merged = {seed: _merge_ep(value, ep, smoke=False) for seed, value in runs.items()}
        first = next(iter(ep.points))
        rejects(lambda: _merge_ep(run, replace(ep, digests=ep.digests | {first: ("bad", "bad")}), smoke=False),
                "input digests")
        rejects(lambda: _merge_ep(run, replace(ep, manifest=ep.manifest | {"dataset_sha256": "bad"}), smoke=False),
                "dataset")
        rejects(lambda: _merge_ep(run, replace(ep, ids=ep.ids | {first: ep.ids[first] + 1}), smoke=True), "frame IDs")

        # Aggregate counts stay fixed when two frames with different errors are exchanged.
        flags = run.invariant_flags[first]["ls-lmmse/tb_error"]
        changed = run.invariant_flags | {first: run.invariant_flags[first] | {"ls-lmmse/tb_error": flags[::-1]}}
        rejects(lambda: compare._check_invariant_receivers(run, replace(runs[43], invariant_flags=changed),
                                                           43, b.INVARIANTS), "Classical receiver per-frame")
        sampled = sample_runs(merged, 9, "u2r4", 100)
        tables, effects = summarize(merged, sampled, 9, smoke=True)
        assert {row["kind"] for row in tables["x10"]} >= {"exact", "gt", "le"}
        assert any(row["censored"] for row in tables["paired_differences"])
        assert any(row["a"] == "ep" and row["b"] == b.B0 for row in tables["paired_differences"])

        test_errors = np.array([[[True], [False], [False], [False]]])
        probe_points = [(channel, 15.) for channel in b.CHANNELS]
        probe = replace(run, ids=dict.fromkeys(probe_points, np.arange(4, dtype=np.int64)),
                        errors=dict.fromkeys(probe_points, test_errors))
        single = {42: probe}
        independent = sample_runs(single, 16, "u2r4", 100)[42]
        assert all(not np.array_equal(independent[a], independent[c]) for a, c in combinations(probe_points, 2))
        other_mcs = sample_runs(single, 22, "u2r4", 100)[42]
        key = probe_points[0]
        assert not np.array_equal(independent[key], other_mcs[key])
        common = (42, None)
        metric = ("delta_x10_db", "tdl-a", "ep")
        a, c = independent[key].ravel(), other_mcs[key].ravel()
        results = {9: effects, 16: {group: {} for group in effects}, 22: {group: {} for group in effects}}
        results[16][common][metric] = Estimate.exact(1., a)
        results[22][common][metric] = Estimate.exact(2., c)
        _, diff = cross_mcs_tables(results, run.layout["ue_table"])
        row = next(row for row in diff if row["mcs_a"] == 22 and row["mcs_b"] == 16)
        assert row["delta"] == 1. and np.allclose([row["ci_lo"], row["ci_hi"]], np.percentile(c - a, [2.5, 97.5]))

    values = np.array([1., .995, .997])
    kinds = np.full(3, "exact")
    draws, draw_kinds = np.tile(values, (100, 1)), np.tile(kinds, (100, 1))
    result = b._recovery(values, kinds, draws, draw_kinds, tolerance=RECOVERY_TOLERANCE_DB)
    assert result["recovery_pct"] == "NA" and "near zero" in result["na_reason"]
    values = np.array([1., .5, .7])
    result = b._recovery(values, kinds, draws, draw_kinds, tolerance=RECOVERY_TOLERANCE_DB)
    assert result["recovery_pct"] == "NA" and result["denominator_delta"] == .5
    censored = np.array(["gt", "exact", "exact"])
    result = b._recovery(values, censored, draws, draw_kinds, tolerance=RECOVERY_TOLERANCE_DB)
    assert result["recovery_pct"] == "NA" and "censored" in result["na_reason"]
    print("Multi-MCS analysis self-test passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--topology", choices=b.TOPOLOGIES)
    parser.add_argument("--b-run", type=Path, default=ROOT / "results/runs/b_detect_formal")
    parser.add_argument("--ep-9", type=Path)
    parser.add_argument("--md-check", action="append", type=Path, default=[])
    parser.add_argument("--output", type=Path)
    for mcs in (16, 22):
        parser.add_argument(f"--dataset-{mcs}", type=Path)
        for seed in b.SEEDS:
            parser.add_argument(f"--eval-{mcs}-{seed}", type=Path)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    datasets = {mcs: getattr(args, f"dataset_{mcs}") for mcs in (16, 22)}
    evaluations = {mcs: {seed: getattr(args, f"eval_{mcs}_{seed}") for seed in b.SEEDS} for mcs in datasets}
    if not all((args.topology, args.output, args.ep_9, *datasets.values(),
                *(path for paths in evaluations.values() for path in paths.values()))):
        parser.error("Provide topology, output, MCS 9 EP, and datasets and both evaluations for MCS 16 and 22")
    try:
        analyze(args.topology, args.b_run, args.ep_9, datasets, evaluations, args.output,
                smoke=args.smoke, md_checks=args.md_check)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
