#!/usr/bin/env python3
"""Analyze the paired M5 evaluations for one topology on CPU."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from fm_receiver.config import load_testset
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
CLASSICAL = ("b0", "kbest", "ep")
RECEIVERS = (*CLASSICAL, "b1", "nrx")
COMPARISONS = {f"{a}_minus_{b}": ((a, b),) for a, b in (
    ("kbest", "b0"), ("ep", "b0"), ("b1", "b0"), ("nrx", "b0"), ("b1", "nrx"), ("b1", "kbest"))}
REPLICATES = 2000
SMOKE_REPLICATES = 100
BOOTSTRAP_SEED = 20261203


def load_runs(evaluations, topology, testset, config, *, smoke):
    if set(evaluations) != set(SEEDS):
        raise ValueError("Provide evaluations for seeds 42 and 43")
    for directory in evaluations.values():
        manifest = shards.read_json(directory / "manifest.json")
        diagnostic = manifest.get("diagnostic") is True or manifest.get("formal") is False
        if diagnostic != smoke:
            raise ValueError("Formal analysis rejects diagnostic artifacts; --smoke requires diagnostic inputs")
    runs = compare.load_mu_evaluations({seed: evaluations[seed] for seed in SEEDS},
                                      invariant_receivers=CLASSICAL)
    ue_table = json.loads(json.dumps([asdict(ue) for ue in config.ue_table]))
    system = config.system
    grid = [(channel, snr) for channel in testset.channels for snr in testset.snr_db]
    for seed, run in runs.items():
        columns = {"topology": topology, "training_seed": seed}
        if ((run.layout["num_tx"], run.layout["num_rx_ant"]) != (system.num_tx, system.num_rx_ant)
                or run.layout["ue_table"] != ue_table):
            raise ValueError(f"Evaluation topology or ordered UE table differs for seed {seed}")
        if run.manifest["evaluation"]["stop"] != "fixed":
            raise ValueError(f"Expected fixed evaluation for seed {seed}")
        if (set(run.names) != set(RECEIVERS)
                or any(run.manifest["receivers"][name].get("kind") != name for name in RECEIVERS)):
            raise ValueError(f"Unexpected M5 receivers for seed {seed}")
        if (any(run.manifest["identity"]["columns"].get(key) != value for key, value in columns.items())
                or any(row.get(key) != value for rows in run.rows.values() for row in rows
                       for key, value in columns.items())):
            raise ValueError(f"Evaluation topology or training_seed columns differ for seed {seed}")
        if smoke:
            if (not run.points.keys() <= set(grid) or len(set(run.points.values())) != 1
                    or not any(channel == "tdl-a" for channel, _ in run.points)
                    or not any(channel == "double-tdl" and snr >= 6 for channel, snr in run.points)):
                raise ValueError("Smoke analysis needs a fixed-size subset covering TDL-A and high-SNR Double-TDL")
        else:
            frames = testset.frames_per_point
            if run.points != dict.fromkeys(grid, frames):
                raise ValueError(f"Expected the formal 33-point grid per channel and {frames} frames per point")
            for index, point in enumerate(grid):
                if not np.array_equal(run.ids[point], np.arange(index * frames, (index + 1) * frames)):
                    raise ValueError(f"Unexpected formal testset frame IDs at {point}, seed {seed}")
    return runs


def high_snr_average(runs, sampled, points, channel):
    """Use the same frame clusters for all UEs and receivers within a point."""
    averages, originals = [], []
    for seed, run in runs.items():
        users = run.layout["num_tx"]
        labels = ue_labels(run.layout["ue_table"])
        for point in points:
            originals.extend({"seed": seed, **{key: row[key] for key in (
                "receiver", "snr_db", "ue", "port", "rnti", "frames", "total_blocks", "block_errors", "bler")},
                "channel": channel} for row in run.rows[point])
        expected = {(row["receiver"], row["ue"], point): row["bler"]
                    for point in points for row in run.rows[point]}
        draws = np.stack([sampled[seed][point] / len(run.ids[point]) for point in points]).mean(axis=0)
        for i, name in enumerate(run.names):
            for label in labels:
                ue = label["ue"]
                values = draws[:, i, :].sum(axis=-1) / users if ue is None else draws[:, i, ue]
                lo, hi = np.percentile(values, [2.5, 97.5])
                averages.append({"seed": seed, "channel": channel, "receiver": name, **label,
                                 "points": len(points),
                                 "mean_bler": float(np.mean([expected[name, ue, point] for point in points])),
                                 "ci_lo": float(lo), "ci_hi": float(hi)})
    return averages, originals


def analyze(evaluations, topology, output, *, smoke=False):
    output = output_path(output, *evaluations.values())
    require_empty_output(output)
    testset, config, _ = load_testset(ROOT / "configs/testsets" / f"mu_{topology}_test.toml")
    runs = load_runs(evaluations, topology, testset, config, smoke=smoke)
    high_points = sorted(point for point in runs[42].points if point[0] == "double-tdl" and point[1] >= 6)
    selected = [point for point in runs[42].points if point[0] == "tdl-a"] + high_points
    replicates = SMOKE_REPLICATES if smoke else REPLICATES
    sampled = compare.bootstrap_counts(
        {seed: {point: run.ids[point] for point in selected} for seed, run in runs.items()},
        {seed: {point: run.errors[point] for point in selected} for seed, run in runs.items()},
        replicates, seed=BOOTSTRAP_SEED,
    )
    crossings, differences = compare.summarize_mu_evaluations(runs, sampled, COMPARISONS, channels=("tdl-a",))
    tables = compare.comparison_tables(COMPARISONS, differences, SEEDS, ("tdl-a",))
    repeats = [{"effect": effect, "channel": group["channel"], "a": group["a"], "b": group["b"],
                "ue": group["ue"], "two_repeats_detected": compare.two_repeats_detected(group["rows"])}
               for effect, groups in tables.items() for group in groups]
    channel = "TDL-B" if topology == "u1r4" else "Double-TDL"
    averages, originals = high_snr_average(runs, sampled, high_points, channel)
    title = f"# M5 MU baseline · {topology}"
    if smoke:
        title += " · diagnostic smoke run"
    readme = f"""{title}

B0, K-best and EP matched across seeds in every validated count and per-frame flag.

- [TDL-A sustained 10% BLER crossings](x10.csv) with exact, left-censored (`le`) and right-censored (`gt`) results.
- [Six paired x10 differences](paired_x10.csv) in dB with 95% intervals and unbounded endpoints recorded as `-inf` or `inf`.
- [Agreement across training seeds](two_repeats.csv). Detection requires both intervals to exclude zero in the same direction.
- [{channel} 6–10 dB high-SNR interval average](high_snr_average.csv) and [individual points](high_snr_points.csv).

The bootstrap uses {replicates} replicates and NumPy seed {BOOTSTRAP_SEED}. Each point is sampled independently,
with shared frame draws across receivers, UEs and training seeds. Intervals describe uncertainty over the shared
test frames for these trained weights. Overall BLER pools all UE TBs before computing x10 and averages.

The channel uses per-frame, per-link normalization and a frequency response held constant within each OFDM
symbol. The SNR axis is data-symbol Es/N0. TDL-B uses 100 ns delay spread and 400 Hz Doppler.
"""
    if topology == "u2r4":
        readme += "Double-TDL adds a second link using TDL-C with 300 ns delay spread and 100 Hz Doppler.\n"
    readme += ("Limited tracking with one DMRS symbol is a possible explanation for the high-SNR behavior. "
               "The experiment held the DMRS symbol count fixed.\n")
    with shards.empty_output(output):
        for filename, rows in (("x10.csv", crossings), ("paired_x10.csv", differences),
                               ("two_repeats.csv", repeats), ("high_snr_average.csv", averages),
                               ("high_snr_points.csv", originals)):
            write_csv(output / filename, [dict(topology=topology, **row) for row in rows])
        (output / "README.md").write_text(readme)
        shards.write_json(output / "manifest.json", {
            "status": "completed", "topology": topology, "training_seeds": list(SEEDS),
            "formal": not smoke, "diagnostic": smoke, "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_replicates": replicates, "dataset_sha256": runs[42].manifest["dataset_sha256"],
            "evaluations": {seed: {name: shards.sha256(directory / name)
                                   for name in ("manifest.json", "metrics.json")}
                            for seed, directory in evaluations.items()},
            "provenance": collect(ROOT),
        })


def _synthetic_evaluations(root, *, diagnostic=True, topology="u2r4"):
    """Write internally consistent v2 files without a model or dataset export."""
    testset, config, _ = load_testset(ROOT / "configs/testsets" / f"mu_{topology}_test.toml")
    table = json.loads(json.dumps([asdict(ue) for ue in config.ue_table]))
    users = len(table)
    layout = {"layout_version": 2, "num_tx": users, "num_rx_ant": 4,
              "ue_table": table, "layout_id": "synthetic"}
    all_points = [(channel, snr) for channel in testset.channels for snr in testset.snr_db]
    smoke_points = {"tdl-a": {-6, 0, 10}, "double-tdl": {i / 2 for i in range(12, 21)}}
    frames = 20 if diagnostic else testset.frames_per_point
    tb_size = 848
    evaluations = {}
    for seed in SEEDS:
        directory = evaluations[seed] = root / str(seed)
        columns = {"topology": topology, "training_seed": seed}
        rows, points, entries = [], [], []
        for index, (channel, snr) in enumerate(all_points):
            if diagnostic and snr not in smoke_points[channel]:
                continue
            point = {"channel": channel, "snr_db": snr, "frames": frames}
            points.append(point)
            arrays = {"frame_ids": np.arange(index * frames, (index + 1) * frames, dtype=np.int64)}
            offsets = np.arange(frames)
            digests = {"input_sha256": f"input-{index}", "observation_sha256": f"obs-{index}"}
            for name in RECEIVERS:
                if channel == "tdl-a":
                    rates = (0., 1.) if name == "b1" else (0.5 if snr < 1 else 0., 0.)
                else:
                    rates = (0.25 if snr < 8 else 0.75, 0.5)
                errors = offsets[:, None] < np.asarray(rates[:users]) * frames
                arrays[f"{name}/tb_error"] = errors
                arrays[f"{name}/crc_ok"] = ~errors
                arrays[f"{name}/bit_errors"] = errors.astype(np.int32)
                histogram = np.bincount(errors.sum(axis=1), minlength=users + 1).tolist()
                for label in ue_labels(table):
                    ue = label["ue"]
                    count = int(errors.sum() if ue is None else errors[:, ue].sum())
                    blocks = frames * users if ue is None else frames
                    row = dict(point, **columns, **label, **digests, receiver=name, kind=name,
                               total_blocks=blocks, total_bits=blocks * tb_size,
                               block_errors=count, bit_errors=count, crc_failures=count,
                               bler=count / blocks, ber=count / (blocks * tb_size))
                    if ue is None:
                        row["frame_block_error_histogram"] = histogram
                    rows.append(row)
            filename = f"{index}.npz"
            shards.save_npz(directory / filename, **arrays)
            entries.append(dict(point, **digests, path=filename, sha256=shards.sha256(directory / filename)))
        shards.write_json(directory / "metrics.json", rows)
        shards.write_json(directory / "manifest.json", {
            **layout, "status": "completed", "paired_observations": True, "dataset_sha256": "synthetic-dataset",
            "receivers": {name: {"kind": name} for name in RECEIVERS}, "evaluation": {"stop": "fixed"},
            "identity": {**layout, "dataset_sha256": "synthetic-dataset", "receiver_order": list(RECEIVERS),
                         "columns": columns, "points": [[point["channel"], point["snr_db"]] for point in points]},
            "tb_size": tb_size, "rows": len(rows), "points": points, "per_frame": entries,
            "diagnostic": diagnostic, "formal": not diagnostic,
        })
    return evaluations


def self_test():
    import csv

    with TemporaryDirectory(prefix="mu-self-test-", dir=ROOT / ".cache/tmp") as temporary:
        root = Path(temporary)
        evaluations = _synthetic_evaluations(root)
        output = root / "analysis"
        analyze(evaluations, "u2r4", output, smoke=True)
        with (output / "x10.csv").open() as stream:
            crossings = {(row["receiver"], row["ue"]): row["kind"] for row in csv.DictReader(stream)}
        assert crossings["b1", "0"] == "le" and crossings["b1", "1"] == "gt"
        with (output / "paired_x10.csv").open() as stream:
            deltas = list(csv.DictReader(stream))
            assert len(deltas) == 36 and any(row["delta_hi"] == "inf" for row in deltas)
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        draws = []
        for ue0_errors in (5, 5, 5, 5, 15, 15, 15, 15, 15):
            indices = rng.integers(20, size=(SMOKE_REPLICATES, 20))
            draws.append(((indices < ue0_errors).mean(axis=1) + (indices < 10).mean(axis=1)) / 2)
        with (output / "high_snr_average.csv").open() as stream:
            row = next(csv.DictReader(stream))
            assert int(row["points"]) == 9
            np.testing.assert_allclose(float(row["mean_bler"]), (4 * .375 + 5 * .625) / 9)
            np.testing.assert_allclose([float(row["ci_lo"]), float(row["ci_hi"])],
                                       np.percentile(np.mean(draws, axis=0), [2.5, 97.5]))
        with np.testing.assert_raises_regex(ValueError, "rejects diagnostic"):
            analyze(evaluations, "u2r4", root / "formal")

        manifest_path = evaluations[43] / "manifest.json"
        manifest = shards.read_json(manifest_path)
        original = manifest_path.read_bytes()
        manifest["ue_table"].reverse()
        manifest["identity"]["ue_table"].reverse()
        shards.write_json(manifest_path, manifest)
        with np.testing.assert_raises_regex(ValueError, "ordered UE table"):
            analyze(evaluations, "u2r4", root / "permuted", smoke=True)
        manifest_path.write_bytes(original)
        manifest = shards.read_json(manifest_path)
        entry = next(entry for entry in manifest["per_frame"] if entry["channel"] == "double-tdl")
        frame_path = evaluations[43] / entry["path"]
        arrays = shards.load_npz(frame_path)
        with_frames_swapped = dict(arrays, frame_ids=arrays["frame_ids"][::-1])
        same_counts = {key: np.roll(value, 1, axis=0) if key.startswith("b0/") else value
                       for key, value in arrays.items()}
        for changed, message in ((with_frames_swapped, "frame IDs"), (same_counts, "Classical receiver per-frame")):
            shards.save_npz(frame_path, **changed)
            entry["sha256"] = shards.sha256(frame_path)
            shards.write_json(manifest_path, manifest)
            with np.testing.assert_raises_regex(ValueError, message):
                analyze(evaluations, "u2r4", root / "mismatch", smoke=True)
        assert not (root / "mismatch").exists()
    print("M5 self-test passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topology", choices=TOPOLOGIES)
    parser.add_argument("--eval-42", type=Path, help="Evaluation directory for training seed 42")
    parser.add_argument("--eval-43", type=Path, help="Evaluation directory for training seed 43")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--smoke", action="store_true", help="Run a clearly marked analysis of diagnostic evaluations")
    parser.add_argument("--self-test", action="store_true", help="Run synthetic paired-input and statistics checks")
    args = parser.parse_args()
    prepare_cache(ROOT)
    if args.self_test:
        self_test()
        return
    if any(value is None for value in (args.topology, args.eval_42, args.eval_43, args.output)):
        parser.error("Provide --topology, --eval-42, --eval-43 and --output")
    try:
        analyze({42: args.eval_42, 43: args.eval_43}, args.topology, args.output, smoke=args.smoke)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
