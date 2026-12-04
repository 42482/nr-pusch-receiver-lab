#!/usr/bin/env python3
"""Compare long-NRX checkpoints against frozen NRX and B1-MU on the same frames."""

import argparse
from collections import defaultdict
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

import numpy as np

from fm_receiver.config import load_experiment, load_testset
from fm_receiver.data import shards
from fm_receiver.evaluation import compare
from fm_receiver.evaluation.metrics import ue_labels
from fm_receiver.nrx import native
from fm_receiver.paths import output_path
from fm_receiver.runtime import prepare_cache

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import analyze_b as b, analyze_c as c, c2_analysis_common as common  # noqa: E402

TOPOLOGY = "u2r4"
MCS_VALUES = (9, 16, 22)
SEEDS = common.SEEDS
SELECTIONS = ("best", "anchor40k", "last")
ARMS = (*SELECTIONS, "old_nrx", "b1")
HIGH_SNRS = {mcs: tuple(i / 2 for i in range(end - 8, end + 1))
             for mcs, end in zip(MCS_VALUES, (20, 30, 40), strict=True)}
FROZEN_DATASETS = {
    9: "be2e1d0512e4cbedef8281f3c18af3cd06a5cad7e7bfed5c9e375cef34e9e0b3",
    16: "11f73938a7bc15af3975286fd8a3806000193e83920cf569108b82fdf3eeaff5",
    22: "8caece4ba014536e14cfe897c1bb9f3847a4ef2645bf55b37cd12fdfc34c6264",
}
FROZEN_EVALUATIONS = {
    9: ("9d112a61da8588b680d4967ef1b3189e70aa359a0ead2ebc7764c13b1a3255b2",
        "05a9159623a824393360d4d8ae21f3c94f4a5c810350d12cc508a5bea5c68d6a"),
    16: ("df104692bc36bf29aea86b6a97276e1ef67f70729d75a73249d0254a31165596",
         "e6fc0adb4aedffcd8f5a5cf8fd6e7f94f18c82065b06ecdce7e5cc9d219b08da"),
    22: ("fa036d74ffba4c32349ebd8110eefb5d1aa4216c2b5851c78b85cbc26d77a932",
         "1676e7642e5f0bd152b9f716d0be5bb9fffacec96ef4d4a568107fb4b727aece"),
}
COMPARISONS = {
    "primary": (("best", "old_nrx"),),
    "frozen references": (("anchor40k", "old_nrx"), ("last", "old_nrx"),
                          *((arm, "b1") for arm in (*SELECTIONS, "old_nrx"))),
    "same training trajectory": (("best", "anchor40k"), ("last", "anchor40k"), ("best", "last")),
}


def _archive(archive_root, mcs):
    name = TOPOLOGY if mcs == 9 else f"mcs{mcs}_{TOPOLOGY}"
    run = "b_detect_formal" if mcs == 9 else "multi_mcs_formal"
    jobs = archive_root / run / "jobs"
    return jobs / f"testset_{name}" / "output", jobs, name


def _checked_training(checks, mcs, *, smoke):
    experiment, _ = load_experiment(ROOT / "configs/experiments" / f"nrx_mu_long_mcs{mcs}_u2r4.toml")
    cycle = experiment.nrx_cycle
    result = {}
    for seed in SEEDS:
        record = shards.read_json(checks[seed] / "manifest.json")
        binding = {"protocol": native.CYCLE_PROTOCOL, "training_data": getattr(cycle, f"train_{seed}_sha256"),
                   "validation_data": cycle.validation_sha256}
        stop, best = record["stop_step"], record["best_step"]
        cap = native.SMOKE_CYCLE_STEPS if smoke else 200000
        anchor = native.SMOKE_CYCLE_ANCHOR if smoke else native.CYCLE_ANCHOR
        interval = 1 if smoke else 2500
        if (record.get("status") != "completed" or record.get("training_seed") != seed
                or record.get("nrx_cycle") != binding or bool(record.get("diagnostic")) != smoke
                or (record.get("formal") is False) != smoke or type(stop) is not int or type(best) is not int
                or not anchor <= stop <= cap or not 0 < best <= stop or stop % interval or best % interval
                or record.get("stop_reason") != ("step_limit" if stop == cap else "patience")
                or not np.isfinite(record["best_mapper_bce"])
                or any(record.get(key) != value for key, value in native.cycle_usage(stop).items())
                or record["checkpoints"].keys() != set(SELECTIONS)):
            raise ValueError(f"NRX cycle check differs for MCS {mcs}, seed {seed}")
        for selection, step in zip(SELECTIONS, (best, anchor, stop), strict=True):
            checkpoint = record["checkpoints"][selection]
            expected = dict(training_seed=seed, training_step=step, checkpoint_selection=selection, nrx_cycle=binding)
            if any(checkpoint.get(key) != value for key, value in expected.items()):
                raise ValueError(f"NRX cycle checkpoint identity differs for {selection}")
            _checkpoint_hashes(checkpoint, selection, step)
        result[seed] = record
    return result


def _checkpoint_hashes(record, selection, step):
    identity = record["checkpoint_identity"]
    prefix = f"{selection}/ckpt-{step}"
    hashes = identity["file_sha256"]
    parts = len(hashes) - 1
    expected = {f"{prefix}.index", *(f"{prefix}.data-{i:05d}-of-{parts:05d}" for i in range(parts))}
    if (identity["prefix"] != prefix or parts < 1 or hashes.keys() != expected
            or any(not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value) for value in hashes.values())):
        raise ValueError("NRX checkpoint file identity differs")


def _load_frozen(jobs, name, mcs, metadata, digest, points):
    runs = {}
    for seed, expected_sha in zip(SEEDS, FROZEN_EVALUATIONS[mcs], strict=True):
        path = jobs / f"eval_{name}_{seed}" / "output"
        shards.verify_file(path, "manifest.json", expected_sha)
        run = compare.load_mu_evaluation(path, invariant_receivers=("b1", "nrx"))
        columns = {"topology": TOPOLOGY, "training_seed": seed} | ({"mcs_index": mcs} if mcs != 9 else {})
        common.validate_run(run, metadata, digest, points, columns, frames=2048, smoke=False, legacy_pusch=mcs == 9)
        for arm in ("b1", "nrx"):
            sha = run.manifest["receivers"][arm]["sha256"]
            if not re.fullmatch("[0-9a-f]{64}", sha):
                raise ValueError(f"Invalid frozen {arm} SHA256")
            common.receiver_identity(run, arm, {"kind": arm, "sha256": sha})
        directory = jobs / f"nrx_predict_last_{name}_{seed}" / "output"
        prediction = shards.read_json(shards.verify_file(directory, "manifest.json", run.manifest["receivers"]["nrx"]["sha256"]))
        if ((prediction["status"], prediction["dataset_sha256"], prediction["training_seed"],
             prediction["training_step"], prediction["checkpoint_selection"]) != ("completed", digest, seed, 40000, "last")
                or any(prediction.get(field) != run.layout[field] for field in shards.MU_LAYOUT_FIELDS)
                or mcs != 9 and prediction.get("pusch") != shards.pusch_identity(metadata["layout"])):
            raise ValueError("Frozen NRX prediction does not bind the historical 40k last checkpoint and dataset")
        _checkpoint_hashes(prediction, "last", 40000)
        runs[seed] = run
    if runs[42].digests != runs[43].digests:
        raise ValueError("Frozen seed evaluations do not share the same input and observation digests")
    return runs


def _paired_prefix(dataset, metadata, points, reference, *, smoke):
    if not smoke:
        return {point: reference.digests[point] for point in points}
    grouped = defaultdict(list)
    for entry in metadata["shards"]:
        grouped[entry["channel"], entry["snr_db"]].append(entry)
    result = {}
    for point in points:
        full, prefix = c._prefix_digests(dataset, metadata, grouped[point], point, 4, reference.manifest["evaluation"]["digest"])
        if full != reference.digests[point]:
            raise ValueError(f"Frozen evaluation digests differ from the dataset at {point}")
        result[point] = prefix
    return result


def _validate_checkpoint_run(run, metadata, digest, points, digests, mcs, seed, selection, training, *, smoke):
    columns = {"topology": TOPOLOGY, "mcs_index": mcs, "training_seed": seed, "checkpoint_selection": selection}
    common.validate_run(run, metadata, digest, points, columns, frames=4 if smoke else 2048,
                        smoke=smoke, prefix=smoke)
    checkpoint = training["checkpoints"][selection]
    expected = {field: checkpoint[field] for field in (
        "training_seed", "training_step", "checkpoint_selection", "checkpoint_identity", "nrx_cycle")}
    if run.names != ["nrx"] or run.digests != digests:
        raise ValueError("NRX single-arm coverage or paired input/observation digests differ")
    common.receiver_identity(run, "nrx", {"kind": "nrx", "nrx_training": expected})


def load_mcs(mcs, archive_root, evaluations, checks, *, smoke):
    dataset, jobs, name = _archive(archive_root, mcs)
    digest = FROZEN_DATASETS[mcs]
    shards.verify_file(dataset, "manifest.json", digest)
    test_name = f"b_{TOPOLOGY}" if mcs == 9 else name
    testset, link, _ = load_testset(ROOT / "configs/testsets" / f"{test_name}_test.toml")
    metadata, actual, _, _ = b._dataset_contract(dataset, testset, link, smoke=False)
    if actual != digest:
        raise ValueError("Frozen dataset manifest changed")
    points = common.point_starts(metadata)
    frozen = _load_frozen(jobs, name, mcs, metadata, digest, points)
    training = _checked_training(checks, mcs, smoke=smoke)
    first = compare.load_mu_evaluation(evaluations[42, "best"], retain_all=True)
    if smoke:
        remainder = first.points.keys()
        if (not remainder < points.keys() or any(sum(point[0] == scene for point in remainder) < 2
                                                  for scene in ("tdl-a", "tdl-c300"))
                or not any(scene == "double-tdl" and snr in HIGH_SNRS[mcs] for scene, snr in remainder)):
            raise ValueError("NRX smoke requires a subset covering all scenes and the Double-TDL window")
        points = {point: start for point, start in points.items() if point in remainder}
    digests = _paired_prefix(dataset, metadata, points, frozen[42], smoke=smoke)
    frames = 4 if smoke else 2048
    ids = {point: frozen[42].ids[point][:frames] for point in points}
    errors = {point: [] for point in points}
    for seed in SEEDS:
        for selection in SELECTIONS:
            run = first if (seed, selection) == (42, "best") else compare.load_mu_evaluation(
                evaluations[seed, selection], retain_all=True)
            _validate_checkpoint_run(run, metadata, digest, points, digests, mcs, seed, selection,
                                     training[seed], smoke=smoke)
            for point in points:
                errors[point].append(run.invariant_flags[point]["nrx/tb_error"])
        for arm in ("nrx", "b1"):
            for point in points:
                errors[point].append(frozen[seed].invariant_flags[point][f"{arm}/tb_error"][:frames])
    return ids, {point: np.stack(values) for point, values in errors.items()}, frozen[42].layout, training


def summarize(mcs, ids, errors, layout, training, rng, *, replicates=common.REPLICATES):
    tables = defaultdict(list)
    sampled = common.sample_counts(ids, errors, replicates=replicates, rng=rng)
    for index, seed in enumerate(SEEDS):
        selection = slice(index * len(ARMS), (index + 1) * len(ARMS))
        training_record = training[seed]
        tables["training"].append(dict(mcs_index=mcs, seed=seed, **{field: training_record[field] for field in (
            "stop_reason", "stop_step", "best_step", "best_mapper_bce", "unique_training_frames", "complete_passes",
            "tail_frames", "sample_visits")}))
        for label in ue_labels(layout["ue_table"]):
            context = dict(label, mcs_index=mcs)
            for channel in b.CHANNELS:
                grid = sorted(point for point in ids if point[0] == channel)
                actual, draws, totals = common.point_counts(grid, ids, errors, sampled, selection, label["ue"])
                xs, deltas = compare.summarize(seed, channel, ARMS, [snr for _, snr in grid], totals, actual,
                                               draws, COMPARISONS)
                tables["x10"].extend(context | row for row in xs)
                tables["paired_differences"].extend(context | row | {"metric": "x10"} for row in deltas)
            window = [("double-tdl", snr) for snr in HIGH_SNRS[mcs] if ("double-tdl", snr) in ids]
            actual, draws, totals = common.point_counts(window, ids, errors, sampled, selection, label["ue"])
            actual, draws = (actual / totals).mean(axis=-1), (draws / totals).mean(axis=-1)
            row = dict(context, seed=seed, channel="double-tdl", metric="window_bler", snr_points=len(window),
                       snr_min=window[0][1], snr_max=window[-1][1])
            for name, value, samples in zip(ARMS, actual, draws.T, strict=True):
                lo, hi = c._interval(samples)
                tables["window_bler"].append(dict(row, receiver=name, bler=float(value), ci_lo=lo, ci_hi=hi))
            for effect, pairs in COMPARISONS.items():
                for a, b_arm in pairs:
                    i, j = ARMS.index(a), ARMS.index(b_arm)
                    lo, hi = c._interval(draws[:, i] - draws[:, j])
                    tables["paired_differences"].append(dict(row, effect=effect, a=a, b=b_arm,
                        delta=float(actual[i] - actual[j]), ci_lo=lo, ci_hi=hi))
    return tables


def _readme(tables, *, smoke):
    lines = ["# NRX training budget experiment · u2r4", ""]
    if smoke:
        lines += ["Diagnostic runs train for three updates and use step 2 for the anchor. "
                  "Evaluations use four frozen frames per selected point.", ""]
    lines += ["The supplement starts from scratch, repeatedly optimizes over a fixed 640,000-frame archive, "
              "and selects best by shared validation Mapper BCE. The primary comparison is best against the frozen "
              "40k last checkpoint. The same-trajectory 40k anchor and final checkpoint provide secondary comparisons.",
              "The Double-TDL windows are 6–10 dB for MCS 9, 11–15 for 16 and 16–20 for 22. "
              "The paired 95% intervals use 2,000 whole-frame draws and report each seed separately.", "",
              "| MCS | Seed | Stop reason | Stop step | Best step | Full passes | Tail frames | Sample visits |",
              "| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |"]
    for row in tables["training"]:
        lines.append("| " + " | ".join(str(row[field]) for field in (
            "mcs_index", "seed", "stop_reason", "stop_step", "best_step", "complete_passes", "tail_frames",
            "sample_visits")) + " |")
    lines += ["", "## Best versus frozen 40k last", "",
              "| MCS | Seed | Scene | Metric | Difference | 95% CI |",
              "| ---: | ---: | --- | --- | --- | --- |"]
    for row in tables["paired_differences"]:
        if row["ue"] is None and row["effect"] == "primary":
            delta = row["delta"]
            value = f"{delta:.4g}" if delta is not None else common.show_interval(row["delta_lo"], row["delta_hi"])
            lines.append(f"| {row['mcs_index']} | {row['seed']} | {row['channel']} | {row['metric']} | "
                         f"{value} | {common.show_interval(row['ci_lo'], row['ci_hi'])} |")
    lines += ["", *[f"- [{name.replace('_', ' ').capitalize()}]({name}.csv)" for name in tables]]
    return lines


def analyze(archive_root, evaluations, checks, output, *, smoke=False):
    # Only the two frozen runs under the archive root are read; checking the whole root would
    # reject any output placed under results/runs.
    archive_runs = (archive_root / "b_detect_formal", archive_root / "multi_mcs_formal")
    output = output_path(output, *archive_runs, *evaluations.values(), *checks.values())
    if (set(evaluations) != {(mcs, seed, arm) for mcs in MCS_VALUES for seed in SEEDS for arm in SELECTIONS}
            or set(checks) != {(mcs, seed) for mcs in MCS_VALUES for seed in SEEDS}):
        raise ValueError("Provide checks and evaluations for every MCS, seed and checkpoint")
    tables = defaultdict(list)
    stream = np.random.default_rng(common.BOOTSTRAP_SEED)
    for mcs in MCS_VALUES:
        loaded = load_mcs(mcs, archive_root, {(seed, arm): evaluations[mcs, seed, arm]
                                              for seed in SEEDS for arm in SELECTIONS},
                          {seed: checks[mcs, seed] for seed in SEEDS}, smoke=smoke)
        for name, rows in summarize(mcs, *loaded, stream).items():
            tables[name].extend(rows)
    return common.write_analysis(output, dict(status="completed", kind="nrx_long_analysis", topology=TOPOLOGY,
        smoke=smoke, dataset_sha256=FROZEN_DATASETS, frozen_evaluations=FROZEN_EVALUATIONS,
        replicates=common.REPLICATES, bootstrap_seed=common.BOOTSTRAP_SEED,
        evaluations={f"{mcs}:{seed}:{arm}": shards.sha256(path / "manifest.json")
                     for (mcs, seed, arm), path in evaluations.items()},
        training_checks={f"{mcs}:{seed}": shards.sha256(path / "manifest.json")
                         for (mcs, seed), path in checks.items()}), tables, _readme(tables, smoke=smoke))


def self_test():
    from scripts import c2_analysis_fixtures as fixture

    prepare_cache(ROOT)
    with TemporaryDirectory(dir=ROOT / ".cache/tmp") as temporary:
        fixture.check_nrx(Path(temporary))


def _paths(values, *, selection=False):
    paths = {}
    for value in values:
        key, path = value.split("=", 1)
        parts = key.split(":")
        if len(parts) != (3 if selection else 2) or not path:
            raise ValueError("Expected MCS:seed[:selection]=PATH")
        key = (int(parts[0]), int(parts[1]), *parts[2:])
        if key in paths:
            raise ValueError(f"Duplicate result for {key}")
        paths[key] = Path(path)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--archive-root", type=Path, default=ROOT / "results/runs")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--eval", action="append", default=[], metavar="MCS:SEED:SELECTION=DIR")
    parser.add_argument("--check", action="append", default=[], metavar="MCS:SEED=DIR")
    args = parser.parse_args()
    try:
        if args.self_test:
            self_test()
            print("NRX cycle analysis self-test passed")
            return
        if args.output is None:
            parser.error("Provide --output")
        analyze(args.archive_root, _paths(args.eval, selection=True), _paths(args.check), args.output, smoke=args.smoke)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
