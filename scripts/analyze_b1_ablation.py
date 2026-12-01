#!/usr/bin/env python3
"""Lock a B1 ablation arm on development data and judge it on confirmation data."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import pickle
import re
import tempfile
import zipfile

import numpy as np

from fm_receiver.data import shards
from fm_receiver.evaluation import compare
from fm_receiver.evaluation.artifacts import write_csv, write_json
from fm_receiver.paths import output_path

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("l2_g0", "l2_g05", "l2_g5", "l4_g0", "l4_g05", "l4_g5")
GAMMAS = {"g0": 0, "g05": 0.5, "g5": 5}
SEEDS = (42, 43)
CHANNELS = ("awgn", "tdl-a")
SNR = tuple(range(-4, 15))
BOOTSTRAP_SEED = 20261202
REPLICATES = 2000
TRAIN_STEPS = 40000
DEV_NAMES = ("b0", *(f"{a}_{k}" for a in ARMS for k in ("last", "best")))
DEV_COMPARISONS = {
    "gamma": tuple((f"l{k}_{g}_last", f"l{k}_g0_last") for k in (2, 4) for g in ("g05", "g5")),
    "depth": tuple((f"l4_{g}_last", f"l2_{g}_last") for g in GAMMAS),
    "best_minus_last": tuple((f"{arm}_best", f"{arm}_last") for arm in ARMS),
}
INPUT_ERRORS = (OSError, ValueError, KeyError, TypeError, EOFError, RuntimeError,
                FloatingPointError, pickle.UnpicklingError, zipfile.BadZipFile)
MAIN_FAILED = "main_acceptance_failed"
NO_WINNER = "selection_undetermined"
CONFIRM_FAILED = "confirmation_check_failed"


@dataclass(frozen=True)
class Dataset:
    directory: Path
    sha256: str
    tb_size: int
    points: dict
    observation_hashes: dict


def shard_observation_hashes(directory, manifest):
    """Per-point observation_sha256 computed from the dataset shards with the evaluator's 16-frame batching."""
    from fm_receiver.evaluation import paired

    grouped = defaultdict(list)
    for entry in manifest["shards"]:
        grouped[entry["channel"], entry["snr_db"]].append(entry)
    hashes = {}
    for (channel, snr), entries in grouped.items():
        digest = hashlib.sha256()
        for parts in paired._point_batches(directory, entries, manifest, {}, None, set(), None):
            arrays = [part[1] for part in parts]
            values = arrays[0] if len(arrays) == 1 else [np.concatenate(v) for v in zip(*arrays)]
            for array in values:
                digest.update(array.tobytes())
            digest.update(manifest["layout_id"].encode("utf-8"))
        hashes[point_key({"channel": channel, "snr_db": snr})] = digest.hexdigest()
    return hashes


@dataclass(frozen=True)
class Evaluation:
    frame_ids: dict
    tb_errors: dict
    observation_hashes: dict


def job_output(run, job):
    return run / "jobs" / job / "output"


def checkpoint_path(run, seed, receiver):
    arm, kind = receiver.rsplit("_", 1)
    return job_output(run, f"train_{arm}_{seed}") / f"{kind}.pt"


def read_object(path):
    value = shards.read_json(path)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def check_run(run, smoke):
    state = read_object(run / "state.json")
    if type(state.get("smoke")) is not bool:
        raise ValueError("Run state must declare a boolean smoke field")
    if state["smoke"] != smoke:
        raise ValueError("Analysis mode must match the run: --smoke only for smoke runs, formal only for formal runs")
    return state


def check_job_states(run, jobs):
    """The controller's verdict counts too: a job it marked failed is never accepted from disk alone."""
    state = read_object(run / "state.json")
    bad = [f"{job}={state['jobs'].get(job, {}).get('status')!r}" for job in jobs
           if state["jobs"].get(job, {}).get("status") != "completed"]
    if bad:
        raise ValueError("Controller did not complete: " + ", ".join(bad))


def point_key(entry):
    channel, snr = entry["channel"], entry["snr_db"]
    if channel not in CHANNELS or type(snr) not in (int, float) or not np.isfinite(snr):
        raise ValueError(f"Invalid B1 test point {(channel, snr)}")
    return channel, float(snr)


def check_dataset(directory, job, smoke):
    path = directory / "manifest.json"
    digest = shards.sha256(path)
    manifest = shards.read_manifest(directory)
    if shards.sha256(path) != digest:
        raise ValueError(f"Dataset manifest changed while being read: {path}")
    name, seed_base, frames = {"devset": ("b1_dev", 94000000, 2048),
                               "confirmset": ("b1_confirm", 95000000, 4096)}[job]
    settings = manifest["testset"]
    expected = dict(name=name, seed_base=seed_base, channel_seed_stride=10000,
                    channels=list(CHANNELS), snr_db=list(SNR), frames_per_point=frames)
    if not smoke:
        for field, value in expected.items():
            if settings.get(field) != value:
                raise ValueError(f"{job} testset {field} must be {value!r}")
        if manifest.get("diagnostic"):
            raise ValueError(f"Formal analysis rejects diagnostic {job}")
    frames = settings["frames_per_point"]
    totals = defaultdict(int)
    for entry in manifest["shards"]:
        totals[point_key(entry)] += entry["frames"]
    if set(channel for channel, _ in totals) != set(CHANNELS) or set(totals.values()) != {frames}:
        raise ValueError(f"{job} requires both channels and {frames} frames at each point")
    if not smoke and set(totals) != {(channel, snr) for channel in CHANNELS for snr in SNR}:
        raise ValueError(f"{job} does not cover the formal SNR grid")
    points = {}
    for entry in manifest["points"]:
        point = point_key(entry)
        if point in points or point not in totals:
            raise ValueError(f"{job} has duplicate or unexpected test point {point}")
        first = entry["first_frame_id"]
        if type(first) is not int or first < 0:
            raise ValueError(f"Invalid first frame ID at {point}")
        if not smoke:
            channel, snr = point
            ci, si = CHANNELS.index(channel), SNR.index(snr)
            if (first, entry["seed"]) != ((ci * len(SNR) + si) * frames, seed_base + ci * 10000 + si):
                raise ValueError(f"{job} has unexpected frame or RNG coordinates at {point}")
        points[point] = np.arange(first, first + totals[point], dtype=np.int64)
    if points.keys() != totals.keys():
        raise ValueError(f"{job} test point metadata does not cover its shards")
    all_ids = np.concatenate(list(points.values()))
    if len(np.unique(all_ids)) != len(all_ids):
        raise ValueError(f"{job} repeats frame IDs across points")
    return Dataset(directory, digest, manifest["layout"]["tb_size"], points,
                   shard_observation_hashes(directory, manifest))


def check_training(run, smoke):
    import torch

    hashes, manifests, issues = {}, {}, []
    for seed in SEEDS:
        hashes[seed] = {}
        for arm in ARMS:
            path = checkpoint_path(run, seed, f"{arm}_last")
            try:
                manifest = read_object(path.with_name("manifest.json"))
                step = manifest.get("step")
                if manifest.get("status") != "completed":
                    raise ValueError(f"training status {manifest.get('status')!r}, expected completed")
                if type(step) is not int or step <= 0 or (not smoke and step != TRAIN_STEPS):
                    raise ValueError(f"invalid training manifest step {step!r}")
                raw = path.read_bytes()
                checkpoint = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=False)
                actual = checkpoint.get("step") if isinstance(checkpoint, dict) else None
                if type(actual) is not int or actual != step:
                    raise ValueError(f"last.pt step {actual!r}, expected {step}")
                hashes[seed][f"{arm}_last"] = hashlib.sha256(raw).hexdigest()
                hashes[seed][f"{arm}_best"] = shards.sha256(path.with_name("best.pt"))
                manifests[seed, arm] = manifest
            except INPUT_ERRORS as exc:
                issues.append(f"seed {seed}, {arm}: {exc}")
    return hashes, manifests, issues


def check_evaluation(directory, dataset, names, checkpoints, frozen_sources=None):
    from fm_receiver.evaluation.paired import read_per_frame

    manifest = read_object(directory / "manifest.json")
    identity = manifest["identity"]
    if manifest.get("status") != "completed" or manifest.get("kind") != "paired_evaluation":
        raise ValueError(f"Evaluation is incomplete: {directory}")
    if (manifest["dataset_sha256"] != dataset.sha256 or identity["dataset_sha256"] != dataset.sha256
            or manifest["tb_size"] != dataset.tb_size):
        raise ValueError(f"Evaluation dataset_sha256 or TB size differs: {directory}")
    if (manifest["evaluation"]["stop"] != "fixed" or identity["per_frame"] is not True
            or manifest["paired_observations"] is not True):
        raise ValueError(f"Expected a fixed-length paired evaluation with per-frame output: {directory}")
    if frozen_sources and any(identity["source_hashes"].get(path) != digest
                              for path, digest in frozen_sources.items()):
        raise ValueError(f"Evaluation predates the frozen analysis code: {directory}")
    records = manifest["receivers"]
    if set(records) != set(names) or set(identity["receivers"]) != set(names):
        raise ValueError(f"Evaluation receiver set differs: {directory}")
    for name, record in records.items():
        expected = {"kind": "b0"} if name == "b0" else {"kind": "b1", "sha256": checkpoints[name]}
        if identity["receivers"][name] != expected or any(record.get(k) != v for k, v in expected.items()):
            raise ValueError(f"Evaluation checkpoint SHA256 or receiver kind differs for {name}: {directory}")

    entries = {point_key(entry): entry for entry in manifest["per_frame"]}
    point_frames = {point_key(entry): entry["frames"] for entry in manifest["points"]}
    if (len(entries) != len(manifest["per_frame"]) or entries.keys() != dataset.points.keys()
            or len(point_frames) != len(manifest["points"])
            or point_frames != {point: len(ids) for point, ids in dataset.points.items()}):
        raise ValueError(f"Evaluation point coverage differs: {directory}")
    rows = {}
    for row in shards.read_json(directory / "metrics.json"):
        key = point_key(row), row["receiver"]
        if key in rows:
            raise ValueError(f"Repeated evaluation metric row {key}: {directory}")
        rows[key] = row
    if rows.keys() != {(point, name) for point in dataset.points for name in names} or manifest["rows"] != len(rows):
        raise ValueError(f"Evaluation metric coverage differs: {directory}")

    frame_ids, tb_errors, observation_hashes = {}, {}, {}
    for point, expected_ids in dataset.points.items():
        point_rows = [rows[point, name] for name in names]
        digests = {row["observation_sha256"] for row in point_rows}
        if len(digests) != 1 or not re.fullmatch(r"[0-9a-f]{64}", next(iter(digests))):
            raise ValueError(f"Evaluation observation_sha256 differs within {point}: {directory}")
        if next(iter(digests)) != dataset.observation_hashes[point]:
            raise ValueError(f"Evaluation observation_sha256 does not match the dataset shards at {point}: {directory}")
        arrays = read_per_frame(directory, entries[point], point_rows, dataset.tb_size)
        if not np.array_equal(np.sort(arrays["frame_ids"]), expected_ids):
            raise ValueError(f"Evaluation frame IDs differ from dataset at {point}: {directory}")
        frame_ids[point] = arrays["frame_ids"]
        tb_errors[point] = np.stack([arrays[f"{name}/tb_error"] for name in names])
        observation_hashes[point] = digests.pop()
    return Evaluation(frame_ids, tb_errors, observation_hashes)


def check_pair(evaluations):
    first, second = (evaluations[seed] for seed in SEEDS)
    if first.observation_hashes != second.observation_hashes:
        raise ValueError("Per-point observation_sha256 differs between seeds")
    for point, ids in first.frame_ids.items():
        if not np.array_equal(np.sort(ids), np.sort(second.frame_ids[point])):
            raise ValueError(f"Frame IDs differ between seeds at {point}")


def analyze(evaluations, names, comparisons, *, point_only=()):
    frame_ids = {seed: evaluation.frame_ids for seed, evaluation in evaluations.items()}
    errors = {seed: evaluation.tb_errors for seed, evaluation in evaluations.items()}
    sampled = compare.bootstrap_counts(frame_ids, errors, REPLICATES, seed=BOOTSTRAP_SEED)
    x_rows, delta_rows = [], []
    for seed in SEEDS:
        for channel in CHANNELS:
            points = sorted(point for point in errors[seed] if point[0] == channel)
            rows, deltas = compare.summarize(
                seed, channel, names, [snr for _, snr in points], [len(frame_ids[seed][p]) for p in points],
                np.stack([errors[seed][p].sum(axis=-1) for p in points], axis=-1),
                np.stack([sampled[seed][p] for p in points], axis=-1), comparisons, point_only=point_only,
            )
            x_rows.extend(rows)
            delta_rows.extend(deltas)
    return x_rows, delta_rows


def select_arms(x_rows):
    bounds = {(r["seed"], r["channel"], r["receiver"]): (r["x10_lo"], r["x10_hi"]) for r in x_rows}

    def scores(seeds):
        return {arm: tuple(map(float, np.mean([bounds[seed, channel, f"{arm}_last"]
                                              for seed in seeds for channel in CHANNELS], axis=0)))
                for arm in ARMS}

    means = scores(SEEDS)
    return {"locked_arm": compare.winner(means, ARMS), "mean_x10_bounds": means,
            "seed_best_arm": {seed: compare.winner(scores((seed,)), ARMS) for seed in SEEDS}}


def confirm_arms(arm):
    depth, gamma = arm.split("_")
    a0 = f"{depth}_g0"
    other_depth = "l4" if depth == "l2" else "l2"
    return {"A": arm, "A0": a0, "D": f"{other_depth}_{gamma}"}


def confirm_comparisons(arm):
    depth, gamma = arm.split("_")
    result = {"depth": ((f"l4_{gamma}_last", f"l2_{gamma}_last"),)}
    if gamma != "g0":
        result["gamma"] = ((f"{arm}_last", f"{depth}_g0_last"),)
    return result


def decide(base_status, arm, tables=None):
    if base_status == MAIN_FAILED:
        return "undetermined", "未定（主矩阵或开发评估未通过验收）", MAIN_FAILED
    if base_status == NO_WINNER:
        return "undetermined", "未定（选优未定）", NO_WINNER
    if arm is not None and arm.endswith("_g0"):
        return "N", "开发集选优选中无辅助头", "selected_gamma_zero"
    if tables is None or "gamma" not in tables:
        return "undetermined", "未定（确认阶段未通过核对）", CONFIRM_FAILED
    gamma = {(cell["channel"], row["seed"]): row["ci_hi"] for cell in tables["gamma"] for row in cell["rows"]}
    if all(gamma["tdl-a", seed] < 0 and gamma["awgn", seed] <= 0.1 for seed in SEEDS):
        return "Y", "后续 1T1R 的 B1 变体采用 A 的 γ 与读出头。", "adopt"
    return "N", "本轮不采用", "do_not_adopt"


def status_for(status, smoke):
    return f"diagnostic_{status}" if smoke else status


def tool_hashes():
    return {"tool_sha256": shards.sha256(__file__), "compare_sha256": shards.sha256(compare.__file__)}


def selection_base(run, plan, smoke):
    return dict(run=str(run), mode="smoke" if smoke else "formal", seeds=SEEDS, tie_break_order=ARMS,
                plan_sha256=shards.sha256(plan), bootstrap_seed=BOOTSTRAP_SEED,
                bootstrap_replicates=REPLICATES, **tool_hashes())


def check_selection(selection, run, plan, smoke):
    expected = selection_base(run, plan, smoke)
    for field in ("run", "mode", "tool_sha256", "compare_sha256", "plan_sha256",
                  "bootstrap_seed", "bootstrap_replicates"):
        if selection.get(field) != expected[field]:
            raise ValueError(f"Selection {field} differs from the current analysis")
    if selection.get("seeds") != list(SEEDS) or selection.get("tie_break_order") != list(ARMS):
        raise ValueError("Selection seeds or arm order differs")
    status, arm = selection["status"], selection["locked_arm"]
    if status == status_for(MAIN_FAILED, smoke) and arm is None:
        return MAIN_FAILED, None
    dataset_digest = shards.sha256(job_output(run, "devset") / "manifest.json")
    if selection.get("dataset_sha256") != dataset_digest:
        raise ValueError("Selection dataset_sha256 differs from the development manifest")
    if status == status_for(NO_WINNER, smoke) and arm is None:
        return NO_WINNER, None
    if status != status_for("locked", smoke) or arm not in ARMS:
        raise ValueError("Selection does not contain a valid locked arm")
    roles = confirm_arms(arm)
    expected_names = {f"{a}_last" for a in roles.values()}
    if selection.get("arms") != roles:
        raise ValueError("Selection confirmation arms differ from the locked arm")
    digests = selection["checkpoint_sha256"]
    if set(digests) != {str(seed) for seed in SEEDS}:
        raise ValueError("Selection must bind checkpoints for both seeds")
    for seed in SEEDS:
        recorded = digests[str(seed)]
        if set(recorded) != expected_names or any(not re.fullmatch(r"[0-9a-f]{64}", h) for h in recorded.values()):
            raise ValueError(f"Selection checkpoint coverage differs for seed {seed}")
    return "locked", arm


def check_confirmation_checkpoints(run, digests):
    for seed in SEEDS:
        for name, digest in sorted(digests[str(seed)].items()):
            if shards.sha256(checkpoint_path(run, seed, name)) != digest:
                raise ValueError(f"Selection checkpoint SHA256 mismatch for {name}, seed {seed}")


def claim_confirmation(run, output, selection_sha256):
    marker = run / "b1_confirmation_attempt.json"
    try:
        shards.write_json(marker, dict(output=str(output), selection_sha256=selection_sha256), overwrite=False)
    except FileExistsError as exc:
        raise ValueError(f"Formal confirmation was already attempted for {run} (see {marker.name})") from exc


def validation_ls_mse(run, seed, arm, manifest, cache):
    import torch

    from fm_receiver.config import load_experiment
    from fm_receiver.e2e_model import E2EModel
    from fm_receiver.runtime import resolve_device, seed_all
    from fm_receiver.training.data import TrainingData
    from fm_receiver.training.stages import TrainOptions

    directory = checkpoint_path(run, seed, f"{arm}_last").parent
    copy, = (record["copy"] for record in manifest["config_files"]
             if Path(record["copy"]).name == f"{arm}.toml")
    experiment, _ = load_experiment(directory / copy)
    options = TrainOptions.from_experiment(experiment, "outer", seed, **manifest["options"]["stage_overrides"])
    requested = manifest["device"]
    # The validation seed base is shared; device and effective data coordinates determine the samples.
    key = (json.dumps(manifest["config"], sort_keys=True), requested, options.batch_size,
           options.validation_frames, options.data)
    if key not in cache:
        device = resolve_device(requested)
        seed_all(seed, device, experiment.link.runtime.cpu_threads)
        model = E2EModel(experiment.link, device, seed)
        data = TrainingData(model, options)
        total, by_channel, frames = 0., {"awgn": 0., "tdl-a": 0.}, {"awgn": 0, "tdl-a": 0}
        with torch.inference_mode():
            for offset in range(0, options.validation_frames, options.batch_size):
                size = min(options.batch_size, options.validation_frames - offset)
                batch = data.batch(0, offset, size, validation=True)
                observation = batch.observation
                h_ls, _ = model.receiver.channel_estimator(observation.y, observation.no)
                h_ls = h_ls[:, 0, 0, 0, 0]
                h_true = 1. if batch.h_true is None else batch.h_true[:, 0, 0, 0, 0]
                power = observation.y[:, 0, 0].abs().square().mean((-2, -1), keepdim=True).clamp_min(1e-8)
                value = ((h_ls - h_true).abs().square() / power).mean().item() * size
                channel = "awgn" if batch.h_true is None else "tdl-a"
                total += value
                by_channel[channel] += value
                frames[channel] += size
        cache[key] = dict(all=total / options.validation_frames,
                          **{c: by_channel[c] / frames[c] if frames[c] else None for c in by_channel})
    return cache[key]


def readout_diagnostics(run, manifests):
    results, cache = [], {}
    for (seed, arm), manifest in manifests.items():
        gamma = GAMMAS[arm.split("_")[1]]
        if gamma == 0:
            continue
        row = dict(seed=seed, arm=arm, gamma=gamma, device=manifest.get("device"))
        results.append(row)
        try:
            path = checkpoint_path(run, seed, f"{arm}_last").with_name("history.jsonl")
            last = {}
            with path.open() as stream:
                for line in stream:
                    if line.strip():
                        last = json.loads(line)
            chest, bce = last["chest_mse"], last["mapper_bce"]
            if last["step"] != manifest["step"] or not np.isfinite([chest, bce]).all() or chest < 0 or bce <= 0:
                raise ValueError("Invalid final validation chest_mse or mapper_bce")
            row.update(step=last["step"], chest_mse=chest, mapper_bce=bce, weighted_mse_over_bce=gamma * chest / bce,
                       chest_mse_awgn=last.get("chest_mse_awgn"), chest_mse_tdl_a=last.get("chest_mse_tdl_a"))
            ls = validation_ls_mse(run, seed, arm, manifest, cache)
            row.update(ls_mse=ls["all"], ls_mse_awgn=ls["awgn"], ls_mse_tdl_a=ls["tdl-a"])
        except INPUT_ERRORS as exc:
            row["diagnostic_error"] = str(exc)
    return results


def json_bounds(value):
    if isinstance(value, dict):
        return {key: json_bounds(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_bounds(item) for item in value]
    if isinstance(value, float) and np.isinf(value):
        return "-inf" if value < 0 else "+inf"
    return value


def format_bounds(lo, hi):
    if lo == hi:
        return f"{lo:.3f}"
    return f"[{lo:.3f}, {hi:.3f}]".replace("-inf", "−∞").replace(", inf]", ", +∞]")


def report_table(lines, title, headers, rows):
    lines.extend(["", f"## {title}", "", "| " + " | ".join(headers) + " |",
                  "| " + " | ".join(["---"] * len(headers)) + " |"])
    lines.extend("| " + " | ".join(row) + " |" for row in rows)


def report_deltas(lines, tables):
    names = {"gamma": "γ 效应", "depth": "深度效应", "best_minus_last": "@best − @last"}
    for effect, cells in tables.items():
        rows = []
        for cell in cells:
            pair = f"{cell['a']} − {cell['b']}"
            row = [pair, cell["channel"]]
            for delta in cell["rows"]:
                point = format_bounds(delta["delta_lo"], delta["delta_hi"])
                row.append(point + " / " + format_bounds(delta["ci_lo"], delta["ci_hi"])
                           if "ci_lo" in delta else point)
            if cell.get("two_repeats_detected"):
                row[0] += "（两次重复均检出）"
            rows.append(row)
        detail = "点差或截尾界限" if effect == "best_minus_last" else "点差或截尾界限 / 配对 95% 区间"
        report_table(lines, f"{names[effect]}（dB，{detail}）",
                     ["比较", "信道", *(str(seed) for seed in SEEDS)], rows)


def write_selection(output, selection):
    lines = ["# B1 消融开发集选优", "", f"状态 `{selection['status']}`。"]
    if selection.get("issues"):
        lines.extend(["", "主矩阵或开发评估未通过验收。", "", *(f"- {issue}" for issue in selection["issues"])])
    else:
        arm = selection["locked_arm"]
        lines.extend(["", f"锁定臂为 `{arm}`。" if arm else "选优未定。", ""])
        lines.extend(f"- 种子 {seed} 的最佳臂为 `{best}`。" if best else f"- 种子 {seed} 的最佳臂未定。"
                     for seed, best in selection["seed_best_arm"].items())
        report_table(lines, "两信道与两种子等权平均 x10（@last，dB）", ["臂", "均值区间"],
                     ([arm, format_bounds(*bounds)] for arm, bounds in selection["mean_x10_bounds"].items()))
        lines.extend(["", "差值为前者减后者，负值表示前者所需的 Es/N0 更低。"])
        report_deltas(lines, selection["comparisons"])
        report_table(lines, "末次验证的读出头诊断",
                     ["种子", "臂", "步数", "chest_mse", "LS MSE", "γ·MSE / BCE"],
                     ([str(row["seed"]), row["arm"], str(row.get("step", "缺失")),
                       *(f"{row[key]:.5g}" if key in row else "缺失"
                         for key in ("chest_mse", "ls_mse", "weighted_mse_over_bce"))]
                      for row in selection["readout_diagnostics"]))
        lines.extend(f"- 种子 {row['seed']}、{row['arm']} 的诊断缺项记录为 {row['diagnostic_error']}"
                     for row in selection["readout_diagnostics"] if "diagnostic_error" in row)
    (output / "selection.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(output / "selection.json", json_bounds(selection))


def dev(run, output, plan, smoke):
    selection = selection_base(run, plan, smoke)
    selection.update(dataset_sha256=None, locked_arm=None)
    hashes, manifests, issues = check_training(run, smoke)
    try:
        check_job_states(run, ["devset", *(f"train_{arm}_{seed}" for seed in SEEDS for arm in ARMS),
                               *(f"eval_{seed}" for seed in SEEDS)])
    except INPUT_ERRORS as exc:
        issues.append(str(exc))
    if not issues:
        try:
            dataset = check_dataset(job_output(run, "devset"), "devset", smoke)
            selection["dataset_sha256"] = dataset.sha256
            frozen_sources = None if smoke else {
                "scripts/analyze_b1_ablation.py": selection["tool_sha256"],
                "src/fm_receiver/evaluation/compare.py": selection["compare_sha256"],
            }
            evaluations = {seed: check_evaluation(job_output(run, f"eval_{seed}"), dataset, DEV_NAMES,
                                                  hashes[seed], frozen_sources) for seed in SEEDS}
            check_pair(evaluations)
        except INPUT_ERRORS as exc:
            issues.append(str(exc))
    if issues:
        selection.update(status=status_for(MAIN_FAILED, smoke), issues=issues)
        write_selection(output, selection)
        return

    x_rows, delta_rows = analyze(evaluations, DEV_NAMES, DEV_COMPARISONS, point_only=("best_minus_last",))
    selection.update(select_arms(x_rows), issues=[])
    arm = selection["locked_arm"]
    selection["status"] = status_for("locked" if arm else NO_WINNER, smoke)
    if arm:
        selection["arms"] = confirm_arms(arm)
        names = dict.fromkeys(f"{a}_last" for a in selection["arms"].values())
        selection["checkpoint_sha256"] = {seed: {name: hashes[seed][name] for name in names} for seed in SEEDS}
    selection["comparisons"] = compare.comparison_tables(DEV_COMPARISONS, delta_rows, SEEDS, CHANNELS)
    selection["readout_diagnostics"] = readout_diagnostics(run, manifests)
    write_csv(output / "x10.csv", x_rows)
    write_csv(output / "deltas.csv", delta_rows)
    write_selection(output, selection)


def confirm(run, output, selection_path, plan, device, smoke):
    tables, issues = None, []
    base_status, arm = CONFIRM_FAILED, None
    record = dict(mode="smoke" if smoke else "formal", run=str(run), selection=str(selection_path),
                  bootstrap_seed=BOOTSTRAP_SEED, bootstrap_replicates=REPLICATES)
    try:
        raw = selection_path.read_bytes()
        record["selection_sha256"] = hashlib.sha256(raw).hexdigest()
        selection = json.loads(raw)
        if not isinstance(selection, dict):
            raise ValueError("Expected a selection JSON object")
        base_status, arm = check_selection(selection, run, plan, smoke)
        if base_status == "locked":
            from fm_receiver.evaluation.paired import ReceiverSpec, evaluate

            check_confirmation_checkpoints(run, selection["checkpoint_sha256"])
            check_job_states(run, ["confirmset"])
            if not smoke:
                claim_confirmation(run, output, record["selection_sha256"])
            dataset = check_dataset(job_output(run, "confirmset"), "confirmset", smoke)
            if dataset.sha256 == selection["dataset_sha256"]:
                raise ValueError("Confirmation and development dataset manifests must differ")
            record.update(dataset_sha256=dataset.sha256, arms=selection["arms"],
                          checkpoint_sha256=selection["checkpoint_sha256"])
            names = ("b0", *dict.fromkeys(f"{a}_last" for a in confirm_arms(arm).values()))
            evaluations = {}
            for seed in SEEDS:
                hashes = selection["checkpoint_sha256"][str(seed)]
                specs = [ReceiverSpec("b0", "b0")]
                specs.extend(ReceiverSpec(name, "b1", str(checkpoint_path(run, seed, name)), hashes[name])
                             for name in names[1:])
                directory = output / f"eval_{seed}"
                try:
                    evaluate(dataset.directory, specs, directory, ROOT, device=device, stop="fixed", per_frame=True)
                except AssertionError as exc:
                    raise ValueError(f"Confirmation evaluation failed for seed {seed}: {exc}") from exc
                evaluations[seed] = check_evaluation(directory, dataset, names, hashes)
            check_pair(evaluations)
            comparisons = confirm_comparisons(arm)
            x_rows, delta_rows = analyze(evaluations, names, comparisons)
            tables = compare.comparison_tables(comparisons, delta_rows, SEEDS, CHANNELS)
            for cell in tables["depth"]:
                cell["two_repeats_detected"] = compare.two_repeats_detected(cell["rows"])
            record["x10"] = x_rows
    except INPUT_ERRORS as exc:
        issues.append(str(exc))

    category, reason, status = decide(base_status, arm, tables)
    record.update(status=status_for(status, smoke), category=category, reason=reason, locked_arm=arm,
                  issues=issues, comparisons=tables)
    lines = ["# B1 消融确认集判定", "", f"状态 `{record['status']}`。", "",
             f"判定为 **{'未定' if category == 'undetermined' else category}**。{reason}"]
    if category == "Y":
        lines.extend(["", "多用户版需要另行验证。"])
    if arm:
        lines.extend(["", f"锁定臂为 `{arm}`。"])
    if issues:
        lines.extend(["", *(f"- {issue}" for issue in issues)])
    if tables:
        report_deltas(lines, tables)
    (output / "decision.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(output / "decision.json", json_bounds(record))


def self_test():
    snr = [2, 4, 6, 8, 10, 12]
    counts = [[80, 10, 80, 5, 4, 2], [80, 60, 40, 40, 0, 0], [20, 16, 16, 14, 10, 8],
              [80, 60, 40, 40, 18, 22], [80, 60, 40, 40, 22, 20], [0, 0, 0, 0, 0, 0]]
    values, kinds = compare.x10(snr, counts, 200)
    np.testing.assert_allclose(values, [7, 9, 2, 12, 12, 2])
    np.testing.assert_array_equal(kinds, ["exact", "exact", "le", "gt", "exact", "le"])
    bounds = compare.x10_bounds(values, kinds)
    np.testing.assert_array_equal(compare.difference_bounds(bounds[2], bounds[3]), [-np.inf, -10])
    np.testing.assert_array_equal(compare.difference_bounds(bounds[3], bounds[2]), [10, np.inf])
    lowers = np.r_[np.full(60, -np.inf), np.arange(1940)]
    assert compare.percentile_bound(lowers, 2.5, "lower") == -np.inf
    assert compare.percentile_bound(-lowers, 97.5, "higher") == np.inf

    a, b = ARMS[:2]
    assert compare.winner({b: (5, 5), a: (5, 5)}, (a, b)) == a
    assert compare.winner({a: (4, 5), b: (5, 6)}, (a, b)) == a
    assert compare.winner({a: (4, 6), b: (5, 7)}, (a, b)) is None
    assert decide(MAIN_FAILED, a)[2] == MAIN_FAILED
    assert decide(NO_WINNER, None)[2] == NO_WINNER
    assert decide("locked", a)[2] == "selected_gamma_zero"
    assert decide("locked", b)[2] == CONFIRM_FAILED

    def gamma_tables(tdl, awgn):
        return {"gamma": [{"channel": channel, "rows": [dict(seed=seed, ci_hi=upper)
                                                       for seed, upper in zip(SEEDS, limits)]}
                          for channel, limits in (("tdl-a", tdl), ("awgn", awgn))]}

    assert decide("locked", b, gamma_tables((-0.2, -0.2), (0, 0.1)))[0] == "Y"
    assert decide("locked", b, gamma_tables((-0.2, 0), (0, 0.1)))[2] == "do_not_adopt"
    assert decide("locked", b, gamma_tables((-0.2, -0.2), (0.101, 0.1)))[2] == "do_not_adopt"

    points = (("tdl-a", -2.), ("awgn", 10.), ("awgn", 2.), ("tdl-a", 1.))
    ids = np.arange(5, dtype=np.int64)
    order = [1, 4, 2, 0, 3]
    frame_ids = {42: {p: ids for p in points}, 43: {p: ids[order] for p in reversed(points)}}
    curves = np.array([[False, True, True, False, True], [True, False, False, True, False]])
    errors = {42: {p: curves for p in points}, 43: {p: curves[:, order] for p in points}}
    sampled = compare.bootstrap_counts(frame_ids, errors, 25, seed=BOOTSTRAP_SEED)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    for point in (("awgn", 2.), ("awgn", 10.), ("tdl-a", -2.), ("tdl-a", 1.)):
        positions = rng.integers(5, size=(25, 5))
        for seed in SEEDS:
            np.testing.assert_array_equal(sampled[seed][point], curves[:, positions].sum(axis=-1).T)
    point = points[0]
    for bad_ids, message in ((ids[:-1], "Frame IDs differ"), (np.array([0, 1, 2, 3, 3]), "Repeated frame IDs")):
        with np.testing.assert_raises_regex(ValueError, message):
            compare.bootstrap_counts({42: frame_ids[42], 43: frame_ids[43] | {point: bad_ids}},
                                     errors, 25, seed=BOOTSTRAP_SEED)
    with tempfile.TemporaryDirectory(prefix="b1-self-test-") as directory:
        run = Path(directory)
        plan = run / "PLAN.md"
        plan.write_text("synthetic plan\n")
        manifest = job_output(run, "devset") / "manifest.json"
        manifest.parent.mkdir(parents=True)
        manifest.write_text("{}\n")
        roles = confirm_arms(b)
        checksums = {}
        for seed in SEEDS:
            checksums[str(seed)] = {}
            for arm_name in roles.values():
                name = f"{arm_name}_last"
                path = checkpoint_path(run, seed, name)
                path.parent.mkdir(parents=True)
                path.write_bytes(f"{seed}-{name}".encode())
                checksums[str(seed)][name] = shards.sha256(path)
        selection = selection_base(run, plan, False) | dict(
            seeds=list(SEEDS), tie_break_order=list(ARMS), locked_arm=b, status="locked", arms=roles,
            checkpoint_sha256=checksums, dataset_sha256=shards.sha256(manifest),
        )
        assert check_selection(selection, run, plan, False) == ("locked", b)
        check_confirmation_checkpoints(run, checksums)
        for field in ("tool_sha256", "compare_sha256", "plan_sha256", "dataset_sha256"):
            with np.testing.assert_raises_regex(ValueError, field):
                check_selection(selection | {field: "0" * 64}, run, plan, False)
        path.write_bytes(b"changed checkpoint")
        with np.testing.assert_raises_regex(ValueError, "checkpoint SHA256 mismatch"):
            check_confirmation_checkpoints(run, checksums)
    print("B1 self-test passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Run synthetic checks")
    subparsers = parser.add_subparsers(dest="mode")
    dev_parser = subparsers.add_parser("dev", help="Validate development results and lock an arm")
    confirm_parser = subparsers.add_parser("confirm", help="Evaluate and judge the locked arm on confirmation data")
    for subparser in (dev_parser, confirm_parser):
        subparser.add_argument("--run", type=Path, required=True)
        subparser.add_argument("--plan", type=Path, required=True)
        subparser.add_argument("--output", type=Path, required=True, help="New output directory")
        subparser.add_argument("--smoke", action="store_true", help="Allow reduced diagnostic inputs")
    confirm_parser.add_argument("--selection", type=Path, required=True)
    confirm_parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.self_test and args.mode is None:
        self_test()
        return
    if args.mode is None or args.self_test:
        parser.error("Choose dev, confirm or --self-test")

    from fm_receiver.runtime import prepare_cache

    try:
        run = args.run.resolve()
        check_run(run, args.smoke)
        output = output_path(args.output, run / "jobs")
        output.mkdir(parents=True, exist_ok=False)
        prepare_cache(ROOT)
        if args.mode == "dev":
            dev(run, output, args.plan, args.smoke)
        else:
            confirm(run, output, args.selection, args.plan, args.device, args.smoke)
    except INPUT_ERRORS as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
