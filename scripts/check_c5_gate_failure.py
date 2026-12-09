#!/usr/bin/env python3
"""Qualify a completed C5 run whose only failures were formal overfit gates."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

from fm_receiver.config import load_experiment
from fm_receiver.data import shards
from fm_receiver.jobs.graph import load_pipeline
from fm_receiver.paths import output_path
from fm_receiver.training.stages import TrainOptions
from fm_receiver.training.trainer import training_signature

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import c5_common as c5  # noqa: E402
from scripts.verify_c4_inputs import FrozenInputs  # noqa: E402


def check_failed_gate(main_run, arm, seed, job, store, *, study=c5):
    directory = main_run / "jobs" / study.training_name(arm, seed, "gate")
    dispatch = job["dispatch"]
    if not isinstance(dispatch, str) or not dispatch or not dispatch.isalnum():
        raise ValueError("Invalid gate dispatch")
    status = store.read(directory, f"job-{dispatch}.status.json")
    manifest = store.read(directory / "output")
    experiment, _ = load_experiment(study.experiment_path(arm))
    runtime = replace(experiment.link.runtime, device=manifest["device"])
    experiment = replace(experiment, link=replace(experiment.link, runtime=runtime))
    options = TrainOptions.from_experiment(experiment, "outer", seed, overfit=True)
    signature = json.loads(json.dumps(training_signature(experiment, options)))
    if (status["dispatch"] != dispatch or status["status"] != "overfit_failed"
            or status["exit_code"] != 2 or job["exit_code"] != 2
            or manifest["status"] != "overfit_failed" or manifest["formal_training"] is not False
            or manifest["options"]["overfit"] is not True or manifest["overfit_passed"] is not False
            or manifest["step"] != options.steps or manifest["signature"] != signature
            or manifest["label"] != experiment.label or manifest["seed"] != seed
            or manifest.get("diagnostic") or manifest.get("formal") is False):
        raise ValueError(f"Invalid formal gate failure for {arm}, seed {seed}")


def qualify(main_run):
    return qualify_gate_failures(main_run, c5, kind="c5_gate_fallback_qualification")


def qualify_gate_failures(main_run, study, *, kind, verify_gate=None):
    main_run = main_run.resolve(strict=True)
    store = FrozenInputs()
    label = kind.split("_", 1)[0].upper()
    state = store.read(main_run, "state.json")
    pipeline = load_pipeline(ROOT / "configs/pipelines" / f"{study.MAIN_PIPELINE}.toml")
    if (state["status"] != "failed" or state["smoke"] is not False or state["formal"] is not True
            or state["pipeline"]["name"] != pipeline.name or state["pipeline"]["sha256"] != pipeline.sha256
            or set(state["jobs"]) != set(pipeline.jobs)):
        raise ValueError(f"Gate fallback requires the terminal formal {label} main run")
    jobs = state["jobs"]
    failed = [key for key in study.TRAININGS if jobs[study.training_name(*key, "gate")]["status"] == "overfit_failed"]
    if not failed:
        raise ValueError(f"No formal overfit gate failures qualify for {label} fallback")
    failed_jobs = {study.training_name(*key, "gate") for key in failed}
    blocked = {study.ANALYSIS_JOB, study.REPORT_JOB}
    for arm, seed in failed:
        blocked.update(study.training_names(arm, seed) - failed_jobs)
    expected = dict.fromkeys(jobs, "completed") | dict.fromkeys(blocked, "blocked_dependency")
    expected.update(dict.fromkeys(failed_jobs, "overfit_failed"))
    for name, status in expected.items():
        if jobs[name]["status"] != status:
            raise ValueError(f"Unexpected main job status for {name}: expected {status}")
    if verify_gate is None:
        for arm, seed in failed:
            check_failed_gate(main_run, arm, seed, jobs[study.training_name(arm, seed, "gate")], store, study=study)
    else:
        for arm, seed in study.TRAININGS:
            verify_gate(main_run, arm, seed, jobs[study.training_name(arm, seed, "gate")], store=store)

    inputs = study.analysis_inputs(main_run, failed)
    reports = study.report_inputs(main_run, failed)
    for directory in inputs.values():
        store.bind(directory / "manifest.json")
    for directory in reports:
        store.bind(directory / "manifest.json")
        store.bind(directory / "metrics.json")
    if any(shards.sha256(Path(path)) != value for path, value in store.digests.items()):
        raise ValueError("The main run changed during C5 fallback qualification")
    return {"status": "completed", "kind": kind, "failed_gates": [list(p) for p in failed],
            "blocked_jobs": sorted(blocked), "artifacts": store.digests}


def read_qualification(main_run, path):
    record = json.loads(path.read_bytes())
    if record != qualify(main_run):
        raise ValueError("The main run or report inputs changed since C5 fallback qualification")
    return [tuple(pair) for pair in record["failed_gates"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        output = output_path(args.output, args.main_run, ROOT / "results/runs/c4_formal")
        record = qualify(args.main_run)
        with shards.empty_output(output):
            shards.write_json(output / "manifest.json", record)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
