#!/usr/bin/env python3
"""Inspect C7 gates after controller exit or qualify a pure gate failure.

For each preflight and start, use --workers .cache/workers.controller-only.toml.
Use c7_rawmask9 with --run results/runs/c7_smoke --smoke for diagnostics
and --run results/runs/c7_formal for the formal run. Keep monitoring the
main controller until it exits. Run --inspect before any resume and hold
the run on unconfirmed or mixed failures. For fallback_eligible, use
c7_rawmask9_gate_fallback with --run results/runs/c7_fallback.
After no_overfit_failed, verify each unknown job's Screen session and
process before using --reset-unknown. Use resume --max-hours to renew an
expired deadline. Resume uses the worker list saved in the main run.
"""

import argparse
from contextlib import ExitStack, contextmanager
import fcntl
import json
from pathlib import Path
import sys

from fm_receiver.config import load_experiment
from fm_receiver.data import shards
from fm_receiver.jobs.graph import load_pipeline
from fm_receiver.paths import output_path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import c7_common as c7  # noqa: E402
from scripts.check_c5_gate_failure import check_failed_gate, qualify_gate_failures  # noqa: E402
from scripts.verify_c4_inputs import FrozenInputs  # noqa: E402

KIND = "c7_gate_fallback_qualification"
ACTIVE_GATES = {"dispatching", "running", "unknown"}
FINISHED_GATES = {"completed", "overfit_failed", "failed", "interrupted", "budget_exhausted"}


def gate_status(main_run, arm, seed, job, *, store=None, study=c7):
    status, dispatch = job["status"], job.get("dispatch")
    if dispatch is None and status in ("pending", "blocked_dependency"):
        return status
    if not isinstance(dispatch, str) or not dispatch.isalnum():
        raise ValueError("Missing or invalid current gate dispatch")
    directory = main_run / "jobs" / study.training_name(arm, seed, "gate")
    if store is None:
        store = FrozenInputs()
    worker = store.read(directory, f"job-{dispatch}.status.json")
    manifest = store.read(directory / "output")
    result = worker["status"]
    if (worker["dispatch"] != dispatch or result not in FINISHED_GATES or manifest["status"] != result
            or (status not in ACTIVE_GATES and (status, job.get("exit_code")) != (result, worker["exit_code"]))):
        raise ValueError("Gate dispatch, run state and manifest disagree")
    if result == "overfit_failed":
        check_failed_gate(main_run, arm, seed, job | {"exit_code": worker["exit_code"]}, store, study=study)
    else:
        experiment, _ = load_experiment(study.experiment_path(arm))
        if ((manifest["label"], manifest["seed"], manifest["formal_training"], manifest["options"]["overfit"])
                != (experiment.label, seed, False, True)
                or (result == "completed" and (worker["exit_code"], manifest["overfit_passed"]) != (0, True))):
            raise ValueError("Gate artifact identity differs")
    return result


def qualify(main_run):
    return qualify_gate_failures(main_run, c7, kind=KIND, verify_gate=gate_status)


@contextmanager
def stopped_controller(main_run):
    with ExitStack() as stack:
        for name in ("launch.lock", "controller.lock"):
            path = main_run / name
            if path.is_file():
                lock = stack.enter_context(path.open("rb"))
                try:
                    fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise ValueError("Keep monitoring until the controller exits") from exc
        yield


def inspect(main_run, *, study=c7, qualifier=qualify):
    main_run = main_run.resolve(strict=True)
    label = study.MAIN_PIPELINE.split("_", 1)[0].upper()
    with stopped_controller(main_run):
        state = shards.read_json(main_run / "state.json")
        pipeline = load_pipeline(ROOT / "configs/pipelines" / f"{study.MAIN_PIPELINE}.toml")
        if (state["pipeline"]["name"], state["pipeline"]["sha256"], set(state["jobs"])) != (
                pipeline.name, pipeline.sha256, set(pipeline.jobs)):
            raise ValueError(f"Run state does not match the {label} main pipeline")
        gates = {}
        for arm, seed in study.TRAININGS:
            name = study.training_name(arm, seed, "gate")
            try:
                gates[name] = gate_status(main_run, arm, seed, state["jobs"][name], study=study)
            except (OSError, ValueError, KeyError, TypeError):
                gates[name] = "unconfirmed"
        record = {"gates": gates, "unknown_jobs": [name for name, job in state["jobs"].items()
                                                   if job["status"] == "unknown"]}
        if "unconfirmed" in gates.values():
            return record | {"status": "unconfirmed"}
        if "overfit_failed" not in gates.values():
            return record | {"status": "no_overfit_failed"}
        try:
            qualifier(main_run)
        except (OSError, ValueError, KeyError):
            return record | {"status": "mixed_failure"}
        return record | {"status": "fallback_eligible"}


def read_qualification(main_run, path, *, qualifier=qualify, label="C7"):
    record = shards.read_json(path)
    if record != qualifier(main_run):
        raise ValueError(f"The main run or report inputs changed since {label} gate fallback qualification")
    return [tuple(pair) for pair in record["failed_gates"]]


def main(*, study=c7, qualifier=qualify, inspector=inspect, description=__doc__):
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--main-run", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="Write a pure gate failure qualification")
    mode.add_argument("--inspect", action="store_true", help="Read gate dispatch records after controller exit")
    args = parser.parse_args()
    try:
        if args.inspect:
            print(json.dumps(inspector(args.main_run), indent=2))
        else:
            output = output_path(args.output, args.main_run, *study.datasets().values())
            record = qualifier(args.main_run)
            with shards.empty_output(output):
                shards.write_json(output / "manifest.json", record)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
