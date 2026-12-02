"""Dispatch a job graph under Screen and keep its run state on the controller."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import tomllib
from uuid import uuid4

from ..evaluation.artifacts import registered_artifact
from ..paths import data_path
from ..runtime import prepare_cache
from . import implementation_hashes
from .graph import load_pipeline, output_path, positive_hours
from .transport import Transport, Worker
from .worker import atomic_json, read_json, run_job

ROOT = Path(__file__).resolve().parents[3]
MAIN_PYTHON = ".conda/fm-receiver/bin/python"
ACTIVE = {"dispatching", "running", "unknown"}
RETRYABLE = {"failed", "overfit_failed", "interrupted", "budget_exhausted", "blocked_dependency"}
FINISHED = {"completed", "diagnostic_completed"}
COMMAND_ERRORS = (OSError, subprocess.SubprocessError, ValueError, RuntimeError)


class SourceChanged(RuntimeError):
    pass


def workers_from_file(path):
    if path.exists():
        with path.open("rb") as stream:
            workers = [Worker(**item) for item in tomllib.load(stream)["workers"]]
    else:
        workers = [Worker(socket.gethostname(), str(ROOT))]
    for worker in workers:
        root = Path(worker.root)
        if worker.local:
            data_path(root)
        if not root.is_absolute() or root == Path(root.anchor) or not worker.name or any(
                char in worker.name for char in ("/", "\\")) or not 0 < worker.port <= 65535 or worker.expected_gpus <= 0:
            raise ValueError("Invalid worker configuration")
    if not workers or len({worker.name for worker in workers}) != len(workers):
        raise ValueError("Worker names must be unique and at least one worker is required")
    return workers


def _failure(report, error, stage=None):
    report.update(ready=False, error=str(error))
    if stage:
        report["failed_stage"] = stage
    if isinstance(error, subprocess.CalledProcessError):
        report["detail"] = ((error.stdout or "") + (error.stderr or ""))[-2000:]


def _check_environment(transport, name, environment):
    root = Path(transport.worker.root)
    python = environment.executable(root)
    if name == "nrx":
        argv = [str(python), "-I", str(root / "src/fm_receiver/nrx/environment.py"), str(root)]
    else:
        code = ("import json,sys; from pathlib import Path; "
                f"assert Path(sys.prefix).resolve()==Path({str(python.parent.parent)!r}).resolve(); "
                "assert sys.prefix==sys.base_prefix; ")
        details = "'prefix':sys.prefix,'base_prefix':sys.base_prefix,'executable':sys.executable"
        if name == "main":
            code += ("import torch; assert torch.cuda.is_available(); "
                     "assert torch.__version__=='2.11.0+cu128'; ")
            details += ",'torch':torch.__version__,'cuda_runtime':torch.version.cuda"
        argv = [str(python), "-I", "-c", code + f"print(json.dumps({{{details}}}))"]
    result = json.loads(transport.command(argv).stdout)
    return {"ready": True, **result}


def preflight(transport, pipeline, check_python=True):
    worker = transport.worker
    report = {"worker": asdict(worker), "ready": False, "gpus": [], "environments": {},
              "environment_checked": check_python}
    stage = "connection"
    try:
        report["hostname"] = transport.command(["hostname"]).stdout.strip()
        stage = "gpu_inventory"
        raw = transport.command(["nvidia-smi", "--query-gpu=uuid,index,memory.free,name",
                                 "--format=csv,noheader,nounits"]).stdout
        for line in raw.splitlines():
            uuid, index, free, name = [value.strip() for value in line.split(",", 3)]
            report["gpus"].append({"uuid": uuid, "index": int(index), "free_mib": int(free), "name": name})
        stage = "gpu_capacity"
        if len(report["gpus"]) < worker.expected_gpus:
            raise RuntimeError("Fewer GPUs than expected; review worker configuration")
        report["gpus"] = report["gpus"][:worker.expected_gpus]
        report["ready"] = True
    except COMMAND_ERRORS as exc:
        _failure(report, exc, stage)
    if check_python and stage != "connection":
        for name, environment in pipeline.environments.items():
            try:
                report["environments"][name] = _check_environment(transport, name, environment)
            except COMMAND_ERRORS as exc:
                entry = report["environments"][name] = {}
                _failure(entry, exc)
        if report["ready"] and not any(item["ready"] for item in report["environments"].values()):
            _failure(report, "No pipeline environments passed", "project_environment")
    return report


def _node_hashes(transport):
    root = transport.worker.root
    code = ("import json; from pathlib import Path; from fm_receiver.jobs import implementation_hashes; "
            f"print(json.dumps(implementation_hashes(Path({root!r}))))")
    return json.loads(transport.command([str(Path(root) / MAIN_PYTHON), "-I", "-c", code]).stdout)


def _compatible(job, report):
    return (report.get("ready") and (not job.local_only or report.get("worker", {}).get("host") == "local")
            and all(report["environments"].get(env, {}).get("ready") for env in (job.environment, *job.requires)))


def _unavailable_jobs(pipeline, reports):
    return [job.name for job in pipeline.jobs.values() if not any(
        _compatible(job, report) for report in reports)]


def prepare_workers(workers, output, pipeline):
    """Deploy the main environment and report capabilities without submitting jobs."""
    output = data_path(output)
    output.mkdir(parents=True, exist_ok=False)
    state = {"status": "preparing", "training_started": False, "workers": {}}
    atomic_json(output / "state.json", state)
    expected_hashes = implementation_hashes(ROOT)
    for worker in workers:
        transport = Transport(ROOT, worker)
        log = output / f"{worker.name}-setup.log"
        entry = state["workers"][worker.name] = {"status": "checking" if worker.local else "deploying",
                                                 "log": str(log)}
        atomic_json(output / "state.json", state)
        print(f"[{worker.name}] environment preparation; logs: {output}", flush=True)
        try:
            if not worker.local:
                transport.connect()
                transport.deploy(log)
            entry.update(preflight(transport, pipeline))
            if entry["ready"]:
                entry["source_matches"] = _node_hashes(transport) == expected_hashes
                if not entry["source_matches"]:
                    _failure(entry, "Deployed source mismatch", "source_identity")
        except COMMAND_ERRORS as exc:
            _failure(entry, exc)
        entry["status"] = "ready" if entry["ready"] else "failed"
        atomic_json(output / "state.json", state)
    state["unavailable_jobs"] = _unavailable_jobs(pipeline, state["workers"].values())
    ready = all(entry["ready"] for entry in state["workers"].values()) and not state["unavailable_jobs"]
    state["status"] = "ready" if ready else "failed"
    atomic_json(output / "state.json", state)
    print(json.dumps(state, indent=2), flush=True)
    return 0 if ready else 2


def _node_run(transport, run_dir):
    if transport.worker.local:
        return run_dir
    return Path(transport.worker.root) / run_dir.relative_to(ROOT)


def _spec_path(run, name, dispatch):
    return output_path(run, name).parent / f"job-{dispatch}.json"


def _stage_artifacts(transport, references, local_dir, remote_dir):
    # Preserve registry-relative paths inside the run; historical files are only read.
    sent = set()
    for reference in references:
        registry, entry = registered_artifact(reference, ROOT)
        artifact = Path(entry["path"])
        if artifact.is_absolute() or ".." in artifact.parts:
            raise ValueError(f"Artifact input must be project-relative: {reference}")
        for relative in (registry, artifact):
            if relative in sent:
                continue
            path = local_dir / "inputs" / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            source = ROOT / relative
            directory = source.is_dir()
            if directory:
                shutil.copytree(source, path, dirs_exist_ok=True)
            else:
                shutil.copyfile(source, path)
            if not transport.worker.local:
                target = remote_dir / "inputs" / relative
                transport.command(["mkdir", "-p", str(target if directory else target.parent)])
                if directory:
                    transport.copy(str(path) + "/", str(target) + "/", delete=True)
                else:
                    transport.copy(path, target)
            sent.add(relative)


def start_job(transport, run_dir, pipeline, name, gpu, state, persist):
    job = state["jobs"][name]
    spec_job = pipeline.jobs[name]
    worker = transport.worker
    node_run = _node_run(transport, run_dir)
    local_output = output_path(run_dir, name)
    remote_output = output_path(node_run, name)
    local_dir, remote_dir = local_output.parent, remote_output.parent
    local_dir.mkdir(parents=True, exist_ok=True)
    transport.command(["mkdir", "-p", str(remote_dir)])
    retry = job["attempt"] > 0
    resume = bool(retry and spec_job.resume_when and (local_output / spec_job.resume_when).is_file())
    if not worker.local:
        for dependency in sorted(pipeline.references[name]):
            source, target = output_path(run_dir, dependency), output_path(node_run, dependency)
            transport.command(["mkdir", "-p", str(target)])
            transport.copy(str(source) + "/", str(target) + "/")
        if resume:
            transport.command(["mkdir", "-p", str(remote_output)])
            transport.copy(str(local_output) + "/", str(remote_output) + "/", delete=True)
    _stage_artifacts(transport, spec_job.artifacts, local_dir, remote_dir)
    root = Path(worker.root)
    socket_dir = root / ".cache/screen"
    transport.command(["mkdir", "-p", str(socket_dir)])
    transport.command(["chmod", "700", str(socket_dir)])
    _check_source(pipeline, state)
    remaining = (state["deadline_epoch"] - time.time()) / 3600
    if remaining <= 0:
        raise TimeoutError("Pipeline wall-clock budget exhausted before dispatch")
    job_max_hours = state.get("job_max_hours", pipeline.job_max_hours)
    argv, variables, prepend = pipeline.render(name, worker.root, node_run,
                                              resume=resume, smoke=state["smoke"], job_max_hours=job_max_hours)
    dispatch = uuid4().hex
    session = f"fmrx-job-{dispatch}"
    spec = {"name": name, "root": worker.root, "output": str(remote_dir), "dispatch": dispatch,
            "environment": spec_job.environment,
            "python": str(pipeline.environments[spec_job.environment].executable(worker.root)),
            "variables": variables, "path_prepend": prepend, "gpu_uuid": gpu,
            "source_hashes": state["source_hashes"], "max_hours": min(job_max_hours, remaining),
            "argv": argv, "archive_output": not resume, "smoke": state["smoke"]}
    local_spec = _spec_path(run_dir, name, dispatch)
    remote_spec = _spec_path(node_run, name, dispatch)
    atomic_json(local_spec, spec)
    if not worker.local:
        if retry and not resume and local_output.exists():
            local_output.rename(local_dir / f"output.attempt-{time.time_ns()}")
        transport.copy(local_spec, remote_spec)
    job.update(status="dispatching", worker=worker.name, gpu_uuid=gpu, session=session, dispatch=dispatch,
               started_epoch=time.time(), resumed=resume)
    persist()
    try:
        transport.command(["env", f"SCREENDIR={socket_dir}", "screen", "-c", str(root / "configs/screenrc"),
                           "-ln", "-L", "-Logfile", str(remote_dir / "screen.log"), "-dmS", session,
                           str(root / MAIN_PYTHON), "-I", str(root / "scripts/jobs.py"), "_job",
                           "--run", str(remote_spec)])
    except (OSError, subprocess.SubprocessError) as exc:
        # A lost launch response can still leave a live Screen session.
        if isinstance(exc, subprocess.CalledProcessError) and exc.returncode != 255:
            job.update(status="failed", error=str(exc))
        else:
            job["error"] = str(exc)
    else:
        job["status"] = "running"
    persist()


def _pull_job(transport, remote_dir, local_dir):
    with tempfile.TemporaryDirectory(dir=local_dir, prefix="pull-") as temporary:
        staging = Path(temporary)
        transport.copy(str(remote_dir) + "/", str(staging) + "/", pull=True,
                       excludes=("/output.attempt-*/", "/inputs/", "/job.lock"))
        for path in staging.iterdir():
            destination = local_dir / path.name
            if path.name == "output" and destination.exists():
                destination.rename(staging / "previous-output")
                try:
                    path.rename(destination)
                except OSError:
                    (staging / "previous-output").rename(destination)
                    raise
            else:
                path.replace(destination)


def _reset_job(job):
    attempt = job["attempt"] + 1
    job.clear()
    job.update(status="pending", attempt=attempt)


def _recover_dispatch(transport, status_path, job):
    socket_dir = Path(transport.worker.root) / ".cache/screen"
    session = job.get("session", f"fmrx-job-{job['dispatch']}")
    try:
        transport.command(["env", "LC_ALL=C", f"SCREENDIR={socket_dir}", "screen", "-S", session, "-Q", "windows"])
        session_exists = True
    except subprocess.CalledProcessError as exc:
        if exc.returncode != 1 or "No screen session found." not in (exc.stdout or "") + (exc.stderr or ""):
            raise
        session_exists = False
    try:
        transport.command(["test", "-e", str(status_path)])
    except subprocess.CalledProcessError as exc:
        if exc.returncode != 1:
            raise
        if not session_exists:
            dispatch = job["dispatch"]
            _reset_job(job)
            job.update(reset_reason="dispatch_without_session_or_status", previous_dispatch=dispatch)
            return True
    if session_exists:
        job.update(status="running")
        job.pop("error", None)
        return True
    return False


def _poll_job(transport, run_dir, name, job):
    spec = _spec_path(_node_run(transport, run_dir), name, job["dispatch"])
    status_path = spec.with_suffix(".status.json")
    try:
        status = transport.command(["cat", str(status_path)])
    except TimeoutError:
        raise
    except COMMAND_ERRORS as exc:
        try:
            if _recover_dispatch(transport, status_path, job):
                return
            status = transport.command(["cat", str(status_path)])
        except TimeoutError:
            raise
        except COMMAND_ERRORS:
            if time.time() - job["started_epoch"] > 60:
                job.update(status="unknown", error=f"Worker status unavailable: {exc}")
            return
    try:
        value = json.loads(status.stdout)
        if value.get("dispatch") != job["dispatch"]:
            raise ValueError("Unexpected worker dispatch")
        if value["status"] == "running":
            job["status"] = "running"
            if time.time() - value["heartbeat_epoch"] <= 180:
                return
            try:
                transport.command(["kill", "-0", str(value["worker_pid"])])
                return
            except subprocess.CalledProcessError as exc:
                if exc.returncode != 1:
                    raise
            if value.get("pid"):
                try:
                    transport.command(["kill", "-0", str(value["pid"])])
                except subprocess.CalledProcessError as exc:
                    if exc.returncode != 1:
                        raise
                else:
                    job.update(status="unknown", error="Worker exited while its job process is still alive")
                    return
            value = {"status": "interrupted", "error": "Detached worker exited without a terminal status"}
        if not transport.worker.local:
            _pull_job(transport, spec.parent, output_path(run_dir, name).parent)
    except COMMAND_ERRORS as exc:
        if time.time() - job["started_epoch"] > 60:
            job.update(status="unknown", error=f"Worker status or output unavailable: {exc}")
        return
    job.pop("error", None)
    job.update({key: value[key] for key in ("status", "exit_code", "error", "detail") if key in value})
    if job.pop("retry_after_cancel", False) and job["status"] in RETRYABLE:
        _reset_job(job)


def _stop_active(transports, run_dir, jobs, reason):
    for name, job in jobs.items():
        if job["status"] not in ACTIVE:
            continue
        transport = transports.get(job["worker"])
        if transport is None:
            job["error"] = "Could not request worker stop: worker transport unavailable"
            continue
        path = _spec_path(_node_run(transport, run_dir), name, job["dispatch"]).with_suffix(".cancel")
        try:
            transport.command(["sh", "-c", 'printf "%s\\n" "$1" > "$2"', "sh", reason, str(path)])
        except COMMAND_ERRORS as exc:
            job["error"] = f"Could not request worker stop: {exc}"
        job["cancel_requested"] = reason


def _candidates(job, transports, reports, used):
    candidates = []
    for name, transport in transports.items():
        report = reports[name]
        if _compatible(job, report):
            if job.gpu:
                candidates.extend((transport, gpu["uuid"]) for gpu in report["gpus"]
                                  if gpu["free_mib"] >= 8000 and gpu["uuid"] not in used)
            else:
                candidates.append((transport, None))
    return sorted(candidates, key=lambda pair: pair[0].worker.local == (job.prefer == "remote"))


def _check_source(pipeline, state):
    try:
        same = (state["pipeline"]["sha256"] == pipeline.sha256
                and hashlib.sha256(pipeline.path.read_bytes()).hexdigest() == pipeline.sha256
                and state["source_hashes"] == implementation_hashes(ROOT))
    except OSError as exc:
        raise SourceChanged("Could not verify pipeline sources") from exc
    if not same:
        raise SourceChanged("Pipeline configuration or source changed; start a new run")


def _preflight_workers(pipeline, transports, run_dir, source_hashes):
    reports = {}
    seen_gpus = set()
    for name, transport in transports.items():
        try:
            if not transport.worker.local:
                transport.deploy(run_dir / f"{name}-setup.log")
            report = preflight(transport, pipeline)
            if report["ready"] and not transport.worker.local and _node_hashes(transport) != source_hashes:
                _failure(report, "Deployed source mismatch", "source_identity")
            if report["ready"]:
                ids = {gpu["uuid"] for gpu in report["gpus"]}
                if seen_gpus & ids:
                    _failure(report, "GPU UUID already advertised by another worker", "gpu_inventory")
                else:
                    seen_gpus |= ids
        except TimeoutError:
            raise
        except COMMAND_ERRORS as exc:
            report = {}
            _failure(report, exc)
        reports[name] = report
    return reports


def _schedule(run_dir, pipeline, state, transports, persist):
    jobs, reports = state["jobs"], state["preflight"]
    while True:
        _check_source(pipeline, state)
        if time.time() >= state["deadline_epoch"]:
            raise TimeoutError("Pipeline wall-clock budget exhausted")
        for name, job in jobs.items():
            if job["status"] in ACTIVE:
                _poll_job(transports[job["worker"]], run_dir, name, job)
        if any(job["status"] == "source_changed" for job in jobs.values()):
            raise SourceChanged("Source changed on an execution node")
        statuses = {job["status"] for job in jobs.values()}
        if time.time() >= state["deadline_epoch"]:
            raise TimeoutError("Pipeline wall-clock budget exhausted")
        if statuses == {"completed"}:
            return "diagnostic_completed" if state["smoke"] else "completed"
        used = {job["gpu_uuid"] for job in jobs.values() if job["status"] in ACTIVE}
        for name in pipeline.dependencies:
            job = jobs[name]
            if job["status"] != "pending":
                continue
            definition = pipeline.jobs[name]
            deps = {jobs[dep]["status"] for dep in definition.deps}
            if deps & RETRYABLE:
                job["status"] = "blocked_dependency"
                continue
            if deps - {"completed"}:
                continue
            candidates = _candidates(definition, transports, reports, used)
            if not candidates:
                continue
            transport, gpu = candidates[0]
            try:
                start_job(transport, run_dir, pipeline, name, gpu, state, persist)
            except (TimeoutError, SourceChanged):
                raise
            except COMMAND_ERRORS as exc:
                job.update(status="failed", error=str(exc))
            if job["status"] in ACTIVE:
                used.add(gpu)
        persist()
        if time.time() >= state["deadline_epoch"]:
            raise TimeoutError("Pipeline wall-clock budget exhausted")
        statuses = {job["status"] for job in jobs.values()}
        if not statuses & {"running", "dispatching"}:
            return "blocked" if statuses & {"pending", "unknown"} else "failed"
        time.sleep(max(0, min(5, state["deadline_epoch"] - time.time())))


def controller(run_dir, pipeline, launch_id):
    state_path = run_dir / "state.json"
    with (run_dir / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = read_json(state_path)
        if state["launch_id"] != launch_id or state["status"] != "starting":
            raise RuntimeError("Controller launch has been superseded")

        def persist():
            state["heartbeat_epoch"] = time.time()
            atomic_json(state_path, state)

        state.update(controller_pid=os.getpid(), status="preflighting")
        persist()
        transports = {}
        stop_reason = None
        try:
            transports = {worker["name"]: Transport(ROOT, Worker(**worker)) for worker in state["workers"]}
            _check_source(pipeline, state)
            for transport in transports.values():
                transport.deadline_epoch = state["deadline_epoch"]
            state["preflight"] = _preflight_workers(pipeline, transports, run_dir, state["source_hashes"])
            state["unavailable_jobs"] = _unavailable_jobs(pipeline, state["preflight"].values())
            state["status"] = "running"
            persist()
            state["status"] = _schedule(run_dir, pipeline, state, transports, persist)
        except SourceChanged as exc:
            stop_reason = "source_changed"
            state.update(status=stop_reason, error=str(exc))
        except TimeoutError as exc:
            stop_reason = "budget_exhausted"
            state.update(status=stop_reason, error=str(exc))
        except BaseException as exc:
            state.update(status="controller_failed", error=str(exc))
            raise
        finally:
            if stop_reason:
                for transport in transports.values():
                    transport.deadline_epoch = None
                _stop_active(transports, run_dir, state["jobs"], stop_reason)
            persist()
        print(json.dumps({"status": state["status"], "run": str(run_dir)}, indent=2), flush=True)
        return 0 if state["status"] in FINISHED else 2


def _connect(workers):
    for worker in workers:
        if not worker.local:
            Transport(ROOT, worker).connect()


def _writable_run(path):
    run = data_path(path)
    if any(run.is_relative_to(ROOT / "results" / legacy) for legacy in ("pipelines", "nrx")):
        raise ValueError("New jobs cannot write to a historical run directory")
    return run


def _check_run_location(run, workers):
    if not run.is_relative_to(ROOT) and any(not worker.local for worker in workers):
        raise ValueError(f"Run directories must be inside the checkout ({ROOT}) when using remote workers")


def _launch(run, pipeline, state):
    socket_dir = ROOT / ".cache/screen"
    socket_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    socket_dir.chmod(0o700)
    os.environ["SCREENDIR"] = str(socket_dir)
    launch_id = uuid4().hex
    session = f"fmrx-{pipeline.name[:30]}-{launch_id[:12]}"
    state.update(status="starting", launch_id=launch_id, session=session)
    for key in ("controller_pid", "heartbeat_epoch", "error"):
        state.pop(key, None)
    state_path = run / "state.json"
    atomic_json(state_path, state)

    def confirmed(current):
        return (current.get("launch_id") == launch_id and current.get("controller_pid")
                and current.get("heartbeat_epoch", 0) >= state["started_epoch"])

    command = ["screen", "-c", str(ROOT / "configs/screenrc"), "-ln", "-L", "-Logfile",
               str(run / "controller.log"), "-dmS", session, sys.executable, "-I", str(ROOT / "scripts/jobs.py"),
               "_run", "--run", str(run), "--pipeline", str(pipeline.path), "--launch-id", launch_id]
    error = None
    try:
        subprocess.run(command, check=True)
    except (OSError, subprocess.SubprocessError) as exc:
        error = exc
    if error is None:
        for _ in range(50):
            try:
                current = read_json(state_path)
            except (OSError, ValueError):
                current = {}
            if confirmed(current):
                print(f"Pipeline submitted: {run}\nSession: {session}\n"
                      f"Inspect: SCREENDIR={shlex.quote(str(socket_dir))} screen -r {shlex.quote(session)}")
                return 0
            time.sleep(.1)
    try:
        with (run / "controller.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            current = read_json(state_path)
            if not confirmed(current):
                state.update(status="launch_failed" if error else "launch_unconfirmed",
                             error=str(error) if error else "Screen returned without a new controller heartbeat")
                atomic_json(state_path, state)
            else:
                state = current
    except BlockingIOError:
        state = read_json(state_path)
    print(json.dumps(state, indent=2))
    return 0 if confirmed(state) else 2


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("start", "status", "resume", "connect", "preflight",
                                           "prepare", "_run", "_job"))
    parser.add_argument("--pipeline", type=Path)
    parser.add_argument("--workers", type=Path, default=ROOT / "configs/workers.local.toml")
    parser.add_argument("--run", type=Path)
    parser.add_argument("--max-hours", type=float)
    parser.add_argument("--job-max-hours", type=float, help="On resume, replace the cumulative per-job time limit")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--reset-unknown", action="store_true",
                        help="On resume, retry unknown jobs after checking their Screen sessions")
    parser.add_argument("--launch-id", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.reset_unknown and args.action != "resume":
        parser.error("--reset-unknown requires resume")
    if args.job_max_hours is not None and args.action != "resume":
        parser.error("--job-max-hours requires resume")
    if args.action == "_job":
        if args.run is None:
            parser.error("_job requires --run")
        return run_job(args.run)
    if args.pipeline is None:
        parser.error("--pipeline is required")
    try:
        pipeline = load_pipeline(args.pipeline)
        hours = pipeline.max_hours if args.max_hours is None else positive_hours(args.max_hours, "--max-hours")
        if args.job_max_hours is not None:
            args.job_max_hours = positive_hours(args.job_max_hours, "--job-max-hours")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    base = ROOT / "results/runs" / pipeline.name
    if args.action == "status":
        paths = sorted(base.glob("*/state.json")) if args.run is None else [data_path(args.run) / "state.json"]
        if not paths:
            print("No pipeline has been started.")
            return 0
        state = read_json(paths[-1])
        if state.get("pipeline", {}).get("name") != pipeline.name:
            parser.error("Run belongs to a different pipeline")
        print(json.dumps(state, indent=2))
        for name, job in state.get("jobs", {}).items():
            if job["status"] == "unknown":
                print(f"Check Screen session {job.get('session', '(unrecorded)')} on {job.get('worker', '(unknown)')} "
                      f"for {name} before using resume --reset-unknown.", file=sys.stderr)
        return 0

    prepare_cache(ROOT)
    if args.action in ("resume", "_run") and args.run is None:
        parser.error(f"{args.action} requires --run")
    if args.action in ("prepare", "start", "resume", "_run"):
        default = ROOT / "results/worker_prepare" / pipeline.name if args.action == "prepare" else base
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        try:
            run = _writable_run(args.run or default / stamp)
        except ValueError as exc:
            parser.error(str(exc))
    if args.action == "_run":
        return controller(run, pipeline, args.launch_id)
    if args.action in ("connect", "preflight", "prepare", "start"):
        workers = workers_from_file(args.workers)
    if args.action == "connect":
        _connect(workers)
        return 0
    if args.action == "preflight":
        reports = [preflight(Transport(ROOT, worker), pipeline) for worker in workers]
        missing = _unavailable_jobs(pipeline, reports)
        print(json.dumps({"workers": reports, "unavailable_jobs": missing}, indent=2))
        return 0 if not missing and all(entry["ready"] for entry in reports) else 2
    if args.action == "prepare":
        return prepare_workers(workers, run, pipeline)

    if args.action == "start":
        try:
            _check_run_location(run, workers)
        except ValueError as exc:
            parser.error(str(exc))
        _connect(workers)
        run.mkdir(parents=True, exist_ok=False)
        state = {"pipeline": {"name": pipeline.name, "sha256": pipeline.sha256, "path": str(pipeline.path)},
                 "workers": [asdict(worker) for worker in workers],
                 "jobs": {name: {"status": "pending", "attempt": 0} for name in pipeline.jobs},
                 "source_hashes": implementation_hashes(ROOT), "smoke": args.smoke,
                 "formal": not args.smoke}
    with (run / "launch.lock").open("a") as submission:
        try:
            fcntl.flock(submission, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("A controller submission is already in progress")
        started = time.time()
        if args.action == "resume":
            try:
                with (run / "controller.lock").open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    state = read_json(run / "state.json")
            except BlockingIOError:
                parser.error("Controller is still active; use status instead of resume")
            if state.get("pipeline", {}).get("name") != pipeline.name:
                parser.error("Run belongs to a different pipeline or state format")
            try:
                _check_source(pipeline, state)
            except SourceChanged as exc:
                parser.error(str(exc))
            if args.smoke and not state["smoke"]:
                parser.error("Cannot switch an existing run to smoke mode")
            if state["status"] in FINISHED:
                print(f"Pipeline already {state['status']}: {run}")
                return 0
            deadline = state.get("deadline_epoch")
            if deadline is None:
                deadline = state["started_epoch"] + state["max_hours"] * 3600
            if args.max_hours is None and started >= deadline:
                parser.error("Pipeline deadline has expired; use resume --max-hours to set a new budget")
            workers = [Worker(**worker) for worker in state["workers"]]
            try:
                _check_run_location(run, workers)
            except ValueError as exc:
                parser.error(str(exc))
            _connect(workers)
            started = time.time()
            budget_change = {"epoch": started}
            if args.max_hours is None:
                if started >= deadline:
                    parser.error("Pipeline deadline has expired; use resume --max-hours to set a new budget")
                state["deadline_epoch"] = deadline
            else:
                new_deadline = started + hours * 3600
                budget_change.update({
                    "previous_deadline_epoch": deadline, "deadline_epoch": new_deadline,
                    "previous_max_hours": state["max_hours"], "max_hours": hours})
                state.update(max_hours=hours, deadline_epoch=new_deadline)
            if args.job_max_hours is not None:
                budget_change.update(previous_job_max_hours=state.get("job_max_hours", pipeline.job_max_hours),
                                     job_max_hours=args.job_max_hours)
                state["job_max_hours"] = args.job_max_hours
            if len(budget_change) > 1:
                state.setdefault("budget_changes", []).append(budget_change)
            for name, job in state["jobs"].items():
                if job["status"] == "unknown" and args.reset_unknown:
                    state.setdefault("unknown_resets", []).append({"job": name, "epoch": started,
                        "attempt": job["attempt"] + 1, "worker": job.get("worker"), "session": job.get("session"),
                        "reason": "manual_confirmation"})
                    _reset_job(job)
                elif job["status"] in RETRYABLE:
                    _reset_job(job)
                elif job["status"] in ACTIVE and job.get("cancel_requested"):
                    job["retry_after_cancel"] = True
        else:
            state.update(max_hours=hours, deadline_epoch=started + hours * 3600, job_max_hours=pipeline.job_max_hours)
        state["started_epoch"] = started
        return _launch(run, pipeline, state)
