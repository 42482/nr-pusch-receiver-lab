"""A detached job owns its GPU lock and records exit/timeout status."""

from pathlib import Path
import fcntl
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time

from ..paths import data_path
from ..runtime import prepare_cache
from . import implementation_hashes


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    path = Path(path)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(json.dumps(value, indent=2) + "\n")
            stream.close()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def _environment(root, spec):
    prepare_cache(root)
    env = dict(os.environ, PYTHONNOUSERSITE="1")
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env.update(spec.get("variables", {}))
    if spec.get("path_prepend"):
        env["PATH"] = os.pathsep.join([*spec["path_prepend"], env.get("PATH", os.defpath)])
    if spec.get("gpu_uuid"):
        env["CUDA_VISIBLE_DEVICES"] = spec["gpu_uuid"]
    return env


def _gpu_probe(spec, env, root):
    if spec.get("environment", "main") == "main":
        argv = [spec.get("python", sys.executable), "-I", "-c",
                "import torch; assert torch.cuda.is_available(); assert torch.cuda.device_count()==1"]
    else:
        argv = ["nvidia-smi", "-i", spec["gpu_uuid"], "--query-gpu=uuid", "--format=csv,noheader"]
    subprocess.run(argv, env=env, cwd=root, capture_output=True, text=True, check=True, timeout=30)


def _diagnostic_manifest(output, status):
    path = output / "manifest.json"
    if not output.is_dir():
        if status != "completed":
            return
        output.mkdir()
    manifest = read_json(path) if path.exists() else {"status": status}
    if not manifest.get("diagnostic") or manifest.get("formal") is not False:
        manifest.update(diagnostic=True, formal=False)
        atomic_json(path, manifest)


def _stop_process(child):
    try:
        os.killpg(child.pid, signal.SIGTERM)
        child.wait(timeout=120)
    except ProcessLookupError:
        child.wait()
    except subprocess.TimeoutExpired:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        child.wait()


def _run_command(spec, spec_path, root, directory, status, write_status, lock_fds):
    output = directory / "output"
    stop = []
    old_handlers = {sig: signal.signal(sig, lambda signum, frame: stop.append(signum))
                    for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM)}
    expected = spec.get("source_hashes")
    cancel = spec_path.with_suffix(".cancel")
    started = time.monotonic()

    def stop_reason():
        if stop:
            return "interrupted"
        if cancel.exists():
            return cancel.read_text().strip() or "interrupted"
        if expected is not None and implementation_hashes(root) != expected:
            return "source_changed"
        if time.monotonic() - started >= spec["max_hours"] * 3600:
            return "budget_exhausted"
        return None

    child = None
    try:
        write_status()
        env = _environment(root, spec)
        if spec.get("gpu_uuid"):
            _gpu_probe(spec, env, root)
        reason = stop_reason()
        if reason is None:
            if spec.get("archive_output") and output.exists():
                output.rename(directory / f"output.attempt-{time.time_ns()}")
            with (directory / "job.log").open("a") as log:
                # Keep both locks held if the worker dies before the command exits.
                child = subprocess.Popen(spec["argv"], cwd=root, env=env,
                                         stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                         pass_fds=lock_fds)
                status["pid"] = child.pid
                while child.poll() is None:
                    reason = stop_reason()
                    if reason:
                        _stop_process(child)
                        break
                    status["heartbeat_epoch"] = time.time()
                    write_status()
                    time.sleep(2)
            reason = reason or stop_reason()
        code = child.returncode if child else None
        status.update(status=reason or ("completed" if code == 0 else "failed"), exit_code=code)
        if code == 0:
            output.mkdir(exist_ok=True)
        if code == 2 and reason is None and (output / "manifest.json").is_file():
            result = read_json(output / "manifest.json").get("status")
            if result in ("budget_exhausted", "interrupted", "overfit_failed"):
                status["status"] = result
        if spec.get("smoke"):
            _diagnostic_manifest(output, status["status"])
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        status.update(status="failed", error=str(exc))
        if isinstance(exc, subprocess.CalledProcessError):
            status["detail"] = (exc.stderr or "")[-2000:]
    finally:
        if child is not None and child.poll() is None:
            _stop_process(child)
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)
        status["finished_epoch"] = time.time()
        write_status()
    return 0 if status["status"] == "completed" else 2


def run_job(spec_path):
    spec_path = data_path(spec_path)
    spec = read_json(spec_path)
    root = data_path(spec["root"])
    directory = data_path(spec["output"])
    directory.mkdir(parents=True, exist_ok=True)
    status_path = directory / "job_status.json"
    lock_dir = root / ".cache/locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    resource = spec.get("gpu_uuid") or "cpu-" + spec["name"]
    status = {"status": "running", "host": socket.gethostname(), "gpu_uuid": spec.get("gpu_uuid"),
              "name": spec["name"], "dispatch": spec.get("dispatch"), "started_epoch": time.time(),
              "heartbeat_epoch": time.time(), "worker_pid": os.getpid()}

    def write_status():
        atomic_json(status_path, status)
        if spec.get("dispatch"):
            atomic_json(spec_path.with_suffix(".status.json"), status)

    with (directory / "job.lock").open("a") as job_lock, (lock_dir / (resource + ".lock")).open("a") as lock:
        try:
            fcntl.flock(job_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            status.update(status="failed", error="Resource already locked")
            failure = spec_path.with_suffix(".status.json") if spec.get("dispatch") else status_path
            atomic_json(failure, status)
            return 2
        return _run_command(spec, spec_path, root, directory, status, write_status,
                            (job_lock.fileno(), lock.fileno()))
