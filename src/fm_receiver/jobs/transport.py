"""System SSH with persistent connections; credentials are never serialized."""

from dataclasses import dataclass
from pathlib import Path
import hashlib
import io
import os
import re
import shlex
import subprocess
import tempfile
import time

from ..paths import data_path
from . import implementation_hashes


_MIRROR_DIRS = ("src", "scripts", "configs", "environments")
DEPLOY_SCOPE = (*_MIRROR_DIRS, "pyproject.toml")
_REQUIRED_FILES = {
    "pyproject.toml", "src/fm_receiver/__init__.py",
    "scripts/run_jobs.sh", "scripts/jobs.py", "scripts/setup_env.sh", "scripts/setup_nrx_env.sh",
    "configs/screenrc",
    "environments/main/environment.yml", "environments/main/requirements.lock.txt",
    "environments/main/conda-linux-64.lock",
    "environments/nrx/conda-linux-64.lock", "environments/nrx/requirements.lock.txt",
    "environments/nrx/upstream.json",
}


def _git(root, *args, input=None):
    try:
        result = subprocess.run(["git", "-C", str(root), *args], input=input, capture_output=True, timeout=60)
    except subprocess.TimeoutExpired:
        raise RuntimeError(f"git {args[0]} timed out after 60s") from None
    if result.returncode:
        if args[0] == "diff" and result.returncode == 1:
            raise RuntimeError("Uncommitted changes in deployment scope")
        raise RuntimeError(f"git {args[0]} failed with exit code {result.returncode}")
    return result.stdout


def _records(output):
    if output and not output.endswith(b"\0"):
        raise RuntimeError("Truncated NUL-delimited Git output")
    return output.split(b"\0")[:-1]


def _check_checkout(root, sha):
    _git(root, "diff", "--quiet", sha, "--", *DEPLOY_SCOPE)
    _git(root, "diff", "--cached", "--quiet", sha, "--", *DEPLOY_SCOPE)
    status = _git(root, "status", "--porcelain=v1", "-z", "--no-renames",
                  "--untracked-files=all", "--ignored=matching", "--", *DEPLOY_SCOPE)
    for entry in _records(status):
        if entry[:3] != b"!! ":
            raise RuntimeError("Unexpected working tree entry in deployment scope")
        path = entry[3:].removesuffix(b"/")
        parts = path.split(b"/")
        if (b"__pycache__" in parts or any(part.endswith(b".egg-info") for part in parts)
                or parts[-1].endswith(b".pyc") or path == b"configs/workers.local.toml"):
            continue
        raise RuntimeError("Unexpected ignored entry in deployment scope")


def _deploy_tree(root, sha):
    tree = {}
    for entry in _records(_git(root, "ls-tree", "-r", "-z", "--full-tree", sha, "--", *DEPLOY_SCOPE)):
        header, raw_path = entry.split(b"\t", 1)
        mode, kind, oid = header.split(b" ")
        if kind != b"blob" or mode not in (b"100644", b"100755") or not re.fullmatch(rb"[0-9a-f]{40}", oid):
            raise RuntimeError("Expected regular files with SHA-1 blob IDs in deployment tree")
        name = os.fsdecode(raw_path)
        parts = name.split("/")
        in_scope = name == "pyproject.toml" or (len(parts) > 1 and parts[0] in _MIRROR_DIRS)
        if not in_scope or name in tree or any(part in ("", ".", "..") for part in parts):
            raise RuntimeError("Invalid path in deployment tree")
        if any(part in ("__pycache__", "workers.local.toml") or part.endswith((".tmp", ".egg-info"))
               for part in parts):
            raise RuntimeError("Tracked file conflicts with deployment exclusions")
        tree[name] = (oid, 0o755 if mode == b"100755" else 0o644)
    missing = _REQUIRED_FILES - tree.keys()
    if missing:
        raise RuntimeError(f"Missing required deployment files: {', '.join(sorted(missing))}")
    return tree


def _write_blobs(root, destination, tree):
    requests = b"".join(oid + b"\n" for oid, _ in tree.values())
    batch = io.BytesIO(_git(root, "cat-file", "--batch", input=requests))
    for name, (oid, mode) in tree.items():
        header = re.fullmatch(rb"([0-9a-f]{40}) blob ([0-9]+)\n", batch.readline())
        if not header or header[1] != oid:
            raise RuntimeError("Invalid git cat-file blob header")
        size = int(header[2])
        content = batch.read(size)
        if len(content) != size or batch.read(1) != b"\n":
            raise RuntimeError("Invalid git cat-file blob length or terminator")
        digest = hashlib.sha1(b"blob %d\0" % size + content).hexdigest().encode("ascii")
        if digest != oid:
            raise RuntimeError("Git blob checksum mismatch")
        path = destination / name
        if not path.parent.resolve().is_relative_to(destination):
            raise RuntimeError("Deployment path escapes snapshot directory")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(content)
        os.chmod(path, mode)
    if batch.read(1):
        raise RuntimeError("Unexpected trailing git cat-file output")


def build_deploy_snapshot(root, destination):
    """Export a single verified commit into an empty snapshot directory."""
    try:
        root = Path(root).resolve()
        if _git(root, "rev-parse", "--show-toplevel").removesuffix(b"\n") != os.fsencode(root):
            raise RuntimeError("Deployment requires the Git top-level directory")
        sha = _git(root, "rev-parse", "--verify", "HEAD^{commit}").removesuffix(b"\n")
        if not re.fullmatch(rb"[0-9a-f]{40}", sha):
            raise RuntimeError("Deployment requires a SHA-1 repository")
        sha = sha.decode("ascii")
        _check_checkout(root, sha)
        tree = _deploy_tree(root, sha)
        destination = Path(destination).resolve()
        _write_blobs(root, destination, tree)
        files = {str(p.relative_to(destination)) for p in destination.rglob("*") if p.is_file()}
        if files != tree.keys():
            raise RuntimeError("Snapshot file set differs from deployment tree")
        hashes = implementation_hashes(destination)
        if files != hashes.keys():
            raise RuntimeError("Deployment tree and hashed file sets differ")
        if hashes != implementation_hashes(root):
            raise RuntimeError("Deployment snapshot and working tree hashes differ")
        return sha
    except (OSError, subprocess.SubprocessError, ValueError, OverflowError) as exc:
        raise RuntimeError(f"Cannot build deployment snapshot: {exc}") from exc


@dataclass
class Worker:
    name: str
    root: str
    host: str = "local"
    user: str | None = None  # None: let SSH pick the login (current user or ~/.ssh/config)
    port: int = 22
    expected_gpus: int = 1

    @property
    def local(self):
        return self.host == "local"

    @property
    def address(self):
        return f"{self.user}@{self.host}" if self.user else self.host


class Transport:
    def __init__(self, project_root, worker):
        self.root, self.worker = Path(project_root), worker
        self.deadline_epoch = None
        self.ssh_dir = self.root / ".cache/ssh"
        self.ssh_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.ssh_dir.chmod(0o700)
        key = hashlib.sha256(f"{worker.address}:{worker.port}".encode()).hexdigest()[:16]
        self.control = self.ssh_dir / ("c-" + key)

    def _timeout(self, seconds):
        if self.deadline_epoch is None:
            return seconds
        remaining = self.deadline_epoch - time.time()
        if remaining <= 0:
            raise TimeoutError("Pipeline wall-clock budget exhausted")
        return min(seconds, remaining)

    def ssh(self, interactive=False):
        w = self.worker
        return ["ssh", "-p", str(w.port), "-o", "ConnectTimeout=10",
                "-o", "ControlMaster=auto", "-o", "ControlPersist=24h",
                "-o", f"ControlPath={self.control}",
                "-o", f"UserKnownHostsFile={self.ssh_dir / 'known_hosts'}",
                "-o", "StrictHostKeyChecking=accept-new",
                "-o", f"BatchMode={'no' if interactive else 'yes'}"]

    def connect(self):
        if not self.worker.local:
            check = subprocess.run([*self.ssh(), "-O", "check",
                                    self.worker.address],
                                   capture_output=True, text=True)
            if check.returncode == 0:
                return
            subprocess.run([*self.ssh(interactive=True), "-MNf",
                            self.worker.address], check=True)

    def command(self, argv, timeout=30):
        timeout = self._timeout(timeout)
        if self.worker.local:
            return subprocess.run(argv, capture_output=True, text=True, timeout=timeout, check=True)
        return subprocess.run([*self.ssh(), self.worker.address,
                               shlex.join([str(x) for x in argv])],
                              capture_output=True, text=True, timeout=timeout, check=True)

    def shell(self, command, timeout=30):
        return self.command(["bash", "-c", command], timeout)

    def copy(self, source, destination, pull=False, excludes=(), delete=False, checksum=False):
        args = ["rsync", "-a", "--exclude=*.tmp"]
        if delete:
            args.append("--delete")
        if checksum:
            args.append("--checksum")
        for exclude in excludes:
            args.append("--exclude=" + exclude)
        if self.worker.local:
            if Path(source).resolve() == Path(destination).resolve():
                return
        else:
            args += ["-e", shlex.join(self.ssh())]
            remote = f"{self.worker.address}:"
            if pull:
                source = remote + shlex.quote(str(source))
            else:
                destination = remote + shlex.quote(str(destination))
        subprocess.run([*args, str(source), str(destination)], check=True, timeout=self._timeout(1800))

    def deploy(self, log_path=None):
        if self.worker.local:
            return
        worker_root = Path(self.worker.root)
        if not worker_root.is_absolute() or worker_root == Path(worker_root.anchor) or ".." in worker_root.parts:
            raise ValueError("Remote worker requires an absolute project directory")
        try:
            parent = data_path(self.root / ".cache/deploy")
            parent.mkdir(parents=True, exist_ok=True)
            temporary = tempfile.TemporaryDirectory(dir=parent)
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"Cannot create deployment snapshot: {exc}") from exc
        try:
            snapshot = Path(temporary.name)
            build_deploy_snapshot(self.root, snapshot)
            self._check_deploy_targets(worker_root)
            for name in _MIRROR_DIRS:
                self.copy(str(snapshot / name) + "/", str(worker_root / name) + "/",
                          excludes=("__pycache__/", "*.egg-info/", "/workers.local.toml"),
                          delete=True, checksum=True)
            self.copy(snapshot / "pyproject.toml", worker_root / "pyproject.toml", checksum=True)
            self._setup_environment(log_path)
        finally:
            temporary.cleanup()

    def _check_deploy_targets(self, worker_root):
        # Test links independently of existence so dangling links also fail.
        self.shell(f"""set -e
root={shlex.quote(str(worker_root))}
if [ -L "$root" ]; then
    echo 'Refusing a symbolic link as the worker root' >&2
    exit 2
fi
marker="$root/.fmrx-worker"
if [ -e "$root" ]; then
    if [ -L "$marker" ] || [ ! -f "$marker" ]; then
        echo 'Refusing to overwrite an unmanaged worker directory' >&2
        exit 2
    fi
fi
for name in {shlex.join(_MIRROR_DIRS)}; do
    path="$root/$name"
    if [ -L "$path" ] || {{ [ -e "$path" ] && [ ! -d "$path" ]; }}; then
        echo "Invalid worker directory: $name" >&2
        exit 2
    fi
done
path="$root/pyproject.toml"
if [ -L "$path" ] || {{ [ -e "$path" ] && [ ! -f "$path" ]; }}; then
    echo 'Invalid worker pyproject.toml' >&2
    exit 2
fi
mkdir -p "$root"
touch "$marker"
""")

    def _setup_environment(self, log_path):
        target = shlex.quote(self.worker.root)
        log_path = data_path(log_path or self.root / "results/worker_setup" /
                             f"{self.worker.name}-{time.time_ns()}.log")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        # Only the manager executable is discovered here; the project prefix is fresh.
        manager_paths = [str(Path(self.worker.root).parent / name / "bin")
                         for name in ("anaconda3", "miniconda3", "miniforge3")]
        command = (f"set -o pipefail; cd {target}; export PATH=" +
                   shlex.quote(":".join(manager_paths)) +
                   ":\"$HOME/anaconda3/bin:$HOME/miniconda3/bin:$HOME/miniforge3/bin:$PATH\"; "
                   "export CONDA_PKGS_DIRS=" +
                   shlex.quote(str(Path(self.worker.root) / ".cache/conda/pkgs")) + "; "
                   "bash scripts/setup_env.sh 2>&1 | tee worker-setup.log")
        argv = ["bash", "-c", command]
        with log_path.open("w") as stream:
            result = subprocess.run([*self.ssh(), self.worker.address,
                                     shlex.join(argv)], stdout=stream,
                                    stderr=subprocess.STDOUT, timeout=self._timeout(1800))
        if result.returncode:
            raise RuntimeError(f"Worker environment setup failed; inspect {log_path}")
