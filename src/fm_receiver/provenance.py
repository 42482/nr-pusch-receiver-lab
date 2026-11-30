"""Record experiment sources without loading either ML framework."""

import hashlib
from pathlib import Path
import subprocess


def source_hashes(root):
    files = sorted((root / "src").rglob("*.py")) + sorted((root / "scripts").glob("*"))
    files += [root / "pyproject.toml"] + [root / "environments/main" / name for name in (
        "environment.yml", "requirements.lock.txt", "conda-linux-64.lock")]
    # Machine connection settings are local and never part of the source.
    local_workers = root / "configs/workers.local.toml"
    files += [p for p in sorted((root / "configs").rglob("*")) if p != local_workers]
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in files if p.is_file()}


def collect(root):
    root = Path(root)

    def git(*args):
        return subprocess.run(["git", "--no-optional-locks", *args], cwd=root,
                              capture_output=True, check=True).stdout

    try:
        commit = git("rev-parse", "HEAD").decode().strip()
        diff = git("diff", "HEAD", "--binary")
        untracked = git("ls-files", "--others", "--exclude-standard", "-z")
        dirty = bool(untracked or git("status", "--porcelain", "--untracked-files=no"))
        diff_sha256 = hashlib.sha256(diff + untracked).hexdigest()
    except (OSError, subprocess.CalledProcessError):
        commit = dirty = diff_sha256 = None

    locks = [root / "environments/main" / name for name in ("environment.yml", "conda-linux-64.lock", "requirements.lock.txt")]
    locks += sorted((root / "environments/nrx").rglob("*"))
    return {"git_commit": commit, "git_dirty": dirty, "git_diff_sha256": diff_sha256,
            "file_hashes": source_hashes(root),
            "environment_locks": {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in locks if p.is_file()}}


def changed_files(old, new):
    return {"added": sorted(new.keys() - old.keys()),
            "removed": sorted(old.keys() - new.keys()),
            "modified": sorted(name for name in old.keys() & new.keys() if old[name] != new[name])}
