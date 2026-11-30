"""Export and verify the pinned upstream NRX source tree."""

import io
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
from tempfile import TemporaryDirectory

from ..data.shards import verify_file


def load_upstream_lock(root, source):
    lock = json.loads((Path(root) / "environments/nrx/upstream.json").read_text())
    if source.repository != lock["repository"] or source.commit != lock["commit"]:
        raise ValueError("NRX upstream repository or commit differs from lock")
    return lock


def _archive(root, lock, scratch):
    local = root.parent / "neural_rx"
    commit = lock["commit"]
    try:
        return subprocess.check_output(["git", "-C", str(local), "archive", commit], stderr=subprocess.PIPE)
    except subprocess.CalledProcessError:
        repository = scratch / "repository"
        subprocess.run(["git", "clone", "--no-checkout", lock["repository"], str(repository)], check=True)
        return subprocess.check_output(["git", "-C", str(repository), "archive", commit])


def _unpack(content, directory):
    with tarfile.open(fileobj=io.BytesIO(content), mode="r:*") as archive:
        for member in archive.getmembers():
            target = (directory / member.name).resolve()
            if not target.is_relative_to(directory) or not (member.isfile() or member.isdir()):
                raise ValueError("Unsafe upstream source archive")
        archive.extractall(directory, filter="data")


def _verify(root, lock):
    for name, expected in lock["files"].items():
        verify_file(root, name, expected)


def prepare_sources(root, source, *, destination=None):
    root = Path(root).resolve()
    lock = load_upstream_lock(root, source)
    cache = root / ".cache/nrx/upstream" / lock["commit"]
    target = Path(destination).resolve() if destination is not None else cache
    if not target.exists():
        scratch_root = root / ".cache/tmp"
        scratch_root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="nrx-upstream-", dir=scratch_root) as temporary:
            scratch = Path(temporary)
            staging = scratch / "source"
            staging.mkdir()
            if destination is None or not cache.is_dir():
                _unpack(_archive(root, lock, scratch), staging)
            else:
                for name in lock["files"]:
                    path = staging / name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(cache / name, path)
            _verify(staging, lock)
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                staging.rename(target)
            except OSError:
                if not target.is_dir():
                    raise
    _verify(target, lock)
    return {"upstream": str(target), "upstream_lock": lock}
