import csv
from dataclasses import is_dataclass, asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from os.path import commonpath
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tomllib

from ..provenance import collect
from ..data.shards import sha256


def registered_artifact(reference, root):
    """Read the entry and relative registry path for an @registry/name reference."""
    registry, slash, name = reference[1:].partition("/")
    if not reference.startswith("@") or not slash or not re.fullmatch(
            r"[\w-]+", registry) or not re.fullmatch(r"[\w.-]+", name):
        raise ValueError(f"Expected @registry/name: {reference}")
    path = Path("configs/artifacts") / f"{registry}.toml"
    with (Path(root) / path).open("rb") as stream:
        entry = tomllib.load(stream).get(name)
    if (not isinstance(entry, dict) or set(entry) != {"path", "sha256"}
            or not isinstance(entry["path"], str) or not isinstance(entry["sha256"], str)
            or not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])):
        raise ValueError(f"Missing or invalid artifact entry: {reference}")
    return path, entry


def resolve_artifact(reference, root, *, predictions=False):
    """Resolve a direct path or a verified entry rooted at the project directory."""
    expected = None
    if reference.startswith("@"):
        _, entry = registered_artifact(reference, root)
        path = Path(root) / entry["path"]
        expected = entry["sha256"]
    else:
        path = Path(reference).expanduser()
    path = path.resolve()
    actual = sha256(path / "manifest.json" if predictions else path)
    if expected is not None and actual != expected:
        raise ValueError(f"Artifact SHA256 mismatch: {reference}")
    return path, actual


def json_default(value):
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def write_json(path, value):
    # Publish by rename: a resume must never find a truncated manifest after an interrupted write.
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False,
                                    default=json_default, allow_nan=False) + "\n")
    os.replace(temporary, path)


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_config_copies(paths):
    """Where save_run_config archives each configuration file, without writing anything."""
    if not paths:
        return []
    common = Path(commonpath([path.parent for path in paths]))
    return [{"source": str(path), "copy": str(Path("configs") / path.relative_to(common))} for path in paths]


def save_run_config(output, paths, config, *, json_name="resolved_config.json"):
    """Archive the files used to resolve a configuration and the effective values."""
    copies = run_config_copies(paths)
    for path, copy in zip(paths or (), copies):
        destination = output / copy["copy"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        if path != destination.resolve():
            shutil.copy2(path, destination)
    write_json(output / json_name, config.to_dict())
    return copies


class RunArtifacts:
    def __init__(self, root, output, config_files, config, arguments, kind):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        self.path = Path(output).resolve() if output else root / "results" / f"{stamp}_{kind}"
        self.path.mkdir(parents=True, exist_ok=False)
        self.manifest = {"status": "running", "kind": kind, "arguments": arguments,
                         "started_utc": stamp, "config_path": str(config_files[0]),
                         "command": shlex.join([sys.executable, *sys.argv]),
                         "project_root": str(root), "provenance": collect(root)}
        self.log_path = self.path / "run.log"
        self.manifest["config_files"] = save_run_config(
            self.path, config_files, config, json_name="requested_config.json")
        files = sorted((root / "src").rglob("*.py")) + sorted((root / "scripts").glob("*"))
        environment_dir = self.path / "environment"
        environment_dir.mkdir()
        for name in ("pyproject.toml", "environments/main/environment.yml", "environments/main/conda-linux-64.lock",
                     "environments/main/requirements.lock.txt"):
            source = root / name
            if source.is_file():
                shutil.copy2(source, environment_dir / source.name)
                files.append(source)
        hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in files if p.is_file()}
        write_json(self.path / "source_hashes.json", hashes)
        self.write_manifest()

    def write_manifest(self):
        write_json(self.path / "manifest.json", self.manifest)

    def log(self, message):
        print(message, flush=True)
        with self.log_path.open("a") as file:
            file.write(message + "\n")

    def save_environment(self, snapshot):
        write_json(self.path / "environment.json", snapshot)
        result = subprocess.run([sys.executable, "-m", "pip", "freeze"],
                                text=True, capture_output=True, timeout=30)
        if result.returncode:
            raise RuntimeError("Could not record dependency versions: " + result.stderr)
        (self.path / "requirements.freeze.txt").write_text(result.stdout)
        check = subprocess.run([sys.executable, "-m", "pip", "check"],
                               text=True, capture_output=True, timeout=30)
        self.manifest["dependency_check_passed"] = check.returncode == 0
        (self.path / "dependency_check.txt").write_text(check.stdout + check.stderr)
        self.write_manifest()

    def finish(self, status, **values):
        self.manifest.update(status=status, finished_utc=datetime.now(timezone.utc).isoformat(), **values)
        self.write_manifest()


def plot_awgn(rows, path, title):
    import matplotlib.pyplot as plt
    points = [r for r in rows if r["scenario"] in ("awgn", "tdl-a")]
    if not points:
        return
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for key, total, color in (("ber", "total_bits", "C0"), ("bler", "total_blocks", "C1")):
        nonzero = [p for p in points if p[key] > 0]
        if nonzero:
            ax.semilogy([p["snr_db"] for p in nonzero], [p[key] for p in nonzero],
                        "o-", color=color, label=key.upper())
        zero = [p for p in points if p[key] == 0]
        if zero:
            # Display resolution markers rather than implying a positive estimate
            # or independent post-LDPC bit errors for a confidence interval.
            bounds = [1 / p[total] for p in zero]
            ax.semilogy([p["snr_db"] for p in zero], bounds, "v", color=color,
                        label=key.upper() + ": 0 observed (marker at 1/N)")
    ax.set(xlabel="Data-symbol Es/N0 (dB)", ylabel="Error rate", title=title)
    ax.grid(True, which="both", alpha=.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
