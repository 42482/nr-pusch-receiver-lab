"""Validated dataset shards shared by file-based receivers."""

from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

from ..config.schema import require_legacy_layout
from ..paths import require_empty_output

SCHEMA = 1
_MU_SUPPORT = "Multi-user datasets and shards are planned for M2."


def read_json(path):
    return json.loads(Path(path).read_text())


@contextmanager
def writer_lock(directory):
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"Another writer owns {directory}") from exc
        yield
    finally:
        os.close(descriptor)


@contextmanager
def empty_output(directory):
    Path(directory).mkdir(parents=True, exist_ok=True)
    with writer_lock(directory):
        require_empty_output(directory)
        yield


@contextmanager
def _atomic_output(path, mode, *, overwrite=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode, dir=path.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            yield stream
            stream.close()
            if overwrite:
                os.replace(temporary, path)
            else:
                os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def write_json(path, value, *, overwrite=True):
    with _atomic_output(path, "w", overwrite=overwrite) as stream:
        stream.write(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def save_npz(path, **arrays):
    with _atomic_output(path, "wb") as stream:
        np.savez(stream, **arrays)


def load_npz(path, *, fields=None, field_error=None):
    with np.load(path, allow_pickle=False) as value:
        if fields is not None and (len(value.files) != len(fields) or set(value.files) != fields):
            raise ValueError(field_error)
        return {key: value[key] for key in value.files}


def verify_file(base, relative, expected):
    base = Path(base).resolve()
    path = (base / relative).resolve()
    if not path.is_relative_to(base) or sha256(path) != expected:
        raise ValueError(f"Invalid file or digest: {relative}")
    return path


def _dimension(layout, field):
    size = layout.get(field)
    if type(size) is not int or size <= 0:
        raise ValueError(f"Invalid layout dimension: {field}")
    return size


def observations(path, layout, layout_id=None):
    require_legacy_layout(layout.get("layout_version", 1), "Observation shards", _MU_SUPPORT)
    value = load_npz(path, fields={"frame_ids", "layout_id", "y", "no"},
                     field_error="Observation shards contain only frame IDs, layout, Y and noise")
    ids, y, no = value["frame_ids"], value["y"], value["no"]
    if value["layout_id"].ndim or (layout_id is not None and value["layout_id"].item() != layout_id):
        raise ValueError("Observation layout mismatch")
    if ids.dtype != np.int64 or ids.ndim != 1 or len(np.unique(ids)) != len(ids):
        raise ValueError("Frame IDs must be unique int64 values")
    shape = (len(ids), 1, 1, _dimension(layout, "num_ofdm_symbols"), _dimension(layout, "fft_size"))
    if y.dtype != np.complex64 or y.shape != shape:
        raise ValueError(f"Expected complex64 Y with shape {shape}")
    if no.dtype != np.float32 or no.shape != (len(ids),) or not (no > 0).all():
        raise ValueError("Expected positive float32 noise[B]")
    if not np.isfinite(y).all() or not np.isfinite(no).all():
        raise ValueError("Nonfinite observations")
    return value


def labels(path, ids, layout):
    require_legacy_layout(layout.get("layout_version", 1), "Label shards", _MU_SUPPORT)
    value = load_npz(path, fields={"frame_ids", "tb_bits", "mapper_bits"}, field_error="Unexpected label fields")
    if value["frame_ids"].dtype != np.int64 or not np.array_equal(value["frame_ids"], ids):
        raise ValueError("Labels and observations have different frame IDs")
    for key, field in (("tb_bits", "tb_size"), ("mapper_bits", "num_coded_bits")):
        bits = value[key]
        shape = (len(ids), 1, _dimension(layout, field))
        if bits.dtype != np.uint8 or bits.shape != shape or not (bits <= 1).all():
            raise ValueError(f"Invalid {key}")
    return value


def predictions(path, ids, layout, layout_id):
    require_legacy_layout(layout.get("layout_version", 1), "Prediction shards",
                          "Multi-user prediction replay is planned for M5.")
    value = load_npz(path, fields={"frame_ids", "layout_id", "llr"}, field_error="Unexpected prediction fields")
    if (value["frame_ids"].dtype != np.int64 or not np.array_equal(value["frame_ids"], ids)
            or value["layout_id"].ndim or value["layout_id"].item() != layout_id):
        raise ValueError("Predictions do not match observations")
    llr = value["llr"]
    shape = (len(ids), 1, _dimension(layout, "num_coded_bits"))
    if llr.dtype != np.float32 or llr.shape != shape or not np.isfinite(llr).all():
        raise ValueError(f"Expected finite float32 LLR with shape {shape}")
    return value


def require_legacy_manifest(manifest, consumer, support):
    system = manifest.get("system_config", {}).get("system", {})
    for section in (system, manifest.get("layout", {}), manifest):
        require_legacy_layout(section.get("layout_version", 1), consumer, support)


def read_manifest(path, *, consumer="Dataset shards", support=_MU_SUPPORT):
    manifest = read_json(Path(path) / "manifest.json")
    require_legacy_manifest(manifest, consumer, support)
    if manifest.get("schema_version") != SCHEMA or manifest.get("status") != "completed":
        raise ValueError(f"Incomplete/unsupported dataset: {path}")
    sizes = [entry["frames"] for entry in manifest["shards"]]
    if not sizes or any(type(size) is not int or size <= 0 for size in sizes) or sum(sizes) != manifest["frames"]:
        raise ValueError("Dataset frame count differs")
    for field in ("num_ofdm_symbols", "fft_size", "tb_size", "num_coded_bits"):
        _dimension(manifest["layout"], field)
    return manifest


def read_shard(path, manifest, shard, with_labels=False):
    require_legacy_manifest(manifest, "Dataset shards", _MU_SUPPORT)
    p = verify_file(path, shard["observations"], shard["observation_sha256"])
    obs = observations(p, manifest["layout"], manifest["layout_id"])
    if len(obs["frame_ids"]) != shard["frames"]:
        raise ValueError("Shard frame count differs")
    truth = None
    if with_labels:
        p = verify_file(path, shard["labels"], shard["label_sha256"])
        truth = labels(p, obs["frame_ids"], manifest["layout"])
    return obs, truth


def dataset(path, with_labels=False):
    manifest = read_manifest(path)
    all_ids = set()
    for shard in manifest["shards"]:
        obs, truth = read_shard(path, manifest, shard, with_labels)
        ids = obs["frame_ids"].tolist()
        if not all_ids.isdisjoint(ids):
            raise ValueError("Repeated frame IDs across shards")
        all_ids.update(ids)
        yield shard, obs, truth


class Reader:
    """Read samples by dataset position using a single-shard cache."""

    def __init__(self, path):
        self.path = Path(path)
        self.manifest = read_manifest(self.path)
        self.ends = np.cumsum([entry["frames"] for entry in self.manifest["shards"]])
        self.cached = None

    def fetch(self, start, size):
        index = int(np.searchsorted(self.ends, start, side="right"))
        if start < 0 or size <= 0 or index >= len(self.ends) or start + size > self.ends[index]:
            raise ValueError("Batch crosses a shard boundary")
        if self.cached is None or self.cached[0] != index:
            shard = self.manifest["shards"][index]
            obs, truth = read_shard(self.path, self.manifest, shard, with_labels=True)
            self.cached = index, obs, truth
        base = 0 if index == 0 else int(self.ends[index - 1])
        part = slice(start - base, start - base + size)
        return ({k: v[part] for k, v in self.cached[1].items() if k != "layout_id"},
                {k: v[part] for k, v in self.cached[2].items()})
