"""Validated dataset shards shared by file-based receivers."""

from contextlib import contextmanager
from dataclasses import asdict
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np

from ..config.schema import require_legacy_layout
from ..config.pusch import V2_MCS, mapper_order, v2_layout_id
from ..paths import require_empty_output

SCHEMA = 1
MU_SCHEMA = 2
MU_LAYOUT_FIELDS = ("layout_version", "num_tx", "num_rx_ant", "ue_table", "layout_id")
CHANNEL_INDEX_PATH = "channels/index.json"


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


def _topology(layout):
    version = layout.get("layout_version", 1)
    if version == 1:
        return 1, 1
    if version != 2:
        raise ValueError("Unsupported shard layout version")
    users = _dimension(layout, "num_tx")
    antennas = _dimension(layout, "num_rx_ant")
    if users not in (1, 2) or antennas not in (1, 2, 4):
        raise ValueError("Unsupported multi-user shard topology")
    return users, antennas


def observations(path, layout, layout_id=None, *, mobility=(), mixed_mobility=False):
    fields = {"frame_ids", "layout_id", "y", "no"}
    if mobility:
        fields.add("speed_mps")
    field_error = ("Unexpected mobility observation fields" if mobility else
                   "Observation shards contain only frame IDs, layout, Y and noise")
    value = load_npz(path, fields=fields, field_error=field_error)
    ids, y, no = value["frame_ids"], value["y"], value["no"]
    if layout.get("layout_version") == 2:
        if layout_id is not None and layout_id != layout.get("layout_id"):
            raise ValueError("Observation layout mismatch")
        layout_id = layout["layout_id"]
    if value["layout_id"].ndim or (layout_id is not None and value["layout_id"].item() != layout_id):
        raise ValueError("Observation layout mismatch")
    if ids.dtype != np.int64 or ids.ndim != 1 or len(np.unique(ids)) != len(ids):
        raise ValueError("Frame IDs must be unique int64 values")
    users, antennas = _topology(layout)
    shape = (len(ids), 1, antennas, _dimension(layout, "num_ofdm_symbols"), _dimension(layout, "fft_size"))
    if y.dtype != np.complex64 or y.shape != shape:
        raise ValueError(f"Expected complex64 Y with shape {shape}")
    if no.dtype != np.float32 or no.shape != (len(ids),) or not (no > 0).all():
        raise ValueError("Expected positive float32 noise[B]")
    if not np.isfinite(y).all() or not np.isfinite(no).all():
        raise ValueError("Nonfinite observations")
    if mobility:
        speed = value["speed_mps"]
        if speed.dtype != np.float32 or speed.shape != (len(ids), users):
            raise ValueError("Expected float32 speed_mps[B,U]")
        valid = np.zeros(len(ids), dtype=bool)
        for rule in mobility:
            valid |= ((speed >= rule["min_speed_mps"]) & (speed <= rule["max_speed_mps"])).all(axis=1)
        if mixed_mobility:
            valid |= np.isnan(speed).all(axis=1)
        if not valid.all():
            raise ValueError("Invalid recorded mobility speed")
    return value


def labels(path, ids, layout):
    value = load_npz(path, fields={"frame_ids", "tb_bits", "mapper_bits"}, field_error="Unexpected label fields")
    if value["frame_ids"].dtype != np.int64 or not np.array_equal(value["frame_ids"], ids):
        raise ValueError("Labels and observations have different frame IDs")
    users, _ = _topology(layout)
    for key, field in (("tb_bits", "tb_size"), ("mapper_bits", "num_coded_bits")):
        bits = value[key]
        shape = (len(ids), users, _dimension(layout, field))
        if bits.dtype != np.uint8 or bits.shape != shape or not (bits <= 1).all():
            raise ValueError(f"Invalid {key}")
    return value


def predictions(path, ids, layout, layout_id):
    value = load_npz(path, fields={"frame_ids", "layout_id", "llr"}, field_error="Unexpected prediction fields")
    if (value["frame_ids"].dtype != np.int64 or not np.array_equal(value["frame_ids"], ids)
            or value["layout_id"].ndim or value["layout_id"].item() != layout_id
            or (layout.get("layout_version") == 2 and layout_id != layout.get("layout_id"))):
        raise ValueError("Predictions do not match observations")
    llr = value["llr"]
    users, _ = _topology(layout)
    shape = (len(ids), users, _dimension(layout, "num_coded_bits"))
    if llr.dtype != np.float32 or llr.shape != shape or not np.isfinite(llr).all():
        raise ValueError(f"Expected finite float32 LLR with shape {shape}")
    return value


def require_legacy_manifest(manifest, consumer, support):
    system = manifest.get("system_config", {}).get("system", {})
    for section in (system, manifest.get("layout", {}), manifest):
        require_legacy_layout(section.get("layout_version", 1), consumer, support)


def pusch_identity(layout, *, mcs_index=9):
    mcs_index = layout.get("mcs_index", mcs_index)
    mcs = V2_MCS[mcs_index]
    keys = ("num_bits_per_symbol", "tb_size", "num_coded_bits", "target_coderate",
            "effective_information_coderate", "num_code_blocks", "ldpc", "ldpc_base_graph")
    return {"mcs_table": 1, "mcs_index": mcs_index, **{key: layout[key] for key in keys},
            "effective_coderate_with_crc": (mcs.tb_size + 16) / (624 * mcs.qm),
            "codec": layout.get("codec", mcs.codec)}


def validate_manifest_layout(manifest, directory=None):
    if manifest.get("schema_version") == SCHEMA:
        require_legacy_manifest(manifest, "Dataset schema 1", "Schema 2 is required for multi-user data.")
        return
    from ..config.loader import link_from_dataset
    layout = manifest["layout"]
    topology = _topology(layout)
    identity = manifest["identity"]
    fields = {field: layout.get(field) for field in MU_LAYOUT_FIELDS}
    if (fields["layout_version"] != 2 or not isinstance(fields["layout_id"], str)
            or any(manifest.get(field) != value for field, value in fields.items())
            or identity.get("layout") != fields or not identity.get("channel_model")
            or identity.get("system_config") != manifest["system_config"]):
        raise ValueError("Multi-user dataset layout identity differs")
    config = link_from_dataset(manifest["system_config"])
    s = config.system
    ue_table = json.loads(json.dumps([asdict(ue) for ue in config.ue_table]))
    if s.layout_version != 2 or (s.num_tx, s.num_rx_ant) != topology or fields["ue_table"] != ue_table:
        raise ValueError("Multi-user dataset layout or ordered UE table differs from the link configuration")
    mcs = V2_MCS[s.mcs_index]
    expected = mcs.layout
    if s.mcs_index == 9:
        expected.update(mcs_table=1, mcs_index=9, codec=mcs.codec)
        required = ("num_ofdm_symbols", "fft_size", "tb_size", "num_coded_bits")
        expected = {key: value for key, value in expected.items() if key in layout or key in required}
    else:
        expected.update(mcs_table=1, mcs_index=s.mcs_index, codec=mcs.codec, cyclic_prefix_samples=4,
                        data_re_order=mapper_order(mcs.qm))
    if fingerprint({key: layout.get(key) for key in expected}) != fingerprint(expected):
        raise ValueError("Multi-user dataset layout or codec differs from the configured MCS")
    if directory is not None and s.mcs_index != 9:
        path = verify_file(directory, manifest["layout_file"], manifest["layout_sha256"])
        grid = load_npz(path, fields={"type_grid", "pilots", "data_re_indices"}, field_error="Unexpected layout fields")
        if (grid["type_grid"].shape != (s.num_tx, 1, 14, 48)
                or grid["pilots"].shape != (s.num_tx, 1, 48)
                or grid["data_re_indices"].shape != (s.num_tx, 624, 2)
                or v2_layout_id(s, config.ue_table, layout["cyclic_prefix_samples"], grid) != fields["layout_id"]):
            raise ValueError("Multi-user dataset layout arrays or layout ID differ from the configured MCS")


def read_manifest(path, *, consumer=None, support=None):
    manifest = read_json(Path(path) / "manifest.json")
    if consumer is not None:
        require_legacy_manifest(manifest, consumer, support)
    if manifest.get("schema_version") not in (SCHEMA, MU_SCHEMA) or manifest.get("status") != "completed":
        raise ValueError(f"Incomplete/unsupported dataset: {path}")
    validate_manifest_layout(manifest, path)
    sizes = [entry["frames"] for entry in manifest["shards"]]
    if not sizes or any(type(size) is not int or size <= 0 for size in sizes) or sum(sizes) != manifest["frames"]:
        raise ValueError("Dataset frame count differs")
    for field in ("num_ofdm_symbols", "fft_size", "tb_size", "num_coded_bits"):
        _dimension(manifest["layout"], field)
    if manifest["schema_version"] == MU_SCHEMA:
        verify_file(path, manifest["layout_file"], manifest["layout_sha256"])
    return manifest


def read_shard(path, manifest, shard, with_labels=False):
    p = verify_file(path, shard["observations"], shard["observation_sha256"])
    identity = manifest.get("identity", {})
    mobility = identity.get("channel_model", {}).get("mobility", {})
    channel = shard.get("channel")
    mixed = False
    if channel is None and mobility:
        data = identity["data"]
        channels = (data["overfit_config"]["channel"],) if data["overfit"] else data["data"]["channels"]
        mixed = any(name not in mobility for name in channels)
        rules = tuple(mobility.values())
    else:
        rules = (mobility[channel],) if channel in mobility else ()
    obs = observations(p, manifest["layout"], manifest["layout_id"], mobility=rules, mixed_mobility=mixed)
    if len(obs["frame_ids"]) != shard["frames"]:
        raise ValueError("Shard frame count differs")
    truth = None
    if with_labels:
        p = verify_file(path, shard["labels"], shard["label_sha256"])
        truth = labels(p, obs["frame_ids"], manifest["layout"])
    return obs, truth


def channel_path(shard):
    return f"channels/{Path(shard['observations']).name.removesuffix('.obs.npz')}.npz"


def _channel_record(shard):
    record = shard.get("csi")
    if (not isinstance(record, dict) or record.get("path") != channel_path(shard)
            or not isinstance(record.get("sha256"), str)
            or any(type(record.get(key)) is not int for key in ("first_frame_id", "last_frame_id"))
            or record["first_frame_id"] < 0 or record["last_frame_id"] < record["first_frame_id"]):
        raise ValueError(f"Missing or invalid channel record for {shard['observations']}")
    return record


def channel_index(manifest):
    records = []
    for shard in manifest["shards"]:
        record = _channel_record(shard)
        if records and record["first_frame_id"] <= records[-1]["last_frame_id"]:
            raise ValueError("Channel index frame IDs must be strictly increasing across shards")
        records.append({key: shard[key] for key in ("observations", "observation_sha256", "frames")} | record)
    return {"schema_version": 1, "layout_id": manifest["layout_id"], "ue_table": manifest["ue_table"],
            "shards": records}


def _verify_channel_file(directory, path, digest):
    try:
        return verify_file(directory, path, digest)
    except FileNotFoundError as exc:
        raise ValueError(f"Missing channel file: {path}") from exc


def read_channel_index(directory, manifest):
    record = manifest.get("channel_index")
    if (manifest.get("schema_version") != MU_SCHEMA or not isinstance(record, dict)
            or record.get("path") != CHANNEL_INDEX_PATH or not isinstance(record.get("sha256"), str)):
        raise ValueError("Genie evaluation requires a dataset with a channel index (store_channel = true)")
    path = _verify_channel_file(directory, record["path"], record["sha256"])
    if read_json(path) != channel_index(manifest):
        raise ValueError("Channel index differs from committed dataset shards or ordered UE layout")
    return record["sha256"]


def channel_ue_table(manifest):
    return np.asarray(json.dumps(manifest["ue_table"], sort_keys=True, separators=(",", ":")))


def read_channel_shard(directory, manifest, shard, obs):
    record = _channel_record(shard)
    path = _verify_channel_file(directory, record["path"], record["sha256"])
    value = load_npz(path, fields={"frame_ids", "layout_id", "ue_table", "observation_sha256", "h_true"},
                     field_error="Unexpected channel shard fields")
    ids, h = value["frame_ids"], value["h_true"]
    if (ids.dtype != np.int64 or ids.shape != (shard["frames"],) or not len(ids)
            or (ids[1:] <= ids[:-1]).any() or not np.array_equal(ids, obs["frame_ids"])
            or ids[0] != record["first_frame_id"] or ids[-1] != record["last_frame_id"]):
        raise ValueError("Channel frame IDs must be strictly increasing and match observations and index")
    for key, expected in (("layout_id", manifest["layout_id"]), ("ue_table", channel_ue_table(manifest)),
                          ("observation_sha256", shard["observation_sha256"])):
        if not np.array_equal(value[key], expected):
            raise ValueError(f"Channel shard {key} differs from the ordered UE layout or observations")
    layout = manifest["layout"]
    users, antennas = _topology(layout)
    shape = (len(ids), 1, antennas, users, 1, layout["num_ofdm_symbols"], layout["fft_size"])
    if h.dtype != np.complex64 or h.shape != shape or not np.isfinite(h).all():
        raise ValueError(f"Expected finite complex64 h_true with shape {shape}")
    return h


def parse_points(value):
    try:
        points = tuple((channel, float(snr)) for channel, snr in
                       (item.split(":") for item in value.split(",")))
    except ValueError as exc:
        raise ValueError("Expected points in channel:snr form, separated by commas") from exc
    if any(not channel or not math.isfinite(snr) for channel, snr in points):
        raise ValueError("Every point needs a channel and a finite SNR")
    return points


def select_points(available, points):
    available = tuple(available)
    if points is None:
        return available
    wanted = set(points)
    if not wanted or wanted - set(available):
        raise ValueError(f"Empty point selection or unknown points: {sorted(wanted - set(available))}")
    return tuple(point for point in available if point in wanted)


def point_prefixes(manifest, points, frames_per_point):
    """Map observation shards to the consumed prefix length for fixed point selections."""
    if type(frames_per_point) is not int or frames_per_point <= 0:
        raise ValueError("Expected a positive frame prefix")
    remaining = dict.fromkeys(points, frames_per_point)
    plan = {}
    for entry in manifest["shards"]:
        point = entry.get("channel"), entry.get("snr_db")
        if remaining.get(point, 0):
            size = min(remaining[point], entry["frames"])
            remaining[point] -= size
            plan[entry["observations"]] = size
    if not plan or any(remaining.values()):
        raise ValueError("Dataset shard coverage is shorter than the requested point prefixes")
    return plan


def dataset(path, with_labels=False, *, observations=None):
    manifest = read_manifest(path)
    all_ids = set()
    for shard in manifest["shards"]:
        if observations is not None and shard["observations"] not in observations:
            continue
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
