"""Run receivers on a shared, persisted dataset and measure paired error counts."""

from collections import defaultdict
from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path
import re

import numpy as np
import torch

from .artifacts import resolve_artifact, write_csv
from .metrics import ErrorCounts, wilson95
from ..builders import build_pusch
from ..config.loader import link_from_dataset, parse_evaluation
from ..data import shards
from ..data.datasets import select_points
from ..data.schema import ObservationBatch
from ..paths import output_path
from ..provenance import collect
from ..receivers.registry import build_receiver
from ..runtime import resolve_device, seed_all

BATCH_SIZE = 16
_OPTIONS = {"b0": None, "b1": "checkpoint", "b2": "checkpoint", "decoder": "checkpoint", "nrx": "predictions"}
_FRAME_FIELDS = {"tb_error": np.dtype(bool), "crc_ok": np.dtype(bool), "bit_errors": np.dtype(np.int32)}


@dataclass(frozen=True)
class ReceiverSpec:
    name: str
    kind: str
    reference: str | None = None
    checkpoint_sha256: str | None = None


def parse_receiver(value):
    name, sep, description = value.partition("=")
    kind, separator, options = description.partition(":")
    if not sep or not name or not re.fullmatch(r"[\w.-]+", name) or kind not in _OPTIONS:
        raise ValueError(f"Expected receiver NAME=KIND[:key=value,...]: {value}")
    key = _OPTIONS[kind]
    option, equals, reference = options.partition("=")
    if key is None:
        if separator:
            raise ValueError(f"Receiver {kind} takes no options")
        return ReceiverSpec(name, kind)
    if not separator or option != key or not equals or not reference.strip() or "," in reference:
        raise ValueError(f"Receiver {kind} requires exactly one {key}=value option")
    return ReceiverSpec(name, kind, reference)


def _prediction_entries(path, dataset_sha256, manifest):
    recorded = shards.read_json(path / "manifest.json")
    shards.require_legacy_manifest(recorded, "NRX predictions", "Multi-user prediction replay is planned for M5.")
    if (recorded.get("status") != "completed" or recorded.get("dataset_sha256") != dataset_sha256
            or recorded.get("layout_id") != manifest["layout_id"]):
        raise ValueError("Predictions belong to another/incomplete dataset or layout")
    entries = {entry["observations"]: entry for entry in recorded["shards"]}
    if len(entries) != len(recorded["shards"]) or set(entries) != {
            entry["observations"] for entry in manifest["shards"]}:
        raise ValueError("Prediction shard coverage differs")
    return entries


def _digest_update(digest, y, bits):
    digest.update(y.tobytes())
    digest.update(bits.astype(np.float32).tobytes())


def _point_batches(directory, entries, manifest, replay_sources, components, all_ids, shard_digest):
    parts, remaining = [], BATCH_SIZE
    layout, layout_id = manifest["layout"], manifest["layout_id"]
    for entry in entries:
        obs, truth = shards.read_shard(directory, manifest, entry, with_labels=True)
        ids, y, no, tb = obs["frame_ids"], obs["y"], obs["no"], truth["tb_bits"]
        if not all_ids.isdisjoint(ids.tolist()):
            raise ValueError("Repeated frame IDs across shards")
        all_ids.update(ids.tolist())
        if shard_digest is not None:
            _digest_update(shard_digest, y, tb)
        replays = {}
        for name, (path, predictions) in replay_sources.items():
            pred = predictions[entry["observations"]]
            file = shards.verify_file(path, pred["predictions"], pred["sha256"])
            llr = shards.predictions(file, ids, layout, layout_id)["llr"]
            replays[name] = build_receiver("nrx", components, nrx_predictions=(ids, y, llr, layout_id))
        start = 0
        while start < len(ids):
            stop = min(start + remaining, len(ids))
            part = slice(start, stop)
            last_noise_batch = (stop + (BATCH_SIZE - 1 if stop == len(ids) else 0)) // BATCH_SIZE
            noise = entry.get("noise_batches", ())[start // BATCH_SIZE:last_noise_batch]
            parts.append((entry, (ids[part], y[part], no[part], tb[part]), replays, noise))
            remaining -= stop - start
            start = stop
            if remaining == 0:
                yield parts
                parts, remaining = [], BATCH_SIZE
    if parts:
        yield parts


def _record_frames(arrays, name, target, result):
    bit_errors = (target != result.tb_hat).sum(dim=(-2, -1), dtype=torch.int32).cpu().numpy()
    arrays[f"{name}/bit_errors"].append(bit_errors)
    arrays[f"{name}/tb_error"].append(bit_errors != 0)
    arrays[f"{name}/crc_ok"].append(result.tb_crc[:, 0].bool().cpu().numpy())


def _check_frame_counts(arrays, rows, tb_size, frames):
    ids = arrays["frame_ids"]
    if ids.dtype != np.int64 or ids.shape != (frames,) or len(np.unique(ids)) != frames or frames <= 0:
        raise ValueError("Per-frame file must contain the declared number of unique int64 frame IDs")
    for row in rows:
        name = row["receiver"]
        errors, crc, bits = (arrays[f"{name}/{field}"] for field in _FRAME_FIELDS)
        for field, array in zip(_FRAME_FIELDS, (errors, crc, bits)):
            if array.dtype != _FRAME_FIELDS[field] or array.shape != ids.shape:
                raise ValueError(f"Invalid per-frame {field} for {name}")
        actual = (len(ids), len(ids) * tb_size, int(errors.sum()), int(bits.sum()), int((~crc).sum()))
        expected = tuple(row[field] for field in ("total_blocks", "total_bits", "block_errors",
                                                  "bit_errors", "crc_failures"))
        if (actual != expected or not np.array_equal(errors, bits > 0)
                or (bits < 0).any() or (bits > tb_size).any()):
            raise ValueError(f"Per-frame aggregates differ for {name}: {actual} != {expected}")


def read_per_frame(output, entry, rows, tb_size):
    """Verify a point file and its agreement with the corresponding aggregate rows."""
    path = shards.verify_file(output, entry["path"], entry["sha256"])
    fields = {"frame_ids"} | {f"{row['receiver']}/{field}" for row in rows for field in _FRAME_FIELDS}
    arrays = shards.load_npz(path, fields=fields, field_error=f"Unexpected per-frame fields in {path}")
    _check_frame_counts(arrays, rows, tb_size, entry["frames"])
    return arrays


def _resume_per_frame(output, manifest, selected, names):
    entries = manifest.get("per_frame")
    if not isinstance(entries, list):
        raise ValueError("Invalid per-frame restart point coverage")
    points = tuple((entry["channel"], entry["snr_db"]) for entry in entries)
    if points != selected[:len(entries)] or (manifest["status"] == "completed" and points != selected):
        raise ValueError("Invalid per-frame restart point coverage")
    committed = set(points)
    rows_by_point = defaultdict(list)
    if entries:
        for row in shards.read_json(output / "metrics.json"):
            point = row["channel"], row["snr_db"]
            if point in committed:
                rows_by_point[point].append(row)
    rows, all_ids = [], set()
    for point, entry in zip(selected, entries):
        point_rows = rows_by_point[point]
        if [row["receiver"] for row in point_rows] != list(names):
            raise ValueError(f"Missing or unexpected metric rows for completed point {point}")
        arrays = read_per_frame(output, entry, point_rows, manifest["tb_size"])
        ids = arrays["frame_ids"].tolist()
        if not all_ids.isdisjoint(ids):
            raise ValueError("Repeated frame IDs across completed points")
        all_ids.update(ids)
        rows.extend(point_rows)
    return entries, rows, all_ids


def _evaluate_point(batches, device, layout_id, names, receivers, rule, digest, observation_digest, on_result,
                    frame_arrays):
    counts = {name: ErrorCounts() for name in names}
    total = 0
    for parts in batches:
        arrays = [part[1] for part in parts]
        ids, y, no, tb = arrays[0] if len(arrays) == 1 else [
            np.concatenate(values) for values in zip(*arrays)]
        if rule.digest == "batch":
            _digest_update(digest, y, tb)
        for array in (ids, y, no, tb):
            observation_digest.update(array.tobytes())
        observation_digest.update(layout_id.encode("utf-8"))
        batch = ObservationBatch(torch.from_numpy(ids), torch.from_numpy(y).to(device),
                                 torch.from_numpy(no).to(device)[:, None, None], layout_id)
        target = torch.from_numpy(tb).to(device)
        if frame_arrays is not None:
            frame_arrays["frame_ids"].append(ids)
        for name, receiver in receivers.items():
            result = receiver(batch)
            counts[name].update(target, result)
            if frame_arrays is not None:
                _record_frames(frame_arrays, name, target, result)
        start = 0
        for entry, (part_ids, _, _, _), replays, noise in parts:
            end = start + len(part_ids)
            if replays:
                part = slice(start, end)
                observation = batch if len(parts) == 1 else ObservationBatch(
                    batch.frame_ids[part], batch.y[part], batch.no[part], layout_id)
                for name, replay in replays.items():
                    result = replay(observation)
                    counts[name].update(target[part], result)
                    if frame_arrays is not None:
                        _record_frames(frame_arrays, name, target[part], result)
                    if on_result is not None:
                        on_result(name, entry, result)
            for stats in noise:
                for counter in counts.values():
                    counter.add_noise(*stats)
            start = end
        total += len(ids)
        if rule.stop == "adaptive" and total >= rule.min_frames and all(
                counter.block_errors >= rule.target_block_errors for counter in counts.values()):
            break
    return counts


@torch.inference_mode()
def evaluate(directory, specs, output, root, *, device=None, points=None, resume=False, columns=None,
             stop=None, min_frames=None, target_block_errors=None, digest=None, on_result=None,
             artifact_root=None, per_frame=False):
    """Evaluate one dataset, optionally saving per-frame results for point-wise restart."""
    directory = Path(directory)
    output = output_path(output, directory)
    metadata = shards.read_manifest(directory, consumer="Paired evaluation",
                                    support="Multi-user evaluation is planned for M3.")
    dataset_sha256 = shards.sha256(directory / "manifest.json")
    overrides = {key: value for key, value in dict(stop=stop, min_frames=min_frames,
                 target_block_errors=target_block_errors, digest=digest).items() if value is not None}
    rule = parse_evaluation(metadata.get("testset", {}).get("evaluation", {}), **overrides)
    grouped = defaultdict(list)
    for entry in metadata["shards"]:
        grouped[entry.get("channel"), entry.get("snr_db")].append(entry)
    if set(grouped) == {(None, None)} and "testset" not in metadata:
        if points is not None:
            raise ValueError("Point selection requires a test dataset")
    elif any(channel is None or snr is None for channel, snr in grouped):
        raise ValueError("Test shards require channel and SNR at every point")
    selected = select_points(grouped, points)
    specs = [parse_receiver(spec) if isinstance(spec, str) else spec for spec in specs]
    if not specs or len({spec.name for spec in specs}) != len(specs):
        raise ValueError("Provide at least one receiver with a unique name")
    columns = dict(columns or {})
    reserved = {"receiver", "kind", "channel", "snr_db", "input_sha256", "observation_sha256", *ErrorCounts().to_dict(),
                *wilson95(0, 1)}
    if reserved.intersection(columns):
        raise ValueError("Constant columns cannot override metrics")
    records, sources, replay_sources = {}, {}, {}
    for spec in specs:
        record = records[spec.name] = {"kind": spec.kind, "reference": spec.reference}
        key = _OPTIONS[spec.kind]
        if key is not None:
            predictions = spec.kind == "nrx"
            path, actual = resolve_artifact(spec.reference, artifact_root or root, predictions=predictions)
            if spec.checkpoint_sha256 is not None and spec.checkpoint_sha256 != actual:
                raise ValueError(f"Checkpoint SHA256 mismatch: {path}")
            output_path(output, path if predictions else path.parent)
            sources[spec.name] = path
            record.update({key: str(path), "sha256": actual})
            if predictions:
                replay_sources[spec.name] = (path, _prediction_entries(path, dataset_sha256, metadata))

    config = link_from_dataset(metadata["system_config"])
    device = resolve_device(device or config.runtime.device)
    provenance = collect(root)
    hashes = provenance["file_hashes"]
    identity = {"dataset_sha256": dataset_sha256, "device": device, "batch_size": BATCH_SIZE,
                "receivers": {name: {key: record[key] for key in ("kind", "sha256") if key in record}
                              for name, record in records.items()},
                "receiver_order": list(records), "evaluation": asdict(rule), "columns": columns,
                "points": [list(point) for point in selected], "source_hashes": hashes}
    if per_frame:
        identity["per_frame"] = True
    output.mkdir(parents=True, exist_ok=resume)
    with shards.writer_lock(output):
        manifest_path = output / "manifest.json"
        previous_manifest = shards.read_json(manifest_path) if manifest_path.exists() else None
        previous = previous_manifest["identity"] if previous_manifest is not None else {}
        if previous and {k: v for k, v in previous.items() if k != "checkpoint_provenance"} != identity:
            raise ValueError("Evaluation restart requires identical inputs/source/checkpoints")
        entries, rows, all_ids = [], [], set()
        if per_frame and previous_manifest is not None:
            entries, rows, all_ids = _resume_per_frame(output, previous_manifest, selected, records)
        seed_all(config.runtime.seed, device, config.runtime.cpu_threads)
        components = build_pusch(config, device)
        layout_id = metadata["layout_id"]
        if components.adapter.layout_id != layout_id:
            raise ValueError("Dataset resource layout mismatch")
        receivers = {spec.name: build_receiver(spec.kind, components, checkpoint=sources.get(spec.name),
                                               checkpoint_sha256=records[spec.name].get("sha256"),
                                               device=device, hashes=provenance["file_hashes"])
                     for spec in specs if spec.kind != "nrx"}
        checkpoint_provenance = {name: receiver.checkpoint_provenance
                                 for name, receiver in receivers.items() if records[name]["kind"] != "b0"}
        if previous.get("checkpoint_provenance", checkpoint_provenance) != checkpoint_provenance:
            raise ValueError("Evaluation restart requires identical checkpoint provenance")
        identity["checkpoint_provenance"] = checkpoint_provenance
        manifest = {"status": "running", "kind": "paired_evaluation", "identity": identity,
                    "dataset_name": directory.resolve().name,
                    "dataset_sha256": identity["dataset_sha256"], "receivers": records, "evaluation": asdict(rule),
                    "points": [{"channel": channel, "snr_db": snr,
                                "frames": sum(entry["frames"] for entry in grouped[channel, snr])}
                               for channel, snr in selected],
                    "tb_size": metadata["layout"]["tb_size"], "provenance": provenance,
                    "paired_observations": True, "restarted_from_beginning": resume}
        if per_frame:
            manifest["per_frame"] = entries
            manifest["restarted_from_beginning"] = resume and not entries
        shards.write_json(manifest_path, manifest)
        try:
            for index, (channel, snr) in enumerate(selected[len(entries):], start=len(entries)):
                input_digest, observation_digest = hashlib.sha256(), hashlib.sha256()
                batches = _point_batches(directory, grouped[channel, snr], metadata, replay_sources, components,
                                         all_ids, input_digest if rule.digest == "shard" else None)
                frame_arrays = defaultdict(list) if per_frame else None
                counts = _evaluate_point(batches, device, layout_id, records, receivers, rule,
                                         input_digest, observation_digest, on_result, frame_arrays)
                point_rows = []
                for name, counter in counts.items():
                    point_rows.append({"receiver": name, "kind": records[name]["kind"], "channel": channel,
                                       "snr_db": snr, "input_sha256": input_digest.hexdigest(),
                                       "observation_sha256": observation_digest.hexdigest(), **counter.to_dict(),
                                       **wilson95(counter.block_errors, counter.total_blocks), **columns})
                if per_frame:
                    arrays = {key: np.concatenate(parts) for key, parts in frame_arrays.items()}
                    relative = f"per_frame/{index:06d}.npz"
                    frames = len(arrays["frame_ids"])
                    try:
                        _check_frame_counts(arrays, point_rows, manifest["tb_size"], frames)
                    except ValueError as exc:
                        raise AssertionError(str(exc)) from exc
                    shards.save_npz(output / relative, **arrays)
                    entry = {"path": relative, "sha256": shards.sha256(output / relative),
                             "channel": channel, "snr_db": snr, "frames": frames}
                rows.extend(point_rows)
                shards.write_json(output / "metrics.json", rows)
                if per_frame:
                    # Publishing the index commits the point. A crash before this can leave an uncommitted
                    # file or metric rows, which the next attempt overwrites.
                    entries.append(entry)
                    shards.write_json(manifest_path, manifest)
                location = "training dataset" if channel is None else f"{channel} {snr:g} dB"
                print(f"Paired {location}: " + ", ".join(
                      f"{name} {counter.block_errors}/{counter.total_blocks}" for name, counter in counts.items()),
                      flush=True)
            write_csv(output / "metrics.csv", rows)
            manifest.update(status="completed", rows=len(rows))
        except BaseException as exc:
            manifest.update(status="failed", error=str(exc))
            raise
        finally:
            shards.write_json(manifest_path, manifest)
        return rows
