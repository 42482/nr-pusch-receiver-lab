"""Run receivers on a shared, persisted dataset and measure paired error counts."""

from collections import defaultdict
from dataclasses import asdict
import hashlib
from pathlib import Path

import numpy as np
import torch

from .artifacts import resolve_artifact, write_csv
from .metrics import ErrorCounts, MapperCounts, ue_labels, wilson95
from .oracle import _check_layout
from ..builders import build_pusch
from ..config.loader import link_from_dataset, parse_evaluation
from ..config.pusch import V2_MCS
from ..data import shards
from ..data.datasets import select_points
from ..data.schema import ObservationBatch
from ..paths import output_path
from ..provenance import collect
from ..receivers.registry import RECEIVER_REFERENCES, ROUND_DIAGNOSTIC_KINDS, ReceiverSpec as ReceiverSpec
from ..receivers.registry import (build_pilot_override_receiver, build_receiver, check_receiver_layout,
                                  parse_receiver as parse_receiver)
from ..runtime import resolve_device, seed_all

BATCH_SIZE = 16
_FRAME_FIELDS = {"tb_error": np.dtype(bool), "crc_ok": np.dtype(bool), "bit_errors": np.dtype(np.int32)}
_COUNTS = ("total_blocks", "total_bits", "block_errors", "bit_errors", "crc_failures")


def _prediction_entries(path, dataset_sha256, manifest, *, recorded=None, points=None, frames_per_point=None):
    if recorded is None:
        recorded = shards.read_json(path / "manifest.json")
    if manifest.get("layout_version") == 2:
        if any(recorded.get(key) != manifest[key] for key in shards.MU_LAYOUT_FIELDS) or (
                ("codec" in manifest["layout"] or "nrx_cycle" in recorded or "pilot_override" in recorded)
                and recorded.get("pusch") != shards.pusch_identity(manifest["layout"])):
            raise ValueError("NRX prediction layout or ordered UE table differs")
    else:
        shards.require_legacy_manifest(recorded, "NRX predictions", "Use a v2 dataset for multi-user replay.")
    if (recorded.get("status") != "completed" or recorded.get("dataset_sha256") != dataset_sha256
            or recorded.get("layout_id") != manifest["layout_id"]):
        raise ValueError("Predictions belong to another/incomplete dataset or layout")
    entries = {entry["observations"]: entry for entry in recorded["shards"]}
    if "coverage" in recorded:
        if (frames_per_point is None or points is None or recorded.get("diagnostic") is not True
                or recorded.get("formal") is not False or recorded["coverage"] != {
                    "points": [list(point) for point in points], "frames_per_point": frames_per_point}):
            raise ValueError("NRX prediction prefix differs from the diagnostic evaluation")
        plan = shards.point_prefixes(manifest, points, frames_per_point)
        if plan != {name: entry.get("frames") for name, entry in entries.items()}:
            raise ValueError("Prediction prefix shard coverage differs")
    elif set(entries) != {entry["observations"] for entry in manifest["shards"]}:
        raise ValueError("Prediction shard coverage differs")
    if len(entries) != len(recorded["shards"]):
        raise ValueError("Prediction shard coverage differs")
    if "pilot_override" in recorded:
        override = recorded["pilot_override"]
        if (override.get("target_dataset_sha256") != dataset_sha256
                or override.get("target_layout_id") != manifest["layout_id"]
                or any(entry.get("layout_id") != manifest["layout_id"] for entry in entries.values())):
            raise ValueError("NRX pilot override target dataset or layout differs")
    return entries


def _digest_update(digest, y, bits):
    digest.update(y.tobytes())
    digest.update(bits.astype(np.float32).tobytes())


def _observation_digest_update(digest, layout_id, *arrays):
    for array in arrays:
        digest.update(array.tobytes())
    digest.update(layout_id.encode("utf-8"))


def _point_batches(directory, entries, manifest, replay_sources, components, all_ids, shard_digest,
                   *, perfect_csi=False, frame_limit=None, mapper_metrics=False):
    parts, remaining = [], BATCH_SIZE
    layout, layout_id = manifest["layout"], manifest["layout_id"]
    multi_user = layout.get("layout_version") == 2
    for entry in entries:
        obs, truth = shards.read_shard(directory, manifest, entry, with_labels=True)
        ids, y, no, tb = obs["frame_ids"], obs["y"], obs["no"], truth["tb_bits"]
        csi = shards.read_channel_shard(directory, manifest, entry, obs) if perfect_csi else None
        if frame_limit is not None:
            limit = min(len(ids), frame_limit)
            frame_limit -= limit
            ids, y, no, tb = (array[:limit] for array in (ids, y, no, tb))
            if csi is not None:
                csi = csi[:limit]
        if not all_ids.isdisjoint(ids.tolist()):
            raise ValueError("Repeated frame IDs across shards")
        all_ids.update(ids.tolist())
        if shard_digest is not None:
            _digest_update(shard_digest, y, tb)
        replays = {}
        for name, (path, predictions) in replay_sources.items():
            pred = predictions[entry["observations"]]
            file = shards.verify_file(path, pred["predictions"], pred["sha256"])
            llr = shards.predictions(file, obs["frame_ids"][:pred.get("frames")], layout, layout_id)["llr"][:len(ids)]
            replay = (dict(frame_ids=ids, y=y, llr=llr, layout_id=layout_id, layout=layout, no=no)
                      if multi_user else (ids, y, llr, layout_id))
            replays[name] = build_receiver("nrx", components, nrx_predictions=replay)
        start = 0
        while start < len(ids):
            stop = min(start + remaining, len(ids))
            part = slice(start, stop)
            if multi_user:
                # Re-encode with the configured RNTIs to catch even a joint TB/Mapper axis swap.
                encoder = components.adapter.encoder
                bits = torch.from_numpy(tb[part]).to(encoder.device, dtype=torch.float32)
                if not np.array_equal(encoder(bits).cpu().numpy(), truth["mapper_bits"][part]):
                    raise ValueError(f"TB and Mapper labels differ in configured UE order: {entry['labels']}")
            last_noise_batch = (stop + (BATCH_SIZE - 1 if stop == entry["frames"] else 0)) // BATCH_SIZE
            noise = entry.get("noise_batches", ())[start // BATCH_SIZE:last_noise_batch]
            parts.append((entry, (ids[part], y[part], no[part], tb[part]), replays, noise,
                          csi[part] if perfect_csi else None, truth["mapper_bits"][part] if mapper_metrics else None))
            remaining -= stop - start
            start = stop
            if remaining == 0:
                yield parts
                parts, remaining = [], BATCH_SIZE
        if frame_limit == 0:
            break
    if parts:
        yield parts


def _record_frames(arrays, name, target, result, multi_user):
    bit_errors = (target != result.tb_hat).sum(dim=-1, dtype=torch.int32).cpu().numpy()
    crc = result.tb_crc.bool().cpu().numpy()
    if not multi_user:
        bit_errors, crc = bit_errors[:, 0], crc[:, 0]
    arrays[f"{name}/bit_errors"].append(bit_errors)
    arrays[f"{name}/tb_error"].append(bit_errors != 0)
    arrays[f"{name}/crc_ok"].append(crc)


def mu_layout(manifest):
    """Return the bound v2 layout identity, or an empty mapping for historical evaluations."""
    if manifest.get("layout_version", 1) != 2:
        shards.require_legacy_manifest(manifest, "Evaluation", "Invalid evaluation layout.")
        if manifest.get("identity", {}).get("layout_version", 1) != 1:
            raise ValueError("Evaluation layout identity differs from the manifest")
        return {}
    layout = {field: manifest.get(field) for field in shards.MU_LAYOUT_FIELDS}
    table = layout["ue_table"]
    if (not isinstance(table, list) or len(table) not in (1, 2)
            or type(layout["num_tx"]) is not int or layout["num_tx"] != len(table)
            or type(layout["num_rx_ant"]) is not int or layout["num_rx_ant"] not in (1, 2, 4)
            or not isinstance(layout["layout_id"], str) or not layout["layout_id"]
            or any(not isinstance(ue, dict) or type(ue.get("port")) is not int or ue["port"] not in (0, 2)
                   or type(ue.get("n_rnti")) is not int or not 1 <= ue["n_rnti"] <= 65519
                   or ue.get("tb_n_id") != 1 or ue.get("dmrs_n_id") != [1, 1] or ue.get("n_scid") != 0
                   for ue in table)
            or any(len({ue[key] for ue in table}) != len(table) for key in ("port", "n_rnti"))
            or any(manifest.get("identity", {}).get(key) != value for key, value in layout.items())):
        raise ValueError("Invalid evaluation layout identity or ordered UE table")
    return layout


def _mu_row_groups(rows, ue_table, names=None):
    groups = defaultdict(list)
    for row in rows:
        groups[row["receiver"]].append(row)
    if names is not None and set(groups) != set(names):
        raise ValueError("Receiver coverage differs")
    labels = ue_labels(ue_table)
    for group in groups.values():
        if len(group) != len(labels) or any(
                any(key not in row or type(row[key]) is not type(value) or row[key] != value
                    for key, value in label.items())
                for row, label in zip(group, labels)):
            raise ValueError("Metric rows do not match the ordered UE table")
    return groups


def validate_mu_point(rows, names, ue_table, tb_size, max_frames, *, fixed):
    groups = _mu_row_groups(rows, ue_table, names)
    if not groups or type(max_frames) is not int or max_frames <= 0 or type(tb_size) is not int or tb_size <= 0:
        raise ValueError("Invalid evaluation point dimensions")
    reference = rows[0]
    frames = reference.get("frames")
    if type(frames) is not int or not 0 < frames <= max_frames or (fixed and frames != max_frames):
        raise ValueError("Invalid evaluated frame count")
    for key in ("input_sha256", "observation_sha256"):
        if not isinstance(reference.get(key), str) or not reference[key] or any(
                row.get(key) != reference[key] for row in rows):
            raise ValueError(f"Receivers did not use paired inputs ({key})")
    for overall, *users in groups.values():
        for row in (overall, *users):
            blocks = frames * len(ue_table) if row is overall else frames
            bits = blocks * tb_size
            limits = dict(zip(_COUNTS, (blocks, bits, blocks, bits, blocks), strict=True))
            if (type(row.get("frames")) is not int or row["frames"] != frames
                    or row.get("total_blocks") != blocks or row.get("total_bits") != bits
                    or any(type(row.get(key)) is not int or not 0 <= row[key] <= limit for key, limit in limits.items())
                    or row.get("bler") != row["block_errors"] / blocks or row.get("ber") != row["bit_errors"] / bits):
                raise ValueError("Invalid paired frame, TB or bit counts")
        histogram = overall.get("frame_block_error_histogram")
        if (any(overall[key] != sum(row[key] for row in users) for key in _COUNTS)
                or not isinstance(histogram, list) or len(histogram) != len(ue_table) + 1
                or any(type(value) is not int or value < 0 for value in histogram)
                or sum(histogram) != frames
                or sum(ue_errors * count for ue_errors, count in enumerate(histogram)) != overall["block_errors"]):
            raise ValueError("Overall metrics disagree with UE counts or frame clusters")
    return frames


def _check_frame_counts(arrays, rows, tb_size, frames, ue_table=None):
    ids = arrays["frame_ids"]
    if ids.dtype != np.int64 or ids.shape != (frames,) or len(np.unique(ids)) != frames or frames <= 0:
        raise ValueError("Per-frame file must contain the declared number of unique int64 frame IDs")
    if ue_table is not None:
        _mu_row_groups(rows, ue_table)
    shape = (frames, len(ue_table)) if ue_table is not None else ids.shape
    for row in rows:
        name = row["receiver"]
        errors, crc, bits = (arrays[f"{name}/{field}"] for field in _FRAME_FIELDS)
        for field, array in zip(_FRAME_FIELDS, (errors, crc, bits)):
            if array.dtype != _FRAME_FIELDS[field] or array.shape != shape:
                raise ValueError(f"Invalid per-frame {field} for {name}")
        if ue_table is not None:
            if row["frames"] != frames:
                raise ValueError(f"Per-frame frame count differs for {name}")
            if row["ue"] is not None:
                errors, crc, bits = (array[:, row["ue"]] for array in (errors, crc, bits))
            else:
                histogram = np.bincount(errors.sum(axis=1), minlength=len(ue_table) + 1).tolist()
                if histogram != row["frame_block_error_histogram"]:
                    raise ValueError(f"Per-frame clusters differ for {name}")
        actual = (errors.size, errors.size * tb_size, int(errors.sum()), int(bits.sum()), int((~crc).sum()))
        expected = tuple(row[field] for field in _COUNTS)
        if (actual != expected or not np.array_equal(errors, bits > 0)
                or (bits < 0).any() or (bits > tb_size).any()):
            raise ValueError(f"Per-frame aggregates differ for {name}: {actual} != {expected}")


def read_per_frame(output, entry, rows, tb_size, *, ue_table=None):
    """Verify a point file and its agreement with the corresponding aggregate rows."""
    if ue_table is None and "observation_sha256" in entry:
        ue_table = mu_layout(shards.read_json(Path(output) / "manifest.json")).get("ue_table")
    if ue_table is not None and any(
            not entry.get(key) or row.get(key) != entry[key] for row in rows
            for key in ("input_sha256", "observation_sha256")):
        raise ValueError("Per-frame inputs differ from the metric rows")
    path = shards.verify_file(output, entry["path"], entry["sha256"])
    fields = {"frame_ids"} | {f"{row['receiver']}/{field}" for row in rows for field in _FRAME_FIELDS}
    arrays = shards.load_npz(path, fields=fields, field_error=f"Unexpected per-frame fields in {path}")
    _check_frame_counts(arrays, rows, tb_size, entry["frames"], ue_table)
    return arrays


def _record_privileged_read(reads, entry, ids, source):
    record = (entry["csi"] if source == "channel_reads" else
              {"path": entry["labels"], "sha256": entry["label_sha256"]})
    part = reads.setdefault(record["path"], {"path": record["path"], "sha256": record["sha256"],
                            "observation_sha256": entry["observation_sha256"],
                            "first_frame_id": int(ids[0]), "frames": 0})
    part["last_frame_id"] = int(ids[-1])
    part["frames"] += len(ids)


def read_round_diagnostics(output, entry, ids, users):
    record = entry.get("round_diagnostics")
    if not isinstance(record, dict) or not all(isinstance(record.get(key), str) for key in ("path", "sha256")):
        raise ValueError("Missing round diagnostics index")
    path = shards.verify_file(output, record["path"], record["sha256"])
    arrays = shards.load_npz(path)
    if (not np.array_equal(arrays.pop("frame_ids", None), ids) or not arrays
            or any(array.shape != (len(ids), users) for array in arrays.values())):
        raise ValueError(f"Invalid round diagnostics in {path}")
    return arrays


def _resume_per_frame(output, manifest, selected, names, *, dataset_source, privileged, round_diagnostics):
    ue_table = mu_layout(manifest).get("ue_table")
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
    access = {source: [] for source in privileged}
    for point, entry in zip(selected, entries):
        point_rows = rows_by_point[point]
        overall = point_rows if ue_table is None else [row for row in point_rows if row.get("ue") is None]
        if [row["receiver"] for row in overall] != list(names):
            raise ValueError(f"Missing or unexpected metric rows for completed point {point}")
        arrays = read_per_frame(output, entry, point_rows, manifest["tb_size"], ue_table=ue_table)
        if round_diagnostics:
            read_round_diagnostics(output, entry, arrays["frame_ids"], len(ue_table))
        ids = arrays["frame_ids"].tolist()
        if not all_ids.isdisjoint(ids):
            raise ValueError("Repeated frame IDs across completed points")
        all_ids.update(ids)
        rows.extend(point_rows)
        if privileged:
            directory, dataset, grouped = dataset_source
            reads = {source: {} for source in privileged}
            start = 0
            for shard in grouped[point]:
                if start == len(ids):
                    break
                obs, _ = shards.read_shard(directory, dataset, shard, with_labels="oracle_data_reads" in privileged)
                if "channel_reads" in privileged:
                    shards.read_channel_shard(directory, dataset, shard, obs)
                consumed = obs["frame_ids"][:len(ids) - start]
                end = start + len(consumed)
                if not np.array_equal(consumed, arrays["frame_ids"][start:end]):
                    raise ValueError("Committed evaluation frame IDs differ from the dataset shard")
                for source, records in reads.items():
                    _record_privileged_read(records, shard, consumed, source)
                start = end
            if start != len(ids):
                raise ValueError("Committed evaluation frames exceed dataset shard coverage")
            for source, records in reads.items():
                access[source].append({"channel": point[0], "snr_db": point[1], "shards": list(records.values())})
    if any(manifest.get(source) != reads for source, reads in access.items()):
        raise ValueError("Evaluation restart privileged reads differ from committed points")
    return entries, rows, all_ids, access


def _evaluate_point(batches, device, layout_id, names, receivers, rule, digest, observation_digest, on_result,
                    frame_arrays, multi_user=False, *, specs, adapter, access, diagnostic_arrays,
                    mapper_counts=None, profiles=None):
    counts = {name: ErrorCounts() for name in names}
    total = 0
    for parts in batches:
        arrays = [part[1] for part in parts]
        ids, y, no, tb = arrays[0] if len(arrays) == 1 else [
            np.concatenate(values) for values in zip(*arrays)]
        if rule.digest == "batch":
            _digest_update(digest, y, tb)
        _observation_digest_update(observation_digest, layout_id, ids, y, no, tb)
        batch = ObservationBatch(torch.from_numpy(ids), torch.from_numpy(y).to(device),
                                 torch.from_numpy(no).to(device)[:, None, None], layout_id)
        target = torch.from_numpy(tb).to(device)
        if mapper_counts is not None:
            mapper = torch.from_numpy(np.concatenate([part[5] for part in parts])).to(device)
        if frame_arrays is not None:
            frame_arrays["frame_ids"].append(ids)
        if "channel_reads" in access:
            csi_parts = [part[4] for part in parts]
            csi = csi_parts[0] if len(csi_parts) == 1 else np.concatenate(csi_parts)
            csi = torch.from_numpy(csi).to(device)
        if "oracle_data_reads" in access:
            from ..turbo.oracle import rebuild_oracle_grid
            tx_grid = rebuild_oracle_grid(adapter, target)
        if diagnostic_arrays is not None:
            diagnostic_arrays["frame_ids"].append(ids)
        for spec in specs:
            if spec.kind == "nrx":
                continue
            receiver = receivers[spec.name]
            if profiles is not None and spec.name in profiles:
                result = profiles[spec.name].infer(receiver, batch, csi if spec.perfect_csi else None)
            elif spec.perfect_csi:
                result = receiver.infer_genie(batch, csi)
            elif spec.kind == "oracle-data":
                result = receiver.infer_oracle_data(batch, tx_grid)
            else:
                result = receiver(batch)
            previous = None
            for name, round_result in zip(spec.logical_names, result if spec.iterations else (result,), strict=True):
                counts[name].update(target, round_result, track_ues=multi_user)
                if mapper_counts is not None:
                    mapper_counts[name].update(mapper, round_result.llr)
                if frame_arrays is not None:
                    _record_frames(frame_arrays, name, target, round_result, multi_user)
                if diagnostic_arrays is not None and spec.kind in ROUND_DIAGNOSTIC_KINDS:
                    wrong = (target != round_result.tb_hat).any(dim=-1)
                    diagnostics = round_result.diagnostics
                    if previous is not None:
                        diagnostics = diagnostics | {"wrong_to_right": previous & ~wrong,
                                                     "right_to_wrong": ~previous & wrong}
                    for field, values in diagnostics.items():
                        diagnostic_arrays[f"{name}/{field}"].append(values.cpu().numpy())
                    previous = wrong
        start = 0
        for entry, (part_ids, _, _, _), replays, noise, _, _ in parts:
            end = start + len(part_ids)
            for source, reads in access.items():
                _record_privileged_read(reads, entry, part_ids, source)
            if replays:
                part = slice(start, end)
                observation = batch if len(parts) == 1 else ObservationBatch(
                    batch.frame_ids[part], batch.y[part], batch.no[part], layout_id)
                for name, replay in replays.items():
                    result = replay(observation)
                    counts[name].update(target[part], result, track_ues=multi_user)
                    if mapper_counts is not None:
                        mapper_counts[name].update(mapper[part], result.llr)
                    if frame_arrays is not None:
                        _record_frames(frame_arrays, name, target[part], result, multi_user)
                    if on_result is not None:
                        on_result(name, entry, result)
            for stats in noise:
                for counter in counts.values():
                    counter.add_noise(*stats)
            start = end
        total += len(ids)
        if rule.stop == "adaptive" and total >= rule.min_frames and all(
                counter.reached(rule.target_block_errors) for counter in counts.values()):
            break
    return counts


@torch.inference_mode()
def evaluate(directory, specs, output, root, *, device=None, points=None, resume=False, columns=None,
             stop=None, min_frames=None, target_block_errors=None, digest=None, on_result=None,
             artifact_root=None, per_frame=False, frames_per_point=None, dataset_references=(),
             dataset_sha256_expected=None, profile_detectors=False, mapper_metrics=False):
    """Evaluate one dataset, optionally saving per-frame results for point-wise restart."""
    directory = Path(directory)
    output = output_path(output, directory)
    dataset_sha256 = shards.sha256(directory / "manifest.json")
    if dataset_sha256_expected is not None and dataset_sha256 != dataset_sha256_expected:
        raise ValueError(f"Dataset manifest SHA256 differs from the expected digest: {directory}")
    metadata = shards.read_manifest(directory)
    multi_user = metadata["schema_version"] == shards.MU_SCHEMA
    layout = {key: metadata[key] for key in shards.MU_LAYOUT_FIELDS} if multi_user else {}
    ue_table = layout.get("ue_table")
    config = link_from_dataset(metadata["system_config"])
    mcs_index = config.system.mcs_index
    new_mcs = multi_user and mcs_index != 9
    if (profile_detectors or mapper_metrics) and not multi_user:
        raise ValueError("Detector profiling and Mapper metrics require a v2 link")
    for path in dataset_references:
        reference = shards.read_json(path)
        if (reference.get("status") != "completed" or reference.get("dataset_sha256") != dataset_sha256
                or reference.get("identity", {}).get("dataset_sha256") != dataset_sha256):
            raise ValueError(f"Dataset manifest SHA256 differs from the completed evaluation {path}")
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
    point_frames = {point: sum(entry["frames"] for entry in grouped[point]) for point in selected}
    if frames_per_point is not None:
        if (type(frames_per_point) is not int or not 0 < frames_per_point <= min(point_frames.values())
                or rule.stop != "fixed" or not per_frame):
            raise ValueError("A frame limit requires fixed per-frame evaluation and enough frames at every point")
        point_frames = dict.fromkeys(selected, frames_per_point)
    specs = [parse_receiver(spec) if isinstance(spec, str) else spec for spec in specs]
    logical_names = [name for spec in specs for name in spec.logical_names]
    if (not specs or len({spec.name for spec in specs}) != len(specs)
            or len(set(logical_names)) != len(logical_names)):
        raise ValueError("Provide at least one receiver with a unique name")
    genie_names = [name for spec in specs if spec.perfect_csi for name in spec.logical_names]
    oracle_names = [spec.name for spec in specs if spec.kind == "oracle-data"]
    round_diagnostics = any(spec.kind in ROUND_DIAGNOSTIC_KINDS for spec in specs)
    privileged = {}
    if genie_names:
        privileged["channel_reads"] = {"source": "channel_shards", "arms": genie_names}
    if oracle_names:
        privileged["oracle_data_reads"] = {"source": "label_tb_reconstructed_tx_grid", "arms": oracle_names}
    columns = dict(columns or {})
    reserved = {"receiver", "kind", "channel", "snr_db", "input_sha256", "observation_sha256", *ErrorCounts().to_dict(),
                *wilson95(0, 1)}
    if multi_user:
        reserved.update(("ue", "port", "rnti", "frames", "frame_block_error_histogram",
                         "bler_cluster95_lower", "bler_cluster95_upper"))
    if reserved.intersection(columns):
        raise ValueError("Constant columns cannot override metrics")
    records, sources, replay_sources = {}, {}, {}
    detector_options = {}
    has_explicit_detector_options = False
    for spec in specs:
        check_receiver_layout(spec.kind, layout.get("layout_version", 1),
                              num_tx=layout.get("num_tx", 1), num_rx_ant=layout.get("num_rx_ant", 1), mcs_index=mcs_index)
        record = {"kind": spec.kind, "reference": spec.reference}
        if spec.pilot_override:
            if not multi_user:
                raise ValueError("pilot_override requires a v2 dataset")
            pilot_source = Path(spec.pilot_source).resolve()
            output_path(output, pilot_source)
            record["pilot_source"] = str(pilot_source)
        options = spec.detector_options(V2_MCS[mcs_index].qm if multi_user else 2, layout.get("num_tx", 1))
        detector_options[spec.name] = options
        explicit_options = any(getattr(spec, key) is not None for key in options)
        has_explicit_detector_options |= explicit_options
        if new_mcs or profile_detectors or mapper_metrics or explicit_options:
            record.update(options)
        if spec.det == "exhaustive-maxlog":
            if frames_per_point is None:
                raise ValueError("Exhaustive max-log requires a diagnostic frame limit")
            record["k"] = 2 ** (V2_MCS[mcs_index].qm * layout["num_tx"])
        key = RECEIVER_REFERENCES[spec.kind]
        if key is not None and (spec.kind != "md" or spec.reference is not None):
            predictions = spec.kind == "nrx"
            path, actual = resolve_artifact(spec.reference, artifact_root or root, predictions=predictions)
            if spec.checkpoint_sha256 is not None and spec.checkpoint_sha256 != actual:
                raise ValueError(f"Checkpoint SHA256 mismatch: {path}")
            output_path(output, path if predictions else path.parent)
            sources[spec.name] = path
            record.update({key: str(path), "sha256": actual})
            if predictions:
                prediction_manifest = shards.read_json(shards.verify_file(path, "manifest.json", actual))
                replay_sources[spec.name] = (path, _prediction_entries(
                    path, dataset_sha256, metadata, recorded=prediction_manifest, points=selected,
                    frames_per_point=frames_per_point))
                if "nrx_cycle" in prediction_manifest:
                    record["nrx_training"] = {key: prediction_manifest[key] for key in (
                        "training_seed", "training_step", "checkpoint_selection", "checkpoint_identity", "nrx_cycle")}
                if "pilot_override" in prediction_manifest:
                    record["pilot_override"] = prediction_manifest["pilot_override"]
        if spec.kind == "md":
            record.update(variant=spec.variant, det=spec.det)
            record.setdefault("sha256", None)
        if spec.kind == "classical":
            record.update(ce=spec.ce, det=spec.det, perfect_csi=spec.perfect_csi)
            if spec.stats is not None:
                path, actual = resolve_artifact(str(spec.stats), artifact_root or root)
                if spec.stats_sha256 is not None and spec.stats_sha256 != actual:
                    raise ValueError(f"Channel statistics SHA256 mismatch: {path}")
                record.update(stats=str(path), stats_sha256=actual)
        if spec.iterations:
            record.update(variant=spec.variant, iterations=spec.iterations, trajectory=spec.name,
                          perfect_csi=spec.perfect_csi)
            for step, name in enumerate(spec.logical_names, 1):
                records[name] = record | {"iteration": step}
        else:
            records[spec.name] = record

    device = resolve_device(device or config.runtime.device)
    provenance = collect(root)
    hashes = provenance["file_hashes"]
    identity = {"dataset_sha256": dataset_sha256, "device": device, "batch_size": BATCH_SIZE,
                "receivers": {name: {key: record[key] for key in (
                    "kind", "sha256", "ce", "det", "stats_sha256", "perfect_csi", "variant",
                    "iterations", "iteration", "trajectory", "k", "l", "beta", "microbatch", "re_chunk",
                    "candidate_chunk", "nrx_training", "pilot_source", "pilot_override") if key in record}
                              for name, record in records.items()},
                "receiver_order": list(records), "evaluation": asdict(rule), "columns": columns,
                "points": [list(point) for point in selected], "source_hashes": hashes, **layout}
    csi_identity = {}
    if genie_names or any(spec.kind == "classical" for spec in specs):
        csi_identity["perfect_csi"] = bool(genie_names)
    if genie_names:
        csi_identity["channel_index_sha256"] = shards.read_channel_index(directory, metadata)
    identity.update(csi_identity)
    if privileged:
        identity["privileged_access"] = privileged
    if frames_per_point is not None:
        identity["frames_per_point"] = frames_per_point
    if per_frame:
        identity["per_frame"] = True
    if (new_mcs or profile_detectors or mapper_metrics or has_explicit_detector_options
            or any(record["kind"] == "b1-turbo" or "nrx_training" in record for record in records.values())):
        identity["pusch"] = shards.pusch_identity(metadata["layout"], mcs_index=mcs_index)
    if profile_detectors:
        identity["profile_detectors"] = True
    if mapper_metrics:
        identity["mapper_metrics"] = True
    mapper_metrics = new_mcs or mapper_metrics or profile_detectors
    output.mkdir(parents=True, exist_ok=resume)
    with shards.writer_lock(output):
        manifest_path = output / "manifest.json"
        previous_manifest = shards.read_json(manifest_path) if manifest_path.exists() else None
        previous = previous_manifest["identity"] if previous_manifest is not None else {}
        if previous and {k: v for k, v in previous.items() if k != "checkpoint_provenance"} != identity:
            raise ValueError("Evaluation restart requires identical inputs/source/checkpoints")
        entries, rows, all_ids = [], [], set()
        access = {source: [] for source in privileged}
        if per_frame and previous_manifest is not None:
            entries, rows, all_ids, access = _resume_per_frame(
                output, previous_manifest, selected, records, dataset_source=(directory, metadata, grouped),
                privileged=privileged, round_diagnostics=round_diagnostics)
        seed_all(config.runtime.seed, device, config.runtime.cpu_threads)
        components = build_pusch(config, device)
        layout_id = metadata["layout_id"]
        if components.adapter.layout_id != layout_id:
            raise ValueError("Dataset resource layout mismatch")
        if multi_user:
            _check_layout(directory, metadata, components.adapter)
        receivers = {}
        for spec in specs:
            record = records[spec.logical_names[0]]
            if spec.kind == "classical":
                receivers[spec.name] = build_receiver(spec.kind, components, ce=spec.ce, det=spec.det,
                                                      stats=record.get("stats"), stats_sha256=record.get("stats_sha256"),
                                                      **detector_options[spec.name])
            elif spec.kind == "turbo":
                receivers[spec.name] = build_receiver(spec.kind, components, variant=spec.variant,
                                                      iterations=spec.iterations)
            elif spec.pilot_override:
                receiver = build_pilot_override_receiver(spec, sources[spec.name], record["sha256"],
                                                         config, components, device, hashes)
                receivers[spec.name] = receiver
                for name in spec.logical_names:
                    records[name]["pilot_override"] = receiver.checkpoint_provenance["pilot_override"]
            elif spec.kind != "nrx":
                receivers[spec.name] = build_receiver(spec.kind, components, checkpoint=sources.get(spec.name),
                                                      checkpoint_sha256=record.get("sha256"), device=device, hashes=hashes,
                                                      **detector_options[spec.name],
                                                      **({"variant": spec.variant, "det": spec.det}
                                                         if spec.kind == "md" else {}))
            if frames_per_point is not None and spec.kind in ("t0-2d", "oracle-data", "turbo"):
                estimator = receivers[spec.name].estimator
                if estimator is not None:
                    estimator.check_reference = True
        checkpoint_provenance = {name: receiver.checkpoint_provenance
                                 for name, receiver in receivers.items() if name in sources}
        if previous.get("checkpoint_provenance", checkpoint_provenance) != checkpoint_provenance:
            raise ValueError("Evaluation restart requires identical checkpoint provenance")
        identity["checkpoint_provenance"] = checkpoint_provenance
        manifest = {"status": "running", "kind": "paired_evaluation", "identity": identity,
                    "dataset_name": directory.resolve().name,
                    "dataset_sha256": identity["dataset_sha256"], "receivers": records, "evaluation": asdict(rule),
                    "points": [{"channel": channel, "snr_db": snr, "frames": frames}
                               for (channel, snr), frames in point_frames.items()],
                    "tb_size": metadata["layout"]["tb_size"], "provenance": provenance,
                    "paired_observations": True, "restarted_from_beginning": resume, **layout, **csi_identity}
        if privileged:
            manifest.update(privileged_access=privileged, **access)
        if "pusch" in identity:
            manifest["pusch"] = identity["pusch"]
        if mapper_metrics:
            manifest["mapper_metrics"] = ([entry["mapper_metrics"] for entry in entries] if per_frame else [])
            for record in manifest["mapper_metrics"]:
                shards.verify_file(output, record["path"], record["sha256"])
        if multi_user and (frames_per_point is not None or rule.stop == "adaptive"
                           or metadata.get("diagnostic") or metadata.get("formal") is False):
            manifest.update(diagnostic=True, formal=False)
        if per_frame:
            manifest["per_frame"] = entries
            manifest["restarted_from_beginning"] = resume and not entries
        elif round_diagnostics:
            manifest["round_diagnostics"] = []
        shards.write_json(manifest_path, manifest)
        try:
            for index, (channel, snr) in enumerate(selected[len(entries):], start=len(entries)):
                input_digest, observation_digest = hashlib.sha256(), hashlib.sha256()
                batches = _point_batches(directory, grouped[channel, snr], metadata, replay_sources, components,
                                         all_ids, input_digest if rule.digest == "shard" else None,
                                         perfect_csi=bool(genie_names), frame_limit=frames_per_point,
                                         mapper_metrics=mapper_metrics)
                mapper_counts = ({name: MapperCounts(components.adapter.qm, layout["num_tx"]) for name in records}
                                 if mapper_metrics else None)
                profiles = None
                if profile_detectors:
                    from .detector_profile import DetectorProfile
                    profiles = {spec.name: DetectorProfile(components.adapter, device) for spec in specs
                                if spec.kind in ("b0", "classical", "ep", "kbest")}
                frame_arrays = defaultdict(list) if per_frame else None
                diagnostic_arrays = defaultdict(list) if round_diagnostics else None
                reads = {source: {} for source in privileged}
                counts = _evaluate_point(batches, device, layout_id, records, receivers, rule,
                                         input_digest, observation_digest, on_result, frame_arrays, multi_user,
                                         specs=specs, adapter=components.adapter, access=reads,
                                         diagnostic_arrays=diagnostic_arrays, mapper_counts=mapper_counts,
                                         profiles=profiles)
                point_rows = [{"receiver": name, "kind": records[name]["kind"], "channel": channel,
                               "snr_db": snr, "input_sha256": input_digest.hexdigest(),
                               "observation_sha256": observation_digest.hexdigest(), **row, **columns}
                              for name, counter in counts.items() for row in counter.rows(ue_table)]
                if per_frame:
                    arrays = {key: np.concatenate(parts) for key, parts in frame_arrays.items()}
                    relative = f"per_frame/{index:06d}.npz"
                    frames = len(arrays["frame_ids"])
                    try:
                        _check_frame_counts(arrays, point_rows, manifest["tb_size"], frames, ue_table)
                    except ValueError as exc:
                        raise AssertionError(str(exc)) from exc
                    shards.save_npz(output / relative, **arrays)
                    entry = {"path": relative, "sha256": shards.sha256(output / relative),
                             "channel": channel, "snr_db": snr, "frames": frames}
                    if multi_user:
                        entry.update(input_sha256=input_digest.hexdigest(),
                                     observation_sha256=observation_digest.hexdigest())
                if round_diagnostics:
                    relative = f"round_diagnostics/{index:06d}.npz"
                    diagnostics = {key: np.concatenate(parts) for key, parts in diagnostic_arrays.items()}
                    shards.save_npz(output / relative, **diagnostics)
                    record = {"path": relative, "sha256": shards.sha256(output / relative)}
                    if per_frame:
                        entry["round_diagnostics"] = record
                    else:
                        manifest["round_diagnostics"].append(record | {"channel": channel, "snr_db": snr})
                if mapper_metrics:
                    relative = f"mapper_metrics/{index:06d}.json"
                    shards.write_json(output / relative, {"channel": channel, "snr_db": snr, "rows": [
                        {"receiver": name, **row} for name, counter in mapper_counts.items() for row in counter.rows(ue_table)],
                        **({"detectors": {name: profile.summary() for name, profile in profiles.items()}}
                           if profiles is not None else {})})
                    record = {"path": relative, "sha256": shards.sha256(output / relative)}
                    manifest["mapper_metrics"].append(record)
                    if per_frame:
                        entry["mapper_metrics"] = record
                rows.extend(point_rows)
                shards.write_json(output / "metrics.json", rows)
                for source, records_read in reads.items():
                    access[source].append({"channel": channel, "snr_db": snr, "shards": list(records_read.values())})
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
