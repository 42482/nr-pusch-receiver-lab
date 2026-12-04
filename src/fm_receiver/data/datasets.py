"""Export deterministic link observations and labels for training and paired evaluation."""

from dataclasses import asdict
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from . import shards
from ..channels import mu_channel_identity
from ..config.schema import LEGACY_CHANNELS
from ..e2e_model import E2EModel
from ..evaluation.metrics import noise_totals
from ..provenance import collect
from ..runtime import seed_all
from ..training.data import TrainingData
from ..training.stages import TrainOptions

TRAINING_KINDS = ("overfit", "train", "validation")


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


def _system_metadata(config, device):
    # Use the keys understood by the existing native NRX worker and historical readers.
    raw = config.to_dict()
    evaluation = raw.pop("link_check")
    raw["channel"] = {"kind": evaluation.pop("channel"), **raw.pop("tdl")}
    raw["evaluation"] = evaluation
    raw["receiver"] = raw.pop("baseline")
    raw["runtime"]["device"] = device
    if raw["profile"] is None:
        del raw["profile"]
    return raw


def _shard_size(shard_frames, batch_size):
    # The legacy writer flushes only after a complete simulation batch.
    return ((shard_frames + batch_size - 1) // batch_size) * batch_size


def _entries(frames, shard_size, first=0, channel=None, snr=None):
    for index, start in enumerate(range(0, frames, shard_size), start=first):
        yield {"observations": f"{index:06d}.obs.npz", "labels": f"{index:06d}.labels.npz",
               "frames": min(shard_size, frames - start), "channel": channel, "snr_db": snr}


def _write_shard(output, manifest, entry, batches):
    ids = np.concatenate([batch.observation.frame_ids.cpu().numpy() for batch in batches]).astype(np.int64)
    y = np.concatenate([batch.observation.y.cpu().numpy() for batch in batches]).astype(np.complex64)
    if manifest["schema_version"] == shards.MU_SCHEMA:
        no = np.concatenate([batch.observation.no.reshape(-1).expand(len(batch.observation.frame_ids)).cpu().numpy()
                             for batch in batches]).astype(np.float32)
    else:
        no = np.concatenate([np.full(len(batch.observation.frame_ids), float(batch.observation.no), np.float32)
                             for batch in batches])
    mapper = np.concatenate([batch.labels.mapper_bits.cpu().numpy() for batch in batches]).astype(np.uint8)
    tb = np.concatenate([batch.labels.tb_bits.cpu().numpy() for batch in batches]).astype(np.uint8)
    obs_path, label_path = output / entry["observations"], output / entry["labels"]
    mobility = manifest["identity"].get("channel_model", {}).get("mobility", {})
    extra = {}
    if entry["channel"] in mobility or entry["channel"] is None and mobility:
        users = manifest["num_tx"]
        extra["speed_mps"] = np.concatenate([
            batch.speed_mps.cpu().numpy() if batch.speed_mps is not None else
            np.full((len(batch.observation.frame_ids), users), np.nan, np.float32) for batch in batches])
    shards.save_npz(obs_path, frame_ids=ids, y=y, no=no, layout_id=np.asarray(manifest["layout_id"]), **extra)
    shards.save_npz(label_path, frame_ids=ids, mapper_bits=mapper, tb_bits=tb)
    entry = {**entry, "observation_sha256": shards.sha256(obs_path), "label_sha256": shards.sha256(label_path)}
    if (manifest["schema_version"] == shards.SCHEMA and entry["channel"] is not None
            and manifest["identity"]["batch_size"] == 16):
        # Store the original reductions so a 16-frame evaluation prefix retains round1 noise metrics.
        entry["noise_batches"] = [list(noise_totals(batch.noise)) for batch in batches]
    obs, _ = shards.read_shard(output, manifest, entry, with_labels=True)
    if manifest["identity"].get("testset", {}).get("store_channel"):
        relative = shards.channel_path(entry)
        channel_path = output / relative
        h = np.concatenate([batch.h_true.cpu().numpy() for batch in batches])
        shards.save_npz(channel_path, frame_ids=ids, layout_id=np.asarray(manifest["layout_id"]),
                        ue_table=shards.channel_ue_table(manifest),
                        observation_sha256=np.asarray(entry["observation_sha256"]), h_true=h)
        entry["csi"] = {"path": relative, "sha256": shards.sha256(channel_path),
                        "first_frame_id": int(ids[0]), "last_frame_id": int(ids[-1])}
        shards.read_channel_shard(output, manifest, entry, obs)
    return entry


def _export(output, model, identity, entries, batches, provenance, *, scenarios=(), **metadata):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with shards.writer_lock(output):
        return _write_dataset(output, model, identity, entries, batches, provenance, metadata, scenarios)


def _write_dataset(output, model, identity, entries, batches, provenance, metadata, scenarios):
    path = output / "manifest.json"
    adapter = model.components.adapter
    identity = {**identity, "frames": sum(entry["frames"] for entry in entries),
                "system_config": _system_metadata(model.config, model.device),
                "source_hashes": provenance["file_hashes"]}
    multi_user = adapter.layout_version == 2
    schema = shards.MU_SCHEMA if multi_user else shards.SCHEMA
    layout = adapter.metadata()
    layout_identity = {key: layout[key] for key in shards.MU_LAYOUT_FIELDS} if multi_user else {}
    if multi_user:
        identity.update(layout=layout_identity,
                        channel_model=mu_channel_identity(model.config.tdl, adapter.num_tx, scenarios=scenarios))
    store_channel = metadata.get("testset", {}).get("store_channel", False)
    # Normalize tuples before comparing with the JSON representation.
    identity = json.loads(json.dumps(identity))
    if multi_user:
        layout_identity = identity["layout"]
        layout.update(layout_identity)
    if path.exists():
        manifest = shards.read_json(path)
        if (manifest.get("schema_version") != schema or manifest["identity"] != identity
                or manifest["layout_id"] != adapter.layout_id):
            raise ValueError("Dataset restart identity differs")
        shards.validate_manifest_layout(manifest, output)
        shards.verify_file(output, manifest["layout_file"], manifest["layout_sha256"])
        existing = manifest["shards"]
        if (len(existing) > len(entries) or any(
                any(old[key] != value for key, value in new.items())
                for old, new in zip(existing, entries))
                or manifest["frames"] != identity["frames"]):
            raise ValueError("Dataset restart shard plan differs")
        for entry in existing:
            obs, _ = shards.read_shard(output, manifest, entry, with_labels=True)
            if store_channel:
                shards.read_channel_shard(output, manifest, entry, obs)
        if manifest["status"] == "completed":
            if len(existing) != len(entries):
                raise ValueError("Completed dataset has missing shards")
            if store_channel:
                shards.read_channel_index(output, manifest)
            return manifest
    else:
        layout_path = output / "layout.npz"
        shards.save_npz(layout_path, type_grid=adapter.type_grid.cpu().numpy(),
                        pilots=adapter.resource_grid.pilot_pattern.pilots.cpu().numpy(),
                        data_re_indices=adapter.data_re_indices.cpu().numpy())
        manifest = {"schema_version": schema, "status": "running", "identity": identity,
                    "layout_id": adapter.layout_id, "layout": layout, "layout_file": "layout.npz",
                    "layout_sha256": shards.sha256(layout_path), "system_config": identity["system_config"],
                    "frames": identity["frames"], "shards": [], **metadata, **layout_identity}
        if multi_user:
            shards.validate_manifest_layout(manifest, output)
    known = len(manifest["shards"])
    manifest.update(status="running", provenance=provenance)
    shards.write_json(path, manifest)
    exported = sum(entry["frames"] for entry in manifest["shards"])
    for entry, batch_group in zip(entries[known:], batches(known), strict=True):
        manifest["shards"].append(_write_shard(output, manifest, entry, batch_group))
        exported += entry["frames"]
        manifest.update(exported_frames=exported, heartbeat_epoch=time.time())
        shards.write_json(path, manifest)
        print(f"Export {identity['kind']}: {exported}/{manifest['frames']}", flush=True)
    manifest["status"] = "completed"
    if store_channel:
        index_path = output / shards.CHANNEL_INDEX_PATH
        shards.write_json(index_path, shards.channel_index(manifest))
        manifest["channel_index"] = {"path": shards.CHANNEL_INDEX_PATH, "sha256": shards.sha256(index_path)}
    if multi_user:
        manifest.pop("heartbeat_epoch", None)
    else:
        manifest["heartbeat_epoch"] = time.time()
    shards.write_json(path, manifest)
    return manifest


@torch.inference_mode()
def make_testset(testset, config, output, device, root, *, points=None, diagnostic=False):
    testset.validate()
    testset.validate_layout(config.system.layout_version)
    multi_user = config.system.layout_version == 2
    grid = {(channel, snr): (ci * len(testset.snr_db) + si,
                             testset.seed_base + ci * testset.channel_seed_stride + si)
            for ci, channel in enumerate(testset.channels) for si, snr in enumerate(testset.snr_db)}
    selected = select_points(grid, points)
    frames, batch_size = testset.frames_per_point, testset.batch_size
    shard_size = _shard_size(testset.shard_frames, batch_size)
    shards_per_point = (frames + shard_size - 1) // shard_size
    plan = [list(_entries(frames, shard_size, grid[point][0] * shards_per_point, *point)) for point in selected]
    seed_all(testset.seed_base, device, config.runtime.cpu_threads)
    model = E2EModel(config, device, testset.seed_base)

    def batches(known):
        for point, entries in zip(selected, plan):
            if known >= len(entries):
                known -= len(entries)
                continue
            point_index, seed = grid[point]
            model.next_frame_id = point_index * frames
            if multi_user:
                model.next_frame_id += sum(entry["frames"] for entry in entries[:known])
                for entry in entries[known:]:
                    yield [model.generate(min(batch_size, entry["frames"] - start), *point, data_seed=seed)
                           for start in range(0, entry["frames"], batch_size)]
                known = 0
                continue
            seed_all(seed, device, config.runtime.cpu_threads)
            model.payload_rng.manual_seed(seed + 1)
            # Restore the legacy process RNG by regenerating the committed prefix.
            for index, entry in enumerate(entries):
                group = [model.generate(min(batch_size, entry["frames"] - start), *point)
                         for start in range(0, entry["frames"], batch_size)]
                if index >= known:
                    yield group
            known = 0

    settings = json.loads(json.dumps(asdict(testset)))
    if not testset.store_channel:
        # Preserve the identity of historical testsets when the optional input is disabled.
        del settings["store_channel"]
    legacy_data = {"shard_frames": testset.shard_frames, "test_seed": testset.seed_base,
                   "test_frames_per_point": frames, "channels": testset.channels, "snr_db": testset.snr_db,
                   "snr_definition": "data-symbol Es/N0"}
    identity = {"export_schema": 2, "kind": "test", "seed": config.runtime.seed, "batch_size": batch_size,
                "shard_frames": testset.shard_frames, "data": legacy_data, "testset": settings, "points": selected}
    flags = {"diagnostic": True, "formal": False} if diagnostic else {}
    identity.update(flags)
    return _export(output, model, identity, [entry for entries in plan for entry in entries], batches,
                   collect(root), testset=settings, scenarios=testset.channels,
                   points=[{"channel": point[0], "snr_db": point[1], "seed": grid[point][1],
                            "first_frame_id": grid[point][0] * frames} for point in selected], **flags)


@torch.inference_mode()
def export_training(experiment, stage, seed, kind, output, device, root, *, shard_frames=None, frames=None):
    if experiment.nrx_cycle is not None:
        raise ValueError("The NRX cycle uses the archived training and validation manifests in nrx_cycle")
    if shard_frames is None:
        shard_frames = experiment.data.shard_frames if experiment.data is not None else 1024
    if kind not in TRAINING_KINDS or shard_frames <= 0:
        raise ValueError("Invalid training dataset kind or shard size")
    options = TrainOptions.for_data(experiment, stage, seed, overfit=kind == "overfit")
    config = experiment.link
    channels = (options.overfit_config.channel,) if options.overfit else options.data.channels
    if config.system.layout_version == 1 and any(channel not in LEGACY_CHANNELS for channel in channels):
        raise ValueError("The selected training data channel requires layout_version=2")
    batch_size = options.batch_size
    full_frames = {"overfit": options.overfit_config.frames, "train": options.steps * batch_size,
                   "validation": options.validation_frames}[kind]
    diagnostic = frames is not None
    if diagnostic and (type(frames) is not int or not 0 < frames <= full_frames):
        raise ValueError(f"Diagnostic frame count must be between 1 and {full_frames}")
    frames = frames if diagnostic else full_frames
    shard_size = _shard_size(shard_frames, batch_size)
    # Match legacy physical-link construction. TrainingData independently seeds every group.
    seed_all(42, device, config.runtime.cpu_threads)
    model = E2EModel(config, device, 42)
    validation = kind == "validation"

    def batches(known):
        for start in range(known * shard_size, frames, shard_size):
            end = min(start + shard_size, frames)
            # TrainingData caches repeated validation/overfit passes. Export visits each group once.
            data = TrainingData(model, options)
            yield [data.batch(offset // batch_size, offset if validation else 0,
                              min(batch_size, end - offset), validation=validation)
                   for offset in range(start, end, batch_size)]

    identity = {"export_schema": 2, "kind": kind, "seed": seed, "batch_size": batch_size,
                "shard_frames": shard_frames, "data": asdict(options), "experiment": experiment.label}
    flags = {"diagnostic": True, "formal": False} if diagnostic else {}
    identity.update(flags)
    return _export(output, model, identity, list(_entries(frames, shard_size)), batches, collect(root),
                   scenarios=channels, **flags)
