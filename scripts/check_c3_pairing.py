#!/usr/bin/env python3
"""Verify persisted TDL-A pairs across PUSCH slots and record the analysis mode."""

import argparse
from collections import defaultdict
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from fm_receiver.builders import build_pusch
from fm_receiver.config.loader import link_from_dataset
from fm_receiver.data import shards
from fm_receiver.data.coverage import testset_coverage
from fm_receiver.evaluation.oracle import _check_layout
from fm_receiver.paths import output_path
from fm_receiver.runtime import seed_all
from fm_receiver.sionna_adapter import verify_slot_override

CHANNEL = "tdl-a"
TOLERANCE = 1e-5
NUMERIC = ("h_true", "noise_variance", "data_re_y")
INPUT_CHECKS = ("structure", "identity", "integrity")


class PairingIdentityError(ValueError):
    pass


def _generation(metadata):
    system = metadata["system_config"]
    return {"layout_id": metadata["layout_id"], "slot": system["system"]["slot_number"],
            "device": system["runtime"]["device"], "precision": system["receiver"]["precision"],
            "channel_index_sha256": metadata["channel_index"]["sha256"]}


def _point_shards(metadata):
    groups = defaultdict(list)
    for entry in metadata["shards"]:
        if entry["channel"] == CHANNEL:
            groups[entry["snr_db"]].append(entry)
    return groups


def _numeric_difference(a, b, record):
    if np.array_equal(a, b):
        return
    dtype = np.result_type(a, b, np.float64)
    a, b = a.astype(dtype), b.astype(dtype)
    difference = np.abs(a - b)
    scale = np.maximum(np.abs(a), np.abs(b))
    np.divide(difference, scale, out=scale, where=scale != 0)
    record["max_abs"] = max(record["max_abs"], float(difference.max()))
    record["max_rel"] = max(record["max_rel"], float(scale.max()))


def _check_frames(source, target, a, b, mask, *, smoke, result):
    source_points = {p["snr_db"]: p for p in a["points"] if p["channel"] == CHANNEL}
    if any(p["channel"] != CHANNEL for p in b["points"]):
        raise PairingIdentityError("Slot 7 dataset must contain only TDL-A")
    target_points = {p["snr_db"]: p for p in b["points"]}
    expected_points = [snr for snr in source_points if not smoke or snr in target_points]
    source_shards, target_shards = _point_shards(a), _point_shards(b)
    if (list(target_points) != expected_points or set(target_shards) != target_points.keys()
            or set(source_shards) != source_points.keys() or not expected_points
            or any(entry["channel"] != CHANNEL for entry in b["shards"])):
        raise PairingIdentityError("TDL-A point coverage or order differs")
    fields = ("snr_db", "seed_base", "channel_seed_stride", "batch_size", "shard_frames", "store_channel",
              "frames_per_point")
    if any(a["testset"][key] != b["testset"][key] for key in fields):
        raise PairingIdentityError("TDL-A testset coordinate settings differ")
    target_frames = b["identity"]["frame_limit"] if smoke else b["testset"]["frames_per_point"]
    first_mismatch = None
    for snr in expected_points:
        point = target_points[snr]
        if point != source_points[snr]:
            raise PairingIdentityError(f"TDL-A seed or frame start differs at {snr} dB")
        groups = source_shards[snr], target_shards[snr]
        if (sum(shard["frames"] for shard in groups[0]) != a["testset"]["frames_per_point"]
                or sum(shard["frames"] for shard in groups[1]) != target_frames
                or len(groups[0]) < len(groups[1]) or not smoke and len(groups[0]) != len(groups[1])):
            raise PairingIdentityError(f"TDL-A frame coverage differs at {snr} dB")
        start = point["first_frame_id"]
        for src, dst in zip(*groups):
            n = dst["frames"]
            if (not smoke and src["frames"] != n) or src["frames"] < n:
                raise PairingIdentityError(f"TDL-A shard boundaries differ at {snr} dB")
            left, left_bits = shards.read_shard(source, a, src, with_labels=True)
            right, right_bits = shards.read_shard(target, b, dst, with_labels=True)
            ids = np.arange(start, start + n, dtype=np.int64)
            if not np.array_equal(left["frame_ids"][:n], ids) or not np.array_equal(right["frame_ids"], ids):
                raise PairingIdentityError(f"TDL-A frame IDs differ at {snr} dB")
            for field in ("tb_bits", "mapper_bits"):
                if not np.array_equal(left_bits[field][:n], right_bits[field]):
                    first_mismatch = first_mismatch or f"TDL-A {field} differ at {snr} dB, starting at frame {start}"
            h_left = shards.read_channel_shard(source, a, src, left)[:n]
            h_right = shards.read_channel_shard(target, b, dst, right)
            for field, x, y in (("h_true", h_left, h_right), ("noise_variance", left["no"][:n], right["no"]),
                                ("data_re_y", left["y"][:n, ..., mask], right["y"][..., mask])):
                _numeric_difference(x, y, result["differences"][field])
            start += n
            result["checked_frames"] += n
        result["points"].append(point | {"frames": target_frames})
    if first_mismatch:
        raise PairingIdentityError(first_mismatch)


def check_pairing(source, target, *, smoke=False):
    source, target = Path(source), Path(target)
    result = {"status": "completed", "kind": "c3_pairing_check", "smoke": smoke,
              "source_dataset_sha256": shards.sha256(source / "manifest.json"),
              "target_dataset_sha256": shards.sha256(target / "manifest.json"),
              "relative_tolerance": TOLERANCE, "relative_definition": "max elementwise |a-b|/max(|a|,|b|)",
              "checked_frames": 0, "points": [], "differences": {key: {"max_abs": 0., "max_rel": 0.} for key in NUMERIC}}
    try:
        a, b = (shards.read_manifest(path) for path in (source, target))
        result.update(source=_generation(a), target=_generation(b))
        if bool(b.get("diagnostic")) != smoke or a.get("diagnostic"):
            raise ValueError("Pairing requires a frozen source and the requested target coverage")
        adapters, links = [], []
        seed_all(42, "cpu")
        for path, metadata in ((source, a), (target, b)):
            link = link_from_dataset(metadata["system_config"])
            adapter = build_pusch(link, "cpu").adapter
            _check_layout(path, metadata, adapter)
            shards.read_channel_index(path, metadata)
            adapters.append(adapter)
            links.append(link)
        override = verify_slot_override(links[0], adapters[0], links[1], adapters[1])
        if override["overrides"]["slot_number"] != {"source": 0, "target": 7}:
            raise ValueError("Expected the slot 0 to slot 7 comparison")
        result.update(pilot_support_equal=True, pilot_values_differ=True)
        _check_frames(source, target, a, b, adapters[0].data_mask.any(0).numpy(), smoke=smoke, result=result)
        worst = max(record["max_rel"] for record in result["differences"].values())
        if worst > TOLERANCE:
            raise ValueError("Across-slot numerical differences exceed the relative tolerance")
        result["pairing"] = "exact" if worst == 0 else "numerically_equivalent"
    except (OSError, ValueError, KeyError, TypeError) as exc:
        result.update(pairing="failed", reason=str(exc))
    return result


def _c4_binding(metadata, coverage):
    generation = metadata["identity"]["channel_model"]
    channel = {key: generation[key] for key in (
        "tdl_a", "tdl_num_sinusoids", "tdl_normalization", "tdl_spatial_correlation", "noise", "seed_strategy")}
    tdl = {key: value for key, value in metadata["system_config"]["channel"].items() if key != "kind"}
    if channel["tdl_a"] != {"profile": "A", **tdl}:
        raise ValueError("TDL-A generation metadata differs from the declared channel configuration")
    return _generation(metadata) | {
        "layout": metadata["layout"], "points": coverage, "seed_base": metadata["testset"]["seed_base"],
        "generation": {"channel": channel, "testset": metadata["testset"],
                       "runtime": metadata["system_config"]["runtime"],
                       "receiver_noise_floor": metadata["system_config"]["evaluation"]["receiver_noise_floor"]},
    }


def check_c4_pairing(source, target, *, smoke=False):
    source, target = Path(source), Path(target)
    result = {"status": "completed", "kind": "c4_pairing_check", "smoke": smoke, "failure_kind": None,
              "checks": dict.fromkeys(INPUT_CHECKS, False), "relative_tolerance": TOLERANCE,
              "relative_definition": "max elementwise |a-b|/max(|a|,|b|)", "checked_frames": 0, "points": [],
              "differences": {key: {"max_abs": 0., "max_rel": 0.} for key in NUMERIC}}
    stage = "integrity"
    try:
        for role, directory in (("source", source), ("target", target)):
            path = directory / "manifest.json"
            result[f"{role}_dataset_sha256"] = shards.sha256(path)
        records = []
        for role, directory in (("source", source), ("target", target)):
            stage = "integrity"
            raw = shards.read_json(directory / "manifest.json")
            shards.verify_file(directory, raw["layout_file"], raw["layout_sha256"])
            stage = "identity"
            metadata = shards.read_manifest(directory)
            coverage, _ = testset_coverage(metadata)
            result[role] = _c4_binding(metadata, coverage)
            records.append(metadata)
        a, b = records
        if bool(b.get("diagnostic")) != smoke or a.get("diagnostic"):
            raise PairingIdentityError("Pairing requires a frozen source and the requested target coverage")
        left, right = result["source"], result["target"]
        if (any(left[key] != right[key] for key in ("device", "precision", "seed_base"))
                or any(left["generation"][key] != right["generation"][key]
                       for key in ("channel", "runtime", "receiver_noise_floor"))):
            raise PairingIdentityError("TDL-A generation configuration, device, precision or seed base differs")
        seed_all(42, "cpu")
        links = [link_from_dataset(metadata["system_config"]) for metadata in records]
        adapters = [build_pusch(link, "cpu").adapter for link in links]
        for directory, metadata, adapter in zip((source, target), records, adapters, strict=True):
            _check_layout(directory, metadata, adapter)
        stage = "structure"
        override = verify_slot_override(links[0], adapters[0], links[1], adapters[1])
        if override["overrides"]["slot_number"] != {"source": 0, "target": 7}:
            raise ValueError("Expected the slot 0 to slot 7 comparison")
        result["checks"]["structure"] = True
        result.update(pilot_support_equal=True, pilot_values_differ=True)
        stage = "integrity"
        for directory, metadata in zip((source, target), records, strict=True):
            shards.read_channel_index(directory, metadata)
        _check_frames(source, target, a, b, adapters[0].data_mask.any(0).numpy(), smoke=smoke, result=result)
        if any(shards.sha256(directory / "manifest.json") != result[f"{role}_dataset_sha256"]
               for role, directory in (("source", source), ("target", target))):
            raise ValueError("Dataset manifest changed during pairing")
        result["checks"].update(identity=True, integrity=True)
        stage = "numeric"
        worst = max(record["max_rel"] for record in result["differences"].values())
        if worst > TOLERANCE:
            raise ValueError("Across-slot numerical differences exceed the relative tolerance")
        result["pairing"] = "exact" if worst == 0 else "numerically_equivalent"
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, EOFError, BadZipFile) as exc:
        result.update(pairing="failed", reason=str(exc),
                      failure_kind="identity" if isinstance(exc, PairingIdentityError) else stage)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--c4", action="store_true", help="Record typed failures and exit nonzero on failure")
    args = parser.parse_args()
    output = output_path(args.output, args.source, args.target)
    check = check_c4_pairing if args.c4 else check_pairing
    record = check(args.source, args.target, smoke=args.smoke)
    with shards.empty_output(output):
        shards.write_json(output / "manifest.json", record)
    print(f"Slot pairing {record['pairing']}, {record['checked_frames']} frames checked", flush=True)
    if args.c4:
        return int(record["pairing"] == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
