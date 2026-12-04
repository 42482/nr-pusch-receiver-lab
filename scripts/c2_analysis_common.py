"""Shared validation and reporting for the C2 and long-NRX paired analyses."""

import re

import numpy as np

from fm_receiver.data import shards
from fm_receiver.evaluation import compare
from fm_receiver.evaluation.artifacts import write_csv

SEEDS = (42, 43)
REPLICATES = 2000
BOOTSTRAP_SEED = 20261207


def validate_run(run, dataset, digest, points, columns, *, frames, smoke, prefix=False, legacy_pusch=False):
    manifest = run.manifest
    identity = manifest["identity"]
    pusch = shards.pusch_identity(dataset["layout"])
    rule = dataset["testset"]["evaluation"]
    diagnostic = manifest.get("diagnostic") is True and manifest.get("formal") is False
    if (diagnostic != smoke or (not smoke and (manifest.get("diagnostic") or manifest.get("formal") is False))
            or run.layout != {key: dataset[key] for key in shards.MU_LAYOUT_FIELDS}
            or manifest["dataset_sha256"] != digest or manifest["tb_size"] != pusch["tb_size"]
            or any(record.get("pusch", pusch if legacy_pusch else None) != pusch for record in (manifest, identity))
            or manifest["evaluation"] != rule or identity.get("evaluation") != rule or rule["stop"] != "fixed"
            or identity.get("batch_size") != 16 or identity.get("per_frame") is not True
            or identity.get("frames_per_point") != (frames if prefix else None)
            or identity.get("columns") != columns or list(run.points.items()) != list(dict.fromkeys(points, frames).items())):
        raise ValueError("Evaluation dataset, UE/PUSCH identity, fixed frame coverage or columns differ")
    for point, start in points.items():
        if not np.array_equal(run.ids[point], np.arange(start, start + frames)):
            raise ValueError(f"Evaluation frame IDs or order differ at {point}")
        if not all(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value)
                   for value in run.digests[point]):
            raise ValueError(f"Invalid paired digest at {point}")
        for row in run.rows[point]:
            if any(row.get(key) != value for key, value in
                   (columns | {"kind": manifest["receivers"][row["receiver"]]["kind"]}).items()):
                raise ValueError(f"Evaluation metric columns differ at {point}")


def receiver_identity(run, name, expected):
    records = [run.manifest["receivers"][name], run.manifest["identity"]["receivers"][name]]
    if any(record.get(key) != value for record in records for key, value in expected.items()):
        raise ValueError(f"Evaluation receiver identity differs for {name}")
    return records[0]


def point_starts(dataset):
    return {(entry["channel"], entry["snr_db"]): entry["first_frame_id"] for entry in dataset["points"]}


def sample_counts(ids, errors, *, replicates=REPLICATES, rng=None):
    # Independent draws within each scene and SNR, shared by arms, UEs and seeds.
    rng = np.random.default_rng(BOOTSTRAP_SEED) if rng is None else rng
    return compare.bootstrap_counts({0: ids}, {0: errors}, replicates, seed=rng)[0]


def point_counts(grids, ids, errors, sampled, indices, ue):
    counts = np.stack([errors[point][indices].sum(axis=1) for point in grids], axis=-1)
    draws = np.stack([sampled[point][:, indices] for point in grids], axis=-1)
    frames = np.array([len(ids[point]) for point in grids])
    if ue is None:
        return counts.sum(axis=1), draws.sum(axis=2), frames * counts.shape[1]
    return counts[:, ue], draws[:, :, ue], frames


def write_analysis(output, manifest, tables, lines):
    with shards.empty_output(output):
        for name, rows in tables.items():
            write_csv(output / f"{name}.csv", rows)
        (output / "README.md").write_text("\n".join(lines) + "\n")
        shards.write_json(output / "manifest.json", manifest)
    return manifest


def show_interval(lo, hi):
    return f"[{lo:.4g}, {hi:.4g}]" if lo is not None and hi is not None else "NA"
