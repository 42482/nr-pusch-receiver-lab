"""Small persisted fixtures for the two analysis command self-tests."""

from copy import deepcopy
import csv
from dataclasses import asdict, replace
import json

import numpy as np

from fm_receiver.builders import build_pusch
from fm_receiver.config import load_experiment, load_testset
from fm_receiver.data import shards
from fm_receiver.data.datasets import _system_metadata
from fm_receiver.evaluation import compare
from fm_receiver.evaluation.metrics import ue_labels

POINT_SIZE = 4


def fixture_dataset(directory, config_path, selected):
    from fm_receiver.channels import mu_channel_identity

    testset, link, _ = load_testset(config_path)
    testset = replace(testset, frames_per_point=4)
    layout = build_pusch(link, "cpu").adapter.metadata()
    mu = {key: layout[key] for key in shards.MU_LAYOUT_FIELDS}
    system = _system_metadata(link, "cpu")
    points, entries, reads = [], [], []
    for ci, channel in enumerate(testset.channels):
        for si, snr in enumerate(testset.snr_db):
            if (channel, snr) not in selected:
                continue
            first = (ci * len(testset.snr_db) + si) * 4
            point = dict(channel=channel, snr_db=snr)
            csi = dict(path=f"channels/{first}.npz", sha256="a" * 64,
                       first_frame_id=first, last_frame_id=first + 3)
            item = dict(observations=f"obs/{first}.obs.npz", observation_sha256="b" * 64)
            points.append(dict(point, first_frame_id=first,
                               seed=testset.seed_base + ci * testset.channel_seed_stride + si))
            entries.append(dict(point, frames=4, csi=csi, **item))
            reads.append(dict(point, shards=[dict(csi, frames=4, observation_sha256=item["observation_sha256"])]))
    layout_path = directory / "layout.npz"
    shards.save_npz(layout_path, stub=np.array([1]))
    settings = json.loads(json.dumps(asdict(testset)))
    metadata = dict(mu, status="completed", layout=layout, layout_file=layout_path.name,
                    layout_sha256=shards.sha256(layout_path), schema_version=shards.MU_SCHEMA,
                    diagnostic=True, formal=False, system_config=system, testset=settings, points=points,
                    frames=4 * len(points), shards=entries)
    metadata["identity"] = dict(kind="test", layout=mu, system_config=system, testset=settings,
                               frames=metadata["frames"], points=[[p["channel"], p["snr_db"]] for p in points],
                               channel_model=mu_channel_identity(link.tdl, link.system.num_tx, scenarios=testset.channels))
    index = directory / shards.CHANNEL_INDEX_PATH
    shards.write_json(index, shards.channel_index(metadata))
    metadata["channel_index"] = dict(path=shards.CHANNEL_INDEX_PATH, sha256=shards.sha256(index))
    path = directory / "manifest.json"
    shards.write_json(path, metadata)
    return shards.read_json(path), reads


def fixture_evaluation(directory, metadata, digest, specs, columns, *, channel_reads=None):
    from scripts.c2_analysis_common import point_starts

    layout = {key: metadata[key] for key in shards.MU_LAYOUT_FIELDS}
    users, tb_size = layout["num_tx"], metadata["layout"]["tb_size"]
    points, entries, results = [], [], []
    for index, ((channel, snr), start) in enumerate(point_starts(metadata).items()):
        point = dict(channel=channel, snr_db=snr, frames=POINT_SIZE)
        points.append(point)
        ids = np.arange(start, start + POINT_SIZE, dtype=np.int64)
        arrays = {"frame_ids": ids}
        diag = {"frame_ids": ids}
        flags = {}
        digests = {f"{key}_sha256": shards.fingerprint([key, channel, snr]) for key in ("input", "observation")}
        for receiver, spec in specs.items():
            if receiver == "genie-lmmse":
                count = 0
            elif receiver == "robust-lmmse":
                count = 4
            elif channel == "double-tdl" or channel == "tdl-a-fast" or snr < 1:
                count = max(1, 4 - spec.get("iteration", 1))
            else:
                count = 0
            error = np.broadcast_to(np.arange(POINT_SIZE)[:, None] < count, (POINT_SIZE, users)).copy()
            flags[receiver] = error
            arrays.update({f"{receiver}/tb_error": error, f"{receiver}/crc_ok": ~error,
                           f"{receiver}/bit_errors": error.astype(np.int32)})
            for label in ue_labels(layout["ue_table"]):
                ue = label["ue"]
                chosen = error if ue is None else error[:, ue]
                errors, blocks = int(chosen.sum()), chosen.size
                row = dict(point, **label, **columns, **digests, receiver=receiver, kind=spec["kind"],
                           total_blocks=blocks, total_bits=blocks * tb_size, block_errors=errors, bit_errors=errors,
                           crc_failures=errors, bler=errors / blocks, ber=errors / (blocks * tb_size))
                if ue is None:
                    row["frame_block_error_histogram"] = np.bincount(error.sum(axis=1), minlength=users + 1).tolist()
                results.append(row)
            if "iteration" in spec or receiver == "oracle-data":
                for field in ("input_saturation_rate", "app_saturation_rate"):
                    diag[f"{receiver}/{field}"] = np.zeros_like(error, dtype=np.float32)
                if spec.get("iteration", 1) > 1:
                    previous = flags[f"{spec['trajectory']}@{spec['iteration'] - 1}"]
                    diag[f"{receiver}/wrong_to_right"] = previous & ~error
                    diag[f"{receiver}/right_to_wrong"] = ~previous & error
        relative = f"{index}.npz"
        shards.save_npz(directory / relative, **arrays)
        entry = dict(point, **digests, path=relative, sha256=shards.sha256(directory / relative))
        if len(diag) > 1:
            name = f"rounds-{index}.npz"
            shards.save_npz(directory / name, **diag)
            entry["round_diagnostics"] = dict(path=name, sha256=shards.sha256(directory / name))
        entries.append(entry)
    rule = metadata["testset"]["evaluation"]
    identity = dict(layout, dataset_sha256=digest, evaluation=rule, receivers=specs, batch_size=16, per_frame=True,
                    columns=columns, points=[list(point) for point in point_starts(metadata)], frames_per_point=POINT_SIZE,
                    receiver_order=list(specs), pusch=shards.pusch_identity(metadata["layout"]))
    manifest = dict(layout, status="completed", dataset_sha256=digest, pusch=identity["pusch"], identity=identity,
                    diagnostic=True, formal=False, paired_observations=True, evaluation=rule, points=points,
                    per_frame=entries, receivers=specs, tb_size=tb_size, rows=len(results))
    if channel_reads is not None:
        manifest.update(channel_reads=channel_reads, channel_index_sha256=metadata["channel_index"]["sha256"],
                        perfect_csi=True)
        identity.update(channel_index_sha256=manifest["channel_index_sha256"], perfect_csi=True)
    shards.write_json(directory / "metrics.json", results)
    shards.write_json(directory / "manifest.json", manifest)
    return manifest


def _expect_rejection(call, expected):
    try:
        call()
    except ValueError as exc:
        if expected not in str(exc):
            raise
    else:
        raise AssertionError(f"Expected rejection containing {expected!r}")


def check_c2(root):
    from scripts import analyze_c2 as c2

    dataset = root / "dataset"
    selected = {(scene, snr) for scene in c2.LOW_CHANNELS for snr in (-6, 10)}
    selected.update((scene, snr) for scene in c2.HIGH_CHANNELS for snr in (6, 10))
    metadata, reads = fixture_dataset(dataset, c2.ROOT / "configs/testsets/c2_u2r4_test.toml", selected)
    digest = shards.sha256(dataset / "manifest.json")
    checks, evaluations = {}, {}
    for group, specs in c2.GROUPS.items():
        directory = evaluations[group] = root / group
        fixture_evaluation(directory, metadata, digest, specs, {"topology": "u2r4"},
                           channel_reads=reads if group in ("base", "t3") else None)
    for seed in c2.SEEDS:
        for variant in ("m5", "mob", "turbo"):
            path = checks[variant, seed] = root / f"{variant}-{seed}"
            checkpoint = shards.fingerprint([variant, seed])
            record = {"status": "completed", "topology": "u2r4", "training_seed": seed}
            if variant == "m5":
                record.update(step=40000, formal_training=True, b1_last_sha256=checkpoint)
            else:
                path.mkdir()
                metrics = {"frames": 4, "mapper_bce": .4, "mapper_ber": .1, "bler": .25}
                metrics["per_ue"] = [dict(metrics, ue=ue) for ue in range(2)]
                row = dict(metrics, step=1)
                if variant == "turbo":
                    row["rounds"] = [dict(metrics, round=i) for i in range(1, 4)]
                history = path / "history.jsonl"
                history.write_text(json.dumps(row) + "\n")
                record.update(step=1, formal_training=False, label=f"b1_{variant}_u2r4",
                              layout_id=metadata["layout_id"], last_checkpoint_sha256=checkpoint,
                              validation_speed_sha256="c" * 64, validation_history_sha256=shards.sha256(history))
            shards.write_json(path / "manifest.json", record)
        directory = evaluations[seed] = root / f"eval-{seed}"
        specs = {name: spec | {"sha256": shards.fingerprint([variant, seed])}
                 for (name, spec), variant in zip(c2.NEURAL.items(), ("m5", "mob", "turbo", "turbo", "turbo"), strict=True)}
        fixture_evaluation(directory, metadata, digest, specs, {"topology": "u2r4", "training_seed": seed})
    output = root / "analysis"
    manifest = c2.analyze(dataset, "u2r4", evaluations, checks, output, smoke=True)
    assert manifest["status"] == "completed" and manifest["replicates"] == 2000
    with (output / "paired_differences.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert any(row["channel"] == "tdl-a-fast" and row["a"] == "b1t@3" and row["b"] == "t2-2d@4" for row in rows)
    assert any(row["channel"] == "tdl-c300" and row["metric"] == "x10" and row["b"] == "b1" for row in rows)
    def call():
        return c2.load_runs(dataset, "u2r4", evaluations, checks, smoke=True)

    path = evaluations[42] / "manifest.json"
    correct = shards.read_json(path)
    changed = deepcopy(correct)
    changed["receivers"]["b1t@3"]["sha256"] = "d" * 64
    shards.write_json(path, changed)
    _expect_rejection(call, "receiver identity")
    shards.write_json(path, correct)
    entry = correct["per_frame"][0]
    file = evaluations[42] / entry["path"]
    arrays = shards.load_npz(file)
    arrays["frame_ids"] = arrays["frame_ids"][::-1]
    shards.save_npz(file, **arrays)
    entry["sha256"] = shards.sha256(file)
    shards.write_json(path, correct)
    _expect_rejection(call, "frame IDs or order")


def check_nrx(root):
    from scripts import analyze_nrx_long as nrx, c2_analysis_common as common

    mcs, seed = 9, 42
    config = nrx.ROOT / "configs"
    selected = {(scene, snr) for scene in ("tdl-a", "tdl-c300") for snr in (-6, 10)} | {("double-tdl", 6), ("double-tdl", 10)}
    dataset = root / "dataset"
    metadata, _ = fixture_dataset(dataset, config / "testsets/b_u2r4_test.toml", selected)
    digest = shards.sha256(dataset / "manifest.json")
    points = common.point_starts(metadata)
    experiment, _ = load_experiment(config / "experiments/nrx_mu_long_mcs9_u2r4.toml")
    checks, runs = {}, {}
    for repeat in nrx.SEEDS:
        binding = dict(protocol=nrx.native.CYCLE_PROTOCOL, validation_data=experiment.nrx_cycle.validation_sha256,
                       training_data=getattr(experiment.nrx_cycle, f"train_{repeat}_sha256"))
        checkpoints = {}
        for step, selection in enumerate(nrx.SELECTIONS, 1):
            prefix = f"{selection}/ckpt-{step}"
            checkpoints[selection] = dict(training_seed=repeat, training_step=step, checkpoint_selection=selection,
                                          nrx_cycle=binding, checkpoint_identity=dict(prefix=prefix,
                                          file_sha256={f"{prefix}.index": "a" * 64,
                                                       f"{prefix}.data-00000-of-00001": "b" * 64}))
        record = dict(status="completed", diagnostic=True, formal=False, training_seed=repeat, nrx_cycle=binding,
                      stop_step=3, best_step=1, stop_reason="step_limit", best_mapper_bce=.5,
                      checkpoints=checkpoints, **nrx.native.cycle_usage(3))
        path = checks[repeat] = root / f"checked-{repeat}"
        shards.write_json(path / "manifest.json", record)
        for selection in nrx.SELECTIONS:
            path = root / f"{repeat}-{selection}"
            columns = dict(topology=nrx.TOPOLOGY, mcs_index=mcs, training_seed=repeat, checkpoint_selection=selection)
            specs = {"nrx": {"kind": "nrx", "nrx_training": checkpoints[selection]}}
            fixture_evaluation(path, metadata, digest, specs, columns)
            runs[repeat, selection] = compare.load_mu_evaluation(path, retain_all=True)
    accepted = nrx._checked_training(checks, mcs, smoke=True)
    best = runs[seed, "best"]
    for (repeat, selection), run in runs.items():
        nrx._validate_checkpoint_run(run, metadata, digest, points, best.digests, mcs, repeat, selection,
                                     accepted[repeat], smoke=True)
    errors = {}
    for point in points:
        parts = []
        for repeat in nrx.SEEDS:
            parts.extend(runs[repeat, selection].errors[point] for selection in nrx.SELECTIONS)
            parts.extend((np.ones_like(best.errors[point]), np.zeros_like(best.errors[point])))
        errors[point] = np.concatenate(parts)
    tables = nrx.summarize(mcs, best.ids, errors, best.layout, accepted, np.random.default_rng(common.BOOTSTRAP_SEED))
    assert len(tables["training"]) == 2 and all(row["sample_visits"] == 48 for row in tables["training"])
    primary = [row for row in tables["paired_differences"] if row["effect"] == "primary" and row["metric"] == "window_bler"]
    assert primary and all(row["delta"] < 0 for row in primary)
    altered = dict(best.digests)
    altered[next(iter(points))] = ("e" * 64, "f" * 64)
    _expect_rejection(lambda: nrx._validate_checkpoint_run(best, metadata, digest, points, altered, mcs, seed, "best",
                                                           accepted[seed], smoke=True), "paired input")
    wrong = deepcopy(accepted[seed])
    wrong["checkpoints"]["best"]["checkpoint_identity"]["file_sha256"]["best/ckpt-1.index"] = "f" * 64
    _expect_rejection(lambda: nrx._validate_checkpoint_run(best, metadata, digest, points, best.digests, mcs, seed,
                                                           "best", wrong, smoke=True), "receiver identity")
    _expect_rejection(lambda: nrx._checked_training(checks, mcs, smoke=False), "cycle check differs")
