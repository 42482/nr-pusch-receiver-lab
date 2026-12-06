"""Native upstream NRX frontend and training, with NumPy-only file boundaries."""

import argparse
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import re
import signal
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import numpy as np

from ..config.schema import require_nrx_layout
from ..config.pusch import V2_MCS, validate_v2_codec
from ..data.shards import (MU_LAYOUT_FIELDS, Reader, dataset, empty_output, load_npz, pusch_identity, read_json, read_manifest,
                           parse_points, point_prefixes, require_legacy_manifest, save_npz, select_points, sha256,
                           verify_file, write_json, writer_lock)
from ..evaluation.metrics import ue_labels
from ..paths import output_path, require_empty_output
from ..provenance import changed_files
from .environment import validate
from .experiment import (CYCLE_ANCHOR, CYCLE_FRAMES, CYCLE_PROTOCOL, CYCLE_TRAINING, TOPOLOGY_FIELDS,
                         cycle_config, experiment_fingerprint, implementation_record,
                         validate_source_change)
from .pilot import pilot_override

SMOKE_CYCLE_STEPS = 3
SMOKE_CYCLE_ANCHOR = 2
SMOKE_VALIDATION_FRAMES = 4


def configure(root, seed, device):
    validate(root)
    for name, relative in {"TMPDIR": "tmp", "XDG_CACHE_HOME": "xdg", "MPLCONFIGDIR": "matplotlib",
                           "CUDA_CACHE_PATH": "cuda", "PIP_CACHE_DIR": "pip"}.items():
        path = root / ".cache" / relative
        path.mkdir(parents=True, exist_ok=True)
        os.environ[name] = str(path)
    if device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import tensorflow as tf
    if tf.__version__ != "2.15.1" or np.__version__ != "1.26.4":
        raise ValueError("NRX environment versions differ from the supported profile")
    if sys.prefix != sys.base_prefix or not Path(sys.prefix).resolve().is_relative_to(root / ".conda"):
        raise ValueError("NRX requires an independent project Conda prefix")
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    tf.config.experimental.enable_tensor_float_32_execution(False)
    devices = tf.config.list_physical_devices("GPU")
    if device != "cpu" and len(devices) != 1:
        raise RuntimeError("NRX GPU worker requires exactly one visible GPU")
    for item in devices:
        tf.config.experimental.set_memory_growth(item, True)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    tf.random.set_global_generator(tf.random.Generator.from_seed(seed))
    if "torch" in sys.modules:
        raise RuntimeError("TensorFlow worker must not import PyTorch")
    return tf


class Frontend:
    def __init__(self, experiment, metadata, grid, tf):
        for record in (experiment, metadata):
            system = record.get("system_config", {}).get("system", {})
            require_nrx_layout(system.get("layout_version", 1), system.get("num_tx", 1), system.get("num_rx_ant", 1))
        self.layout_version = experiment.get("layout_version", 1)
        self.num_tx, self.num_rx_ant = 1, 1
        if self.layout_version == 2:
            if (experiment.get("format") != 2 or "legacy" in experiment
                    or metadata.get("layout_version") != 2
                    or any(experiment.get(key) != metadata[key] for key in TOPOLOGY_FIELDS)):
                raise ValueError("NRX experiment and dataset topology or ordered UE table differ")
            self.layout = {key: metadata[key] for key in MU_LAYOUT_FIELDS}
            self.num_tx, self.num_rx_ant = self.layout["num_tx"], self.layout["num_rx_ant"]
        else:
            for record in (experiment, metadata):
                require_legacy_manifest(record, "Native NRX", "Use a v2 NRX descriptor for multi-user data.")
        self.tf = tf
        from sionna.nr import PUSCHConfig, PUSCHTransmitter, PUSCHLSChannelEstimator
        from sionna.mimo import StreamManagement
        if importlib.metadata.version("sionna") != "0.18.0":
            raise ValueError("NRX requires Sionna 0.18.0")
        source = Path(experiment["sources"]["upstream"])
        lock = experiment["sources"]["upstream_lock"]
        for name, expected in lock["files"].items():
            if sha256(source / name) != expected:
                raise ValueError("Pinned upstream source changed")
        spec = importlib.util.spec_from_file_location("nrx_upstream_core", source / "utils/neural_rx.py")
        upstream = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(upstream)
        dataset_config = metadata["system_config"]
        c = experiment.get("system_config", dataset_config)
        if any(c[key] != dataset_config[key] for key in ("system", "dmrs")):
            raise ValueError("NRX experiment and dataset system or DMRS settings differ")
        s, d = c["system"], c["dmrs"]
        ue_table = experiment["ue_table"] if self.layout_version == 2 else [
            {"n_rnti": s["n_rnti"], "tb_n_id": s["n_cell_id"], "port": d["port"],
             "dmrs_n_id": [s["n_cell_id"], s["n_cell_id"]], "n_scid": d["n_scid"]}]
        pcs = []
        for ue in ue_table:
            pc = PUSCHConfig()
            for name, value in {"n_size_grid": s["n_size_bwp"], "subcarrier_spacing": s["subcarrier_spacing_khz"],
                                "cyclic_prefix": s["cyclic_prefix"], "n_cell_id": s["n_cell_id"],
                                "slot_number": s["slot_number"], "frame_number": s["frame_number"]}.items():
                setattr(pc.carrier, name, value)
            pc.n_size_bwp = s["n_size_bwp"]
            pc.n_start_bwp = 0
            pc.num_antenna_ports = pc.num_layers = 1
            pc.precoding = "non-codebook"
            pc.symbol_allocation = [0, s["num_ofdm_symbols"]]
            pc.mapping_type = d["mapping_type"]
            pc.n_rnti = ue["n_rnti"]
            pc.tb.mcs_table, pc.tb.mcs_index = s["mcs_table"], s["mcs_index"]
            pc.tb.n_id = ue["tb_n_id"]
            for name in ("config_type", "type_a_position", "length", "additional_position", "num_cdm_groups_without_data"):
                setattr(pc.dmrs, name, d[name])
            pc.dmrs.n_scid = ue["n_scid"]
            pc.dmrs.dmrs_port_set = [ue["port"]]
            pc.dmrs.n_id = ue["dmrs_n_id"]
            pc.check_config()
            pcs.append(pc)
        tx = PUSCHTransmitter(pcs if self.layout_version == 2 else pcs[0], return_bits=False, output_domain="freq")
        rg = tx.resource_grid
        type_grid = rg.build_type_grid().numpy()
        pilots = rg.pilot_pattern.pilots.numpy()
        if self.layout_version == 2:
            self.encoder = tx._tb_encoder
            for pc in pcs:
                validate_v2_codec(pc, self.encoder, s["mcs_index"])
            if s["mcs_index"] != 9 or cycle_config(experiment) is not None:
                pusch = pusch_identity(metadata["layout"])
                if s["mcs_index"] != 9 and experiment.get("pusch") != pusch:
                    raise ValueError("NRX experiment and dataset PUSCH identities differ")
                self.layout["pusch"] = pusch
            indices = np.stack([np.argwhere(user_grid[0] == 0) for user_grid in type_grid])
            for name, actual, dtype in (("type_grid", type_grid, "<i4"), ("pilots", pilots, "<c8"),
                                        ("data_re_indices", indices, "<i8")):
                expected = grid[name]
                if actual.shape != expected.shape or np.asarray(actual, dtype=dtype).tobytes() != (
                        np.asarray(expected, dtype=dtype).tobytes()):
                    raise ValueError(f"NRX {name} bytes differ from the dataset layout")
        else:
            np.testing.assert_array_equal(type_grid, grid["type_grid"])
            np.testing.assert_allclose(pilots, grid["pilots"], rtol=0, atol=1e-6)
            indices = np.argwhere(type_grid[0, 0] == 0)
            np.testing.assert_array_equal(indices, grid["data_re_indices"])
        params = SimpleNamespace(mcs_index=[s["mcs_index"]], transmitters=[tx], pusch_configs=[pcs],
                                  mask_pilots=False, num_rx_antennas=self.num_rx_ant,
                                  sm=StreamManagement(np.ones((1, self.num_tx), dtype=int), 1))
        m = experiment["model"]
        kwargs = dict(max_num_tx=self.num_tx, num_it=m["iterations"], d_s=m["state_dim"],
                      num_units_init=m["init_units"], num_units_agg=m["aggregate_units"],
                      num_units_state=m["state_units"], num_units_readout=m["readout_units"],
                      layer_demappers=None, layer_type_dense="dense", layer_type_conv=m["convolution"],
                      layer_type_readout="dense", nrx_dtype=tf.float32)
        self.training = upstream.CGNNOFDM(params, training=True, **kwargs)
        self.training._cgnn.apply_multiloss = m["multiloss"]
        self.inference = upstream.CGNNOFDM(params, training=False, **kwargs)
        self.iterations = m["iterations"] if m["multiloss"] else 1
        self.estimator = PUSCHLSChannelEstimator(rg, d["length"], d["additional_position"],
                                               d["num_cdm_groups_without_data"], interpolation_type="nn")
        self.indices = indices
        self.layout_id = metadata["layout_id"]
        layout = metadata["layout"]
        self.symbols, self.fft_size, bits_per_symbol = (layout[key] for key in
                                                       ("num_ofdm_symbols", "fft_size", "num_bits_per_symbol"))
        self.num_coded_bits = layout["num_coded_bits"]
        marker = np.arange(self.num_tx * self.symbols * self.fft_size * bits_per_symbol, dtype=np.float32).reshape(
            1, 1, self.num_tx, self.symbols, self.fft_size, bits_per_symbol)
        mapped = self.inference._rg_demapper(tf.constant(marker)).numpy().reshape(1, self.num_tx, -1)
        ordered_indices = indices if self.layout_version == 2 else indices[None]
        expected = np.stack([marker[0, 0, ue, coords[:, 0], coords[:, 1]].reshape(-1)
                             for ue, coords in enumerate(ordered_indices)])[None]
        np.testing.assert_array_equal(mapped, expected)
        self._compiled_predict = tf.function(self._predict, input_signature=[
            tf.TensorSpec([None, 1, self.num_rx_ant, self.symbols, self.fft_size], tf.complex64)])

    def inputs(self, y):
        tf = self.tf
        y = tf.convert_to_tensor(y, tf.complex64)
        h, _ = self.estimator([y, tf.constant(.1, tf.float32)])
        h = tf.transpose(h[:, 0, :, :self.num_tx, 0], [0, 2, 4, 3, 1])
        size = tf.shape(y)[0]
        # Upstream layout for every topology: [Re(h_0..h_{R-1}), Im(h_0..h_{R-1})] on the last axis.
        h = tf.concat([tf.math.real(h), tf.math.imag(h)], -1)
        return y, h, tf.ones([size, self.num_tx], tf.float32)

    def loss(self, y, bits):
        tf = self.tf
        y, h, active = self.inputs(y)
        loss, _ = self.training((y, h, active, [tf.cast(bits, tf.float32)], None,
                                 tf.ones([tf.shape(y)[0], self.num_tx, 1], tf.float32)), [0])
        return loss / self.iterations

    def sync(self):
        self.inference.set_weights(self.training.get_weights())

    def _predict(self, y):
        llr, _ = self.inference(self.inputs(y), [0])
        if self.layout_version == 2:
            llr = self.tf.ensure_shape(llr, [None, self.num_tx, self.num_coded_bits])
        return llr

    def predict(self, y):
        return self._compiled_predict(self.tf.convert_to_tensor(y, self.tf.complex64))

    def build(self, y, bits):
        self.loss(y, bits)
        self.predict(y)
        self.sync()


def environment(tf):
    return {"prefix": sys.prefix, "base_prefix": sys.base_prefix, "executable": sys.executable,
            "python": sys.version, "tensorflow": tf.__version__,
            "sionna": importlib.metadata.version("sionna"), "numpy": np.__version__,
            "gpu_devices": [d.name for d in tf.config.list_logical_devices("GPU")],
            "torch_imported": "torch" in sys.modules}


def predict_dataset(frontend, path, output, checkpoint_id, implementation, *, training=None, coverage=None,
                    dataset_sha256_expected=None):
    plan = None
    if coverage is not None:
        plan = point_prefixes(read_manifest(path), coverage["points"], coverage["frames_per_point"])
    if getattr(frontend, "layout_version", 1) == 2 and "pusch" in frontend.layout:
        dataset_manifest = read_manifest(path)
        if (dataset_manifest["layout_id"] != frontend.layout_id
                or pusch_identity(dataset_manifest["layout"]) != frontend.layout["pusch"]):
            raise ValueError("NRX predictions require the dataset for the frontend's MCS and layout")
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"status": "running", "layout_id": frontend.layout_id,
                "dataset_sha256": sha256(path / "manifest.json"), "checkpoint": checkpoint_id, "shards": [],
                **implementation}
    if dataset_sha256_expected is not None and manifest["dataset_sha256"] != dataset_sha256_expected:
        raise ValueError("NRX target dataset manifest SHA256 differs")
    if getattr(frontend, "layout_version", 1) == 2:
        manifest.update(frontend.layout)
    if training is not None:
        manifest.update(training)
    if coverage is not None:
        manifest["coverage"] = coverage
    write_json(output / "manifest.json", manifest)
    filenames = set()
    batches = dataset(path) if plan is None else dataset(path, observations=plan)
    for shard, obs, _ in batches:
        size = len(obs["y"]) if plan is None else plan[shard["observations"]]
        stem = Path(shard["observations"]).name.removesuffix(".obs.npz")
        name, suffix = f"{stem}.llr.npz", 1
        while name in filenames:
            name = f"{stem}-{suffix}.llr.npz"
            suffix += 1
        filenames.add(name)
        values = [frontend.predict(obs["y"][i:min(i + 16, size)]).numpy() for i in range(0, size, 16)]
        llr = np.concatenate(values).astype(np.float32)
        check_logits(frontend, llr, size)
        save_npz(output / name, frame_ids=obs["frame_ids"][:size], layout_id=np.asarray(frontend.layout_id), llr=llr)
        manifest["shards"].append({"observations": shard["observations"], "predictions": name,
                                   "sha256": sha256(output / name), **({"frames": size} if plan is not None else {})})
        if training is not None and "pilot_override" in training:
            manifest["shards"][-1]["layout_id"] = frontend.layout_id
        manifest["heartbeat_epoch"] = time.time()
        write_json(output / "manifest.json", manifest)
    if dataset_sha256_expected is not None and sha256(path / "manifest.json") != dataset_sha256_expected:
        raise ValueError("NRX target dataset manifest SHA256 changed during prediction")
    manifest.update(status="completed", heartbeat_epoch=time.time())
    write_json(output / "manifest.json", manifest)


def check_logits(frontend, logits, size):
    users = frontend.num_tx if getattr(frontend, "layout_version", 1) == 2 else 1
    if logits.shape != (size, users, frontend.num_coded_bits) or not np.isfinite(logits).all():
        raise ValueError("NRX output contract differs")


def gate_counts(root, validation, predictions, output, *, ue_table=None):
    # Each gate evaluates fresh predictions and requires a fresh evaluator output directory.
    with tempfile.TemporaryDirectory(prefix="gate-", dir=output) as temporary:
        directory = Path(temporary) / "counts"
        command = [str(root / ".conda/fm-receiver/bin/python"), "-I", str(root / "scripts/evaluate.py"),
                   "--dataset", str(validation), "--receiver", f"nrx=nrx:predictions={predictions}",
                   "--output", str(directory), "--device", "cpu"]
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
        rows = read_json(directory / "metrics.json")
        keys = ("bit_errors", "block_errors", "crc_failures", "total_blocks")
        if ue_table is None:
            row, = rows
            if row["receiver"] != "nrx":
                raise ValueError("Expected NRX gate counts")
            return {key: row[key] for key in keys}
        counts = []
        for row, labels in zip(rows, ue_labels(ue_table), strict=True):
            if row["receiver"] != "nrx" or any(row[key] != label for key, label in labels.items()):
                raise ValueError("NRX gate counts differ from the ordered UE table")
            counts.append({key: row[key] for key in keys})
        overall, *per_ue = counts
        return overall | {"per_ue": per_ue}


def overfit_passed(metrics, overfit, users=None):
    if metrics is None:
        return False
    frames = overfit["frames"]
    error_keys = ("bit_errors", "block_errors", "crc_failures")
    if users is None:
        return (metrics["mapper_ber"] <= overfit["mapper_ber_max"] and metrics["total_blocks"] == frames
                and all(metrics[key] == 0 for key in error_keys))
    return (metrics["total_blocks"] == frames * users and all(metrics[key] == 0 for key in error_keys)
            and len(metrics["per_ue"]) == users
            and all(ue["mapper_ber"] <= overfit["mapper_ber_max"] and ue["total_blocks"] == frames
                    and all(ue[key] == 0 for key in error_keys) for ue in metrics["per_ue"]))


def train(args, root, experiment, frontend, train_data, tf, implementation):
    args.output.mkdir(parents=True, exist_ok=True)
    # One writer per training directory, as for PyTorch training.
    with writer_lock(args.output):
        return _train(args, root, experiment, frontend, train_data, tf, implementation)


def cycle_binding(experiment, seed):
    config = cycle_config(experiment)
    if config is None or type(seed) is not int or seed not in (42, 43):
        raise ValueError("Expected an explicit NRX cycle and seed 42 or 43")
    return {"protocol": CYCLE_PROTOCOL, "training_data": getattr(config, f"train_{seed}_sha256"),
            "validation_data": config.validation_sha256}


def validate_cycle_inputs(experiment, seed, identity, inputs, *, overfit, steps):
    binding = cycle_binding(experiment, seed)
    if overfit or steps not in (None, CYCLE_TRAINING["steps"]):
        raise ValueError("NRX cycle starts from scratch (or its own resume) with the fixed update budget")
    for role, kind, frames, expected_seed in (
            ("training", "train", CYCLE_FRAMES, seed),
            ("validation", "validation", CYCLE_TRAINING["validation_frames"], 42)):
        manifest = inputs[role]
        source = manifest["identity"]
        exported_system = manifest["system_config"]
        system = experiment["system_config"]
        if (identity[f"{role}_data"] != binding[f"{role}_data"] or manifest.get("status") != "completed"
                or manifest.get("diagnostic") or manifest.get("formal") is False
                or source.get("diagnostic") or source.get("formal") is False
                or (source.get("kind"), manifest["frames"], source.get("seed"), source.get("batch_size"))
                != (kind, frames, expected_seed, CYCLE_TRAINING["batch_size"])
                or any(exported_system[field] != system[field] for field in ("system", "dmrs"))
                or any(manifest.get(field) != experiment[field] for field in TOPOLOGY_FIELDS)
                or sum(shard["frames"] for shard in manifest["shards"]) != frames):
            raise ValueError(f"NRX cycle {role} must match the bound formal archive")
    return binding


def cycle_usage(step):
    frames = step * CYCLE_TRAINING["batch_size"]
    epochs, tail = divmod(frames, CYCLE_FRAMES)
    return {"unique_training_frames": CYCLE_FRAMES, "complete_passes": epochs,
            "tail_frames": tail, "sample_visits": frames}


def _fixed_order(obs, start):
    ids = obs["frame_ids"]
    if not np.array_equal(ids, np.arange(start, start + len(ids))):
        raise ValueError("NRX cycle frame IDs must follow the fixed contiguous archive order")


def _cycle_improved(value, best):
    if not math.isfinite(value):
        raise FloatingPointError("Nonfinite NRX cycle validation Mapper BCE")
    return best is None or value < best


def _write_cycle_history(output, history):
    temporary = output / "history.jsonl.tmp"
    temporary.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in history))
    os.replace(temporary, output / "history.jsonl")


def _train(args, root, experiment, frontend, train_data, tf, implementation):
    options = experiment["training"]
    output = args.output
    validation = Reader(args.validation)
    multi_user = getattr(frontend, "layout_version", 1) == 2
    if (validation.manifest["layout_id"] != frontend.layout_id
            or validation.manifest.get("layout_version", 1) != (2 if multi_user else 1)
            or multi_user and any(validation.manifest.get(key) != frontend.layout[key] for key in MU_LAYOUT_FIELDS)
            or multi_user and "pusch" in frontend.layout
            and pusch_identity(validation.manifest["layout"]) != frontend.layout["pusch"]):
        raise ValueError("NRX training and validation dataset layouts differ")
    ue_table = frontend.layout["ue_table"] if multi_user else None
    batch_size = options["batch_size"]
    inputs = {"training": train_data.manifest, "validation": validation.manifest}
    for role, manifest in inputs.items():
        if any(shard["frames"] % batch_size for shard in manifest["shards"][:-1]):
            raise ValueError(f"Every non-final NRX {role} shard must contain a multiple of batch_size={batch_size} frames")
    if train_data.manifest["frames"] % batch_size:
        raise ValueError(f"NRX training total frames must be a multiple of batch_size={batch_size}")
    diagnostic_datasets = [role for role, manifest in inputs.items() if manifest.get("diagnostic") is True]
    cycle = cycle_config(experiment) is not None
    smoke = getattr(args, "smoke", False)
    if smoke and (not cycle or args.steps is not None):
        raise ValueError("NRX --smoke requires the cycle experiment without a step override")
    anchor_step = SMOKE_CYCLE_ANCHOR if smoke else CYCLE_ANCHOR
    expected_inputs = {"training": ("train", CYCLE_FRAMES if cycle else options["steps"] * batch_size),
                       "validation": ("validation", options["validation_frames"])}
    dataset_mismatches = {}
    for role, (kind, frames) in expected_inputs.items():
        manifest = inputs[role]
        dataset_identity = manifest.get("identity")
        actual_kind = dataset_identity.get("kind") if isinstance(dataset_identity, dict) else None
        actual = {"kind": actual_kind, "frames": manifest["frames"]}
        expected = {"kind": kind, "frames": frames}
        mismatches = {key: {"expected": expected[key], "actual": actual[key]}
                      for key in expected if actual[key] != expected[key]}
        if mismatches:
            dataset_mismatches[role] = mismatches
    # Historical descriptors omitted the overfit frame count and BER threshold.
    overfit = experiment["data"].get("overfit", {"frames": 64, "mapper_ber_max": 1e-3})
    identity = {"experiment": experiment_fingerprint(experiment), "seed": args.seed, "overfit": args.overfit,
                "training_data": sha256(args.dataset / "manifest.json"),
                "validation_data": sha256(args.validation / "manifest.json")}
    if multi_user and "pusch" in frontend.layout:
        identity.update(layout_id=frontend.layout_id, pusch=frontend.layout["pusch"])
    if cycle:
        identity["cycle"] = validate_cycle_inputs(experiment, args.seed, identity, inputs,
                                                  overfit=args.overfit, steps=args.steps)
    if smoke:
        identity["smoke"] = True
    if multi_user and args.overfit:
        recorded = train_data.manifest["identity"]
        schedule = recorded.get("data", {}).get("overfit_config", {})
        if (identity["training_data"] != identity["validation_data"] or recorded.get("kind") != "overfit"
                or train_data.manifest["frames"] != overfit["frames"]
                or any(schedule.get(key) != overfit[key] for key in ("frames", "channel", "snr_db", "seed_base"))):
            raise ValueError("NRX-MU requires the configured fixed overfit dataset for training and validation")
    state_path = output / "manifest.json"
    pointer_path = output / "resume.json"
    previous = {}
    pointer = None
    if state_path.exists():
        if not args.resume:
            raise ValueError("Training output exists; use resume")
        previous = read_json(state_path)
        if previous["identity"] != identity:
            raise ValueError("Training restart identity differs")
        # Without resume.json the run was interrupted before its first checkpoint: nothing is restored and it
        # starts over in place, with source changes still checked against the interrupted attempt.
        pointer = read_json(pointer_path) if pointer_path.exists() else None
    recorded_hashes = previous.get("implementation_hashes", experiment["implementation"])
    previous_hashes = pointer.get("implementation_hashes", recorded_hashes) if pointer is not None else recorded_hashes
    current_hashes = implementation["implementation_hashes"]
    current_provenance = implementation["provenance"]
    changes = changed_files(previous_hashes, current_hashes)
    validate_source_change("train", changes, args.allow_source_change)
    resume_source_changes = previous.get("resume_source_changes", [])
    previous_provenance = {"file_hashes": previous_hashes}
    if previous.get("implementation_hashes") == previous_hashes:
        previous_provenance = previous.get("provenance", previous_provenance)
    obs, truth = train_data.fetch(0, batch_size)
    frontend.build(obs["y"], truth["mapper_bits"])
    optimizer = tf.keras.optimizers.AdamW(learning_rate=options["learning_rate"], weight_decay=options["weight_decay"])
    optimizer.build(frontend.training.trainable_variables)
    step_var = tf.Variable(0, dtype=tf.int64, trainable=False)
    checkpoint = tf.train.Checkpoint(model=frontend.training, optimizer=optimizer, step=step_var,
                                     generator=tf.random.get_global_generator())
    # TF's own rotation could delete a prefix that resume.json still names after an interrupted save;
    # old prefixes are pruned only once no committed record can reference them.
    last = tf.train.CheckpointManager(checkpoint, str(output / "last"), max_to_keep=None)
    best = tf.train.CheckpointManager(checkpoint, str(output / "best"), max_to_keep=None)
    anchor = tf.train.CheckpointManager(checkpoint, str(output / "anchor40k"), max_to_keep=None) if cycle else None
    score, stale, elapsed = None, 0, 0.
    best_path, best_hashes = None, {}
    best_step, anchor_path, anchor_hashes, cycle_history = None, None, {}, []
    committed_step = None
    micro = options["microbatch"]
    if pointer is not None:
        restored_micro = pointer["microbatch"]
        if type(restored_micro) is not int or restored_micro <= 0 or options["batch_size"] % restored_micro:
            raise ValueError("Restored microbatch must divide the effective batch size")
        path = verified_checkpoint(output, pointer["checkpoint"], pointer["checkpoint_hashes"])
        checkpoint.restore(str(path)).assert_existing_objects_matched()
        committed_step = pointer["step"]
        score, stale, elapsed = pointer["best_score"], pointer["stale"], pointer["elapsed_seconds"]
        best_path, best_hashes = pointer["best_checkpoint"], pointer["best_checkpoint_hashes"]
        if cycle:
            best_step, anchor_path = pointer["best_step"], pointer["anchor40k_checkpoint"]
            anchor_hashes, cycle_history = pointer["anchor40k_checkpoint_hashes"], pointer["cycle_history"]
            if int(step_var.numpy()) != committed_step:
                raise ValueError("Restored NRX cycle step differs from its committed pointer")
            if best_path is not None:
                verified_checkpoint(output, best_path, best_hashes)
            if committed_step >= anchor_step:
                if checkpoint_step(anchor_path, "anchor40k") != anchor_step:
                    raise ValueError("NRX cycle is missing its configured anchor")
                verified_checkpoint(output, anchor_path, anchor_hashes)
            _write_cycle_history(output, cycle_history)
        micro = min(micro, restored_micro)
        if any(changes.values()):
            resume_source_changes.append({"step": pointer["step"], "source_changes": changes,
                                          "previous_provenance": previous_provenance,
                                          "provenance": current_provenance})
        random.setstate(tuple_state(pointer["python_random"]))
        n = pointer["numpy_random"]
        np.random.set_state((n[0], np.asarray(n[1], np.uint32), n[2], n[3], n[4]))
    elif previous and any(changes.values()):
        resume_source_changes.append({"step": 0, "source_changes": changes, "previous_provenance": previous_provenance,
                                      "provenance": current_provenance})
    limits = args.steps or options["overfit_steps" if args.overfit else "steps"]
    interval = options["overfit_eval_interval" if args.overfit else "eval_interval"]
    if smoke:
        limits, interval = SMOKE_CYCLE_STEPS, 1
    started = time.monotonic()
    stopped = []
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda number, frame: stopped.append(number))
    state = {"status": "running", "identity": identity, "step": int(step_var.numpy()),
             "best_score": score, "overfit": args.overfit, "options": options,
             "resume_source_changes": resume_source_changes,
             "formal_training": (not args.overfit and limits == options["steps"]
                                 and not diagnostic_datasets and not dataset_mismatches),
             "diagnostic_datasets": diagnostic_datasets, "dataset_mismatches": dataset_mismatches,
             "environment": environment(tf), "model_parameters": frontend.training.count_params(),
             **implementation}
    if smoke:
        state.update(diagnostic=True, formal=False)
    restored_validation = None
    if pointer is not None:
        # Older pointers fall back to this record until a new pointer is committed.
        state.update(implementation_hashes=previous_hashes, provenance=previous_provenance,
                     best_checkpoint=best_path, best_checkpoint_hashes=best_hashes, microbatch=micro)
        # Older pointers carry no validation record; the overfit gate is then decided at the next validation.
        restored_validation = pointer.get("validation")
        if restored_validation is not None:
            state["validation"] = restored_validation
        elif previous.get("step") == committed_step and "validation" in previous:
            state["validation"] = previous["validation"]
        if cycle:
            state.update(last_checkpoint=pointer["checkpoint"], last_checkpoint_hashes=pointer["checkpoint_hashes"])
    if cycle:
        state.update(best_step=best_step, anchor40k_checkpoint=anchor_path,
                     anchor40k_checkpoint_hashes=anchor_hashes, **cycle_usage(int(step_var.numpy())))
    write_json(state_path, state)

    def gate_passed(metrics):
        return overfit_passed(metrics, overfit, frontend.num_tx if multi_user else None)

    def save(improved=False, validation=None):
        nonlocal best_path, best_hashes, committed_step, best_step, anchor_path, anchor_hashes
        step = int(step_var.numpy())
        path = last.save(checkpoint_number=step)
        if improved:
            best_path = best.save(checkpoint_number=step)
            best_path = str(Path(best_path).resolve().relative_to(output.resolve()))
            best_hashes = checkpoint_hashes(output / best_path, output)
            best_step = step
        if cycle and step == anchor_step and anchor_path is None:
            prefix = Path(anchor.save(checkpoint_number=step))
            anchor_path = str(prefix.resolve().relative_to(output.resolve()))
            anchor_hashes = checkpoint_hashes(prefix, output)
        state.update(best_checkpoint=best_path, best_checkpoint_hashes=best_hashes)
        n = np.random.get_state()
        pointer = {"checkpoint": str(Path(path).resolve().relative_to(output.resolve())),
                   "checkpoint_hashes": checkpoint_hashes(Path(path), output),
                   "best_checkpoint": best_path, "best_checkpoint_hashes": best_hashes,
                   "implementation_hashes": current_hashes,
                   "step": step, "best_score": score,
                   "stale": stale, "microbatch": micro, "elapsed_seconds": elapsed + time.monotonic() - started,
                   "validation": validation,
                   "python_random": random.getstate(), "numpy_random": [n[0], n[1].tolist(), n[2], n[3], n[4]]}
        if cycle:
            checkpoint_records = {"best_step": best_step, "anchor40k_checkpoint": anchor_path,
                                  "anchor40k_checkpoint_hashes": anchor_hashes}
            pointer.update(checkpoint_records, cycle_history=cycle_history)
            state.update(checkpoint_records, last_checkpoint=pointer["checkpoint"],
                         last_checkpoint_hashes=pointer["checkpoint_hashes"], **cycle_usage(step))
        write_json(pointer_path, pointer)
        committed_step = step
        state.update(implementation_hashes=current_hashes, provenance=current_provenance)
        recorded = read_json(state_path).get("best_checkpoint") if state_path.exists() else None
        prune_checkpoints(output, {pointer["checkpoint"], best_path, recorded})

    def make_step(part_size):
        variables = frontend.training.trainable_variables

        @tf.function
        def update(y, target):
            accumulated = [tf.zeros_like(v) for v in variables]
            participating = [False] * len(variables)
            loss_sum = tf.constant(0.)
            for start in range(0, options["batch_size"], part_size):
                with tf.GradientTape() as tape:
                    loss = frontend.loss(y[start:start + part_size], target[start:start + part_size])
                    loss = loss * part_size / options["batch_size"]
                    tf.debugging.assert_all_finite(loss, "Nonfinite loss")
                gradients = tape.gradient(loss, variables)
                for i, gradient in enumerate(gradients):
                    if gradient is not None:
                        tf.debugging.assert_all_finite(gradient, "Nonfinite gradient")
                        accumulated[i] += gradient
                        participating[i] = True
                loss_sum += loss
            selected = [(g, v) for g, v, active in zip(accumulated, variables, participating) if active]
            clipped, norm = tf.clip_by_global_norm([g for g, _ in selected], options["gradient_clip"])
            tf.debugging.assert_positive(norm, "Missing gradients")
            optimizer.apply_gradients(zip(clipped, [v for _, v in selected]))
            return loss_sum
        return update

    update = make_step(micro)
    metrics = restored_validation
    try:
        while int(step_var.numpy()) < limits:
            # A resume can start after a stop condition was committed but before the status was written.
            if args.overfit and gate_passed(metrics):
                state.update(status="completed", overfit_passed=True)
                break
            if not args.overfit and stale >= options["patience"]:
                state["status"] = "early_stopped"
                break
            if stopped or elapsed + time.monotonic() - started >= args.max_hours * 3600:
                state["status"] = "interrupted" if stopped else "budget_exhausted"
                break
            index = int(step_var.numpy()) * options["batch_size"] % train_data.manifest["frames"]
            obs, truth = train_data.fetch(index, options["batch_size"])
            if cycle:
                _fixed_order(obs, index)
            try:
                update(tf.constant(obs["y"]), tf.constant(truth["mapper_bits"], tf.float32))
            except tf.errors.ResourceExhaustedError:
                if micro == 1:
                    raise
                micro //= 2
                while options["batch_size"] % micro:
                    micro -= 1
                update = make_step(micro)
                continue
            step_var.assign_add(1)
            step = int(step_var.numpy())
            if step % interval == 0 or step == limits:
                frontend.sync()
                total_loss, errors, total_bits = 0., 0, 0
                if multi_user:
                    total_loss = np.zeros(frontend.num_tx, dtype=np.float64)
                    errors = np.zeros(frontend.num_tx, dtype=np.int64)
                frames = SMOKE_VALIDATION_FRAMES if smoke else validation.manifest["frames"]
                for offset in range(0, frames, micro):
                    obs, truth = validation.fetch(offset, min(micro, frames - offset))
                    if cycle:
                        _fixed_order(obs, offset)
                    logits = frontend.predict(obs["y"])
                    targets = tf.constant(truth["mapper_bits"], tf.float32)
                    bce = tf.nn.sigmoid_cross_entropy_with_logits(labels=targets, logits=logits)
                    if multi_user:
                        total_loss += tf.reduce_sum(bce, axis=(0, 2)).numpy()
                        mismatches = tf.cast(tf.not_equal(logits > 0, targets > 0), tf.int64)
                        errors += tf.reduce_sum(mismatches, axis=(0, 2)).numpy()
                        total_bits += int(targets.shape[0] * targets.shape[2])
                    else:
                        total_loss += float(tf.reduce_sum(bce))
                        errors += int(tf.reduce_sum(tf.cast(tf.not_equal(logits > 0, targets > 0), tf.int64)))
                        total_bits += int(np.prod(targets.shape))
                if multi_user:
                    value = float(total_loss.mean() / total_bits)
                    metrics = {"mapper_bce": value, "mapper_ber": float(errors.mean() / total_bits),
                               "per_ue": [label | {"mapper_bce": float(bce / total_bits),
                                                   "mapper_ber": float(error / total_bits)}
                                          for label, bce, error in zip(ue_labels(ue_table)[1:], total_loss, errors,
                                                                       strict=True)]}
                else:
                    value = total_loss / total_bits
                    metrics = {"mapper_bce": value, "mapper_ber": errors / total_bits}
                improved = _cycle_improved(value, score) if cycle else score is None or value < score
                score, stale = (value, 0) if improved else (score, stale + 1)
                if args.overfit:
                    prediction_path = output / "gate_predictions"
                    predict_dataset(frontend, args.validation, prediction_path, f"step-{step}", implementation)
                    if multi_user:
                        counts = gate_counts(root, args.validation, prediction_path, output, ue_table=ue_table)
                        for ue, ue_counts in zip(metrics["per_ue"], counts.pop("per_ue"), strict=True):
                            ue.update(ue_counts)
                        metrics.update(counts)
                    else:
                        metrics.update(gate_counts(root, args.validation, prediction_path, output))
                if cycle:
                    cycle_history.append({"step": step, **metrics})
                save(improved, metrics)
                state.update(step=step, validation=metrics, best_score=score, microbatch=micro,
                             elapsed_seconds=elapsed + time.monotonic() - started, heartbeat_epoch=time.time())
                if cycle:
                    _write_cycle_history(output, cycle_history)
                else:
                    with (output / "history.jsonl").open("a") as stream:
                        stream.write(json.dumps({"step": step, **metrics}) + "\n")
                write_json(state_path, state)
                print(f"NRX seed={args.seed} step={step}: BCE={value:.6g}, BER={metrics['mapper_ber']:.6g}", flush=True)
                if args.overfit and gate_passed(metrics):
                    state.update(status="completed", overfit_passed=True)
                    break
                if not args.overfit and stale >= options["patience"] and (not cycle or step < limits):
                    state["status"] = "early_stopped"
                    break
        else:
            if not args.overfit:
                state["status"] = "completed"
            elif gate_passed(metrics):
                state.update(status="completed", overfit_passed=True)
            else:
                state["status"] = "overfit_failed"
        if int(step_var.numpy()) != committed_step:
            save()
    except BaseException as exc:
        state.update(status="failed", error=str(exc))
        raise
    finally:
        state.update(step=int(step_var.numpy()), elapsed_seconds=elapsed + time.monotonic() - started,
                     heartbeat_epoch=time.time())
        if cycle:
            stop_reason = {"completed": "step_limit", "early_stopped": "patience",
                           "budget_exhausted": "wall_clock"}.get(state["status"], state["status"])
            state.update(stop_reason=stop_reason, stop_step=state["step"], **cycle_usage(state["step"]))
        write_json(state_path, state)
    return 0 if state["status"] in ("completed", "early_stopped") else 2


def tuple_state(value):
    return tuple(tuple_state(v) for v in value) if isinstance(value, list) else value


def _override_checkpoint(args, experiment, selection):
    saved = read_json(args.checkpoint_dir / "manifest.json")
    identity = saved["identity"]
    if identity["experiment"] != experiment_fingerprint(experiment):
        raise ValueError("Inference experiment differs from training")
    if identity.get("seed") != args.seed:
        raise ValueError("Prediction seed differs from the training seed")
    if cycle_config(experiment) is not None and identity.get("cycle") != cycle_binding(experiment, args.seed):
        raise ValueError("Prediction NRX cycle archive binding differs")
    if (saved.get("formal_training") is not True or saved.get("diagnostic") or saved.get("formal") is False
            or identity.get("smoke") or identity.get("overfit") is not False
            or saved.get("status") not in ("completed", "early_stopped")):
        raise ValueError("NRX pilot override requires a formal completed training checkpoint")
    path, training = select_checkpoint(args.checkpoint_dir, saved, selection)
    step = training["training_step"]
    if not 0 < step <= saved["step"] or selection == "best" and step != saved.get("best_step", step):
        raise ValueError("NRX checkpoint selection differs from the committed training step")
    checkpoint = training["checkpoint_identity"]
    prefix, hashes = checkpoint["prefix"], checkpoint["file_sha256"]
    parts = len(hashes) - 1
    if set(hashes) != {f"{prefix}.index", *(f"{prefix}.data-{i:05d}-of-{parts:05d}" for i in range(parts))}:
        raise ValueError("NRX pilot override requires a complete TensorFlow checkpoint shard set")
    return path, saved, training


def main(root):
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("probe", "train", "predict", "check-cycle"))
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--validation", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path, help="Training output directory for predict")
    parser.add_argument("--checkpoint", metavar="last|best|anchor40k",
                        help="Predict checkpoint selection (default: best). Also accepts a legacy training path.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--overfit", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--allow-source-change", action="store_true")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--smoke", action="store_true", help="Use or accept the diagnostic cycle budget")
    parser.add_argument("--diagnostic-prefix", action="store_true",
                        help="Predict a fixed frame prefix using a formal checkpoint")
    parser.add_argument("--pilot-override-source", type=Path, help="Frozen slot 0 test dataset for NRX prediction")
    parser.add_argument("--dataset-sha256", help="Require this target dataset manifest SHA256 for prediction")
    parser.add_argument("--points", type=parse_points)
    parser.add_argument("--frames-per-point", type=int)
    parser.add_argument("--max-hours", type=float, default=8.)
    args = parser.parse_args()
    prefix = args.points is not None or args.frames_per_point is not None
    if args.action != "predict" and (args.diagnostic_prefix or args.pilot_override_source or args.dataset_sha256):
        parser.error("Diagnostic prefixes, pilot overrides and dataset digests require predict")
    if args.diagnostic_prefix and (args.smoke or not args.frames_per_point or args.frames_per_point < 1):
        parser.error("--diagnostic-prefix requires a positive --frames-per-point and a formal checkpoint")
    if prefix and not args.diagnostic_prefix and (
            args.action != "predict" or not args.smoke or args.frames_per_point != 4):
        parser.error("Point selection requires diagnostic prediction with --frames-per-point 4")
    if args.action == "check-cycle":
        if args.checkpoint_dir is None:
            parser.error("check-cycle requires --checkpoint-dir DIR")
        result = check_cycle_training(args.checkpoint_dir, read_json(args.experiment), args.seed, smoke=args.smoke)
        if args.output is None:
            print(json.dumps(result, indent=2, allow_nan=False))
        else:
            with empty_output(output_path(args.output, args.checkpoint_dir)):
                write_json(args.output / "manifest.json", result)
        return 0
    if args.dataset is None or args.output is None:
        parser.error("probe, train and predict require --dataset and --output")
    selections = ("last", "best", "anchor40k")
    selection = args.checkpoint or "best"
    if args.action == "predict" and args.checkpoint_dir is None and selection not in selections:
        args.checkpoint_dir, selection = Path(selection), "best"
    try:
        args.output = output_path(args.output, *(path for path in (args.dataset, args.validation, args.checkpoint_dir,
                                                                  args.pilot_override_source) if path is not None))
        if args.action in ("probe", "predict"):
            require_empty_output(args.output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.action == "train" and args.validation is None:
        parser.error("train requires --validation")
    if args.action == "predict" and (args.checkpoint_dir is None or selection not in selections):
        parser.error("predict requires --checkpoint-dir DIR and accepts --checkpoint last|best|anchor40k")
    experiment = read_json(args.experiment)
    if args.pilot_override_source is not None:
        if args.smoke:
            parser.error("NRX pilot override uses formal weights with optional --diagnostic-prefix")
        path, saved, training = _override_checkpoint(args, experiment, selection)
    if args.dataset_sha256 is not None and sha256(args.dataset / "manifest.json") != args.dataset_sha256:
        raise ValueError("NRX target dataset manifest SHA256 differs")
    metadata = read_manifest(args.dataset)
    coverage = None
    if prefix:
        points = select_points(((entry["channel"], entry["snr_db"]) for entry in metadata["points"]), args.points)
        coverage = {"points": points, "frames_per_point": args.frames_per_point}
    source = Path(experiment["sources"]["upstream"])
    if not source.is_absolute():
        experiment["sources"]["upstream"] = str(args.experiment.resolve().parent / source)
    implementation = implementation_record(root, experiment)
    frontend_experiment = experiment
    override = None
    if args.pilot_override_source is not None:
        if not prefix and (metadata.get("diagnostic") or metadata.get("formal") is False):
            raise ValueError("NRX pilot override requires explicit coverage for a diagnostic dataset")
        frontend_experiment, grid, override = pilot_override(
            args.pilot_override_source, args.dataset, args.checkpoint_dir, experiment, sha256(args.experiment),
            metadata, saved, training)
    else:
        layout_path = verify_file(args.dataset, metadata["layout_file"], metadata["layout_sha256"])
        grid = load_npz(layout_path)
    tf = configure(root, args.seed, args.device)
    if override is None:
        frontend = Frontend(frontend_experiment, metadata, grid, tf)
    else:
        # The upstream source can be inside a frozen artifact.
        dont_write_bytecode = sys.dont_write_bytecode
        try:
            sys.dont_write_bytecode = True
            frontend = Frontend(frontend_experiment, metadata, grid, tf)
        finally:
            sys.dont_write_bytecode = dont_write_bytecode
        frontend.layout["pusch"] = pusch_identity(metadata["layout"])
    if args.action in ("probe", "train"):
        reader = Reader(args.dataset)
        if args.action == "train":
            return train(args, root, experiment, frontend, reader, tf, implementation)
        size = min(experiment["training"]["batch_size"], metadata["shards"][0]["frames"])
        obs, truth = reader.fetch(0, size)
        if frontend.layout_version == 2:
            np.testing.assert_array_equal(frontend.encoder(tf.cast(truth["tb_bits"], tf.float32)).numpy(),
                                          truth["mapper_bits"])
        frontend.build(obs["y"], truth["mapper_bits"])
        logits = frontend.predict(obs["y"]).numpy()
        direct = frontend.inference(frontend.inputs(obs["y"]), [0])[0].numpy()
        np.testing.assert_allclose(logits, direct, rtol=1e-4, atol=1e-5)
        check_logits(frontend, logits, len(obs["y"]))
        with empty_output(args.output):
            write_json(args.output / "manifest.json", {"status": "completed", "environment": environment(tf),
                       "pilot_and_grid_alignment": True, "mapper_order_verified": True,
                       "native_inference_max_abs_difference": float(np.max(np.abs(logits-direct))),
                       "parameters": frontend.training.count_params(), **implementation})
    elif override is None:
        saved = read_json(args.checkpoint_dir / "manifest.json")
        if bool(saved["identity"].get("smoke")) != args.smoke:
            raise ValueError("NRX prediction mode differs from the checkpoint")
        if args.diagnostic_prefix and (saved.get("formal_training") is not True
                                       or saved.get("diagnostic") or saved.get("formal") is False):
            raise ValueError("NRX diagnostic prefix requires a formal training checkpoint")
        if saved["identity"]["experiment"] != experiment_fingerprint(experiment):
            raise ValueError("Inference experiment differs from training")
        cycle = cycle_config(experiment) is not None
        if (experiment.get("pusch") is not None or cycle) and (
                saved["identity"].get("pusch") != frontend.layout["pusch"]
                or saved["identity"].get("layout_id") != frontend.layout_id):
            raise ValueError("NRX checkpoint PUSCH identity differs from the inference layout")
        if cycle and saved["identity"].get("cycle") != cycle_binding(experiment, args.seed):
            raise ValueError("Prediction NRX cycle archive binding differs")
        path, training = select_checkpoint(args.checkpoint_dir, saved, selection,
                                           multi_user=experiment.get("layout_version") == 2)
        if training is not None and training["training_seed"] != args.seed:
            raise ValueError("Prediction seed differs from the training seed")
    if args.action == "predict":
        dataset_sha256_expected = args.dataset_sha256
        if override is not None:
            training = training | {"pilot_override": override}
            dataset_sha256_expected = dataset_sha256_expected or override["target_dataset_sha256"]
        if args.diagnostic_prefix:
            training = (training or {}) | {"diagnostic": True, "formal": False}
        # Inference deliberately never opens label files.
        observations = None if coverage is None else point_prefixes(metadata, points, args.frames_per_point)
        first = next(dataset(args.dataset, observations=observations))[1]
        frontend.predict(first["y"][:1])
        checkpoint = tf.train.Checkpoint(model=frontend.inference)
        checkpoint.restore(str(path)).assert_existing_objects_matched().expect_partial()
        with empty_output(args.output):
            predict_dataset(frontend, args.dataset, args.output, str(path), implementation, training=training,
                            coverage=coverage, dataset_sha256_expected=dataset_sha256_expected)
    return 0


def checkpoint_hashes(prefix, base):
    prefix, base = Path(prefix).resolve(), Path(base).resolve()
    if prefix == base or not prefix.is_relative_to(base):
        raise ValueError("TensorFlow checkpoint prefix is outside the checkpoint directory")
    files = [path for path in prefix.parent.iterdir() if path.name.startswith(prefix.name + ".") and path.is_file()]
    if any(not path.resolve().is_relative_to(base) for path in files):
        raise ValueError("TensorFlow checkpoint file is outside the checkpoint directory")
    if len(files) < 2:
        raise ValueError("Incomplete TensorFlow checkpoint")
    return {str(path.relative_to(base)): sha256(path) for path in files}


CHECKPOINT_FILE = re.compile(r"(ckpt-\d+)\.(index|data-\d+-of-\d+)")


def prune_checkpoints(output, keep):
    """Remove TF checkpoint prefixes under last/ and best/ that no committed record references."""
    for directory in ("last", "best"):
        folder = Path(output) / directory
        if not folder.is_dir():
            continue
        for path in folder.iterdir():
            match = CHECKPOINT_FILE.fullmatch(path.name)
            if match and f"{directory}/{match.group(1)}" not in keep:
                path.unlink()


def verified_checkpoint(base, name, hashes):
    prefix = (base / name).resolve()
    if checkpoint_hashes(prefix, base) != hashes:
        raise ValueError(f"TensorFlow checkpoint files or digests differ: {name}")
    return prefix


def checkpoint_step(name, selection):
    match = re.fullmatch(rf"{selection}/ckpt-(\d+)", name) if isinstance(name, str) else None
    if match is None:
        raise ValueError(f"Invalid {selection} NRX checkpoint prefix: {name!r}")
    return int(match[1])


def prediction_training(saved, step, selection, name, hashes):
    seed = saved["identity"].get("seed")
    if type(seed) is not int:
        raise ValueError("Missing NRX training seed")
    result = {"training_seed": seed, "training_step": step, "checkpoint_selection": selection,
              "checkpoint_identity": {"prefix": name, "file_sha256": hashes}}
    if "cycle" in saved["identity"]:
        result["nrx_cycle"] = saved["identity"]["cycle"]
    if saved["identity"].get("smoke"):
        result.update(diagnostic=True, formal=False)
    return result


def last_checkpoint(directory, saved):
    """Verify the committed last checkpoint using the training manifest and resume pointer."""
    directory = Path(directory)
    pointer = read_json(directory / "resume.json")
    step, name = pointer.get("step"), pointer.get("checkpoint")
    if (type(step) is not int or type(saved.get("step")) is not int or step != saved["step"]
            or checkpoint_step(name, "last") != step):
        raise ValueError("Committed last NRX checkpoint step differs from the training manifest")
    hashes = pointer.get("checkpoint_hashes")
    if "cycle" in saved["identity"] and (name != saved.get("last_checkpoint")
                                        or hashes != saved.get("last_checkpoint_hashes")):
        raise ValueError("NRX cycle last checkpoint differs from the training manifest")
    path = verified_checkpoint(directory, name, hashes)
    return path, prediction_training(saved, step, "last", name, hashes)


def select_checkpoint(directory, saved, selection, *, multi_user=True):
    directory = Path(directory)
    if selection == "last":
        return last_checkpoint(directory, saved)
    cycle = "cycle" in saved["identity"]
    if selection != "best" and (selection != "anchor40k" or not cycle):
        raise ValueError("anchor40k requires an NRX cycle run")
    name = saved.get(f"{selection}_checkpoint")
    if not name:
        raise ValueError(f"No committed {selection} NRX checkpoint")
    hashes = saved[f"{selection}_checkpoint_hashes"]
    path = verified_checkpoint(directory, name, hashes)
    if not multi_user:
        return path, None
    step = checkpoint_step(name, selection)
    anchor_step = SMOKE_CYCLE_ANCHOR if saved["identity"].get("smoke") else CYCLE_ANCHOR
    if cycle and (step > saved["step"] or step != (anchor_step if selection == "anchor40k" else saved["best_step"])):
        raise ValueError(f"Committed {selection} NRX cycle step differs")
    return path, prediction_training(saved, step, selection, name, hashes)


def check_cycle_training(directory, experiment, seed, *, smoke=False):
    """Accept either protocol endpoint and verify history, data identity and all three checkpoints."""
    directory = Path(directory)
    saved = read_json(directory / "manifest.json")
    pointer = read_json(directory / "resume.json")
    binding = cycle_binding(experiment, seed)
    identity = saved["identity"]
    options = experiment["training"]
    system = experiment["system_config"]["system"]
    expected_pusch = pusch_identity(V2_MCS[system["mcs_index"]].layout, mcs_index=system["mcs_index"])
    if (identity.get("cycle") != binding or identity.get("seed") != seed or identity.get("overfit") is not False
            or identity.get("experiment") != experiment_fingerprint(experiment)
            or identity.get("pusch") != expected_pusch or not identity.get("layout_id")
            or any(identity.get(role) != binding[role] for role in ("training_data", "validation_data"))
            or saved.get("options") != options or saved.get("formal_training") is not (not smoke)
            or bool(identity.get("smoke")) != smoke
            or bool(saved.get("diagnostic")) != smoke or (saved.get("formal") is False) != smoke
            or saved.get("diagnostic_datasets") != [] or saved.get("dataset_mismatches") != {}):
        raise ValueError("NRX cycle training identity differs from the formal protocol")
    step, reason = saved.get("step"), saved.get("stop_reason")
    cap, interval, patience = (options[key] for key in ("steps", "eval_interval", "patience"))
    anchor_step = CYCLE_ANCHOR
    if smoke:
        cap, interval, anchor_step = SMOKE_CYCLE_STEPS, 1, SMOKE_CYCLE_ANCHOR
    if (type(step) is not int or not anchor_step <= step <= cap or step % interval
            or step != saved.get("stop_step")
            or (saved.get("status"), reason) != (("completed", "step_limit") if step == cap else
                                                 ("early_stopped", "patience"))
            or any(saved.get(key) != value for key, value in cycle_usage(step).items())):
        raise ValueError("NRX cycle did not reach a valid protocol endpoint")
    history = [json.loads(line) for line in (directory / "history.jsonl").read_text().splitlines()]
    if history != pointer.get("cycle_history") or [row["step"] for row in history] != list(range(interval, step + 1, interval)):
        raise ValueError("NRX cycle validation history differs from its committed schedule")
    best_step, best_bce, stale = None, None, 0
    for row in history:
        if stale >= patience:
            raise ValueError("NRX cycle continued past its patience limit")
        value = row["mapper_bce"]
        if _cycle_improved(value, best_bce):
            best_step, best_bce, stale = row["step"], value, 0
        else:
            stale += 1
    if (reason == "patience" and stale != patience or pointer.get("stale") != stale
            or any(record.get("best_step") != best_step or record.get("best_score") != best_bce
                   for record in (saved, pointer))
            or any(saved.get(key) != pointer.get(key) for selection in ("best", "anchor40k")
                   for key in (f"{selection}_checkpoint", f"{selection}_checkpoint_hashes"))
            or {key: value for key, value in history[-1].items() if key != "step"} != saved.get("validation")):
        raise ValueError("NRX cycle best checkpoint or stopping decision differs from validation history")
    return {"status": "completed", "training_seed": seed, "stop_step": step, "stop_reason": reason,
            "best_step": best_step, "best_mapper_bce": best_bce, "nrx_cycle": binding,
            **({"diagnostic": True, "formal": False} if smoke else {}), **cycle_usage(step),
            "checkpoints": {selection: select_checkpoint(directory, saved, selection)[1]
                            for selection in ("best", "last", "anchor40k")}}
