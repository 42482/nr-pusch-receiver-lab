"""Golden harness: the ONLY API-dependent layer of the golden suite.

Refactors may update the bodies of these functions to call new APIs, but must keep
the computed quantities, seeds, data coordinates, receiver order and batch sizes.
Reference data and the assertions in test_golden.py must not be edited. Reviewers
diff this module against the v0.2.0 version line by line.

Written against fm_receiver v0.2.0.
"""

from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ROUND1_RUN = ROOT / "results/pipelines/20261116T134137"
NRX_RUN = ROOT / "results/nrx/20261125T091237"
GOLDEN_SEED = 20261129
POINTS = (("awgn", 4.0), ("tdl-a", 8.0))
FRAMES_PER_POINT = 32


def digest(*arrays):
    value = hashlib.sha256()
    for array in arrays:
        array = np.ascontiguousarray(array)
        value.update(str(array.dtype).encode() + str(array.shape).encode())
        value.update(array.tobytes())
    return value.hexdigest()


def numpy(tensor):
    return tensor.detach().cpu().numpy()


def _prepare():
    from fm_receiver.runtime import prepare_cache
    prepare_cache(ROOT)


def _config(device):
    from fm_receiver.config import DEFAULT_LINK_CHECK, load_link_config
    # Replaces load_config(ROOT / "config/b0.toml").
    config, _ = load_link_config(ROOT / DEFAULT_LINK_CHECK)
    return replace(config, runtime=replace(config.runtime, device=device))


def link(device, seed):
    """Physical link (transmitter, channel, B0 receiver) seeded as in v0.2.0."""
    _prepare()
    from fm_receiver.e2e_model import E2EModel
    from fm_receiver.runtime import seed_all
    config = _config(device)
    seed_all(seed, device, config.runtime.cpu_threads)
    return E2EModel(config, device, seed)


def golden_batches(model, device):
    """Two fixed points of 32 frames each, generated in-process."""
    from fm_receiver.runtime import seed_all
    batches = []
    for index, (channel, snr) in enumerate(POINTS):
        seed = GOLDEN_SEED + index
        seed_all(seed, device, 4)
        model.payload_rng.manual_seed(seed + 1)
        model.next_frame_id = index * FRAMES_PER_POINT
        batches.append(model.generate(FRAMES_PER_POINT, channel, snr))
    return batches


def observation_arrays(batch):
    obs, labels = batch.observation, batch.labels
    return {"frame_ids": numpy(obs.frame_ids), "y": numpy(obs.y), "no": numpy(obs.no),
            "tb_bits": numpy(labels.tb_bits), "mapper_bits": numpy(labels.mapper_bits)}


def observation(model, arrays, device):
    import torch
    from fm_receiver.data.schema import ObservationBatch
    return ObservationBatch(torch.from_numpy(arrays["frame_ids"]),
                            torch.from_numpy(arrays["y"]).to(device),
                            torch.from_numpy(np.asarray(arrays["no"])).to(device),
                            model.components.adapter.layout_id)


def _codec(model):
    from fm_receiver.sionna_adapter import CodingAdapter
    return CodingAdapter(model.components.adapter.encoder, model.components.receiver.decoder)


def _networks(model, codec, path, device):
    # Replaces comparison.read_networks(path, model, codec, device, None).
    from fm_receiver.receivers.registry import load_networks
    network, _ = load_networks(path, model.components, codec, device)
    return network.outer, network.inner


def run_b0(model, obs):
    result = model.receiver(obs)
    return {"tb_hat": numpy(result.tb_hat), "tb_crc": numpy(result.tb_crc), "llr": numpy(result.llr)}


def run_b1(model, obs, seed, device):
    # Replaces the NeuralReceiver import.
    from fm_receiver.receivers.registry import build_receiver
    codec = _codec(model)
    # Replaces _networks(...) and NeuralReceiver(model.components, outer)(obs).
    result = build_receiver("b1", model.components, codec,
                            checkpoint=ROUND1_RUN / f"jobs/train_outer_{seed}/output/best.pt", device=device)(obs)
    return {"tb_hat": numpy(result.tb_hat), "tb_crc": numpy(result.tb_crc), "llr": numpy(result.llr)}


def run_b2(model, obs, seed, device):
    # Replaces the NeuralReceiver import.
    from fm_receiver.receivers.registry import build_receiver
    codec = _codec(model)
    # Replaces _networks(...) and NeuralReceiver(model.components, outer, codec, inner)(obs).
    receiver = build_receiver("b2", model.components, codec,
                              checkpoint=ROUND1_RUN / f"jobs/joint_{seed}/output/best.pt", device=device)
    result = receiver(obs)
    # Replaces inner(codec.to_code_llr(result.llr), codec).
    decoded, error_logits = receiver.network.inner_output(codec.to_code_llr(result.llr))
    return {"tb_hat": numpy(result.tb_hat), "tb_crc": numpy(result.tb_crc), "llr": numpy(result.llr),
            "decoded": numpy(decoded), "error_logits": numpy(error_logits)}


def run_decoder_only(model, obs, seed, device):
    """Standalone G-ECCT on the traditional soft-detection LLR."""
    # Replaces the soft_detect import.
    from fm_receiver.receivers.registry import build_receiver
    codec = _codec(model)
    # Replaces _networks(...) for the inner-only checkpoint.
    receiver = build_receiver("decoder", model.components, codec,
                              checkpoint=ROUND1_RUN / f"jobs/train_decoder_{seed}/output/best.pt", device=device)
    # Replaces soft_detect(model.components, obs).
    llr, _, _ = receiver.network.front_llr(obs)
    # Replaces inner(codec.to_code_llr(llr), codec).
    decoded, error_logits = receiver.network.inner_output(codec.to_code_llr(llr))
    bits, crc = codec.to_tb(decoded)
    return {"tb_hat": numpy(bits), "tb_crc": numpy(crc), "decoded": numpy(decoded),
            "error_logits": numpy(error_logits)}


# ---------------------------------------------------------------- 2026-11-25 test set
def nrx_shard_indices(channel, snr):
    manifest = json.loads((NRX_RUN / "data/test/manifest.json").read_text())
    return [i for i, s in enumerate(manifest["shards"]) if s["channel"] == channel and s["snr_db"] == snr]


def paired_counts_from_shards(device, seed, channel, snr):
    """Four receivers on the stored 11-25 test shards of one point, as nrx/legacy.evaluate."""
    # Replaces bridge.observations/labels/predictions, build_receiver and the
    # per-shard NrxReplayReceiver loop that mirrored nrx/legacy.evaluate.
    from fm_receiver.evaluation.metrics import ErrorCounts
    from fm_receiver.evaluation.paired import evaluate

    _prepare()
    first_shard_bits = []
    first_shard = None

    def capture_first_shard(name, entry, result):
        nonlocal first_shard
        if name == "nrx":
            if first_shard is None:
                first_shard = entry["observations"]
            if first_shard == entry["observations"]:
                first_shard_bits.append(numpy(result.tb_hat))

    with tempfile.TemporaryDirectory(dir=ROOT / ".cache/tmp") as temporary:
        rows = evaluate(NRX_RUN / "data/test", [
            "b0=b0", f"b1=b1:checkpoint=@round1/train_outer_{seed}",
            f"b2=b2:checkpoint=@round1/joint_{seed}", f"nrx=nrx:predictions=@nrx_matched/predictions_{seed}",
        ], Path(temporary) / "evaluation", ROOT, device=device, points=((channel, snr),),
            stop="fixed", digest="shard", on_result=capture_first_shard)
    # Replaces ErrorCounts.to_dict() and the explicit first-shard NRX bit aggregation.
    counts = {row["receiver"]: {key: row[key] for key in ErrorCounts().to_dict()} for row in rows}
    return counts, rows[0]["input_sha256"], np.concatenate(first_shard_bits)


# ---------------------------------------------------------------- 2026-11-16 paired evaluation
def round1_paired_counts(device, seed, channel, snr):
    """B0/B1/B2 regenerated in-process exactly as evaluation/comparison.compare for one point."""
    # Replaces the seed setup and model.generate loop from evaluation/comparison.compare.
    from fm_receiver.config import load_testset
    from fm_receiver.data.datasets import make_testset
    # Replaces the comparison receiver, digest and adaptive stopping loop.
    from fm_receiver.evaluation.metrics import ErrorCounts
    from fm_receiver.evaluation.paired import evaluate

    _prepare()
    testset, config, _ = load_testset(ROOT / "configs/testsets/round1_paired.toml")
    with tempfile.TemporaryDirectory(dir=ROOT / ".cache/tmp") as temporary:
        directory = Path(temporary)
        points = ((channel, snr),)
        make_testset(testset, config, directory / "data", device, ROOT, points=points)
        rows = evaluate(directory / "data", [
            "b0=b0", f"b1=b1:checkpoint=@round1/train_outer_{seed}", f"b2=b2:checkpoint=@round1/joint_{seed}",
        ], directory / "evaluation", ROOT, device=device, points=points, stop="adaptive", digest="batch")
    counts = {row["receiver"]: {key: row[key] for key in ErrorCounts().to_dict()} for row in rows}
    return counts, rows[0]["input_sha256"]


# ---------------------------------------------------------------- training trajectory (CPU)
def train_steps(stage, steps=3):
    """A few deterministic optimizer steps; returns parameter digest and validation metrics."""
    import torch
    from fm_receiver.config import load_experiment
    from fm_receiver.training.checkpoint import load_checkpoint
    # Replaces the training.engine imports for options, sampling and optimization.
    from fm_receiver.training.data import TrainingData
    from fm_receiver.training.stages import TrainOptions
    from fm_receiver.training.trainer import build_training, optimizer_step, validate
    _prepare()
    # Replaces _config("cpu") for the training fixture.
    experiment, _ = load_experiment(ROOT / "configs/experiments" / ("b1.toml" if stage == "outer" else "b2.toml"))
    experiment = replace(experiment, link=replace(
        experiment.link, runtime=replace(experiment.link.runtime, device="cpu")))
    # Replaces TrainOptions(...) with the same trajectory overrides.
    options = TrainOptions.from_experiment(experiment, stage, 42, steps=steps, batch_size=4, microbatch=2,
                                           eval_interval=steps, validation_frames=8, patience=8, max_hours=1.)
    # Replaces build_training(config, "cpu", options).
    model, codec, networks = build_training(experiment, "cpu", options)
    # Replaces the sampled_batch cache kept on model by optimizer_step and validate.
    data = TrainingData(model, options)
    if stage == "joint":
        for key, name in (("outer", "train_outer_42"), ("inner", "train_decoder_42")):
            value = load_checkpoint(ROUND1_RUN / f"jobs/{name}/output/best.pt", "cpu",
                                    model.components.adapter.layout_id, codec.layout_id)
            getattr(networks, key).load_state_dict(value[key])
    optimizer = torch.optim.AdamW(networks.parameters(), lr=options.learning_rate,
                                  weight_decay=options.weight_decay)
    for step in range(steps):
        # Replaces optimizer_step(model, codec, networks, optimizer, options, step, options.microbatch).
        optimizer_step(data, networks, optimizer, options, step, options.microbatch)
    state = networks.state_dict()
    parameters = digest(*[numpy(state[k]) for k in sorted(state)])
    # Replaces validate(model, codec, networks, options).
    metrics = validate(data, networks, options)
    return parameters, {k: metrics[k] for k in ("loss", "mapper_bce", "mapper_ber", "bit_errors",
                                                "block_errors", "crc_failures", "total_blocks")}


# ---------------------------------------------------------------- dataset shards (2026-11-25 cache)
def regenerate_first_shard(kind, device):
    """Rebuild the first stored shard of an 11-25 dataset; returns (obs_sha256, labels_sha256)."""
    # Replaces the inline model.generate, TrainingData.batch (formerly sampled_batch)
    # and save_npz calls that mirrored nrx/legacy.export.
    from fm_receiver.config import load_experiment, load_testset
    from fm_receiver.data.datasets import export_training, make_testset
    from fm_receiver.data.shards import sha256

    _prepare()
    with tempfile.TemporaryDirectory(dir=ROOT / ".cache/tmp") as temporary:
        output = Path(temporary)
        if kind == "test":
            testset, config, _ = load_testset(ROOT / "configs/testsets/nrx_matched_test.toml")
            testset = replace(testset, frames_per_point=testset.shard_frames)
            manifest = make_testset(testset, config, output, device, ROOT, points=(("awgn", -4),))
        else:
            experiment, _ = load_experiment(ROOT / "configs/experiments/b1.toml")
            training = experiment.training
            outer = training.stages["outer"]
            outer = replace(outer, steps=1024 // outer.batch_size, validation_frames=1024)
            experiment = replace(experiment, training=replace(training, stages={"outer": outer}))
            manifest = export_training(experiment, "outer", 42, kind.removesuffix("_42"), output, device, ROOT)
        shard = manifest["shards"][0]
        return sha256(output / shard["observations"]), sha256(output / shard["labels"])


# ---------------------------------------------------------------- native NRX (TensorFlow env)
def nrx_native_predict(shard_index, seed=42):
    """Run the native TF worker on one stored test shard; returns float32 LLR[B,1,1248]."""
    data = NRX_RUN / "data/test"
    manifest = json.loads((data / "manifest.json").read_text())
    nvcc = ROOT / ".conda/nrx-reference/lib/python3.10/site-packages/nvidia/cuda_nvcc"
    env = dict(os.environ, PATH=f"{nvcc / 'bin'}:{os.environ['PATH']}",
               XLA_FLAGS=f"--xla_gpu_cuda_data_dir={nvcc}", PYTHONNOUSERSITE="1",
               CUDA_VISIBLE_DEVICES=os.environ.get("FMRX_GOLDEN_NRX_GPU", "0"))  # worker needs one GPU
    env.pop("PYTHONPATH", None)
    with tempfile.TemporaryDirectory(dir=ROOT / ".cache/tmp") as temporary:
        mini = Path(temporary) / "dataset"
        mini.mkdir()
        shard = manifest["shards"][shard_index]
        for name in (manifest["layout_file"], shard["observations"]):
            shutil.copy2(data / name, mini / name)
        subset = dict(manifest, frames=shard["frames"], shards=[shard])
        (mini / "manifest.json").write_text(json.dumps(subset, indent=2))
        output = Path(temporary) / "predictions"
        process = subprocess.run([str(ROOT / ".conda/nrx-reference/bin/python"), "-I",
                                  str(ROOT / "scripts/nrx_worker.py"), "predict",
                                  "--experiment", str(NRX_RUN / "experiment.json"), "--dataset", str(mini),
                                  "--checkpoint", str(NRX_RUN / f"train_{seed}"), "--output", str(output),
                                  "--seed", str(seed)], env=env, cwd=ROOT,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        if process.returncode:
            raise RuntimeError("Native NRX prediction failed:\n" + process.stderr[-4000:])
        name = shard["observations"].replace(".obs.npz", ".llr.npz")
        with np.load(output / name, allow_pickle=False) as value:
            return value["llr"].copy()


def stored_nrx_prediction(shard_index, seed=42):
    manifest = json.loads((NRX_RUN / "data/test/manifest.json").read_text())
    name = manifest["shards"][shard_index]["observations"].replace(".obs.npz", ".llr.npz")
    with np.load(NRX_RUN / f"predictions_{seed}" / name, allow_pickle=False) as value:
        return value["llr"].copy()
