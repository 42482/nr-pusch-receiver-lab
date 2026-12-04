#!/usr/bin/env python3
"""Measure B1 v2 network and pre-BP front-end inference latency."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch

from fm_receiver.config import load_experiment
from fm_receiver.data import shards
from fm_receiver.e2e_model import E2EModel
from fm_receiver.evaluation.artifacts import resolve_artifact
from fm_receiver.paths import output_path
from fm_receiver.receivers.registry import build_receiver
from fm_receiver.runtime import resolve_device, seed_all


def measure(forward, device, warmup, batches):
    for _ in range(warmup):
        forward()
    times_ms = []
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        stream = torch.cuda.current_stream(device)
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        for _ in range(batches):
            start.record(stream)
            forward()
            end.record(stream)
            end.synchronize()
            times_ms.append(start.elapsed_time(end))
    else:
        for _ in range(batches):
            start_ns = perf_counter_ns()
            forward()
            times_ms.append((perf_counter_ns() - start_ns) / 1e6)
    return {"median_ms": median(times_ms), "samples_ms": times_ms}


@torch.inference_mode()
def profile(network, observation, *, warmup=20, batches=50):
    outer = network.eval().outer
    if outer is None or not outer.multi_user or network.feedback_rounds:
        raise ValueError("Latency profiling requires a B1 v2 network without feedback")
    device = observation.y.device
    h, _ = network._outer_channel_estimate(observation)
    features = outer.v2_features(observation, h)
    return {
        "device": str(device), "gpu_model": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "precision": "fp32", "timer": "cuda_events" if device.type == "cuda" else "perf_counter_ns",
        "batch_size": len(observation.y), "warmup_batches": warmup, "timed_batches": batches,
        "input_features": outer.config.input_features, "repeated_resident_batch": True,
        "network": {"boundary": "Assembled features to Mapper LLR",
                    **measure(lambda: outer.forward_v2_features(features), device, warmup, batches)},
        "frontend": {"boundary": "Resident y and noise variance to Mapper LLR before BP",
                     **measure(lambda: network.front_llr(observation), device, warmup, batches)},
    }


def profile_checkpoint(experiment, checkpoint, digest, device, snr_db, *, warmup=20, batches=50):
    if experiment.receiver.kind != "b1" or experiment.link.system.layout_version != 2:
        raise ValueError("Latency profiling requires a B1 v2 experiment")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    runtime = experiment.link.runtime
    seed_all(runtime.seed, device, runtime.cpu_threads)
    model = E2EModel(experiment.link, device, runtime.seed)
    receiver = build_receiver("b1", model.components, checkpoint=checkpoint, device=device, checkpoint_sha256=digest)
    if receiver.network.outer.config != experiment.model.outer:
        raise ValueError("Checkpoint model configuration differs from the experiment")
    with torch.inference_mode():
        observation = model.generate(16, "awgn", snr_db).observation
        result = profile(receiver.network, observation, warmup=warmup, batches=batches)
    return result | {"status": "completed", "kind": "b1_latency", "label": experiment.label,
                     "layout_id": observation.layout_id, "checkpoint_sha256": digest,
                     "channel": "awgn", "snr_db": snr_db, "tf32": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--checkpoint", required=True, help="Checkpoint path or @registry/name")
    parser.add_argument("--artifact-root", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--snr-db", type=float, default=2.)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        experiment, _ = load_experiment(args.experiment)
        root = Path(__file__).resolve().parents[1]
        checkpoint, digest = resolve_artifact(args.checkpoint, args.artifact_root or root)
        output = output_path(args.output, checkpoint.parent, args.experiment)
        device = resolve_device(args.device)
        result = profile_checkpoint(experiment, checkpoint, digest, device, args.snr_db)
        with shards.empty_output(output):
            shards.write_json(output / "manifest.json", result)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
