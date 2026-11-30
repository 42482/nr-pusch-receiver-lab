"""Generate golden references with the CURRENT code; run once at v0.2.0.

    ./.conda/fm-receiver/bin/python -m tests.golden.make_reference

Writes tests/golden/reference.json (digests and counts, tracked by Git) and the raw
arrays to results/refactor/golden/<version>/ for diagnosing a later mismatch.
Every reference is computed twice and must agree, so non-deterministic quantities
cannot become references.
"""

from datetime import datetime, timezone
import json
import subprocess
import time

import numpy as np

from tests.golden import harness as h

DEVICES = ("cuda:0", "cpu")
SEEDS = (42, 43)
SHARD_POINTS = (("awgn", 4), ("tdl-a", 12))
ROUND1_POINTS = (("awgn", 4), ("tdl-a", 6))
STAGES = ("outer", "decoder", "joint")
DATASET_KINDS = ("overfit", "validation", "train_42", "test")


def receiver_outputs(device):
    import torch
    model = h.link(device, h.GOLDEN_SEED)
    out = {}
    with torch.inference_mode():
        for (channel, snr), batch in zip(h.POINTS, h.golden_batches(model, device)):
            key = f"{channel}_{snr:g}"
            arrays = h.observation_arrays(batch)
            obs = h.observation(model, arrays, device)
            entry = {"observations": h.digest(*arrays.values()), "arrays": {"obs": arrays}}
            runs = {"b0": h.run_b0(model, obs)}
            for seed in SEEDS:
                runs[f"b1_{seed}"] = h.run_b1(model, obs, seed, device)
                runs[f"b2_{seed}"] = h.run_b2(model, obs, seed, device)
                runs[f"decoder_{seed}"] = h.run_decoder_only(model, obs, seed, device)
            for name, values in runs.items():
                entry[name] = {k: h.digest(v) for k, v in values.items()}
                entry["arrays"][name] = values
            out[key] = entry
    return out


def strip_arrays(value):
    return {k: {n: v for n, v in e.items() if n != "arrays"} for k, e in value.items()}


def main():
    started = time.time()
    commit = subprocess.check_output(["git", "-C", str(h.ROOT), "rev-parse", "HEAD"], text=True).strip()
    from fm_receiver import __version__
    archive = h.ROOT / "results/refactor/golden" / __version__
    archive.mkdir(parents=True, exist_ok=True)
    reference = {"generated_utc": datetime.now(timezone.utc).isoformat(), "code_version": __version__,
                 "git_commit": commit, "receivers": {}, "paired_test_set": {}, "round1_paired": {},
                 "training": {}, "nrx_native": {}}

    for device in DEVICES:
        first, second = receiver_outputs(device), receiver_outputs(device)
        if strip_arrays(first) != strip_arrays(second):
            raise AssertionError(f"Receiver outputs are not repeatable on {device}")
        reference["receivers"][device] = strip_arrays(first)
        for key, entry in first.items():
            flat = {f"{name}.{field}": array for name, values in entry["arrays"].items()
                    for field, array in values.items()}
            np.savez_compressed(archive / f"receivers_{device.replace(':', '')}_{key}.npz", **flat)
        print(f"receivers on {device}: done ({time.time() - started:.0f} s)", flush=True)

    for channel, snr in SHARD_POINTS:
        counts, input_digest, nrx_bits = h.paired_counts_from_shards("cuda:0", 42, channel, snr)
        reference["paired_test_set"][f"{channel}_{snr}"] = {
            "counts": counts, "input_sha256": input_digest, "nrx_first_shard_tb_hat": h.digest(nrx_bits)}
        print(f"11-25 shards {channel} {snr} dB: done ({time.time() - started:.0f} s)", flush=True)

    for channel, snr in ROUND1_POINTS:
        counts, input_digest = h.round1_paired_counts("cuda:0", 42, channel, snr)
        reference["round1_paired"][f"{channel}_{snr}"] = {"counts": counts, "input_sha256": input_digest}
        print(f"11-16 paired {channel} {snr} dB: done ({time.time() - started:.0f} s)", flush=True)

    for stage in STAGES:
        first, second = h.train_steps(stage), h.train_steps(stage)
        if first != second:
            raise AssertionError(f"CPU training is not repeatable for stage {stage}")
        reference["training"][stage] = {"parameters": first[0], "validation": first[1]}
        print(f"training {stage}: done ({time.time() - started:.0f} s)", flush=True)

    shard = h.nrx_shard_indices("awgn", 4)[0]
    first, second = h.nrx_native_predict(shard), h.nrx_native_predict(shard)
    stored = h.stored_nrx_prediction(shard)
    reference["nrx_native"] = {
        "shard_index": shard, "repeatable": bool(np.array_equal(first, second)),
        "equals_stored": bool(np.array_equal(first, stored)),
        "max_abs_difference_to_stored": float(np.max(np.abs(first - stored))),
        "same_hard_decisions_as_stored": bool(np.array_equal(first > 0, stored > 0)),
        "digest": h.digest(first)}
    np.savez_compressed(archive / "nrx_native.npz", first=first, second=second, stored=stored)
    print(f"native NRX: {reference['nrx_native']} ({time.time() - started:.0f} s)", flush=True)

    reference["elapsed_seconds"] = time.time() - started
    path = h.ROOT / "tests/golden/reference.json"
    path.write_text(json.dumps(reference, indent=2, sort_keys=True) + "\n")
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
