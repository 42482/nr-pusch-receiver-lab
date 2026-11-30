"""Refactor acceptance suite. Run explicitly from the repository root:

    ./.conda/fm-receiver/bin/python -m unittest tests.golden.golden_suite -v

It needs the local historical weights, runs and dataset cache, so it is not part of
default test discovery. During the refactor neither these assertions nor
reference.json may change; only harness.py may be adapted to new APIs.

G1 observations + B0   G2 B1   G3 B2 and standalone G-ECCT   (fixed 32-frame batches)
G4/G5 four receivers on stored 2026-11-25 test shards vs the historical compare_42 counts
G6 2026-11-16 in-process paired evaluation vs the historical compare_42 counts
G7 CPU training trajectory   G8 dataset shard bytes   G9 native NRX inference
"""

from functools import partial
import json
import unittest

import numpy as np

from tests.golden import harness as h

REFERENCE = json.loads((h.ROOT / "tests/golden/reference.json").read_text())
COUNT_KEYS = ("bit_errors", "total_bits", "block_errors", "total_blocks", "crc_failures")
SEEDS = (42, 43)


def counts_only(value):
    return {k: value[k] for k in COUNT_KEYS}


def historical(path, channel, snr):
    rows = json.loads(path.read_text())
    return {r["receiver"]: r for r in rows if r["channel"] == channel and int(r["snr_db"]) == int(snr)}


class GoldenSuite(unittest.TestCase):
    def require(self, *paths):
        missing = [str(p) for p in paths if not p.exists()]
        if missing:
            self.skipTest("Missing local historical assets: " + ", ".join(missing))

    def require_cuda(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest("CUDA is required for this golden case")

    def weights(self):
        names = [f"{kind}_{seed}" for kind in ("train_outer", "joint", "train_decoder") for seed in SEEDS]
        return [h.ROUND1_RUN / f"jobs/{name}/output/best.pt" for name in names]

    def test_g1_g3_receivers_on_fixed_batches(self):
        import torch
        self.require(*self.weights())
        devices = [d for d in REFERENCE["receivers"] if d == "cpu" or torch.cuda.is_available()]
        for device in devices:
            model = h.link(device, h.GOLDEN_SEED)
            with torch.inference_mode():
                for (channel, snr), batch in zip(h.POINTS, h.golden_batches(model, device)):
                    key = f"{channel}_{snr:g}"
                    expected = REFERENCE["receivers"][device][key]
                    arrays = h.observation_arrays(batch)
                    with self.subTest(case="G1 observations", device=device, point=key):
                        self.assertEqual(h.digest(*arrays.values()), expected["observations"])
                    obs = h.observation(model, arrays, device)
                    runs = {"b0": partial(h.run_b0, model, obs)}
                    for seed in SEEDS:
                        runs[f"b1_{seed}"] = partial(h.run_b1, model, obs, seed, device)
                        runs[f"b2_{seed}"] = partial(h.run_b2, model, obs, seed, device)
                        runs[f"decoder_{seed}"] = partial(h.run_decoder_only, model, obs, seed, device)
                    for name, run in runs.items():
                        with self.subTest(case=name, device=device, point=key):
                            self.assertEqual({k: h.digest(v) for k, v in run().items()}, expected[name])

    def test_g4_g5_stored_test_set_counts(self):
        self.require_cuda()
        self.require(*self.weights(), h.NRX_RUN / "data/test/manifest.json",
                     h.NRX_RUN / "predictions_42/manifest.json")
        for key, expected in REFERENCE["paired_test_set"].items():
            channel, snr = key.split("_")
            counts, input_digest, nrx_bits = h.paired_counts_from_shards("cuda:0", 42, channel, int(snr))
            past = historical(h.NRX_RUN / "compare_42/metrics.json", channel, snr)
            with self.subTest(case="G4 NRX replay bits", point=key):
                self.assertEqual(h.digest(nrx_bits), expected["nrx_first_shard_tb_hat"])
            for name in ("b0", "b1", "b2", "nrx"):
                with self.subTest(case="G5 counts", point=key, receiver=name):
                    self.assertEqual(counts_only(counts[name]), counts_only(past[name]))
                    self.assertEqual(input_digest, past[name]["input_sha256"])

    def test_g6_round1_paired_counts(self):
        self.require_cuda()
        self.require(*self.weights())
        for key in REFERENCE["round1_paired"]:
            channel, snr = key.split("_")
            counts, input_digest = h.round1_paired_counts("cuda:0", 42, channel, int(snr))
            past = historical(h.ROUND1_RUN / "jobs/compare_42/output/metrics.json", channel, snr)
            for name in ("b0", "b1", "b2"):
                with self.subTest(case="G6 counts", point=key, receiver=name):
                    self.assertEqual(counts_only(counts[name]), counts_only(past[name]))
                    self.assertEqual(input_digest, past[name]["input_sha256"])

    def test_g7_cpu_training_trajectory(self):
        self.require(*self.weights())
        for stage, expected in REFERENCE["training"].items():
            parameters, metrics = h.train_steps(stage)
            with self.subTest(case="G7", stage=stage):
                self.assertEqual(parameters, expected["parameters"])
                self.assertEqual(metrics, expected["validation"])

    def test_g8_dataset_shard_bytes(self):
        self.require_cuda()
        for kind in ("overfit", "validation", "train_42", "test"):
            path = h.NRX_RUN / f"data/{kind}/manifest.json"
            self.require(path)
            shard = json.loads(path.read_text())["shards"][0]
            with self.subTest(case="G8", kind=kind):
                self.assertEqual(h.regenerate_first_shard(kind, "cuda:0"),
                                 (shard["observation_sha256"], shard["label_sha256"]))

    def test_g9_native_nrx_inference(self):
        self.require_cuda()
        expected = REFERENCE["nrx_native"]
        self.require(h.ROOT / ".conda/nrx-reference/bin/python", h.NRX_RUN / "train_42/manifest.json")
        llr = h.nrx_native_predict(expected["shard_index"])
        stored = h.stored_nrx_prediction(expected["shard_index"])
        if expected["equals_stored"]:
            np.testing.assert_array_equal(llr, stored)
        else:
            # Reference run showed cross-process floating-point variation; decisions must not move.
            np.testing.assert_array_equal(llr > 0, stored > 0)
            self.assertLessEqual(float(np.max(np.abs(llr - stored))),
                                 max(1e-4, 10 * expected["max_abs_difference_to_stored"]))


if __name__ == "__main__":
    unittest.main()
