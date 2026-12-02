"""CPU acceptance tests for v2 receiver evaluation and frame-level statistics."""

from contextlib import redirect_stdout
from dataclasses import replace
import io
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from fm_receiver.builders import build_pusch
from fm_receiver.config import LinkConfig, load_testset
from fm_receiver.data import shards
from fm_receiver.data.datasets import make_testset
from fm_receiver.data.schema import ReceiverResult
from fm_receiver.evaluation import compare, link_checks, oracle, paired, report
from fm_receiver.evaluation.metrics import ErrorCounts, cluster95
from fm_receiver.receivers.registry import build_receiver
from fm_receiver.runtime import seed_all

from .test_mu_link import ROOT, link_v2


SPECS = ("b0=b0", "kbest=kbest", "ep=ep")
# Three-frame conformance fixtures, not a performance estimate. Only the deterministic AWGN-MU
# point must decode at 32 dB: with one DMRS symbol per slot, Double-TDL's 400 Hz Doppler leaves an
# error floor for LS/LMMSE, so no Double-TDL frame is required to decode.


class MuStatisticsTests(unittest.TestCase):
    def test_correlated_frame_intervals_and_crc_truth(self):
        truth = torch.zeros((200, 2, 16), dtype=torch.uint8)
        decoded = truth.clone()
        decoded[:40, :, 0] = 1
        crc = torch.ones((200, 2), dtype=torch.bool)
        crc[-1, 1] = False
        counts = ErrorCounts()
        for part in (slice(0, 12), slice(12, None)):
            counts.update(truth[part], ReceiverResult(decoded[part], crc[part]))
        self.assertEqual((counts.frames, counts.total_blocks, counts.total_bits), (200, 400, 6400))
        self.assertEqual((counts.block_errors, counts.bit_errors, counts.crc_failures), (80, 80, 1))
        self.assertEqual([ue.block_errors for ue in counts.per_ue], [40, 40])
        self.assertEqual([ue.crc_failures for ue in counts.per_ue], [0, 1])
        self.assertEqual(counts.frame_block_error_histogram, [160, 0, 40])

        def interval_width(histogram):
            bounds = cluster95(histogram)
            return bounds["bler_cluster95_upper"] - bounds["bler_cluster95_lower"]

        self.assertGreater(interval_width(counts.frame_block_error_histogram), interval_width([320, 80]))
        point = ("awgn", 2.)
        errors = (truth != decoded).any(dim=-1).numpy()
        # Both receivers see the same errors in this example. A shared draw keeps
        # the two receivers and the two correlated UE curves equal in every replicate.
        sampled = compare.bootstrap_counts(
            {42: {point: np.arange(len(errors), dtype=np.int64)}},
            {42: {point: np.stack([errors, errors])}}, 1000, seed=9)[42][point]
        np.testing.assert_array_equal(sampled, np.broadcast_to(sampled[:, :1, :1], (1000, 2, 2)))

    @torch.inference_mode()
    def test_reference_receiver_layout_guards(self):
        seed_all(42, "cpu")
        legacy = build_pusch(LinkConfig(), "cpu")
        for kind in ("kbest", "ep"):
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, "requires layout_version=2"):
                build_receiver(kind, legacy)
        with self.assertRaisesRegex(ValueError, "K-best requires"):
            build_receiver("kbest", build_pusch(link_v2(2, 1), "cpu"))


class MuEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = TemporaryDirectory(dir=ROOT / ".cache/tmp")
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        testset, _, _ = load_testset(ROOT / "configs/testsets/nrx_matched_test.toml")
        cls.testset = replace(testset, channels=("awgn", "double-tdl"), snr_db=(-10., 32.),
                              frames_per_point=3, shard_frames=2, batch_size=2)
        cls.data, cls.runs = {}, {}
        with redirect_stdout(io.StringIO()):
            for users in (1, 2):
                cls.data[users] = cls.root / f"data-{users}"
                cls.runs[users] = cls.root / f"eval-{users}"
                make_testset(cls.testset, link_v2(users, 4), cls.data[users], "cpu", ROOT)
                paired.evaluate(cls.data[users], SPECS, cls.runs[users], ROOT, device="cpu", per_frame=True)

    def test_paired_evaluation_oracle_and_report(self):
        with redirect_stdout(io.StringIO()):
            for users in (1, 2):
                with self.subTest(users=users):
                    run, data = self.runs[users], self.data[users]
                    manifest = shards.read_json(run / "manifest.json")
                    dataset = shards.read_manifest(data)
                    rows = shards.read_json(run / "metrics.json")
                    self.assertEqual(manifest["layout_id"], dataset["layout_id"])
                    self.assertEqual(manifest["ue_table"], dataset["ue_table"])
                    self.assertEqual(manifest["identity"]["ue_table"], dataset["ue_table"])
                    self.assertEqual(len(rows), 4 * len(SPECS) * (1 + users))
                    for entry in manifest["per_frame"]:
                        point_rows = [row for row in rows
                                      if (row["channel"], row["snr_db"]) == (entry["channel"], entry["snr_db"])]
                        arrays = paired.read_per_frame(run, entry, point_rows, 848)
                        size = self.testset.frames_per_point
                        self.assertEqual(arrays["frame_ids"].shape, (size,))
                        for name in ("b0", "kbest", "ep"):
                            overall, *by_ue = [row for row in point_rows if row["receiver"] == name]
                            self.assertEqual((overall["frames"], overall["total_blocks"]), (size, size * users))
                            self.assertEqual([row["ue"] for row in by_ue], list(range(users)))
                            self.assertEqual([row["total_blocks"] for row in by_ue], [size] * users)
                            for field in ("tb_error", "crc_ok", "bit_errors"):
                                self.assertEqual(arrays[f"{name}/{field}"].shape, (size, users))
                            if entry["snr_db"] == 32 and entry["channel"] == "awgn" and name == "b0":
                                np.testing.assert_array_equal(arrays["b0/tb_error"], False)
                                np.testing.assert_array_equal(arrays["b0/crc_ok"], True)
                    result = oracle.check_dataset(data, self.root / f"oracle-{users}", oracle=True)
                    self.assertEqual(result["total_blocks"], dataset["frames"] * users)
                    self.assertEqual([row["total_blocks"] for row in result["per_ue"]], [dataset["frames"]] * users)
                    self.assertEqual((result["block_errors"], result["crc_failures"]), (0, 0))

                    plain = self.root / f"plain-{users}"
                    with patch.object(paired, "_evaluate_point") as score:
                        resumed = paired.evaluate(data, SPECS, run, ROOT, device="cpu", per_frame=True, resume=True)
                        score.assert_not_called()
                    self.assertEqual(resumed, rows)
                    paired.evaluate(data, SPECS, plain, ROOT, device="cpu")
                    self.assertEqual((run / "metrics.json").read_bytes(), (plain / "metrics.json").read_bytes())
                    destination = self.root / f"report-{users}"
                    report.build_report([run, plain], destination)
                    readme = (destination / "README.md").read_text()
                    self.assertIn("intervals resample complete frames", readme)
                    self.assertIn("UE 0 (port 0, RNTI 1)", readme)
                    self.assertIn("tdl-b" if users == 1 else "double-tdl", readme)
                    self.assertTrue((destination / "bler_all.png").is_file())
                    self.assertTrue((destination / "ber_all.pdf").is_file())

    def test_rejects_joint_label_permutation_with_updated_checksum(self):
        data = self.root / "swapped-labels"
        copytree(self.data[2], data)
        manifest = shards.read_manifest(data)
        entry = manifest["shards"][0]
        path = data / entry["labels"]
        labels = shards.load_npz(path)
        for field in ("tb_bits", "mapper_bits"):
            labels[field] = labels[field][:, ::-1]
        shards.save_npz(path, **labels)
        entry["label_sha256"] = shards.sha256(path)
        shards.write_json(data / "manifest.json", manifest)
        with self.assertRaisesRegex(ValueError, "configured UE order"):
            paired.evaluate(data, SPECS, self.root / "reject-labels", ROOT, device="cpu")
        with self.assertRaisesRegex(ValueError, "Oracle failed"):
            oracle.check_dataset(data, self.root / "reject-oracle", oracle=True)

    def test_compare_rejects_unpaired_artifacts_before_bootstrap(self):
        original = self.runs[2]
        for change, message in (("frame_ids", "frame IDs"), ("observation_sha256", "digests"),
                                ("dataset_sha256", "dataset"), ("ue_table", "ordered UE layout")):
            with self.subTest(change=change):
                modified = self.root / f"changed-{change}"
                copytree(original, modified)
                manifest = shards.read_json(modified / "manifest.json")
                rows = shards.read_json(modified / "metrics.json")
                entry = manifest["per_frame"][0]
                point = entry["channel"], entry["snr_db"]
                if change in ("frame_ids", "ue_table"):
                    entries = (entry,) if change == "frame_ids" else manifest["per_frame"]
                    for frame_entry in entries:
                        path = modified / frame_entry["path"]
                        arrays = shards.load_npz(path)
                        if change == "frame_ids":
                            arrays["frame_ids"] = arrays["frame_ids"][::-1]
                        else:
                            for key in arrays.keys() - {"frame_ids"}:
                                arrays[key] = arrays[key][:, ::-1]
                        shards.save_npz(path, **arrays)
                        frame_entry["sha256"] = shards.sha256(path)
                if change == "observation_sha256":
                    entry[change] = "f" * 64
                    for row in rows:
                        if (row["channel"], row["snr_db"]) == point:
                            row[change] = entry[change]
                elif change == "dataset_sha256":
                    manifest[change] = manifest["identity"][change] = "e" * 64
                elif change == "ue_table":
                    manifest[change] = manifest["identity"][change] = manifest[change][::-1]
                    manifest["layout_id"] = manifest["identity"]["layout_id"] = "f" * 16
                    for start in range(0, len(rows), 3):
                        rows[start + 1], rows[start + 2] = rows[start + 2], rows[start + 1]
                        rows[start + 1]["ue"], rows[start + 2]["ue"] = 0, 1
                shards.write_json(modified / "manifest.json", manifest)
                shards.write_json(modified / "metrics.json", rows)
                with patch.object(compare, "bootstrap_counts") as bootstrap:
                    with self.assertRaisesRegex(ValueError, message):
                        compare.compare_evaluations({42: original, 43: modified})
                    bootstrap.assert_not_called()

    def test_x10_censoring_and_adaptive_stop_per_receiver_and_ue(self):
        data = self.root / "synthetic-data"
        testset = replace(self.testset, channels=("awgn",), frames_per_point=36)
        with redirect_stdout(io.StringIO()):
            make_testset(testset, link_v2(2, 4), data, "cpu", ROOT)
        labels = {}
        for _, obs, truth in shards.dataset(data, with_labels=True):
            labels.update(zip(obs["frame_ids"], truth["tb_bits"], strict=True))

        def receive(mode):
            def run(batch):
                ids = batch.frame_ids.numpy()
                decoded = np.stack([labels[frame] for frame in ids])
                if mode == "curve":
                    decoded[ids < 40, 1, 0] ^= 1
                else:
                    decoded[:, 0, 0] ^= 1
                    if mode == "early":
                        decoded[:, 1, 0] ^= 1
                    if mode == "delayed":
                        decoded[ids >= 16, 1, 0] ^= 1
                return ReceiverResult(torch.from_numpy(decoded), torch.ones((len(ids), 2), dtype=torch.bool))
            return run

        specs = ("a=b0", "b=b0")
        output = self.root / "censored"
        with patch.object(paired, "build_receiver", return_value=receive("curve")), redirect_stdout(io.StringIO()):
            paired.evaluate(data, specs, output, ROOT, device="cpu", per_frame=True)
        xs, deltas = compare.compare_evaluations({42: output, 43: output}, {"a_minus_b": [("a", "b")]},
                                                 replicates=300, seed=47)
        self.assertEqual({(row["ue"], row["kind"]) for row in xs}, {(None, "exact"), (0, "le"), (1, "gt")})
        self.assertEqual(len(deltas), 6)
        for row in deltas:
            if row["ue"] is None:
                self.assertEqual(row["delta"], 0.)
            else:
                self.assertTrue(row["censored"])
                self.assertIsNone(row["delta"])
        for mode, expected in (("delayed", 32), ("never", 36)):
            with self.subTest(mode=mode), redirect_stdout(io.StringIO()):
                with patch.object(paired, "build_receiver", side_effect=[receive("early"), receive(mode)]):
                    output = self.root / mode
                    rows = paired.evaluate(data, specs, output, ROOT, device="cpu", per_frame=True,
                                           points=(("awgn", -10.),), stop="adaptive", digest="batch",
                                           min_frames=1, target_block_errors=1)
                self.assertEqual({row["frames"] for row in rows}, {expected})
                manifest = shards.read_json(output / "manifest.json")
                self.assertEqual(manifest["per_frame"][0]["frames"], expected)
                self.assertTrue(manifest["diagnostic"])
                missed = next(row for row in rows if row["receiver"] == "b" and row["ue"] == 1)
                self.assertEqual(missed["block_errors"], 16 if mode == "delayed" else 0)
                self.assertEqual(missed["crc_failures"], 0)

    @torch.inference_mode()
    def test_v2_link_check_sweeps_and_per_ue_loopback(self):
        config = link_v2(2, 4)
        config = replace(config, link_check=replace(config.link_check, batch_size=3, passthrough_tbs=3,
                                                   snr_db=(-10., 32.), min_tbs=3, max_tbs=3))
        output = self.root / "link"
        output.mkdir()
        result = link_checks.evaluate(config, "cpu", SimpleNamespace(path=output, log=lambda _: None))
        self.assertEqual(len(result["rows"]), (1 + 3 * 2) * 3)
        self.assertEqual({row["scenario"] for row in result["rows"]},
                         {"passthrough", "awgn", "tdl-a", "double-tdl"})
        loopback = result["checks"]["ofdm_loopback"]
        self.assertTrue(loopback["passed"])
        self.assertEqual([row["rnti"] for row in loopback["per_ue"]], [1, 2])
        self.assertEqual([row["crc_failures"] for row in loopback["per_ue"]], [0, 0])
