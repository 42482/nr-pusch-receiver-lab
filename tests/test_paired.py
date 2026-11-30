"""Paired prefix stopping, historical digests, artifact checks and reporting."""

import csv
from dataclasses import replace
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from fm_receiver.config import load_experiment, load_testset
from fm_receiver.data import shards
from fm_receiver.data.datasets import export_training, make_testset
from fm_receiver.data.schema import ReceiverResult
from fm_receiver.evaluation.paired import ReceiverSpec, evaluate, parse_receiver, resolve_artifact
from fm_receiver.evaluation.report import build_report
from fm_receiver.runtime import prepare_cache

ROOT = Path(__file__).resolve().parents[1]
prepare_cache(ROOT)


class PairedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        cls.directory = cls.root / "data"
        testset, link, _ = load_testset(ROOT / "configs/testsets/round1_paired.toml")
        rule = replace(testset.evaluation, min_frames=17, target_block_errors=3)
        testset = replace(testset, frames_per_point=64, batch_size=8, shard_frames=24, evaluation=rule)
        cls.manifest = make_testset(testset, link, cls.directory, "cpu", ROOT, points=(("awgn", -4),))
        cls.data = list(shards.dataset(cls.directory, with_labels=True))
        cls.ids = np.concatenate([obs["frame_ids"] for _, obs, _ in cls.data])
        cls.y = np.concatenate([obs["y"] for _, obs, _ in cls.data])
        cls.no = np.concatenate([obs["no"] for _, obs, _ in cls.data])
        cls.tb = np.concatenate([truth["tb_bits"] for _, _, truth in cls.data])

    def historical_digest(self, batch_size, frames):
        digest = hashlib.sha256()
        for start in range(0, frames, batch_size):
            part = slice(start, min(start + batch_size, frames))
            digest.update(self.y[part].tobytes())
            digest.update(self.tb[part].astype(np.float32).tobytes())
        return digest.hexdigest()

    def observation_digest(self, frames):
        digest = hashlib.sha256()
        for start in range(0, frames, 16):
            stop = min(start + 16, frames)
            for array in (self.ids, self.y, self.no, self.tb):
                digest.update(array[start:stop].tobytes())
            digest.update(self.manifest["layout_id"].encode())
        return digest.hexdigest()

    def test_adaptive_waits_for_every_receiver_and_hashes_the_prefix(self):
        calls = {"fast": [], "slow": []}

        def receiver(name, first_error):
            def receive(batch):
                self.assertEqual(batch.no.shape, (16, 1, 1))
                self.assertEqual(batch.layout_id, self.manifest["layout_id"])
                calls[name].append(len(batch.frame_ids))
                ids = batch.frame_ids.numpy()
                bits = torch.from_numpy(self.tb[ids])
                hit = (ids >= first_error) & (ids < first_error + 3)
                bits[hit, 0, 0] ^= 1
                return ReceiverResult(bits, torch.ones((len(ids), 1), dtype=torch.bool))
            return receive

        with patch("fm_receiver.evaluation.paired.build_receiver",
                   side_effect=[receiver("fast", 0), receiver("slow", 19)]):
            rows = evaluate(self.directory, ["fast=b0", "slow=b0"], self.root / "adaptive", ROOT,
                            device="cpu", columns={"training_seed": 42})
        self.assertEqual(calls, {"fast": [16, 16], "slow": [16, 16]})
        for row in rows:
            self.assertEqual((row["total_blocks"], row["block_errors"], row["training_seed"]), (32, 3, 42))
            self.assertEqual(row["input_sha256"], self.historical_digest(16, 32))
            self.assertEqual(row["observation_sha256"], self.observation_digest(32))

    def test_fixed_digests_and_incompatible_adaptive_shard_digest(self):
        digests = {}
        for digest, block in (("batch", 16), ("shard", 24)):
            rows = evaluate(self.directory, ["baseline=b0"], self.root / f"fixed-{digest}", ROOT,
                            device="cpu", stop="fixed", digest=digest)
            digests[digest] = rows[0]["input_sha256"]
            self.assertEqual(rows[0]["total_blocks"], 64)
            self.assertEqual(digests[digest], self.historical_digest(block, 64))
            self.assertEqual(rows[0]["observation_sha256"], self.observation_digest(64))
        self.assertNotEqual(*digests.values())
        with self.assertRaisesRegex(ValueError, "shard digest requires fixed"):
            evaluate(self.directory, ["baseline=b0"], self.root / "invalid", ROOT, device="cpu", digest="shard")

    def test_replay_checks_dataset_binding_and_shard_coverage(self):
        output = self.root / "prediction"
        entries = []
        for entry, obs, truth in self.data:
            name = entry["observations"].replace(".obs.npz", ".llr.npz")
            path = output / name
            shards.save_npz(path, frame_ids=obs["frame_ids"], layout_id=obs["layout_id"],
                            llr=(2 * truth["mapper_bits"].astype(np.float32) - 1) * 20)
            entries.append({"observations": entry["observations"], "predictions": name, "sha256": shards.sha256(path)})
        manifest = {"status": "completed", "layout_id": self.manifest["layout_id"],
                    "dataset_sha256": shards.sha256(self.directory / "manifest.json"), "shards": entries}
        spec = [f"replay=nrx:predictions={output}"]
        for overrides, error in (({"dataset_sha256": "wrong"}, "another/incomplete"),
                                 ({"shards": entries[1:]}, "shard coverage")):
            shards.write_json(output / "manifest.json", manifest | overrides)
            with self.assertRaisesRegex(ValueError, error):
                evaluate(self.directory, spec, self.root / "replay", ROOT, device="cpu", stop="fixed")
        shards.write_json(output / "manifest.json", manifest)
        rows = evaluate(self.directory, spec, self.root / "replay", ROOT, device="cpu", stop="fixed")
        self.assertEqual((rows[0]["total_blocks"], rows[0]["bit_errors"], rows[0]["crc_failures"]), (64, 0, 0))

    def test_training_shards_form_one_point_without_channel_or_snr(self):
        experiment, _ = load_experiment(ROOT / "configs/experiments/nrx_matched.toml")
        experiment = replace(experiment, data=replace(experiment.data, shard_frames=32))
        directory = self.root / "overfit"
        manifest = export_training(experiment, "nrx", 42, "overfit", directory, "cpu", ROOT)
        self.assertEqual([entry["frames"] for entry in manifest["shards"]], [32, 32])
        first = manifest["shards"][0]
        del first["channel"], first["snr_db"]
        shards.write_json(directory / "manifest.json", manifest)

        output = self.root / "overfit-counts"
        row, = evaluate(directory, ["baseline=b0"], output, ROOT, device="cpu")
        self.assertEqual((row["channel"], row["snr_db"], row["total_blocks"]), (None, None, 64))
        self.assertEqual(shards.read_json(output / "manifest.json")["points"],
                         [{"channel": None, "snr_db": None, "frames": 64}])
        with self.assertRaisesRegex(ValueError, "Point selection requires a test dataset"):
            evaluate(directory, ["baseline=b0"], output, ROOT, device="cpu", points=(("awgn", 2.),))
        report = self.root / "training-report"
        build_report([output], report)
        self.assertEqual({path.name for path in report.iterdir()}, {"README.md", "metrics_all.csv"})
        self.assertIn("| overfit |  | baseline | 64 |", (report / "README.md").read_text())
        with (report / "metrics_all.csv").open(newline="") as stream:
            csv_row, = csv.DictReader(stream)
        self.assertEqual((csv_row["channel"], csv_row["snr_db"]), ("", ""))
        for key, value in (("snr_db", 4), ("bler", "0"), ("total_blocks", True)):
            with self.subTest(key=key):
                shards.write_json(output / "metrics.json", [row | {key: value}])
                invalid = self.root / f"invalid-report-{key}"
                with self.assertRaises(ValueError):
                    build_report([output], invalid)
                self.assertFalse(invalid.exists())
        shards.write_json(output / "metrics.json", [row])
        curves = self.root / "mixed-test-input"
        evaluate(self.directory, ["baseline=b0"], curves, ROOT, device="cpu", stop="fixed")
        mixed_report = self.root / "mixed-report"
        build_report([output, curves], mixed_report)
        self.assertTrue((mixed_report / "bler_all.png").is_file())
        self.assertIn("| overfit |  | baseline | 64 |", (mixed_report / "README.md").read_text())

    def test_report_accepts_different_receiver_sets_and_rejects_unpaired_input(self):
        first, second = self.root / "first-report-input", self.root / "second-report-input"
        all_rows = []
        for path, names in ((first, ("plain", "control")), (second, ("other",))):
            all_rows.extend(evaluate(self.directory, [f"{name}=b0" for name in names], path, ROOT,
                                     device="cpu", stop="fixed", columns={f"{path.name}-tag": 1}))
        output = self.root / "report"
        output.mkdir()
        build_report([first, second], output)
        with (output / "metrics_all.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([row["receiver"] for row in rows], [row["receiver"] for row in all_rows])
        self.assertTrue(all("bler_wilson95_lower" in row and "bler_wilson95_upper" in row for row in rows))
        for name in ("README.md", "bler_all.png", "bler_all.pdf", "ber_all.png", "ber_all.pdf"):
            self.assertGreater((output / name).stat().st_size, 0)
        rows = shards.read_json(first / "metrics.json")
        for field in ("input_sha256", "observation_sha256"):
            with self.subTest(field=field):
                shards.write_json(first / "metrics.json", [rows[0] | {field: "mismatch"}, rows[1]])
                with self.assertRaisesRegex(ValueError, f"paired inputs.*{field}"):
                    build_report([first], self.root / f"invalid-{field}")
        for row in rows:
            row.pop("observation_sha256")
        shards.write_json(first / "metrics.json", rows)
        build_report([first], self.root / "legacy-report")

    def test_output_cannot_overlap_evaluation_input_directories(self):
        container = self.root / "inputs"
        checkpoint, predictions = container / "weights/model.pt", container / "predictions"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_text("weights")
        shards.write_json(predictions / "manifest.json", {})
        for spec, directory in (("baseline=b0", self.directory), (f"b1=b1:checkpoint={checkpoint}", checkpoint.parent),
                                (f"nrx=nrx:predictions={predictions}", predictions)):
            for output in (directory, directory / "nested", directory.parent):
                with self.subTest(spec=spec, output=output), self.assertRaisesRegex(ValueError, "overlaps input"):
                    evaluate(self.directory, [spec], output, ROOT, device="cpu", stop="fixed")
        for output in (predictions, predictions / "nested", predictions.parent):
            with self.assertRaisesRegex(ValueError, "overlaps input"):
                build_report([checkpoint.parent, predictions], output)


class ReceiverSpecTests(unittest.TestCase):
    def test_receiver_specs_and_registry_digests(self):
        self.assertEqual(parse_receiver("baseline=b0"), ReceiverSpec("baseline", "b0"))
        self.assertEqual(parse_receiver("learned=b1:checkpoint=@round1/train_outer_42"),
                         ReceiverSpec("learned", "b1", "@round1/train_outer_42"))
        self.assertEqual(parse_receiver("replay=nrx:predictions=folder/nrx"), ReceiverSpec("replay", "nrx", "folder/nrx"))
        for invalid in ("b0", "x=unknown", "x=b2", "x=b0:checkpoint=a", "x=nrx:checkpoint=a",
                        "x=b1:checkpoint=a,other=b", "x=b2:checkpoint="):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                parse_receiver(invalid)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            registry = root / "configs/artifacts/checks.toml"
            registry.parent.mkdir(parents=True)
            file = root / "model.pt"
            file.write_bytes(b"model")
            digest = shards.sha256(file)
            registry.write_text(f'[model]\npath = "model.pt"\nsha256 = "{digest}"\n')
            self.assertEqual(resolve_artifact("@checks/model", root), (file, digest))
            file.write_bytes(b"different")
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                resolve_artifact("@checks/model", root)
