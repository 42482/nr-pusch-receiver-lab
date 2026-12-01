"""Per-frame evaluation output, legacy aggregates and partial restart."""

from contextlib import redirect_stdout
from dataclasses import replace
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from fm_receiver.config import load_testset
from fm_receiver.data import shards
from fm_receiver.data.datasets import make_testset
from fm_receiver.data.schema import ReceiverResult
from fm_receiver.evaluation.paired import evaluate, read_per_frame

ROOT = Path(__file__).resolve().parents[1]
POINTS = (("awgn", -4), ("tdl-a", 4))


class PairedPerFrameTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory(dir=ROOT / ".cache/tmp")
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        cls.dataset = cls.root / "dataset"
        testset, config, _ = load_testset(ROOT / "configs/testsets/round1_paired.toml")
        testset = replace(testset, frames_per_point=20, batch_size=8, shard_frames=8)
        with redirect_stdout(io.StringIO()):
            make_testset(testset, config, cls.dataset, "cpu", ROOT, points=POINTS)
        cls.frame_ids = {}
        cls.labels = {}
        for entry, obs, truth in shards.dataset(cls.dataset, with_labels=True):
            cls.frame_ids.setdefault((entry["channel"], entry["snr_db"]), []).extend(obs["frame_ids"])
            cls.labels.update(zip(obs["frame_ids"], truth["tb_bits"]))

    def evaluate(self, name, *, fail=False, **kwargs):
        visited = []

        def build(kind, *args, **options):
            index = len(visited)
            calls = []
            visited.append(calls)

            def receive(batch):
                ids = batch.frame_ids.numpy()
                calls.extend(ids)
                if fail and ids[0] == self.frame_ids[POINTS[1]][0]:
                    raise RuntimeError("interrupted")
                bits = np.stack([self.labels[frame_id] for frame_id in ids])
                bits[ids % 3 == index, 0, :index + 1] ^= 1
                crc = (ids % 5 != index)[:, None]
                return ReceiverResult(torch.from_numpy(bits), torch.from_numpy(crc))

            return receive

        with patch("fm_receiver.evaluation.paired.build_receiver", side_effect=build), redirect_stdout(io.StringIO()):
            rows = evaluate(self.dataset, ["first=b0", "second=b0"], self.root / name, ROOT,
                            device="cpu", stop="fixed", **kwargs)
        return rows, visited

    def test_per_frame_arrays_and_legacy_output(self):
        plain, _ = self.evaluate("plain")
        off, _ = self.evaluate("off", per_frame=False)
        enabled, _ = self.evaluate("on", per_frame=True)
        self.assertEqual(plain, off)
        self.assertEqual(plain, enabled)
        for filename in ("manifest.json", "metrics.csv", "metrics.json"):
            self.assertEqual((self.root / "plain" / filename).read_bytes(), (self.root / "off" / filename).read_bytes())
        for filename in ("metrics.csv", "metrics.json"):
            self.assertEqual((self.root / "plain" / filename).read_bytes(), (self.root / "on" / filename).read_bytes())
        self.assertEqual({p.name for p in (self.root / "off").iterdir()},
                         {"manifest.json", "metrics.csv", "metrics.json"})
        off_manifest = shards.read_json(self.root / "off/manifest.json")
        self.assertNotIn("per_frame", off_manifest["identity"])
        self.assertNotIn("per_frame", off_manifest)
        directory = self.root / "on"
        manifest = shards.read_json(directory / "manifest.json")
        self.assertEqual(len(manifest["per_frame"]), len(POINTS))
        for entry, point in zip(manifest["per_frame"], POINTS, strict=True):
            self.assertEqual((entry["channel"], entry["snr_db"]), point)
            self.assertEqual(entry["frames"], 20)
            self.assertEqual(entry["sha256"], shards.sha256(directory / entry["path"]))
            rows = [r for r in enabled if (r["channel"], r["snr_db"]) == point]
            arrays = read_per_frame(directory, entry, rows, manifest["tb_size"])
            ids = arrays["frame_ids"]
            self.assertEqual(ids.dtype, np.int64)
            np.testing.assert_array_equal(ids, self.frame_ids[point])
            for index, row in enumerate(rows):
                name = row["receiver"]
                np.testing.assert_array_equal(arrays[f"{name}/tb_error"], ids % 3 == index)
                np.testing.assert_array_equal(arrays[f"{name}/crc_ok"], ids % 5 != index)
                np.testing.assert_array_equal(arrays[f"{name}/bit_errors"], (ids % 3 == index) * (index + 1))
                self.assertEqual(arrays[f"{name}/tb_error"].dtype, np.bool_)
                self.assertEqual(arrays[f"{name}/crc_ok"].dtype, np.bool_)
                self.assertEqual(arrays[f"{name}/bit_errors"].dtype, np.int32)

    def test_resume_continues_and_rejects_changed_or_missing_completed_files(self):
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.evaluate("restart", per_frame=True, fail=True)
        directory = self.root / "restart"
        manifest = shards.read_json(directory / "manifest.json")
        self.assertEqual(manifest["status"], "failed")
        first, = manifest["per_frame"]
        path = directory / first["path"]
        saved = path.read_bytes()
        path.write_bytes(saved + b"changed")
        with self.assertRaisesRegex(ValueError, "Invalid file or digest"):
            self.evaluate("restart", per_frame=True, resume=True)
        path.unlink()
        with self.assertRaises(FileNotFoundError):
            self.evaluate("restart", per_frame=True, resume=True)
        path.write_bytes(saved)

        rows, visited = self.evaluate("restart", per_frame=True, resume=True)
        self.assertEqual(visited, [self.frame_ids[POINTS[1]]] * 2)
        self.assertEqual(path.read_bytes(), saved)
        self.assertEqual(shards.read_json(directory / "manifest.json")["status"], "completed")
        fresh, _ = self.evaluate("fresh", per_frame=True)
        self.assertEqual(rows, fresh)
        _, visited = self.evaluate("restart", per_frame=True, resume=True)
        self.assertEqual(visited, [[], []])
        path.unlink()
        with self.assertRaises(FileNotFoundError):
            self.evaluate("restart", per_frame=True, resume=True)
        with self.assertRaisesRegex(ValueError, "identical inputs"):
            self.evaluate("restart", resume=True)

    def test_adaptive_index_counts_the_evaluated_prefix(self):
        directory = self.root / "adaptive-prefix"
        with redirect_stdout(io.StringIO()):
            rows = evaluate(self.dataset, ["b0=b0"], directory, ROOT, device="cpu", points=POINTS[:1],
                            stop="adaptive", min_frames=1, target_block_errors=1, digest="batch", per_frame=True)
        manifest = shards.read_json(directory / "manifest.json")
        entry, = manifest["per_frame"]
        self.assertEqual(manifest["points"][0]["frames"], 20)
        self.assertEqual(entry["frames"], rows[0]["total_blocks"])
        self.assertEqual(entry["frames"], 16)
        arrays = read_per_frame(directory, entry, rows, manifest["tb_size"])
        np.testing.assert_array_equal(arrays["frame_ids"], self.frame_ids[POINTS[0]][:16])
