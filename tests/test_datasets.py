"""The shard format and deterministic coordinates of dataset exports."""

from dataclasses import replace
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from fm_receiver.config import load_experiment, load_testset
from fm_receiver.data import datasets, shards
from fm_receiver.e2e_model import E2EModel
from fm_receiver.runtime import prepare_cache, seed_all

ROOT = Path(__file__).resolve().parents[1]
prepare_cache(ROOT)


class ShardTests(unittest.TestCase):
    def test_dimensions_and_alignment_come_from_layout(self):
        layout = {"num_ofdm_symbols": 3, "fft_size": 6, "tb_size": 7, "num_coded_bits": 12}
        ids = np.arange(2, dtype=np.int64)
        obs = {"frame_ids": ids, "layout_id": np.asarray("test"),
               "y": np.ones((2, 1, 1, 3, 6), np.complex64), "no": np.ones(2, np.float32)}
        truth = {"frame_ids": ids, "tb_bits": np.zeros((2, 1, 7), np.uint8),
                 "mapper_bits": np.zeros((2, 1, 12), np.uint8)}
        predicted = {"frame_ids": ids, "layout_id": obs["layout_id"],
                     "llr": np.ones((2, 1, 12), np.float32)}
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            obs_path, label_path, pred_path = (directory / name for name in ("obs.npz", "labels.npz", "pred.npz"))
            shards.save_npz(obs_path, **obs)
            shards.save_npz(label_path, **truth)
            shards.save_npz(pred_path, **predicted)
            shards.observations(obs_path, layout, "test")
            shards.labels(label_path, ids, layout)
            shards.predictions(pred_path, ids, layout, "test")
            with self.assertRaisesRegex(ValueError, "Expected complex64"):
                shards.observations(obs_path, {**layout, "fft_size": 5}, "test")
            with self.assertRaisesRegex(ValueError, "different frame IDs"):
                shards.labels(label_path, ids[::-1], layout)
            with self.assertRaisesRegex(ValueError, "match observations"):
                shards.predictions(pred_path, ids[::-1], layout, "test")
            entry = {"observations": obs_path.name, "labels": label_path.name, "frames": 2,
                     "observation_sha256": shards.sha256(obs_path), "label_sha256": shards.sha256(label_path)}
            shards.write_json(directory / "manifest.json", {"layout_id": "test", "layout": layout, "frames": 2,
                              "schema_version": 1, "status": "completed", "shards": [entry]})
            reader = shards.Reader(directory)
            fetched_obs, fetched_truth = reader.fetch(1, 1)
            np.testing.assert_array_equal(fetched_obs["frame_ids"], [1])
            self.assertEqual(fetched_truth["tb_bits"].shape, (1, 1, 7))
            with self.assertRaisesRegex(ValueError, "boundary"):
                reader.fetch(1, 2)
            label_path.unlink()
            self.assertIsNone(next(shards.dataset(directory))[2])
            with self.assertRaises(FileNotFoundError):
                list(shards.dataset(directory, with_labels=True))
            shards.save_npz(obs_path, **obs, tb_bits=truth["tb_bits"])
            with self.assertRaisesRegex(ValueError, "digest"):
                list(shards.dataset(directory))
            with self.assertRaisesRegex(ValueError, "only frame IDs"):
                shards.observations(obs_path, layout, "test")

    def test_shards_import_loads_neither_framework(self):
        code = ("import sys; sys.path.insert(0, sys.argv[1]); import fm_receiver.data.shards; "
                "assert not any(k.split('.')[0] in ('torch', 'tensorflow') for k in sys.modules)")
        subprocess.run([sys.executable, "-I", "-B", "-c", code, str(ROOT / "src")], check=True)

    def test_unexpected_npz_fields_are_rejected_before_loading_arrays(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "shard.npz"
            for reader, required, message in (
                    (lambda: shards.observations(path, {}), {"frame_ids", "layout_id", "y", "no"}, "only frame IDs"),
                    (lambda: shards.labels(path, None, {}), {"frame_ids", "tb_bits", "mapper_bits"}, "label fields"),
                    (lambda: shards.predictions(path, None, {}, "layout"), {"frame_ids", "layout_id", "llr"},
                     "prediction fields")):
                with self.subTest(message=message):
                    # Accessing any array would fail with allow_pickle=False.
                    shards.save_npz(path, **dict.fromkeys(required | {"unexpected"}, np.array([{}], dtype=object)))
                    with self.assertRaisesRegex(ValueError, message):
                        reader()


class DatasetTests(unittest.TestCase):
    def test_strict_testset_config(self):
        path = ROOT / "configs/testsets/nrx_matched_test.toml"
        source = path.read_text().replace("../system/", str(ROOT / "configs/system") + "/")
        with tempfile.TemporaryDirectory() as temporary:
            config = Path(temporary) / "testset.toml"
            for text, error in (("typo = 1\n" + source, "Unknown TestsetConfig"),
                                (source.replace("seed_base = 91000000", "seed_base = true"), "type int"),
                                (source, "relative path")):
                config.write_text(text)
                with self.assertRaisesRegex(ValueError, error):
                    load_testset(config)

    def test_testset_coordinates_subset_and_restart(self):
        testset, link, _ = load_testset(ROOT / "configs/testsets/nrx_matched_test.toml")
        testset = replace(testset, snr_db=(-4., 4.), frames_per_point=18, shard_frames=16)
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            full, subset = directory / "full", directory / "subset"
            manifest = datasets.make_testset(testset, link, full, "cpu", ROOT)
            self.assertEqual([(p["seed"], p["first_frame_id"]) for p in manifest["points"]],
                             [(91000000, 0), (91000001, 18), (91010000, 36), (91010001, 54)])
            point = datasets.parse_points("tdl-a:4")
            write = datasets._write_shard

            def fail_after_first(*args):
                if args[2]["observations"] == "000007.obs.npz":
                    raise RuntimeError("interrupted")
                return write(*args)

            with patch.object(datasets, "_write_shard", side_effect=fail_after_first):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    datasets.make_testset(testset, link, subset, "cpu", ROOT, points=point)
            partial = shards.read_json(subset / "manifest.json")
            self.assertEqual(partial["exported_frames"], 16)
            resumed = datasets.make_testset(testset, link, subset, "cpu", ROOT, points=point)
            self.assertEqual(resumed["shards"], manifest["shards"][-2:])
            self.assertEqual(resumed["layout_sha256"], manifest["layout_sha256"])
            selected = list(shards.dataset(subset, with_labels=True))
            ids = np.concatenate([obs["frame_ids"] for _, obs, _ in selected])
            np.testing.assert_array_equal(ids, np.arange(54, 72))
            for entry, _, _ in selected:
                for key in ("observations", "labels"):
                    self.assertEqual((subset / entry[key]).read_bytes(), (full / entry[key]).read_bytes())
            seed_all(91010001, "cpu", link.runtime.cpu_threads)
            model = E2EModel(link, "cpu", 91010001)
            model.payload_rng.manual_seed(91010002)
            direct = model.generate(16, *point[0])
            np.testing.assert_array_equal(selected[0][1]["y"], direct.observation.y.numpy())
            sealed = (subset / "manifest.json").read_bytes()
            datasets.make_testset(testset, link, subset, "cpu", ROOT, points=point)
            self.assertEqual((subset / "manifest.json").read_bytes(), sealed)
            with self.assertRaisesRegex(ValueError, "restart identity"):
                datasets.make_testset(testset, link, subset, "cpu", ROOT)
            with (subset / selected[0][0]["labels"]).open("ab") as stream:
                stream.write(b"corrupted")
            with self.assertRaisesRegex(ValueError, "digest"):
                datasets.make_testset(testset, link, subset, "cpu", ROOT, points=point)

    def test_training_exports_include_final_partial_validation_batch(self):
        experiment, _ = load_experiment(ROOT / "configs/experiments/b1.toml")
        training = experiment.training
        stage = replace(training.stages["outer"], steps=2, batch_size=4, validation_frames=5)
        experiment = replace(experiment, training=replace(training, stages={"outer": stage}))
        with tempfile.TemporaryDirectory() as temporary:
            for kind, frames in (("overfit", 64), ("train", 8), ("validation", 5)):
                with self.subTest(kind=kind):
                    output = Path(temporary) / kind
                    datasets.export_training(experiment, "outer", 42, kind, output, "cpu", ROOT,
                                             shard_frames=4)
                    ids = np.concatenate([obs["frame_ids"] for _, obs, _ in shards.dataset(output, with_labels=True)])
                    np.testing.assert_array_equal(ids, np.arange(frames))

    def test_nrx_training_first_batch_matches_b1_outer(self):
        experiments = ROOT / "configs/experiments"
        nrx, _ = load_experiment(experiments / "nrx_matched.toml")
        b1, _ = load_experiment(experiments / "b1.toml")
        self.assertEqual(nrx.training.stages["nrx"].data, b1.training.stages["outer"].data)

        def first_batch(experiment, name, output):
            training = experiment.training
            stage = replace(training.stages[name], steps=1)
            experiment = replace(experiment, training=replace(training, stages={name: stage}))
            manifest = datasets.export_training(experiment, name, 42, "train", output, "cpu", ROOT)
            entry, = manifest["shards"]
            self.assertEqual(entry["frames"], stage.batch_size)
            return [(output / entry[key]).read_bytes() for key in ("observations", "labels")]

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            self.assertEqual(first_batch(nrx, "nrx", directory / "nrx"),
                             first_batch(b1, "outer", directory / "b1"))
