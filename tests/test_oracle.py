"""Dataset validation and the label-derived common BP oracle."""

from dataclasses import replace
from pathlib import Path
import subprocess
import tempfile
import unittest

from fm_receiver.config import load_experiment
from fm_receiver.data import shards
from fm_receiver.data.datasets import export_training
from fm_receiver.evaluation.oracle import check_dataset
from fm_receiver.runtime import prepare_cache

from . import isolated_script_command

ROOT = Path(__file__).resolve().parents[1]
prepare_cache(ROOT)


class DatasetOracleTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.directory = self.root / "data"
        self.output = self.root / "check"
        experiment, _ = load_experiment(ROOT / "configs/experiments/nrx_matched.toml")
        training = experiment.training
        stage = replace(training.stages["nrx"], steps=3, batch_size=4)
        experiment = replace(experiment, training=replace(training, stages={"nrx": stage}))
        self.manifest = export_training(experiment, "nrx", 42, "train", self.directory, "cpu", ROOT, shard_frames=4)

    def test_check_dataset_cli_runs_oracle_on_every_shard(self):
        self.output.mkdir()
        subprocess.run(isolated_script_command(ROOT / "scripts/check_dataset.py",
                     "--dataset", self.directory, "--oracle", "--device", "cpu", "--output", self.output),
                       check=True, cwd=ROOT)
        result = shards.read_json(self.output / "manifest.json")
        self.assertEqual((result["status"], result["shards"], result["total_blocks"]), ("completed", 3, 12))
        self.assertEqual([result[key] for key in ("bit_errors", "block_errors", "crc_failures")], [0, 0, 0])

    def test_check_rejects_later_bad_hash_and_repeated_frame_ids(self):
        result = check_dataset(self.directory, self.output)
        self.assertFalse(result["oracle"])
        self.assertEqual(result["frames"], 12)
        first, _, last = self.manifest["shards"]
        path = self.directory / last["labels"]
        with path.open("ab") as stream:
            stream.write(b"tampered")
        with self.assertRaisesRegex(ValueError, "digest"):
            check_dataset(self.directory, self.root / "digest-check")
        last.update({key: first[key] for key in ("observations", "observation_sha256", "labels", "label_sha256")})
        shards.write_json(self.directory / "manifest.json", self.manifest)
        with self.assertRaisesRegex(ValueError, "Repeated frame IDs"):
            check_dataset(self.directory, self.root / "duplicate-check")

    def test_check_rejects_layout_arrays_even_with_updated_hash(self):
        path = self.directory / self.manifest["layout_file"]
        grid = shards.load_npz(path)
        grid["data_re_indices"] = grid["data_re_indices"][::-1]
        shards.save_npz(path, **grid)
        self.manifest["layout_sha256"] = shards.sha256(path)
        shards.write_json(self.directory / "manifest.json", self.manifest)
        with self.assertRaisesRegex(ValueError, "layout arrays"):
            check_dataset(self.directory, self.output)

    def test_oracle_reports_mismatched_tb_on_last_shard(self):
        last = self.manifest["shards"][-1]
        path = self.directory / last["labels"]
        truth = shards.load_npz(path)
        truth["tb_bits"][0, 0, 0] ^= 1
        shards.save_npz(path, **truth)
        last["label_sha256"] = shards.sha256(path)
        shards.write_json(self.directory / "manifest.json", self.manifest)
        with self.assertRaisesRegex(ValueError, "Oracle failed"):
            check_dataset(self.directory, self.output, oracle=True)
        result = shards.read_json(self.output / "manifest.json")
        self.assertEqual((result["status"], result["total_blocks"], result["bit_errors"],
                          result["block_errors"], result["crc_failures"]), ("failed", 12, 1, 1, 0))
