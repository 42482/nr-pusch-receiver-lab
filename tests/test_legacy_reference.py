"""Bit-exact CPU replay and historical artifact compatibility for layout v1."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from dataclasses import replace
from unittest.mock import patch

import torch

from fm_receiver.builders import build_pusch
from fm_receiver.config import ROUND1_SYSTEM, load_experiment, load_link_config, load_testset
from fm_receiver.config.loader import link_from_dataset
from fm_receiver.data import datasets, shards
from fm_receiver.data.datasets import _system_metadata
from fm_receiver.data.schema import ObservationBatch
from fm_receiver.e2e_model import E2EModel
from fm_receiver.evaluation.oracle import _check_layout
from fm_receiver.evaluation.paired import _prediction_entries, read_per_frame
from fm_receiver.evaluation.report import build_report
from fm_receiver.nrx.experiment import experiment_fingerprint, resolve_native_experiment
from fm_receiver.receivers.registry import build_receiver
from fm_receiver.runtime import seed_all

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests/golden/legacy_reference_a81daff.json"
HISTORICAL_NRX = ROOT / "results/nrx/20261125T091237"
HISTORICAL_B1_EVALUATION = ROOT / "results/runs/b1_ablation/20261201T130543552033Z/jobs/eval_42/output"


def digest(*tensors):
    value = hashlib.sha256()
    for tensor in tensors:
        value.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return value.hexdigest()[:16]


class LegacyReferenceTests(unittest.TestCase):
    def test_a81daff_schema1_manifest_bytes(self):
        testset, config, _ = load_testset(ROOT / "configs/testsets/nrx_matched_test.toml")
        testset = replace(testset, channels=("awgn", "tdl-a"), snr_db=(4.,), frames_per_point=18, shard_frames=16)
        # Same inputs to the serializer as the a81daff CPU export, including its clock and provenance.
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(datasets, "collect", return_value={"file_hashes": {}, "git_commit": "a81daff"}), \
                patch.object(datasets.time, "time", return_value=1_700_000_000.0):
            manifest = datasets.make_testset(testset, config, directory, "cpu", ROOT)
            self.assertEqual(manifest["schema_version"], 1)
            self.assertEqual(shards.sha256(Path(directory) / "manifest.json"),
                             "4662d4f62ae3f9fbc1f5b08b8a61c2d5f3b6ef3710acc5e3aa3b84e779095685")

    @torch.inference_mode()
    def test_a81daff_cpu_reference(self):
        reference = shards.read_json(GOLDEN)
        config, _ = load_link_config(ROOT / ROUND1_SYSTEM)
        seed_all(42, "cpu")
        model = E2EModel(config, "cpu", 42)
        self.assertEqual(model.components.adapter.layout_id, reference["layout_id"])
        # All scenarios consume the same seeded model in the reference order.
        for scenario, snr in (("awgn", 4.0), ("tdl-a", 6.0), ("passthrough", None)):
            with self.subTest(scenario=scenario):
                batch = model.generate(16, scenario, snr)
                result = model.receiver(batch.observation)
                self.assertEqual({
                    "tx": digest(batch.tx_grid, batch.labels.tb_bits, batch.labels.mapper_bits),
                    "obs": digest(batch.observation.y, batch.observation.no),
                    "llr": digest(result.llr),
                    "tb": digest(result.tb_hat, result.tb_crc),
                    "h_hat": digest(result.h_hat),
                    "tb_errors": int((result.tb_hat != batch.labels.tb_bits).any(-1).sum()),
                }, reference[scenario])

    def test_v1_config_identities_from_a81daff(self):
        config, _ = load_link_config(ROOT / ROUND1_SYSTEM)
        b2, _ = load_experiment(ROOT / "configs/experiments/b2.toml")
        nrx, _ = load_experiment(ROOT / "configs/experiments/nrx_matched.toml")
        lock = shards.read_json(ROOT / "environments/nrx/upstream.json")
        descriptor = resolve_native_experiment(nrx, ROOT, {"upstream": "/source", "upstream_lock": lock})
        # Source provenance is recorded separately. These hashes pin the v1 config representations.
        for name, actual, expected in (
            ("LinkConfig and training signature link", shards.fingerprint(config.to_dict()),
             "a0f59e2e23d78cea90edf6574668ea95e12897735cbd4f79538f5c9e102c3c9c"),
            ("Experiment", shards.fingerprint(b2.to_dict()),
             "b20c3c8eb510ca22a18fee36c85dc04e643e4a038e3adba821da0ff4a66e57d0"),
            ("Dataset restart system_config", shards.fingerprint(_system_metadata(config, "cpu")),
             "acca94c2ead4460bfc3637966770bc92fd5c3e75e221cc293277652592d4f175"),
            ("NRX format 2 experiment fingerprint", experiment_fingerprint(descriptor),
             "46456a564be9a74f6f59b511a2550b31deba061622eb93d82f534aae27e12565"),
        ):
            with self.subTest(identity=name):
                self.assertEqual(actual, expected)


class HistoricalReadTests(unittest.TestCase):
    def require(self, *files):
        missing = [str(file.relative_to(ROOT)) for file in files if not file.is_file()]
        if missing:
            self.skipTest("Missing local historical assets: " + ", ".join(missing))

    @torch.inference_mode()
    def test_historical_dataset_shard_and_nrx_prediction_replay(self):
        dataset, predictions = HISTORICAL_NRX / "data/test", HISTORICAL_NRX / "predictions_42"
        self.require(dataset / "manifest.json", predictions / "manifest.json")
        reader = shards.Reader(dataset)
        manifest = reader.manifest
        entry = manifest["shards"][0]
        prediction_entries = _prediction_entries(predictions, shards.sha256(dataset / "manifest.json"), manifest)
        prediction = prediction_entries[entry["observations"]]
        self.require(dataset / manifest["layout_file"], dataset / entry["observations"], dataset / entry["labels"],
                     predictions / prediction["predictions"])

        config = link_from_dataset(manifest["system_config"])
        self.assertEqual(config.system.layout_version, 1)
        restored = json.loads(json.dumps(_system_metadata(config, config.runtime.device)))
        historical_config = manifest["identity"].get("system_config", manifest["system_config"])
        for section in ("system", "dmrs"):
            self.assertEqual(restored[section], historical_config[section])

        seed_all(42, "cpu")
        components = build_pusch(config, "cpu")
        _check_layout(dataset, manifest, components.adapter)
        data, _ = shards.read_shard(dataset, manifest, entry, with_labels=True)
        path = shards.verify_file(predictions, prediction["predictions"], prediction["sha256"])
        predicted = shards.predictions(path, data["frame_ids"], manifest["layout"], manifest["layout_id"])
        replay = build_receiver("nrx", components, nrx_predictions=(
            data["frame_ids"], data["y"], predicted["llr"], manifest["layout_id"]))
        frames, labels = reader.fetch(0, 16)
        observation = ObservationBatch(torch.from_numpy(frames["frame_ids"]), torch.from_numpy(frames["y"]),
                                       torch.from_numpy(frames["no"]), manifest["layout_id"])
        result = replay(observation)
        self.assertTrue(torch.equal(result.llr, torch.from_numpy(predicted["llr"][:16])))
        self.assertEqual(result.tb_hat.shape, labels["tb_bits"].shape)
        self.assertEqual(result.tb_crc.shape, (16, 1))

    def test_historical_evaluation_report(self):
        evaluation = HISTORICAL_NRX / "compare_42"
        self.require(evaluation / "manifest.json", evaluation / "metrics.json")
        with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
            output = Path(temporary) / "report"
            build_report([evaluation], output)
            self.assertTrue((output / "metrics_all.csv").is_file())
            self.assertTrue((output / "README.md").is_file())

    def test_historical_per_frame_output(self):
        evaluation = HISTORICAL_B1_EVALUATION
        self.require(evaluation / "manifest.json", evaluation / "metrics.json")
        manifest = shards.read_json(evaluation / "manifest.json")
        entry = manifest["per_frame"][0]
        self.require(evaluation / entry["path"])
        rows = [row for row in shards.read_json(evaluation / "metrics.json")
                if (row["channel"], row["snr_db"]) == (entry["channel"], entry["snr_db"])]
        arrays = read_per_frame(evaluation, entry, rows, manifest["tb_size"])
        self.assertEqual(arrays["frame_ids"].shape, (entry["frames"],))
        for row in rows:
            self.assertEqual(arrays[f"{row['receiver']}/tb_error"].shape, (entry["frames"],))
