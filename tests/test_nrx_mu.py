"""NRX-MU schema-2 replay and isolated TensorFlow worker checks."""

from copy import deepcopy
from pathlib import Path
import os
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NRX = ROOT / ".conda/nrx-reference/bin/python"


def check_tf_frontend(directory):
    """Run in the TensorFlow prefix with fixtures produced by the main environment."""
    from fm_receiver.data.shards import Reader, load_npz, read_json
    from fm_receiver.nrx.native import Frontend, configure

    tf = configure(ROOT, 42, "cpu")
    experiment = read_json(directory / "experiment.json")
    reader = Reader(directory / "validation")
    metadata = reader.manifest
    grid = load_npz(reader.path / metadata["layout_file"])
    frontend = Frontend(experiment, metadata, grid, tf)
    users = experiment["num_tx"]
    fixture = load_npz(directory / "ls.npz")
    y, h, active = frontend.inputs(fixture["y"])
    np.testing.assert_array_equal(y.numpy(), fixture["y"])
    assert h.shape == (2, users, 48, 14, 8)
    np.testing.assert_allclose(h.numpy(), np.broadcast_to(fixture["h"], h.shape), rtol=1e-6, atol=1e-5)
    np.testing.assert_array_equal(active.numpy(), np.ones((2, users), np.float32))

    obs, labels = reader.fetch(0, 2)
    frontend.build(obs["y"], labels["mapper_bits"])
    signature, = frontend._compiled_predict.input_signature
    assert signature.shape.as_list() == [None, 1, 4, 14, 48] and signature.dtype == tf.complex64
    for frames in (1, 2):
        logits = frontend.predict(obs["y"][:frames])
        assert logits.shape == (frames, users, 1248) and logits.dtype == tf.float32
        tf.debugging.assert_all_finite(logits, "NRX-MU logits")
    training = frontend.training
    frontend.training = Mock(return_value=(tf.constant(0.), None))
    frontend.loss(obs["y"], labels["mapper_bits"])
    inputs, mcs = frontend.training.call_args.args
    assert mcs == [0]
    np.testing.assert_array_equal(inputs[3][0].numpy(), labels["mapper_bits"])
    np.testing.assert_array_equal(inputs[5].numpy(), np.ones((2, users, 1), np.float32))
    frontend.training = training

    class GridLogits(tf.keras.layers.Layer):
        def call(self, inputs):
            return [[tf.transpose(marker, [0, 1, 3, 2, 4])]], [inputs[2]]

    # Exercise the entire upstream CGNNOFDM output branch with distinct UE/time/frequency/bit values.
    marker = np.arange(2 * users * 14 * 48 * 2, dtype=np.float32).reshape(2, users, 14, 48, 2)
    frontend.inference._cgnn = GridLogits()
    expected = np.stack([marker[:, ue][:, coords[:, 0], coords[:, 1]].reshape(2, -1)
                         for ue, coords in enumerate(grid["data_re_indices"])], axis=1)
    np.testing.assert_array_equal(frontend._predict(obs["y"]).numpy(), expected)

    if users == 2:
        reordered = experiment | {"ue_table": experiment["ue_table"][::-1]}
        with unittest.TestCase().assertRaisesRegex(ValueError, "ordered UE table"):
            Frontend(reordered, metadata, grid, tf)


class NrxMuTests(unittest.TestCase):
    def setUp(self):
        from fm_receiver.data.shards import read_json
        from fm_receiver.runtime import prepare_cache

        prepare_cache(ROOT)
        directory = TemporaryDirectory(prefix="test-nrx-mu-", dir=ROOT / ".cache/tmp")
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.lock = read_json(ROOT / "environments/nrx/upstream.json")
        self.upstream = ROOT / ".cache/nrx/upstream" / self.lock["commit"]

    def experiment(self, users, mcs=9):
        from fm_receiver.config import load_experiment
        from fm_receiver.nrx.experiment import resolve_native_experiment

        tag = f"mcs{mcs}_" if mcs != 9 else ""
        config = load_experiment(ROOT / f"configs/experiments/nrx_mu_{tag}u{users}r4.toml")[0]
        descriptor = resolve_native_experiment(config, ROOT, {"upstream": self.upstream, "upstream_lock": self.lock})
        return config, descriptor

    def require_tf(self):
        if not os.access(NRX, os.X_OK):
            self.skipTest(f"Missing NRX Python: {NRX}")
        if not all((self.upstream / name).is_file() for name in self.lock["files"]):
            self.skipTest(f"Missing pinned upstream source: {self.upstream}")
        if not (NRX.parents[1] / ".nrx-reference-locks").is_file():
            self.skipTest("Missing NRX environment lock fingerprint")
        check = self.native_process("src/fm_receiver/nrx/environment.py", ROOT)
        if check.returncode and "PackageNotFoundError" in check.stdout:
            self.skipTest(f"Missing locked NRX dependency: {check.stdout.splitlines()[-1]}")
        self.assertEqual(check.returncode, 0, check.stdout)

    def native_process(self, script, *args):
        return subprocess.run([str(NRX), "-I", str(ROOT / script), *map(str, args)],
                              env=os.environ | {"CUDA_VISIBLE_DEVICES": "-1", "TF_CPP_MIN_LOG_LEVEL": "2"},
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=180)

    def run_native(self, script, *args):
        result = self.native_process(script, *args)
        self.assertEqual(result.returncode, 0, result.stdout)

    def test_experiment_fingerprint_binds_topology_and_order(self):
        from fm_receiver.config import load_experiment
        from fm_receiver.nrx.experiment import experiment_fingerprint

        matched = load_experiment(ROOT / "configs/experiments/nrx_matched.toml")[0]
        for users in (1, 2):
            with self.subTest(users=users):
                config, descriptor = self.experiment(users)
                self.assertEqual(config.model.nrx, matched.model.nrx)
                for field in ("seeds", "weight_decay", "gradient_clip", "overfit"):
                    self.assertEqual(getattr(config.training, field), getattr(matched.training, field))
                self.assertEqual(config.training.stages["nrx"].learning_rate,
                                 matched.training.stages["nrx"].learning_rate)
                self.assertEqual((descriptor["layout_version"], descriptor["num_tx"], descriptor["num_rx_ant"]),
                                 (2, users, 4))
                self.assertEqual([(ue["port"], ue["n_rnti"]) for ue in descriptor["ue_table"]],
                                 [(0, 1), (2, 2)][:users])
                original = experiment_fingerprint(descriptor)
                for key, value in (("num_rx_ant", 2), ("num_tx", 3),
                                   ("ue_table", descriptor["ue_table"][::-1] if users == 2 else [])):
                    self.assertNotEqual(experiment_fingerprint(descriptor | {key: value}), original)

    def test_oracle_prediction_shards_replay_and_reject_bad_identity(self):
        import torch
        from fm_receiver.data import shards
        from fm_receiver.data.datasets import export_training
        from fm_receiver.evaluation.paired import evaluate
        from fm_receiver.nrx import native
        from tests import isolated_script_command

        config, _ = self.experiment(2)
        dataset, predictions = self.directory / "dataset", self.directory / "predictions"
        manifest = export_training(config, "nrx", 42, "overfit", dataset, "cpu", ROOT, shard_frames=16)
        self.assertEqual((manifest["schema_version"], manifest["frames"], len(manifest["shards"])), (2, 64, 4))
        llrs, truth_parts = [], []
        for _, _, truth in shards.dataset(dataset, with_labels=True):
            llrs.append(40 * truth["mapper_bits"].astype(np.float32) - 20)
            truth_parts.append(truth["tb_bits"])
        frontend = Mock(layout_version=2, layout={key: manifest[key] for key in shards.MU_LAYOUT_FIELDS},
                        num_tx=2, num_coded_bits=1248, layout_id=manifest["layout_id"])
        frontend.predict.side_effect = [Mock(**{"numpy.return_value": llr}) for llr in llrs]
        native.predict_dataset(frontend, dataset, predictions, "oracle", {})
        spec = [f"nrx=nrx:predictions={predictions}"]
        decoded = []

        def record(name, entry, result):
            decoded.append(result.tb_hat.cpu().numpy())
            self.assertEqual(tuple(result.tb_crc.shape), (entry["frames"], 2))
            self.assertTrue(torch.all(result.tb_crc))

        evaluate(dataset, spec, self.directory / "eval", ROOT, device="cpu", on_result=record, per_frame=True)
        np.testing.assert_array_equal(np.concatenate(decoded), np.concatenate(truth_parts))
        run = subprocess.run

        def run_checkout_evaluator(command, **kwargs):
            _, isolated, script, *args = command
            self.assertEqual((isolated, Path(script)), ("-I", ROOT / "scripts/evaluate.py"))
            return run(isolated_script_command(script, *args), **kwargs)

        with patch.object(native.subprocess, "run", side_effect=run_checkout_evaluator):
            counts = native.gate_counts(ROOT, dataset, predictions, self.directory, ue_table=manifest["ue_table"])
        self.assertEqual([counts["total_blocks"], *[ue["total_blocks"] for ue in counts["per_ue"]]], [128, 64, 64])
        gate = counts | {"per_ue": [ue | {"mapper_ber": .001} for ue in counts["per_ue"]]}
        threshold = {"frames": 64, "mapper_ber_max": .001}
        self.assertTrue(native.overfit_passed(gate, threshold, users=2))
        bad_gate = deepcopy(gate)
        bad_gate["per_ue"][1]["mapper_ber"] = .0011
        bad_gate["per_ue"][0]["mapper_ber"] = 0.
        self.assertFalse(native.overfit_passed(bad_gate, threshold, users=2))
        self.assertFalse(native.overfit_passed(gate | {"total_blocks": 64}, threshold, users=2))
        self.assertFalse(native.overfit_passed(gate | {"crc_failures": 1}, threshold, users=2))

        path = predictions / "manifest.json"
        original = shards.read_json(path)
        for key, value, message in (
            ("ue_table", original["ue_table"][::-1], "ordered UE table"),
            ("dataset_sha256", "different", "another/incomplete dataset"),
        ):
            with self.subTest(key=key):
                shards.write_json(path, original | {key: value})
                with self.assertRaisesRegex(ValueError, message):
                    evaluate(dataset, spec, self.directory / key, ROOT, device="cpu")

        modified = deepcopy(original)
        entry = modified["shards"][0]
        file = predictions / entry["predictions"]
        values = shards.load_npz(file)
        values["frame_ids"] = values["frame_ids"][::-1]
        shards.save_npz(file, **values)
        entry["sha256"] = shards.sha256(file)
        shards.write_json(path, modified)
        with self.assertRaisesRegex(ValueError, "Predictions do not match observations"):
            evaluate(dataset, spec, self.directory / "bad-frames", ROOT, device="cpu")

    def test_tf_signatures_and_order(self):
        import torch
        from fm_receiver.builders import build_pusch
        from fm_receiver.data import shards
        from fm_receiver.data.datasets import export_training

        self.require_tf()
        for users in (1, 2):
            with self.subTest(users=users):
                directory = self.directory / f"u{users}"
                config, descriptor = self.experiment(users)
                validation, experiment = directory / "validation", directory / "experiment.json"
                export_training(config, "nrx", 42, "validation", validation, "cpu", ROOT, frames=7)
                shards.write_json(experiment, descriptor)
                _, labels = shards.Reader(validation).fetch(0, 2)
                adapter = build_pusch(config.link, "cpu").adapter
                with torch.inference_mode():
                    tx, _ = adapter.transmit(torch.from_numpy(labels["tb_bits"]).float())
                real = np.arange(1, 1 + 2 * 4 * users, dtype=np.float32).reshape(2, 4, users)
                channel = real + 1j * (50 - 2 * real)
                y = np.einsum("bru,bultf->brtf", channel, tx.numpy())[:, None]
                # Upstream layout: real parts of all antennas, then imaginary parts.
                h = np.concatenate((channel.real, channel.imag), axis=1).transpose(0, 2, 1)
                shards.save_npz(directory / "ls.npz", y=y, h=h.reshape(2, users, 1, 1, 8))
                self.run_native("tests/test_nrx_mu.py", directory)

    def test_tf_training_resume_and_prediction(self):
        from fm_receiver.data import shards
        from fm_receiver.data.datasets import export_training

        self.require_tf()
        directory = self.directory
        config, descriptor = self.experiment(2)
        validation, experiment = directory / "validation", directory / "experiment.json"
        export_training(config, "nrx", 42, "validation", validation, "cpu", ROOT, frames=7)
        shards.write_json(experiment, descriptor)
        train_data, output = directory / "train", directory / "training"
        export_training(config, "nrx", 42, "train", train_data, "cpu", ROOT, frames=16)
        common = ("--experiment", experiment, "--device", "cpu", "--seed", 42)
        train = ("train", *common, "--dataset", train_data, "--validation", validation, "--output", output)
        self.run_native("scripts/nrx_worker.py", *train, "--steps", 1)
        self.run_native("scripts/nrx_worker.py", *train, "--steps", 2, "--resume")
        state = shards.read_json(output / "manifest.json")
        self.assertEqual((state["status"], state["step"]), ("completed", 2))
        metrics = state["validation"]
        self.assertEqual([(ue["ue"], ue["port"], ue["rnti"]) for ue in metrics["per_ue"]], [(0, 0, 1), (1, 2, 2)])
        for key in ("mapper_bce", "mapper_ber"):
            self.assertAlmostEqual(metrics[key], np.mean([ue[key] for ue in metrics["per_ue"]]))
        meta = shards.read_manifest(validation)
        for selection, flags in (("best", ("--checkpoint", output)),
                                 ("last", ("--checkpoint-dir", output, "--checkpoint", "last"))):
            with self.subTest(selection=selection):
                predictions = directory / f"predictions-{selection}"
                self.run_native("scripts/nrx_worker.py", "predict", *common, "--dataset", validation,
                                *flags, "--output", predictions)
                prediction_manifest = shards.read_json(predictions / "manifest.json")
                self.assertEqual(prediction_manifest["checkpoint_selection"], selection)
                if selection == "last":
                    self.assertEqual(prediction_manifest["training_step"], 2)
                self.assertEqual({key: prediction_manifest[key] for key in shards.MU_LAYOUT_FIELDS},
                                 {key: meta[key] for key in shards.MU_LAYOUT_FIELDS})
                for entry, observation, _ in shards.dataset(validation):
                    saved, = [row for row in prediction_manifest["shards"]
                              if row["observations"] == entry["observations"]]
                    parsed = shards.predictions(predictions / saved["predictions"], observation["frame_ids"],
                                                meta["layout"], meta["layout_id"])
                    self.assertEqual(parsed["llr"].shape, (7, 2, 1248))

    def test_tf_high_order_training_checkpoint_and_tail_prediction(self):
        from fm_receiver.data import shards
        from fm_receiver.data.datasets import export_training
        from fm_receiver.evaluation.paired import evaluate

        self.require_tf()
        directory = self.directory
        config, descriptor = self.experiment(2, 22)
        train_data, validation = directory / "train", directory / "validation"
        export_training(config, "nrx", 42, "train", train_data, "cpu", ROOT, frames=16)
        manifest = export_training(config, "nrx", 42, "validation", validation, "cpu", ROOT, frames=7)
        experiment, output = directory / "experiment.json", directory / "training"
        shards.write_json(experiment, descriptor)
        common = ("--experiment", experiment, "--device", "cpu", "--seed", 42)
        train = ("train", *common, "--dataset", train_data, "--validation", validation, "--output", output)
        self.run_native("scripts/nrx_worker.py", *train, "--steps", 1)
        self.run_native("scripts/nrx_worker.py", *train, "--steps", 2, "--resume")
        state = shards.read_json(output / "manifest.json")
        self.assertEqual(state["identity"]["pusch"], descriptor["pusch"])
        self.assertEqual(state["identity"]["layout_id"], manifest["layout_id"])
        predictions = directory / "predictions"
        flags = ("--checkpoint-dir", output, "--checkpoint", "last")
        self.run_native("scripts/nrx_worker.py", "predict", *common, "--dataset", validation,
                        *flags, "--output", predictions)
        saved = shards.read_json(predictions / "manifest.json")
        self.assertEqual(saved["pusch"], descriptor["pusch"])
        self.assertEqual(saved["training_step"], 2)
        rows = evaluate(validation, [f"nrx=nrx:predictions={predictions}"], directory / "eval", ROOT,
                        device="cpu", per_frame=True)
        self.assertEqual([row["total_blocks"] for row in rows], [14, 7, 7])

        other, other_descriptor = self.experiment(2, 16)
        wrong_validation = directory / "wrong-validation"
        export_training(other, "nrx", 42, "validation", wrong_validation, "cpu", ROOT, frames=7)
        wrong_experiment = directory / "wrong-experiment.json"
        shards.write_json(wrong_experiment, other_descriptor)
        result = self.native_process("scripts/nrx_worker.py", "predict", "--experiment", wrong_experiment,
                                     "--device", "cpu", "--dataset", wrong_validation, *flags,
                                     "--output", directory / "wrong-predictions")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Inference experiment differs from training", result.stdout)
        with self.assertRaisesRegex(ValueError, "NRX prediction layout"):
            evaluate(wrong_validation, [f"nrx=nrx:predictions={predictions}"], directory / "wrong-eval",
                     ROOT, device="cpu")


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src"))
    check_tf_frontend(Path(sys.argv[1]))
