"""CPU checks for shared neural receivers and deterministic training batches."""

from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import call, patch

import torch

from fm_receiver.config import load_experiment
from fm_receiver.e2e_model import E2EModel
from fm_receiver.receivers.neural import NeuralReceiver
from fm_receiver.receivers.nrx import NrxReplayReceiver
from fm_receiver.receivers.registry import build_receiver
from fm_receiver.runtime import prepare_cache, seed_all
from fm_receiver.training.data import TrainingData
from fm_receiver.training.stages import TrainOptions
from fm_receiver.training.trainer import build_training


ROOT = Path(__file__).resolve().parents[1]
HISTORICAL_JOBS = ROOT / "results/pipelines/20261116T134137/jobs"
HISTORICAL_CHECKPOINTS = {"b1": "train_outer_42", "b2": "joint_42", "decoder": "train_decoder_42"}


class ReceiverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare_cache(ROOT)
        cls.b0, _ = load_experiment(ROOT / "configs/experiments/b0.toml")
        cls.b1, _ = load_experiment(ROOT / "configs/experiments/b1.toml")
        cls.b2, _ = load_experiment(ROOT / "configs/experiments/b2.toml")
        options = TrainOptions.from_experiment(cls.b2, "joint", 42)
        cls.model, cls.codec, cls.joint = build_training(cls.b2, "cpu", options)

    def test_only_outer_and_inner_are_registered_in_order(self):
        network = self.joint
        modules = [("", network)]
        state_keys, params = [], []
        for name, module in (("outer", network.outer), ("inner", network.inner)):
            modules.extend((f"{name}.{key}" if key else name, child) for key, child in module.named_modules())
            state_keys.extend(f"{name}.{key}" for key in module.state_dict())
            params.extend(module.parameters())
        self.assertIs(network.components, self.model.components)
        self.assertIs(network.codec, self.codec)
        self.assertEqual(list(network.named_modules()), modules)
        self.assertEqual(list(network.state_dict()), state_keys)
        self.assertEqual([id(p) for p in network.parameters()], [id(p) for p in params])

    def test_registry_baseline_and_nrx_replay(self):
        components = self.model.components
        self.assertIs(build_receiver(self.b0.receiver.kind, components), components.receiver)
        with torch.no_grad():
            batch = self.model.generate(2, "passthrough")
            obs = batch.observation
            llr = (2 * batch.labels.mapper_bits - 1) * 20
            predictions = dict(frame_ids=obs.frame_ids.numpy(), y=obs.y.numpy(),
                               llr=llr.numpy(), layout_id=obs.layout_id)
            receiver = build_receiver("nrx", components, nrx_predictions=predictions)
            self.assertIsInstance(receiver, NrxReplayReceiver)
            result = receiver(obs)
        self.assertTrue(torch.equal(result.llr, llr))
        self.assertTrue(torch.equal(result.tb_hat, batch.labels.tb_bits))
        self.assertTrue(bool(result.tb_crc.all()))
        with self.assertRaisesRegex(ValueError, "Unknown receiver kind"):
            build_receiver("unknown", components)
        with self.assertRaisesRegex(ValueError, "requires predictions"):
            build_receiver("nrx", components)

    def test_registry_historical_checkpoints_and_kind_mismatches(self):
        for kind, job in HISTORICAL_CHECKPOINTS.items():
            path = HISTORICAL_JOBS / job / "output/best.pt"
            with self.subTest(checkpoint_kind=kind):
                if not path.is_file():
                    self.skipTest(f"Missing historical checkpoint: {path}")
                receiver = build_receiver(kind, self.model.components, checkpoint=path)
                self.assertIsInstance(receiver, NeuralReceiver)
                self.assertFalse(any(module.training for module in receiver.network.modules()))
                self.assertEqual(receiver.network.outer is None, kind == "decoder")
                self.assertEqual(receiver.network.inner is None, kind == "b1")
                self.assertEqual(receiver.network.front, "soft_detection" if kind == "decoder" else "outer")
                self.assertFalse(receiver.checkpoint_provenance["source_hashes_match"])
                for other_kind in HISTORICAL_CHECKPOINTS.keys() - {kind}:
                    with self.subTest(receiver_kind=other_kind):
                        with self.assertRaisesRegex(ValueError, "Checkpoint weights do not match receiver kind"):
                            build_receiver(other_kind, self.model.components, self.codec,
                                           checkpoint=path, device="cpu")

    def test_forward_and_loss_decode_the_same_observations(self):
        for stage, experiment in (("outer", self.b1), ("joint", self.b2), ("decoder", self.b2)):
            with self.subTest(stage=stage):
                options = TrainOptions.from_experiment(experiment, stage, 42)
                model, _, network = build_training(experiment, "cpu", options)
                batch = model.generate(2, "awgn", 4.)
                network.eval()
                with torch.no_grad():
                    result = network(batch.observation)
                    _, _, mapper_errors, (bits, crc) = network.loss(batch, decode=True)
                self.assertTrue(torch.equal(result.tb_hat, bits))
                self.assertTrue(torch.equal(result.tb_crc, crc))
                self.assertEqual(mapper_errors, int(((result.llr > 0) != batch.labels.mapper_bits.bool()).sum()))


class TrainingDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare_cache(ROOT)
        cls.b1, _ = load_experiment(ROOT / "configs/experiments/b1.toml")
        cls.b2, _ = load_experiment(ROOT / "configs/experiments/b2.toml")

    def test_cache_evicts_training_groups_and_retains_validation_and_overfit(self):
        options = TrainOptions.from_experiment(self.b2, "decoder", 42, batch_size=4, microbatch=2)
        seed_all(42, "cpu")
        model = E2EModel(self.b2.link, "cpu", 42)
        data = TrainingData(model, options)
        with patch.object(data, "_generate_group", wraps=data._generate_group) as generate:
            data.batch(0, 0, 2)
            data.batch(0, 2, 2)
            data.batch(0, 0, 2, validation=True)
            data.batch(1, 0, 2)
            data.batch(0, 2, 2, validation=True)
            data.batch(0, 0, 2)
            self.assertEqual(generate.call_args_list, [call(0, False), call(0, True), call(1, False), call(0, False)])

        overfit = TrainingData(model, replace(options, overfit=True))
        with patch.object(overfit, "_generate_group", wraps=overfit._generate_group) as generate:
            first = overfit.batch(0, 0, 2)
            overfit.batch(1, 0, 2)
            wrapped = overfit.batch(options.overfit_config.frames // options.batch_size, 0, 2)
            self.assertEqual(generate.call_args_list, [call(0, False), call(1, False)])
            self.assertTrue(torch.equal(first.observation.y, wrapped.observation.y))
        self.assertFalse(hasattr(model, "_sample_cache"))
        with self.assertRaisesRegex(ValueError, "microbatch cannot cross"):
            data.batch(0, 3, 2)

    def test_two_instances_produce_identical_batches(self):
        def tensors(batch):
            obs, labels = batch.observation, batch.labels
            return (obs.frame_ids, obs.y, obs.no, labels.tb_bits, labels.mapper_bits,
                    batch.tx_grid, batch.noise, batch.h_true)

        options = TrainOptions.from_experiment(self.b1, "outer", 42, batch_size=4, microbatch=2)
        seed_all(42, "cpu")
        first = TrainingData(E2EModel(self.b1.link, "cpu", 42), options)
        second = TrainingData(E2EModel(self.b1.link, "cpu", 43), options)
        for step, offset, size, validation in ((0, 0, 2, False), (0, 4, 4, True), (1, 0, 4, False), (1, 2, 2, False)):
            with self.subTest(step=step, offset=offset, validation=validation):
                a = first.batch(step, offset, size, validation)
                b = second.batch(step, offset, size, validation)
                self.assertEqual(a.observation.layout_id, b.observation.layout_id)
                torch.testing.assert_close(tensors(a), tensors(b), rtol=0, atol=0)
