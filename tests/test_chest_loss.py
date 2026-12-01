"""Channel-estimate auxiliary loss for the outer receiver (B1): structure, values, compatibility."""

from dataclasses import replace
from pathlib import Path
import unittest

import torch

from fm_receiver.config import LinkConfig, OuterModelConfig, load_experiment
from fm_receiver.config.loader import parse_model_config
from fm_receiver.e2e_model import E2EModel
from fm_receiver.models.outer import OuterTransformer
from fm_receiver.receivers.neural import NeuralReceiverNetwork
from fm_receiver.runtime import prepare_cache, seed_all
from fm_receiver.training.data import TrainingData
from fm_receiver.training.stages import TrainOptions
from fm_receiver.training.trainer import build_training, optimizer_step, validate

ROOT = Path(__file__).resolve().parents[1]
prepare_cache(ROOT)


def _network(model, chest):
    torch.manual_seed(5)
    outer = OuterTransformer(model.components.adapter, OuterModelConfig(chest_readout=chest))
    return NeuralReceiverNetwork(model.components, outer, None, None, front="outer")


class ChestReadoutTests(unittest.TestCase):
    def setUp(self):
        seed_all(42, "cpu")
        self.model = E2EModel(LinkConfig(), "cpu", 42)

    def test_disabled_readout_keeps_the_original_module(self):
        net = _network(self.model, chest=False)
        self.assertFalse(any(key.startswith("outer.chest") for key in net.state_dict()))
        torch.manual_seed(5)
        plain = OuterTransformer(self.model.components.adapter, OuterModelConfig())
        self.assertEqual(net.outer.state_dict().keys(), plain.state_dict().keys())
        for key, value in plain.state_dict().items():
            torch.testing.assert_close(net.outer.state_dict()[key], value, rtol=0, atol=0)
        batch = self.model.generate(2, "awgn", 4.0)
        with self.assertRaises(ValueError):
            h, _ = self.model.components.receiver.channel_estimator(batch.observation.y, batch.observation.no)
            net.outer(batch.observation, h, return_chest=True)

    @torch.no_grad()
    def test_loss_adds_weighted_mse_against_the_true_channel(self):
        net = _network(self.model, chest=True)
        net.train()
        for scenario in ("awgn", "tdl-a"):
            batch = self.model.generate(3, scenario, 6.0)
            net.chest_loss_weight = 0.0
            plain_loss, bce, _, _ = net.loss(batch)
            torch.testing.assert_close(plain_loss, bce)
            net.chest_loss_weight = 0.7
            loss, bce2, _, _ = net.loss(batch)
            torch.testing.assert_close(bce2, bce)
            # Recompute the auxiliary term by hand.
            obs = batch.observation
            h, _ = self.model.components.receiver.channel_estimator(obs.y, obs.no)
            _, chest, scale = net.outer(obs, h, return_chest=True)
            truth = torch.ones_like(chest) if batch.h_true is None else batch.h_true[:, 0, 0, 0, 0]
            if scenario == "awgn":
                self.assertIsNone(batch.h_true)
            else:
                self.assertEqual(tuple(batch.h_true.shape[1:]), (1, 1, 1, 1, 14, 48))
            mse = (chest - truth / scale).abs().square().mean()
            torch.testing.assert_close(loss, bce + 0.7 * mse)
            self.assertAlmostEqual(net.last_chest_mse, float(mse), places=5)
            net.eval()  # validation: loss is BCE only, the MSE is still recorded as a diagnostic
            eval_loss, eval_bce, _, _ = net.loss(batch)
            torch.testing.assert_close(eval_loss, eval_bce)
            self.assertAlmostEqual(net.last_chest_mse, float(mse), places=5)
            net.train()

    def test_gradient_reaches_the_channel_readout(self):
        net = _network(self.model, chest=True)
        net.chest_loss_weight = 1.0
        loss, _, _, _ = net.loss(self.model.generate(2, "tdl-a", 8.0))
        loss.backward()
        self.assertTrue(bool((net.outer.chest.weight.grad != 0).any()))

    def test_configuration_compatibility_and_guards(self):
        legacy = parse_model_config({"outer": {"embed_channels": [64, 128], "d_model": 128}})
        self.assertFalse(legacy.outer.chest_readout)
        experiment, _ = load_experiment(ROOT / "configs/experiments/b1.toml")
        options = TrainOptions.from_experiment(experiment, "outer", 42, chest_loss_weight=0.5)
        with self.assertRaises(ValueError):  # weight without the readout head
            build_training(experiment, "cpu", options)
        with self.assertRaises(ValueError):
            TrainOptions.from_experiment(experiment, "outer", 42, chest_loss_weight=-1.0)

    def test_resume_signature_accepts_records_from_before_the_new_fields(self):
        from fm_receiver.training.checkpoint import resume_signature_matches
        new = {"label": "b1", "stage": "outer", "model_config": {"outer": {"d_model": 128, "chest_readout": False},
                                                                  "inner": None},
               "stage_config": {"steps": 20000, "learning_rate": 1e-3, "chest_loss_weight": 0.0}}
        old = {**new, "model_config": {"outer": {"d_model": 128}, "inner": None},
               "stage_config": {"steps": 20000, "learning_rate": 1e-3}}
        self.assertTrue(resume_signature_matches({"format_version": 2, "signature": old}, new))
        changed = {**new, "stage_config": {**new["stage_config"], "chest_loss_weight": 0.5}}
        self.assertFalse(resume_signature_matches({"format_version": 2, "signature": old}, changed))

    def test_short_training_run_with_the_auxiliary_loss(self):
        experiment, _ = load_experiment(ROOT / "configs/experiments/b1.toml")
        experiment = replace(experiment, model=replace(experiment.model,
                                                       outer=replace(experiment.model.outer, chest_readout=True)))
        options = TrainOptions.from_experiment(experiment, "outer", 42, chest_loss_weight=0.5, batch_size=4,
                                               microbatch=2, validation_frames=4, eval_interval=1, steps=2)
        model, _, networks = build_training(experiment, "cpu", options)
        self.assertEqual(networks.chest_loss_weight, 0.5)
        data = TrainingData(model, options)
        optimizer = torch.optim.AdamW(networks.parameters(), lr=options.learning_rate)
        for step in range(2):
            optimizer_step(data, networks, optimizer, options, step, options.microbatch)
        metrics = validate(data, networks, options)
        self.assertIn("chest_mse", metrics)
        self.assertIn("chest_weighted_over_bce", metrics)
        self.assertTrue({"chest_mse_awgn", "chest_mse_tdl_a"} & metrics.keys())
        self.assertAlmostEqual(metrics["loss"], metrics["mapper_bce"], places=6)
        self.assertTrue(torch.isfinite(torch.tensor(metrics["chest_mse"])))


if __name__ == "__main__":
    unittest.main()
