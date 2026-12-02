"""CPU conformance tests for B1-MU and the unchanged legacy B1 path."""

from copy import copy
from dataclasses import replace
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from fm_receiver.config import load_experiment, load_testset
from fm_receiver.data.datasets import make_testset
from fm_receiver.data.schema import ObservationBatch
from fm_receiver.decoders.tb import bp20_contract, decode_mapper_oracle
from fm_receiver.evaluation import paired
from fm_receiver.models.outer import OuterTransformer
from fm_receiver.receivers.registry import build_receiver
from fm_receiver.training.data import TrainingData
from fm_receiver.training.stages import TrainOptions
from fm_receiver.training.trainer import _overfit_passed, build_training, optimizer_step, oracle_check, train, validate

from .golden.harness import digest, numpy
from .test_mu_link import ROOT, link_v2


EXPERIMENTS = ROOT / "configs/experiments"


def setup_b1(users=2, antennas=4, **overrides):
    experiment, _ = load_experiment(EXPERIMENTS / f"b1_mu_u{users}r4.toml")
    if antennas != 4:
        experiment = replace(experiment, link=link_v2(users, antennas))
    options = TrainOptions.from_experiment(experiment, "outer", 42, **(
        {"batch_size": 2, "microbatch": 1, "validation_frames": 3} | overrides))
    return experiment, options


class B1MuTests(unittest.TestCase):
    def test_forward_and_backward(self):
        for users, antennas in ((1, 4), (2, 4), (2, 2)):
            with self.subTest(users=users, antennas=antennas):
                experiment, options = setup_b1(users, antennas)
                model, codec, network = build_training(experiment, "cpu", options)
                self.assertIsNone(codec)
                batch = model.generate(2, "awgn", 2.)
                # Use distinct noise variances to exercise the estimator's batch broadcast.
                batch.observation.no = torch.tensor([.25, .75])
                result = network(batch.observation)
                self.assertEqual(result.h_hat.shape, (2, 1, antennas, users, 1, 14, 48))
                self.assertEqual(result.llr.shape, (2, users, 1248))
                self.assertEqual(result.tb_hat.shape, (2, users, 848))
                self.assertEqual(result.tb_crc.shape, (2, users))
                self.assertEqual(result.tb_crc.dtype, torch.bool)
                loss, bce, _, _ = network.loss(batch)
                torch.testing.assert_close(loss, F.binary_cross_entropy_with_logits(
                    result.llr, batch.labels.mapper_bits), rtol=0, atol=0)
                self.assertIs(loss, bce)
                loss.backward()
                for param in network.outer.parameters():
                    self.assertIsNotNone(param.grad)
                    self.assertTrue(bool(torch.isfinite(param.grad).all()))
                self.assertGreater(network.outer.readout.weight.grad.abs().sum().item(), 0.)

    def test_input_channels_and_mapper_readout_markers(self):
        experiment, options = setup_b1()
        model, _, network = build_training(experiment, "cpu", options)
        original = model.components.adapter
        adapter = copy(original)
        adapter.data_re_indices = original.data_re_indices.clone()
        # In the real grid the two RE lists coincide. This permutation catches gathering UE 0's
        # indices for both UEs, even if both the shape and the output-channel order are correct.
        adapter.data_re_indices[1] = adapter.data_re_indices[1].roll(37, dims=0)
        b, r, u, t, f = 2, 4, 2, 14, 48
        re = torch.arange(t * f).reshape(t, f).float()
        frame = torch.arange(b)[:, None, None] * 11.
        y = torch.stack([torch.complex(re + frame + ant + 1, -re + frame - ant - 2)
                         for ant in range(r)], dim=1)
        h = torch.stack([torch.stack([torch.complex(re + frame + 30 * ant + 7 * ue,
                                                 -re - 5 * frame - 20 * ant - 3 * ue)
                                      for ue in range(u)], dim=1) for ant in range(r)], dim=1)
        no = torch.tensor([.5, 1.25])
        obs = ObservationBatch(torch.arange(b), y[:, None], no, adapter.layout_id)
        y_power = y.abs().square().mean(dim=(1, 2, 3))[:, None, None]
        pilot = model.generate(1, "passthrough").tx_grid[0, :, 0].ne(0) & adapter.type_grid[:, 0].eq(1)
        self.assertEqual(pilot.sum((1, 2)).tolist(), [24, 24])
        self.assertFalse(bool((pilot[0] & pilot[1]).any()))
        normalized = [part / y_power.sqrt() for ant in range(r)
                      for part in (y[:, ant].real, y[:, ant].imag)]
        normalized.extend(part / y_power.sqrt() for ant in range(r) for ue in range(u)
                          for part in (h[:, ant, ue].real, h[:, ant, ue].imag))
        frame_marker = torch.arange(b)[:, None, None, None] * 100000
        symbol_marker = torch.arange(t)[None, :, None, None] * 100
        carrier_marker = torch.arange(f)[None, None, :, None] * 2
        channel_marker = torch.tensor([0, 1, 10000, 10001])
        markers = (frame_marker + symbol_marker + carrier_marker + channel_marker).float().flatten(1, 2)
        symbols, carriers = adapter.data_re_indices.unbind(-1)
        expected = (frame_marker + torch.arange(u)[None, :, None, None] * 10000
                    + symbols[None, :, :, None] * 100 + carriers[None, :, :, None] * 2 + torch.arange(2))
        for use_noise in (True, False):
            with self.subTest(noise_feature=use_noise):
                config = replace(network.outer.config, noise_feature=use_noise)
                outer = OuterTransformer(adapter, config).eval()
                with patch.object(outer.embedding, "forward", wraps=outer.embedding.forward) as embedding, \
                        patch.object(outer.readout, "forward", return_value=markers), torch.no_grad():
                    llr = outer(obs, h[:, None, :, :, None])
                features = embedding.call_args.args[0]
                torch.testing.assert_close(features[:, :24], torch.stack(normalized, dim=1))
                self.assertTrue(torch.equal(features[:, 24:26], pilot.expand(b, -1, -1, -1).float()))
                self.assertEqual(features.shape[1], 26 + int(use_noise))
                if use_noise:
                    feature = (no[:, None, None] / y_power).log10().expand(b, t, f)
                    torch.testing.assert_close(features[:, 26], feature)
                self.assertTrue(torch.equal(llr, expected.flatten(2).float()))

    @torch.no_grad()
    def test_bp20_replay_and_swapped_ue_llrs(self):
        experiment, options = setup_b1()
        model, codec, network = build_training(experiment, "cpu", options)
        batch = model.generate(2, "passthrough")
        tb, mapper = batch.labels.tb_bits, batch.labels.mapper_bits
        self.assertTrue(bool((tb[:, 0] != tb[:, 1]).any(-1).all()))
        decoder = model.components.receiver.decoder
        llr = (mapper * 2 - 1) * 20
        bits, crc = decoder(llr)
        self.assertTrue(torch.equal(bits, tb))
        self.assertTrue(bool(crc.all()))
        for actual, expected in zip(decode_mapper_oracle(decoder, mapper), (bits, crc), strict=True):
            self.assertTrue(torch.equal(actual, expected))
        swapped, _ = decoder(llr.flip(1))
        self.assertTrue(bool((swapped != tb).any(-1).all()))
        self.assertEqual(oracle_check(model, codec), {"oracle_tb_crc": True, "bp_contract": bp20_contract()})
        with patch.object(network.outer, "forward", return_value=llr):
            result = network(batch.observation)
        self.assertTrue(torch.equal(result.tb_hat, tb))
        self.assertTrue(torch.equal(result.tb_crc, crc))

    def test_validation_counts_different_error_rates_per_ue(self):
        experiment, options = setup_b1(microbatch=2, validation_frames=2)
        model, _, network = build_training(experiment, "cpu", options)
        batch = model.generate(2, "awgn", 2.)
        wrong_tb = batch.labels.tb_bits.clone()
        wrong_tb[0, 1, 0] = 1 - wrong_tb[0, 1, 0]
        _, predicted_mapper = model.components.adapter.transmit(wrong_tb)
        errors = int((predicted_mapper[0, 1] != batch.labels.mapper_bits[0, 1]).sum())
        self.assertGreater(errors, 0)
        with patch.object(network.outer, "forward", return_value=(predicted_mapper * 2 - 1) * 20), \
                patch.object(TrainingData, "batch", return_value=batch):
            metrics = validate(TrainingData(model, options), network, options)
        ue0, ue1 = metrics["per_ue"]
        self.assertEqual((ue0["bler"], ue1["bler"], metrics["bler"]), (0., .5, .25))
        self.assertEqual((ue0["mapper_ber"], ue1["mapper_ber"], metrics["mapper_ber"]),
                         (0., errors / (2 * 1248), errors / (4 * 1248)))
        self.assertEqual(metrics["crc_failures"], 0)

    def test_train_validate_resume_and_paired_checkpoint_load(self):
        experiment, options = setup_b1(steps=1, eval_interval=1)
        two_steps = replace(options, steps=2)
        with TemporaryDirectory(dir=ROOT) as tmp:
            root = Path(tmp)
            run, full = root / "run", root / "full"
            with patch("fm_receiver.training.trainer.CodingAdapter", side_effect=AssertionError("v2 codec")):
                train(experiment, "cpu", options, run, ROOT)
                resumed = train(experiment, "cpu", two_steps, run, ROOT, resume=True)
                uninterrupted = train(experiment, "cpu", two_steps, full, ROOT)
            self.assertEqual((resumed["status"], resumed["step"]), ("completed", 2))
            metrics = resumed["validation"]
            self.assertEqual(metrics, uninterrupted["validation"])
            self.assertEqual((metrics["frames"], metrics["total_blocks"], metrics["mapper_total_bits"]),
                             (3, 6, 6 * 1248))
            self.assertEqual([(row["ue"], row["port"], row["rnti"]) for row in metrics["per_ue"]],
                             [(0, 0, 1), (1, 2, 2)])
            for row in metrics["per_ue"]:
                self.assertEqual((row["frames"], row["total_blocks"], row["mapper_total_bits"]),
                                 (3, 3, 3 * 1248))
            for key in ("block_errors", "bit_errors", "crc_failures", "mapper_bit_errors"):
                self.assertEqual(metrics[key], sum(row[key] for row in metrics["per_ue"]))
            for row in [metrics, *metrics["per_ue"]]:
                self.assertEqual(row["bler"], row["block_errors"] / row["total_blocks"])
                self.assertEqual(row["mapper_ber"], row["mapper_bit_errors"] / row["mapper_total_bits"])
            checkpoint = run / "last.pt"
            value = torch.load(checkpoint, map_location="cpu", weights_only=False)
            expected = torch.load(full / "last.pt", map_location="cpu", weights_only=False)
            for name, param in value["outer"].items():
                self.assertTrue(torch.equal(param, expected["outer"][name]), name)
            model, _, network = build_training(experiment, "cpu", options)
            self.assertEqual(value["layout_id"], model.components.adapter.layout_id)
            self.assertEqual(value["bp_contract"], bp20_contract())
            with patch("fm_receiver.receivers.registry.CodingAdapter", side_effect=AssertionError("v2 codec")):
                receiver = build_receiver("b1", model.components, checkpoint=checkpoint)
            network.outer.load_state_dict(value["outer"], strict=True)
            self.assertEqual(validate(TrainingData(model, options), receiver.network, options), metrics)
            observation = model.generate(2, "awgn", 2.).observation
            with torch.inference_mode():
                actual, expected = receiver.network.eval()(observation), network.eval()(observation)
            for key in ("llr", "tb_hat", "tb_crc"):
                self.assertTrue(torch.equal(getattr(actual, key), getattr(expected, key)))

            invalid = root / "invalid.pt"
            for changes, error in (
                ({"layout_id": "wrong"}, "layout mismatch"),
                ({"format_version": 1}, "BP20 contract mismatch"),
                ({"bp_contract": None}, "BP20 contract mismatch"),
                ({"bp_contract": value["bp_contract"] | {"num_bp_iter": 10}}, "BP20 contract mismatch"),
                ({"outer": {k: v for k, v in value["outer"].items() if k != "readout.bias"}}, "Missing key"),
            ):
                with self.subTest(changes=list(changes)), self.assertRaisesRegex((ValueError, RuntimeError), error):
                    torch.save(value | changes, invalid)
                    build_receiver("b1", model.components, checkpoint=invalid)

            testset, _, _ = load_testset(ROOT / "configs/testsets/nrx_matched_test.toml")
            testset = replace(testset, channels=("awgn",), snr_db=(2.,), frames_per_point=3, shard_frames=2)
            dataset, output = root / "data", root / "eval"
            make_testset(testset, experiment.link, dataset, "cpu", ROOT)
            rows = paired.evaluate(dataset, ["b0=b0", f"neural=b1:checkpoint={checkpoint}"],
                                   output, ROOT, device="cpu", per_frame=True)
            overall, *per_ue = [row for row in rows if row["receiver"] == "neural"]
            self.assertEqual((overall["frames"], overall["total_blocks"]), (3, 6))
            self.assertEqual([(row["ue"], row["total_blocks"]) for row in per_ue], [(0, 3), (1, 3)])
            wrong_dataset = root / "wrong-layout"
            make_testset(testset, link_v2(2, 2), wrong_dataset, "cpu", ROOT)
            with self.assertRaisesRegex(ValueError, "layout mismatch"):
                paired.evaluate(wrong_dataset, [f"neural=b1:checkpoint={checkpoint}"],
                                root / "wrong-eval", ROOT, device="cpu")

    def test_rejects_chest_readout_and_checks_the_worst_ue(self):
        experiment, options = setup_b1(overfit=True)
        model, _, network = build_training(experiment, "cpu", options)
        with self.assertRaisesRegex(ValueError, "chest_readout.*layout_version=2"):
            OuterTransformer(model.components.adapter, replace(network.outer.config, chest_readout=True))
        batch = model.generate(2, "awgn", 2.)
        llr, h, _ = network.front_llr(batch.observation)
        self.assertEqual(llr.shape, (2, 2, 1248))
        with self.assertRaisesRegex(ValueError, "chest_readout.*layout_version=2"):
            network.outer(batch.observation, h, return_chest=True)
        gate = {"block_errors": 0, "mapper_ber": .00075}
        self.assertFalse(_overfit_passed(gate | {"per_ue": [{"mapper_ber": 0.}, {"mapper_ber": .0015}]}, options))
        self.assertTrue(_overfit_passed(gate | {"per_ue": [{"mapper_ber": .001}, {"mapper_ber": .0005}]}, options))

    def test_v1_initialization_forward_and_two_step_reference(self):
        experiment, _ = load_experiment(EXPERIMENTS / "b1.toml")
        options = TrainOptions.from_experiment(experiment, "outer", 42, batch_size=2, microbatch=1,
                                               validation_frames=2)
        model, _, network = build_training(experiment, "cpu", options)
        data = TrainingData(model, options)
        state = network.outer.state_dict()
        # Same-environment CPU reference recorded on mu-link 3ccd140 before M4.
        self.assertEqual(hashlib.sha256("\n".join(state).encode()).hexdigest(),
                         "68f153b7aab815d3d4e8f26da35f0e10bf36907345df1c41ccef738abbffd009")
        self.assertEqual(digest(*(numpy(param) for param in state.values())),
                         "08ec092e5f6eaee9fc131fedc4076580d29d8089506b5ee2ca6dba843b121295")
        with torch.no_grad():
            llr, _, _ = network.eval().front_llr(data.batch(0, 0, 2, validation=True).observation)
        self.assertEqual(digest(numpy(llr)), "26fcb7474b96baf86c8342cb31218ad0dd127cf7d6262443d1d4bb1347d42a68")
        optimizer = torch.optim.AdamW(network.parameters(), lr=options.learning_rate, weight_decay=options.weight_decay)
        network.train()
        for step in range(2):
            optimizer_step(data, network, optimizer, options, step, options.microbatch)
        self.assertEqual(digest(*(numpy(param) for param in network.outer.state_dict().values())),
                         "7f888ae389fb1574b05fad6b7fee731821c5fca50866cd7c06b2bffcf8578686")
