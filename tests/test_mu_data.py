"""CPU acceptance tests for M2 channel generation and dataset exports."""

from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from sionna.phy.ofdm import OFDMDemodulator, OFDMModulator

from fm_receiver.config import load_experiment, load_testset
from fm_receiver.data import datasets, shards
from fm_receiver.data.export import export_samples
from fm_receiver.data.schema import ObservationBatch
from fm_receiver.e2e_model import E2EModel
from fm_receiver.runtime import seed_all
from fm_receiver.training.data import TrainingData
from fm_receiver.training.stages import TrainOptions

from .test_mu_link import ROOT, TOPOLOGIES, link_v2


def mix(tx_grid, channel):
    return (channel[..., 0, :, :] * tx_grid[:, None, None, :, 0, :, :]).sum(dim=3)


class MuChannelTests(unittest.TestCase):
    def setUp(self):
        seed_all(42, "cpu")

    @torch.inference_mode()
    def test_passthrough_loopback_and_oracle_for_all_topologies(self):
        for users, antennas in TOPOLOGIES:
            with self.subTest(users=users, antennas=antennas):
                model = E2EModel(link_v2(users, antennas), "cpu", 42)
                batch = model.generate(3, "passthrough")
                obs, labels = batch.observation, batch.labels
                self.assertEqual(labels.tb_bits.shape, (3, users, 848))
                self.assertEqual(labels.mapper_bits.shape, (3, users, 1248))
                self.assertEqual(batch.tx_grid.shape, (3, users, 1, 14, 48))
                self.assertEqual(batch.h_true.shape, (3, 1, antennas, users, 1, 14, 48))
                self.assertEqual(obs.y.shape, (3, 1, antennas, 14, 48))
                torch.testing.assert_close(obs.no, torch.full((3,), 1e-6), rtol=0, atol=0)
                torch.testing.assert_close(obs.y, mix(batch.tx_grid, batch.h_true), rtol=0, atol=0)
                self.assertEqual(batch.noise.count_nonzero(), 0)
                h = batch.h_true[0, 0, :, :, 0, 0, 0]
                torch.testing.assert_close(h.abs(), torch.ones_like(h.real), rtol=0, atol=0)
                if antennas >= users:
                    torch.testing.assert_close(h.H @ h, antennas * torch.eye(users, dtype=h.dtype),
                                               rtol=0, atol=0)
                else:
                    torch.testing.assert_close(h, torch.ones_like(h), rtol=0, atol=0)
                adapter = model.components.adapter
                adapter.validate_mapping(labels.mapper_bits, batch.tx_grid)
                oracle_llr = 40 * labels.mapper_bits - 20
                tb, crc = model.receiver.decoder(oracle_llr)
                self.assertTrue(torch.equal(tb, labels.tb_bits))
                self.assertEqual(crc.shape, (3, users))
                self.assertEqual(crc.numel(), 3 * users)
                self.assertTrue(bool(crc.all()))
                if users == 2:
                    self.assertTrue(bool((labels.tb_bits[:, 0] != labels.tb_bits[:, 1]).any(-1).all()))
                    swapped, _ = model.receiver.decoder(oracle_llr.flip(1))
                    self.assertTrue(bool((swapped != labels.tb_bits).any(-1).all()))
                    with self.assertRaises(AssertionError):
                        adapter.validate_mapping(labels.mapper_bits.flip(1), batch.tx_grid)

                rg = adapter.resource_grid
                mod = OFDMModulator(rg.cyclic_prefix_length, precision="single", device="cpu")
                demod = OFDMDemodulator(rg.fft_size, l_min=0, cyclic_prefix_length=rg.cyclic_prefix_length,
                                        precision="single", device="cpu")
                grid = demod(mod(batch.tx_grid))
                for ue in range(users):
                    torch.testing.assert_close(grid[:, ue], batch.tx_grid[:, ue], rtol=1e-5, atol=1e-6)
                for y in (obs.y, mix(grid, batch.h_true)):
                    decoded = model.receiver(replace(obs, y=y))
                    self.assertEqual(decoded.tb_hat.shape, labels.tb_bits.shape)
                    self.assertEqual(decoded.llr.shape, labels.mapper_bits.shape)
                    self.assertTrue(bool(torch.isfinite(decoded.llr).all()))
                    if antennas >= users:
                        self.assertTrue(torch.equal(decoded.tb_hat, labels.tb_bits))
                        self.assertTrue(bool(decoded.tb_crc.all()))

    @torch.inference_mode()
    def test_tdl_power_delays_and_single_noise_draw(self):
        model = E2EModel(link_v2(2, 4), "cpu", 42)
        for scenario in ("awgn", "tdl-a", "double-tdl"):
            with self.subTest(scenario=scenario):
                batch = model.generate(12, scenario, 4.)
                obs, h = batch.observation, batch.h_true
                residual = obs.y - mix(batch.tx_grid, h)
                self.assertTrue(torch.equal(residual, batch.noise))
                for component in (residual.real, residual.imag):
                    self.assertAlmostEqual(float(component.var() / (obs.no[0] / 2)), 1., delta=.04)
                power = h.abs().square().mean(dim=(1, 2, 4, 5, 6))
                torch.testing.assert_close(power, torch.ones_like(power), rtol=2e-6, atol=0)
                if scenario != "awgn":
                    self.assertTrue(bool((h[:, :, :, 0] != h[:, :, :, 1]).flatten(1).any(1).all()))
                    diagnostic = model.channel.diagnostics
                    self.assertEqual(len(diagnostic["max_delay_s_per_ue"]), 2)
                    for delay in diagnostic["max_delay_s_per_ue"]:
                        self.assertLess(delay, diagnostic["cp_duration_s"])
        simo = E2EModel(link_v2(1, 4), "cpu", 42)
        simo.next_frame_id = 24
        batch = simo.generate(12, "double-tdl", 4.)
        torch.testing.assert_close(batch.h_true, h[:, :, :, :1], rtol=0, atol=0)
        self.assertEqual(len(simo.channel.diagnostics["max_delay_s_per_ue"]), 1)
        config = link_v2(2, 4)
        invalid = E2EModel(replace(config, tdl=replace(config.tdl, delay_spread_s=10e-6)), "cpu", 42)
        with self.assertRaisesRegex(ValueError, "UE 1.*exceeds CP"):
            invalid.generate(1, "tdl-a", 4.)

    @torch.inference_mode()
    def test_coordinate_replay_independent_of_batch_splits(self):
        model = E2EModel(link_v2(2, 4), "cpu", 42)
        for scenario in ("passthrough", "awgn", "tdl-a", "double-tdl"):
            with self.subTest(scenario=scenario):
                def generate(sizes):
                    model.next_frame_id = 73
                    return [model.generate(size, scenario, 4., data_seed=100) for size in sizes]

                def fields(batch):
                    return (batch.observation.frame_ids, batch.observation.y, batch.observation.no,
                            batch.labels.tb_bits, batch.labels.mapper_bits, batch.tx_grid, batch.noise, batch.h_true)

                whole, = generate([6])
                for sizes in ([2, 1, 3], [6]):
                    for truth, parts in zip(fields(whole), zip(*(fields(b) for b in generate(sizes))), strict=True):
                        self.assertTrue(torch.equal(truth, torch.cat(parts)))


class MuDatasetTests(unittest.TestCase):
    def test_byte_exact_restart_and_identity_guards(self):
        testset, _, _ = load_testset(ROOT / "configs/testsets/nrx_matched_test.toml")
        testset = replace(testset, channels=("double-tdl",), snr_db=(4.,),
                          frames_per_point=7, batch_size=2, shard_frames=4)
        config = link_v2(2, 4)
        with TemporaryDirectory() as temporary:
            full, resumed = (Path(temporary) / name for name in ("full", "resumed"))
            manifest = datasets.make_testset(testset, config, full, "cpu", ROOT)
            self.assertEqual(manifest["schema_version"], 2)
            self.assertEqual((manifest["layout_version"], manifest["num_tx"], manifest["num_rx_ant"]), (2, 2, 4))
            self.assertEqual([(ue["port"], ue["n_rnti"]) for ue in manifest["ue_table"]], [(0, 1), (2, 2)])
            self.assertEqual(manifest["layout_id"], manifest["identity"]["layout"]["layout_id"])
            channel = manifest["identity"]["channel_model"]
            self.assertEqual([link["profile"] for link in channel["double_tdl"]], ["B", "C"])
            np.testing.assert_allclose([link["speed_mps"] for link in channel["double_tdl"]], [34.29, 8.57],
                                       atol=.03, rtol=0)
            self.assertIn("seed_strategy", channel)
            write = datasets._write_shard

            def interrupted(*args):
                entry = write(*args)
                if args[2]["observations"] == "000001.obs.npz":
                    raise RuntimeError("uncommitted shard")
                return entry

            with patch.object(datasets, "_write_shard", side_effect=interrupted):
                with self.assertRaisesRegex(RuntimeError, "uncommitted shard"):
                    datasets.make_testset(testset, config, resumed, "cpu", ROOT)
            self.assertEqual(shards.read_json(resumed / "manifest.json")["exported_frames"], 4)
            datasets.make_testset(testset, config, resumed, "cpu", ROOT)
            for path in full.iterdir():
                self.assertEqual(path.read_bytes(), (resumed / path.name).read_bytes(), path.name)
            self.assertEqual(shards.read_manifest(resumed), manifest)
            for changed in (replace(config, tdl=replace(config.tdl, speed_mps=6.)),
                            replace(config, system=replace(config.system, n_rntis=(2, 1)),
                                    dmrs=replace(config.dmrs, ports=(2, 0))),
                            link_v2(2, 2)):
                with self.assertRaisesRegex(ValueError, "restart identity"):
                    datasets.make_testset(testset, changed, resumed, "cpu", ROOT)
            with patch("fm_receiver.channels.AWGN_MU_RULE", "different deterministic H"):
                with self.assertRaisesRegex(ValueError, "restart identity"):
                    datasets.make_testset(testset, config, resumed, "cpu", ROOT)
            manifest["ue_table"] = manifest["ue_table"][::-1]
            shards.write_json(resumed / "manifest.json", manifest)
            with self.assertRaisesRegex(ValueError, "layout identity"):
                shards.read_manifest(resumed)

    def test_training_slices_and_mixed_noise_prediction_replay(self):
        experiment, _ = load_experiment(ROOT / "configs/experiments/b1.toml")
        training = experiment.training
        stage = training.stages["outer"]
        stage = replace(stage, batch_size=2, microbatch=1, validation_frames=4,
                        data=replace(stage.data, channels=("awgn",), channel_weights=(1.,)))
        config = link_v2(2, 4)
        experiment = replace(experiment, link=config, training=replace(training, stages={"outer": stage}))
        seed_all(42, "cpu")
        model = E2EModel(config, "cpu", 42)
        options = TrainOptions.for_data(experiment, "outer", 42)
        stream = TrainingData(model, options)
        whole = stream.batch(0, 0, 2, validation=True)
        split = TrainingData(model, options).batch(0, 1, 1, validation=True)
        self.assertTrue(torch.equal(whole.h_true[1:], split.h_true))
        self.assertTrue(torch.equal(whole.observation.no[1:], split.observation.no))
        self.assertTrue(torch.equal(whole.observation.y[1:], split.observation.y))
        other = stream.batch(0, 2, 2, validation=True)
        self.assertNotEqual(whole.observation.no[0], other.observation.no[0])

        with TemporaryDirectory() as temporary:
            output = Path(temporary)
            datasets.export_training(experiment, "outer", 42, "validation", output, "cpu", ROOT, shard_frames=4)
            reader = shards.Reader(output)
            obs, truth = reader.fetch(0, 4)
            self.assertEqual(obs["y"].shape, (4, 1, 4, 14, 48))
            self.assertEqual(obs["no"].dtype, np.float32)
            np.testing.assert_array_equal(obs["no"], torch.cat([whole.observation.no, other.observation.no]).numpy())
            self.assertEqual(truth["tb_bits"].shape, (4, 2, 848))
            self.assertEqual(truth["mapper_bits"].shape, (4, 2, 1248))
            layout = reader.manifest["layout"]
            layout_id = reader.manifest["layout_id"]
            batch = ObservationBatch(torch.from_numpy(obs["frame_ids"]), torch.from_numpy(obs["y"]),
                                     torch.from_numpy(obs["no"]), layout_id)
            with torch.inference_mode():
                llr = model.receiver(batch).llr
                for i in range(4):
                    single = ObservationBatch(batch.frame_ids[i:i+1], batch.y[i:i+1], batch.no[i], layout_id)
                    torch.testing.assert_close(llr[i:i+1], model.receiver(single).llr, rtol=1e-5, atol=1e-4)
                prediction = output / "llr.npz"
                oracle_llr = truth["mapper_bits"].astype(np.float32) * 40 - 20
                shards.save_npz(prediction, frame_ids=obs["frame_ids"], layout_id=np.asarray(layout_id), llr=oracle_llr)
                saved = shards.predictions(prediction, obs["frame_ids"], layout, layout_id)
                decoded, crc = model.receiver.decoder(torch.from_numpy(saved["llr"]))
                np.testing.assert_array_equal(decoded.numpy(), truth["tb_bits"])
                self.assertTrue(bool(crc.all()))
                with self.assertRaisesRegex(ValueError, "match observations"):
                    shards.predictions(prediction, obs["frame_ids"][::-1], layout, layout_id)
                shards.save_npz(prediction, frame_ids=obs["frame_ids"], layout_id=np.asarray(layout_id),
                                llr=oracle_llr[:, :1])
                with self.assertRaisesRegex(ValueError, "float32 LLR"):
                    shards.predictions(prediction, obs["frame_ids"], layout, layout_id)

    def test_sample_export_replays_two_users(self):
        config = link_v2(2, 4)
        config = replace(config, samples=replace(config.samples, num_frames=3),
                         link_check=replace(config.link_check, channel="double-tdl", batch_size=2))
        with TemporaryDirectory() as temporary:
            output = Path(temporary) / "samples"
            checks = export_samples(config, "cpu", output, log=lambda _: None)
            self.assertTrue(checks["saved_observation_replay"])
            meta = shards.read_json(output / "samples.json")
            self.assertEqual(meta["schema_version"], 2)
            self.assertEqual(meta["fields"]["pilot_grid"]["shape"], [2, 1, 14, 48])
            self.assertEqual(meta["fields"]["llr"]["shape"], [3, 2, 1248])


class NrxMuProbeTests(unittest.TestCase):
    def test_pinned_tf_layout_and_grid_demapper(self):
        result = subprocess.run([sys.executable, str(ROOT / "scripts/nrx_mu_probe.py"),
                                 "--mcs", "9", "--mcs", "16", "--mcs", "22"],
                                cwd=ROOT, env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"},
                                capture_output=True, text=True, timeout=180)
        if result.returncode == 77:
            self.skipTest(result.stderr.strip())
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        for users in (1, 2):
            self.assertIn(f"NRX ({users}, 4)", result.stdout)
            for mcs, coded_bits in ((16, 2496), (22, 3744)):
                self.assertIn(f"NRX MCS {mcs} ({users}, 4)", result.stdout)
                self.assertIn(f"marker [2,{users},{coded_bits}]", result.stdout)
