"""Cross-layer invariants for channel, neural codec, recovery and capture ingress."""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch

from fm_receiver.config import load_experiment
from fm_receiver.runtime import prepare_cache, seed_all

from fm_receiver.e2e_model import E2EModel
from fm_receiver.training.data import TrainingData
from fm_receiver.training.stages import TrainOptions
from fm_receiver.training.trainer import _overfit_passed, build_training, oracle_check, train
from fm_receiver.hardware.capture import export_waveform, write_capture, load_observations
from fm_receiver.sionna_adapter import soft_detect

ROOT = Path(__file__).resolve().parents[1]
prepare_cache(ROOT)


class ResearchTests(unittest.TestCase):
    def setUp(self):
        seed_all(42, "cpu")
        b1, _ = load_experiment(ROOT / "configs/experiments/b1.toml")
        b2, _ = load_experiment(ROOT / "configs/experiments/b2.toml")
        self.config = replace(b1.link, runtime=replace(b1.link.runtime, device="cpu"))
        self.b1 = replace(b1, link=self.config)
        self.b2 = replace(b2, link=self.config)

    def test_tdl_power_perfect_csi_and_repeat(self):
        def once():
            seed_all(42, "cpu")
            m = E2EModel(self.config, "cpu", 42)
            batch = m.generate(8, "tdl-a", 6.)
            return m, batch
        m, a = once()
        _, b = once()
        torch.testing.assert_close(a.h_true, b.h_true, rtol=0, atol=0)
        torch.testing.assert_close(a.observation.y, b.observation.y, rtol=0, atol=0)
        energy = a.h_true.abs().square().mean((-2, -1))
        torch.testing.assert_close(energy, torch.ones_like(energy), rtol=1e-5, atol=1e-5)
        obs = replace(a.observation, y=a.observation.y-a.noise,
                      no=torch.tensor(1e-6))
        llr, _, _ = soft_detect(m.components, obs, a.h_true)
        bits, crc = m.components.receiver.decoder(llr)
        torch.testing.assert_close(bits, a.labels.tb_bits, rtol=0, atol=0)
        self.assertTrue(bool(crc.all()))
        self.assertLess(m.channel.diagnostics["max_delay_s"], m.channel.diagnostics["cp_duration_s"])

    def test_codec_oracle_erasures_and_joint_gradient(self):
        m, codec, networks = build_training(self.b2, "cpu", TrainOptions.from_experiment(self.b2, "joint", 42))
        self.assertTrue(oracle_check(m, codec)["oracle_tb_crc"])
        batch = m.generate(2, "awgn", 4.)
        llr = codec.to_code_llr((2*batch.labels.mapper_bits-1)*10)
        self.assertTrue(bool((llr[:, codec.sent:codec.sent+codec.punctured] == 0).all()))
        self.assertTrue(bool((llr[:, codec.known_zero] < 0).all()))
        loss, _, _, _ = networks.loss(batch)
        loss.backward()
        for module in (networks.outer, networks.inner):
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in module.parameters()
                                   if p.grad is not None), 0)
        # A flip prediction can recover an initially-zero punctured LLR.
        decoded, _ = networks.inner(llr, codec)
        self.assertTrue(bool((decoded[:, codec.sent:codec.sent+codec.punctured] != 0).any()))

    def test_microbatch_partition_preserves_training_inputs(self):
        options = TrainOptions.from_experiment(self.b1, "outer", 42, batch_size=4, microbatch=2)
        m, _, _ = build_training(self.b1, "cpu", options)
        data = TrainingData(m, options)
        full = data.batch(2, 0, 4)
        parts = [data.batch(2, i, 1) for i in range(4)]
        torch.testing.assert_close(torch.cat([b.observation.y for b in parts]), full.observation.y,
                                   rtol=0, atol=0)
        torch.testing.assert_close(torch.cat([b.labels.tb_bits for b in parts]), full.labels.tb_bits,
                                   rtol=0, atol=0)

    def test_overfit_requires_zero_block_errors_and_stage_mapper_threshold(self):
        for stage, experiment in (("outer", self.b1), ("decoder", self.b2), ("joint", self.b2)):
            with self.subTest(stage=stage):
                options = TrainOptions.from_experiment(experiment, stage, 42, overfit=True)
                limit = options.overfit_config.mapper_ber_max
                self.assertFalse(_overfit_passed({"block_errors": 1, "mapper_ber": 0.}, options))
                self.assertTrue(_overfit_passed({"block_errors": 0, "mapper_ber": limit}, options))
                self.assertEqual(_overfit_passed({"block_errors": 0, "mapper_ber": 2 * limit}, options),
                                 stage == "decoder")

    def test_checkpoint_resume_matches_uninterrupted_optimizer(self):
        with tempfile.TemporaryDirectory(dir=ROOT / ".cache/tmp") as directory:
            directory = Path(directory)
            options = TrainOptions.from_experiment(self.b1, "outer", 42, steps=2, batch_size=2,
                                                   microbatch=1, eval_interval=1, validation_frames=2)
            train(self.b1, "cpu", options, directory / "continuous", ROOT)
            train(self.b1, "cpu", replace(options, steps=1), directory / "resumed", ROOT)
            train(self.b1, "cpu", options, directory / "resumed", ROOT, resume=True)
            a = torch.load(directory / "continuous/last.pt", weights_only=False)
            b = torch.load(directory / "resumed/last.pt", weights_only=False)
            self.assertEqual(a["step"], b["step"])
            for key in a["outer"]:
                torch.testing.assert_close(a["outer"][key], b["outer"][key], rtol=0, atol=0)

    def test_capture_cfo_gap_and_truth_free_replay(self):
        m = E2EModel(self.config, "cpu", 42)
        batch = m.generate(3, "passthrough")
        with tempfile.TemporaryDirectory(dir=ROOT / ".cache/tmp") as directory:
            directory = Path(directory)
            iq, spec = export_waveform(m, batch, directory / "tx")
            cfo, padding = 123., 13
            iq = np.pad(iq, ((padding, 0), (0, 0)))
            iq *= np.exp(2j*np.pi*cfo*np.arange(len(iq))/spec.logical_rate_hz)[:, None]
            starts = padding + np.arange(3)*spec.frame_samples
            path = directory / "capture.h5"
            write_capture(path, iq, spec, {"actual_rx_rate_hz": spec.logical_rate_hz,
                "noise_variance_grid": 1e-6, "frequency_offset_hz": cfo, "sync_source": "synthetic"},
                np.arange(3), starts, [{"kind": "overflow", "start_sample": int(starts[1]),
                                       "num_samples": 1}])
            # Deleting all labels cannot affect inference.
            (directory / "tx/labels.npz").unlink()
            observation, quality = load_observations(path, spec)
            self.assertEqual(observation.frame_ids.tolist(), [0, 2])
            self.assertEqual(len(quality["rejected"]), 1)
            torch.testing.assert_close(observation.y, batch.tx_grid[[0, 2]], rtol=1e-5, atol=1e-5)
            result = m.receiver(observation)
            torch.testing.assert_close(result.tb_hat, batch.labels.tb_bits[[0, 2]], rtol=0, atol=0)
            self.assertTrue(bool(result.tb_crc.all()))
            with self.assertRaises(ValueError):
                load_observations(path, replace(spec, layout_id="wrong"))

    def test_capture_resampling_retains_frame_alignment_and_crc(self):
        from scipy.signal import resample_poly
        m = E2EModel(self.config, "cpu", 42)
        batch = m.generate(4, "passthrough")
        with tempfile.TemporaryDirectory(dir=ROOT / ".cache/tmp") as directory:
            directory = Path(directory)
            iq, spec = export_waveform(m, batch, directory / "tx")
            logical = np.pad(iq, ((48, 48), (0, 0)))
            for up, down in [(2, 1), (4, 3), (32, 3)]:
                with self.subTest(rate_ratio=(up, down)):
                    raw = resample_poly(logical, up, down, axis=0).astype(np.complex64)
                    starts = np.rint((48 + np.arange(4) * spec.frame_samples) * up / down).astype(np.int64)
                    path = directory / f"rx-{up}-{down}.h5"
                    write_capture(path, raw, spec,
                                  {"actual_rx_rate_hz": spec.logical_rate_hz * up / down,
                                   "noise_variance_grid": 1e-6, "sync_source": "synthetic"},
                                  np.arange(4), starts)
                    obs, quality = load_observations(path, spec)
                    self.assertEqual(obs.frame_ids.tolist(), [0, 1, 2, 3])
                    self.assertEqual(quality["resampling"], [down, up])
                    result = m.receiver(obs)
                    torch.testing.assert_close(result.tb_hat, batch.labels.tb_bits, rtol=0, atol=0)
                    self.assertTrue(bool(result.tb_crc.all()))

    def test_capture_rejects_bad_indices_and_retains_generated_events(self):
        from fm_receiver.hardware.capture import WaveformSpec
        spec = WaveformSpec("example", 720000., 48, (4,) * 14, 15000.)
        iq = np.zeros((spec.frame_samples * 2, 1), dtype=np.complex64)
        metadata = {"actual_rx_rate_hz": 720000., "noise_variance_grid": 1., "sync_source": "provided"}
        with tempfile.TemporaryDirectory(dir=ROOT / ".cache/tmp") as directory:
            path = Path(directory) / "rx.h5"
            for ids, starts in [([.5], [0]), ([0, 0], [0, 728]), ([0, 1], [728, 0])]:
                with self.assertRaises(ValueError):
                    write_capture(path, iq, spec, metadata, ids, starts)
            with self.assertRaises(ValueError):
                write_capture(path, iq, spec, {**metadata, "actual_rx_rate_hz": 480000.}, [0], [0])
            events = ({"kind": "gap", "start_sample": 0, "num_samples": 1} for _ in range(1))
            write_capture(path, iq, spec, metadata, [0, 1], [0, 728], events)
            obs, quality = load_observations(path, spec)
            self.assertEqual(obs.frame_ids.tolist(), [1])
            self.assertEqual(quality["rejected"][0]["frame_id"], 0)
