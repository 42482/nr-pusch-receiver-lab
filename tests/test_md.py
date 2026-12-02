"""CPU conformance and training tests for the model-driven PUSCH receivers."""

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from fm_receiver.builders import build_classical_receiver
from fm_receiver.config import MdModelConfig, load_experiment, load_testset
from fm_receiver.data import shards
from fm_receiver.data.datasets import make_testset
from fm_receiver.e2e_model import E2EModel
from fm_receiver.evaluation.paired import evaluate
from fm_receiver.models.md import MdReceiver
from fm_receiver.receivers.registry import build_receiver, parse_receiver
from fm_receiver.training import trainer
from fm_receiver.training.stages import TrainOptions
from scripts.check_md_training import check_md_training, main as check_md_cli

from .test_mu_link import ROOT, link_v2


VARIANTS = ("cal", "pdp", "cnn")
PARAMETERS = {"cal": 336, "pdp": 400, "cnn": 1731}
EXPERIMENTS = ROOT / "configs/experiments"


def md_experiment(variant, users):
    return load_experiment(EXPERIMENTS / f"md_{variant}_u{users}r4.toml")[0]


def md_receiver(model, variant, **kwargs):
    return MdReceiver(model.components, MdModelConfig(variant), **kwargs)


def data_values(adapter, values):
    symbols, carriers = adapter.data_re_indices.unbind(-1)
    indices = symbols * adapter.resource_grid.fft_size + carriers
    grid = values[:, 0, :, :, 0].flatten(-2)
    return grid.gather(-1, indices.expand(*grid.shape[:2], -1, -1))


def history(path):
    return [json.loads(row) for row in (path / "history.jsonl").read_text().splitlines()]


class MdReceiverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)

    def test_linear_detector_gradients_and_initialized_llr_agree_with_b0(self):
        for users in (1, 2):
            with self.subTest(users=users):
                model = E2EModel(link_v2(users, 4), "cpu", 42)
                batch = model.generate(3, "tdl-a", 2., data_seed=9_223)
                observation = replace(batch.observation, no=torch.tensor([.25, .5, .75]))
                no = observation.no[:, None, None]
                cal, cnn = (md_receiver(model, variant) for variant in ("cal", "cnn"))
                h, err = model.receiver.channel_estimator(observation.y, no)
                h, err = h.detach().requires_grad_(), err.detach().requires_grad_()
                raw = cal.detector(observation.y, h, err, no)
                for grad in torch.autograd.grad(raw.square().mean(), (h, err)):
                    self.assertTrue(torch.isfinite(grad).all())
                    self.assertTrue(grad.ne(0).any())
                baseline = model.receiver(observation)
                for rx in (cal, cnn):
                    self.assertEqual(sum(p.numel() for p in rx.parameters()), PARAMETERS[rx.config.variant])
                    logits, estimate, variance = rx(observation)
                    self.assertEqual(estimate.shape, (3, 1, 4, users, 1, 14, 48))
                    self.assertEqual(variance.shape, estimate.shape)
                    self.assertEqual(logits.shape, (3, users, 1248))
                    # Both initialized calibration multipliers are exactly one in float32.
                    torch.testing.assert_close(logits, baseline.llr, rtol=0, atol=0)
                    torch.testing.assert_close(estimate, baseline.h_hat, rtol=0, atol=0)
                    torch.testing.assert_close(variance, baseline.err_var.expand_as(variance), rtol=0, atol=0)
                features = cnn.cnn.pilot_features
                active = batch.tx_grid[0, :, 0].ne(0) & model.components.adapter.type_grid[:, 0].eq(1)
                self.assertTrue(torch.equal(features[:, 0].bool(), active))
                for feature, expected in zip(features[:, 1:].unbind(1), (0., 1., 0., 1.), strict=True):
                    self.assertTrue(feature[active].eq(expected).all())

    @torch.no_grad()
    def test_cdm_observations_and_noise_match_sionna_ls(self):
        for users in (1, 2):
            with self.subTest(users=users):
                model = E2EModel(link_v2(users, 4), "cpu", 42)
                adapter = model.components.adapter
                batch = model.generate(3, "tdl-a", -3., data_seed=385)
                obs = replace(batch.observation, no=torch.tensor([.25, .5, 1.]))
                pdp = md_receiver(model, "pdp").pdp
                z, variance = pdp.pilot_observations(obs)
                self.assertEqual(z.shape, (3, 1, 4, users, 12))
                torch.testing.assert_close(pdp.pilots.abs().square(), torch.full_like(pdp.pilots.real, 2.),
                                           atol=2e-7, rtol=0)
                torch.testing.assert_close(variance.float(), obs.no[:, None, None].expand_as(variance) / 4,
                                           atol=0, rtol=2e-7)
                dmrs = torch.stack([grid.eq(1).nonzero() for grid in adapter.type_grid[:, 0]])
                sy, sc = dmrs.unbind(-1)
                y_pilots = obs.y[..., sy, sc].unsqueeze(-2)
                h_ls, err_ls = model.receiver.channel_estimator.estimate_at_pilot_locations(
                    y_pilots, obs.no[:, None, None])
                active = adapter.resource_grid.pilot_pattern.pilots[:, 0].ne(0)
                for ue in range(users):
                    duplicated = h_ls[:, :, :, ue, 0, active[ue]].reshape(3, 1, 4, 12, 2)
                    torch.testing.assert_close(duplicated, z[:, :, :, ue, :, None].expand_as(duplicated),
                                               atol=2e-7, rtol=1e-6)
                    reference = err_ls[:, 0, 0, ue, 0, active[ue]].reshape(3, 12, 2)
                    torch.testing.assert_close(variance[:, ue, :, None].float().expand_as(reference), reference,
                                               atol=0, rtol=2e-7)

    @torch.no_grad()
    def test_pdp_init_sionna_comparison_and_static_channel_denoising(self):
        for users in (1, 2):
            with self.subTest(users=users):
                model = E2EModel(link_v2(users, 4), "cpu", 42)
                components = model.components
                pdp = md_receiver(model, "pdp")
                frozen = md_receiver(model, "pdp-init")
                self.assertEqual(sum(p.numel() for p in pdp.parameters()), PARAMETERS["pdp"])
                self.assertFalse(any(p.requires_grad for p in frozen.parameters()))
                torch.testing.assert_close(frozen.pdp.power(), torch.full((64,), 1 / 64, dtype=torch.float64),
                                           atol=0, rtol=0)
                observation = model.generate(16, "tdl-a", 2., data_seed=50_000_000).observation
                robust = build_classical_receiver(components, "lmmse-robust", "lmmse").channel_estimator
                reference_h, reference_err = robust(observation.y, observation.no[:, None, None])
                h, err = frozen.estimate(observation)
                self.assertTrue(torch.equal(h, h[..., :1, :].expand_as(h)))
                self.assertTrue(torch.equal(err, err[..., :1, :].expand_as(err)))
                for actual, expected in zip(pdp.estimate(observation), (h, err), strict=True):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                delta_h = data_values(components.adapter, h - reference_h).abs()
                delta_var = data_values(components.adapter, err - reference_err).abs()

                # No time variation; two tones at known delay-grid points.
                batch = model.generate(16, "awgn", 4., data_seed=27_501)
                profile = .9 * pdp.pdp.delay_basis[:, 0] + (.2 + .3j) * pdp.pdp.delay_basis[:, 5]
                target = batch.h_true * profile.to(batch.h_true.dtype)
                y = model.channel.apply_ofdm(batch.tx_grid, target) + batch.noise
                obs = replace(batch.observation, y=y)
                h_ls, _ = md_receiver(model, "cal").estimate(obs)
                h_pdp, _ = pdp.estimate(obs)
                mse_ls, mse_pdp = [data_values(components.adapter, estimate - target).abs().square().mean().item()
                                   for estimate in (h_ls, h_pdp)]
                self.assertLess(mse_pdp, .8 * mse_ls)
                print(f"MD-PDP-init u{users}r4 vs Sionna f-t (16 TDL-A frames, 2 dB): "
                      f"h RMSE={delta_h.square().mean().sqrt():.8g}, max={delta_h.max():.8g}; "
                      f"variance MAE={delta_var.mean():.8g}, max={delta_var.max():.8g}; "
                      f"static channel MSE LS={mse_ls:.8g}, MD-PDP={mse_pdp:.8g}", flush=True)

    @torch.no_grad()
    def test_noiseless_mapper_sign_and_per_re_scaling(self):
        for users in (1, 2):
            with self.subTest(users=users):
                model = E2EModel(link_v2(users, 4), "cpu", 42)
                batch = model.generate(3, "passthrough", data_seed=72_914)
                for variant in (*VARIANTS, "pdp-init"):
                    md = md_receiver(model, variant)
                    llr, _, _ = md(batch.observation)
                    self.assertTrue(torch.equal(llr.gt(0), batch.labels.mapper_bits.bool()))
                    bits, crc = model.receiver.decoder(llr)
                    self.assertTrue(torch.equal(bits, batch.labels.tb_bits))
                    self.assertTrue(crc.all())
                cal = md_receiver(model, "cal")
                llr, _, _ = cal(batch.observation)
                calibration = cal.calibration
                calibration.llr_logits.copy_(torch.linspace(-1, 1, 168).reshape(12, 14))
                scaled, _, _ = cal(batch.observation)
                sy, sc = model.components.adapter.data_re_indices.unbind(-1)
                expected = calibration.llr_scale()[sy, sc].repeat_interleave(2, dim=-1)
                torch.testing.assert_close(scaled, llr * expected, rtol=0, atol=0)

    def test_ill_conditioned_estimates_outputs_and_gradients_are_finite(self):
        model = E2EModel(link_v2(2, 4), "cpu", 42)
        batch = model.generate(2, "passthrough", data_seed=997)
        # Nearly zero noise, an exactly erased frame and a rank-one MU channel.
        h = batch.h_true[:, :, :, :1].expand_as(batch.h_true).clone()
        h[0] = 0
        y = model.channel.apply_ofdm(batch.tx_grid, h)
        obs = replace(batch.observation, y=y, no=torch.full((2,), 1e-10))
        for variant in VARIANTS:
            with self.subTest(variant=variant):
                rx = md_receiver(model, variant)
                llr, h_hat, err = rx(obs)
                for tensor in (llr, h_hat, err):
                    self.assertTrue(torch.isfinite(tensor).all())
                self.assertTrue(err.ge(0).all())
                self.assertTrue(llr[0].eq(0).all())
                binary_cross_entropy_with_logits(llr, batch.labels.mapper_bits).backward()
                for name, param in rx.named_parameters():
                    self.assertIsNotNone(param.grad, name)
                    self.assertTrue(torch.isfinite(param.grad).all(), name)


class MdTrainingTests(unittest.TestCase):
    def setUp(self):
        cache = ROOT / ".cache/tmp"
        cache.mkdir(parents=True, exist_ok=True)
        temporary = TemporaryDirectory(dir=cache, prefix="md-test-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.enterContext(redirect_stdout(StringIO()))

    def test_configs_and_fixture_all_six_at_200_steps(self):
        for users in (1, 2):
            b1, _ = load_experiment(EXPERIMENTS / f"b1_mu_u{users}r4.toml")
            for variant in VARIANTS:
                with self.subTest(users=users, variant=variant):
                    exp = md_experiment(variant, users)
                    formal = TrainOptions.from_experiment(exp, "md", 42)
                    self.assertEqual(formal.data, b1.training.stages["outer"].data)
                    self.assertEqual((formal.steps, formal.batch_size, formal.microbatch, formal.eval_interval,
                                      formal.validation_frames, formal.patience, formal.max_hours,
                                      formal.learning_rate, formal.weight_decay, formal.gradient_clip),
                                     (40000, 16, 4, 250, 4096, 161, 12., 1e-3, 0., 1.))
                    self.assertEqual((formal.overfit_config.frames, formal.overfit_config.max_steps), (64, 200))
                    exp = replace(exp, training=replace(exp.training,
                                  overfit=replace(exp.training.overfit, frames=2)))
                    options = TrainOptions.from_experiment(exp, "md", 42, overfit=True, batch_size=2, microbatch=2)
                    path = self.root / exp.label
                    result = trainer.train(exp, "cpu", options, path, ROOT)
                    self.assertEqual((result["status"], result["step"]), ("completed", 200))
                    self.assertTrue(result["overfit_passed"])
                    self.assertFalse(result["formal_training"])
                    self.assertEqual([entry["step"] for entry in history(path)], [0, 200])
                    for name in ("initial", "final"):
                        record = result["md_fixture"][name]
                        self.assertTrue(all(record["finite"].values()))
                        self.assertTrue(record["gradients"]["finite"])
                        self.assertTrue(record["gradients"]["nonzero"])
                        self.assertEqual(len(record["per_ue"]), users)
                        for ue in record["per_ue"]:
                            self.assertEqual((ue["mapper_bit_errors"], ue["block_errors"], ue["crc_failures"]),
                                             (0, 0, 0))
                    _, _, initial = trainer.build_training(exp, "cpu", options)
                    final = torch.load(path / "last.pt", map_location="cpu", weights_only=False)["md"]
                    self.assertTrue(any(not torch.equal(value, final[key]) for key, value in initial.md.state_dict().items()))

    def test_fixture_fails_on_crc_even_when_mapper_and_tb_are_correct(self):
        exp = md_experiment("cal", 2)
        exp = replace(exp, training=replace(exp.training,
                      overfit=replace(exp.training.overfit, frames=2, max_steps=1)))
        options = TrainOptions.from_experiment(exp, "md", 42, overfit=True, batch_size=2, microbatch=2)
        validate = trainer.validate

        def fail_crc(*args):
            result = validate(*args)
            result["per_ue"][1]["crc_failures"] = 1
            return result

        with patch.object(trainer, "validate", side_effect=fail_crc):
            result = trainer.train(exp, "cpu", options, self.root / "bad-crc", ROOT)
        saved = shards.read_json(self.root / "bad-crc/manifest.json")
        self.assertEqual((result["status"], result["step"], saved["overfit_passed"]), ("overfit_failed", 1, False))

    def test_training_resume_and_registry_evaluation(self):
        exp = md_experiment("pdp", 2)
        options = TrainOptions.from_experiment(exp, "md", 42, steps=1, batch_size=2, microbatch=1,
                                               validation_frames=3, eval_interval=1, patience=1)
        split, full = self.root / "split", self.root / "full"
        step = trainer.optimizer_step

        def check_first_step(*args):
            if args[-2] == 0:
                self.assertEqual([entry["step"] for entry in history(split)], [0])
            return step(*args)

        with patch.object(trainer, "_write_md_history", side_effect=OSError("interrupted history write")):
            with self.assertRaisesRegex(OSError, "interrupted history write"):
                trainer.train(exp, "cpu", options, split, ROOT)
        self.assertFalse((split / "history.jsonl").exists())
        checkpoint = torch.load(split / "last.pt", map_location="cpu", weights_only=False)
        self.assertEqual(checkpoint["initial_validation"]["step"], 0)
        with patch.object(trainer, "optimizer_step", side_effect=check_first_step):
            trainer.train(exp, "cpu", options, split, ROOT, resume=True)
        options = replace(options, steps=2)
        resumed = trainer.train(exp, "cpu", options, split, ROOT, resume=True)
        uninterrupted = trainer.train(exp, "cpu", options, full, ROOT)
        self.assertEqual([entry["step"] for entry in history(split)], [0, 1, 2])
        self.assertEqual(resumed["validation"], uninterrupted["validation"])
        self.assertEqual(resumed["kbest_validation"], uninterrupted["kbest_validation"])
        self.assertIn("llr_saturation_rate", resumed["kbest_validation"])
        self.assertEqual(resumed["kbest_validation"]["llr_scale"], 1.)
        self.assertGreater(resumed["validation"]["channel_mse_data_re"], 0.)
        stats = resumed["pdp"]
        pdp = shards.load_npz(shards.verify_file(split, stats["path"], stats["sha256"]))
        self.assertEqual(pdp["R_f"].shape, (48, 48))
        self.assertAlmostEqual(float(pdp["power"].sum()), 1.)
        self.assertAlmostEqual(stats["delay_mean_s"], float(pdp["power"] @ pdp["delays_s"]))
        self.assertGreater(stats["delay_second_moment_s2"], 0.)
        last = split / "last.pt"
        state, expected = [torch.load(path / "last.pt", map_location="cpu", weights_only=False)["md"]
                           for path in (split, full)]
        for name in state:
            self.assertTrue(torch.equal(state[name], expected[name]), name)
        digest = shards.sha256(last)
        self.assertEqual(resumed["last_checkpoint_sha256"], digest)
        testset, config, _ = load_testset(ROOT / "configs/testsets/mu_u2r4_test.toml")
        testset = replace(testset, frames_per_point=2, batch_size=2, shard_frames=2,
                          channels=("tdl-a",), snr_db=(2.,))
        dataset = self.root / "data"
        make_testset(testset, config, dataset, "cpu", ROOT)
        output = self.root / "evaluation"
        specs = [f"train-{det}=md:variant=pdp,det={det},checkpoint={last}" for det in ("lmmse", "kbest")]
        specs.append("init=md:variant=pdp-init,det=lmmse")
        self.assertEqual(len(evaluate(dataset, specs, output, ROOT, device="cpu", per_frame=True)), 9)
        records = shards.read_json(output / "manifest.json")["identity"]["receivers"]
        for det in ("lmmse", "kbest"):
            self.assertEqual(records[f"train-{det}"], {"kind": "md", "variant": "pdp", "det": det, "sha256": digest})
        self.assertEqual(records["init"], {"kind": "md", "variant": "pdp-init", "det": "lmmse", "sha256": None})
        model = E2EModel(config, "cpu", 42)
        rx = build_receiver("md", model.components, variant="pdp", det="kbest", checkpoint=last)
        obs = model.generate(1, "awgn", 3., data_seed=91_221).observation
        llr = rx(obs).llr
        with torch.no_grad():
            rx.network.md.calibration.llr_logits.fill_(10.)
        self.assertTrue(torch.equal(llr, rx(obs).llr))
        self.assertFalse(any(p.requires_grad for p in rx.network.parameters()))
        with self.assertRaisesRegex(ValueError, "variant"):
            build_receiver("md", model.components, variant="cal", det="lmmse", checkpoint=last)
        with self.assertRaisesRegex(ValueError, "SHA256|changed"):
            build_receiver("md", model.components, variant="pdp", det="lmmse", checkpoint=last,
                           checkpoint_sha256="0" * 64)
        with self.assertRaisesRegex(ValueError, "without a checkpoint"):
            parse_receiver(f"bad=md:variant=pdp-init,det=lmmse,checkpoint={last}")

    def test_training_checker_bce_and_checkpoint_identity(self):
        exp = md_experiment("cal", 1)
        options = TrainOptions.from_experiment(exp, "md", 42, steps=1, batch_size=2, microbatch=2,
                                               validation_frames=2, eval_interval=1)
        path = self.root / "formal"
        manifest = trainer.train(exp, "cpu", options, path, ROOT)
        checkpoint = torch.load(path / "last.pt", map_location="cpu", weights_only=False)
        rows = history(path)
        # Exercise the formal artifact contract without optimizing 40,000 times.
        rows[-1]["step"] = checkpoint["validation"]["step"] = checkpoint["step"] = manifest["step"] = 40000
        initial = rows[0]["mapper_bce"]
        manifest["formal_training"] = True

        def publish(final):
            rows[-1]["mapper_bce"] = checkpoint["validation"]["metrics"]["mapper_bce"] = final
            manifest["validation"]["mapper_bce"] = final
            torch.save(checkpoint, path / "last.pt")
            manifest["last_checkpoint_sha256"] = shards.sha256(path / "last.pt")
            shards.write_json(path / "manifest.json", manifest)
            (path / "history.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))

        publish(initial + 1e-4)
        self.assertEqual(check_md_training(path, "u1r4", "cal", 42)["status"], "completed")
        with self.assertRaisesRegex(ValueError, "seed or variant"):
            check_md_training(path, "u1r4", "cal", 43)
        publish(initial + 2e-4)
        with self.assertRaisesRegex(ValueError, "exceeds step 0"):
            check_md_training(path, "u1r4", "cal", 42)
        report = self.root / "report"
        argv = ["check_md_training.py", "--md", str(path), "--topology", "u1r4", "--variant", "cal",
                "--seed", "42", "--output", str(report)]
        with patch("sys.argv", argv), redirect_stderr(StringIO()) as stderr:
            self.assertEqual(check_md_cli(), 1)
        self.assertIn("exceeds step 0", stderr.getvalue())
        self.assertEqual(shards.read_json(report / "manifest.json")["status"], "failed")
        with (path / "last.pt").open("ab") as stream:
            stream.write(b"unexpected bytes")
        with self.assertRaisesRegex(ValueError, "changed"):
            check_md_training(path, "u1r4", "cal", 42)
