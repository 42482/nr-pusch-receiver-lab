"""CPU conformance for the C2 mobility, feedback and native NRX protocols."""

from copy import copy, deepcopy
from dataclasses import replace
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
from torch.nn import functional as F

from fm_receiver.config import TestsetConfig, load_experiment, load_link_config
from fm_receiver.config.pusch import V2_MCS
from fm_receiver.data import shards
from fm_receiver.data.datasets import export_training, make_testset
from fm_receiver.e2e_model import E2EModel
from fm_receiver.evaluation.compare import merge_mu_evaluation_groups
from fm_receiver.evaluation.paired import evaluate, read_round_diagnostics
from fm_receiver.models.outer import feedback_contract
from fm_receiver.nrx import native
from fm_receiver.nrx.experiment import CYCLE_TRAINING, cycle_config, experiment_fingerprint, resolve_native_experiment
from fm_receiver.receivers.registry import build_receiver, parse_receiver
from fm_receiver.runtime import seed_all
from fm_receiver.training.c2 import check_c2_training
from fm_receiver.training.checkpoint import checkpoint_model_config, resume_signature_matches
from fm_receiver.training.data import TrainingData
from fm_receiver.training.stages import TrainOptions
from fm_receiver.training.trainer import (_overfit_passed, build_training, optimizer_step, train, validate)
from fm_receiver.turbo.symbols import mapper_llr_to_symbols

from .test_mu_link import ROOT

EXPERIMENTS = ROOT / "configs/experiments"


def small_experiment(variant="turbo", users=2):
    experiment, _ = load_experiment(EXPERIMENTS / f"b1_{variant}_u{users}r4.toml")
    outer = replace(experiment.model.outer, embed_channels=(8,), d_model=8, num_layers=1, num_heads=2, ffn_dim=16)
    training = experiment.training
    outer_stage = replace(training.stages["outer"], batch_size=2, microbatch=1, steps=2,
                          eval_interval=1, validation_frames=2)
    return replace(experiment, model=replace(experiment.model, outer=outer),
                   training=replace(training, stages={"outer": outer_stage}))


def setup_turbo(**overrides):
    experiment = small_experiment()
    options = TrainOptions.from_experiment(experiment, "outer", 42, **overrides)
    model, _, network = build_training(experiment, "cpu", options)
    return experiment, options, model, network


def small_testset(link, channels=("tdl-a-mob", "tdl-a-fast")):
    return TestsetConfig("c2_cpu", str(ROOT / "configs/system/pusch_4prb_mcs9_u2r4.toml"),
                         channels, (2.,), 104_000_000, frames_per_point=3, batch_size=2,
                         shard_frames=2, store_channel=link.system.layout_version == 2)


class MobilityTests(unittest.TestCase):
    def test_channel_replay_power_and_speed(self):
        for users in (1, 2):
            link, _ = load_link_config(ROOT / f"configs/system/pusch_4prb_mcs9_u{users}r4.toml")
            seed_all(42, "cpu", 1)
            model = E2EModel(link, "cpu", 42)
            for scenario in ("tdl-a-mob", "tdl-a-fast"):
                with self.subTest(users=users, scenario=scenario):
                    model.next_frame_id = 9
                    batch = model.generate(5, scenario, 2., data_seed=123456)
                    speed = batch.speed_mps
                    self.assertEqual(speed.shape, (5, users))
                    if scenario == "tdl-a-fast":
                        torch.testing.assert_close(speed, torch.full_like(speed, 30), rtol=0, atol=0)
                    else:
                        self.assertTrue(bool(((speed >= 0) & (speed <= 40)).all()))
                        self.assertEqual(len(speed.unique()), speed.numel())
                    power = batch.h_true.abs().square().mean((1, 2, 4, 5, 6))
                    torch.testing.assert_close(power, torch.ones_like(power), rtol=0, atol=3e-7)
                    for start, size in ((12, 2), (9, 1), (10, 2)):
                        model.next_frame_id = start
                        replay = model.generate(size, scenario, 2., data_seed=123456)
                        part = slice(start - 9, start - 9 + size)
                        for full, subset in ((speed, replay.speed_mps), (batch.h_true, replay.h_true),
                                             (batch.observation.y, replay.observation.y),
                                             (batch.labels.mapper_bits, replay.labels.mapper_bits)):
                            torch.testing.assert_close(full[part], subset, rtol=0, atol=0)
            self.assertIsNone(model.generate(1, "tdl-a", 2.).speed_mps)

    def test_dataset_identity_and_m5_coordinates(self):
        for users in (1, 2):
            m5, _ = load_experiment(EXPERIMENTS / f"b1_mu_u{users}r4.toml")
            mob, _ = load_experiment(EXPERIMENTS / f"b1_mob_u{users}r4.toml")
            turbo, _ = load_experiment(EXPERIMENTS / f"b1_turbo_u{users}r4.toml")
            self.assertEqual(m5.model.outer, mob.model.outer)
            self.assertEqual(replace(turbo.model.outer, feedback_rounds=0), mob.model.outer)
            stage = mob.training.stages["outer"]
            self.assertEqual(stage, turbo.training.stages["outer"])
            self.assertEqual(replace(stage.data, channels=("tdl-a",)), m5.training.stages["outer"].data)
            self.assertEqual((stage.steps, stage.batch_size, stage.microbatch, stage.eval_interval,
                              stage.validation_frames), (40000, 16, 4, 1000, 4096))
            self.assertGreater(stage.patience, stage.steps // stage.eval_interval)
        experiment, options, model, _ = setup_turbo()
        data = TrainingData(model, options)
        batch = data.batch(0, 0, 2)
        validation = data.batch(0, 0, 2, validation=True)
        legacy_options = replace(options, data=replace(options.data, channels=("tdl-a",)))
        legacy = TrainingData(model, legacy_options).batch(0, 0, 2)
        torch.testing.assert_close(batch.observation.no, legacy.observation.no, rtol=0, atol=0)
        torch.testing.assert_close(batch.labels.tb_bits, legacy.labels.tb_bits, rtol=0, atol=0)
        self.assertFalse(torch.equal(batch.labels.tb_bits, validation.labels.tb_bits))
        with TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "test"
            manifest = make_testset(small_testset(experiment.link), experiment.link, dataset, "cpu", ROOT)
            mobility = manifest["identity"]["channel_model"]["mobility"]
            for scene, low, high, distribution in (("tdl-a-mob", 0., 40., "uniform"),
                                                     ("tdl-a-fast", 30., 30., "fixed")):
                rule = mobility[scene]
                self.assertEqual((rule["min_speed_mps"], rule["max_speed_mps"], rule["speed_distribution"]),
                                 (low, high, distribution))
                self.assertEqual((rule["profile"], rule["delay_spread_s"], rule["carrier_frequency_hz"]),
                                 ("A", 100e-9, 3.5e9))
                self.assertIn("UE", rule["granularity"])
                self.assertIn("ue_index", rule["stream"]["formula"])
                self.assertIn("antennas", rule["normalization"])
                for entry in (e for e in manifest["shards"] if e["channel"] == scene):
                    obs, _ = shards.read_shard(dataset, manifest, entry)
                    self.assertEqual(obs["speed_mps"].shape, (entry["frames"], 2))
                    self.assertTrue(((obs["speed_mps"] >= low) & (obs["speed_mps"] <= high)).all())
            trainset = Path(tmp) / "train"
            exported = export_training(experiment, "outer", 42, "train", trainset, "cpu", ROOT, shard_frames=2)
            first, _ = shards.read_shard(trainset, exported, exported["shards"][0])
            np.testing.assert_array_equal(first["speed_mps"], batch.speed_mps)


class TurboTests(unittest.TestCase):
    def test_feedback_mapping_and_soft_only_bp(self):
        _, _, model, network = setup_turbo()
        adapter = copy(model.components.adapter)
        adapter.data_re_indices = adapter.data_re_indices.clone()
        adapter.data_re_indices[1] = adapter.data_re_indices[1].roll(17, dims=0)
        model.components.adapter = adapter
        indices = adapter.data_re_indices
        data = torch.zeros((2, 14, 48), dtype=torch.bool)
        for ue, coords in zip(data, indices, strict=True):
            ue[coords[:, 0], coords[:, 1]] = True
        zeros = torch.zeros(1, 2, 1248)
        neutral = network.feedback_features(zeros)
        self.assertEqual(neutral.shape, (1, 2, 3, 14, 48))
        torch.testing.assert_close(neutral[0, :, 2], data.float(), rtol=0, atol=0)
        self.assertEqual(neutral[:, :, :2].count_nonzero().item(), 0)
        app = zeros.clone()
        app[0, 0, :2] = torch.tensor([20., -20.])
        app[0, 1, :2] = torch.tensor([-20., 20.])
        features = network.feedback_features(app)
        a, b = indices[:, 0].tolist()
        torch.testing.assert_close(features[0, 0, :, a[0], a[1]], torch.tensor([-1., 1., 0.]) / math.sqrt(2), atol=2e-7, rtol=0)
        torch.testing.assert_close(features[0, 1, :, b[0], b[1]], torch.tensor([1., -1., 0.]) / math.sqrt(2), atol=2e-7, rtol=0)
        self.assertTrue(bool(((features[:, :, 2] >= 0) & (features[:, :, 2] <= 1)).all()))
        self.assertEqual(features[0].masked_select(~data[:, None]).count_nonzero().item(), 0)
        self.assertTrue(bool((model.components.adapter.type_grid[:, 0] == 1).any()))
        llr = torch.randn(2, 2, 1248, requires_grad=True) * 14
        bp = network.feedback_bp
        hard, crc, expected, _, _ = bp.decode_soft(llr)
        with patch.object(bp.tb_decoder, "forward", side_effect=AssertionError("soft mode ran hard BP")):
            actual = bp.decode_app(llr)
            soft_hard, soft_crc, round_app = bp.decode_round(llr)
        self.assertFalse(actual.is_inference())
        self.assertFalse(actual.requires_grad)
        for calculated, wanted in ((actual, expected), (round_app, expected), (soft_hard, hard), (soft_crc, crc)):
            torch.testing.assert_close(calculated, wanted, atol=0, rtol=0)

    def test_trajectory_features_bypass_and_gate(self):
        _, options, model, network = setup_turbo()
        batch = TrainingData(model, options).batch(0, 0, 2, validation=True)
        network.eval()
        hints, conv_inputs = [], []
        hooks = [network.outer.register_forward_pre_hook(lambda _, args, kw: hints.append(kw["feedback"]), with_kwargs=True),
                 network.outer.embedding[0].register_forward_pre_hook(lambda _, args: conv_inputs.append(args[0]))]
        estimator = model.components.receiver.channel_estimator
        with torch.no_grad(), patch.object(network, "_pilot_ls", wraps=network._pilot_ls) as ls:
            decoded = network(batch.observation)
            self.assertEqual(ls.call_count, 1)
        self.assertIs(model.components.receiver.channel_estimator, estimator)
        for hook in hooks:
            hook.remove()
        for index, supplied in enumerate(hints):
            expected_app = (torch.zeros_like(decoded[0].llr) if index == 0 else
                            network.feedback_bp.decode_soft(decoded[index - 1].llr)[2])
            mean, variance = mapper_llr_to_symbols(expected_app, model.components.adapter)
            expected = torch.stack((mean.real, mean.imag, variance), dim=2)
            torch.testing.assert_close(supplied, expected, rtol=0, atol=0)
            torch.testing.assert_close(conv_inputs[index][:, -6:], expected.flatten(1, 2), rtol=0, atol=0)
        self.assertGreater(hints[1][:, :, :2].abs().sum().item(), 0.)
        with torch.no_grad():
            for llr, result in network.turbo_rounds(batch.observation, decode=True, neutral_feedback=True):
                torch.testing.assert_close(llr, decoded[0].llr, rtol=0, atol=0)
                torch.testing.assert_close(result.tb_hat, decoded[0].tb_hat, rtol=0, atol=0)
        metrics = validate(TrainingData(model, options), network, options)
        self.assertEqual([row["round"] for row in metrics["rounds"]], [1, 2, 3])
        self.assertEqual(metrics["per_ue"], metrics["rounds"][2]["per_ue"])
        self.assertAlmostEqual(metrics["loss"], np.mean([row["mapper_bce"] for row in metrics["rounds"]]))
        self.assertIn("right_to_wrong", metrics["rounds"][2]["per_ue"][0])
        self.assertIn("crc_failures", metrics["rounds"][0]["per_ue"][0])
        metrics["rounds"][-1]["block_errors"] = 0
        for ue in metrics["per_ue"]:
            ue["mapper_ber"] = 0.
        metrics["rounds"][0]["block_errors"] = 1
        self.assertTrue(_overfit_passed(metrics, options))
        metrics["rounds"][1]["per_ue"][0]["feedback_mean_power"] = 0.
        self.assertFalse(_overfit_passed(metrics, options))

    def test_round_gradients_microbatch_and_one_update(self):
        _, options, model, network = setup_turbo()
        data = TrainingData(model, options)
        batch = data.batch(0, 0, 2)
        params = tuple(network.parameters())
        gradients = []
        for llr, _ in network.turbo_rounds(batch.observation):
            loss = F.binary_cross_entropy_with_logits(llr, batch.labels.mapper_bits)
            grads = torch.autograd.grad(loss, params)
            self.assertTrue(all(bool(g.isfinite().all()) for g in grads))
            self.assertTrue(any(bool(g.ne(0).any()) for g in grads))
            gradients.append(grads)
        expected_grads = [sum(parts) / 3 for parts in zip(*gradients, strict=True)]
        optimizer = torch.optim.SGD(params, lr=.001)
        before = [p.detach().clone() for p in params]
        with patch.object(optimizer, "step", wraps=optimizer.step) as update, patch(
                "fm_receiver.training.trainer.nn.utils.clip_grad_norm_", wraps=torch.nn.utils.clip_grad_norm_) as clip:
            optimizer_step(data, network, optimizer, replace(options, gradient_clip=100.), 0, 1)
            self.assertEqual((update.call_count, clip.call_count), (1, 1))
        for actual, prior, expected in zip(params, before, expected_grads, strict=True):
            torch.testing.assert_close(actual.grad, expected, rtol=8e-5, atol=2e-7)
            torch.testing.assert_close(actual, prior - .001 * expected, rtol=1e-6, atol=1e-7)

    def test_resume_checkpoint_and_grouped_evaluation(self):
        experiment = small_experiment()
        options = TrainOptions.from_experiment(experiment, "outer", 42)
        with TemporaryDirectory(dir=ROOT) as tmp:
            base = Path(tmp)
            continuous, resumed = base / "continuous", base / "resumed"
            result = train(experiment, "cpu", options, continuous, ROOT)
            self.assertEqual((result["status"], result["step"], result["formal_training"]), ("completed", 2, True))
            with patch("fm_receiver.training.c2.load_experiment", return_value=(experiment, ())):
                accepted = check_c2_training(continuous, "turbo", "u2r4", 42)
            self.assertEqual(accepted["last_checkpoint_sha256"], result["last_checkpoint_sha256"])
            train(experiment, "cpu", replace(options, steps=1), resumed, ROOT)
            with (resumed / "training_speed_mps.f32").open("ab") as stream:
                stream.write(b"uncommitted")
            train(experiment, "cpu", options, resumed, ROOT, resume=True)
            full, partial = (torch.load(path / "last.pt", weights_only=False) for path in (continuous, resumed))
            for key, weight in full["outer"].items():
                torch.testing.assert_close(weight, partial["outer"][key], rtol=0, atol=0)
            self.assertEqual((continuous / "training_speed_mps.f32").read_bytes(),
                             (resumed / "training_speed_mps.f32").read_bytes())
            self.assertEqual(len((resumed / "history.jsonl").read_text().splitlines()), 2)
            self.assertEqual(full["feedback_contract"], feedback_contract(experiment.model.outer))
            self.assertEqual(checkpoint_model_config(full).outer, experiment.model.outer)
            tampered = deepcopy(full)
            tampered["feedback_contract"]["bp"]["num_bp_iter"] = 5
            with self.assertRaisesRegex(ValueError, "feedback contract"):
                checkpoint_model_config(tampered)
            signature = deepcopy(full["signature"])
            signature["mobility"]["tdl-a-mob"]["max_speed_mps"] = 30.
            self.assertFalse(resume_signature_matches(full, signature))
            signature = deepcopy(full["signature"])
            signature["feedback_contract"]["bce_weights"] = [1., 0., 0.]
            self.assertFalse(resume_signature_matches(full, signature))
            model = E2EModel(experiment.link, "cpu", 42)
            with self.assertRaisesRegex(ValueError, "feedback configuration"):
                build_receiver("b1", model.components, checkpoint=continuous / "last.pt")
            dataset, classic, neural = base / "dataset", base / "classic", base / "neural"
            make_testset(small_testset(experiment.link, ("tdl-a-fast",)), experiment.link, dataset, "cpu", ROOT)
            evaluate(dataset, ["b0=b0"], classic, ROOT, device="cpu", per_frame=True)
            spec = f"b1t=b1-turbo:checkpoint={continuous / 'last.pt'}"
            self.assertEqual(parse_receiver(spec).logical_names, ("b1t@1", "b1t@2", "b1t@3"))
            evaluate(dataset, [spec], neural, ROOT, device="cpu", per_frame=True)
            merged = merge_mu_evaluation_groups(dataset, {"classic": classic, "neural": neural})
            self.assertEqual(merged.names, ["b0", "b1t@1", "b1t@2", "b1t@3"])
            point = ("tdl-a-fast", 2.)
            self.assertEqual(merged.errors[point].shape, (4, 3, 2))
            self.assertEqual(merged.invariant_flags[point]["b1t@3/crc_ok"].shape, (3, 2))
            manifest = shards.read_json(neural / "manifest.json")
            fields = read_round_diagnostics(neural, manifest["per_frame"][0], merged.ids[point], 2)
            np.testing.assert_array_equal(fields["b1t@2/wrong_to_right"], merged.errors[point][1] & ~merged.errors[point][2])
            self.assertTrue(fields["b1t@2/feedback_finite"].all())
            self.assertEqual(manifest["identity"]["checkpoint_provenance"]["b1t"]["feedback_contract"], full["feedback_contract"])
            with self.assertRaisesRegex(ValueError, "receiver names"):
                merge_mu_evaluation_groups(dataset, {"one": classic, "two": classic})
            self.assertEqual(evaluate(dataset, [spec], neural, ROOT, device="cpu", per_frame=True, resume=True),
                             shards.read_json(neural / "metrics.json"))


class NrxCycleTests(unittest.TestCase):
    def descriptor(self, mcs=9):
        from fm_receiver.nrx.upstream import load_upstream_lock

        config, _ = load_experiment(EXPERIMENTS / f"nrx_mu_long_mcs{mcs}_u2r4.toml")
        source = {"upstream": "unused", "upstream_lock": load_upstream_lock(ROOT, config.source)}
        return resolve_native_experiment(config, ROOT, source)

    def test_explicit_cycle_archive_binding_and_usage(self):
        for mcs in (9, 16, 22):
            experiment = self.descriptor(mcs)
            config = cycle_config(experiment)
            for seed in (42, 43):
                binding = native.cycle_binding(experiment, seed)
                self.assertEqual(binding["training_data"], getattr(config, f"train_{seed}_sha256"))
                identity = dict(binding)
                supplied = {}
                for role, kind, frames, input_seed in (("training", "train", 640000, seed),
                                                        ("validation", "validation", 4096, 42)):
                    supplied[role] = {"status": "completed", "frames": frames,
                                      "identity": {"kind": kind, "seed": input_seed, "batch_size": 16},
                                      "system_config": experiment["system_config"], "shards": [{"frames": frames}],
                                      **{key: experiment[key] for key in native.TOPOLOGY_FIELDS}}
                self.assertEqual(native.validate_cycle_inputs(experiment, seed, identity, supplied,
                                                              overfit=False, steps=None), binding)
                with self.assertRaisesRegex(ValueError, "bound formal archive"):
                    native.validate_cycle_inputs(experiment, seed, identity | {"training_data": "a" * 64},
                                                 supplied, overfit=False, steps=None)
                with self.assertRaisesRegex(ValueError, "fixed update budget"):
                    native.validate_cycle_inputs(experiment, seed, identity, supplied, overfit=False, steps=40000)
                supplied["validation"]["diagnostic"] = True
                with self.assertRaisesRegex(ValueError, "validation.*formal archive"):
                    native.validate_cycle_inputs(experiment, seed, identity, supplied, overfit=False, steps=None)
            self.assertEqual(native.cycle_binding(experiment, 42)["validation_data"],
                             native.cycle_binding(experiment, 43)["validation_data"])
            edited = deepcopy(experiment)
            del edited["nrx_cycle"]
            self.assertNotEqual(experiment_fingerprint(edited), experiment_fingerprint(experiment))
            edited = deepcopy(experiment)
            edited["training"]["eval_interval"] = 250
            with self.assertRaisesRegex(ValueError, "200k/16/2500"):
                cycle_config(edited)
        self.assertEqual(native.cycle_usage(52500), {"unique_training_frames": 640000, "complete_passes": 1,
                                                     "tail_frames": 200000, "sample_visits": 840000})
        self.assertEqual(native.cycle_usage(200000)["complete_passes"], 5)
        native._fixed_order({"frame_ids": np.arange(16, 32)}, 16)
        for ids in (np.arange(17, 33), np.zeros(16), np.arange(16, 32)[::-1]):
            with self.assertRaisesRegex(ValueError, "fixed contiguous"):
                native._fixed_order({"frame_ids": ids}, 16)
        self.assertFalse(native._cycle_improved(.5, .5))
        self.assertTrue(native._cycle_improved(.499, .5))
        for value in (np.nan, np.inf, -np.inf):
            with self.assertRaises(FloatingPointError):
                native._cycle_improved(value, .5)

    def _fake_cycle_run(self, output, experiment, *, patience):
        binding = native.cycle_binding(experiment, 42)
        interval = CYCLE_TRAINING["eval_interval"]
        stop = 52500 if patience else CYCLE_TRAINING["steps"]
        steps = range(interval, stop + 1, interval)
        history = [{"step": step, "mapper_bce": .1 if patience else 1 / step} for step in steps]
        best_step = interval if patience else stop
        best_bce = history[0 if patience else -1]["mapper_bce"]
        validation = {"mapper_bce": history[-1]["mapper_bce"]}
        records = {}
        for selection, step in (("best", best_step), ("last", stop), ("anchor40k", 40000)):
            prefix = f"{selection}/ckpt-{step}"
            folder = output / selection
            folder.mkdir()
            for suffix in (".index", ".data-00000-of-00001"):
                (output / (prefix + suffix)).write_text(prefix + suffix)
            records[f"{selection}_checkpoint"] = prefix
            records[f"{selection}_checkpoint_hashes"] = native.checkpoint_hashes(output / prefix, output)
        saved = {"status": "early_stopped" if patience else "completed",
                 "identity": {"experiment": experiment_fingerprint(experiment), "seed": 42, "overfit": False,
                              "cycle": binding, "training_data": binding["training_data"],
                              "validation_data": binding["validation_data"], "layout_id": "test-layout",
                              "pusch": shards.pusch_identity(V2_MCS[9].layout)},
                 "options": experiment["training"], "formal_training": True,
                 "diagnostic_datasets": [], "dataset_mismatches": {}, "step": stop, "stop_step": stop,
                 "stop_reason": "patience" if patience else "step_limit", "best_step": best_step,
                 "best_score": best_bce, "validation": validation, **records, **native.cycle_usage(stop)}
        pointer = {"step": stop, "checkpoint": records["last_checkpoint"], "cycle_history": history,
                   "checkpoint_hashes": records["last_checkpoint_hashes"], "stale": 20 if patience else 0,
                   "best_step": best_step, "best_score": best_bce, **records}
        native._write_cycle_history(output, history)
        shards.write_json(output / "manifest.json", saved)
        shards.write_json(output / "resume.json", pointer)
        return saved, pointer

    def test_formal_cycle_acceptance_selection_and_rejections(self):
        experiment = self.descriptor()
        for patience in (True, False):
            with self.subTest(patience=patience), TemporaryDirectory() as tmp:
                output = Path(tmp)
                saved, pointer = self._fake_cycle_run(output, experiment, patience=patience)
                result = native.check_cycle_training(output, experiment, 42)
                self.assertEqual(result["best_step"], 2500 if patience else 200000)
                self.assertEqual(result["checkpoints"]["anchor40k"]["training_step"], 40000)
                self.assertEqual(result["checkpoints"]["last"]["training_step"], saved["stop_step"])
                for selection, identity in result["checkpoints"].items():
                    self.assertEqual(identity["checkpoint_selection"], selection)
                    self.assertEqual(identity["training_seed"], 42)
                    self.assertEqual(identity["checkpoint_identity"]["file_sha256"], saved[f"{selection}_checkpoint_hashes"])
                with self.assertRaisesRegex(ValueError, "training identity"):
                    native.check_cycle_training(output, experiment, 43)
                wrong = saved | {"stop_reason": "wall_clock", "status": "budget_exhausted"}
                shards.write_json(output / "manifest.json", wrong)
                with self.assertRaisesRegex(ValueError, "protocol endpoint"):
                    native.check_cycle_training(output, experiment, 42)
                shards.write_json(output / "manifest.json", saved)
                wrong = pointer | {"best_step": pointer["best_step"] + 2500}
                shards.write_json(output / "resume.json", wrong)
                with self.assertRaisesRegex(ValueError, "stopping decision"):
                    native.check_cycle_training(output, experiment, 42)
                shards.write_json(output / "resume.json", pointer)
                anchor_file = output / (saved["anchor40k_checkpoint"] + ".index")
                anchor_file.write_text("tampered")
                with self.assertRaisesRegex(ValueError, "files or digests differ"):
                    native.check_cycle_training(output, experiment, 42)
                with self.assertRaisesRegex(ValueError, "requires an NRX cycle"):
                    native.select_checkpoint(output, {"identity": {"seed": 42}}, "anchor40k")

    def test_worker_wrap_resume_and_anchor(self):
        from fm_receiver.nrx import experiment as experiment_module

        from . import test_nrx

        descriptor = self.descriptor()
        harness = test_nrx.NativeCheckpointTests("runTest")
        self.addCleanup(harness.doCleanups)
        harness.setUp()
        options = CYCLE_TRAINING | {"steps": 7, "eval_interval": 1, "validation_frames": 16, "patience": 2}
        descriptor["training"].update(options, microbatch=16)
        harness.experiment = descriptor
        frontend = harness.frontend
        frontend.layout_version = frontend.num_tx = 2
        frontend.layout = {key: descriptor[key] for key in native.TOPOLOGY_FIELDS} | {
            "layout_id": frontend.layout_id, "pusch": shards.pusch_identity(V2_MCS[9].layout)}

        class Tensor(np.ndarray):
            def numpy(self):
                return np.asarray(self)

        def batch(start, size):
            return {"frame_ids": np.arange(start, start + size), "y": np.zeros((size, 2, 2), np.float32)}, {
                "mapper_bits": np.zeros((size, 2, 2), np.uint8)}

        harness.tf.reduce_sum.side_effect = lambda value, **kw: np.asarray(np.sum(value, **kw)).view(Tensor)
        binding = {}
        for reader, path, role, kind, frames in (
                (harness.reader, harness.args.dataset, "training", "train", 32),
                (harness.validation, harness.args.validation, "validation", "validation", 16)):
            reader.manifest = {"status": "completed", "frames": frames, "shards": [{"frames": frames}],
                               "identity": {"kind": kind, "seed": 42, "batch_size": 16},
                               "system_config": descriptor["system_config"], "layout": V2_MCS[9].layout,
                               **frontend.layout}
            reader.fetch.side_effect = batch
            shards.write_json(path / "manifest.json", reader.manifest)
            binding[role] = shards.sha256(path / "manifest.json")
        descriptor["nrx_cycle"].update(train_42_sha256=binding["training"], validation_sha256=binding["validation"])
        harness.managers["anchor40k"] = Mock()
        harness.managers["anchor40k"].save.side_effect = harness.save_checkpoint("anchor40k")

        def wall_clock_after_anchor(*_):
            if harness.step.numpy() == 1:
                harness.args.max_hours = 0

        harness.tf.function.return_value.side_effect = wall_clock_after_anchor
        output = harness.args.output
        with (patch.object(native, "CYCLE_TRAINING", options),
              patch.object(experiment_module, "CYCLE_TRAINING", options),
              patch.object(native, "CYCLE_FRAMES", 32), patch.object(native, "CYCLE_ANCHOR", 2)):
            self.assertEqual(harness.run_training(descriptor["implementation"]), 2)
            interrupted = shards.read_json(output / "manifest.json")
            self.assertEqual((interrupted["stop_reason"], interrupted["stop_step"]), ("wall_clock", 2))
            anchor_hashes = interrupted["anchor40k_checkpoint_hashes"]
            self.assertEqual(len(anchor_hashes), 2)
            harness.args.resume = True
            harness.args.max_hours = 1
            harness.tf.function.return_value.side_effect = None
            self.assertEqual(harness.run_training(descriptor["implementation"]), 0)
            report = native.check_cycle_training(output, descriptor, 42)
            self.assertEqual((report["stop_reason"], report["stop_step"], report["best_step"]), ("patience", 3, 1))
            self.assertEqual((report["complete_passes"], report["tail_frames"], report["sample_visits"]), (1, 16, 48))
            self.assertEqual(report["checkpoints"]["anchor40k"]["checkpoint_identity"]["file_sha256"], anchor_hashes)
            harness.managers["anchor40k"].save.assert_called_once_with(checkpoint_number=2)
            self.assertEqual([call.args for call in harness.reader.fetch.call_args_list],
                             [(0, 16), (0, 16), (16, 16), (0, 16), (0, 16)])
