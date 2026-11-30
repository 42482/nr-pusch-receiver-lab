from dataclasses import asdict, replace
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from fm_receiver.config import (
    DEFAULT_LINK_CHECK, ROUND1_SYSTEM, TDL_LINK_CHECK, LinkConfig, OuterModelConfig,
    load_experiment, load_link_config, load_testset,
)
from fm_receiver.evaluation.artifacts import save_run_config
from fm_receiver.receivers.registry import load_networks
from fm_receiver.runtime import prepare_cache
from fm_receiver.training.checkpoint import load_checkpoint
from fm_receiver.training.data import TrainingData
from fm_receiver.training.stages import TrainOptions
from fm_receiver.training.trainer import _formal_training, build_training, train

ROOT = Path(__file__).resolve().parents[1]
B1 = ROOT / "configs/experiments/b1.toml"
B2 = ROOT / "configs/experiments/b2.toml"


class ConfigurationTests(unittest.TestCase):
    def test_relative_include_and_archived_sources(self):
        link, files = load_link_config(ROOT / DEFAULT_LINK_CHECK)
        self.assertEqual(files, (ROOT / DEFAULT_LINK_CHECK, ROOT / ROUND1_SYSTEM))
        self.assertEqual(link, LinkConfig(profile="round1"))
        tdl, files = load_link_config(ROOT / TDL_LINK_CHECK)
        self.assertEqual(files, (ROOT / TDL_LINK_CHECK, ROOT / ROUND1_SYSTEM))
        self.assertEqual(tdl.link_check.channel, "tdl-a")
        self.assertEqual(tdl.link_check.snr_db, tuple(range(-4, 13, 2)))
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            archive = save_run_config(out, files, tdl)
            self.assertEqual(load_link_config(out / archive[0]["copy"])[0], tdl)
            self.assertTrue((out / "resolved_config.json").is_file())

    def test_experiments_and_stage_overrides(self):
        b0, _ = load_experiment(B1.with_name("b0.toml"))
        self.assertEqual((b0.label, b0.receiver.kind), ("b0", "b0"))
        self.assertIsNone(b0.training)
        self.assertIsNone(b0.model.outer)
        b1, files = load_experiment(B1)
        b2, _ = load_experiment(B2)
        self.assertEqual(files, (B1, ROOT / ROUND1_SYSTEM))
        self.assertEqual(b1.model.outer, b2.model.outer)
        self.assertEqual(b1.model.outer, OuterModelConfig())
        self.assertEqual(b1.training.seeds, (42, 43))
        self.assertEqual(b2.training.stages["joint"].init, {"outer": "b1:outer", "inner": "decoder"})
        options = TrainOptions.from_experiment(b1, "outer", 42, overfit=True, max_hours=1.)
        self.assertEqual((options.steps, options.eval_interval), (4000, 50))
        self.assertEqual(options.stage_overrides, {"max_hours": 1.})

    def test_unknown_and_mistyped_fields_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "configs"
            root.mkdir()
            system = root / "system.toml"
            check = root / "link.toml"
            check.write_text('system = "system.toml"\n')
            for content in ('[system]\nmcs_indx=9\n', '[dmrs]\nlength=true\n',
                            '[other]\n', 'profile=true\n'):
                with self.subTest(content=content):
                    system.write_text(content)
                    with self.assertRaises(ValueError):
                        load_link_config(check)
            system.write_text("[system]\n")
            for table in ('[link_check]\nbatch_size=true\n', '[link_check]\nmax_tbs=1\n',
                          '[link_check]\nchannel="wrong"\n', '[other]\n'):
                with self.subTest(table=table):
                    check.write_text('system = "system.toml"\n' + table)
                    with self.assertRaises(ValueError):
                        load_link_config(check)
            config = B1.read_text().replace("../system/pusch_4prb_mcs9.toml", "system.toml")
            bad_experiment = root / "experiment.toml"
            for old, new in (('kind = "b1"', 'kind = "b1"\nunknown = true'),
                             ("embed_channels = [64, 128]", "embed_channels = [true, 128]"),
                             ("steps = 20000", "step = 20000"),
                             ("seed_stride = 100000", "seed_stride = 100000.0"),
                             ('channels = ["awgn", "tdl-a"]', 'channels = [true, "tdl-a"]')):
                with self.subTest(new=new):
                    bad_experiment.write_text(config.replace(old, new))
                    with self.assertRaises(ValueError):
                        load_experiment(bad_experiment)

    def test_system_reference_requires_shared_configs_ancestor_after_resolution(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            configs = root / "configs"
            configs.mkdir()
            outside = root / "system.toml"
            outside.write_text("[system]\n")
            system = configs / "system.toml"
            system.write_text(outside.read_text())
            (configs / "escape.toml").symlink_to(outside)
            (configs / "alias.toml").symlink_to(system.name)
            check = configs / "link.toml"
            for reference, valid in (("system.toml", True), ("alias.toml", True), ("escape.toml", False),
                                     ("../system.toml", False)):
                with self.subTest(reference=reference):
                    check.write_text(f'system = "{reference}"\n')
                    if valid:
                        self.assertEqual(load_link_config(check)[1], (check, configs / reference))
                    else:
                        with self.assertRaisesRegex(ValueError, "share a configs/ ancestor"):
                            load_link_config(check)
            check = root / "outside.toml"
            check.write_text('system = "configs/system.toml"\n')
            with self.assertRaisesRegex(ValueError, "share a configs/ ancestor"):
                load_link_config(check)

    def test_config_loaders_require_toml_names_and_symlink_targets(self):
        with tempfile.TemporaryDirectory() as directory:
            configs = Path(directory) / "configs"
            configs.mkdir()
            for load, original in ((load_experiment, B1),
                                   (load_testset, ROOT / "configs/testsets/round1_paired.toml"),
                                   (load_link_config, ROOT / DEFAULT_LINK_CHECK),
                                   (load_link_config, ROOT / ROUND1_SYSTEM)):
                with self.subTest(config=original):
                    alias = configs / original.stem
                    alias.symlink_to(original)
                    with self.assertRaisesRegex(ValueError, r"must end in \.toml"):
                        load(alias)
            system = configs / "system.conf"
            system.write_text((ROOT / ROUND1_SYSTEM).read_text())
            (configs / "system.toml").symlink_to(system.name)
            check = configs / "link.toml"
            for reference in ("system.conf", "system.toml"):
                with self.subTest(reference=reference):
                    check.write_text(f'system = "{reference}"\n')
                    with self.assertRaisesRegex(ValueError, r"must end in \.toml"):
                        load_link_config(check)

    def test_round1_profile_is_separate_from_link_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "system.toml"
            for setting in ('[system]\nmcs_index=14\n', '[system]\nn_size_bwp=5\n',
                            '[dmrs]\nadditional_position=1\n', '[baseline]\ninterpolation="nn"\n'):
                with self.subTest(setting=setting):
                    path.write_text(setting)
                    link, _ = load_link_config(path)
                    self.assertIs(link.validate(), link)
                    path.write_text('profile = "round1"\n' + setting)
                    with self.assertRaisesRegex(ValueError, "round1"):
                        load_link_config(path)

    def test_resource_overrides_keep_formal_training(self):
        experiment, _ = load_experiment(ROOT / "configs/experiments/b1.toml")

        def formal(**values):
            return _formal_training(TrainOptions.from_experiment(experiment, "outer", 42, **values))

        self.assertTrue(formal())
        self.assertTrue(formal(max_hours=2.5, microbatch=2))  # scheduler budget and OOM partitioning
        self.assertFalse(formal(steps=10))
        self.assertFalse(formal(validation_frames=8))
        self.assertFalse(_formal_training(TrainOptions.from_experiment(experiment, "outer", 42, overfit=True)))

    def test_single_channel_uses_first_random_draw_for_snr(self):
        b2, _ = load_experiment(B2)
        options = TrainOptions.from_experiment(b2, "decoder", 43)
        group = 3
        model = SimpleNamespace(device="cpu", config=b2.link, payload_rng=Mock(), generate=Mock())
        data = TrainingData(model, options)
        for validation, base in ((False, 5300000), (True, 50000000)):
            with self.subTest(validation=validation):
                seed = base + group * options.batch_size
                rng = Mock(wraps=random.Random(seed))
                snr = random.Random(seed).uniform(-4., 12.)
                with patch("fm_receiver.training.data.random.Random", return_value=rng) as make_rng, \
                     patch("fm_receiver.training.data.seed_all") as seed_all:
                    data._generate_group(group, validation)
                make_rng.assert_called_once_with(seed)
                rng.random.assert_not_called()
                rng.uniform.assert_called_once_with(-4., 12.)
                seed_all.assert_called_once_with(seed, "cpu", b2.link.runtime.cpu_threads)
                model.payload_rng.manual_seed.assert_called_with(seed + 1)
                model.generate.assert_called_with(options.batch_size, "awgn", snr)
                self.assertEqual(model.next_frame_id, group * options.batch_size)


class ModelConfigurationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare_cache(ROOT)

    def test_default_models_match_v1_checkpoint_keys_and_shapes(self):
        historical = ROOT / "results/pipelines/20261116T134137/jobs"
        for experiment_path, stage, job in ((B1, "outer", "train_outer_42"), (B2, "joint", "joint_42")):
            with self.subTest(stage=stage):
                path = historical / job / "output/best.pt"
                if not path.is_file():
                    self.skipTest(f"Missing historical checkpoint: {path}")
                experiment, _ = load_experiment(experiment_path)
                options = TrainOptions.from_experiment(experiment, stage, 42)
                model, codec, networks = build_training(experiment, "cpu", options)
                value = load_checkpoint(path, "cpu", model.components.adapter.layout_id, codec.layout_id)
                self.assertEqual(value["format_version"], 1)
                for key in ("outer", "inner"):
                    module = getattr(networks, key)
                    if module is None:
                        self.assertIsNone(value[key])
                    else:
                        current = {name: tensor.shape for name, tensor in module.state_dict().items()}
                        recorded = {name: tensor.shape for name, tensor in value[key].items()}
                        self.assertEqual(current, recorded)

    def test_v2_round_trip_and_pretrained_config_mismatch(self):
        experiment, _ = load_experiment(B1)
        options = TrainOptions.from_experiment(experiment, "outer", 42, steps=1, batch_size=2,
                                               microbatch=1, eval_interval=1, validation_frames=2)
        outer = replace(experiment.model.outer, embed_channels=(16, 32), d_model=32, noise_feature=False)
        custom = replace(experiment, model=replace(experiment.model, outer=outer))
        model, codec, networks = build_training(custom, "cpu", options)
        state = networks.outer.state_dict()
        self.assertEqual(state["embedding.0.weight"].shape, (16, 4, 3, 3))
        batch = model.generate(2, "awgn", 2.)
        h_hat, _ = model.components.receiver.channel_estimator(batch.observation.y, batch.observation.no)
        self.assertEqual(networks.outer(batch.observation, h_hat).shape, batch.labels.mapper_bits.shape)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "custom.pt"
            torch.save({"format_version": 2, "layout_id": model.components.adapter.layout_id,
                        "codec_layout_id": codec.layout_id, "outer": state, "inner": None,
                        "model_kind": "outer", "model_config": {"outer": asdict(outer)}}, checkpoint)
            loaded, _ = load_networks(checkpoint, model.components, codec, "cpu")
            self.assertIsNone(loaded.inner)
            self.assertEqual(loaded.outer.config, outer)
            for key, tensor in loaded.outer.state_dict().items():
                torch.testing.assert_close(tensor, state[key], rtol=0, atol=0)
            with self.assertRaisesRegex(ValueError, "Pretrained outer model configuration"):
                train(experiment, "cpu", options, root / "mismatch", ROOT, init={"outer": checkpoint})
