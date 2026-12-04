"""Frozen C2/NRX configuration, workflow wiring and analysis contracts."""

from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import tomllib
import unittest
from unittest.mock import patch

from fm_receiver.config import load_experiment, load_testset
from fm_receiver.data import shards
from fm_receiver.evaluation.paired import _prediction_entries
from fm_receiver.jobs.graph import load_pipeline
from fm_receiver.nrx import native
from fm_receiver.nrx.experiment import resolve_native_experiment
from fm_receiver.receivers.registry import parse_receiver
from fm_receiver.training.c2 import check_c2_training
from fm_receiver.training.stages import TrainOptions
from fm_receiver.training.trainer import train

from scripts import analyze_c2, analyze_nrx_long, import_nrx_cycle_data
from .test_c2 import small_experiment

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
SEEDS = (42, 43)
TOPOLOGIES = ("u1r4", "u2r4")


def _point_seeds(testset):
    return {testset.seed_base + ci * testset.channel_seed_stride + si
            for ci in range(len(testset.channels)) for si in range(len(testset.snr_db))}


def _training_seeds():
    for path in (CONFIGS / "experiments").rglob("*.toml"):
        config = tomllib.loads(path.read_text()).get("training", {})
        if not config:
            continue
        for stage in config["stages"].values():
            data = stage["data"]
            for seed in config["seeds"]:
                start = data["train_seed_base"] + seed * data["seed_stride"]
                yield path, range(start, start + stage["steps"] * stage["batch_size"])
            start = data["validation_seed_base"]
            yield path, range(start, start + stage["validation_frames"])
        overfit = config["overfit"]
        yield path, range(overfit["seed_base"], overfit["seed_base"] + overfit["frames"])


def _arg(argv, name):
    return argv[argv.index(name) + 1]


class C2ConfigurationTests(unittest.TestCase):
    def test_testset_grid_and_seed_disjointness(self):
        points = set()
        for topology, base in zip(TOPOLOGIES, (104_000_000, 105_000_000), strict=True):
            test, link, _ = load_testset(CONFIGS / "testsets" / f"c2_{topology}_test.toml")
            self.assertEqual(test.channels, ("tdl-a", "tdl-a-fast", "tdl-c300", "double-tdl"))
            self.assertEqual(test.snr_db, tuple(i / 2 for i in range(-12, 21)))
            self.assertEqual((test.seed_base, test.channel_seed_stride, test.frames_per_point), (base, 10000, 2048))
            self.assertEqual((test.store_channel, test.evaluation.stop, test.evaluation.digest), (True, "fixed", "shard"))
            self.assertEqual((link.system.num_tx, link.system.num_rx_ant, link.system.mcs_index),
                             (int(topology[1]), 4, 9))
            current = _point_seeds(test)
            self.assertEqual(len(current), 132)
            self.assertTrue(points.isdisjoint(current))
            points.update(current)

        reserved_bases = set()
        for path in (CONFIGS / "testsets").glob("*.toml"):
            if not path.name.startswith("c2_"):
                other, _, _ = load_testset(path)
                self.assertTrue(points.isdisjoint(_point_seeds(other)), path)
                reserved_bases.add(other.seed_base)
        self.assertTrue({x * 1_000_000 for x in range(98, 104)} <= reserved_bases)
        calibrated = []
        for path in (CONFIGS / "channel_stats").glob("*.json"):
            record = shards.read_json(path)
            start = record["seed_base"]
            self.assertTrue(points.isdisjoint(range(start, start + record["batches"])), path)
            calibrated.append(start)
        self.assertIn(880_000_000, calibrated)
        for path, interval in _training_seeds():
            self.assertFalse(any(seed in interval for seed in points), path)

    def test_shared_mobile_validation_and_matched_training_coordinates(self):
        for topology in TOPOLOGIES:
            baseline, mob, turbo = (load_experiment(CONFIGS / "experiments" / f"b1_{variant}_{topology}.toml")[0]
                                    for variant in ("mu", "mob", "turbo"))
            expected = baseline.training.stages["outer"]
            training = mob.training.stages["outer"]
            self.assertEqual(training, turbo.training.stages["outer"])
            self.assertEqual((training.steps, training.batch_size, training.eval_interval, training.validation_frames),
                             (40000, 16, 1000, 4096))
            self.assertEqual((training.data.channels, training.data.validation_seed_base), (("tdl-a-mob",), 50_000_000))
            for seed in SEEDS:
                train_start = training.data.train_seed_base + seed * training.data.seed_stride
                self.assertNotIn(training.data.validation_seed_base,
                                 range(train_start, train_start + training.steps * training.batch_size))
            for key in ("steps", "batch_size", "learning_rate"):
                self.assertEqual(getattr(training, key), getattr(expected, key))
            for key in ("train_seed_base", "seed_stride", "snr_db"):
                self.assertEqual(getattr(training.data, key), getattr(expected.data, key))
            self.assertEqual((mob.training.seeds, turbo.training.seeds), (SEEDS, SEEDS))
            self.assertEqual(mob.model.outer, baseline.model.outer)
            self.assertEqual(turbo.model.outer.feedback_rounds, 3)


class C2PipelineTests(unittest.TestCase):
    def test_c2_jobs(self):
        graph = load_pipeline(CONFIGS / "pipelines/c2.toml")
        self.assertEqual((len(graph.jobs), graph.job_max_hours, graph.max_hours), (43, 12, 96))
        run = ROOT / "results/runs/c2-test-render"
        for topology in TOPOLOGIES:
            dataset = f"testset_{topology}"
            rendered, *_ = graph.render(dataset, ROOT, run, resume=True, smoke=True)
            self.assertEqual(_arg(rendered, "--frames-per-point"), "4")
            self.assertEqual({item.split(":")[0] for item in _arg(rendered, "--points").split(",")},
                             {"tdl-a", "tdl-a-fast", "tdl-c300", "double-tdl"})
            self.assertNotIn("--resume", rendered)  # The dataset exporter resumes from an existing manifest.
            classic = []
            for group, specs in analyze_c2.GROUPS.items():
                name = f"eval_{topology}_{group}"
                classic.append(name)
                self.assertEqual(graph.jobs[name].deps, (dataset,))
                argv, *_ = graph.render(name, ROOT, run)
                self.assertEqual(_arg(argv, "--stop"), "fixed")
                self.assertIn("--per-frame", argv)
                actual = [logical for i, arg in enumerate(argv) if arg == "--receiver"
                          for logical in parse_receiver(argv[i + 1]).logical_names]
                self.assertEqual(actual, list(specs))
            for seed in SEEDS:
                imported = f"import_m5_{topology}_{seed}"
                self.assertTrue(graph.jobs[imported].local_only)
                dependencies = {dataset, imported}
                for variant in ("b1mob", "b1turbo"):
                    gate, train_job, check = [f"{variant}_{phase}_{topology}_{seed}" for phase in ("gate", "train", "check")]
                    self.assertEqual(graph.jobs[train_job].deps, (gate,))
                    self.assertEqual(graph.jobs[check].deps, (train_job,))
                    self.assertNotIn("--steps", graph.render(gate, ROOT, run, smoke=True)[0])
                    self.assertEqual(_arg(graph.render(train_job, ROOT, run, smoke=True)[0], "--steps"), "1")
                    self.assertIn("--smoke", graph.render(check, ROOT, run, smoke=True)[0])
                    dependencies.update((train_job, check))
                eval_job = f"eval_{topology}_{seed}_neural"
                self.assertEqual(set(graph.jobs[eval_job].deps), dependencies)
                self.assertIn(eval_job, graph.jobs[f"analyze_{topology}"].deps)
            self.assertTrue(set(classic) <= set(graph.jobs[f"analyze_{topology}"].deps))
        self.assertEqual(graph.jobs["report"].deps, ("analyze_u1r4", "analyze_u2r4"))

    def test_nrx_long_jobs(self):
        graph = load_pipeline(CONFIGS / "pipelines/nrx_long.toml")
        self.assertEqual((len(graph.jobs), graph.job_max_hours, graph.max_hours), (59, 12, 96))
        self.assertTrue(all(job.local_only for job in graph.jobs.values()))
        run = ROOT / "results/runs/nrx-test-render"
        for mcs in analyze_nrx_long.MCS_VALUES:
            prepare = f"nrx_prepare_mcs{mcs}"
            for seed in SEEDS:
                tag = f"mcs{mcs}_{seed}"
                imported, trained, checked = [f"{prefix}_{tag}" for prefix in ("import_data", "nrx_long_train", "check_cycle")]
                self.assertEqual(graph.jobs[imported].deps, (prepare,))
                self.assertEqual(graph.jobs[trained].deps, (prepare, imported))
                self.assertEqual(graph.jobs[checked].deps, (prepare, trained))
                archive = "mu_baseline_formal" if mcs == 9 else "multi_mcs_formal"
                dataset_run = "b_detect_formal" if mcs == 9 else archive
                import_argv = graph.render(imported, ROOT, run)[0]
                train_argv = graph.render(trained, ROOT, run, smoke=True)[0]
                self.assertIn(archive, _arg(import_argv, "--training"))
                self.assertEqual(_arg(import_argv, "--training"), _arg(train_argv, "--dataset"))
                self.assertEqual(_arg(import_argv, "--validation"), _arg(train_argv, "--validation"))
                for selection in analyze_nrx_long.SELECTIONS:
                    predict, evaluate = [f"{prefix}_{tag}_{selection}" for prefix in ("predict", "eval")]
                    self.assertEqual(set(graph.jobs[predict].deps), {prepare, trained, checked})
                    self.assertEqual(graph.jobs[evaluate].deps, (predict,))
                    self.assertIn(evaluate, graph.jobs["analyze_nrx_long"].deps)
                    prediction_argv = graph.render(predict, ROOT, run, smoke=True)[0]
                    eval_argv = graph.render(evaluate, ROOT, run, smoke=True)[0]
                    self.assertEqual(_arg(prediction_argv, "--checkpoint"), selection)
                    self.assertEqual(_arg(prediction_argv, "--dataset"), _arg(eval_argv, "--dataset"))
                    self.assertEqual(_arg(prediction_argv, "--points"), _arg(eval_argv, "--points"))
                    self.assertIn(dataset_run, _arg(eval_argv, "--dataset-reference"))
                    self.assertEqual(_arg(eval_argv, "--stop"), "fixed")
                    self.assertIn("--per-frame", eval_argv)
                    self.assertEqual(eval_argv.count("--receiver"), 1)
        self.assertEqual(graph.jobs["report"].deps, ("analyze_nrx_long",))


class C2ArtifactTests(unittest.TestCase):
    def test_import_archive_hash_and_shared_validation(self):
        experiment, _ = load_experiment(CONFIGS / "experiments/nrx_mu_long_mcs9_u2r4.toml")
        source = {"upstream": "upstream", "upstream_lock": asdict(experiment.source)}
        descriptor = resolve_native_experiment(experiment, ROOT, source)
        with TemporaryDirectory(dir=ROOT) as temporary:
            root = Path(temporary)
            paths = {key: root / key for key in ("training", "validation")}
            metadata = {}
            bindings = {}
            for role, path in paths.items():
                validation = role == "validation"
                count = 4096 if validation else 640000
                metadata[path] = dict(status="completed", frames=count, shards=[{"frames": count}],
                                      system_config=descriptor["system_config"], identity=dict(
                                          kind="validation" if validation else "train", seed=42, batch_size=16),
                                      **{key: descriptor[key] for key in native.TOPOLOGY_FIELDS})
                shards.write_json(path / "manifest.json", metadata[path])
                bindings["validation_sha256" if validation else "train_42_sha256"] = shards.sha256(path / "manifest.json")
            descriptor["nrx_cycle"].update(bindings)
            experiment_path = root / "experiment.json"
            shards.write_json(experiment_path, descriptor)
            with patch.object(shards, "read_manifest", side_effect=metadata.__getitem__):
                check = import_nrx_cycle_data.import_data(experiment_path, 42, *paths.values(), root / "out")
                self.assertEqual(check["nrx_cycle"]["validation_data"], bindings["validation_sha256"])
                self.assertEqual(check["archives"]["training"]["frames"], 640000)
                with self.assertRaisesRegex(ValueError, "bound formal archive"):
                    import_nrx_cycle_data.import_data(experiment_path, 43, *paths.values(), root / "wrong-seed")
                with (paths["validation"] / "manifest.json").open("a") as stream:
                    stream.write("\n")
                with self.assertRaisesRegex(ValueError, "bound formal archive"):
                    import_nrx_cycle_data.import_data(experiment_path, 42, *paths.values(), root / "changed")

    def test_nrx_prediction_prefix_contract(self):
        points = (("tdl-a", 0.), ("double-tdl", 6.))
        manifest = {"layout_version": 2, "num_tx": 2, "num_rx_ant": 4, "ue_table": [], "layout_id": "layout",
                    "layout": {}, "shards": [{"observations": "a", "channel": "tdl-a", "snr_db": 0., "frames": 2},
                                             {"observations": "b", "channel": "tdl-a", "snr_db": 0., "frames": 8},
                                             {"observations": "c", "channel": "double-tdl", "snr_db": 6., "frames": 8}]}
        record = dict(status="completed", dataset_sha256="f" * 64, diagnostic=True, formal=False,
                      coverage=dict(points=[list(point) for point in points], frames_per_point=4),
                      shards=[dict(observations=name, frames=size) for name, size in (("a", 2), ("b", 2), ("c", 4))],
                      **{key: manifest[key] for key in shards.MU_LAYOUT_FIELDS})
        result = _prediction_entries(ROOT, "f" * 64, manifest, recorded=record, points=points, frames_per_point=4)
        self.assertEqual(tuple(result), ("a", "b", "c"))
        with self.assertRaisesRegex(ValueError, "diagnostic evaluation"):
            _prediction_entries(ROOT, "f" * 64, manifest, recorded=record)
        record["shards"][1]["frames"] = 4
        with self.assertRaisesRegex(ValueError, "prefix shard coverage"):
            _prediction_entries(ROOT, "f" * 64, manifest, recorded=record, points=points, frames_per_point=4)

    def test_one_step_c2_smoke_acceptance(self):
        experiment = small_experiment()
        options = TrainOptions.from_experiment(experiment, "outer", 42, steps=1, validation_frames=4)
        with TemporaryDirectory(dir=ROOT) as temporary:
            output = Path(temporary) / "training"
            train(experiment, "cpu", options, output, ROOT)
            with patch("fm_receiver.training.c2.load_experiment", return_value=(experiment, ())):
                accepted = check_c2_training(output, "turbo", "u2r4", 42, smoke=True)
                self.assertEqual((accepted["step"], accepted["formal_training"]), (1, False))
                with self.assertRaisesRegex(ValueError, "configured topology"):
                    check_c2_training(output, "turbo", "u2r4", 42)

    def test_c2_analysis_self_test(self):
        analyze_c2.self_test()

    def test_nrx_analysis_self_test(self):
        analyze_nrx_long.self_test()
