"""CPU acceptance tests for the frozen M5 experiment and artifact checks."""

from contextlib import redirect_stderr, redirect_stdout
import csv
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import torch

from fm_receiver.config import load_experiment, load_testset
from fm_receiver.data import datasets, shards
from fm_receiver.decoders.tb import bp20_contract
from fm_receiver.jobs.graph import load_pipeline
from fm_receiver.nrx import native
from scripts import analyze_mu_baseline as analysis
from scripts.check_training import check_training

ROOT = Path(__file__).resolve().parents[1]


class MuBaselineConfigTests(unittest.TestCase):
    def test_frozen_training_and_export(self):
        for topology in analysis.TOPOLOGIES:
            for receiver, stage in (("b1", "outer"), ("nrx", "nrx")):
                with self.subTest(topology=topology, receiver=receiver):
                    experiment, _ = load_experiment(ROOT / f"configs/experiments/{receiver}_mu_{topology}.toml")
                    self.assertEqual(experiment.training.seeds, (42, 43))
                    self.assertEqual((experiment.link.system.layout_version, experiment.link.system.num_tx,
                                      experiment.link.system.num_rx_ant), (2, int(topology[1]), 4))
                    config = experiment.training.stages[stage]
                    self.assertEqual((config.steps, config.patience, config.batch_size, config.microbatch,
                                      config.eval_interval, config.validation_frames), (40000, 161, 16, 4, 250, 4096))
                    data = config.data
                    self.assertEqual((data.channels, data.channel_weights, data.snr_db),
                                     (("tdl-a",), (1.,), (-8., 8.)))
                    self.assertEqual((data.train_seed_base, data.seed_stride, data.validation_seed_base),
                                     (1000000, 1000000, 50000000))
                    bases = [data.train_seed_base + seed * data.seed_stride for seed in (42, 43)]
                    self.assertLess(bases[0] + config.steps * config.batch_size - 1, bases[1])
                    gate = experiment.training.overfit
                    self.assertEqual((gate.channel, gate.frames, gate.snr_db, gate.max_steps, gate.mapper_ber_max),
                                     ("awgn", 64, 2., 4000, 1e-3))
                    if receiver == "nrx":
                        with patch.object(datasets, "E2EModel"), patch.object(datasets, "seed_all"), \
                             patch.object(datasets, "_export") as export:
                            datasets.export_training(experiment, stage, 43, "train", ROOT / "unused", "cpu", ROOT)
                        self.assertEqual(sum(entry["frames"] for entry in export.call_args.args[3]), 640000)

    def test_testset_grid_frame_counts_and_seed_coordinates(self):
        nominal = set()
        for topology, base in zip(analysis.TOPOLOGIES, (96000000, 97000000), strict=True):
            testset, config, _ = load_testset(ROOT / f"configs/testsets/mu_{topology}_test.toml")
            self.assertEqual((config.system.layout_version, config.system.num_tx, config.system.num_rx_ant),
                             (2, int(topology[1]), 4))
            self.assertEqual(testset.channels, ("tdl-a", "double-tdl"))
            self.assertEqual(testset.snr_db, tuple(i / 2 for i in range(-12, 21)))
            self.assertEqual((testset.frames_per_point, testset.evaluation.stop), (2048, "fixed"))
            self.assertEqual((testset.seed_base, testset.channel_seed_stride), (base, 10000))
            with patch.object(datasets, "E2EModel"), patch.object(datasets, "seed_all"), \
                 patch.object(datasets, "_export") as export:
                datasets.make_testset(testset, config, ROOT / "unused", "cpu", ROOT)
            points = export.call_args.kwargs["points"]
            self.assertEqual(len(points), 66)
            self.assertEqual(sum(entry["frames"] for entry in export.call_args.args[3]), 135168)
            for i, point in enumerate(points):
                self.assertEqual((point["seed"], point["first_frame_id"]), (base + 10000 * (i // 33) + i % 33,
                                                                            2048 * i))
                self.assertNotIn(point["seed"], nominal)
                nominal.add(point["seed"])


class MuBaselineCheckpointTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory(dir=ROOT / ".cache/tmp")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.nrx = self.root / "nrx"
        self.last = self.write_tf_checkpoint("last/ckpt-40000")
        self.best = self.write_tf_checkpoint("best/ckpt-1250")
        self.manifest = {"status": "completed", "formal_training": True, "step": 40000,
                         "identity": {"experiment": "m5", "seed": 43, "overfit": False},
                         "best_checkpoint": "best/ckpt-1250",
                         "best_checkpoint_hashes": native.checkpoint_hashes(self.best, self.nrx)}
        self.pointer = {"step": 40000, "checkpoint": "last/ckpt-40000",
                        "checkpoint_hashes": native.checkpoint_hashes(self.last, self.nrx)}
        shards.write_json(self.nrx / "manifest.json", self.manifest)
        shards.write_json(self.nrx / "resume.json", self.pointer)

    def write_tf_checkpoint(self, name):
        prefix = self.nrx / name
        prefix.parent.mkdir(parents=True, exist_ok=True)
        for suffix in (".index", ".data-00000-of-00001"):
            prefix.with_suffix(suffix).write_text(name)
        return prefix

    def predict(self, selection, *, multi_user=True):
        experiment = self.root / "experiment.json"
        output = self.root / "predictions"
        shards.write_json(experiment, {"sources": {"upstream": "source"}, "layout_version": 2 if multi_user else 1})
        argv = ["nrx_worker.py", "predict", "--experiment", str(experiment), "--dataset", str(self.root / "data"),
                "--output", str(output), "--device", "cpu", "--seed", "43", *selection]
        tf = Mock()
        restored = tf.train.Checkpoint.return_value.restore.return_value
        restored.assert_existing_objects_matched = Mock(return_value=restored)
        with patch("sys.argv", argv), patch.object(native, "configure", return_value=tf), \
             patch.object(native, "Frontend"), patch.object(native, "implementation_record"), \
             patch.object(native, "experiment_fingerprint", return_value="m5"), \
             patch.object(native, "read_manifest", return_value={"layout_file": "grid.npz", "layout_sha256": "x"}), \
             patch.object(native, "verify_file"), patch.object(native, "load_npz"), \
             patch.object(native, "dataset", return_value=iter([(None, {"y": [0]}, None)])), \
             patch.object(native, "predict_dataset") as predict:
            self.assertEqual(native.main(self.root), 0)
            return tf.train.Checkpoint.return_value.restore.call_args.args[0], predict.call_args.kwargs["training"]

    def test_predict_checkpoint_selection_and_record(self):
        for flags, path, step, chosen, hashes in (
            (("--checkpoint-dir", str(self.nrx), "--checkpoint", "last"), self.last, 40000, "last",
             self.pointer["checkpoint_hashes"]),
            (("--checkpoint-dir", str(self.nrx), "--checkpoint", "best"), self.best, 1250, "best",
             self.manifest["best_checkpoint_hashes"]),
            (("--checkpoint-dir", str(self.nrx)), self.best, 1250, "best", self.manifest["best_checkpoint_hashes"]),
            (("--checkpoint", str(self.nrx)), self.best, 1250, "best", self.manifest["best_checkpoint_hashes"]),
        ):
            with self.subTest(flags=flags):
                restored, record = self.predict(flags)
                self.assertEqual(restored, str(path))
                self.assertEqual(record, {
                    "training_seed": 43, "training_step": step, "checkpoint_selection": chosen,
                    "checkpoint_identity": {"prefix": str(path.relative_to(self.nrx)), "file_sha256": hashes},
                })
        self.assertEqual(self.predict(("--checkpoint", str(self.nrx)), multi_user=False), (str(self.best), None))

    def test_predict_last_rejects_wrong_step_or_hash(self):
        flags = ("--checkpoint-dir", str(self.nrx), "--checkpoint", "last")
        shards.write_json(self.nrx / "resume.json", self.pointer | {"step": 39999})
        with self.assertRaisesRegex(ValueError, "step differs"):
            self.predict(flags)
        shards.write_json(self.nrx / "resume.json", self.pointer)
        self.last.with_suffix(".index").write_text("changed bytes")
        with self.assertRaisesRegex(ValueError, "files or digests differ"):
            self.predict(flags)

    def test_training_checks_formal_status_step_seed_and_b1_digest(self):
        b1 = self.root / "b1"
        b1.mkdir()
        checkpoint = b1 / "last.pt"
        torch.save({"format_version": 2, "model_kind": "outer", "layout_id": "m5", "step": 40000,
                    "bp_contract": bp20_contract(),
                    "signature": {"seed": 43, "label": "b1_mu_u2r4", "overfit": False}}, checkpoint)
        manifest = {"status": "completed", "formal_training": True, "step": 40000, "seed": 43,
                    "layout_id": "m5", "label": "b1_mu_u2r4", "stage": "outer",
                    "last_checkpoint_sha256": shards.sha256(checkpoint)}
        shards.write_json(b1 / "manifest.json", manifest)
        self.assertEqual(check_training(b1, self.nrx, "u2r4", 43)["nrx"]["checkpoint_selection"], "last")
        for changes in ({"status": "early_stopped"}, {"formal_training": False}, {"step": 39999}):
            shards.write_json(self.nrx / "manifest.json", self.manifest | changes)
            with self.assertRaisesRegex(ValueError, "NRX must be completed"):
                check_training(b1, self.nrx, "u2r4", 43)
        shards.write_json(self.nrx / "manifest.json", self.manifest | {"identity": self.manifest["identity"] | {"seed": 42}})
        with self.assertRaisesRegex(ValueError, "NRX training seed differs"):
            check_training(b1, self.nrx, "u2r4", 43)
        shards.write_json(self.nrx / "manifest.json", self.manifest)
        checkpoint.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Checkpoint changed"):
            check_training(b1, self.nrx, "u2r4", 43)


class MuBaselineAnalysisTests(unittest.TestCase):
    def test_self_test(self):
        with patch("sys.argv", ["analyze_mu_baseline.py", "--self-test"]), redirect_stdout(io.StringIO()) as out:
            analysis.main()
        self.assertIn("M5 self-test passed", out.getvalue())

    def test_formal_end_to_end(self):
        with TemporaryDirectory(dir=ROOT / ".cache/tmp") as temporary:
            root = Path(temporary)
            evaluations = analysis._synthetic_evaluations(root, diagnostic=False, topology="u1r4")
            output = root / "out"
            argv = ["analyze_mu_baseline.py", "--topology", "u1r4", "--eval-42", str(evaluations[42]),
                    "--eval-43", str(evaluations[43]), "--output", str(output)]
            manifest_path = evaluations[43] / "manifest.json"
            manifest = shards.read_json(manifest_path)
            shards.write_json(manifest_path, manifest | {"diagnostic": True})
            with patch("sys.argv", argv), redirect_stderr(io.StringIO()) as stderr:
                with self.assertRaises(SystemExit) as result:
                    analysis.main()
                self.assertEqual(result.exception.code, 2)
                self.assertIn("rejects diagnostic", stderr.getvalue())
                self.assertFalse(output.exists())
            shards.write_json(manifest_path, manifest)
            with patch("sys.argv", argv), patch.object(analysis, "REPLICATES", 32):
                analysis.main()
            with (output / "x10.csv").open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 20)
            with (output / "high_snr_points.csv").open() as stream:
                rows = list(csv.DictReader(stream))
                self.assertEqual(len(rows), 2 * 9 * 5 * 2)
                self.assertEqual({row["channel"] for row in rows}, {"TDL-B"})
            self.assertTrue(shards.read_json(output / "manifest.json")["formal"])


class MuBaselinePipelineTests(unittest.TestCase):
    def test_expansion_dependencies_artifacts_and_smoke(self):
        pipeline = load_pipeline(ROOT / "configs/pipelines/mu_baseline.toml")
        self.assertEqual(len(pipeline.jobs), 47)
        run = ROOT / "run"
        report = set()
        for t in analysis.TOPOLOGIES:
            t_jobs = {"testset": (), "nrx_prepare": (), "nrx_overfit_data": (), "nrx_validation": (),
                      "oracle": (f"nrx_overfit_data_{t}",), "nrx_probe": (f"nrx_prepare_{t}", f"oracle_{t}"),
                      "analyze": (f"eval_{t}_42", f"eval_{t}_43")}
            for name, deps in t_jobs.items():
                self.assertEqual(set(pipeline.jobs[f"{name}_{t}"].deps), set(deps))
            report.add(f"analyze_{t}")
            for seed in analysis.SEEDS:
                suffix = f"{t}_{seed}"
                report.add(f"eval_{suffix}")
                deps = {"b1_gate": (), "b1_train": (f"b1_gate_{suffix}",),
                        "nrx_gate": (f"nrx_prepare_{t}", f"nrx_probe_{t}", f"nrx_overfit_data_{t}"),
                        "nrx_train_data": (f"nrx_gate_{suffix}",),
                        "nrx_train": (f"nrx_train_data_{suffix}", f"nrx_validation_{t}", f"nrx_prepare_{t}"),
                        "train_check": (f"b1_train_{suffix}", f"nrx_train_{suffix}"),
                        "nrx_predict_last": (f"train_check_{suffix}", f"testset_{t}", f"nrx_prepare_{t}"),
                        "eval": (f"testset_{t}", f"b1_train_{suffix}", f"train_check_{suffix}",
                                 f"nrx_predict_last_{suffix}")}
                for name, dependencies in deps.items():
                    self.assertEqual(set(pipeline.jobs[f"{name}_{suffix}"].deps), set(dependencies))
                self.assertIn(f"nrx_train_{suffix}", pipeline.references[f"nrx_predict_last_{suffix}"])
                for receiver in ("b1", "nrx"):
                    gate = f"{receiver}_gate_{suffix}"
                    self.assertIn("--overfit", pipeline.render(gate, ROOT, run)[0])
                    self.assertNotIn("--overfit", pipeline.render(gate, ROOT, run, smoke=True)[0])
                    job = f"{receiver}_train_{suffix}"
                    self.assertNotIn("--steps", pipeline.render(job, ROOT, run)[0])
                    rendered = pipeline.render(job, ROOT, run, smoke=True, resume=True)[0]
                    self.assertEqual(rendered[rendered.index("--steps") + 1], "1")
                    self.assertIn("--resume", rendered)
                argv = pipeline.render(f"eval_{suffix}", ROOT, run)[0]
                self.assertEqual(argv[argv.index("--stop") + 1], "fixed")
                self.assertIn("--per-frame", argv)
                self.assertIn(f"topology={t}", argv)
                self.assertIn(f"training_seed={seed}", argv)
        self.assertEqual(set(pipeline.jobs["report"].deps), report)
