"""CPU acceptance tests for the B-stage experiment."""

from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from fm_receiver.channels import mu_frame_seeds
from fm_receiver.config import load_experiment, load_testset
from fm_receiver.data import datasets, shards
from fm_receiver.decoders.tb import bp20_contract
from fm_receiver.jobs.controller import _compatible
from fm_receiver.jobs.graph import load_pipeline
from fm_receiver.nrx.experiment import experiment_fingerprint, resolve_native_experiment
from fm_receiver.nrx.native import checkpoint_hashes
from fm_receiver.receivers.registry import parse_receiver
from fm_receiver.runtime import prepare_cache
from fm_receiver.training import trainer
from fm_receiver.training.m5 import check_training
from fm_receiver.training.stages import TrainOptions
from scripts import analyze_b as analysis
from scripts.check_md_training import check_md_training
from scripts.import_m5_weights import import_weights

ROOT = Path(__file__).resolve().parents[1]
FROZEN_STATS = {
    "u1r4": "34e8adac2840551ff33f2aa3f1dbc131b4593ccdfc5a2d2c9680b985070bf65a",
    "u2r4": "46f65eca441e51c136a96ee3ce918d2224434706a1e1f8923037d5f9d366d877",
}


class BConfigTests(unittest.TestCase):
    def test_frozen_testsets_and_seed_ranges(self):
        nominal = set()
        frame_intervals = []
        training_ranges = set()
        calibration = set()
        for topology in analysis.TOPOLOGIES:
            stats = ROOT / f"configs/channel_stats/tdl_a_100ns_3mps_{topology}.npz"
            metadata = shards.read_json(stats.with_suffix(".json"))
            self.assertEqual(shards.sha256(stats), FROZEN_STATS[topology])
            self.assertEqual(metadata["sha256"], FROZEN_STATS[topology])
            self.assertEqual(metadata["seed_base"], 880000000)
            calibration.update(range(metadata["seed_base"], metadata["seed_base"] + metadata["batches"]))
            for receiver, stage in (("b1_mu", "outer"), ("nrx_mu", "nrx"), ("md_cal", "md"),
                                    ("md_pdp", "md"), ("md_cnn", "md")):
                experiment, _ = load_experiment(ROOT / f"configs/experiments/{receiver}_{topology}.toml")
                options = experiment.training.stages[stage]
                data = options.data
                self.assertEqual((options.steps, options.batch_size, options.validation_frames), (40000, 16, 4096))
                self.assertEqual(experiment.training.seeds, analysis.SEEDS)
                training_ranges.add((data.validation_seed_base, options.validation_frames))
                training_ranges.add((experiment.training.overfit.seed_base, experiment.training.overfit.frames))
                for seed in experiment.training.seeds:
                    training_ranges.add((data.train_seed_base + seed * data.seed_stride,
                                         options.steps * options.batch_size))
                if stage == "md":
                    gate = experiment.training.overfit
                    self.assertEqual((gate.frames, gate.snr_db, gate.max_steps, gate.mapper_ber_max), (64, 20., 200, 0.))
                    self.assertEqual((options.learning_rate, experiment.training.weight_decay,
                                      experiment.training.gradient_clip), (1e-3, 0., 1.))
            for name, base, channels in (("b", (97 + int(topology[1])) * 1000000, analysis.CHANNELS),
                                         ("mu", (95 + int(topology[1])) * 1000000, ("tdl-a", "double-tdl"))):
                testset, config, _ = load_testset(ROOT / f"configs/testsets/{name}_{topology}_test.toml")
                self.assertEqual((config.system.layout_version, config.system.num_tx, config.system.num_rx_ant),
                                 (2, int(topology[1]), 4))
                self.assertEqual(testset.channels, channels)
                self.assertEqual(testset.snr_db, tuple(i / 2 for i in range(-12, 21)))
                self.assertEqual((testset.frames_per_point, testset.evaluation.stop, testset.store_channel),
                                 (2048, "fixed", name == "b"))
                self.assertEqual((testset.seed_base, testset.channel_seed_stride), (base, 10000))
                with patch.object(datasets, "E2EModel"), patch.object(datasets, "seed_all"), \
                     patch.object(datasets, "_export") as export:
                    datasets.make_testset(testset, config, ROOT / "unused", "cpu", ROOT)
                points = export.call_args.kwargs["points"]
                self.assertEqual(len(points), 33 * len(channels))
                self.assertEqual(sum(entry["frames"] for entry in export.call_args.args[3]), len(points) * 2048)
                for i, point in enumerate(points):
                    seed, first = base + 10000 * (i // 33) + i % 33, 2048 * i
                    self.assertEqual((point["seed"], point["first_frame_id"]), (seed, first))
                    self.assertNotIn(seed, nominal)
                    nominal.add(seed)
                    frame_intervals.append((seed, first, testset.frames_per_point))
        self.assertTrue(nominal.isdisjoint(calibration))
        for base, length in training_ranges:
            self.assertTrue(nominal.isdisjoint(range(base, base + length)))
        # Also check the actual frame RNG intervals including the four streams per frame.
        coords = (frame_intervals + [(seed, 0, length) for seed, length in training_ranges]
                  + [(seed, 64 * (seed - 880000000), 64) for seed in calibration])
        ranges = []
        modulus = 1 << 64
        for seed, first, length in coords:
            start = mu_frame_seeds(seed, first, 1)[0] % modulus
            end = start + 4 * length
            ranges.append((start, min(end, modulus)))
            if end > modulus:
                ranges.append((0, end % modulus))
        ranges.sort()
        self.assertTrue(all(left[1] <= right[0] for left, right in zip(ranges, ranges[1:])))

    def test_pipeline_expansion_dependencies_and_smoke_contract(self):
        pipeline = load_pipeline(ROOT / "configs/pipelines/b_detect.toml")
        self.assertEqual((len(pipeline.jobs), pipeline.max_hours, pipeline.job_max_hours), (55, 72., 12.))
        run = ROOT / "unused"
        for topology in analysis.TOPOLOGIES:
            testset = f"testset_{topology}"
            prepare = f"nrx_prepare_{topology}"
            argv, *_ = pipeline.render(testset, ROOT, run, smoke=True)
            self.assertEqual(argv[argv.index("--frames-per-point") + 1], "4")
            points = datasets.parse_points(argv[argv.index("--points") + 1])
            self.assertEqual({channel for channel, _ in points}, set(analysis.CHANNELS))
            self.assertEqual({snr for channel, snr in points if channel == "double-tdl"}, {6., 8., 10.})
            self.assertLess(len(points), 33)
            for seed in analysis.SEEDS:
                suffix = f"{topology}_{seed}"
                importer, prediction, evaluation = (f"{name}_{suffix}" for name in
                                                    ("import_m5", "nrx_predict_last", "eval"))
                self.assertEqual(pipeline.jobs[importer].deps, (prepare,))
                self.assertTrue(pipeline.jobs[importer].local_only)
                self.assertFalse(pipeline.jobs[importer].gpu)
                report = {"ready": True, "environments": {"main": {"ready": True}}, "worker": {"host": "local"}}
                self.assertTrue(_compatible(pipeline.jobs[importer], report))
                self.assertFalse(_compatible(pipeline.jobs[importer], report | {"worker": {"host": "remote"}}))
                self.assertEqual(set(pipeline.jobs[prediction].deps), {prepare, testset, importer})
                argv, *_ = pipeline.render(prediction, ROOT, run)
                self.assertEqual(argv[argv.index("--checkpoint") + 1], "last")
                self.assertTrue(argv[argv.index("--checkpoint-dir") + 1].endswith(f"/{importer}/output/nrx"))
                checks = set()
                for variant in ("cal", "pdp", "cnn"):
                    gate, train, check = [f"md_{variant}_{name}_{suffix}" for name in ("gate", "train", "check")]
                    checks.add(check)
                    self.assertEqual(pipeline.jobs[train].deps, (gate,))
                    self.assertEqual(pipeline.jobs[check].deps, (train,))
                    gate_argv, *_ = pipeline.render(gate, ROOT, run, smoke=True)
                    self.assertIn("--overfit", gate_argv)
                    self.assertNotIn("--steps", gate_argv)
                    train_argv, *_ = pipeline.render(train, ROOT, run, smoke=True)
                    self.assertEqual(train_argv[train_argv.index("--steps") + 1], "1")
                    check_argv, *_ = pipeline.render(check, ROOT, run, smoke=True)
                    self.assertIn("--smoke", check_argv)
                self.assertEqual(set(pipeline.jobs[evaluation].deps), {testset, importer, prediction, *checks})
                argv, *_ = pipeline.render(evaluation, ROOT, run)
                self.assertEqual(argv[argv.index("--stop") + 1], "fixed")
                self.assertIn("--per-frame", argv)
                self.assertIn(f"topology={topology}", argv)
                self.assertIn(f"training_seed={seed}", argv)
                receivers = [parse_receiver(argv[i + 1]) for i, arg in enumerate(argv) if arg == "--receiver"]
                self.assertEqual([spec.name for spec in receivers], list(analysis.RECEIVERS))
                for spec in receivers:
                    if spec.ce == "lmmse-stats":
                        self.assertEqual(Path(spec.stats), ROOT / f"configs/channel_stats/tdl_a_100ns_3mps_{topology}.npz")
            self.assertEqual(pipeline.jobs[f"analyze_{topology}"].deps, tuple(
                f"eval_{topology}_{seed}" for seed in analysis.SEEDS))
        self.assertEqual(pipeline.jobs["report"].deps, ("analyze_u1r4", "analyze_u2r4"))


class BArtifactTests(unittest.TestCase):
    def setUp(self):
        prepare_cache(ROOT)
        temporary = TemporaryDirectory(dir=ROOT / ".cache/tmp")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "m5"
        self.topology, self.seed = "u2r4", 42
        topology, seed = self.topology, self.seed
        experiment, _ = load_experiment(ROOT / f"configs/experiments/nrx_mu_{topology}.toml")
        resolved = resolve_native_experiment(
            experiment, ROOT, {"upstream": "upstream", "upstream_lock": {
                "repository": experiment.source.repository, "commit": experiment.source.commit,
                "snapshot": "synthetic"}})
        self.experiment = self.root / "experiment.json"
        shards.write_json(self.experiment, resolved)
        b1, nrx, check = (self.source / "jobs" / f"{kind}_{topology}_{seed}" / "output"
                          for kind in ("b1_train", "nrx_train", "train_check"))
        self.b1_manifest = b1 / "manifest.json"
        self.nrx_manifest = nrx / "manifest.json"
        self.pointer = nrx / "resume.json"
        self.train_check = check / "manifest.json"
        self.b1 = b1 / "last.pt"
        self.tf_index = nrx / "last/ckpt-40000.index"
        self.tf_data = nrx / "last/ckpt-40000.data-00000-of-00001"
        b1.mkdir(parents=True)
        self.tf_index.parent.mkdir(parents=True)
        layout = shards.read_json(ROOT / f"configs/channel_stats/tdl_a_100ns_3mps_{topology}.json")["layout_id"]
        label = f"b1_mu_{topology}"
        torch.save({"format_version": 2, "model_kind": "outer", "layout_id": layout, "step": 40000,
                    "bp_contract": bp20_contract(),
                    "signature": {"seed": seed, "label": label, "overfit": False}}, self.b1)
        formal = {"status": "completed", "formal_training": True, "step": 40000}
        shards.write_json(self.b1_manifest, dict(formal, seed=seed, label=label, stage="outer", layout_id=layout,
                                                 config=resolved["system_config"],
                                                 last_checkpoint_sha256=shards.sha256(self.b1)))
        shards.write_json(self.nrx_manifest, dict(formal, identity={
            "experiment": experiment_fingerprint(resolved), "seed": seed, "overfit": False}))
        self.tf_index.write_bytes(b"index")
        self.tf_data.write_bytes(b"data")
        shards.write_json(self.pointer, {"step": 40000, "checkpoint": "last/ckpt-40000",
                                        "checkpoint_hashes": checkpoint_hashes(self.tf_index.with_suffix(""), nrx)})
        shards.write_json(self.train_check, check_training(b1, nrx, topology, seed))

    def test_import_copies_only_committed_files_with_matching_hashes(self):
        output = self.root / "import"
        result = import_weights(self.source, self.experiment, self.topology, self.seed, output)
        expected = {"b1/manifest.json", "b1/last.pt", "nrx/manifest.json", "nrx/resume.json",
                    "nrx/last/ckpt-40000.index", "nrx/last/ckpt-40000.data-00000-of-00001", "train_check.json"}
        self.assertEqual(set(result["files"]), expected)
        self.assertEqual({str(path.relative_to(output)) for path in output.rglob("*") if path.is_file()},
                         {"manifest.json", *expected})
        for name, digest in result["files"].items():
            self.assertEqual(shards.sha256(output / name), digest)
        self.assertTrue(result["formal_training"])

    def test_rejects_bad_weight_hashes_and_identities(self):
        cases = (
            (self.b1, b"tampered", "SHA256 mismatch"),
            (self.tf_index, b"tampered", "SHA256 mismatch"),
            (self.tf_data, b"tampered", "SHA256 mismatch"),
            (self.pointer, {"step": 1}, "step differs"),
            (self.train_check, {"training_seed": 43}, "train_check"),
            (self.train_check, {"topology": "u1r4"}, "train_check"),
            (self.nrx_manifest, {"formal_training": False}, "formal_training"),
            (self.b1_manifest, {"formal_training": False}, "formal_training"),
            (self.experiment, {"data": {}}, "fingerprint differs"),
            (self.experiment, {"num_tx": 1}, "topology or ordered UE table"),
        )
        for index, (path, update, error) in enumerate(cases):
            with self.subTest(file=path.name, error=error):
                original = path.read_bytes()
                changed = update if isinstance(update, bytes) else json.dumps(json.loads(original) | update).encode()
                path.write_bytes(changed)
                output = self.root / f"bad-{index}"
                try:
                    with self.assertRaisesRegex(ValueError, error):
                        import_weights(self.source, self.experiment, self.topology, self.seed, output)
                    self.assertFalse((output / "manifest.json").exists())
                finally:
                    path.write_bytes(original)


class BAnalysisTests(unittest.TestCase):
    def test_self_test_cli(self):
        with patch("sys.argv", ["analyze_b.py", "--self-test"]), redirect_stdout(io.StringIO()) as stdout:
            analysis.main()
        self.assertIn("B analysis self-test passed", stdout.getvalue())

    def test_formal_synthetic_analysis_and_wide_report(self):
        from fm_receiver.evaluation.report import build_report

        with TemporaryDirectory(dir=ROOT / ".cache/tmp") as directory:
            root = Path(directory)
            evaluations, dataset = analysis._synthetic_inputs(root, smoke=False, topology="u1r4")
            checks = []
            for seed, evaluation in evaluations.items():
                manifest = shards.read_json(evaluation / "manifest.json")
                for variant in ("cal", "pdp", "cnn"):
                    check = root / f"{variant}-{seed}"
                    checks.append(check)
                    failed = (variant, seed) == ("cal", 42)
                    result = {"status": "completed", "topology": "u1r4", "training_seed": seed, "variant": variant,
                              "step": 40000, "formal_training": True, "bce_check_passed": not failed,
                              "last_checkpoint_sha256": manifest["receivers"][f"md-{variant}"]["sha256"],
                              "mapper_bce_initial": .2, "mapper_bce_final": .21 if failed else .19,
                              "mapper_bce_tolerance": 1e-4}
                    if failed:
                        result["bce_check_failure"] = "Final Mapper BCE exceeds tolerance"
                    if variant != "cal":
                        result["kbest_validation"] = {"frames": 4096, "mapper_bce": .19, "mapper_ber": .01,
                                                      "llr_saturation_rate": .2, "per_ue": [
                            {"ue": 0, "port": 0, "rnti": 1, "frames": 4096, "mapper_ber": .01}]}
                    if variant == "pdp":
                        shards.save_npz(check / "pdp.npz", R_f=np.eye(48), power=np.full(64, 1 / 64),
                                        delays_s=np.arange(64) * 1e-9)
                        result["pdp"] = {"path": "pdp.npz", "sha256": shards.sha256(check / "pdp.npz"),
                                         "delay_mean_s": 31.5e-9, "delay_second_moment_s2": 1e-15,
                                         "channel_mse_data_re_initial": .02, "channel_mse_data_re_final": .01}
                    shards.write_json(check / "manifest.json", result)
            output = root / "analysis"
            with patch.object(analysis, "REPLICATES", 32):
                result = analysis.analyze(evaluations, "u1r4", dataset, output, md_checks=checks)
            self.assertTrue(result["formal"])
            self.assertEqual(result["bootstrap"]["high_snr_db"], list(analysis.HIGH_SNRS))
            self.assertEqual(result["bootstrap"]["scene_spawn_keys"], {"tdl-a": None, "tdl-c300": [1], "double-tdl": [2]})
            self.assertEqual(len(result["evaluations"][42]["per_frame"]), 99)
            self.assertEqual(len(result["md_checks"]), 6)
            self.assertIn("MD-CAL, seed 42 **failed**", (output / "README.md").read_text())
            self.assertTrue((output / "md_kbest_validation.csv").is_file())
            self.assertIn("tdl_a_R_f", shards.load_npz(output / "pdp_seed_42.npz"))
            with (output / "ood.csv").open() as data:
                rows = [row for row in csv.DictReader(data) if row["a"] == analysis.STATS and row["channel"] == "double-tdl"]
            self.assertEqual(len(rows), 4)
            for row in rows:
                self.assertAlmostEqual(float(row["delta"]), -(.25 * 2 + .5 * 3) / 9)
            with (output / "curves.csv").open() as data:
                self.assertEqual(len(list(csv.DictReader(data))), 2 * 99 * 16 * 2)
            with (output / "recovery.csv").open() as data:
                self.assertEqual({row["channel"] for row in csv.DictReader(data)}, {"tdl-a", "tdl-c300"})
            report = root / "report"
            build_report([evaluations[42]], report, wide=True, analyses=[output])
            self.assertTrue((report / "analysis/u1r4/ood.csv").is_file())
            self.assertTrue((report / "bler_all.png").is_file())
            self.assertTrue((report / "ber_all.pdf").is_file())
            self.assertIn("u1r4 paired analysis", (report / "README.md").read_text())

    def test_cpu_one_step_pdp_check_and_diagnostics(self):
        with TemporaryDirectory(dir=ROOT / ".cache/tmp") as directory:
            root = Path(directory)
            experiment, _ = load_experiment(ROOT / "configs/experiments/md_pdp_u1r4.toml")
            options = TrainOptions.from_experiment(experiment, "md", 42, steps=1, batch_size=4, microbatch=4,
                                                   validation_frames=4)
            run = root / "train"
            trainer.train(experiment, "cpu", options, run, ROOT)
            with self.assertRaisesRegex(ValueError, "step 40000"):
                check_md_training(run, "u1r4", "pdp", 42)
            result = check_md_training(run, "u1r4", "pdp", 42, smoke=True, report_bce_failure=True)
            self.assertEqual(result["step"], 1)
            self.assertTrue(result["diagnostic"])
            self.assertEqual(result["kbest_validation"]["frames"], 4)
            self.assertIn("llr_saturation_rate", result["kbest_validation"])
            self.assertEqual(result["pdp"]["sha256"], shards.sha256(run / "pdp.npz"))
