"""CPU acceptance tests for the frozen multi-MCS experiment and job graph."""

from collections import Counter
from contextlib import redirect_stdout
import io
from pathlib import Path
import tomllib
import unittest
from unittest.mock import patch

from fm_receiver.channels import mu_frame_seeds
from fm_receiver.config import load_experiment, load_testset
from fm_receiver.data import datasets, shards
from fm_receiver.evaluation.paired import evaluate
from fm_receiver.jobs.graph import load_pipeline
from fm_receiver.receivers.registry import parse_receiver
from scripts import analyze_mcs as analysis

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
CHANNELS = ("tdl-a", "tdl-c300", "double-tdl")
TOPOLOGIES = ("u1r4", "u2r4")
SEEDS = (42, 43)
CASES = {(16, "u1r4"): (100000000, 16), (16, "u2r4"): (101000000, 256),
         (22, "u1r4"): (102000000, 64), (22, "u2r4"): (103000000, 256)}
EXPERIMENTS = (("b1_mu", "outer"), ("nrx_mu", "nrx"), ("md_pdp", "md"))
B_SHA256 = {
    "u1r4": "bd4ef42e46941d5ae5a914eda987d312f282bda5c704b00ddd5b70b68220b4b6",
    "u2r4": "be2e1d0512e4cbedef8281f3c18af3cd06a5cad7e7bfed5c9e375cef34e9e0b3",
}


def _point_table(testset):
    return [(channel, snr, testset.seed_base + ci * testset.channel_seed_stride + si,
             (ci * len(testset.snr_db) + si) * testset.frames_per_point)
            for ci, channel in enumerate(testset.channels) for si, snr in enumerate(testset.snr_db)]


def _rng_intervals(seed, first, frames):
    # The PHY hands four consecutive seed values per frame to Torch's uint64 RNG.
    modulus = 1 << 64
    start = mu_frame_seeds(seed, first, 1)[0] % modulus
    end = start + 4 * frames
    return [(start, min(end, modulus))] + ([(0, end % modulus)] if end > modulus else [])


def _toml(path):
    return tomllib.loads(path.read_text())


class MultiMcsConfigTests(unittest.TestCase):
    def test_experiments_freeze_only_the_mcs_and_snr(self):
        for mcs, topology in CASES:
            bounds, gate, md_gate = (([-3., 13.], 13.5, 16.) if mcs == 16 else ([2., 18.], 20., 28.))
            for receiver, stage in EXPERIMENTS:
                with self.subTest(mcs=mcs, topology=topology, receiver=receiver):
                    folder = CONFIGS / "experiments"
                    label = f"{receiver}_mcs{mcs}_{topology}"
                    path = folder / f"{label}.toml"
                    expected = _toml(folder / f"{receiver}_{topology}.toml")
                    expected.update(label=label, system=f"../system/pusch_4prb_mcs{mcs}_{topology}.toml")
                    expected["training"]["overfit"]["snr_db"] = md_gate if stage == "md" else gate
                    expected["training"]["stages"][stage]["data"]["snr_db"] = bounds
                    self.assertEqual(_toml(path), expected)
                    self.assertNotIn("待标定", path.read_text())
                    experiment, _ = load_experiment(path)
                    options = experiment.training.stages[stage]
                    self.assertEqual((options.steps, options.batch_size, options.microbatch, options.eval_interval,
                                      options.validation_frames, options.patience), (40000, 16, 4, 250, 4096, 161))
                    self.assertEqual((options.data.channels, options.data.seed_stride), (("tdl-a",), 1000000))
                    self.assertEqual((experiment.link.system.mcs_index, experiment.training.seeds), (mcs, SEEDS))

    def test_full_point_seed_tables_and_disjoint_streams(self):
        new, old, reserved = [], [], []
        testsets = CONFIGS / "testsets"
        names = {f"mcs{mcs}_{topology}_test" for mcs, topology in CASES}
        for (mcs, topology), (base, _) in CASES.items():
            with self.subTest(mcs=mcs, topology=topology):
                testset, link, _ = load_testset(testsets / f"mcs{mcs}_{topology}_test.toml")
                start = -1 if mcs == 16 else 4
                self.assertEqual(testset.snr_db, tuple(start + i / 2 for i in range(33)))
                self.assertEqual(testset.channels, CHANNELS)
                self.assertEqual((testset.seed_base, testset.channel_seed_stride, testset.frames_per_point,
                                  testset.store_channel, testset.evaluation.stop), (base, 10000, 2048, True, "fixed"))
                self.assertEqual((link.system.mcs_index, link.system.num_tx, link.system.num_rx_ant),
                                 (mcs, int(topology[1]), 4))
                self.assertEqual(analysis.HIGH_SNRS[mcs], testset.snr_db[-9:])
                with patch.object(datasets, "E2EModel"), patch.object(datasets, "seed_all"), \
                     patch.object(datasets, "_export") as export:
                    datasets.make_testset(testset, link, ROOT / "unused", "cpu", ROOT)
                points = export.call_args.kwargs["points"]
                expected = [(channel, start + si / 2, base + 10000 * ci + si, 2048 * (33 * ci + si))
                            for ci, channel in enumerate(CHANNELS) for si in range(33)]
                self.assertEqual([(p["channel"], p["snr_db"], p["seed"], p["first_frame_id"]) for p in points],
                                 expected)
                self.assertEqual(sum(entry["frames"] for entry in export.call_args.args[3]), 99 * 2048)
                new.extend((seed, first, 2048) for _, _, seed, first in expected)
        self.assertEqual(len({seed for seed, _, _ in new}), 396)

        # Includes M5, B, and all four v3 calibration development datasets.
        for path in sorted(testsets.glob("*.toml")):
            if path.stem not in names:
                testset, _, _ = load_testset(path)
                if path.stem == "c4_pilot_mcs22_u2r4_test":
                    # The C4 treatment reuses the TDL-A coordinates of its frozen control.
                    control, _, _ = load_testset(testsets / "mcs22_u2r4_test.toml")
                    self.assertEqual(testset.frames_per_point, control.frames_per_point)
                    self.assertEqual(_point_table(testset), [point for point in _point_table(control)
                                                             if point[0] == "tdl-a"])
                    continue
                old.extend((seed, first, testset.frames_per_point) for _, _, seed, first in _point_table(testset))
        for path in sorted((CONFIGS / "channel_stats").glob("*.json")):
            meta = shards.read_json(path)
            self.assertEqual(meta["seed_base"], 880000000)
            old.extend((meta["seed_base"] + i, meta["first_frame_id"] + i * meta["batch_size"], meta["batch_size"])
                       for i in range(meta["batches"]))

        for path in sorted((CONFIGS / "experiments").rglob("*.toml")):
            experiment, _ = load_experiment(path)
            training = experiment.training
            if training is None:
                continue
            gate = training.overfit
            if gate is not None:
                old.append((gate.seed_base, 0, gate.frames))
                reserved.append(range(gate.seed_base, gate.seed_base + gate.frames))
            for stage in training.stages.values():
                data = stage.data
                streams = [(data.validation_seed_base, stage.validation_frames)]
                streams.extend((data.train_seed_base + seed * data.seed_stride, stage.steps * stage.batch_size)
                               for seed in training.seeds)
                old.extend((base, 0, frames) for base, frames in streams if frames)
                reserved.extend(range(base, base + frames) for base, frames in streams)
        old_seeds = {seed for seed, _, _ in old}
        for seed, _, _ in new:
            self.assertNotIn(seed, old_seeds)
            self.assertFalse(any(seed in span for span in reserved))

        new_intervals = sorted(span for coords in new for span in _rng_intervals(*coords))
        self.assertTrue(all(a[1] <= c[0] for a, c in zip(new_intervals, new_intervals[1:])))
        existing = {span for coords in old for span in _rng_intervals(*coords)}
        for start, end in new_intervals:
            self.assertTrue(all(old_end <= start or end <= old_start for old_start, old_end in existing))


class MultiMcsPipelineTests(unittest.TestCase):
    def setUp(self):
        self.pipeline = load_pipeline(CONFIGS / "pipelines/multi_mcs.toml")
        self.run = ROOT / "unused"

    def _argv(self, name, *, smoke=False):
        return self.pipeline.render(name, ROOT, self.run, smoke=smoke)[0]

    def test_expansion_dependencies_and_smoke(self):
        jobs = self.pipeline.jobs
        self.assertEqual((len(jobs), self.pipeline.max_hours, self.pipeline.job_max_hours), (117, 96., 12.))
        self.assertEqual(Counter(name.split("_mcs")[0] for name in jobs), {
            "testset": 4, "nrx_prepare": 4, "nrx_overfit_data": 4, "oracle": 4, "nrx_probe": 4,
            "nrx_validation": 4, "b1_gate": 8, "b1_train": 8, "nrx_gate": 8, "nrx_train_data": 8,
            "nrx_train": 8, "md_pdp_gate": 8, "md_pdp_train": 8, "md_pdp_check": 8,
            "train_check": 8, "nrx_predict_last": 8, "eval": 8, "eval_ep": 2,
            "analyze_u1r4": 1, "analyze_u2r4": 1, "report": 1,
        })
        for (mcs, topology), (_, k) in CASES.items():
            tag = f"mcs{mcs}_{topology}"
            testset, prepare, overfit, oracle, probe, validation = (
                f"{name}_{tag}" for name in ("testset", "nrx_prepare", "nrx_overfit_data", "oracle", "nrx_probe",
                                            "nrx_validation"))
            argv = self._argv(testset, smoke=True)
            self.assertEqual(argv[argv.index("--frames-per-point") + 1], "4")
            points = datasets.parse_points(argv[argv.index("--points") + 1])
            self.assertEqual({channel for channel, _ in points}, set(CHANNELS))
            self.assertLess(len(points), 33)
            high = {snr for channel, snr in points if channel == "double-tdl"}
            self.assertEqual(high, {analysis.HIGH_SNRS[mcs][i] for i in (0, 4, 8)})
            self.assertTrue(high <= {snr for channel, snr in points if channel == "tdl-a"})
            self.assertEqual(jobs[oracle].deps, (overfit,))
            self.assertEqual(jobs[probe].deps, (prepare, oracle))
            self.assertNotIn("--frames", self._argv(overfit, smoke=True))
            for seed in SEEDS:
                suffix = f"{tag}_{seed}"
                b1_gate, b1, nrx_gate, train_data, nrx, md_gate, md, md_check, check, predict, ev = (
                    f"{name}_{suffix}" for name in ("b1_gate", "b1_train", "nrx_gate", "nrx_train_data", "nrx_train",
                                                    "md_pdp_gate", "md_pdp_train", "md_pdp_check", "train_check",
                                                    "nrx_predict_last", "eval"))
                for job, deps in ((b1, {b1_gate}), (nrx_gate, {prepare, probe, overfit}), (train_data, {nrx_gate}),
                                  (nrx, {train_data, validation, prepare}), (md, {md_gate}), (md_check, {md}),
                                  (check, {b1, nrx}), (predict, {check, testset, prepare}),
                                  (ev, {testset, md_check, check, predict})):
                    self.assertEqual(set(jobs[job].deps), deps)
                for gate in (b1_gate, nrx_gate, md_gate):
                    args = self._argv(gate, smoke=True)
                    self.assertIn("--overfit", args)
                    self.assertNotIn("--steps", args)
                for train in (b1, nrx, md):
                    args = self._argv(train, smoke=True)
                    self.assertEqual(args[args.index("--steps") + 1], "1")
                    self.assertNotIn("--batch-size", args)
                    self.assertNotIn("--microbatch", args)
                for check_job in (md_check, check):
                    args = self._argv(check_job, smoke=True)
                    self.assertEqual(args[args.index("--mcs") + 1], str(mcs))
                    self.assertIn("--smoke", args)
                    self.assertFalse(jobs[check_job].gpu)
                args = self._argv(predict)
                self.assertEqual(args[args.index("--checkpoint") + 1], "last")
                args = self._argv(ev)
                self.assertIn("--per-frame", args)
                self.assertEqual(args[args.index("--stop") + 1], "fixed")
                arms = {arm.name: arm for arm in (parse_receiver(args[i + 1]) for i, arg in enumerate(args)
                                                  if arg == "--receiver")}
                self.assertEqual(set(arms), set(analysis.RECEIVERS))
                self.assertEqual((arms["ep"].l, arms["ep"].beta), (10, .9))
                for name, arm in arms.items():
                    self.assertIsNone(arm.microbatch)
                    self.assertIsNone(arm.re_chunk)
                    if name in analysis.b.CLASSICAL:
                        self.assertEqual((arm.ce, arm.det), (analysis.b.CLASSICAL[name]["ce"], name.split("-", 1)[1]))
                    if name.endswith("-kbest"):
                        self.assertEqual(arm.k, k)
                    if name.startswith("stats-"):
                        self.assertEqual(Path(arm.stats).name, f"tdl_a_100ns_3mps_{tag}.npz")
        for topology in TOPOLOGIES:
            job = jobs[f"analyze_{topology}"]
            self.assertTrue(job.local_only)
            self.assertFalse(job.gpu)
            self.assertEqual(set(job.deps), {f"eval_mcs{mcs}_{topology}_{seed}" for mcs in (16, 22) for seed in SEEDS}
                             | {f"eval_ep_mcs9_{topology}"})
        self.assertEqual(set(jobs["report"].deps), {"analyze_u1r4", "analyze_u2r4"})
        self.assertFalse(jobs["report"].gpu)

    def test_mcs9_ep_uses_the_frozen_b_manifest(self):
        self.assertEqual(analysis.FROZEN_B_SHA256, B_SHA256)
        for topology, digest in B_SHA256.items():
            job = f"eval_ep_mcs9_{topology}"
            self.assertTrue(self.pipeline.jobs[job].local_only)
            args = self._argv(job)
            folder = ROOT / "results/runs/b_detect_formal/jobs"
            dataset = folder / f"testset_{topology}" / "output"
            self.assertEqual(args[args.index("--dataset") + 1], str(dataset))
            self.assertEqual(args[args.index("--dataset-sha256") + 1], digest)
            self.assertEqual(args.count("--receiver"), 1)
            self.assertEqual(args[args.index("--receiver") + 1], "ep=ep:l=10,beta=0.9")
            self.assertEqual(args[args.index("--stop") + 1], "fixed")
            self.assertIn("--per-frame", args)
            self.assertNotIn("--frames-per-point", args)
            smoke = self._argv(job, smoke=True)
            self.assertEqual(smoke[smoke.index("--frames-per-point") + 1], "4")
            if dataset.exists():
                self.assertEqual(shards.sha256(dataset / "manifest.json"), digest)
                for seed in SEEDS:
                    manifest = shards.read_json(folder / f"eval_{topology}_{seed}/output/manifest.json")
                    self.assertEqual(manifest["dataset_sha256"], digest)
                    self.assertEqual(manifest["identity"]["dataset_sha256"], digest)
        # A mismatch fails before any PHY/receiver construction, even in a checkout without data.
        with patch("fm_receiver.evaluation.paired.shards.sha256", return_value="a" * 64), patch(
                "fm_receiver.evaluation.paired.shards.read_manifest") as read:
            with self.assertRaisesRegex(ValueError, "Dataset manifest SHA256 differs"):
                evaluate(ROOT / "dataset", ["ep=ep"], ROOT / "unused", ROOT, device="cpu",
                         dataset_sha256_expected="b" * 64)
            read.assert_not_called()

    def test_analysis_self_test(self):
        output = io.StringIO()
        with redirect_stdout(output):
            analysis.self_test()
        self.assertIn("Multi-MCS analysis self-test passed", output.getvalue())
