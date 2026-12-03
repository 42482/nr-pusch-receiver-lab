"""CPU acceptance tests for C1 trajectories, persisted diagnostics and pairing."""

from contextlib import redirect_stdout
from dataclasses import replace
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from fm_receiver.builders import build_classical_receiver, build_pusch
from fm_receiver.config import load_testset
from fm_receiver.data import datasets, shards
from fm_receiver.evaluation import paired
from fm_receiver.jobs.graph import load_pipeline
from fm_receiver.receivers.registry import build_receiver, parse_receiver
from fm_receiver.turbo import oracle
from fm_receiver.turbo.da_ce import DataAidedChannelEstimator
from fm_receiver.turbo.receiver import PILOT_2D_VARIANTS, PilotOnly2DReceiver, TurboReceiver
from fm_receiver.turbo.symbols import mapper_llr_to_symbols
from scripts import analyze_c

from . import test_turbo_components as fixtures

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache/tmp"
TURBO = {name: f"{name}=turbo:variant={name},iterations=4" for name in analyze_c.VARIANTS}
ROBUST = "robust-lmmse=classical:ce=lmmse-robust,det=lmmse"
GENIE = "genie-lmmse=classical:ce=genie,det=lmmse"


class TurboReceiverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(4)
        cls.links, cls.configs = {}, {}
        for users in (1, 2):
            _, config, _ = load_testset(ROOT / f"configs/testsets/b_u{users}r4_test.toml")
            cls.configs[users] = config
            cls.links[users] = build_pusch(config, "cpu")

    static_fixture = fixtures.TurboComponentsTests.static_fixture

    @torch.inference_mode()
    def test_first_round_matches_baselines(self):
        for users, components in self.links.items():
            obs, _, _, _, h = self.static_fixture(users)
            y = obs.y + 1.4 * fixtures.noise_sample(obs.y.shape, 815, obs.y.dtype)
            obs = replace(obs, y=y, no=torch.tensor([1.8, 2.3]))
            robust = build_classical_receiver(components, "lmmse-robust", "lmmse")(obs)
            genie = build_classical_receiver(components, "genie", "lmmse").infer_genie(obs, h)
            pilot_only = build_receiver("t0-2d", components)(obs)
            for variant in TURBO:
                with self.subTest(users=users, variant=variant):
                    receiver = build_receiver("turbo", components, variant=variant, iterations=4)
                    if variant == "genie-t1":
                        with self.assertRaisesRegex(ValueError, "infer_genie"):
                            receiver(obs)
                        result = receiver.infer_genie(obs, h)
                        expected = genie
                    else:
                        with self.assertRaisesRegex(ValueError, "Only genie"):
                            receiver.infer_genie(obs, h)
                        result = receiver(obs)
                        expected = pilot_only if variant in PILOT_2D_VARIANTS else robust
                    self.assertEqual(len(result), 4)
                    fields = ("tb_hat", "tb_crc", "llr", "h_hat", "err_var")
                    expected_rounds = (expected,)
                    if variant in PILOT_2D_VARIANTS:
                        fields += ("app", "extrinsic")
                        standard = TurboReceiver(components, variant.removesuffix("-2d"))
                        expected_rounds = (expected, *standard._iterate(obs, expected)[1:])
                    for actual, reference in zip(result, expected_rounds):
                        for field in fields:
                            self.assertTrue(torch.equal(getattr(actual, field), getattr(reference, field)), field)
                    for round_result in result:
                        self.assertEqual(round_result.app.shape, (2, users, 1248))
                    if variant == "t1" and users == 1:
                        for later in result[1:]:
                            torch.testing.assert_close(later.llr, robust.llr, atol=8e-5, rtol=5e-6)
                            self.assertTrue(torch.equal(later.tb_hat, robust.tb_hat))
                            self.assertTrue(torch.equal(later.tb_crc, robust.tb_crc))

    @torch.inference_mode()
    def test_static_near_noiseless_frames(self):
        for users, components in self.links.items():
            obs, tb, tx, _, _ = self.static_fixture(users)
            spatial = torch.tensor([[1, 1], [1, -1], [1, 1], [1, -1]], dtype=torch.complex64)[:, :users]
            h = spatial[None, None, :, :, None, None, None].expand(2, 1, 4, users, 1, 14, 48)
            y = torch.einsum("brutf,butf->brtf", h[:, 0, :, :, 0], tx[:, :, 0])[:, None]
            y += fixtures.noise_sample(y.shape, 91, y.dtype) * obs.no[:, None, None, None, None].sqrt()
            obs = replace(obs, y=y)
            for name in TURBO | {"t0-2d": None, "oracle-data": None}:
                with self.subTest(users=users, receiver=name):
                    if name == "oracle-data":
                        results = [oracle.OracleDataReceiver(components).infer_oracle_data(obs, tx)]
                    elif name == "t0-2d":
                        results = [PilotOnly2DReceiver(components)(obs)]
                    else:
                        receiver = TurboReceiver(components, name)
                        results = receiver.infer_genie(obs, h) if name == "genie-t1" else receiver(obs)
                    for item in results:
                        self.assertTrue(torch.equal(item.tb_hat, tb))
                        self.assertTrue(bool(item.tb_crc.all()))

    @torch.inference_mode()
    def test_random_batched_matches_reference_under_re_mask(self):
        for users, components in self.links.items():
            obs, _, _, _, h = self.static_fixture(users)
            obs = replace(obs, y=fixtures.noise_sample(obs.y.shape, 102, obs.y.dtype),
                          no=torch.tensor([.03, .4]))
            llr = fixtures.noise_sample((2, users, 1248), 13) * 5
            llr[0, :, :128] = 0
            x, v = mapper_llr_to_symbols(llr, components.adapter)
            t, f = components.adapter.data_re_indices[0, 1].tolist()
            x[1, 0, t, f] = complex("nan")
            err = torch.linspace(.01, .2, 4 * users).reshape(1, 1, 4, users, 1, 1, 1)
            estimator = DataAidedChannelEstimator(components.adapter)
            for pilot_only in (False, True):
                with self.subTest(users=users, pilot_only=pilot_only):
                    with patch("torch.linalg.cholesky_ex", wraps=torch.linalg.cholesky_ex) as factor:
                        actual, var, diag = estimator(obs, x, v, h, err, pilot_only=pilot_only)
                    self.assertEqual(factor.call_count, 1)
                    size = 24 if pilot_only else 648
                    self.assertEqual(factor.call_args.args[0].shape, (2 * users, size, size))
                    ref, ref_var, ref_diag = estimator.estimate_reference(obs, x, v, h, err, pilot_only=pilot_only)
                    self.assertLess(fixtures.rel_error(actual, ref), 1e-3)
                    torch.testing.assert_close(var.double(), ref_var, atol=3e-6, rtol=0)
                    self.assertTrue(torch.equal(diag["effective_data_re"], ref_diag["effective_data_re"]))
                    self.assertFalse(bool(diag["fallback_used"].any()))
                    if not pilot_only:
                        self.assertTrue(bool((diag["effective_data_re"] < 624).all()))
                        self.assertEqual(diag["nonfinite_data_re"][1, 0], 1)

    @torch.inference_mode()
    def test_retries_keep_first_success_and_fall_back_per_lane(self):
        obs, _, tx, _, h = self.static_fixture(2)
        x, v = tx[:, :, 0], torch.zeros_like(tx[:, :, 0].real)
        err = torch.linspace(.03, .1, 8).reshape(1, 1, 4, 2, 1, 1, 1)
        factor = torch.linalg.cholesky_ex
        sizes = []

        def partial_failures(matrix):
            sizes.append(len(matrix))
            chol, info = factor(matrix)
            if len(sizes) == 1:
                info[0] = info[3] = 1
            else:
                info[1] = 1
                if len(sizes) == 2:
                    info[0] = 1
            return chol, info

        estimator = DataAidedChannelEstimator(self.links[2].adapter)
        with patch("torch.linalg.cholesky_ex", side_effect=partial_failures):
            actual, error, diag = estimator(obs, x, v, h, err)
        self.assertEqual(sizes, [4, 2, 2, 2, 2])
        torch.testing.assert_close(diag["diagonal_loading"], torch.tensor([[1e-4, 1e-6], [1e-6, 1e-2]]))
        self.assertTrue(torch.equal(diag["factorization_failures"], torch.tensor([[2, 0], [0, 5]])))
        self.assertTrue(torch.equal(diag["loading_retries"], torch.tensor([[2, 0], [0, 4]])))
        self.assertTrue(torch.equal(diag["factorization_failed"], torch.tensor([[False, False], [False, True]])))
        self.assertTrue(torch.equal(diag["factorization_failed"], diag["fallback_used"]))
        torch.testing.assert_close(actual[1, :, :, 1], h[1, :, :, 1], atol=0, rtol=0)
        torch.testing.assert_close(error[1, :, :, 1], err.expand_as(h)[1, :, :, 1], atol=0, rtol=0)
        ordinary, ordinary_err, _ = estimator(obs, x, v, h, err)
        torch.testing.assert_close(actual[0, :, :, 1], ordinary[0, :, :, 1], atol=0, rtol=0)
        torch.testing.assert_close(error[0, :, :, 1], ordinary_err[0, :, :, 1], atol=0, rtol=0)

    def test_privileged_entries_frame_limit_and_restart(self):
        testset, config, _ = load_testset(ROOT / "configs/testsets/b_u2r4_test.toml")
        testset = replace(testset, frames_per_point=5, channels=("tdl-a",), snr_db=(6.,))
        CACHE.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=CACHE) as temporary, redirect_stdout(io.StringIO()):
            root = Path(temporary)
            data = root / "testset"
            manifest = datasets.make_testset(testset, config, data, "cpu", ROOT)
            plain, mixed = root / "plain", root / "mixed"
            specs = [ROBUST, TURBO["t1"], *(TURBO[variant] for variant in PILOT_2D_VARIANTS)]
            with patch.object(shards, "read_channel_shard", side_effect=AssertionError("unexpected CSI")), \
                    patch.object(oracle, "rebuild_oracle_grid", side_effect=AssertionError("unexpected oracle grid")):
                paired.evaluate(data, specs, plain, ROOT, device="cpu", stop="fixed", per_frame=True, frames_per_point=4)
            ordinary = shards.read_json(plain / "manifest.json")
            self.assertNotIn("privileged_access", ordinary)
            specs += [TURBO["genie-t1"], GENIE, "oracle-data=oracle-data", "t0-2d=t0-2d"]
            options = dict(device="cpu", stop="fixed", per_frame=True, frames_per_point=4,
                           dataset_references=[plain / "manifest.json"])
            paired.evaluate(data, specs, mixed, ROOT, **options)
            paired.evaluate(data, specs, mixed, ROOT, resume=True, **options)
            privileged = shards.read_json(mixed / "manifest.json")
            access = privileged["privileged_access"]
            self.assertEqual(access["channel_reads"]["arms"], [f"genie-t1@{i}" for i in range(1, 5)] + ["genie-lmmse"])
            self.assertEqual(access["oracle_data_reads"], {"source": "label_tb_reconstructed_tx_grid", "arms": ["oracle-data"]})
            for key, expected in (("channel_reads", manifest["shards"][0]["csi"]["sha256"]),
                                  ("oracle_data_reads", manifest["shards"][0]["label_sha256"])):
                record = privileged[key][0]["shards"][0]
                self.assertEqual((record["sha256"], record["first_frame_id"], record["last_frame_id"], record["frames"]),
                                 (expected, 0, 3, 4))
            arrays = []
            for directory, recorded in ((plain, ordinary), (mixed, privileged)):
                entry = recorded["per_frame"][0]
                self.assertEqual(entry["frames"], 4)
                arrays.append(shards.load_npz(directory / entry["path"]))
            for key, ordinary_array in arrays[0].items():
                np.testing.assert_array_equal(arrays[1][key], ordinary_array)
            for field in paired._FRAME_FIELDS:
                np.testing.assert_array_equal(arrays[1][f"genie-t1@1/{field}"], arrays[1][f"genie-lmmse/{field}"])
                for variant in PILOT_2D_VARIANTS:
                    np.testing.assert_array_equal(arrays[1][f"{variant}@1/{field}"], arrays[1][f"t0-2d/{field}"])
            diag = paired.read_round_diagnostics(mixed, privileged["per_frame"][0], arrays[1]["frame_ids"], 2)
            np.testing.assert_array_equal(diag["t1@2/wrong_to_right"],
                                          arrays[1]["t1@1/tb_error"] & ~arrays[1]["t1@2/tb_error"])
            for arm in ("oracle-data", "t0-2d", *analyze_c.GROUPS["2d"]):
                self.assertEqual(diag[f"{arm}/reference_checked"].sum(), 2)
                self.assertLess(diag[f"{arm}/reference_relative_error"].max(), 1e-3)
            for variant in PILOT_2D_VARIANTS:
                for field in analyze_c.SATURATION + analyze_c.DA_FIELDS:
                    np.testing.assert_array_equal(diag[f"{variant}@1/{field}"], diag[f"t0-2d/{field}"])
            run = analyze_c.compare.load_mu_evaluation(mixed, invariant_receivers=privileged["receivers"])
            sampled = analyze_c.compare.bootstrap_counts({0: run.ids}, {0: run.errors}, 8, seed=1)[0]
            rounds, adjacent = analyze_c.round_tables({"mixed": mixed}, {"mixed": run}, sampled, run.names,
                                                      analyze_c.ue_labels(run.layout["ue_table"]))
            for variant in PILOT_2D_VARIANTS:
                first = next(row for row in rounds if row["receiver"] == f"{variant}@1" and row["ue"] is None)
                self.assertEqual(first["effective_data_re_fraction"], 0.)
                self.assertEqual(first["reference_checks"], 2)
                self.assertEqual([(row["receiver"], row["previous"]) for row in adjacent
                                  if row["receiver"].startswith(f"{variant}@") and row["ue"] is None],
                                 [(f"{variant}@{i}", f"{variant}@{i - 1}") for i in range(2, 5)])
            full_digest, prefix_digest = analyze_c._prefix_digests(data, manifest, manifest["shards"],
                                                                  ("tdl-a", 6.), 4, "shard")
            self.assertNotEqual(full_digest, prefix_digest)
            self.assertEqual(prefix_digest, tuple(ordinary["per_frame"][0][key] for key in
                                                   ("input_sha256", "observation_sha256")))
            wrong_reference = root / "wrong.json"
            shards.write_json(wrong_reference, ordinary | {"dataset_sha256": "0" * 64})
            with self.assertRaisesRegex(ValueError, "Dataset manifest SHA256"):
                paired.evaluate(data, specs, root / "mismatch", ROOT, device="cpu", dataset_references=[wrong_reference])

    def test_formal_report_refuses_replay_differences_and_saves_frames(self):
        point = ("double-tdl", 8.)
        ids = {point: np.arange(10, 12)}

        def run(names):
            fields = {"tb_error": np.ones((2, 1), dtype=bool), "crc_ok": np.zeros((2, 1), dtype=bool),
                      "bit_errors": np.ones((2, 1), dtype=np.int32)}
            return SimpleNamespace(ids=ids, invariant_flags={
                point: {f"{name}/{field}": value.copy() for name in names for field, value in fields.items()}})

        c_runs = {group: run(names) for group, names in analyze_c.GROUPS.items()}
        b_names = {42: "ls-lmmse", 43: "ls-lmmse"}
        b_runs = {seed: run((b0, "robust-lmmse", "genie-lmmse")) for seed, b0 in b_names.items()}
        b_runs[42].invariant_flags[point]["ls-lmmse/bit_errors"][1, 0] = 4
        for variant in PILOT_2D_VARIANTS:
            c_runs["2d"].invariant_flags[point][f"{variant}@1/crc_ok"][0, 0] = True
        CACHE.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=CACHE) as temporary:
            root = Path(temporary)
            c_paths = {group: root / group for group in c_runs}
            b_paths = {seed: root / str(seed) for seed in b_runs}
            for directory in (*c_paths.values(), *b_paths.values()):
                shards.write_json(directory / "manifest.json", {})
            output = root / "analysis"
            with patch.object(analyze_c, "load_runs", return_value=(c_runs, b_runs, b_names, "dataset")):
                with self.assertRaisesRegex(ValueError, "Replay differs in 3 frame/UE/field comparisons"):
                    analyze_c.analyze(root / "data", "u1r4", c_paths, b_paths, output)
            self.assertEqual(shards.read_json(output / "manifest.json")["status"], "failed")
            differences = (output / "replay_differences.csv").read_text()
            self.assertIn("42,double-tdl,8.0,b0,ls-lmmse,11,0,bit_errors,1,4", differences)
            for variant in PILOT_2D_VARIANTS:
                self.assertIn(f",double-tdl,8.0,{variant}@1,t0-2d,10,0,crc_ok,1,0", differences)
            self.assertFalse((output / "README.md").exists())

    def test_pipeline_and_analysis_self_test(self):
        plan = load_pipeline(ROOT / "configs/pipelines/c_turbo.toml")
        self.assertEqual(len(plan.jobs), 13)
        for topology in analyze_c.TOPOLOGIES:
            analysis = f"analyze_{topology}"
            args, *_ = plan.render(analysis, ROOT, ROOT / "unused")
            self.assertEqual(plan.dependencies[analysis], {f"eval_{topology}_{group}" for group in analyze_c.GROUPS})
            for group, arms in analyze_c.GROUPS.items():
                name = f"eval_{topology}_{group}"
                self.assertTrue(plan.jobs[name].gpu and plan.jobs[name].local_only)
                self.assertTrue(args[args.index(f"--eval-{group}") + 1].endswith(f"/jobs/{name}/output"))
                self.assertIn(name, plan.references["report"])
                formal, *_ = plan.render(name, ROOT, ROOT / "unused")
                smoke, *_ = plan.render(name, ROOT, ROOT / "unused", smoke=True)
                self.assertEqual(formal[formal.index("--stop") + 1], "fixed")
                self.assertIn("--per-frame", formal)
                self.assertEqual(formal.count("--dataset-reference"), 2)
                self.assertIn(f"/testset_{topology}/output", formal[formal.index("--dataset") + 1])
                self.assertEqual([arm for i, token in enumerate(formal) if token == "--receiver"
                                  for arm in parse_receiver(formal[i + 1]).logical_names], list(arms))
                self.assertEqual(smoke[smoke.index("--frames-per-point") + 1], "4")
                for channel in analyze_c.CHANNELS:
                    self.assertIn(channel, smoke[smoke.index("--points") + 1])
        for bad in ("x=turbo:variant=t2", "x=turbo:variant=t2,iterations=1", "x=turbo:variant=genie,iterations=4",
                    "x=oracle-data:variant=t2"):
            with self.assertRaises(ValueError):
                parse_receiver(bad)
        with redirect_stdout(io.StringIO()):
            analyze_c.self_test()
