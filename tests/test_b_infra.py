"""CPU conformance and bit-exact regression checks for B-stage infrastructure."""

from contextlib import redirect_stdout
from dataclasses import replace
import hashlib
import io
from itertools import product
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from fm_receiver.channel_stats import covariance_checks, robust_covariances
from fm_receiver.config import load_testset
from fm_receiver.data import datasets, shards
from fm_receiver.data.schema import ObservationBatch
from fm_receiver.e2e_model import E2EModel
from fm_receiver.evaluation import paired
from fm_receiver.nrx import native
from fm_receiver.receivers.registry import ReceiverSpec, build_receiver, parse_receiver
from fm_receiver.runtime import seed_all

from .test_mu_link import ROOT, link_v2

CE_TYPES = ("ls", "lmmse-robust", "lmmse-stats", "genie")
DETECTORS = ("lmmse", "kbest")
GENIE = "ideal=classical:ce=genie,det=lmmse"
BASELINE = "ls=classical:ce=ls,det=lmmse"
CACHE = ROOT / ".cache/tmp"


def stats_path(users):
    return ROOT / f"configs/channel_stats/tdl_a_100ns_3mps_u{users}r4.npz"


def known_channel(model, size, scenario, snr_db=None, *, data_seed=None):
    batch = _generate(model, size, "passthrough", data_seed=data_seed)
    gains = torch.tensor([0.75 + 0.5j, -0.5 + 0.75j], dtype=torch.complex64)
    h = batch.h_true * gains[:model.config.system.num_tx].reshape(1, 1, 1, -1, 1, 1, 1)
    y = model.channel.apply_ofdm(batch.tx_grid, h)
    noise = torch.full_like(y, 2e-4 + 3e-4j)
    return replace(batch, observation=replace(batch.observation, y=y + noise), h_true=h, noise=noise)


_generate = E2EModel.generate


class ClassicalReceiverTests(unittest.TestCase):
    def setUp(self):
        seed_all(42, "cpu")

    @torch.inference_mode()
    def test_all_eight_combinations_with_known_complex_channels(self):
        for users, ce, det in product((1, 2), CE_TYPES, DETECTORS):
            with self.subTest(users=users, ce=ce, det=det):
                model = E2EModel(link_v2(users, 4), "cpu", 42)
                batch = known_channel(model, 3, "awgn")
                options = {"stats": stats_path(users)} if ce == "lmmse-stats" else {}
                rx = build_receiver("classical", model.components, ce=ce, det=det, **options)
                self.assertIs(rx.decoder, model.receiver.decoder)
                if ce == "genie":
                    with self.assertRaisesRegex(ValueError, "infer_genie"):
                        rx(batch.observation)
                    result = rx.infer_genie(batch.observation, batch.h_true)
                    self.assertTrue(torch.equal(result.h_hat, batch.h_true))
                    self.assertEqual(result.err_var.count_nonzero(), 0)
                    if users == 2:
                        swapped = rx.infer_genie(batch.observation, batch.h_true.flip(3))
                        self.assertTrue((swapped.tb_hat != batch.labels.tb_bits).any(-1).all())
                else:
                    result = rx(batch.observation)
                self.assertTrue(torch.equal(result.tb_hat, batch.labels.tb_bits))
                self.assertTrue(result.tb_crc.all())
                self.assertTrue(torch.equal(result.llr > 0, batch.labels.mapper_bits.bool()))
                for value in (result.h_hat, result.err_var, result.llr):
                    self.assertTrue(torch.isfinite(value).all())

    def test_covariance_formula_and_statistics_identity(self):
        model = E2EModel(link_v2(2, 4), "cpu", 42)
        rg = model.components.adapter.resource_grid
        rf, rt = robust_covariances(rg)
        checks = covariance_checks(rf, rt)
        self.assertEqual([check["max_hermitian_error"] for check in checks.values()], [0., 0.])
        np.testing.assert_array_equal(np.diag(rf), 1.)
        np.testing.assert_array_equal(rt, 1.)
        delays = np.arange(64) * 4.6875e-6 / 64
        np.testing.assert_allclose(rf[14, 3], np.exp(-2j * np.pi * 11 * 15000 * delays).mean(), rtol=1e-7)
        spec = parse_receiver(f"match=classical:ce=lmmse-stats,det=kbest,stats={stats_path(2)}")
        self.assertEqual(spec, ReceiverSpec("match", "classical", ce="lmmse-stats", det="kbest",
                                            stats=str(stats_path(2))))
        for invalid in ("x=classical:ce=ls,ce=genie,det=kbest", "x=classical:ce=lmmse-stats,det=kbest",
                        "x=classical:ce=genie,det=lmmse,stats=unused"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                parse_receiver(invalid)
        with self.assertRaisesRegex(ValueError, "statistics layout differs"):
            build_receiver("classical", model.components, ce="lmmse-stats", det="lmmse", stats=stats_path(1))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "stats.npz"
            path.write_bytes(stats_path(2).read_bytes())
            metadata = shards.read_json(stats_path(2).with_suffix(".json"))
            for fields, message in (({"sha256": "0" * 64}, "statistics SHA256 mismatch"),
                                    ({"normalization": "unscaled"}, "statistics normalization differs")):
                shards.write_json(path.with_suffix(".json"), metadata | fields)
                with self.assertRaisesRegex(ValueError, message):
                    build_receiver("classical", model.components, ce="lmmse-stats", det="lmmse", stats=path)


class TdlC300Tests(unittest.TestCase):
    @torch.inference_mode()
    def test_channel_coordinates_ue_streams_and_cp(self):
        config = link_v2(2, 4)
        config = replace(config, link_check=replace(config.link_check, channel="tdl-c300")).validate()
        seed_all(42, "cpu")
        model = E2EModel(config, "cpu", 42)
        model.next_frame_id = 37
        whole = model.generate(5, "tdl-c300", 3., data_seed=98_000_000)
        h = whole.h_true
        self.assertTrue((h[:, :, :, 0] != h[:, :, :, 1]).flatten(1).any(1).all())
        power = h.abs().square().mean(dim=(1, 2, 4, 5, 6))
        torch.testing.assert_close(power, torch.ones_like(power), rtol=2e-6, atol=0)
        diagnostics = model.channel.diagnostics
        self.assertEqual(len(diagnostics["max_delay_s_per_ue"]), 2)
        for delay in diagnostics["max_delay_s_per_ue"]:
            self.assertAlmostEqual(delay, 2.596e-6, delta=2e-9)
            self.assertLess(delay, diagnostics["cp_duration_s"])
        restart = E2EModel(config, "cpu", 42)
        restart.next_frame_id = 37
        parts = [restart.generate(n, "tdl-c300", 3., data_seed=98_000_000) for n in (2, 1, 2)]
        self.assertTrue(torch.equal(torch.cat([part.h_true for part in parts]), h))
        self.assertTrue(torch.equal(torch.cat([part.observation.y for part in parts]), whole.observation.y))
        simo = E2EModel(link_v2(1, 4), "cpu", 42)
        simo.next_frame_id = 37
        self.assertTrue(torch.equal(simo.generate(5, "tdl-c300", 3., data_seed=98_000_000).h_true, h[:, :, :, :1]))
        with self.assertRaisesRegex(ValueError, "Unknown multi-user TDL scenario"):
            model.channel._tdl_links("unknown")


class ChannelShardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        CACHE.mkdir(parents=True, exist_ok=True)
        temporary = TemporaryDirectory(dir=CACHE)
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        cls.csi, cls.plain = cls.root / "csi", cls.root / "plain"
        testset, cls.config, _ = load_testset(ROOT / "configs/testsets/mu_u2r4_test.toml")
        cls.testset = replace(testset, channels=("tdl-c300",), snr_db=(2., 6.), frames_per_point=19,
                              batch_size=2, shard_frames=6, store_channel=True)
        with redirect_stdout(io.StringIO()):
            cls.manifest = datasets.make_testset(cls.testset, cls.config, cls.csi, "cpu", ROOT)
            datasets.make_testset(replace(cls.testset, store_channel=False), cls.config, cls.plain, "cpu", ROOT)

    def setUp(self):
        temporary = TemporaryDirectory(dir=self.root)
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.enterContext(redirect_stdout(io.StringIO()))

    def evaluate(self, data, specs, name, **kwargs):
        return paired.evaluate(data, specs, self.directory / name, ROOT, device="cpu", **kwargs)

    def test_toml_store_channel_and_layout_guard(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary) / "configs"
            directory.mkdir()
            for system in ("pusch_4prb_mcs9_u2r4.toml", "pusch_4prb_mcs9.toml"):
                (directory / system).write_bytes((ROOT / "configs/system" / system).read_bytes())
            source = directory / "test.toml"
            body = 'name="fixture"\nsystem="{}"\nchannels=["tdl-c300"]\nsnr_db=[3.0]\nseed_base=10\nstore_channel=true\n'
            source.write_text(body.format("pusch_4prb_mcs9_u2r4.toml"))
            self.assertTrue(load_testset(source)[0].store_channel)
            source.write_text(body.format("pusch_4prb_mcs9.toml"))
            with self.assertRaisesRegex(ValueError, "channel requires layout_version=2"):
                load_testset(source)
            source.write_text(body.format("pusch_4prb_mcs9.toml").replace("tdl-c300", "tdl-a"))
            with self.assertRaisesRegex(ValueError, "store_channel requires layout_version=2"):
                load_testset(source)

    def test_store_toggle_preserves_bytes_and_classical_identities(self):
        channel = self.manifest["identity"]["channel_model"]["tdl_c300"]
        self.assertEqual(channel, {"profile": "C", "delay_spread_s": 300e-9, "carrier_frequency_hz": 3.5e9,
                                   "speed_mps": 3.0, "normalize": True, "spec_version": "19.2"})
        self.assertNotEqual(shards.sha256(self.csi / "manifest.json"), shards.sha256(self.plain / "manifest.json"))
        for entry in self.manifest["shards"]:
            for key in ("observations", "labels"):
                self.assertEqual((self.csi / entry[key]).read_bytes(), (self.plain / entry[key]).read_bytes())
        self.assertFalse((self.plain / "channels").exists())
        specs = [BASELINE, f"stats=classical:ce=lmmse-stats,det=kbest,stats={stats_path(2)}"]
        with patch.object(shards, "read_channel_index", side_effect=AssertionError("unexpected CSI index")), \
                patch.object(shards, "read_channel_shard", side_effect=AssertionError("unexpected CSI")):
            self.evaluate(self.plain, specs, "plain", per_frame=True)
            self.evaluate(self.csi, specs, "csi", per_frame=True)
        self.assertEqual((self.directory / "plain/metrics.json").read_bytes(),
                         (self.directory / "csi/metrics.json").read_bytes())
        self.assertEqual((self.directory / "plain/metrics.csv").read_bytes(),
                         (self.directory / "csi/metrics.csv").read_bytes())
        for path in (self.directory / "plain/per_frame").iterdir():
            self.assertEqual(path.read_bytes(), (self.directory / "csi/per_frame" / path.name).read_bytes())
        identity = shards.read_json(self.directory / "csi/manifest.json")["identity"]
        self.assertFalse(identity["perfect_csi"])
        self.assertEqual(identity["receivers"]["stats"], {"kind": "classical", "ce": "lmmse-stats", "det": "kbest",
                                                         "stats_sha256": shards.sha256(stats_path(2)),
                                                         "perfect_csi": False})
        self.assertNotIn("channel_index_sha256", identity)

    @torch.inference_mode()
    def test_genie_round_trip_and_evaluation_resume(self):
        data = self.directory / "known"
        testset = replace(self.testset, channels=("awgn",))
        with patch.object(E2EModel, "generate", known_channel):
            manifest = datasets.make_testset(testset, self.config, data, "cpu", ROOT)
        model = E2EModel(self.config, "cpu", testset.seed_base)
        for point in manifest["points"]:
            model.next_frame_id = point["first_frame_id"]
            source = known_channel(model, testset.frames_per_point, "awgn", data_seed=point["seed"])
            entry = next(entry for entry in manifest["shards"] if entry["snr_db"] == point["snr_db"])
            obs, _ = shards.read_shard(data, manifest, entry)
            csi = shards.read_channel_shard(data, manifest, entry, obs)
            n = len(csi)
            self.assertEqual(csi.tobytes(), source.h_true[:n].numpy().tobytes())
            disk = ObservationBatch(*(torch.from_numpy(obs[key]) for key in ("frame_ids", "y", "no")),
                                    manifest["layout_id"])
            memory = ObservationBatch(source.observation.frame_ids[:n], source.observation.y[:n],
                                      source.observation.no[:n], manifest["layout_id"])
            for det in DETECTORS:
                rx = build_receiver("classical", model.components, ce="genie", det=det)
                decoded, restored = rx.infer_genie(memory, source.h_true[:n]), rx.infer_genie(disk, torch.from_numpy(csi))
                for field in ("tb_hat", "tb_crc", "llr", "h_hat", "err_var"):
                    self.assertTrue(torch.equal(getattr(decoded, field), getattr(restored, field)))
        score = paired._evaluate_point

        def interrupt(*args, **kwargs):
            if (self.directory / "split/per_frame/000000.npz").exists():
                raise RuntimeError("interrupted evaluation")
            return score(*args, **kwargs)

        with patch.object(paired, "_evaluate_point", side_effect=interrupt):
            with self.assertRaisesRegex(RuntimeError, "interrupted evaluation"):
                self.evaluate(data, [BASELINE, GENIE], "split", per_frame=True)
        self.evaluate(data, [BASELINE, GENIE], "split", per_frame=True, resume=True)
        rows = self.evaluate(data, [BASELINE, GENIE], "complete", per_frame=True)
        self.assertTrue(all(row["block_errors"] == row["crc_failures"] == 0 for row in rows))
        complete = shards.read_json(self.directory / "complete/manifest.json")
        self.assertEqual(complete["channel_reads"],
                         shards.read_json(self.directory / "split/manifest.json")["channel_reads"])
        self.assertTrue(complete["perfect_csi"])
        self.assertTrue(complete["identity"]["receivers"]["ideal"]["perfect_csi"])
        self.assertEqual(complete["channel_index_sha256"], manifest["channel_index"]["sha256"])
        for actual, expected in zip((shard for point in complete["channel_reads"] for shard in point["shards"]),
                                    shards.channel_index(manifest)["shards"], strict=True):
            self.assertEqual(actual, {key: expected[key] for key in actual})
        (data / manifest["shards"][0]["csi"]["path"]).unlink()
        with self.assertRaisesRegex(ValueError, "Missing channel file"):
            self.evaluate(data, [BASELINE, GENIE], "complete", per_frame=True, resume=True)

    def test_no_csi_access_for_baselines_or_nrx(self):
        data = self.directory / "unavailable"
        copytree(self.csi, data, ignore=lambda _, names: {"channels"} & set(names))
        manifest = shards.read_manifest(data)
        predictions = self.directory / "replay"
        frontend = Mock(layout_version=2, layout={key: manifest[key] for key in shards.MU_LAYOUT_FIELDS},
                        num_tx=2, num_coded_bits=1248, layout_id=manifest["layout_id"])
        frontend.predict.side_effect = [Mock(**{"numpy.return_value": 40 * truth["mapper_bits"].astype(np.float32) - 20})
                                        for _, _, truth in shards.dataset(data, with_labels=True)]
        native.predict_dataset(frontend, data, predictions, "fixture", {})
        rows = self.evaluate(data, [BASELINE, f"nrx=nrx:predictions={predictions}"], "nrx-plain")
        self.assertTrue(all(row["block_errors"] == 0 for row in rows if row["receiver"] == "nrx"))
        with self.assertRaisesRegex(ValueError, "requires a dataset with a channel index"):
            self.evaluate(self.plain, [GENIE], "no-index")
        with self.assertRaisesRegex(ValueError, "Missing channel file"):
            self.evaluate(data, [GENIE], "missing-index")

    def test_rejects_bad_hashes_and_mismatched_metadata(self):
        cases = (("index", "Invalid file or digest"), ("index-content", "Channel index differs"),
                 ("shard", "Invalid file or digest"), ("missing-shard", "Missing channel file"),
                 ("frame_ids", "strictly increasing"), ("ue_table", "Channel shard ue_table"),
                 ("observation_sha256", "Channel shard observation_sha256"))
        for change, message in cases:
            with self.subTest(change=change):
                data = self.directory / change
                copytree(self.csi, data)
                manifest = shards.read_manifest(data)
                index = data / manifest["channel_index"]["path"]
                entry = manifest["shards"][0]
                path = data / entry["csi"]["path"]
                if change == "index":
                    index.write_bytes(index.read_bytes() + b" ")
                elif change == "index-content":
                    records = shards.read_json(index)
                    records["shards"][0]["observation_sha256"] = "0" * 64
                    shards.write_json(index, records)
                    manifest["channel_index"]["sha256"] = shards.sha256(index)
                elif change == "shard":
                    path.write_bytes(path.read_bytes() + b" ")
                elif change == "missing-shard":
                    path.unlink()
                else:
                    arrays = shards.load_npz(path)
                    if change == "frame_ids":
                        arrays[change] = arrays[change][::-1]
                    elif change == "ue_table":
                        arrays[change] = shards.channel_ue_table({"ue_table": manifest["ue_table"][::-1]})
                    else:
                        arrays[change] = np.asarray("0" * 64)
                    shards.save_npz(path, **arrays)
                    entry["csi"]["sha256"] = shards.sha256(path)
                    shards.write_json(index, shards.channel_index(manifest))
                    manifest["channel_index"]["sha256"] = shards.sha256(index)
                shards.write_json(data / "manifest.json", manifest)
                with self.assertRaisesRegex(ValueError, message):
                    self.evaluate(data, [GENIE], f"reject-{change}")

    def test_dataset_restart_revalidates_only_committed_shards(self):
        data = self.directory / "restart"
        read = shards.read_channel_shard

        def interrupt(directory, manifest, shard, obs):
            if shard["observations"] == "000001.obs.npz":
                raise RuntimeError("interrupted channel validation")
            return read(directory, manifest, shard, obs)

        with patch.object(shards, "read_channel_shard", side_effect=interrupt):
            with self.assertRaisesRegex(RuntimeError, "interrupted channel validation"):
                datasets.make_testset(self.testset, self.config, data, "cpu", ROOT)
        manifest = shards.read_json(data / "manifest.json")
        self.assertEqual(len(manifest["shards"]), 1)
        self.assertNotIn("channel_index", manifest)
        committed = data / manifest["shards"][0]["csi"]["path"]
        content = committed.read_bytes()
        committed.write_bytes(content + b" ")
        with self.assertRaisesRegex(ValueError, "Invalid file or digest"):
            datasets.make_testset(self.testset, self.config, data, "cpu", ROOT)
        committed.write_bytes(content)
        (data / "channels/000001.npz").write_bytes(b"uncommitted")
        datasets.make_testset(self.testset, self.config, data, "cpu", ROOT)
        for path in self.csi.rglob("*"):
            if path.is_file():
                self.assertEqual(path.read_bytes(), (data / path.relative_to(self.csi)).read_bytes())
        committed.write_bytes(content + b" ")
        with self.assertRaisesRegex(ValueError, "Invalid file or digest"):
            datasets.make_testset(self.testset, self.config, data, "cpu", ROOT)


class M5ByteRegressionTests(unittest.TestCase):
    @torch.inference_mode()
    def test_a8d36b3_channel_tensor_and_paired_artifact_hashes(self):
        # Captured by running this CPU fixture in a Git archive of a8d36b3.
        expected = {
            "u1r4": ("5889e250637da5b093757d9639ae9797d52f0785207b3b064c009d4b6417e835",
                     "5a2ec381edfbbdbdead2730375757e68cd3b44fcc3e957853e2ef6897f1e4583"),
            "u2r4": ("9f87db5a270faf8960dbd4409eedd35a680d6a09c609d276d999e17bd29c7609",
                     "5c80e61d9c447050371cb5113bff674fe7674cecf17364d965130720bef35082"),
        }
        CACHE.mkdir(parents=True, exist_ok=True)
        for topology, (tensors, artifacts) in expected.items():
            with self.subTest(topology=topology), TemporaryDirectory(dir=CACHE) as tmp, redirect_stdout(io.StringIO()):
                out = Path(tmp)
                testset, config, _ = load_testset(ROOT / f"configs/testsets/mu_{topology}_test.toml")
                testset = replace(testset, snr_db=(4.,), frames_per_point=5, batch_size=2, shard_frames=4)
                seed_all(42, "cpu")
                model = E2EModel(config, "cpu", 42)
                results = {}
                for scenario in testset.channels:
                    model.next_frame_id = 19
                    batch = model.generate(3, scenario, 4., data_seed=testset.seed_base)
                    result = model.receiver(batch.observation)
                    values = {"csi": batch.h_true, "decoded": result.tb_hat, "crc": result.tb_crc,
                              "observed": batch.observation.y, "llr": result.llr}
                    results[scenario] = {name: hashlib.sha256(value.contiguous().numpy().tobytes()).hexdigest()
                                         for name, value in values.items()}
                self.assertEqual(shards.fingerprint(results), tensors)
                manifest = datasets.make_testset(testset, config, out / "data", "cpu", ROOT)
                paired.evaluate(out / "data", ("b0=b0", "kbest=kbest", "ep=ep"), out / "run", ROOT,
                                device="cpu", per_frame=True)
                run = shards.read_json(out / "run/manifest.json")
                result = {"shards": [[entry["observation_sha256"], entry["label_sha256"]]
                                     for entry in manifest["shards"]],
                          "eval": {"metrics": shards.sha256(out / "run/metrics.json"),
                                   "per_frame": [entry["sha256"] for entry in run["per_frame"]]}}
                self.assertEqual(shards.fingerprint(result), artifacts)
