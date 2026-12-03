"""CPU regressions for the shared v2 Mapper, codec and artifact contracts."""

from copy import deepcopy
from dataclasses import replace
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits
from sionna.phy.mimo import KBestDetector

from fm_receiver.builders import build_classical_receiver, build_kbest_receiver
from fm_receiver.channel_stats import load_channel_stats
from fm_receiver.config import MdModelConfig, OuterModelConfig, TestsetConfig, load_experiment, load_link_config
from fm_receiver.config.pusch import V2_MCS
from fm_receiver.data import datasets, shards
from fm_receiver.decoders.tb import bp20_contract, decode_mapper_oracle
from fm_receiver.e2e_model import E2EModel
from fm_receiver.evaluation.link_checks import compare_default, ofdm_loopback
from fm_receiver.evaluation.oracle import check_dataset
from fm_receiver.evaluation.paired import evaluate
from fm_receiver.models.md import MdReceiver
from fm_receiver.models.outer import OuterTransformer
from fm_receiver.receivers.detection import ExhaustiveMaxLog
from fm_receiver.receivers.registry import build_receiver, parse_receiver
from fm_receiver.runtime import seed_all
from fm_receiver.training.data import TrainingData
from fm_receiver.training.stages import TrainOptions
from fm_receiver.training.trainer import _gradient_report, _overfit_passed, train
from scripts.check_md_training import check_md_training

ROOT = Path(__file__).resolve().parents[1]
LINKS = ((16, 1), (16, 2), (22, 1), (22, 2))
LAYOUT_IDS = {
    (16, 1): "fa6e78688192f1cf",
    (16, 2): "dacf43b500a1fd75",
    (22, 1): "91dc13ead29097da",
    (22, 2): "e99852dc72f59e62",
}


def system(mcs, users):
    return load_link_config(ROOT / f"configs/system/pusch_4prb_mcs{mcs}_u{users}r4.toml")[0]


def experiment(arm, mcs, users):
    tag = f"mcs{mcs}_" if mcs != 9 else ""
    return load_experiment(ROOT / f"configs/experiments/{arm}_{tag}u{users}r4.toml")[0]


def gray_pam(bits):
    if bits.shape[-1] == 1:
        return 1 - 2 * bits[..., 0]
    return (1 - 2 * bits[..., 0]) * (2 ** (bits.shape[-1] - 1) - gray_pam(bits[..., 1:]))


class MultiMcsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)

    def test_v2_configuration_accepts_only_the_selected_table_entries(self):
        config = system(16, 1)
        self.assertEqual(config.link_check.snr_db[0], 3.)
        for changes in ({"mcs_table": 2}, {"mcs_index": 15}, {"mcs_index": 16.0}, {"mcs_table": True}):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "MCS table 1 index"):
                replace(config, system=replace(config.system, **changes)).validate()

    def test_frozen_v2_payloads_metadata_prediction_and_outer_weights(self):
        frozen = shards.read_json(ROOT / "tests/golden/mcs9_v2_c4ca93b.json")
        for users in (1, 2):
            with self.subTest(users=users), TemporaryDirectory() as temporary:
                path = Path(temporary)
                exp = experiment("b1_mu", 9, users)
                testset = TestsetConfig(name="mcs9_frozen", system="unused.toml", channels=("double-tdl",),
                                        snr_db=(2.,), seed_base=1_890_013, batch_size=2, shard_frames=4,
                                        frames_per_point=5, store_channel=True)
                manifest = datasets.make_testset(testset, exp.link, path, "cpu", ROOT)
                _, obs, truth = next(shards.dataset(path, with_labels=True))
                prediction = path / "pred.npz"
                shards.save_npz(prediction, frame_ids=obs["frame_ids"], layout_id=np.asarray(manifest["layout_id"]),
                                llr=40 * truth["mapper_bits"].astype(np.float32) - 20)
                seed_all(42, "cpu")
                adapter = E2EModel(exp.link, "cpu", 42).components.adapter
                outer = OuterTransformer(adapter, exp.model.outer)
                weights = hashlib.sha256()
                for key, tensor in outer.state_dict().items():
                    weights.update(key.encode())
                    weights.update(tensor.detach().numpy().tobytes())
                actual = {"layout_id": manifest["layout_id"], "metadata": shards.fingerprint(manifest["layout"]),
                          "grid": manifest["layout_sha256"], "prediction": shards.sha256(prediction),
                          "shards": [[entry["observation_sha256"], entry["label_sha256"], entry["csi"]["sha256"]]
                                     for entry in manifest["shards"]], "outer_weights": weights.hexdigest()}
                self.assertEqual(actual, frozen[str(users)])
        self.assertEqual(set(bp20_contract()), {"decoder", "sionna_version", "num_bp_iter", "cn_update",
                                               "precision", "llr"})

    def test_frozen_m5_b_and_c1_replays(self):
        frozen = shards.read_json(ROOT / "tests/golden/mcs9_v2_c4ca93b.json")["replay"]
        testset = TestsetConfig(name="mcs9_replay", system="unused.toml", channels=("tdl-a", "double-tdl"),
                                snr_db=(1.,), seed_base=1_890_160, batch_size=2, shard_frames=4,
                                frames_per_point=3, store_channel=True)
        stats = ROOT / "configs/channel_stats/tdl_a_100ns_3mps_u2r4.npz"
        stages = {
            "m5": ("b0=b0", "kbest=kbest", "ep=ep"),
            "b": (f"stats=classical:ce=lmmse-stats,det=kbest,stats={stats}",
                  "genie=classical:ce=genie,det=kbest", "pdp=md:variant=pdp-init,det=lmmse"),
            "c1": ("t0=t0-2d", "oracle=oracle-data", "t1=turbo:variant=t1,iterations=4",
                   "t2=turbo:variant=t2-2d,iterations=4", "t3=turbo:variant=t3-2d,iterations=4"),
        }
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            datasets.make_testset(testset, system(9, 2), root / "data", "cpu", ROOT)
            for stage, specs in stages.items():
                with self.subTest(stage=stage):
                    output = root / stage
                    evaluate(root / "data", specs, output, ROOT, device="cpu", per_frame=True)
                    run = shards.read_json(output / "manifest.json")
                    self.assertEqual({"metrics": shards.sha256(output / "metrics.json"),
                                      "per_frame": [entry["sha256"] for entry in run["per_frame"]],
                                      "round_diagnostics": [entry["round_diagnostics"]["sha256"]
                                                            for entry in run["per_frame"]
                                                            if "round_diagnostics" in entry]}, frozen[stage])

    @torch.inference_mode()
    def test_new_links_noiseless_and_qam_lanes(self):
        for mcs, users in LINKS:
            with self.subTest(mcs=mcs, users=users):
                link = system(mcs, users)
                model = E2EModel(link, "cpu", 42)
                adapter = model.components.adapter
                expected = V2_MCS[mcs]
                self.assertEqual(adapter.layout_id, LAYOUT_IDS[mcs, users])
                metadata = adapter.metadata()
                self.assertEqual(metadata["codec"], expected.codec)
                self.assertEqual({key: metadata[key] for key in expected.layout}, expected.layout)
                self.assertEqual((metadata["mcs_table"], metadata["mcs_index"]), (1, mcs))

                qm = expected.qm
                patterns = (torch.arange(2**qm)[:, None] >> torch.arange(qm - 1, -1, -1)) & 1
                symbols = torch.complex(gray_pam(patterns[:, ::2]).float(), gray_pam(patterns[:, 1::2]).float())
                symbols /= (2 * (2**qm - 1) / 3) ** .5
                torch.testing.assert_close(adapter.mapper(patterns.float()).flatten(), symbols, rtol=1e-6, atol=1e-7)

                total = 0
                for frames in (4, 1):
                    batch = model.generate(frames, "passthrough")
                    result = model.receiver(batch.observation)
                    self.assertTrue(compare_default(model, batch, result))
                    self.assertTrue(adapter.validate_mapping(batch.labels.mapper_bits, batch.tx_grid))
                    self.assertEqual(result.llr.shape, (frames, users, 624 * qm))
                    self.assertEqual(result.tb_hat.shape, (frames, users, expected.tb_size))
                    self.assertTrue(torch.isfinite(result.llr).all())
                    self.assertTrue(torch.equal(result.llr > 0, batch.labels.mapper_bits.bool()))
                    tb, crc = decode_mapper_oracle(model.receiver.decoder, batch.labels.mapper_bits)
                    self.assertTrue(torch.equal(tb, batch.labels.tb_bits) and crc.all())
                    self.assertTrue(torch.equal(result.tb_hat, batch.labels.tb_bits) and result.tb_crc.all())
                    loop = ofdm_loopback(model, batch)
                    self.assertTrue(loop["passed"])
                    total += frames * users
                print(f"MCS {mcs} {users}UE: {total} TB/CRC clean, E={624 * qm}, "
                      f"OFDM max error {loop['max_grid_difference']:.3g}", flush=True)
                if users == 2:
                    marked = batch.labels.mapper_bits
                    for bad in (marked.flip(1), marked.unflatten(-1, (-1, qm)).roll(1, -1).flatten(-2),
                                1 - marked):
                        with self.assertRaises(AssertionError):
                            adapter.validate_mapping(bad, batch.tx_grid)

    @torch.inference_mode()
    def test_outer_gathers_ue_re_and_signed_bit_lanes(self):
        for mcs in (16, 22):
            model = E2EModel(system(mcs, 2), "cpu", 42)
            adapter = model.components.adapter
            qm = adapter.qm
            outer = OuterTransformer(adapter, OuterModelConfig(embed_channels=(16,), d_model=16,
                                                               num_heads=2, num_layers=1, ffn_dim=32))
            self.assertEqual(outer.readout.out_features, 2 * qm)
            outer.readout = nn.Identity()
            batch = model.generate(2, "passthrough")
            marker = torch.arange(1, 2 * 14 * 48 * 2 * qm + 1).reshape(2, 14, 48, 2, qm).float()
            marker[..., 1::2] *= -1
            # Make an incorrect common-UE gather observable even with shared DMRS symbols.
            outer.data_indices[1] = outer.data_indices[1].roll(17)
            with patch.object(outer, "_encode", return_value=marker.flatten(1, 2).flatten(2)):
                logits = outer(batch.observation, batch.h_true)
            expected = torch.stack([marker[:, indices // 48, indices % 48, ue, :].flatten(1)
                                    for ue, indices in enumerate(outer.data_indices)], dim=1)
            self.assertTrue(torch.equal(logits, expected))
            self.assertFalse(torch.equal(logits, expected.flip(1)))
            self.assertFalse(torch.equal(logits, expected.unflatten(-1, (-1, qm)).roll(1, -1).flatten(-2)))
            self.assertFalse(torch.equal(logits, -expected))

    def test_md_fixture_gradient_and_erasure(self):
        for mcs, users in LINKS:
            with self.subTest(mcs=mcs, users=users):
                exp = experiment("md_pdp", mcs, users)
                options = TrainOptions.from_experiment(exp, "md", 42, overfit=True)
                self.assertEqual(options.overfit_config.snr_db, {16: 16., 22: 28.}[mcs])
                model = E2EModel(exp.link, "cpu", 42)
                md = MdReceiver(model.components, MdModelConfig("pdp"))
                batch = TrainingData(model, options).batch(0, 0, options.microbatch, validation=True)
                logits, h, err = md(batch.observation)
                loss = binary_cross_entropy_with_logits(logits / 40, batch.labels.mapper_bits)
                loss.backward()
                gradient = _gradient_report(md)
                self.assertTrue(gradient["finite"] and gradient["nonzero"])
                self.assertTrue(torch.isfinite(loss))
                print(f"MCS {mcs} {users}UE: MD initial BCE(LLR/40)={float(loss.detach()):.6g}, "
                      f"max |gradient|={max(float(p.grad.abs().max()) for p in md.parameters()):.6g}", flush=True)
                with torch.no_grad():
                    h = h.clone()
                    h[:, :, :, -1] = 0
                    with patch.object(md, "estimate", return_value=(h, err)):
                        erased, *_ = md(batch.observation)
                    self.assertTrue(torch.isfinite(erased).all())
                    self.assertTrue(erased[:, -1].eq(0).all())

    def test_md_high_order_training_skips_migration_but_exports_pdp(self):
        exp = experiment("md_pdp", 16, 1)
        options = TrainOptions.from_experiment(exp, "md", 42, steps=1, batch_size=2, microbatch=1,
                                               validation_frames=2)
        with TemporaryDirectory() as temporary:
            output = Path(temporary) / "md"
            run = train(exp, "cpu", options, output, ROOT)
            self.assertNotIn("kbest_validation", run)
            record = check_md_training(output, "u1r4", "pdp", 42, smoke=True, mcs=16, report_bce_failure=True)
            self.assertNotIn("kbest_validation", record)
            self.assertEqual(record["layout_id"], LAYOUT_IDS[16, 1])
            self.assertTrue((output / record["pdp"]["path"]).is_file())

    @torch.inference_mode()
    def test_kbest_options_exhaustive_reference_and_chunking(self):
        generator = torch.Generator().manual_seed(11)
        for qm, users in ((2, 2), (4, 2), (6, 2)):
            y = torch.randn((5, 4), dtype=torch.complex64, generator=generator)
            h = torch.randn((5, 4, users), dtype=torch.complex64, generator=generator)
            a = torch.randn((5, 4, 4), dtype=torch.complex64, generator=generator)
            covariance = a @ a.mH + torch.eye(4)
            kbest = KBestDetector("bit", users, 2**(qm * users), "qam", qm, device="cpu")
            ref = ExhaustiveMaxLog(qm, users, candidate_chunk=43, device="cpu")
            torch.testing.assert_close(ref(y, h, covariance), kbest(y, h, covariance), rtol=1e-5, atol=6e-6)

        model = E2EModel(system(16, 2), "cpu", 11)
        batch = model.generate(3, "awgn", 10.)
        with self.assertRaisesRegex(ValueError, "explicit k"):
            build_kbest_receiver(model.components)
        for det, options in (("kbest", {"k": 64}), ("lmmse", {})):
            full = build_classical_receiver(model.components, "genie", det, **options)
            chunked = build_classical_receiver(model.components, "genie", det, **options, microbatch=2, re_chunk=61)
            result = chunked.infer_genie(batch.observation, batch.h_true)
            torch.testing.assert_close(result.llr, full.infer_genie(batch.observation, batch.h_true).llr,
                                       rtol=3e-5, atol=2e-4)
        self.assertEqual(parse_receiver("ep=ep:l=15,beta=.75,re_chunk=32").detector_options(4, 2),
                         {"l": 15, "beta": .75, "re_chunk": 32})

    def test_b1_crc_gate_and_c1_rejection(self):
        for mcs in (16, 22):
            b1 = experiment("b1_mu", mcs, 2)
            nrx = experiment("nrx_mu", mcs, 2)
            options = TrainOptions.from_experiment(b1, "outer", 42, overfit=True)
            self.assertEqual(b1.training.overfit, nrx.training.overfit)
            self.assertEqual((options.overfit_config.frames, options.overfit_config.snr_db),
                             (64, {16: 13.5, 22: 20.}[mcs]))
            ue = {"crc_failures": 0, "mapper_ber": .001}
            result = {"block_errors": 0, "crc_failures": 0, "per_ue": [ue, ue]}
            self.assertTrue(_overfit_passed(result, options))
            self.assertFalse(_overfit_passed(result | {"crc_failures": 1}, options))
            self.assertFalse(_overfit_passed(result | {"per_ue": [ue, ue | {"mapper_ber": .0011}]}, options))
            model = E2EModel(b1.link, "cpu", 42)
            for kind in ("turbo", "t0-2d", "oracle-data"):
                with self.assertRaisesRegex(ValueError, "requires MCS 9"):
                    build_receiver(kind, model.components)

    def test_stats_matrix_bytes_and_binding(self):
        for mcs, users in LINKS:
            with self.subTest(mcs=mcs, users=users):
                directory = ROOT / "configs/channel_stats"
                new = directory / f"tdl_a_100ns_3mps_mcs{mcs}_u{users}r4.npz"
                old = directory / f"tdl_a_100ns_3mps_u{users}r4.npz"
                self.assertEqual(new.read_bytes(), old.read_bytes())
                layout_id = LAYOUT_IDS[mcs, users]
                load_channel_stats(new, layout_id)
                with self.assertRaisesRegex(ValueError, "statistics layout"):
                    load_channel_stats(old, layout_id)

    def test_schema_resume_diagnostics_and_reject_wrong_artifacts(self):
        testset = TestsetConfig(name="multi-mcs-test", system="unused.toml", channels=("awgn",),
                                snr_db=(17.,), seed_base=1_960_110, batch_size=2, frames_per_point=5,
                                shard_frames=4, store_channel=True)
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            data, resumed = root / "data", root / "resumed"
            link = system(16, 2)
            manifest = datasets.make_testset(testset, link, data, "cpu", ROOT)
            write_shard = datasets._write_shard

            def interrupt(*args):
                entry = write_shard(*args)
                if entry["frames"] == 1:
                    raise RuntimeError("interrupted")
                return entry

            with patch.object(datasets, "_write_shard", side_effect=interrupt):
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    datasets.make_testset(testset, link, resumed, "cpu", ROOT)
            datasets.make_testset(testset, link, resumed, "cpu", ROOT)
            for path in data.rglob("*"):
                if path.is_file():
                    self.assertEqual(path.read_bytes(), (resumed / path.relative_to(data)).read_bytes())
            oracle = check_dataset(data, root / "oracle", oracle=True)
            self.assertEqual((oracle["total_blocks"], oracle["block_errors"], oracle["crc_failures"]), (10, 0, 0))

            specs = ["b0=b0", "ep=ep:l=10,beta=.9,re_chunk=53",
                     "k=classical:ce=genie,det=kbest,k=64,microbatch=2,re_chunk=37",
                     "ref=classical:ce=genie,det=exhaustive-maxlog,re_chunk=17,candidate_chunk=43"]
            output = root / "eval"
            rows = evaluate(data, specs, output, ROOT, device="cpu", per_frame=True, frames_per_point=5,
                            profile_detectors=True)
            self.assertEqual(evaluate(data, specs, output, ROOT, device="cpu", per_frame=True, frames_per_point=5,
                                      profile_detectors=True, resume=True), rows)
            evaluation = shards.read_json(output / "manifest.json")
            self.assertEqual(evaluation["pusch"]["mcs_index"], 16)
            self.assertEqual(evaluation["identity"]["receivers"]["ref"]["k"], 256)
            self.assertEqual(evaluation["identity"]["receivers"]["ep"]["beta"], .9)
            metrics = shards.read_json(output / evaluation["mapper_metrics"][0]["path"])
            self.assertEqual(len(metrics["rows"]), 4 * 2 * 4)
            self.assertTrue(all(row["mapper_total_bits"] == 624 * 5 for row in metrics["rows"]))
            self.assertEqual(metrics["detectors"]["k"]["counterhypotheses_total"], 624 * 5 * 2 * 4)

            stored = shards.read_json(data / "manifest.json")
            wrong = E2EModel(system(22, 2), "cpu", 42)
            altered = deepcopy(stored)
            altered["layout"].update(V2_MCS[22].layout, mcs_index=22, codec=V2_MCS[22].codec)
            with self.assertRaisesRegex(ValueError, "configured MCS"):
                shards.validate_manifest_layout(altered, data)
            altered["system_config"]["system"]["mcs_index"] = 22
            altered["identity"]["system_config"]["system"]["mcs_index"] = 22
            altered["layout"]["data_re_order"] = wrong.components.adapter.metadata()["data_re_order"]
            with self.assertRaisesRegex(ValueError, "layout ID"):
                shards.validate_manifest_layout(altered, data)

            obs, truth = shards.read_shard(data, manifest, manifest["shards"][0], with_labels=True)
            bad_prediction = root / "wrong.npz"
            shards.save_npz(bad_prediction, frame_ids=obs["frame_ids"], layout_id=np.asarray(wrong.components.adapter.layout_id),
                            llr=np.zeros((4, 2, 3744), dtype=np.float32))
            with self.assertRaisesRegex(ValueError, "Predictions do not match"):
                shards.predictions(bad_prediction, obs["frame_ids"], manifest["layout"], manifest["layout_id"])

            checkpoint = root / "last.pt"
            torch.save({"format_version": 2, "layout_id": manifest["layout_id"], "bp_contract": bp20_contract(),
                        "model_kind": "outer"}, checkpoint)
            with self.assertRaisesRegex(ValueError, "layout mismatch"):
                build_receiver("b1", wrong.components, checkpoint=checkpoint)
            entry = deepcopy(manifest["shards"][0])
            csi_path = data / entry["csi"]["path"]
            csi = shards.load_npz(csi_path)
            csi["layout_id"] = np.asarray(wrong.components.adapter.layout_id)
            shards.save_npz(csi_path, **csi)
            entry["csi"]["sha256"] = shards.sha256(csi_path)
            with self.assertRaisesRegex(ValueError, "Channel shard layout_id"):
                shards.read_channel_shard(data, manifest, entry, obs)
