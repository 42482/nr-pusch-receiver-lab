"""CPU conformance tests for the version 2 PUSCH link."""

from dataclasses import replace
from itertools import product
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch
from sionna.phy.nr import PUSCHConfig, PUSCHReceiver, PUSCHTransmitter

from fm_receiver.builders import build_ep_receiver, build_kbest_receiver, build_pusch
from fm_receiver.channels import SoftwareChannel
from fm_receiver.config import LinkConfig, load_experiment, load_link_config
from fm_receiver.config.loader import link_from_dataset
from fm_receiver.data import shards
from fm_receiver.data.datasets import _system_metadata, export_training, make_testset
from fm_receiver.data.export import export_samples
from fm_receiver.data.schema import ObservationBatch
from fm_receiver.e2e_model import E2EModel
from fm_receiver.evaluation import link_checks, oracle, paired, report
from fm_receiver.hardware.capture import WaveformSpec, export_waveform
from fm_receiver.models.outer import OuterTransformer
from fm_receiver.nrx.experiment import resolve_native_experiment
from fm_receiver.nrx.native import Frontend
from fm_receiver.receivers.nrx import NrxReplayReceiver
from fm_receiver.receivers.registry import build_receiver
from fm_receiver.runtime import seed_all
from fm_receiver.sionna_adapter import CodingAdapter
from fm_receiver.training.stages import TrainOptions
from fm_receiver.training.trainer import build_training, train

ROOT = Path(__file__).resolve().parents[1]
TOPOLOGIES = tuple(product((1, 2), (1, 2, 4)))


def link_v2(users, antennas):
    config = LinkConfig()
    return replace(config, system=replace(config.system, layout_version=2, num_tx=users,
                                          num_rx_ant=antennas, n_rntis=(1, 2)[:users]),
                   dmrs=replace(config.dmrs, ports=(0, 2)[:users]))


def official_link(users):
    """Independent Sionna link using the frozen test profile."""
    pcs = []
    for port, rnti in ((0, 1), (2, 2))[:users]:
        pc = PUSCHConfig()
        pc.carrier.n_size_grid, pc.n_size_bwp, pc.n_start_bwp = 4, 4, 0
        pc.carrier.subcarrier_spacing, pc.carrier.cyclic_prefix = 15, "normal"
        pc.carrier.n_cell_id, pc.carrier.slot_number, pc.carrier.frame_number = 1, 0, 0
        pc.num_layers, pc.num_antenna_ports, pc.precoding = 1, 1, "non-codebook"
        pc.symbol_allocation, pc.mapping_type, pc.n_rnti = [0, 14], "A", rnti
        pc.tb.mcs_table, pc.tb.mcs_index, pc.tb.n_id = 1, 9, 1
        pc.dmrs.config_type, pc.dmrs.type_a_position, pc.dmrs.length = 1, 2, 1
        pc.dmrs.additional_position, pc.dmrs.num_cdm_groups_without_data = 0, 2
        pc.dmrs.dmrs_port_set, pc.dmrs.n_id, pc.dmrs.n_scid = [port], [1, 1], 0
        pcs.append(pc)
    tx = PUSCHTransmitter(pcs, return_bits=False, output_domain="freq", device="cpu", precision="single")
    # Sionna 2.2.0 defaults to lin LS, LMMSE/maxlog, and boxplus-phi BP20.
    rx = PUSCHReceiver(tx, return_tb_crc_status=True, device="cpu", precision="single")
    return tx, rx


def receive_official(rx, y, no):
    estimate, decoder_input = [], []
    hooks = (
        rx._channel_estimator.register_forward_hook(lambda module, args, out: estimate.append(out)),
        rx._tb_decoder.register_forward_pre_hook(lambda module, args: decoder_input.append(args[0])),
    )
    try:
        bits, crc = rx(y, no)
    finally:
        for hook in hooks:
            hook.remove()
    (h_hat, err_var), = estimate
    llr, = decoder_input
    return bits, crc, llr, h_hat, err_var


def payload(users):
    generator = torch.Generator().manual_seed(942)
    return torch.randint(0, 2, (3, users, 848), generator=generator).float()


def channel_grid(x, antennas, no, *, random_channel=False):
    users = x.shape[1]
    generator = torch.Generator().manual_seed(507)
    if random_channel:
        h = torch.randn((antennas, users), dtype=torch.complex64, generator=generator)
    else:
        rx, tx = torch.arange(antennas)[:, None], torch.arange(users)[None, :]
        h = torch.exp(-2j * torch.pi * rx * tx / antennas)
    clean = torch.einsum("ru,butf->brtf", h, x[:, :, 0])[:, None]
    noise = torch.randn(clean.shape, dtype=clean.dtype, generator=generator) * no[:, None, None, None, None].sqrt()
    return clean + noise


def exhaustive_maxlog(observation, estimate, users):
    """Enumerate QPSK words over the independently known data coordinates."""
    symbols = [symbol for symbol in range(14) if symbol != 2]
    times, freqs = torch.cartesian_prod(torch.tensor(symbols), torch.arange(48)).T
    y = observation.y[:, 0, :, times, freqs].to(torch.complex128)
    h = estimate.h_hat[:, 0, :, :, 0][..., times, freqs].to(torch.complex128)
    err = estimate.err_var.expand_as(estimate.h_hat.real)[:, 0, :, :, 0][..., times, freqs]
    variance = err.double().sum(dim=2) + observation.no[:, None, None].double()

    words = torch.tensor(list(product(range(4), repeat=users)))
    qpsk = torch.tensor([1 + 1j, 1 - 1j, -1 + 1j, -1 - 1j], dtype=torch.complex128) / 2**0.5
    expected_y = torch.einsum("brud,mu->brdm", h, qpsk[words])
    distances = ((y[..., None] - expected_y).abs().square() / variance[..., None]).sum(dim=1)
    llrs = []
    for ue, shift in product(range(users), (1, 0)):
        ones = ((words[:, ue] >> shift) & 1).bool()
        llrs.append(distances[..., ~ones].amin(-1) - distances[..., ones].amin(-1))
    return torch.stack(llrs, dim=-1).reshape(len(y), -1, users, 2).transpose(1, 2).flatten(2).clamp(-20, 20)


class MuConfigTests(unittest.TestCase):
    def test_system_files_and_roundtrip(self):
        for users, antennas in ((1, 4), (2, 4), (2, 2)):
            with self.subTest(users=users, antennas=antennas):
                path = ROOT / f"configs/system/pusch_4prb_mcs9_u{users}r{antennas}.toml"
                config, sources = load_link_config(path)
                self.assertEqual(sources, (path,))
                self.assertEqual(config, link_v2(users, antennas))
                self.assertEqual(config.to_dict()["system"]["n_rntis"], (1, 2)[:users])
                self.assertEqual(config.to_dict()["dmrs"]["ports"], (0, 2)[:users])
                self.assertEqual(link_from_dataset(_system_metadata(config, config.runtime.device)), config)

    def test_rejects_invalid_layouts(self):
        v1, v2 = LinkConfig(), link_v2(2, 4)
        for config, invalid, error in (
            (v1, {"layout_version": 3}, "layout_version"),
            (v1, {"num_tx": 2}, "one user"),
            (v1, {"num_rx_ant": 4}, "1Tx/1Rx"),
            (v1, {"n_rntis": (1,)}, "require layout_version=2"),
            (v2, {"num_tx": 3}, "supports U"),
            (v2, {"num_layers": 2}, "one antenna and layer"),
            (v2, {"num_tx_ant": 2}, "one antenna and layer"),
            (v2, {"num_rx_ant": 3}, "supports U"),
            (v2, {"n_rnti": 2}, "default scalar"),
            (v2, {"n_rntis": ()}, "n_rntis"),
            (v2, {"n_rntis": (1,)}, "n_rntis"),
            (v2, {"n_rntis": (1, 1)}, "n_rntis"),
            (v2, {"n_rntis": (0, 65519)}, "n_rntis"),
            (v2, {"n_rntis": (1, 65520)}, "n_rntis"),
            (v2, {"n_cell_id": 2}, "n_cell_id=1"),
            (v2, {"mcs_index": 4}, "MCS table 1 index 9"),
        ):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, error):
                replace(config, system=replace(config.system, **invalid)).validate()
        for config, invalid, error in (
            (v1, {"ports": (0,)}, "require layout_version=2"),
            (v2, {"ports": ()}, "dmrs.ports"),
            (v2, {"ports": (0, 0)}, "dmrs.ports"),
            (v2, {"ports": (0, 1)}, "dmrs.ports"),
            (v2, {"port": 2}, "default scalar"),
            (v2, {"n_scid": 1}, "n_scid=0"),
        ):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, error):
                replace(config, dmrs=replace(config.dmrs, **invalid)).validate()
        with self.assertRaisesRegex(ValueError, "BP20"):
            replace(v2, baseline=replace(v2.baseline, num_bp_iter=10)).validate()
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "link.toml"
            for content in ("[system]\nn_rntis = []\n", "[dmrs]\nports = []\n"):
                path.write_text(content)
                with self.assertRaisesRegex(ValueError, "require layout_version=2"):
                    load_link_config(path)
            path.write_text('profile = "round1"\n[system]\nlayout_version = 2\nn_rntis = [1]\n[dmrs]\nports = [0]\n')
            with self.assertRaisesRegex(ValueError, "round1 requires layout_version=1"):
                load_link_config(path)

    def test_layout_id_binds_topology_and_ordered_ue_table(self):
        config = link_v2(2, 4)
        original = build_pusch(config, "cpu").adapter
        self.assertEqual(original.layout_id, build_pusch(config, "cpu").adapter.layout_id)
        self.assertNotEqual(original.layout_id, build_pusch(link_v2(2, 2), "cpu").adapter.layout_id)
        reversed_config = replace(config, system=replace(config.system, n_rntis=(2, 1)),
                                  dmrs=replace(config.dmrs, ports=(2, 0)))
        swapped = build_pusch(reversed_config, "cpu").adapter
        self.assertNotEqual(original.layout_id, swapped.layout_id)
        self.assertEqual(original.ue_table, swapped.ue_table[::-1])
        rnti_changed = replace(config, system=replace(config.system, n_rntis=(3, 2)))
        self.assertNotEqual(original.layout_id, build_pusch(rnti_changed, "cpu").adapter.layout_id)
        self.assertNotEqual(build_pusch(link_v2(1, 1), "cpu").adapter.layout_id,
                            build_pusch(LinkConfig(), "cpu").adapter.layout_id)
        self.assertEqual(original.metadata()["ue_table"], [
            {"port": port, "n_rnti": rnti, "tb_n_id": 1, "dmrs_n_id": (1, 1), "n_scid": 0}
            for port, rnti in ((0, 1), (2, 2))
        ])


class MuLinkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        seed_all(42, "cpu")

    def assert_result_shapes(self, result, batch_size, users, antennas):
        self.assertEqual(result.tb_hat.shape, (batch_size, users, 848))
        self.assertEqual(result.tb_crc.shape, (batch_size, users))
        self.assertEqual(result.tb_crc.dtype, torch.bool)
        self.assertEqual(result.llr.shape, (batch_size, users, 1248))
        self.assertTrue(bool(result.llr.isfinite().all()))
        shape = (batch_size, 1, antennas, users, 1, 14, 48)
        self.assertEqual(result.h_hat.shape, shape)
        self.assertEqual(torch.broadcast_shapes(result.err_var.shape, shape), shape)

    @torch.inference_mode()
    def test_mapper_order_and_bp_oracle(self):
        for users, antennas in TOPOLOGIES:
            with self.subTest(users=users, antennas=antennas):
                components = build_pusch(link_v2(users, antennas), "cpu")
                adapter = components.adapter
                bits = payload(users)
                x, mapper = adapter.transmit(bits)
                self.assertEqual(x.shape, (len(bits), users, 1, 14, 48))
                self.assertEqual(mapper.shape, (len(bits), users, 1248))
                self.assertEqual(adapter.type_grid.shape, (users, 1, 14, 48))
                self.assertEqual(adapter.data_re_indices.shape, (users, 624, 2))
                self.assertTrue(adapter.validate_mapping(mapper, x))
                metadata = adapter.metadata()
                self.assertEqual((metadata["layout_version"], metadata["num_tx"], metadata["num_rx_ant"],
                                  metadata["num_data_re"]), (2, users, antennas, 624))
                pilots = adapter.resource_grid.pilot_pattern.pilots
                self.assertEqual(pilots.shape, (users, 1, 48))
                self.assertTrue(bool(((pilots != 0).sum(-1) == 24).all()))
                if users == 2:
                    self.assertFalse(bool(((pilots[0] != 0) & (pilots[1] != 0)).any()))
                    self.assertTrue(torch.equal(x[:, 0, 0, 2, 1::2], torch.zeros_like(x[:, 0, 0, 2, 1::2])))
                    self.assertTrue(torch.equal(x[:, 1, 0, 2, ::2], torch.zeros_like(x[:, 1, 0, 2, ::2])))
                    self.assertFalse(torch.equal(bits[:, 0], bits[:, 1]))
                    with self.assertRaises(AssertionError):
                        adapter.validate_mapping(mapper.flip(1), x)
                llr = 20 * (2 * mapper - 1)
                decoded, crc = components.receiver.decoder(llr)
                self.assertTrue(torch.equal(decoded, bits))
                self.assertEqual(crc.shape, (len(bits), users))
                self.assertTrue(bool(crc.all()))
                if users == 2:
                    swapped, _ = components.receiver.decoder(llr.flip(1))
                    self.assertTrue(bool((swapped != bits).any(-1).all()))

    @torch.inference_mode()
    def test_official_receiver_for_all_topologies(self):
        no = torch.tensor([.002, .003, .004])
        for users, antennas in TOPOLOGIES:
            components = build_pusch(link_v2(users, antennas), "cpu")
            adapter = components.adapter
            bits = payload(users)
            tx, rx = official_link(users)
            x = tx(bits)
            self.assertTrue(torch.equal(adapter.transmit(bits)[0], x))
            for random_channel in (False, True):
                with self.subTest(users=users, antennas=antennas, random_channel=random_channel):
                    y = channel_grid(x, antennas, no, random_channel=random_channel)
                    obs = ObservationBatch(torch.arange(len(y)), y, no, adapter.layout_id)
                    result = components.receiver(obs)
                    self.assert_result_shapes(result, len(bits), users, antennas)
                    expected_tb, expected_crc, expected_llr, expected_h, expected_err = receive_official(rx, y, no)
                    self.assertTrue(torch.equal(result.tb_hat, expected_tb))
                    self.assertTrue(torch.equal(result.tb_crc, expected_crc))
                    torch.testing.assert_close(result.h_hat, expected_h, rtol=1e-5, atol=1e-6)
                    torch.testing.assert_close(result.err_var, expected_err, rtol=1e-5, atol=1e-6)
                    torch.testing.assert_close(result.llr, expected_llr, rtol=0, atol=1e-4)
                    if antennas >= users:
                        self.assertTrue(torch.equal(result.tb_hat, bits))
                        self.assertTrue(bool(result.tb_crc.all()))

    @torch.inference_mode()
    def test_reference_receivers_and_maxlog(self):
        no = torch.tensor([.06, .10, .14])
        high_snr_no = torch.tensor([.002, .003, .004])
        for users, antennas in TOPOLOGIES:
            components = build_pusch(link_v2(users, antennas), "cpu")
            adapter = components.adapter
            ep = build_ep_receiver(components)
            self.assertIs(ep.channel_estimator, components.receiver.channel_estimator)
            self.assertIs(ep.decoder, components.receiver.decoder)
            if antennas < users:
                with self.assertRaisesRegex(ValueError, "K-best requires"):
                    build_kbest_receiver(components)
                kbest = None
            else:
                kbest = build_kbest_receiver(components)
                self.assertIs(kbest.channel_estimator, components.receiver.channel_estimator)
                self.assertIs(kbest.decoder, components.receiver.decoder)
            bits = payload(users)
            x, _ = adapter.transmit(bits)
            for random_channel in (False, True):
                with self.subTest(users=users, antennas=antennas, random_channel=random_channel):
                    y = channel_grid(x, antennas, no, random_channel=random_channel)
                    obs = ObservationBatch(torch.arange(len(y)), y, no, adapter.layout_id)
                    baseline, ep_result = components.receiver(obs), ep(obs)
                    self.assert_result_shapes(ep_result, len(bits), users, antennas)
                    self.assertTrue(torch.equal(ep_result.h_hat, baseline.h_hat))
                    self.assertTrue(torch.equal(ep_result.err_var, baseline.err_var))
                    if kbest is not None:
                        result = kbest(obs)
                        self.assert_result_shapes(result, len(bits), users, antennas)
                        self.assertTrue(torch.equal(result.h_hat, baseline.h_hat))
                        self.assertTrue(torch.equal(result.err_var, baseline.err_var))
                        expected = exhaustive_maxlog(obs, baseline, users)
                        self.assertTrue(bool(((result.llr - expected).abs() < 1e-4).all()),
                                        f"max LLR difference: {(result.llr - expected).abs().max()}")
                        high_snr_y = channel_grid(x, antennas, high_snr_no, random_channel=random_channel)
                        high_snr_obs = replace(obs, y=high_snr_y, no=high_snr_no)
                        for receiver in (kbest, ep):
                            decoded = receiver(high_snr_obs)
                            self.assertTrue(torch.equal(decoded.tb_hat, bits))
                            self.assertTrue(bool(decoded.tb_crc.all()))


class MuGuardTests(unittest.TestCase):
    def test_legacy_only_runtime_consumers_reject_even_v2_1t1r(self):
        config = link_v2(1, 1)
        components = build_pusch(config, "cpu")
        adapter = components.adapter
        experiment = replace(load_experiment(ROOT / "configs/experiments/b2.toml")[0], link=config)
        nrx_experiment = replace(load_experiment(ROOT / "configs/experiments/nrx_matched.toml")[0], link=config)
        model = SimpleNamespace(components=components)
        self.assertIs(build_receiver("b0", components), components.receiver)
        checks = (
            ("AWGN/TDL.*M2", lambda: SoftwareChannel("cpu", adapter.resource_grid, config.tdl)),
            ("AWGN/TDL.*M2", lambda: E2EModel(config, "cpu", 42)),
            ("Dataset export.*M2", lambda: make_testset(None, config, None, "cpu", ROOT)),
            ("Dataset export.*M2", lambda: export_training(experiment, "joint", 42, "train", None, "cpu", ROOT)),
            ("Sample export.*M2", lambda: export_samples(config, "cpu", None)),
            ("Link checks.*M3", lambda: link_checks.evaluate(config, "cpu", None)),
            ("OFDM loopback.*M3", lambda: link_checks.ofdm_loopback(model, None)),
            ("B1.*M4", lambda: OuterTransformer(adapter)),
            ("B1.*M4", lambda: build_receiver("b1", components)),
            ("CodingAdapter/G-ECCT.*layout_version=1", lambda: CodingAdapter(adapter.encoder, components.receiver.decoder)),
            ("b2/G-ECCT.*layout_version=1", lambda: build_receiver("b2", components)),
            ("decoder/G-ECCT.*layout_version=1", lambda: build_receiver("decoder", components)),
            ("NRX.*M5", lambda: build_receiver("nrx", components)),
            ("NRX replay.*M5", lambda: NrxReplayReceiver(components, None, None, None, adapter.layout_id)),
            ("NRX.*M5", lambda: resolve_native_experiment(nrx_experiment, ROOT, None)),
            ("Native NRX.*M5", lambda: Frontend({"system_config": config.to_dict()}, {}, {}, None)),
            ("Native NRX.*M5", lambda: Frontend({}, {"system_config": config.to_dict()}, {}, None)),
            ("Hardware.*layout_version=1", lambda: WaveformSpec.from_adapter(adapter)),
            ("Hardware.*layout_version=1", lambda: export_waveform(model, None, None)),
        )
        for error, call in checks:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                call()
        for stage in ("decoder", "joint", "outer"):
            options = SimpleNamespace(stage=stage)
            error = "B1 training.*M4" if stage == "outer" else f"{stage} training/G-ECCT.*layout_version=1"
            with self.subTest(stage=stage):
                with self.assertRaisesRegex(ValueError, error):
                    TrainOptions.from_experiment(experiment, stage, 42)
                with self.assertRaisesRegex(ValueError, error):
                    build_training(experiment, "cpu", options)
                with self.assertRaisesRegex(ValueError, error):
                    train(experiment, "cpu", options, None, ROOT)

    def test_legacy_file_consumers_reject_v2_metadata(self):
        config = link_v2(2, 4)
        layout = build_pusch(config, "cpu").adapter.metadata()
        with tempfile.TemporaryDirectory(dir=ROOT) as temporary:
            directory = Path(temporary) / "dataset"
            output = Path(temporary) / "output"
            manifest = {"status": "completed", "schema_version": 1, "paired_observations": True,
                        "system_config": config.to_dict(), "layout": layout}
            shards.write_json(directory / "manifest.json", manifest)
            for error, call in (
                ("Dataset shards.*M2", lambda: shards.read_manifest(directory)),
                ("Dataset shards.*M2", lambda: shards.read_shard(directory, manifest, {})),
                ("Observation shards.*M2", lambda: shards.observations(None, layout)),
                ("Label shards.*M2", lambda: shards.labels(None, None, layout)),
                ("Prediction shards.*M5", lambda: shards.predictions(None, None, layout, None)),
                ("Paired evaluation.*M3", lambda: paired.evaluate(directory, [], output, ROOT)),
                ("Dataset evaluation/oracle.*M3", lambda: oracle.check_dataset(directory, output)),
                ("Evaluation report.*M3", lambda: report.build_report([directory], output)),
            ):
                with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                    call()
            self.assertFalse(output.exists())

    def test_experiment_loader_rejects_neural_receivers(self):
        with tempfile.TemporaryDirectory() as temporary:
            configs = Path(temporary) / "configs"
            configs.mkdir()
            (configs / "system.toml").write_text(
                (ROOT / "configs/system/pusch_4prb_mcs9_u1r4.toml").read_text())
            path = configs / "experiment.toml"
            for kind, error in (("b1", "B1.*M4"), ("b2", "B2/G-ECCT.*layout_version=1"), ("nrx", "NRX.*M5")):
                with self.subTest(kind=kind):
                    path.write_text(f'label = "test"\nsystem = "system.toml"\n[receiver]\nkind = "{kind}"\n')
                    with self.assertRaisesRegex(ValueError, error):
                        load_experiment(path)
