"""CPU conformance tests for the C1 soft-iteration components."""

from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch
from scipy.special import j0
from sionna.phy.fec.ldpc import LDPC5GDecoder
from sionna.phy.fec.ldpc.decoding import vn_update_sum
from sionna.phy.mapping import LLRs2SymbolLogits, SymbolLogits2Moments
from sionna.phy.mimo import MMSEPICDetector as MimoPIC
from sionna.phy.nr.utils import generate_prng_seq
from sionna.phy.ofdm import LinearDetector

from fm_receiver.builders import build_pusch
from fm_receiver.config import load_testset
from fm_receiver.data.schema import ObservationBatch
from fm_receiver.turbo.da_ce import DataAidedChannelEstimator
from fm_receiver.turbo.detect import MapperPICDetector
from fm_receiver.turbo.oracle import OracleDataReceiver, rebuild_oracle_grid
from fm_receiver.turbo.soft_bp import SoftBPDecoder
from fm_receiver.turbo.symbols import mapper_llr_to_symbols

ROOT = Path(__file__).resolve().parents[1]


def rel_error(actual, reference):
    return float((actual - reference).norm() / reference.norm())


def noise_sample(shape, seed, dtype=torch.float32):
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed), dtype=dtype)


class TurboComponentsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(4)
        cls.links, cls.configs = {}, {}
        for users in (1, 2):
            _, config, _ = load_testset(ROOT / f"configs/testsets/b_u{users}r4_test.toml")
            cls.configs[users] = config
            cls.links[users] = build_pusch(config, "cpu")

    def static_fixture(self, users, *, noisy=False):
        adapter = self.links[users].adapter
        generator = torch.Generator().manual_seed(815)
        tb = torch.randint(0, 2, (2, users, 848), generator=generator).float()
        tx, bits = adapter.transmit(tb)
        # Unequal UE powers and nonorthogonal receive vectors.
        antennas = torch.arange(1, 5)[:, None]
        ues = torch.arange(1, users + 1)[None, :]
        static = (0.65 + 0.08 * antennas + 0.16 * ues) * torch.exp(0.5j * antennas * ues)
        h = static[None, None, :, :, None, None, None].expand(2, 1, 4, users, 1, 14, 48)
        y = torch.einsum("brutf,butf->brtf", h[:, 0, :, :, 0], tx[:, :, 0])[:, None]
        no = torch.tensor([1e-5, 3e-5])
        if noisy:
            y = y + noise_sample(y.shape, 91, y.dtype) * no[:, None, None, None, None].sqrt()
        return ObservationBatch(torch.arange(2), y, no, adapter.layout_id), tb, tx, bits, h

    @torch.inference_mode()
    def test_bp_noiseless_mapper_roundtrip_and_ue_scrambling(self):
        for users, components in self.links.items():
            with self.subTest(users=users):
                adapter = components.adapter
                # Equal payloads isolate the effect of different RNTIs on the Mapper bits.
                tb = (noise_sample((2, 1, 848), 102) > 0).float().expand(-1, users, -1)
                _, bits = adapter.transmit(tb)
                signs = []
                for ue, entry in enumerate(adapter.ue_table):
                    self.assertEqual(entry.n_rnti, ue + 1)
                    sequence = generate_prng_seq(1248, (ue + 1) * 2**15 + entry.tb_n_id)
                    signs.append(torch.as_tensor(1 - 2 * sequence, dtype=torch.float32))
                if users == 2:
                    torch.testing.assert_close((2 * bits[:, 0] - 1) * signs[0], (2 * bits[:, 1] - 1) * signs[1],
                                               atol=0, rtol=0)
                llr = (2 * bits - 1) * 30
                tb_hat, crc, app, _, diag = SoftBPDecoder(adapter).decode_soft(llr)
                self.assertTrue(torch.equal(tb_hat, tb))
                self.assertTrue(bool(crc.all()))
                self.assertTrue(torch.equal(app > 0, bits.bool()))
                self.assertTrue(bool((diag["input_saturation_rate"] == 1).all()))
                self.assertTrue(bool((diag["app_saturation_rate"] == 1).all()))

    @torch.inference_mode()
    def test_bp_extrinsic_is_final_check_sum_and_hard_decode_agrees(self):
        components = self.links[2]
        adapter = components.adapter
        _, _, _, bits, _ = self.static_fixture(2)
        llr = (2 * bits - 1) * torch.linspace(25, 80, 1248)
        decoder = SoftBPDecoder(adapter)
        _, _, app, extrinsic, _ = decoder.decode_soft(llr)
        _, _, clipped_app, clipped_ext, _ = decoder.decode_soft(llr.clamp(-20, 20))
        torch.testing.assert_close(app, clipped_app, atol=0, rtol=0)
        torch.testing.assert_close(extrinsic, clipped_ext, atol=0, rtol=0)
        self.assertGreater(float(extrinsic.abs().min()), 1.)
        torch.testing.assert_close(app, extrinsic + llr.clamp(-20, 20), atol=1e-6, rtol=0)

        encoder = adapter.encoder
        sums = []

        def capture_checks(messages, mask, channel, limit):
            # The stock LDPC5GDecoder does rate recovery and carries out all
            # BP updates. Measure its final incoming messages independently.
            sums.append(-(messages.double() * mask).sum(-1))
            return vn_update_sum(messages, mask, channel, limit)

        reference = LDPC5GDecoder(encoder.ldpc_encoder, vn_update=capture_checks,
                                  hard_out=False, return_infobits=False, device="cpu", precision="single")
        perm_inv = encoder.output_perm_inv
        descrambled = encoder.scrambler(llr, binary=False).index_select(-1, perm_inv)
        reference_app = reference(descrambled.unsqueeze(2)).squeeze(2)
        self.assertEqual(len(sums), 20)
        sent = torch.cat((sums[-1][..., 80:864], sums[-1][..., 880:1344]), dim=-1).reshape_as(llr)
        sign = encoder.scrambler(torch.ones_like(llr), binary=False)
        reference_ext = sent.index_select(-1, perm_inv.argsort()) * sign
        torch.testing.assert_close(extrinsic.double(), reference_ext, atol=2e-5, rtol=0)
        torch.testing.assert_close(app.clamp(-20, 20),
                                   encoder.scrambler(reference_app.index_select(-1, perm_inv.argsort()), binary=False),
                                   atol=0, rtol=0)
        for inputs in (llr, noise_sample((3, 2, 1248), 9) * 9, torch.zeros_like(llr)):
            result = decoder.decode_soft(inputs)
            tb, crc = components.receiver.decoder(inputs)
            self.assertTrue(torch.equal(result[0], tb))
            self.assertTrue(torch.equal(result[1], crc))

    @torch.inference_mode()
    def test_symbol_moments_and_grid_order(self):
        logits = LLRs2SymbolLogits(2, device="cpu", precision="single")
        moments = SymbolLogits2Moments("qam", 2, device="cpu", precision="single")
        for users, components in self.links.items():
            with self.subTest(users=users):
                adapter = components.adapter
                _, _, tx, bits, _ = self.static_fixture(users)
                llr = noise_sample(bits.shape, 11) * 6
                x, v = mapper_llr_to_symbols(llr, adapter)
                mean_ref, var_ref = moments(logits(llr.unflatten(-1, (-1, 2))))
                self.assertEqual(x.shape, (2, users, 14, 48))
                for ue, (t, f) in enumerate(adapter.data_re_indices.transpose(1, 2)):
                    torch.testing.assert_close(x[:, ue, t, f], mean_ref[:, ue], atol=3e-7, rtol=0)
                    torch.testing.assert_close(v[:, ue, t, f], var_ref[:, ue], atol=3e-7, rtol=0)
                self.assertTrue(bool((x[:, ~adapter.data_mask] == 0).all()))
                self.assertTrue(bool((v[:, ~adapter.data_mask] == 0).all()))
                x_hard, var_hard = mapper_llr_to_symbols((2 * bits - 1) * 60, adapter)
                torch.testing.assert_close(x_hard[:, adapter.data_mask], tx[:, :, 0][:, adapter.data_mask],
                                           atol=1e-7, rtol=0)
                self.assertLess(float(var_hard.max()), 1e-7)

    @torch.inference_mode()
    def test_da_static_channel_reference_and_pilot_only(self):
        for users, components in self.links.items():
            with self.subTest(users=users):
                obs, _, tx, _, h_true = self.static_fixture(users, noisy=True)
                estimator = DataAidedChannelEstimator(components.adapter)
                x = tx[:, :, 0]
                v = torch.zeros_like(x.real)
                with patch("torch.linalg.cholesky_ex", wraps=torch.linalg.cholesky_ex) as factor:
                    h, e, diag = estimator(obs, x, v, h_true, torch.zeros(()))
                self.assertEqual(factor.call_count, len(x) * users)
                ref, e_ref, _ = estimator.estimate_reference(obs, x, v, h_true, torch.zeros(()))
                pilot, e_pilot, pd = estimator(obs, pilot_only=True)
                self.assertEqual(h.shape, h_true.shape)
                self.assertEqual(e.broadcast_to(h.shape).shape, h.shape)
                self.assertEqual(h.dtype, torch.complex64)
                self.assertEqual(ref.dtype, torch.complex128)
                self.assertLess(rel_error(h, h_true), 1e-2)
                self.assertLess(rel_error(h, ref), 1e-3)
                torch.testing.assert_close(e.double(), e_ref, atol=3e-6, rtol=0)
                self.assertLess(rel_error(h, h_true), rel_error(pilot, h_true))
                self.assertTrue(bool((e < e_pilot).all()))
                self.assertTrue(bool((diag["effective_data_re"] == 624).all()))
                self.assertTrue(bool((pd["effective_data_re"] == 0).all()))
                self.assertFalse(bool((diag["nonfinite"] | diag["factorization_failed"]).any()))
                torch.testing.assert_close(diag["diagonal_loading"], torch.full((2, users), 1e-6), atol=0, rtol=0)

    @torch.inference_mode()
    def test_da_two_ue_exchange_symmetry(self):
        obs, tb, tx, _, h_true = self.static_fixture(2, noisy=True)
        config = self.configs[2]
        swapped = build_pusch(replace(config, system=replace(config.system, n_rntis=(2, 1)),
                                      dmrs=replace(config.dmrs, ports=(2, 0))), "cpu")
        tx_swap, _ = swapped.adapter.transmit(tb.flip(1))
        torch.testing.assert_close(tx.flip(1), tx_swap, atol=0, rtol=0)
        estimator = DataAidedChannelEstimator(self.links[2].adapter)
        swapped_estimator = DataAidedChannelEstimator(swapped.adapter)
        confidence = torch.linspace(0, 1, 2 * 14 * 48).reshape(1, 2, 14, 48)
        x = tx[:, :, 0] * confidence
        v = 1 - confidence.square().expand_as(x)
        h_prev = h_true * 0.93
        e_prev = torch.linspace(0.01, 0.08, 8).reshape(1, 1, 4, 2, 1, 1, 1)
        h, e, d = estimator(obs, x, v, h_prev, e_prev)
        h_swap, e_swap, ds = swapped_estimator(replace(obs, layout_id=swapped.adapter.layout_id),
                                               x.flip(1), v.flip(1), h_prev.flip(3), e_prev.flip(3))
        torch.testing.assert_close(h, h_swap.flip(3), atol=1e-6, rtol=0)
        torch.testing.assert_close(e, e_swap.flip(3), atol=1e-6, rtol=0)
        self.assertTrue(torch.equal(d["effective_data_re"], ds["effective_data_re"].flip(1)))
        self.assertNotEqual(d["effective_data_re"][0, 0].item(), d["effective_data_re"][0, 1].item())

    @torch.inference_mode()
    def test_da_small_explicit_posterior_and_residual_model(self):
        obs, _, tx, _, h_true = self.static_fixture(2)
        adapter = self.links[2].adapter
        estimator = DataAidedChannelEstimator(adapter)
        no = 0.12
        obs = replace(obs, no=torch.tensor(no, dtype=torch.float64))
        # Keep one data RE so the reference can explicitly build the observation operator.
        t, f = 3, 7
        x = torch.zeros_like(tx[:, :, 0])
        x[:, :, t, f] = tx[:, :, 0, t, f] * torch.tensor([0.7, 0.4])
        v = 1 - x.abs().square()
        previous = h_true * (0.65 + 0.3j)
        err = torch.linspace(0.02, 0.09, 8).reshape(1, 1, 4, 2, 1, 1, 1)
        h, e, diag = estimator(obs, x, v, previous, err)
        self.assertTrue(bool((diag["effective_data_re"] == 1).all()))

        ts, fs = np.divmod(np.arange(672), 48)
        carriers = np.arange(48)
        freq_diff = (carriers[:, None] - carriers) * 15_000
        delays = np.arange(64) * 4.6875e-6 / 64
        rf = np.exp(-2j * np.pi * freq_diff[:, :, None] * delays).mean(-1)
        rt = j0((2 * np.pi * 500 * 52 / 720_000) * (ts[:, None] - ts))
        r = torch.from_numpy(rt * rf[fs[:, None], fs])
        torch.testing.assert_close(estimator.cov128, r, atol=1e-14, rtol=0)
        for frame in range(2):
            for ue, other in ((0, 1), (1, 0)):
                active_pilots = (tx[frame, ue, 0] != 0) & ~adapter.data_mask[ue]
                columns = active_pilots.flatten().nonzero().flatten()
                self.assertEqual(len(columns), 24)
                p = tx[frame, ue, 0][active_pilots].to(torch.complex128)
                y = obs.y[frame, 0].flatten(-2).to(torch.complex128)
                h_other = previous[frame, 0, :, other, 0, t, f].to(torch.complex128)
                residual = y[:, t * 48 + f] - h_other * x[frame, other, t, f]
                var_data = (no + v[frame, ue, t, f] + h_other.abs().square().mean() * v[frame, other, t, f]
                            + err[0, 0, :, other].double().mean())
                covariance_noise = torch.diag(torch.cat((no / p.abs().square(), var_data.reshape(1))) + 1e-6)
                operator = torch.zeros(25, 672, dtype=torch.complex128)
                operator[torch.arange(24), columns] = 1
                operator[-1, t * 48 + f] = x[frame, ue, t, f]
                z = torch.cat((y[:, columns] / p, residual[:, None]), dim=-1)
                q = r @ operator.mH
                gain = q @ torch.linalg.inv(operator @ q + covariance_noise)
                ref = gain @ z.mT
                e_ref = (r - gain @ q.mH).diagonal().real
                torch.testing.assert_close(h[frame, 0, :, ue, 0].flatten(-2).mT.to(ref.dtype),
                                           ref, atol=2e-6, rtol=0)
                torch.testing.assert_close(e[frame, 0, 0, ue, 0].flatten().double(), e_ref, atol=2e-6, rtol=0)

    @torch.inference_mode()
    def test_da_empty_data_and_pathological_inputs(self):
        obs, _, tx, _, h_true = self.static_fixture(2)
        estimator = DataAidedChannelEstimator(self.links[2].adapter)
        # Zero thermal noise makes the full system ill-conditioned before loading.
        obs = replace(obs, no=torch.zeros(()))
        pilot, e_pilot, _ = estimator(obs, pilot_only=True)
        x = tx[:, :, 0]
        zero = torch.zeros(())
        for x_weak in (torch.zeros_like(x), 0.01 * x):
            h, e, diag = estimator(obs, x_weak, 1 - x_weak.abs().square(), h_true, zero)
            torch.testing.assert_close(h, pilot, atol=0, rtol=0)
            torch.testing.assert_close(e, e_pilot, atol=0, rtol=0)
            self.assertTrue(bool((diag["effective_data_re"] == 0).all()))
        v_known = torch.zeros_like(x.real)
        ill_h, ill_e, ill_diag = estimator(obs, x, v_known, h_true, zero)
        self.assertTrue(bool(torch.isfinite(ill_h).all() and torch.isfinite(ill_e).all()))
        self.assertFalse(bool(ill_diag["nonfinite"].any()))
        self.assertTrue(bool(((0 <= ill_e) & (ill_e <= 1)).all()))
        torch.testing.assert_close(ill_diag["diagonal_loading"], torch.full((2, 2), 1e-6), atol=0, rtol=0)
        h_wrong, e_wrong, diag = estimator(replace(obs, no=torch.tensor(1e-5)), -x, v_known, h_true, zero)
        self.assertTrue(bool(torch.isfinite(h_wrong).all() and torch.isfinite(e_wrong).all()))
        self.assertFalse(bool((diag["nonfinite"] | diag["factorization_failed"]).any()))
        self.assertTrue(bool(((0 <= e_wrong) & (e_wrong <= 1)).all()))
        self.assertGreater(rel_error(h_wrong, h_true), rel_error(pilot, h_true))

        y_bad = obs.y.clone()
        y_bad[0, :, :, 2, :] = float("nan")
        h, e, diag = estimator(replace(obs, y=y_bad), pilot_only=True)
        self.assertTrue(torch.equal(diag["nonfinite"], torch.tensor([[True, True], [False, False]])))
        self.assertTrue(bool((h[0] == 0).all() and (e[0] == 1).all()))
        self.assertTrue(bool((diag["diagonal_loading"][0] == 0).all()))

        with patch("torch.linalg.cholesky_ex", return_value=(None, torch.tensor(1))):
            h, e, diag = estimator(obs, pilot_only=True)
        self.assertTrue(bool(diag["factorization_failed"].all()))
        self.assertTrue(bool((h == 0).all() and (e == 1).all()))
        self.assertTrue(bool((diag["diagonal_loading"] == 1e-6).all()))

    @torch.inference_mode()
    def test_pic_zero_prior_and_single_stream_negative_control(self):
        for users, components in self.links.items():
            with self.subTest(users=users):
                obs, _, _, bits, h = self.static_fixture(users)
                y = obs.y + 0.5 * noise_sample(obs.y.shape, 77, obs.y.dtype)
                no = torch.tensor([0.25, 0.48]).reshape(2, 1, 1)
                err = torch.tensor(0.02)
                adapter = components.adapter
                linear = LinearDetector("lmmse", "bit", "maxlog", adapter.resource_grid, components.stream_management,
                                        "qam", 2, device="cpu", precision="single")
                pic = MapperPICDetector(components)
                prior = noise_sample(bits.unsqueeze(2).shape, 84) * 2
                lmmse = linear(y, h, err, no).squeeze(2)
                llr_zero = pic(y, h, torch.zeros_like(prior), err, no)
                torch.testing.assert_close(llr_zero, lmmse, atol=8e-5, rtol=5e-6)
                llr_prior = pic(y, h, prior, err, no)
                if users == 1:
                    torch.testing.assert_close(llr_prior, llr_zero, atol=8e-5, rtol=5e-6)
                else:
                    # Apply the MIMO detector directly to the Mapper-ordered data REs.
                    t, f = adapter.data_re_indices[0].T
                    mimo = MimoPIC("bit", "maxlog", num_iter=1, constellation_type="qam",
                                   num_bits_per_symbol=2, device="cpu", precision="single")
                    y_data = y[:, 0, :, t, f].transpose(1, 2)
                    h_data = h[:, 0, :, :, 0, t, f].permute(0, 3, 1, 2)
                    s = ((no + users * err).unsqueeze(-1) * torch.eye(4, dtype=y.dtype)).expand(-1, len(t), -1, -1)
                    prior_data = prior[:, :, 0].reshape(2, users, 624, 2).transpose(1, 2)
                    ref = mimo(y_data, h_data, s, prior_data).transpose(1, 2).flatten(-2)
                    torch.testing.assert_close(llr_prior, ref, atol=8e-5, rtol=5e-6)
                    self.assertGreater(float((llr_prior - llr_zero).abs().max()), 0.1)

    @torch.inference_mode()
    def test_oracle_data_requires_explicit_grid_and_preserves_ordinary_inference(self):
        for users, components in self.links.items():
            with self.subTest(users=users):
                obs, tb, tx, _, _ = self.static_fixture(users)
                before = components.receiver(obs)
                oracle = OracleDataReceiver(components)
                with self.assertRaisesRegex(ValueError, "infer_oracle_data"):
                    oracle(obs)
                with self.assertRaisesRegex(ValueError, "TX grid"):
                    oracle.infer_oracle_data(obs, tb)
                rebuilt = rebuild_oracle_grid(components.adapter, tb)
                torch.testing.assert_close(rebuilt, tx, rtol=0, atol=0)
                result = oracle.infer_oracle_data(obs, rebuilt)
                self.assertTrue(torch.equal(result.tb_hat, tb))
                self.assertTrue(bool(result.tb_crc.all()))
                after = components.receiver(obs)
                for name in ("tb_hat", "tb_crc", "llr", "h_hat", "err_var"):
                    self.assertTrue(torch.equal(getattr(before, name), getattr(after, name)))
                failure = {"nonfinite": torch.zeros(2, users, dtype=torch.bool),
                           "factorization_failed": torch.ones(2, users, dtype=torch.bool)}
                with patch.object(oracle, "estimator", return_value=(result.h_hat, result.err_var, failure)):
                    with self.assertRaisesRegex(FloatingPointError, "Oracle-data channel estimation failed"):
                        oracle.infer_oracle_data(obs, rebuilt)
