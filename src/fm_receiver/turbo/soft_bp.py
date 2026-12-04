"""BP20 with pre-clipping APP and extrinsic LLRs in scrambled Mapper order."""

import torch
from sionna.phy.fec.crc import CRCDecoder
from sionna.phy.fec.ldpc import LDPCBPDecoder
from sionna.phy.fec.ldpc.decoding import vn_update_sum

from ..config.schema import BaselineConfig
from ..decoders.tb import build_tb_decoder
from ..sionna_adapter import require_sionna_version, tb_ldpc_pcm

LLR_MAX = 20.


def _unclipped_app_update(msg_c2v, mask, llr_ch, llr_clipping):
    # In flooding BP the next iteration only uses the outgoing edge messages.
    # Keep their standard clipping and expose the full sum as the decision LLR.
    outgoing, app = vn_update_sum(msg_c2v, mask, llr_ch, None)
    return outgoing.clamp(-llr_clipping, llr_clipping), app


class SoftBPDecoder(torch.nn.Module):
    def __init__(self, adapter):
        super().__init__()
        require_sionna_version()
        if adapter.pusch_config.tb.mcs_index != 9:
            raise ValueError("C1 soft BP requires MCS 9")
        encoder = adapter.encoder
        ldpc = encoder.ldpc_encoder
        if (adapter.layout_version != 2 or (encoder.k, encoder.tb_size, encoder.n) != (848, 848, 1248)
                or encoder.k_padding != 0 or encoder.tb_crc_encoder.crc_degree != "CRC16"
                or encoder.tb_crc_encoder.crc_length != 16 or encoder.num_cbs != 1
                or encoder.cb_crc_encoder is not None or encoder.cw_lengths_sum != 1248
                or (adapter.metadata()["ldpc_base_graph"], ldpc.k, ldpc.n, ldpc.z, ldpc.n_ldpc)
                != ("bg1", 864, 1248, 40, 2720) or ldpc.num_bits_per_symbol != 1
                or encoder.scrambler is None):
            raise ValueError("Soft BP requires the frozen layout-v2, single-CB BG1/CRC16 codec")

        config = BaselineConfig()
        device = encoder.device
        self.tb_decoder = build_tb_decoder(encoder, config, device)
        self.crc_decoder = CRCDecoder(encoder.tb_crc_encoder, precision=config.precision, device=device)
        pcm = tb_ldpc_pcm(self.tb_decoder)
        self.bp = LDPCBPDecoder(pcm, cn_update=config.cn_update, vn_update=_unclipped_app_update,
                                hard_out=False, num_iter=config.num_bp_iter, llr_max=LLR_MAX,
                                precision=config.precision, device=device)
        self.num_ues = encoder.num_tx
        self.num_bits = encoder.n
        perm_inv = encoder.output_perm_inv.to(device)
        self.register_buffer("perm_inv", perm_inv)
        self.register_buffer("perm", perm_inv.argsort())
        ones = torch.ones((1, self.num_ues, self.num_bits), device=device)
        self.register_buffer("scramble_sign", encoder.scrambler(ones, binary=False))

        # LDPC5GDecoder's RV0 rate recovery in the pruned mother-code coordinates.
        # The first 2Z systematic bits are punctured, and filler positions follow k.
        parity_end = 2 * ldpc.z + ldpc.k_filler + ldpc.n
        self.register_buffer("sent", torch.cat((torch.arange(2 * ldpc.z, ldpc.k, device=device),
                                                torch.arange(ldpc.k_ldpc, parity_end, device=device))))
        self.info_bits = ldpc.k
        channel = torch.zeros(pcm.shape[1], device=device)
        channel[ldpc.k:ldpc.k_ldpc] = -LLR_MAX
        self.register_buffer("channel_template", channel)

    def _mapper_input(self, mapper_llr):
        if (mapper_llr.ndim != 3 or mapper_llr.shape[1:] != (self.num_ues, self.num_bits)
                or not mapper_llr.is_floating_point() or mapper_llr.device != self.perm.device):
            raise ValueError(f"Expected real Mapper LLR [B,{self.num_ues},{self.num_bits}] on the decoder device")
        return mapper_llr.float()

    def _full_app(self, mapper_llr):
        cb_llr = (mapper_llr * self.scramble_sign).index_select(-1, self.perm_inv).unsqueeze(-2)
        channel = self.channel_template.expand(*cb_llr.shape[:-1], -1).index_copy(-1, self.sent, cb_llr)
        return self.bp(channel)

    def _tb_from_app(self, full_app):
        # The LDPC hard path resolves zero LLRs to 1 in descrambled coordinates.
        info_hat = (full_app[:, :, 0, :self.info_bits] >= 0).float()
        tb, crc = self.crc_decoder(info_hat)
        return tb, crc.squeeze(-1)

    def _mapper_app(self, full_app):
        return full_app.index_select(-1, self.sent).squeeze(-2).index_select(-1, self.perm) * self.scramble_sign

    @torch.no_grad()
    def decode_app(self, mapper_llr):
        """Return detached Mapper APP for feedback, without doing TB/CRC recovery."""
        return self._mapper_app(self._full_app(self._mapper_input(mapper_llr)))

    @torch.no_grad()
    def decode_round(self, mapper_llr):
        """Derive TB, CRC and Mapper APP from a single soft BP pass."""
        full_app = self._full_app(self._mapper_input(mapper_llr))
        tb, crc = self._tb_from_app(full_app)
        return tb, crc, self._mapper_app(full_app)

    @torch.inference_mode()
    def decode_soft(self, mapper_llr, *, hard_result=None):
        """Return TB, CRC, APP, extrinsic LLRs, and per-frame/UE saturation rates."""
        mapper_llr = self._mapper_input(mapper_llr)
        tb_hat, crc_ok = self.tb_decoder(mapper_llr) if hard_result is None else hard_result
        full_app = self._full_app(mapper_llr)
        soft_tb, soft_crc = self._tb_from_app(full_app)
        if not (torch.equal(soft_tb, tb_hat) and torch.equal(soft_crc, crc_ok)):
            raise RuntimeError("Soft BP and TBDecoder disagree on TB or CRC")
        app = self._mapper_app(full_app)
        # In log(P(1)/P(0)) coordinates APP_j = clip(L_ch,j) + sum_i m_(i->j).
        # These coordinates have only been permuted and sign-flipped, so clipping
        # commutes with the mapping and we can recover the same sum in Mapper order.
        extrinsic = app - mapper_llr.clamp(-LLR_MAX, LLR_MAX)
        diagnostics = {
            "input_saturation_rate": (mapper_llr.abs() >= LLR_MAX).float().mean(dim=-1),
            "app_saturation_rate": (app.abs() >= LLR_MAX).float().mean(dim=-1),
        }
        return tb_hat, crc_ok, app, extrinsic, diagnostics
