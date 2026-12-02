from sionna.phy.nr import TBDecoder

from ..config.schema import BaselineConfig


def build_tb_decoder(encoder, config, device):
    return TBDecoder(encoder, num_bp_iter=config.num_bp_iter,
                     cn_update=config.cn_update, precision=config.precision, device=device)


def bp20_contract():
    """The common decoder used by the frozen v2 link."""
    config = BaselineConfig()
    return {"decoder": "sionna.phy.nr.TBDecoder", "sionna_version": "2.2.0",
            "num_bp_iter": config.num_bp_iter, "cn_update": config.cn_update,
            "precision": config.precision, "llr": "scrambled Mapper order, log(P(1)/P(0))"}


def decode_mapper_oracle(decoder, mapper_bits):
    """Replay the captured, scrambled Mapper bits as confident LLRs in layout UE order."""
    return decoder((mapper_bits.float() * 2 - 1) * 20)
