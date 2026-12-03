"""One OFDM MMSE-PIC pass with a scrambled Mapper-order prior."""

from sionna.phy.ofdm import MMSEPICDetector

from ..sionna_adapter import require_sionna_version


class MapperPICDetector:
    def __init__(self, components):
        require_sionna_version()
        adapter = components.adapter
        if adapter.layout_version != 2:
            raise ValueError("MMSE-PIC requires the layout-v2 PUSCH grid")
        if adapter.pusch_config.tb.mcs_index != 9:
            raise ValueError("C1 MMSE-PIC requires MCS 9")
        self.prior_shape = (adapter.num_tx, 1, adapter.encoder.n)
        tx = adapter.transmitter
        self.detector = MMSEPICDetector("bit", "maxlog", adapter.resource_grid, components.stream_management,
                                        num_iter=1, constellation_type="qam", num_bits_per_symbol=2,
                                        precision=tx.precision, device=tx.device)

    def __call__(self, y, h_hat, prior, err_var, no):
        """Take [B,U,1,1248] prior LLRs and return [B,U,1248] extrinsic LLRs."""
        if prior.shape != (len(y), *self.prior_shape) or not prior.is_floating_point():
            raise ValueError("Expected real Mapper-order prior [B,U,1,1248]")
        # With one stream per UE there is no layer permutation. Sionna already
        # subtracts the prior in the MIMO detector, before extracting data REs.
        return self.detector(y, h_hat, prior, err_var, no).squeeze(2)
