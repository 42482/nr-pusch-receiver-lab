"""NRX-style component construction, separate from configuration parsing."""

from dataclasses import dataclass
import numpy as np
import torch
from sionna.phy.nr import (PUSCHConfig, PUSCHTransmitter, PUSCHReceiver, PUSCHLSChannelEstimator,
                           PUSCHLMMSEChannelEstimator)
from sionna.phy.mimo import StreamManagement
from sionna.phy.ofdm import EPDetector, KBestDetector, LinearDetector

from .config import LinkConfig
from .channel_stats import load_channel_stats, robust_covariances
from .decoders.tb import build_tb_decoder
from .receivers.baseline import BaselineReceiver, GenieReceiver
from .sionna_adapter import PuschAdapter, require_sionna_version


@dataclass
class PuschComponents:
    adapter: PuschAdapter
    receiver: BaselineReceiver
    default_receiver: PUSCHReceiver
    stream_management: StreamManagement


def build_pusch(config: LinkConfig, device: str) -> PuschComponents:
    if config.system.layout_version == 2:
        return _build_pusch_v2(config, device)
    config.validate()
    require_sionna_version()
    s, d, r = config.system, config.dmrs, config.baseline
    pc = PUSCHConfig()
    pc.carrier.n_size_grid = s.n_size_bwp
    pc.carrier.subcarrier_spacing = s.subcarrier_spacing_khz
    pc.carrier.cyclic_prefix = s.cyclic_prefix
    pc.carrier.n_cell_id = s.n_cell_id
    pc.carrier.slot_number = s.slot_number
    pc.carrier.frame_number = s.frame_number
    pc.n_size_bwp = s.n_size_bwp
    pc.n_start_bwp = 0
    pc.num_antenna_ports = s.num_tx_ant
    pc.num_layers = s.num_layers
    pc.precoding = s.precoding
    pc.symbol_allocation = [0, s.num_ofdm_symbols]
    pc.mapping_type = d.mapping_type
    pc.n_rnti = s.n_rnti
    pc.tb.mcs_table = s.mcs_table
    pc.tb.mcs_index = s.mcs_index
    pc.tb.n_id = s.n_cell_id
    for name in ("config_type", "type_a_position", "length", "additional_position",
                 "num_cdm_groups_without_data", "n_scid"):
        setattr(pc.dmrs, name, getattr(d, name))
    pc.dmrs.dmrs_port_set = [d.port]
    pc.dmrs.n_id = [s.n_cell_id, s.n_cell_id]
    pc.check_config()
    tx = PUSCHTransmitter(pc, return_bits=False, output_domain="freq",
                          precision=r.precision, device=device)
    adapter = PuschAdapter(tx, pc)
    if int(pc.tb.num_bits_per_symbol) != 2:
        raise RuntimeError("Resolved MCS is not QPSK")
    if tx.resource_grid.fft_size != 12 * s.n_size_bwp:
        raise RuntimeError("Resolved allocation differs from the requested PRBs")
    est = PUSCHLSChannelEstimator(tx.resource_grid, d.length, d.additional_position,
                                 d.num_cdm_groups_without_data, interpolation_type=r.interpolation,
                                 precision=r.precision, device=device)
    streams = StreamManagement(np.ones((1, 1), dtype=bool), 1)
    detector = LinearDetector(r.equalizer, "bit", r.demapping, tx.resource_grid, streams,
                              "qam", 2, precision=r.precision, device=device)
    decoder = build_tb_decoder(adapter.encoder, r, device)
    rx = PUSCHReceiver(tx, channel_estimator=est, mimo_detector=detector, tb_decoder=decoder,
                       return_tb_crc_status=True, precision=r.precision, device=device)
    default = PUSCHReceiver(tx, return_tb_crc_status=True, precision=r.precision, device=device)
    return PuschComponents(adapter, BaselineReceiver(rx, est, decoder, adapter.layout_id), default, streams)


def _build_pusch_v2(config, device):
    config.validate()
    require_sionna_version()
    s, d, r = config.system, config.dmrs, config.baseline
    ue_table = config.ue_table
    pcs = []
    for ue in ue_table:
        pc = PUSCHConfig()
        pc.carrier.n_size_grid = s.n_size_bwp
        pc.carrier.subcarrier_spacing = s.subcarrier_spacing_khz
        pc.carrier.cyclic_prefix = s.cyclic_prefix
        pc.carrier.n_cell_id = s.n_cell_id
        pc.carrier.slot_number = s.slot_number
        pc.carrier.frame_number = s.frame_number
        pc.n_size_bwp = s.n_size_bwp
        pc.n_start_bwp = 0
        pc.num_antenna_ports = s.num_tx_ant
        pc.num_layers = s.num_layers
        pc.precoding = s.precoding
        pc.symbol_allocation = [0, s.num_ofdm_symbols]
        pc.mapping_type = d.mapping_type
        pc.n_rnti = ue.n_rnti
        pc.tb.mcs_table = s.mcs_table
        pc.tb.mcs_index = s.mcs_index
        pc.tb.n_id = ue.tb_n_id
        for name in ("config_type", "type_a_position", "length", "additional_position",
                     "num_cdm_groups_without_data"):
            setattr(pc.dmrs, name, getattr(d, name))
        pc.dmrs.dmrs_port_set = [ue.port]
        pc.dmrs.n_id = list(ue.dmrs_n_id)
        pc.dmrs.n_scid = ue.n_scid
        pc.check_config()
        pcs.append(pc)
    tx = PUSCHTransmitter(pcs, return_bits=False, output_domain="freq",
                          precision=r.precision, device=device)
    adapter = PuschAdapter(tx, pcs[0], system=s, ue_table=ue_table)
    est = PUSCHLSChannelEstimator(tx.resource_grid, d.length, d.additional_position,
                                 d.num_cdm_groups_without_data, interpolation_type=r.interpolation,
                                 precision=r.precision, device=device)
    streams = StreamManagement(np.ones((1, s.num_tx), dtype=bool), 1)
    detector = LinearDetector(r.equalizer, "bit", r.demapping, tx.resource_grid, streams,
                              "qam", 2, precision=r.precision, device=device)
    decoder = build_tb_decoder(adapter.encoder, r, device)
    rx = PUSCHReceiver(tx, channel_estimator=est, stream_management=streams,
                       mimo_detector=detector, tb_decoder=decoder,
                       return_tb_crc_status=True, precision=r.precision, device=device)
    default = PUSCHReceiver(tx, return_tb_crc_status=True, precision=r.precision, device=device)
    rx_grid_shape = (1, s.num_rx_ant, s.num_ofdm_symbols, tx.resource_grid.fft_size)
    return PuschComponents(adapter, BaselineReceiver(rx, est, decoder, adapter.layout_id,
                                                     rx_grid_shape=rx_grid_shape), default, streams)


def build_kbest_receiver(components: PuschComponents, *, channel_estimator=None) -> BaselineReceiver:
    """K-best with a full QPSK list and the shared LS/BP20 chain."""
    users = components.adapter.num_tx
    if components.adapter.num_rx_ant < users:
        raise ValueError("K-best requires at least as many receive antennas as UEs")
    return _build_reference_receiver(components, KBestDetector, num_streams=users,
                                     k=4**users, constellation_type="qam", channel_estimator=channel_estimator)


def build_ep_receiver(components: PuschComponents) -> BaselineReceiver:
    """Expectation propagation with the shared LS/BP20 chain."""
    return _build_reference_receiver(components, EPDetector, l=10, beta=0.9)


def build_classical_receiver(components, ce, det, *, stats=None, stats_sha256=None):
    adapter, baseline = components.adapter, components.receiver
    if adapter.layout_version != 2:
        raise ValueError("Receiver classical requires layout_version=2")
    if ce == "ls" and det == "lmmse":
        return baseline
    estimator = None
    if ce == "genie":
        estimator = "perfect"
    elif ce in ("lmmse-robust", "lmmse-stats"):
        tx = adapter.transmitter
        dmrs = adapter.pusch_config.dmrs
        rf, rt = (robust_covariances(adapter.resource_grid) if ce == "lmmse-robust" else
                  load_channel_stats(stats, adapter.layout_id, expected_sha256=stats_sha256))
        estimator = PUSCHLMMSEChannelEstimator(
            adapter.resource_grid, dmrs.length, dmrs.additional_position, dmrs.num_cdm_groups_without_data,
            cov_mat_time=torch.as_tensor(rt, device=tx.device), cov_mat_freq=torch.as_tensor(rf, device=tx.device),
            order="f-t", precision=tx.precision, device=tx.device)
    elif ce != "ls":
        raise ValueError(f"Unknown classical channel estimator: {ce}")
    if det == "kbest":
        return build_kbest_receiver(components, channel_estimator=estimator)
    if det == "lmmse":
        return _build_reference_receiver(components, LinearDetector, equalizer="lmmse", demapping_method="maxlog",
                                         constellation_type="qam", channel_estimator=estimator)
    raise ValueError(f"Unknown classical detector: {det}")


def _build_reference_receiver(components, detector_type, *, channel_estimator=None, **options):
    adapter, baseline = components.adapter, components.receiver
    tx = adapter.transmitter
    streams = components.stream_management
    if channel_estimator is None:
        channel_estimator = baseline.channel_estimator
    kwargs = dict(precision=tx.precision, device=tx.device)
    detector = detector_type(output="bit", resource_grid=adapter.resource_grid,
                             stream_management=streams, num_bits_per_symbol=2,
                             hard_out=False, **options, **kwargs)
    rx = PUSCHReceiver(tx, channel_estimator=channel_estimator, stream_management=streams,
                       mimo_detector=detector, tb_decoder=baseline.decoder,
                       return_tb_crc_status=True, **kwargs)
    if channel_estimator == "perfect":
        return GenieReceiver(rx, baseline.decoder, adapter.layout_id, rx_grid_shape=baseline.rx_grid_shape,
                             num_tx=adapter.num_tx)
    return BaselineReceiver(rx, channel_estimator, baseline.decoder, adapter.layout_id,
                            rx_grid_shape=baseline.rx_grid_shape)
