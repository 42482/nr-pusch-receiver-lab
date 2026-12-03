"""One evaluation path for B0 and later receivers using the same observations."""

import csv
from dataclasses import asdict
import hashlib
import torch
from sionna.phy.nr import PUSCHConfig, PUSCHTransmitter, PUSCHReceiver
from sionna.phy.channel import AWGN
from sionna.phy.ofdm import OFDMModulator, OFDMDemodulator

from .artifacts import plot_awgn, write_json
from .metrics import ErrorCounts, ue_labels
from ..channels import esn0_to_no
from ..config.schema import LEGACY_CHANNELS, require_legacy_layout
from ..data.schema import ObservationBatch, ReceiverResult
from ..e2e_model import E2EModel
from ..runtime import seed_all


def hello_world(config, device):
    require_legacy_layout(config.system.layout_version, "Sionna Hello World", "Uses the default 1T1R link.")
    seed_all(config.runtime.seed, device, config.runtime.cpu_threads)
    pc = PUSCHConfig()
    tx = PUSCHTransmitter(pc, device=device)
    rx = PUSCHReceiver(tx, return_tb_crc_status=True, device=device)
    x, bits = tx(16)
    y = AWGN(device=device)(x, .1)
    decoded, crc = rx(y, .1)
    counts = ErrorCounts()
    counts.update(bits, ReceiverResult(decoded, crc), y - x, track_ues=False)
    return {"scenario": "hello", "noise_variance": .1, "mcs_index": int(pc.tb.mcs_index),
            "tx_shape": list(x.shape), "tb_shape": list(bits.shape), **counts.to_dict()}


def compare_default(model, batch, result):
    no = batch.observation.no
    if model.components.adapter.layout_version == 2 and no.ndim:
        no = no.reshape(len(batch.observation.y), 1, 1)
    decoded, crc = model.components.default_receiver(batch.observation.y, no)
    torch.testing.assert_close(decoded, result.tb_hat, rtol=0, atol=0)
    torch.testing.assert_close(crc, result.tb_crc, rtol=0, atol=0)
    return True


def ofdm_loopback(model, batch):
    adapter = model.components.adapter
    rg = adapter.resource_grid
    mod = OFDMModulator(rg.cyclic_prefix_length, precision="single", device=model.device)
    demod = OFDMDemodulator(rg.fft_size, l_min=0, cyclic_prefix_length=rg.cyclic_prefix_length,
                            precision="single", device=model.device)
    iq = mod(batch.tx_grid)
    grid = demod(iq)
    torch.testing.assert_close(grid, batch.tx_grid, rtol=1e-5, atol=1e-6)
    multi_user = adapter.layout_version == 2
    if multi_user:
        adapter.validate_mapping(batch.labels.mapper_bits, grid)
    y = model.channel.apply_ofdm(grid, batch.h_true) if multi_user else grid
    observation = ObservationBatch(batch.observation.frame_ids, y, batch.observation.no,
                                   batch.observation.layout_id)
    decoded = model.receiver(observation)
    if adapter.num_rx_ant >= adapter.num_tx:
        torch.testing.assert_close(decoded.tb_hat, batch.labels.tb_bits, rtol=0, atol=0)
        if not bool(decoded.tb_crc.all()):
            raise AssertionError("OFDM loopback CRC failure")
    difference = (grid - batch.tx_grid).abs()
    checks = {"passed": True, "iq_shape": list(iq.shape), "max_grid_difference": float(difference.max())}
    if multi_user:
        counts = ErrorCounts()
        counts.update(batch.labels.tb_bits, decoded)
        labels = ue_labels([asdict(ue) for ue in adapter.ue_table])[1:]
        checks["per_ue"] = [label | counter.to_dict(include_frames=True)
                            | {"max_grid_difference": float(difference[:, ue].max())}
                            for ue, (label, counter) in enumerate(zip(labels, counts.per_ue, strict=True))]
    return checks


def check_reproducibility(config, device):
    """Regenerate the same noisy inputs, then compare the decoded results."""
    def once():
        seed_all(config.runtime.seed, device, config.runtime.cpu_threads)
        model = E2EModel(config, device, config.runtime.seed)
        batch = model.generate(3, config.link_check.channel, 2.)
        result = model.receiver(batch.observation)
        return (batch.labels.tb_bits, batch.observation.y, result.tb_hat, result.tb_crc)
    first, second = once(), once()
    for x, y in zip(first, second):
        torch.testing.assert_close(x, y, rtol=0, atol=0)
    return True


def check_cpu_gpu(config, device, batch, gpu_result):
    if not device.startswith("cuda"):
        return {"status": "pending", "reason": "This run explicitly selected CPU"}
    seed_all(config.runtime.seed, "cpu", config.runtime.cpu_threads)
    cpu_model = E2EModel(config, "cpu", config.runtime.seed)
    observation = ObservationBatch(batch.observation.frame_ids, batch.observation.y.cpu(),
                                   batch.observation.no.cpu(), batch.observation.layout_id)
    cpu_result = cpu_model.receiver(observation)
    torch.testing.assert_close(cpu_result.tb_hat, gpu_result.tb_hat.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(cpu_result.tb_crc, gpu_result.tb_crc.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(cpu_result.h_hat, gpu_result.h_hat.cpu(), rtol=1e-5, atol=1e-6)
    seed_all(config.runtime.seed, device, config.runtime.cpu_threads)
    return {"status": "passed", "same_observations": True}


def _save_rows(run, rows):
    write_json(run.path / "metrics.json", rows)
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with (run.path / "metrics.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def _mu_sweeps(config, device, run, channels, ue_table, rows):
    settings = config.link_check
    for channel in channels:
        profile = "tdl-b" if channel == "double-tdl" and len(ue_table) == 1 else channel
        for index, snr in enumerate(settings.snr_db):
            seed = config.runtime.seed + 1000 + index
            seed_all(seed, device, config.runtime.cpu_threads)
            model = E2EModel(config, device, seed)
            counts, digest = ErrorCounts(), hashlib.sha256()
            while counts.frames < settings.max_tbs:
                size = min(settings.batch_size, settings.max_tbs - counts.frames)
                batch = model.generate(size, channel, snr)
                result = model.receiver(batch.observation)
                if not counts.frames:
                    compare_default(model, batch, result)
                counts.update(batch.labels.tb_bits, result, batch.noise)
                digest.update(batch.labels.tb_bits.cpu().numpy().tobytes())
                digest.update(batch.observation.y.cpu().numpy().tobytes())
                if counts.frames >= settings.min_tbs and counts.reached(settings.target_block_errors):
                    break
            no = esn0_to_no(snr)
            counts.validate_noise(no)
            common = {"scenario": profile, "snr_db": snr, "snr_definition": "data-symbol Es/N0",
                      "noise_variance": no, "receiver_noise_variance": no, "seed": seed,
                      "batch_size": settings.batch_size, "input_sha256": digest.hexdigest(),
                      "default_receiver_match": True, "noise_power_check": True}
            rows.extend(common | row for row in counts.rows(ue_table))
            _save_rows(run, rows)
            run.log(f"{profile.upper()} Es/N0={snr:g} dB, overall BLER={counts.block_errors / counts.total_blocks:.6g}")


def evaluate(config, device, run, scenario="all"):
    multi_user = config.system.layout_version == 2
    rows, checks = [], {}
    if scenario == "hello" or (scenario == "all" and not multi_user):
        result = hello_world(config, device)
        write_json(run.path / "hello_world.json", result)
        checks["hello_world"] = True
        run.log(f"Hello World: BER={result['ber']:.6g}, CRC failures={result['crc_failures']}")
    seed_all(config.runtime.seed, device, config.runtime.cpu_threads)
    model = E2EModel(config, device, config.runtime.seed)
    resolved = model.components.adapter.metadata()
    ue_table = resolved.get("ue_table")
    write_json(run.path / "resolved_config.json", {"requested": config.to_dict(), "generated": resolved})
    run.log(f"Resolved TB={resolved['tb_size']}, coded bits={resolved['num_coded_bits']}, "
            f"data RE={resolved['num_data_re']}, device={device}")
    if scenario == "hello":
        return {"checks": checks, "rows": rows}
    if scenario in ("all", "passthrough", "ofdm-loopback"):
        counts = ErrorCounts()
        first = True
        while counts.frames < config.link_check.passthrough_tbs:
            size = min(config.link_check.batch_size,
                       config.link_check.passthrough_tbs - counts.frames)
            batch = model.generate(size, "passthrough")
            result = model.receiver(batch.observation)
            counts.update(batch.labels.tb_bits, result, batch.noise, track_ues=multi_user)
            if first:
                checks["passthrough_default_receiver"] = compare_default(model, batch, result)
                checks["mapper_alignment"] = model.components.adapter.validate_mapping(
                    batch.labels.mapper_bits, batch.tx_grid)
                checks["ofdm_loopback"] = ofdm_loopback(model, batch)
                checks["cpu_gpu_consistency"] = check_cpu_gpu(config, device, batch, result)
                first = False
        expect_clean = config.system.num_rx_ant >= config.system.num_tx
        if expect_clean and (counts.bit_errors or counts.block_errors or counts.crc_failures):
            raise AssertionError(f"Noiseless passthrough failed: {counts.to_dict()}")
        common = {"scenario": "passthrough", "snr_db": None, "noise_variance": 0.,
                  "receiver_noise_variance": config.link_check.receiver_noise_floor, "seed": config.runtime.seed}
        if multi_user:
            rows.extend(common | row for row in counts.rows(ue_table))
        else:
            rows.append(common | counts.to_dict())
        checks["passthrough"] = True
        _save_rows(run, rows)
        if expect_clean:
            run.log(f"Passthrough: {counts.total_blocks} TB, zero errors and all CRCs passed")
        else:
            run.log(f"Passthrough: {counts.block_errors}/{counts.total_blocks} TB errors in the rank-deficient link")
    system = config.system
    modulation = "QPSK" if model.components.adapter.qm == 2 else f"{2 ** model.components.adapter.qm}QAM"
    plot_title = (f"B0: {system.n_size_bwp} PRB / {modulation} / "
                  f"MCS table {system.mcs_table}, index {system.mcs_index}")
    if multi_user and scenario in ("all", "awgn"):
        channel = config.link_check.channel
        channels = (*LEGACY_CHANNELS, "double-tdl") if scenario == "all" else (channel,)
        if channel not in channels:
            channels += (channel,)
        _mu_sweeps(config, device, run, channels, ue_table, rows)
        if system.mcs_index != 9:
            points = [row for row in rows if row["scenario"] == channel and row["ue"] is None]
            plot_awgn(points, run.path / "ber_bler.png", plot_title)
    elif scenario in ("all", "awgn"):
        for index, snr in enumerate(config.link_check.snr_db):
            seed = config.runtime.seed + 1000 + index
            seed_all(seed, device, config.runtime.cpu_threads)
            model = E2EModel(config, device, seed)
            counts = ErrorCounts()
            digest = hashlib.sha256()
            checked_default = False
            while counts.total_blocks < config.link_check.max_tbs:
                size = min(config.link_check.batch_size,
                           config.link_check.max_tbs - counts.total_blocks)
                batch = model.generate(size, config.link_check.channel, snr)
                result = model.receiver(batch.observation)
                if not checked_default:
                    compare_default(model, batch, result)
                    checked_default = True
                counts.update(batch.labels.tb_bits, result, batch.noise, track_ues=False)
                digest.update(batch.labels.tb_bits.cpu().numpy().tobytes())
                digest.update(batch.observation.y.cpu().numpy().tobytes())
                if (counts.total_blocks >= config.link_check.min_tbs
                        and counts.block_errors >= config.link_check.target_block_errors):
                    break
            no = esn0_to_no(snr)
            counts.validate_noise(no)
            rows.append({"scenario": config.link_check.channel, "snr_db": snr, "snr_definition": "data-symbol Es/N0",
                         "noise_variance": no, "receiver_noise_variance": no, "seed": seed,
                         "batch_size": config.link_check.batch_size, "input_sha256": digest.hexdigest(),
                         "default_receiver_match": True, "noise_power_check": True, **counts.to_dict()})
            _save_rows(run, rows)
            run.log(f"{config.link_check.channel.upper()} Es/N0={snr:g} dB: BER={rows[-1]['ber']:.6g}, "
                    f"BLER={rows[-1]['bler']:.6g}, TB={counts.total_blocks}, CRC fail={counts.crc_failures}")
        points = [r for r in rows if r["scenario"] == config.link_check.channel]
        checks["awgn_trend"] = (len(points) >= 2 and points[0]["bit_errors"] > 0
                                 and points[-1]["ber"] < points[0]["ber"]
                                 and points[-1]["bler"] < points[0]["bler"])
        plot_awgn(rows, run.path / "ber_bler.png", plot_title)
        if not checks["awgn_trend"]:
            raise AssertionError("AWGN sweep does not demonstrate an error-rate decrease")
    checks["seed_reproducibility"] = check_reproducibility(config, device)
    write_json(run.path / "checks.json", checks)
    return {"checks": checks, "rows": rows}
