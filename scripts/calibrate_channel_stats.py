#!/usr/bin/env python3
"""Estimate CPU TDL-A covariances for the B-stage PUSCH layouts."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import torch

from fm_receiver.builders import build_pusch
from fm_receiver.channel_stats import covariance_checks, verify_covariance_reference
from fm_receiver.channels import MU_TDL_NORMALIZATION
from fm_receiver.config import load_link_config
from fm_receiver.data import shards
from fm_receiver.e2e_model import E2EModel
from fm_receiver.runtime import seed_all

ROOT = Path(__file__).resolve().parents[1]
BATCHES, BATCH_SIZE = 64, 64
SEED_BASE, SNR_DB = 880_000_000, 10.


@torch.inference_mode()
def calibrate(topology, output, mcs=9):
    config, _ = load_link_config(ROOT / f"configs/system/pusch_4prb_mcs{mcs}_{topology}.toml")
    seed_all(SEED_BASE, "cpu", config.runtime.cpu_threads)
    model = E2EModel(config, "cpu", SEED_BASE)
    adapter = model.components.adapter
    grid = adapter.resource_grid
    symbols, carriers = grid.num_ofdm_symbols, grid.fft_size
    rf = torch.zeros((carriers, carriers), dtype=torch.complex128)
    rt = torch.zeros((symbols, symbols), dtype=torch.complex128)
    samples = 0
    for index in range(BATCHES):
        batch = model.generate(BATCH_SIZE, "tdl-a", SNR_DB, data_seed=SEED_BASE + index)
        h = batch.h_true.reshape(-1, symbols, carriers).to(torch.complex128)
        rf += torch.einsum("ntf,ntg->fg", h, h.conj()) / symbols
        rt += torch.einsum("ntf,nsf->ts", h, h.conj()) / carriers
        samples += len(h)
    rf = (rf / samples).to(torch.complex64).numpy()
    rt = (rt / samples).to(torch.complex64).numpy()
    checks = covariance_checks(rf, rt)
    tag = "" if mcs == 9 else f"mcs{mcs}_"
    path = output / f"tdl_a_100ns_3mps_{tag}{topology}.npz"
    metadata = {"schema_version": 1, "topology": topology, "layout_id": adapter.layout_id,
                "channel": {"profile": "A", **asdict(config.tdl)},
                "normalization": MU_TDL_NORMALIZATION, "device": "cpu", "snr_db": SNR_DB,
                "seed_base": SEED_BASE, "data_seed_rule": "seed_base + batch index",
                "first_frame_id": 0, "batches": BATCHES, "batch_size": BATCH_SIZE,
                "frames": BATCHES * BATCH_SIZE, "link_samples": samples,
                "checks": checks}
    if mcs != 9:
        old_config, _ = load_link_config(ROOT / f"configs/system/pusch_4prb_mcs9_{topology}.toml")
        old_adapter = build_pusch(old_config, "cpu").adapter
        for current, previous in ((adapter.type_grid, old_adapter.type_grid),
                                  (adapter.data_re_indices, old_adapter.data_re_indices),
                                  (grid.pilot_pattern.pilots, old_adapter.resource_grid.pilot_pattern.pilots)):
            torch.testing.assert_close(current, previous, rtol=0, atol=0)
        baseline = ROOT / f"configs/channel_stats/tdl_a_100ns_3mps_{topology}.npz"
        verify_covariance_reference(baseline, old_adapter.layout_id, metadata, rf, rt)
        metadata.update(mcs_table=1, mcs_index=mcs, reference_layout_id=old_adapter.layout_id,
                        reference_sha256=shards.sha256(baseline))
    shards.save_npz(path, R_f=rf, R_t=rt)
    checks = metadata.pop("checks")
    metadata.update(sha256=shards.sha256(path), checks=checks)
    shards.write_json(path.with_suffix(".json"), metadata)
    print(json.dumps(metadata, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "configs/channel_stats")
    parser.add_argument("--mcs", type=int, choices=(9, 16, 22), action="append")
    args = parser.parse_args()
    for mcs in args.mcs or (9,):
        for topology in ("u1r4", "u2r4"):
            calibrate(topology, args.output, mcs)


if __name__ == "__main__":
    main()
