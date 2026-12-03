#!/usr/bin/env python3
"""Probe the pinned NRX multi-UE layout, demapper and CPU inference signature."""

import argparse
from dataclasses import replace
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

UNAVAILABLE = 77


def _tf_probe(directory, upstream_path):
    import numpy as np
    from fm_receiver.config.pusch import validate_v2_codec
    from fm_receiver.data.shards import load_npz, read_json, save_npz, verify_file
    from fm_receiver.nrx.native import configure

    tf = configure(ROOT, 42, "cpu")
    from sionna.mimo import StreamManagement
    from sionna.nr import PUSCHConfig, PUSCHLSChannelEstimator, PUSCHTransmitter

    lock = read_json(ROOT / "environments/nrx/upstream.json")
    for name, digest in lock["files"].items():
        verify_file(upstream_path, name, digest)
    spec = importlib.util.spec_from_file_location("nrx_upstream_core", upstream_path / "utils/neural_rx.py")
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    metadata = read_json(directory / "config.json")
    fixture = load_npz(directory / "main.npz")
    s, d = metadata["system"], metadata["dmrs"]
    users, antennas = s["num_tx"], s["num_rx_ant"]
    pcs = []
    for ue in metadata["ue_table"]:
        pc = PUSCHConfig()
        pc.carrier.n_size_grid = pc.n_size_bwp = s["n_size_bwp"]
        pc.carrier.subcarrier_spacing = s["subcarrier_spacing_khz"]
        for name in ("cyclic_prefix", "n_cell_id", "slot_number", "frame_number"):
            setattr(pc.carrier, name, s[name])
        pc.n_start_bwp = 0
        pc.num_antenna_ports, pc.num_layers = s["num_tx_ant"], s["num_layers"]
        pc.precoding = s["precoding"]
        pc.symbol_allocation = [0, s["num_ofdm_symbols"]]
        pc.mapping_type = d["mapping_type"]
        pc.n_rnti = ue["n_rnti"]
        pc.tb.mcs_table, pc.tb.mcs_index, pc.tb.n_id = s["mcs_table"], s["mcs_index"], ue["tb_n_id"]
        for name in ("config_type", "type_a_position", "length", "additional_position",
                     "num_cdm_groups_without_data"):
            setattr(pc.dmrs, name, d[name])
        pc.dmrs.dmrs_port_set, pc.dmrs.n_id, pc.dmrs.n_scid = [ue["port"]], ue["dmrs_n_id"], ue["n_scid"]
        pc.check_config()
        pcs.append(pc)
    tx = PUSCHTransmitter(pcs, return_bits=False, output_domain="freq")
    for pc in pcs:
        codec = validate_v2_codec(pc, tx._tb_encoder, s["mcs_index"])
        np.testing.assert_equal(codec, metadata["codec"])
    np.testing.assert_array_equal(tx._tb_encoder(tf.constant(fixture["tb_bits"])).numpy(), fixture["mapper_bits"])
    coded_bits = int(tx._tb_encoder.n)
    rg = tx.resource_grid
    type_grid = rg.build_type_grid().numpy()
    coordinates = np.stack([np.argwhere(grid[0] == 0) for grid in type_grid])
    for name, value, dtype in (("type_grid", type_grid, "<i4"),
                                ("pilots", rg.pilot_pattern.pilots.numpy(), "<c8"),
                                ("data_re_indices", coordinates, "<i8")):
        actual = np.asarray(value, dtype=dtype)
        expected = np.asarray(fixture[name], dtype=dtype)
        np.testing.assert_equal(actual.shape, expected.shape)
        np.testing.assert_equal(actual.tobytes(), expected.tobytes(), err_msg=name)

    params = SimpleNamespace(mcs_index=[s["mcs_index"]], transmitters=[tx], pusch_configs=[pcs],
                             mask_pilots=False, num_rx_antennas=antennas,
                             sm=StreamManagement(np.ones((1, users), dtype=int), 1))
    kwargs = dict(max_num_tx=users, num_it=1, d_s=8, num_units_init=[8], num_units_agg=[[8]],
                  num_units_state=[[8]], num_units_readout=[8], nrx_dtype=tf.float32)
    inference = upstream.CGNNOFDM(params, training=False, **kwargs)
    estimator = PUSCHLSChannelEstimator(rg, d["length"], d["additional_position"],
                                        d["num_cdm_groups_without_data"], interpolation_type="nn")
    batch, _, _, symbols, fft_size = fixture["y"].shape

    def inputs(y):
        ls, _ = estimator([y, tf.constant(.1, tf.float32)])
        ls = tf.transpose(ls[:, 0, :, :, 0], [0, 2, 4, 3, 1])
        ls = tf.concat([tf.math.real(ls), tf.math.imag(ls)], axis=-1)
        ls = tf.ensure_shape(ls, [None, users, fft_size, symbols, 2 * antennas])
        active = tf.ones([tf.shape(y)[0], users], tf.float32)
        return y, ls, active

    @tf.function(input_signature=[tf.TensorSpec([None, 1, antennas, symbols, fft_size], tf.complex64)])
    def predict(y):
        llr, _ = inference(inputs(y), [0])
        return llr

    y = tf.constant(fixture["y"])
    llr = tf.ensure_shape(predict(y), [batch, users, coded_bits])
    tf.debugging.assert_all_finite(llr, "NRX inference logits")

    class GridLogits(tf.keras.layers.Layer):
        # Supply known grid logits to exercise the original CGNNOFDM output path.
        def call(self, args):
            return [[tf.transpose(self.grid, [0, 1, 3, 2, 4])]], [args[2]]

    marked = upstream.CGNNOFDM(params, training=False, **kwargs)
    marked._cgnn = GridLogits()
    probe = {}
    for name in ("marker", "oracle_grid"):
        marked._cgnn.grid = tf.constant(fixture[name])
        gathered, _ = marked(inputs(y), [0])
        probe[name] = tf.ensure_shape(gathered, [batch, users, coded_bits]).numpy()
    save_npz(directory / "marker.npz", marker=probe["marker"])
    for name, values in (("prediction", llr.numpy()), ("oracle", probe["oracle_grid"])):
        save_npz(directory / f"{name}.npz", frame_ids=fixture["frame_ids"],
                 layout_id=fixture["layout_id"], llr=values)


def _main_probe(directory, nrx_python, upstream_path, users, mcs=9):
    import numpy as np
    import torch
    from fm_receiver.config import LinkConfig
    from fm_receiver.data.shards import load_npz, predictions, save_npz, write_json
    from fm_receiver.e2e_model import E2EModel
    from fm_receiver.receivers.nrx import NrxReplayReceiver

    config = LinkConfig()
    config = replace(config, system=replace(config.system, layout_version=2, num_tx=users,
                                            num_rx_ant=4, n_rntis=(1, 2)[:users], mcs_index=mcs),
                     dmrs=replace(config.dmrs, ports=(0, 2)[:users]))
    torch.set_num_threads(config.runtime.cpu_threads)
    with torch.inference_mode():
        model = E2EModel(config, "cpu", 42)
        batch = model.generate(2, "passthrough")
        adapter = model.components.adapter
        layout = adapter.metadata()
        frame_ids = batch.observation.frame_ids.numpy()
        indices = adapter.data_re_indices.numpy()
        qm = adapter.qm
        marker = np.arange(2 * users * 14 * 48 * qm, dtype=np.float32).reshape(2, users, 14, 48, qm)
        oracle_grid = np.zeros_like(marker)
        oracle_llr = (40 * batch.labels.mapper_bits - 20).numpy()
        expected = []
        for ue, (symbols, subcarriers) in enumerate(indices.transpose(0, 2, 1)):
            expected.append(marker[:, ue][:, symbols, subcarriers].reshape(2, -1))
            oracle_grid[:, ue][:, symbols, subcarriers] = oracle_llr[:, ue].reshape(2, -1, qm)
        write_json(directory / "config.json", {**config.to_dict(), "ue_table": layout["ue_table"],
                                               "codec": adapter.codec_identity})
        save_npz(directory / "main.npz", type_grid=adapter.type_grid.numpy(), frame_ids=frame_ids,
                 layout_id=np.asarray(adapter.layout_id),
                 pilots=adapter.resource_grid.pilot_pattern.pilots.cpu().numpy(),
                 data_re_indices=indices, y=batch.observation.y.numpy(), marker=marker, oracle_grid=oracle_grid,
                 tb_bits=batch.labels.tb_bits.numpy(), mapper_bits=batch.labels.mapper_bits.numpy())
        subprocess.run([str(nrx_python), "-I", str(Path(__file__).resolve()), "--worker", str(directory),
                        "--upstream", str(upstream_path)], check=True)
        output = load_npz(directory / "marker.npz")
        np.testing.assert_array_equal(output["marker"], np.stack(expected, axis=1))
        for name in ("prediction", "oracle"):
            saved = predictions(directory / f"{name}.npz", frame_ids, layout, adapter.layout_id)
            if name == "oracle":
                np.testing.assert_array_equal(saved["llr"], oracle_llr)
            # Use the same replay receiver as paired evaluation.
            replay = NrxReplayReceiver(model.components, frame_ids, batch.observation.y.numpy(), saved["llr"],
                                       adapter.layout_id, layout=json.loads(json.dumps(layout)),
                                       no=batch.observation.no.reshape(-1).expand(len(frame_ids)).numpy())
            obs = replace(batch.observation, no=batch.observation.no.reshape(-1).expand(len(frame_ids)))
            result = replay(obs)
            decoded, crc = result.tb_hat, result.tb_crc
            np.testing.assert_equal(tuple(decoded.shape), tuple(batch.labels.tb_bits.shape))
            np.testing.assert_equal(tuple(crc.shape), (2, users))
        torch.testing.assert_close(decoded, batch.labels.tb_bits, rtol=0, atol=0)
        torch.testing.assert_close(crc, torch.ones_like(crc), rtol=0, atol=0)
        if mcs == 9:
            print(f"NRX ({users}, 4): grid/pilots/RE bytes, marker [2,{users},1248], TF inference and BP20 replay passed",
                  flush=True)
        else:
            print(f"NRX MCS {mcs} ({users}, 4): codec/grid/pilots/RE and Mapper bytes, marker "
                  f"[2,{users},{adapter.encoder.n}], TF inference, BP20 TB/CRC errors 0/0", flush=True)


def main():
    from fm_receiver.data.shards import read_json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nrx-python", type=Path, default=ROOT / ".conda/nrx-reference/bin/python")
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--mcs", type=int, choices=(9, 16, 22), action="append")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    lock = read_json(ROOT / "environments/nrx/upstream.json")
    upstream = (args.upstream or ROOT / ".cache/nrx/upstream" / lock["commit"]).resolve()
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    if args.worker:
        _tf_probe(args.worker, upstream)
        return 0
    if not os.access(args.nrx_python, os.X_OK) or not all((upstream / name).is_file() for name in lock["files"]):
        print(f"NRX probe requires {args.nrx_python} and the pinned source at {upstream}", file=sys.stderr)
        return UNAVAILABLE
    # Keep the Conda executable path, including its symlink, for prefix resolution.
    nrx_python = args.nrx_python.absolute()
    with TemporaryDirectory(prefix="nrx-mu-probe-") as temporary:
        for mcs in args.mcs or (9,):
            for users in (1, 2):
                _main_probe(Path(temporary), nrx_python, upstream, users, mcs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
