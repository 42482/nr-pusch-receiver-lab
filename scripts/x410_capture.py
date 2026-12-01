#!/usr/bin/env python3
"""X410 cabled loopback, project side: build a waveform bundle, simulate a capture, decode captures.

    generate  bundle = tx_burst.npy + labels + waveform.json + the two radio-host files;
              more frames than --frames-per-burst give a dataset: dataset.json + labels + part_*/ bundles
    selftest  impaired software loopback written exactly like a UHD capture (no hardware)
    decode    sync + demod + B0 (and optional neural checkpoints) -> BLER/BER report

The radio host only runs x410_uhd.py from the bundle; see docs/X410_CAPTURE.md.
"""

import argparse
import csv
import datetime
import hashlib
import json
from dataclasses import replace
from pathlib import Path
import shutil

import numpy as np
import torch

from fm_receiver.runtime import prepare_cache, seed_all

ROOT = Path(__file__).resolve().parents[1]


def _file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


BUNDLE_SEED, DATASET_SEED = 41000, 42000  # distinct defaults: a dataset never repeats a default bundle's payloads


def _copy_radio_files(out):
    hardware = ROOT / "src/fm_receiver/hardware"
    for name in ("x410_dsp.py", "x410_uhd.py"):
        shutil.copy2(hardware / name, out / name)


def _payload(model, frames):
    with torch.inference_mode():
        batch = model.generate(frames, "passthrough")
    grid = batch.tx_grid[:, 0, 0].cpu().numpy().astype(np.complex64)
    tb_bits = batch.labels.tb_bits.reshape(frames, -1).cpu().numpy().astype(np.uint8)
    mapper_bits = batch.labels.mapper_bits.reshape(frames, -1).cpu().numpy().astype(np.uint8)
    return grid, tb_bits, mapper_bits


def _write_bundle(out, args, layout, adapter, seed, grid, tb_bits, mapper_bits, frame_ids, extra=None):
    """One TX burst: waveform, preambles, labels and metadata in an existing empty directory."""
    from fm_receiver.hardware import x410_dsp as dsp
    frames = len(grid)
    preamble_freq, preamble_time = dsp.make_preamble(layout, args.preamble_seed)
    marker_freq, marker_time = dsp.make_preamble(layout, args.preamble_seed + dsp.MARKER_SEED_OFFSET)
    burst, info = dsp.build_burst(grid, layout, preamble_time, marker_time, args.rms_dbfs)
    # The ideal burst must demodulate back to the transmitted grid exactly.
    starts = info["guard_samples"] + np.arange(frames) * layout.frame_samples
    back = dsp.demodulate(burst / info["scale"], starts, layout)
    if not np.allclose(back, grid, atol=1e-4):
        raise RuntimeError("Ideal burst does not round-trip to the transmit grid")
    np.save(out / "tx_burst.npy", burst)
    np.save(out / "preamble.npy", preamble_freq)
    np.save(out / "marker.npy", marker_freq)
    np.savez_compressed(out / "labels.npz", frame_ids=frame_ids, tb_bits=tb_bits, mapper_bits=mapper_bits, tx_grid=grid)
    meta = {"schema": dsp.SCHEMA, "kind": "x410_waveform_bundle",
            "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "layout": layout.to_json(), "preamble_seed": args.preamble_seed, "num_frames": frames,
            "burst": dict(info, samples=int(len(burst)), duration_s=len(burst) / layout.sample_rate_hz,
                          sha256=dsp.sha256_array(burst)),
            "layout_id": adapter.layout_id, "tb_size": int(adapter.encoder.k),
            "mapper_bits": int(mapper_bits.shape[1]), "payload_seed": seed,
            "system_config": {"file": "system.toml", "source": str(args.system), "sha256": _file_sha(args.system)}}
    meta.update(extra or {})
    shutil.copy2(args.system, out / "system.toml")
    meta["files"] = {name: _file_sha(out / name) for name in ("tx_burst.npy", "preamble.npy", "marker.npy", "labels.npz")}
    dsp.save_json(out / "waveform.json", meta)
    _copy_radio_files(out)
    return meta


def cmd_generate(args):
    from fm_receiver.config import load_link_config
    from fm_receiver.e2e_model import E2EModel
    from fm_receiver.hardware import x410_dsp as dsp
    from fm_receiver.paths import data_path
    per_burst = args.frames_per_burst
    if args.frames < 1 or (per_burst is not None and per_burst < 2):
        raise SystemExit("--frames must be >= 1 and --frames-per-burst >= 2")
    split = per_burst is not None and args.frames > per_burst
    if split and args.frames % per_burst:
        raise SystemExit(f"--frames {args.frames} must be a multiple of --frames-per-burst {per_burst}")
    if per_burst is None and args.frames > 2000:
        print(f"Note: one {args.frames}-frame burst; a single underflow invalidates all of it. "
              "Use --frames-per-burst 1000 to build a dataset of short bursts.", flush=True)
    seed = args.seed if args.seed is not None else (DATASET_SEED if split else BUNDLE_SEED)
    out = data_path(args.output)
    config, files = load_link_config(args.system)
    if len(files) != 1:
        raise RuntimeError("The system TOML must be standalone so the bundle can carry it")
    out.mkdir(parents=True, exist_ok=False)
    config = replace(config, runtime=replace(config.runtime, device="cpu", seed=seed))
    seed_all(seed, "cpu", config.runtime.cpu_threads)
    model = E2EModel(config, "cpu", seed)
    layout = dsp.Layout(fft_size=args.fft_size, offset_bins=args.offset_bins).validate()
    adapter = model.components.adapter
    s = config.system
    if (adapter.resource_grid.fft_size != layout.num_subcarriers or s.subcarrier_spacing_khz * 1e3 != layout.subcarrier_spacing_hz
            or s.num_ofdm_symbols != layout.num_symbols or s.cyclic_prefix != "normal"):
        raise RuntimeError("System numerology differs from the X410 layout (48 SC, 15 kHz, 14 symbols, normal CP)")
    if not split:
        grid, tb_bits, mapper_bits = _payload(model, args.frames)
        meta = _write_bundle(out, args, layout, adapter, seed, grid, tb_bits, mapper_bits, np.arange(args.frames))
        print(f"Bundle: {out}\n  {args.frames} frames, {layout.sample_rate_hz/1e6:g} MS/s, FFT {layout.fft_size}, "
              f"grid offset {layout.offset_bins * layout.subcarrier_spacing_hz/1e3:g} kHz, "
              f"{meta['burst']['duration_s']*1e3:.1f} ms burst, peak {meta['burst']['peak_fs']:.3f} FS")
        return 0
    # Dataset: one payload stream from one seed, cut into equal bursts that are captured one at a time.
    # Frame ids are global (0..frames-1); each part is an ordinary bundle the radio tool already understands.
    num_parts = args.frames // per_burst
    width = max(3, len(str(num_parts - 1)))
    parts, all_tb, all_mapper = [], [], []
    for index in range(num_parts):
        first = index * per_burst
        name = f"part_{index:0{width}d}"
        grid, tb_bits, mapper_bits = _payload(model, per_burst)
        (out / name).mkdir()
        meta = _write_bundle(out / name, args, layout, adapter, seed, grid, tb_bits, mapper_bits,
                             first + np.arange(per_burst),
                             {"dataset_part": {"index": index, "num_parts": num_parts, "first_frame": first}})
        parts.append({"dir": name, "first_frame": first, "num_frames": per_burst,
                      "burst_sha256": meta["burst"]["sha256"], "waveform_sha256": _file_sha(out / name / "waveform.json")})
        all_tb.append(tb_bits)
        all_mapper.append(mapper_bits)
        print(f"  {name}: frames {first}..{first + per_burst - 1}", flush=True)
    tb_all = np.concatenate(all_tb)
    packed = np.ascontiguousarray(np.packbits(tb_all, axis=1))
    distinct = len(np.unique(packed.view(np.dtype((np.void, packed.shape[1])))))
    if distinct != len(tb_all):
        raise RuntimeError(f"Only {distinct} of {len(tb_all)} transport blocks are distinct")
    np.savez_compressed(out / "labels.npz", frame_ids=np.arange(args.frames),
                        part=np.repeat(np.arange(num_parts), per_burst).astype(np.int32),
                        tb_bits=tb_all, mapper_bits=np.concatenate(all_mapper))
    shutil.copy2(args.system, out / "system.toml")
    _copy_radio_files(out)
    manifest = {"schema": dsp.SCHEMA, "kind": "x410_waveform_dataset",
                "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                "num_frames": args.frames, "frames_per_burst": per_burst, "num_parts": num_parts,
                "payload_seed": seed, "preamble_seed": args.preamble_seed, "rms_dbfs": args.rms_dbfs,
                "layout": layout.to_json(), "layout_id": adapter.layout_id, "tb_size": int(adapter.encoder.k),
                "mapper_bits": int(all_mapper[0].shape[1]), "distinct_tb": distinct,
                "system_config": {"file": "system.toml", "source": str(args.system), "sha256": _file_sha(args.system)},
                "files": {"labels.npz": _file_sha(out / "labels.npz"), "system.toml": _file_sha(out / "system.toml")},
                "parts": parts}
    dsp.save_json(out / "dataset.json", manifest)
    seconds = num_parts * meta["burst"]["duration_s"]
    print(f"Dataset: {out}\n  {args.frames} frames ({distinct} distinct TBs of {manifest['tb_size']} bits) in "
          f"{num_parts} bursts of {per_burst}, {seconds:.1f} s of transmission in total, payload seed {seed}")
    return 0


def _fractional_delay(x, delay):
    n = len(x)
    size = 1 << (n - 1).bit_length()
    f = np.fft.fftfreq(size)
    return np.fft.ifft(np.fft.fft(x, size) * np.exp(-2j * np.pi * f * delay))[:n]


def _is_dataset(path):
    return (Path(path) / "dataset.json").exists()


def cmd_selftest(args):
    """Software stand-in for the radio: same files as a UHD capture, known impairments."""
    from fm_receiver.hardware.x410_uhd import load_dataset
    from fm_receiver.paths import data_path
    out = data_path(args.output)
    if not _is_dataset(args.bundle):
        return _selftest_one(Path(args.bundle), out, args, args.seed)
    manifest = load_dataset(args.bundle)["manifest"]
    out.mkdir(parents=True, exist_ok=False)
    for index, part in enumerate(manifest["parts"]):
        _selftest_one(Path(args.bundle) / part["dir"], out / part["dir"], args, args.seed + index)
    return 0


def _selftest_one(bundle_dir, out, args, seed):
    from scipy.signal import firwin, lfilter
    from fm_receiver.hardware import x410_dsp as dsp
    from fm_receiver.hardware.x410_uhd import load_bundle, quick_check
    bundle = load_bundle(bundle_dir)
    layout, burst, meta = bundle["layout"], bundle["burst"], bundle["meta"]
    rate = layout.sample_rate_hz
    out.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    lead, tail = int(round(args.lead_s * rate)), int(round(0.02 * rate))
    x = np.concatenate([np.zeros(lead, np.complex64), burst, np.zeros(tail, np.complex64)]).astype(np.complex128)
    x = _fractional_delay(x, args.delay_samples)
    x = lfilter(firwin(63, 0.8), 1.0, x)  # DUC/DDC-like band limit at 80% of Nyquist
    gain = args.gain * np.exp(1j * 1.1)
    n = np.arange(len(x))
    x = gain * x * np.exp(2j * np.pi * args.cfo_hz * n / rate)
    signal_re = abs(gain) ** 2 * meta["burst"]["scale"] ** 2  # per-RE data power (unitary FFT)
    noise_var = signal_re / 10 ** (args.es_n0_db / 10)
    noise = np.sqrt(noise_var / 2) * (rng.standard_normal(len(x)) + 1j * rng.standard_normal(len(x)))
    dc = args.dc_offset * abs(gain) * meta["burst"]["scale"]
    iq = (x + noise + dc).astype(np.complex64)
    np.save(out / "rx_iq.npy", iq)
    timing = {"lead_samples": lead, "total_samples": len(iq), "tx_burst_ack": True, "simulated": True}
    record = {"schema": dsp.SCHEMA, "kind": "simulated_loopback_capture",
              "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "bundle_burst_sha256": meta["burst"]["sha256"], "bundle_layout_id": meta["layout_id"],
              "requested": {"sample_rate_hz": rate, "es_n0_db": args.es_n0_db, "cfo_hz": args.cfo_hz,
                            "delay_samples": args.delay_samples, "gain": args.gain, "dc_offset": args.dc_offset},
              "truth": {"noise_per_re_raw": noise_var, "es_n0_db": args.es_n0_db},
              "timing": timing, "events": [], "rx_iq_sha256": dsp.sha256_array(iq)}
    record["quick_check"] = quick_check(iq, bundle, layout, timing, [])
    if "dataset_part" in meta:
        record["dataset_part"] = meta["dataset_part"]
    dsp.save_json(out / "capture.json", record)
    q = record["quick_check"]
    print(f"Simulated capture: {out}\n  status={q['status']} EsN0 est {q.get('es_n0_db_estimate', float('nan')):.2f} dB "
          f"(true {args.es_n0_db:g}), CFO est {q.get('cfo_hz', float('nan')):.1f} Hz (true {args.cfo_hz:g})")
    return 0


def _capture_dirs(path):
    path = Path(path)
    if (path / "capture.json").exists():
        return [path]
    found = sorted(p.parent for p in path.glob("*/capture.json"))
    if not found:
        raise SystemExit(f"No capture.json under {path}")
    return found


def _parse_receivers(specs):
    receivers = [("b0", "b0", None)]
    for spec in specs:
        name, _, rest = spec.partition("=")
        kind, _, checkpoint = rest.partition(":")
        if not name or kind not in ("b1", "b2", "decoder") or not checkpoint:
            raise SystemExit(f"--receiver must look like NAME=b1:/path/last.pt, got {spec!r}")
        receivers.append((name, kind, checkpoint))
    return receivers


def _evm_snr(y, x, data_mask):
    """Genie diagnostics on data REs: flat (as received) and after per-subcarrier equalization."""
    yd, xd = y[:, data_mask], x[:, data_mask]
    flat = np.mean(np.abs(xd) ** 2) / np.mean(np.abs(yd - xd) ** 2)
    power = np.sum(np.abs(x) ** 2, axis=(0, 1))
    h = np.sum(y * np.conj(x), axis=(0, 1)) / np.maximum(power, 1e-30)  # per subcarrier
    h = np.where(np.abs(h) > 1e-6, h, 1.0)
    eq = (y / h)[:, data_mask]
    per_sc = np.mean(np.abs(xd) ** 2) / np.mean(np.abs(eq - xd) ** 2)
    return float(10 * np.log10(flat)), float(10 * np.log10(per_sc))


def decode_one(capture_dir, bundle, labels, components, receivers, args, out):
    from fm_receiver.data.schema import ObservationBatch
    from fm_receiver.hardware import x410_dsp as dsp
    record = dsp.load_json(capture_dir / "capture.json")
    meta, layout = bundle["meta"], bundle["layout"]
    out.mkdir(parents=True, exist_ok=False)
    report = {"capture": str(capture_dir), "kind": record["kind"], "requested": record.get("requested"),
              "readback": record.get("readback"), "attenuation_db": record.get("attenuation_db"),
              "events": record.get("events", []), "status": "ok", "receivers": {}}
    if record["bundle_burst_sha256"] != meta["burst"]["sha256"]:
        raise SystemExit(f"{capture_dir}: capture was made from a different bundle")
    iq = np.load(capture_dir / "rx_iq.npy")
    if dsp.sha256_array(iq) != record["rx_iq_sha256"]:
        raise SystemExit(f"{capture_dir}: rx_iq.npy does not match capture.json")
    events = record.get("events", [])
    lead = record["timing"]["lead_samples"]
    try:
        grids, noise, starts, metrics, usable, quality = dsp.synchronize(
            iq, bundle["preambles"], layout, meta["num_frames"],
            expected_start=lead + meta["burst"]["guard_samples"], noise_range=(lead // 10, lead - lead // 10),
            events=events, valid_samples=record["timing"].get("rx_valid_samples"))
    except dsp.SyncError as exc:
        report.update(status="sync_failed", error=str(exc))
        dsp.save_json(out / "report.json", report)
        return report, None
    report["sync"] = quality
    tx_events = [e["kind"] for e in events if not e["kind"].startswith("rx_")]
    timing = record["timing"]
    if not timing.get("simulated"):
        if timing.get("tx_sent_samples") != meta["burst"]["samples"]:
            tx_events.append("tx_sent_samples_mismatch")
        if not timing.get("tx_burst_ack"):
            tx_events.append("no_burst_ack")
    if tx_events:
        # TX gap position is unknown: no frame can be tied to its label.
        report.update(status="refused_tx_events", tx_integrity="unknown: " + ", ".join(tx_events))
    else:
        idx = np.flatnonzero(usable)
        x = labels["tx_grid"][idx]
        # Genie check that frame k really carries TB k: y is normalized to |h| ~ 1.
        coherence = np.abs(np.sum(grids[idx] * np.conj(x), axis=(1, 2))) / np.sum(np.abs(x) ** 2, axis=(1, 2))
        report["label_coherence_median"] = float(np.median(coherence))
        if np.median(coherence) <= 0.5:
            report["status"] = "label_misaligned"
            print(f"WARNING {capture_dir.name}: frames do not match their labels; no BLER reported", flush=True)
    valid = report["status"] == "ok"
    if not valid:
        usable = np.zeros_like(usable)
    quality["usable_frames"] = int(usable.sum())
    frame_ids = labels["frame_ids"]
    observations = {"y": grids, "no": np.full(len(grids), noise, np.float32), "frame_ids": frame_ids,
                    "usable": usable}
    np.savez_compressed(out / "observations.npz", **observations, starts=starts, metrics=metrics,
                        layout_id=meta["layout_id"])
    idx = np.flatnonzero(usable)
    if valid:
        report["evm_snr_flat_db"], report["evm_snr_per_subcarrier_db"] = _evm_snr(
            grids[idx], labels["tx_grid"][idx], components.adapter.data_mask.numpy())
    per_frame = {"frame_id": frame_ids, "usable": usable.astype(int), "metric": metrics}
    for name, kind, receiver in receivers:
        crc_ok = np.zeros(len(grids), bool)
        bit_err = np.full(len(grids), -1)
        if valid:
            with torch.inference_mode():
                for i in range(0, len(idx), args.batch):
                    sel = idx[i:i + args.batch]
                    y = torch.as_tensor(grids[sel][:, None, None], device=args.device)
                    obs = ObservationBatch(torch.as_tensor(frame_ids[sel]), y,
                                           torch.full((len(sel),), noise, dtype=torch.float32, device=args.device),
                                           meta["layout_id"])
                    result = receiver(obs)
                    tb = result.tb_hat.reshape(len(sel), -1).round().to(torch.int64).cpu().numpy()
                    crc_ok[sel] = result.tb_crc.reshape(len(sel), -1).all(dim=1).cpu().numpy()
                    bit_err[sel] = (tb != labels["tb_bits"][sel]).sum(axis=1)
        n = len(idx) if valid else 0
        errors = int((bit_err[idx] > 0).sum()) if valid else None
        report["receivers"][name] = {
            "kind": kind, "checkpoint": receiver_checkpoint(kind, args, name), "frames": n,
            "block_errors": errors, "bler": errors / n if n else None,
            "crc_failures": int((~crc_ok[idx]).sum()) if valid else None,
            "ber": float(bit_err[idx].sum() / (n * labels["tb_bits"].shape[1])) if n else None,
            "crc_pass_with_bit_errors": int((crc_ok[idx] & (bit_err[idx] > 0)).sum()) if valid else None}
        per_frame[f"{name}_crc"] = crc_ok.astype(int)
        per_frame[f"{name}_bit_errors"] = bit_err
        report["receivers"][name]["bit_errors"] = int(bit_err[idx].sum()) if valid else None
    dsp.save_json(out / "report.json", report)
    with open(out / "per_frame.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(per_frame.keys())
        writer.writerows(zip(*per_frame.values()))
    return report, observations


def receiver_checkpoint(kind, args, name):
    for spec in args.receiver:
        if spec.split("=", 1)[0] == name:
            return spec.split(":", 1)[1]
    return None


def _load_labels(bundle_dir):
    with np.load(Path(bundle_dir) / "labels.npz") as handle:
        return {key: handle[key] for key in handle.files}


def _build_receivers(system, digest, layout_id, args):
    from fm_receiver.config import load_link_config
    from fm_receiver.builders import build_pusch
    from fm_receiver.receivers.registry import build_receiver
    if _file_sha(system) != digest:
        raise SystemExit(f"{system} does not match the bundle metadata")
    config, _ = load_link_config(system)
    components = build_pusch(config, args.device)
    if components.adapter.layout_id != layout_id:
        raise SystemExit("This checkout's PUSCH layout differs from the bundle's layout_id")
    receivers = [(name, kind, build_receiver(kind, components, checkpoint=checkpoint, device=args.device))
                 for name, kind, checkpoint in _parse_receivers(args.receiver)]
    return components, receivers


def _print_rows(rows):
    print(f"{'capture':24s} {'TXgain':>6s} {'EsN0est':>8s} {'EVMflat':>8s} {'EVMsc':>7s} {'usable':>11s}  status / BLER")
    for name, r, frames in rows:
        gain = (r.get("readback") or {}).get("tx_gain_db", "")
        sync = r.get("sync") or {}
        if r["status"] == "ok":
            tail = "  ".join(f"{k}={v['bler']:.4f}" for k, v in r["receivers"].items())
        else:
            tail = r["status"] + (f" ({r['error']})" if r.get("error") else "")
        print(f"{name:24s} {str(gain):>6s} {sync.get('es_n0_db_estimate', float('nan')):8.2f} "
              f"{r.get('evm_snr_flat_db', float('nan')):8.2f} {r.get('evm_snr_per_subcarrier_db', float('nan')):7.2f} "
              f"{sync.get('usable_frames', 0):>5d}/{frames:<5d} {tail}")


def cmd_decode(args):
    from fm_receiver.hardware.x410_uhd import load_bundle
    from fm_receiver.paths import data_path
    if _is_dataset(args.bundle):
        return _decode_dataset(args)
    bundle = load_bundle(args.bundle)
    meta = bundle["meta"]
    labels = _load_labels(args.bundle)
    components, receivers = _build_receivers(Path(args.bundle) / meta["system_config"]["file"],
                                             meta["system_config"]["sha256"], meta["layout_id"], args)
    out_root = data_path(args.output)
    dirs = _capture_dirs(args.capture)
    rows = []
    for capture_dir in dirs:
        out = out_root if len(dirs) == 1 else out_root / capture_dir.name
        report, _ = decode_one(capture_dir, bundle, labels, components, receivers, args, out)
        rows.append((capture_dir.name, report, meta["num_frames"]))
    _print_rows(rows)
    if len(dirs) > 1:
        (out_root / "summary.json").write_text(json.dumps([r for _, r, _ in rows], indent=2, ensure_ascii=False))
    print(f"Reports: {out_root}")
    return 0 if any(r["status"] == "ok" for _, r, _ in rows) else 3


def load_json_safe(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _decode_dataset(args):
    """Decode every captured part against its own bundle, then merge into one frame-indexed observation set."""
    from fm_receiver.hardware import x410_dsp as dsp
    from fm_receiver.hardware.x410_uhd import load_bundle, load_dataset, verify_part_capture
    from fm_receiver.paths import data_path
    root, capture_root = Path(args.bundle), Path(args.capture)
    dataset = load_dataset(root)
    manifest = dataset["manifest"]
    session = load_json_safe(capture_root / "session.json")
    session_id = session.get("session_id")
    if session and (session.get("settings") or {}).get("dataset_id") != dataset["id"]:
        raise SystemExit(f"{capture_root} was captured from another dataset")
    # Training reads the root labels, BLER uses each part's labels: they must be the same rows.
    root_labels = _load_labels(root)
    for part in manifest["parts"]:
        sl = slice(part["first_frame"], part["first_frame"] + part["num_frames"])
        own = _load_labels(root / part["dir"])
        if not (np.array_equal(own["frame_ids"], root_labels["frame_ids"][sl])
                and np.array_equal(own["tb_bits"], root_labels["tb_bits"][sl])
                and np.array_equal(own["mapper_bits"], root_labels["mapper_bits"][sl])):
            raise SystemExit(f"{part['dir']}/labels.npz disagrees with the dataset labels.npz")
    components, receivers = _build_receivers(root / manifest["system_config"]["file"],
                                             manifest["system_config"]["sha256"], manifest["layout_id"], args)
    layout = dsp.Layout.from_json(manifest["layout"])
    total = manifest["num_frames"]
    merged = {"y": np.zeros((total, layout.num_symbols, layout.num_subcarriers), np.complex64),
              "no": np.full(total, np.nan, np.float32), "frame_ids": np.arange(total),
              "part": np.full(total, -1, np.int32), "usable": np.zeros(total, bool)}
    out_root = data_path(args.output)
    out_root.mkdir(parents=True, exist_ok=False)
    rows, parts = [], []
    for index, part in enumerate(manifest["parts"]):
        capture_dir = capture_root / part["dir"]
        if not (capture_dir / "capture.json").exists():
            parts.append({"part": part["dir"], "status": "missing"})
            continue
        ok, reason = verify_part_capture(capture_dir, part, session_id)
        if not ok:
            # Same rule as the radio tool: only verified, clean parts of this session belong to the capture.
            parts.append({"part": part["dir"], "status": f"invalid: {reason}"})
            continue
        sl = slice(part["first_frame"], part["first_frame"] + part["num_frames"])
        merged["part"][sl] = index
        report, obs = decode_one(capture_dir, load_bundle(root / part["dir"]), _load_labels(root / part["dir"]),
                                 components, receivers, args, out_root / part["dir"])
        if obs is not None:
            if not np.array_equal(obs["frame_ids"], merged["frame_ids"][sl]):
                raise SystemExit(f"{part['dir']}: frame ids do not match dataset.json")
            for key in ("y", "no", "usable"):
                merged[key][sl] = obs[key]
        rows.append((part["dir"], report, part["num_frames"]))
        parts.append({"part": part["dir"], "status": report["status"],
                      "usable_frames": (report.get("sync") or {}).get("usable_frames", 0),
                      "receivers": report["receivers"]})
    _print_rows(rows)
    np.savez(out_root / "observations.npz", **merged, layout_id=manifest["layout_id"])
    tb_size = manifest["tb_size"]
    totals = {}
    for name, kind, _ in receivers:
        done = [p["receivers"][name] for p in parts if p["status"] == "ok"]
        frames = sum(r["frames"] for r in done)
        errors = sum(r["block_errors"] for r in done)
        bits = sum(r["bit_errors"] for r in done)
        totals[name] = {"kind": kind, "frames": frames, "block_errors": errors,
                        "bler": errors / frames if frames else None, "bit_errors": bits,
                        "ber": bits / (frames * tb_size) if frames else None}
    summary = {"dataset": str(root), "dataset_id": dataset["id"], "capture": str(capture_root),
               "num_frames": total, "num_parts": manifest["num_parts"],
               "parts_ok": sum(p["status"] == "ok" for p in parts),
               "parts_missing": [p["part"] for p in parts if p["status"] == "missing"],
               "usable_frames": int(merged["usable"].sum()), "receivers": totals, "parts": parts}
    dsp.save_json(out_root / "summary.json", summary)
    missing = summary["parts_missing"]
    print(f"Dataset: {summary['usable_frames']}/{total} usable frames, {summary['parts_ok']}/{manifest['num_parts']} "
          f"parts ok" + (f", {len(missing)} not captured: {', '.join(missing[:5])}" + (" ..." if len(missing) > 5 else "")
                         if missing else ""))
    for name, t in totals.items():
        if t["frames"]:
            print(f"  {name}: BLER {t['bler']:.4f} ({t['block_errors']}/{t['frames']}), BER {t['ber']:.2e}")
    print(f"Observations: {out_root / 'observations.npz'} (labels: {root / 'labels.npz'}, joined by frame_ids)")
    return 0 if summary["parts_ok"] else 3


def main():
    prepare_cache(ROOT)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--output", type=Path, required=True)
    g.add_argument("--frames", type=int, default=200)
    g.add_argument("--frames-per-burst", type=int,
                   help="Build a dataset: one bundle per burst of this many frames plus dataset.json")
    g.add_argument("--seed", type=int, help=f"Payload seed (default {BUNDLE_SEED} for a bundle, "
                                            f"{DATASET_SEED} for a dataset)")
    g.add_argument("--system", type=Path, default=ROOT / "configs/system/pusch_4prb_mcs9.toml")
    g.add_argument("--fft-size", type=int, default=256)
    g.add_argument("--offset-bins", type=int, default=32)
    g.add_argument("--rms-dbfs", type=float, default=-20.0)
    g.add_argument("--preamble-seed", type=int, default=410)
    s = sub.add_parser("selftest")
    s.add_argument("--bundle", type=Path, required=True)
    s.add_argument("--output", type=Path, required=True)
    s.add_argument("--es-n0-db", type=float, default=25.0)
    s.add_argument("--cfo-hz", type=float, default=230.0)
    s.add_argument("--delay-samples", type=float, default=1234.4)
    s.add_argument("--gain", type=float, default=0.02)
    s.add_argument("--dc-offset", type=float, default=0.5, help="Constant DC, relative to the per-RE signal amplitude")
    s.add_argument("--lead-s", type=float, default=0.02)
    s.add_argument("--seed", type=int, default=7)
    d = sub.add_parser("decode")
    d.add_argument("--bundle", type=Path, required=True)
    d.add_argument("--capture", type=Path, required=True, help="A capture dir, or a sweep dir holding several")
    d.add_argument("--output", type=Path, required=True)
    d.add_argument("--receiver", action="append", default=[], help="NAME=KIND:CHECKPOINT, KIND in b1|b2|decoder")
    d.add_argument("--device", default="cpu")
    d.add_argument("--batch", type=int, default=64)
    args = p.parse_args()
    return {"generate": cmd_generate, "selftest": cmd_selftest, "decode": cmd_decode}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
