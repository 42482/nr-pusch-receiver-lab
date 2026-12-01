#!/usr/bin/env python3
"""X410 cabled-loopback capture: one MultiUSRP, timed TX burst + finite RX, raw IQ to disk.

Runs on the radio host with only numpy + UHD Python bindings (Python >= 3.7).
`generate` copies this file and x410_dsp.py into each waveform bundle, so on the
radio host run it from inside the bundle:

    python3 x410_uhd.py probe   --device "addr=192.168.10.2"
    python3 x410_uhd.py capture --bundle . --device "addr=192.168.10.2" \
        --freq 2.4e9 --tx-gain 0 --rx-gain 10 --attenuation-db 40 --output cap_001

A dataset (dataset.json + part_*/ bundles) is captured part by part at one TX gain;
the run stops at the first part that is not clean, and `--resume` with the same
settings recaptures it and continues.

Nothing is transmitted by `probe`. `capture` refuses to run without a declared
>= 40 dB measured attenuation between TX/RX0 and RX1.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import socket
import uuid
import sys
import threading
import time

import numpy as np

try:  # inside the project package
    from . import x410_dsp as dsp
except ImportError:  # copied next to this file on the radio host
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import x410_dsp as dsp

MIN_ATTENUATION_DB = 40.0


def _uhd():
    try:
        import uhd
    except ImportError as exc:
        raise SystemExit("UHD Python bindings are not importable here (python3 -c 'import uhd')") from exc
    return uhd


def _try(fn):
    """Optional device info: any failure (missing method included) is reported, never raised."""
    try:
        value = fn()
        return value if isinstance(value, (int, float, bool, str)) else str(value)
    except Exception as exc:
        return f"unavailable: {exc}"


def _names(fn):
    try:
        return list(fn())
    except Exception:
        return []


def device_info(uhd, usrp, channel):
    ch = channel
    info = {"uhd_version": _try(lambda: uhd.get_version_string()), "pp_string": _try(lambda: usrp.get_pp_string()),
            "mboard_name": _try(lambda: usrp.get_mboard_name()),
            "master_clock_rate_hz": _try(lambda: usrp.get_master_clock_rate()),
            "clock_source": _try(lambda: usrp.get_clock_source(0)), "time_source": _try(lambda: usrp.get_time_source(0)),
            "rx_info": _try(lambda: usrp.get_usrp_rx_info(ch)), "tx_info": _try(lambda: usrp.get_usrp_tx_info(ch)),
            "tx_antennas": _try(lambda: usrp.get_tx_antennas(ch)), "rx_antennas": _try(lambda: usrp.get_rx_antennas(ch)),
            "tx_gain_range": _try(lambda: usrp.get_tx_gain_range(ch)),
            "rx_gain_range": _try(lambda: usrp.get_rx_gain_range(ch)),
            "tx_freq_range": _try(lambda: usrp.get_tx_freq_range(ch)),
            "rx_freq_range": _try(lambda: usrp.get_rx_freq_range(ch)),
            "host": socket.gethostname(), "python": platform.python_version(), "numpy": np.__version__}
    info["mboard_sensors"] = {n: _try(lambda n=n: usrp.get_mboard_sensor(n, 0).to_pp_string())
                              for n in _names(lambda: usrp.get_mboard_sensor_names(0))}
    info["rx_sensors"] = {n: _try(lambda n=n: usrp.get_rx_sensor(n, ch).to_pp_string())
                          for n in _names(lambda: usrp.get_rx_sensor_names(ch))}
    info["tx_sensors"] = {n: _try(lambda n=n: usrp.get_tx_sensor(n, ch).to_pp_string())
                          for n in _names(lambda: usrp.get_tx_sensor_names(ch))}
    return info


def configure(uhd, usrp, args, rate):
    ch = args.channel
    tx_ants, rx_ants = list(usrp.get_tx_antennas(ch)), list(usrp.get_rx_antennas(ch))
    if args.tx_antenna not in tx_ants or args.rx_antenna not in rx_ants:
        raise RuntimeError(f"Antenna unavailable: TX {tx_ants}, RX {rx_ants}")
    usrp.set_tx_antenna(args.tx_antenna, ch)
    usrp.set_rx_antenna(args.rx_antenna, ch)
    usrp.set_tx_rate(rate, ch)
    usrp.set_rx_rate(rate, ch)
    tune = uhd.types.TuneRequest(args.freq, args.lo_offset) if args.lo_offset else uhd.types.TuneRequest(args.freq)
    tx_tune, rx_tune = usrp.set_tx_freq(tune, ch), usrp.set_rx_freq(tune, ch)
    usrp.set_rx_gain(args.rx_gain, ch)
    readback = {"tx_rate_hz": float(usrp.get_tx_rate(ch)), "rx_rate_hz": float(usrp.get_rx_rate(ch)),
                "tx_freq_hz": float(usrp.get_tx_freq(ch)), "rx_freq_hz": float(usrp.get_rx_freq(ch)),
                "rx_gain_db": float(usrp.get_rx_gain(ch)), "tx_antenna": usrp.get_tx_antenna(ch),
                "rx_antenna": usrp.get_rx_antenna(ch), "tx_tune": str(tx_tune), "rx_tune": str(rx_tune),
                "rx_lo_locked": _try(lambda: usrp.get_rx_sensor("lo_locked", ch).to_pp_string()),
                "tx_lo_locked": _try(lambda: usrp.get_tx_sensor("lo_locked", ch).to_pp_string())}
    for key in ("tx_rate_hz", "rx_rate_hz"):
        if abs(readback[key] - rate) > 1e-6 * rate:
            raise RuntimeError(f"{key}={readback[key]:.3f} but the waveform needs {rate:.3f} (master clock "
                               f"{_try(lambda: usrp.get_master_clock_rate())}). " + RATE_HINT)
    for key in ("tx_freq_hz", "rx_freq_hz"):
        if abs(readback[key] - args.freq) > 1.0:
            raise RuntimeError(f"{key}={readback[key]} differs from requested {args.freq}")
    return readback


def _drain(uhd, tx_stream, rx_stream):
    """Discard RX samples and TX async messages left over from a previous capture."""
    md = uhd.types.RXMetadata()
    buf = np.zeros((1, rx_stream.get_max_num_samps()), dtype=np.complex64)
    for _ in range(1000):
        rx_stream.recv(buf, md, 0.05)
        if md.error_code == uhd.types.RXMetadataErrorCode.timeout:
            break
    amd, stale = uhd.types.TXAsyncMetadata(), 0
    while stale < 1000 and tx_stream.recv_async_msg(amd, 0.0):
        stale += 1
    return stale


def timed_capture(uhd, usrp, tx_stream, rx_stream, burst, rate, lead_s, tail_s):
    """RX starts at t0, TX at t0 + lead (same device clock). Returns (iq, events, timing).

    RX stops at the first stream break (overflow, error, timestamp gap): samples after
    it would be off the sample-locked comb, so they are never spliced on.
    """
    stale = _drain(uhd, tx_stream, rx_stream)
    lead = int(round(lead_s * rate))
    total = lead + len(burst) + int(round(tail_s * rate))
    now = usrp.get_time_now().get_real_secs()
    t0 = now + 0.5
    cmd = uhd.types.StreamCMD(uhd.types.StreamMode.num_done)
    cmd.num_samps = total
    cmd.stream_now = False
    cmd.time_spec = uhd.types.TimeSpec(t0)
    out = np.zeros(total, dtype=np.complex64)
    events, state, lock = [], {"rx_samples": 0, "stop": False}, threading.Lock()
    codes = uhd.types.RXMetadataErrorCode
    span_s = (t0 - now) + total / rate

    def receive():
        md = uhd.types.RXMetadata()
        buf = np.zeros((1, rx_stream.get_max_num_samps()), dtype=np.complex64)
        count, deadline = 0, time.monotonic() + span_s + 5.0
        while count < total and not state["stop"]:
            if time.monotonic() > deadline:
                events.append({"kind": "rx_deadline", "start_sample": count, "num_samples": total - count})
                break
            got = int(rx_stream.recv(buf, md, 0.5))
            if md.error_code == codes.timeout:
                continue
            if md.error_code != codes.none:
                kind = "rx_overflow" if md.error_code == codes.overflow else "rx_error"
                events.append({"kind": kind, "start_sample": count, "num_samples": total - count,
                               "detail": str(md.strerror())})
                break
            if got and md.has_time_spec:
                when = md.time_spec.get_real_secs()
                if count == 0:
                    state["rx_first_time_s"] = when
                slip = (when - t0) * rate - count
                if abs(slip) > 0.5:
                    events.append({"kind": "rx_time_gap", "start_sample": count, "num_samples": total - count,
                                   "detail": f"{slip:.1f} samples"})
                    break
            take = min(got, total - count)
            with lock:
                if state["stop"]:
                    break
                out[count:count + take] = buf[0, :take]
                count += take
                state["rx_samples"] = count
            if md.end_of_burst and count < total:
                events.append({"kind": "rx_early_eob", "start_sample": count, "num_samples": total - count})
                break

    worker = threading.Thread(target=receive, daemon=True)
    worker.start()
    rx_stream.issue_stream_cmd(cmd)
    md = uhd.types.TXMetadata()
    md.start_of_burst, md.end_of_burst, md.has_time_spec = True, False, True
    md.time_spec = uhd.types.TimeSpec(t0 + lead / rate)
    chunk, offset = 50 * tx_stream.get_max_num_samps(), 0
    while offset < len(burst):
        sent = int(tx_stream.send(burst[offset:offset + chunk].reshape(1, -1), md, 2.0))
        if sent <= 0:
            events.append({"kind": "tx_send_timeout", "start_sample": lead + offset, "num_samples": 0})
            break
        offset += sent
        md.start_of_burst, md.has_time_spec = False, False
    md.start_of_burst, md.has_time_spec, md.end_of_burst = False, False, True
    tx_stream.send(np.zeros((1, 0), dtype=np.complex64), md, 1.0)
    if offset < len(burst) and not any(e["kind"] == "tx_send_timeout" for e in events):
        events.append({"kind": "tx_incomplete", "start_sample": lead + offset, "num_samples": 0})
    tx_start, tx_end = t0 + lead / rate, t0 + (lead + len(burst)) / rate
    acked, settle, ignored, unverified, amd = False, None, 0, False, uhd.types.TXAsyncMetadata()
    wait_until = time.monotonic() + span_s + 2.0
    while time.monotonic() < wait_until and (settle is None or time.monotonic() < settle):
        if not tx_stream.recv_async_msg(amd, 0.1):
            continue
        stamped = bool(getattr(amd, "has_time_spec", False))
        when = amd.time_spec.get_real_secs() if stamped else None
        if stamped and not tx_start - 1e-4 <= when <= tx_end + 1.0:
            ignored += 1  # belongs to another burst
            continue
        if amd.event_code == uhd.types.TXMetadataEventCode.burst_ack:
            acked, settle = True, time.monotonic() + 0.2  # keep listening briefly for late errors
            unverified = not stamped
        else:
            # Underflow / late / sequence errors: the TX stream has a gap of unknown position.
            events.append({"kind": f"tx_{str(amd.event_code).split('.')[-1]}", "start_sample": lead,
                           "num_samples": 0})
    if not acked:
        events.append({"kind": "tx_no_burst_ack", "start_sample": lead, "num_samples": 0})
    worker.join(timeout=span_s + 10.0)
    with lock:  # freeze what is written: a stuck RX thread can no longer change the saved IQ
        state["stop"] = True
        iq = out.copy()
        alive = worker.is_alive()
    if state["rx_samples"] < total and not any(e["kind"].startswith("rx_") for e in events):
        events.append({"kind": "rx_short", "start_sample": state["rx_samples"],
                       "num_samples": total - state["rx_samples"]})
    timing = {"rx_start_device_time_s": t0, "tx_start_device_time_s": t0 + lead / rate,
              "rx_first_packet_time_s": state.get("rx_first_time_s"), "lead_samples": lead,
              "total_samples": total, "rx_valid_samples": state["rx_samples"], "tx_sent_samples": offset,
              "tx_burst_ack": acked, "tx_burst_ack_time_unverified": unverified,
              "stale_async_messages": stale + ignored, "rx_thread_alive": alive}
    if alive:
        events.append({"kind": "rx_thread_stuck", "start_sample": state["rx_samples"], "num_samples": 0})
    return iq, list(events), timing


def quick_check(iq, bundle, layout, timing, events):
    """Same front end as the decoder, numpy only: go/no-go and gain guidance at the radio."""
    meta = bundle["meta"]
    peak = float(np.max(np.abs(iq)))
    report = {"rx_peak_fs": peak, "rx_clipping_risk": peak > 0.8}
    lead = timing["lead_samples"]
    try:
        quality = dsp.synchronize(
            iq, bundle["preambles"], layout, meta["num_frames"],
            expected_start=lead + meta["burst"]["guard_samples"], noise_range=(lead // 10, lead - lead // 10),
            events=events, valid_samples=timing.get("rx_valid_samples"))[-1]
    except dsp.SyncError as exc:
        report.update(status="sync_failed", error=str(exc), problems=[str(exc)])
        return report
    report.update(quality)
    problems = []
    if events:
        problems.append("stream events: " + ", ".join(e["kind"] for e in events))
    if report["rx_clipping_risk"]:
        problems.append("RX peak above 0.8 FS")
    if quality["cfo_out_of_range"]:
        problems.append("carrier offset beyond 2 kHz")
    if quality["usable_frames"] < meta["num_frames"]:
        problems.append(f"only {quality['usable_frames']}/{meta['num_frames']} frames before a stream break")
    report.update(status="check" if problems else "ok", problems=problems)
    return report


def load_bundle(directory):
    """Load and verify a waveform bundle; fails before any hardware is touched."""
    directory = Path(directory)
    meta = dsp.load_json(directory / "waveform.json")
    if meta.get("schema") != dsp.SCHEMA:
        raise SystemExit(f"Bundle schema {meta.get('schema')} != {dsp.SCHEMA}: regenerate it with this version")
    files = dict(meta["files"], **{meta["system_config"]["file"]: meta["system_config"]["sha256"]})
    for name, digest in sorted(files.items()):
        path = directory / name
        if not path.exists():
            raise SystemExit(f"Bundle is missing {name}; copy the whole bundle directory")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"{name} in the bundle does not match waveform.json; regenerate or recopy the bundle")
    burst = np.load(directory / "tx_burst.npy")
    if dsp.sha256_array(burst) != meta["burst"]["sha256"]:
        raise SystemExit("tx_burst.npy does not match waveform.json")
    layout = dsp.Layout.from_json(meta["layout"])
    # Rebuild templates from the saved values, never from an RNG stream that may differ by host.
    preamble, marker = np.load(directory / "preamble.npy"), np.load(directory / "marker.npy")
    preambles = (preamble, dsp.preamble_template(preamble, layout), marker, dsp.preamble_template(marker, layout))
    return {"meta": meta, "burst": burst, "layout": layout, "preambles": preambles}


def _sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_dataset(directory):
    """Verify a multi-burst dataset: manifest, shared files, and each part's waveform.json.

    Each part's own files are verified by load_bundle when that part is used.
    """
    directory = Path(directory)
    path = directory / "dataset.json"
    if not path.exists():
        raise SystemExit(f"{directory} has no dataset.json")
    raw = path.read_bytes()
    manifest = json.loads(raw.decode("utf-8"))
    if manifest.get("schema") != dsp.SCHEMA or manifest.get("kind") != "x410_waveform_dataset":
        raise SystemExit(f"{path} is not a schema-{dsp.SCHEMA} X410 dataset: regenerate it with this version")
    for name, digest in sorted(manifest["files"].items()):
        if not (directory / name).exists():
            raise SystemExit(f"Dataset is missing {name}; copy the whole dataset directory")
        if _sha_file(directory / name) != digest:
            raise SystemExit(f"{name} does not match dataset.json; regenerate or recopy the dataset")
    for part in manifest["parts"]:
        waveform = directory / part["dir"] / "waveform.json"
        if not waveform.exists():
            raise SystemExit(f"Dataset is missing {part['dir']}; copy the whole dataset directory")
        if _sha_file(waveform) != part["waveform_sha256"]:
            raise SystemExit(f"{part['dir']}/waveform.json does not match dataset.json")
    return {"manifest": manifest, "id": hashlib.sha256(raw).hexdigest()}


RATE_HINT = ("The default 3.84 MS/s needs an FPGA image with DUC/DDC (X4_200 or UC_200) at a 245.76 MHz master "
             "clock: add master_clock_rate=245.76e6 to --device. 250 MHz cannot give 3.84 MS/s exactly, and the "
             "CG_400 image has no DUC/DDC.")


def cmd_probe(args):
    if args.bundle:
        load_bundle(args.bundle)
    uhd = _uhd()
    usrp = uhd.usrp.MultiUSRP(args.device)
    info = device_info(uhd, usrp, args.channel)
    rate = args.rate
    if args.bundle:
        rate = load_bundle(args.bundle)["layout"].sample_rate_hz
    if rate:
        usrp.set_tx_rate(rate, args.channel)
        usrp.set_rx_rate(rate, args.channel)
        info["rate_check"] = {"requested_hz": rate, "tx_hz": usrp.get_tx_rate(args.channel),
                              "rx_hz": usrp.get_rx_rate(args.channel)}
        info["rate_check"]["exact"] = all(abs(info["rate_check"][k] - rate) <= 1e-6 * rate for k in ("tx_hz", "rx_hz"))
    for key, value in info.items():
        print(f"{key}: {value}")
    if args.output:
        dsp.save_json(args.output, info)
    if rate and not info["rate_check"]["exact"]:
        print("RATE MISMATCH. " + RATE_HINT, file=sys.stderr)
        return 2
    return 0


def _open_device(args, rate):
    uhd = _uhd()
    usrp = uhd.usrp.MultiUSRP(args.device)
    info = device_info(uhd, usrp, args.channel)
    if "x410" not in (str(info["pp_string"]) + str(info["mboard_name"])).lower() and not args.allow_non_x410:
        raise RuntimeError("Device does not identify as an X410 (use --allow-non-x410 to override)")
    readback = configure(uhd, usrp, args, rate)
    return uhd, usrp, info, readback


def _open_streams(uhd, usrp, args):
    stream_args = uhd.usrp.StreamArgs("fc32", "sc16")
    stream_args.channels = [args.channel]
    tx_stream, rx_stream = usrp.get_tx_stream(stream_args), usrp.get_rx_stream(stream_args)
    usrp.set_time_now(uhd.types.TimeSpec(0.0))
    time.sleep(0.1)
    return tx_stream, rx_stream


def _set_tx_gain(usrp, gain, channel):
    usrp.set_tx_gain(gain, channel)
    time.sleep(0.2)
    return float(usrp.get_tx_gain(channel))


def _capture_to(out, session, bundle, gain, actual_gain, extra=None):
    """One timed capture of one bundle into `out`: rx_iq.npy + capture.json. Returns (record, line)."""
    uhd, usrp, tx_stream, rx_stream, args, info, readback, att = session
    layout, burst, meta = bundle["layout"], bundle["burst"], bundle["meta"]
    rate = layout.sample_rate_hz
    iq, events, timing = timed_capture(uhd, usrp, tx_stream, rx_stream, burst, rate, args.lead_s, args.tail_s)
    np.save(out / "rx_iq.npy", iq)
    check = quick_check(iq, bundle, layout, timing, events)
    record = {"schema": dsp.SCHEMA, "kind": "x410_loopback_capture",
              "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "bundle_burst_sha256": meta["burst"]["sha256"], "bundle_layout_id": meta["layout_id"],
              "requested": {"device": args.device, "channel": args.channel, "freq_hz": args.freq,
                            "lo_offset_hz": args.lo_offset, "tx_gain_db": gain, "rx_gain_db": args.rx_gain,
                            "tx_antenna": args.tx_antenna, "rx_antenna": args.rx_antenna,
                            "sample_rate_hz": rate, "lead_s": args.lead_s, "tail_s": args.tail_s},
              "readback": dict(readback, tx_gain_db=actual_gain), "attenuation_db": att,
              "setup_note": args.note, "device": info, "timing": timing, "events": events,
              "rx_iq_sha256": dsp.sha256_array(iq), "quick_check": check}
    if "dataset_part" in meta:
        record["dataset_part"] = meta["dataset_part"]
    record.update(extra or {})
    dsp.save_json(out / "capture.json", record)
    line = (f"[{out.name}] tx_gain={actual_gain:g} dB status={check['status']} "
            f"EsN0~{check.get('es_n0_db_estimate', float('nan')):.1f} dB peak={check['rx_peak_fs']:.3f} FS "
            f"usable={check.get('usable_frames', 0)}/{meta['num_frames']} events={len(events)}")
    if check.get("problems"):
        line += "  <- " + "; ".join(check["problems"])
    print(line, flush=True)
    return record, line


def _check_attenuation(att):
    if att is None or not math.isfinite(att) or att < MIN_ATTENUATION_DB:
        raise SystemExit(f"--attenuation-db must be the measured TX->RX attenuation, >= {MIN_ATTENUATION_DB:g} dB")


def cmd_capture(args):
    att = args.attenuation_db
    _check_attenuation(att)
    if (Path(args.bundle) / "dataset.json").exists():
        return capture_dataset(args)
    if args.resume:
        raise SystemExit("--resume is for dataset captures (a directory with dataset.json)")
    bundle = load_bundle(args.bundle)
    layout, meta = bundle["layout"], bundle["meta"]
    rate = layout.sample_rate_hz
    gains = [float(x) for x in args.tx_gain.split(",")]
    root = Path(args.output)
    if root.exists():
        raise SystemExit(f"{root} already exists; choose a new --output")
    uhd, usrp, info, readback = _open_device(args, rate)
    root.mkdir(parents=True, exist_ok=False)
    tx_stream, rx_stream = _open_streams(uhd, usrp, args)
    session = (uhd, usrp, tx_stream, rx_stream, args, info, readback, att)
    summary, statuses, aborted = [], [], None
    for index, gain in enumerate(gains):
        actual_gain = _set_tx_gain(usrp, gain, args.channel)
        out = root / (f"g{index:02d}_tx{gain:g}dB" if len(gains) > 1 else "capture")
        out.mkdir()
        record, line = _capture_to(out, session, bundle, gain, actual_gain)
        check, events, timing = record["quick_check"], record["events"], record["timing"]
        statuses.append(check["status"])
        summary.append(line)
        if timing["rx_thread_alive"]:
            aborted = "stream events (RX thread stuck; restart the tool before capturing again)"
            break
        if index + 1 < len(gains):
            if events:
                aborted = "stream events (stream state is not trusted)"
            elif check["rx_clipping_risk"]:
                aborted = "RX peak above 0.8 FS before higher TX gains"
            if aborted:
                print(f"Stopping the sweep: {aborted}", file=sys.stderr)
                break
    summary.append(f"requested {len(gains)} TX gains, captured {len(statuses)}"
                   + (f", stopped: {aborted}" if aborted else ""))
    (root / "summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    if aborted and aborted.startswith("stream"):
        return 2
    if "ok" in statuses:
        return 0
    return 1 if "check" in statuses else 3


def verify_part_capture(directory, part, session_id):
    """(ok, reason) for one captured dataset part: clean, this part's burst, this session, intact IQ."""
    directory = Path(directory)
    try:
        record = dsp.load_json(directory / "capture.json")
    except (OSError, ValueError) as exc:
        return False, f"capture.json unreadable ({exc.__class__.__name__})"
    try:
        status = record["quick_check"]["status"]
        if status != "ok":
            return False, f"not clean at capture ({status})"
        if record["bundle_burst_sha256"] != part["burst_sha256"]:
            return False, "captured from another burst"
        if (record.get("dataset_part") or {}).get("first_frame") != part["first_frame"]:
            return False, "dataset part number does not match"
        if record.get("session_id") != session_id:
            return False, "captured in another session (other link settings)"
        iq = np.load(directory / "rx_iq.npy")
        if dsp.sha256_array(iq) != record["rx_iq_sha256"]:
            return False, "rx_iq.npy does not match capture.json"
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return False, f"incomplete ({exc.__class__.__name__}: {exc})"
    return True, "ok"


def _write_json_atomic(path, value):
    tmp = Path(str(path) + ".tmp")
    dsp.save_json(tmp, value)
    os.replace(tmp, path)


def capture_dataset(args):
    """Capture every part of a dataset at one TX gain; stop at the first part that is not clean.

    A part counts as done only when its quick check is "ok" (no stream events, no clipping,
    all frames usable). `--resume` with the same settings keeps done parts, moves any other
    attempt aside as part_*.failedN, and continues with fresh streams.
    """
    dataset = load_dataset(args.bundle)
    manifest = dataset["manifest"]
    gains = args.tx_gain.split(",")
    if len(gains) != 1:
        raise SystemExit("A dataset is captured at one TX gain; find the gain with a single bundle sweep first")
    gain = float(gains[0])
    rate = dsp.Layout.from_json(manifest["layout"]).sample_rate_hz
    root = Path(args.output)
    settings = {"dataset_id": dataset["id"], "device": args.device, "channel": args.channel, "freq_hz": args.freq,
                "lo_offset_hz": args.lo_offset, "tx_gain_db": gain, "rx_gain_db": args.rx_gain,
                "tx_antenna": args.tx_antenna, "rx_antenna": args.rx_antenna,
                "attenuation_db": args.attenuation_db, "lead_s": args.lead_s, "tail_s": args.tail_s}
    session_path = root / "session.json"
    session_id = None
    if root.exists():
        if not args.resume:
            raise SystemExit(f"{root} already exists; add --resume to continue this dataset capture, "
                             "or choose a new --output")
        if session_path.exists():
            previous = dsp.load_json(session_path)
            changed = sorted(k for k in settings if previous["settings"].get(k) != settings[k])
            if changed:
                raise SystemExit("--resume must repeat the original settings; changed: " + ", ".join(changed))
            session_id = previous["session_id"]
        elif any(root.glob("part_*")):
            raise SystemExit(f"{root} holds parts but no session.json; it is not a capture this tool can resume")
    lock = root / "capture.lock"
    parts = manifest["parts"]
    todo = [p for p in parts if not verify_part_capture(root / p["dir"], p, session_id)[0]]
    if not todo:
        print(f"All {len(parts)} parts are already captured in {root}")
        return 0
    # Verify every remaining part before touching the radio: a bad copy must not surface mid-run.
    for part in todo:
        if load_bundle(Path(args.bundle) / part["dir"])["meta"]["burst"]["sha256"] != part["burst_sha256"]:
            raise SystemExit(f"{part['dir']}: burst does not match dataset.json")
    root.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(str(lock), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        raise SystemExit(f"{lock} exists: another capture is writing here. Delete it only if no capture is running.")
    with os.fdopen(fd, "w") as handle:
        handle.write(f"{os.getpid()} {socket.gethostname()}\n")
    try:
        return _capture_dataset_locked(args, manifest, settings, root, session_path, session_id, todo, gain, rate)
    finally:
        lock.unlink()


def _capture_dataset_locked(args, manifest, settings, root, session_path, session_id, todo, gain, rate):
    parts = manifest["parts"]
    uhd, usrp, info, readback = _open_device(args, rate)
    if session_id is None:
        session_id = uuid.uuid4().hex
        _write_json_atomic(session_path, {"schema": dsp.SCHEMA, "kind": "x410_dataset_capture",
                                          "session_id": session_id,
                                          "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                                          "settings": settings, "num_frames": manifest["num_frames"],
                                          "num_parts": len(parts), "setup_note": args.note})
    tx_stream, rx_stream = _open_streams(uhd, usrp, args)
    session = (uhd, usrp, tx_stream, rx_stream, args, info, readback, args.attenuation_db)
    actual_gain = _set_tx_gain(usrp, gain, args.channel)
    print(f"Capturing {len(todo)} of {len(parts)} parts ({len(parts) - len(todo)} already done)", flush=True)
    stopped = None
    with open(root / "summary.txt", "a", encoding="utf-8") as log:
        for part in todo:
            out = root / part["dir"]
            if out.exists():
                attempt = 1
                while out.with_name(f"{out.name}.failed{attempt}").exists():
                    attempt += 1
                out.rename(out.with_name(f"{out.name}.failed{attempt}"))
            bundle = load_bundle(Path(args.bundle) / part["dir"])
            if bundle["meta"]["burst"]["sha256"] != part["burst_sha256"]:
                raise SystemExit(f"{part['dir']}: burst does not match dataset.json")
            out.mkdir()
            record, line = _capture_to(out, session, bundle, gain, actual_gain, {"session_id": session_id})
            log.write(line + "\n")
            log.flush()
            check, events = record["quick_check"], record["events"]
            if record["timing"]["rx_thread_alive"]:
                stopped = "stream events (RX thread stuck; restart the tool)"
            elif events:
                stopped = "stream events (stream state is not trusted)"
            elif check["status"] != "ok":
                stopped = f"{part['dir']} status {check['status']}: " + "; ".join(check.get("problems", []))
            if stopped:
                log.write(f"stopped: {stopped}\n")
                break
    good = [p for p in parts if verify_part_capture(root / p["dir"], p, session_id)[0]]
    done, frames = len(good), sum(p["num_frames"] for p in good)
    print(f"{done}/{len(parts)} parts captured cleanly ({frames}/{manifest['num_frames']} frames) in {root}")
    if stopped:
        print(f"Stopped: {stopped}\nFix the cause, then rerun the same command with --resume.", file=sys.stderr)
        return 2 if stopped.startswith("stream") else 1
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    probe = sub.add_parser("probe", help="Print device info and check the sample rate; transmits nothing")
    probe.add_argument("--device", required=True, help='UHD args, e.g. "addr=192.168.10.2"')
    probe.add_argument("--channel", type=int, default=0)
    probe.add_argument("--bundle", help="Check the bundle's sample rate")
    probe.add_argument("--rate", type=float)
    probe.add_argument("--output", help="Also write the probe report as JSON")
    cap = sub.add_parser("capture", help="Timed TX burst + RX capture for one or more TX gains, or a whole dataset")
    cap.add_argument("--bundle", required=True, help="A bundle, or a dataset directory (dataset.json + part_*/)")
    cap.add_argument("--resume", action="store_true",
                     help="Dataset only: continue an interrupted capture in --output with the same settings")
    cap.add_argument("--device", required=True)
    cap.add_argument("--freq", type=float, required=True)
    cap.add_argument("--tx-gain", required=True, help="dB; a comma list sweeps TX gain in one session")
    cap.add_argument("--rx-gain", type=float, required=True)
    cap.add_argument("--attenuation-db", type=float, help="Measured attenuation between the ports (>= 40)")
    cap.add_argument("--output", required=True)
    cap.add_argument("--channel", type=int, default=0)
    cap.add_argument("--tx-antenna", default="TX/RX0")
    cap.add_argument("--rx-antenna", default="RX1")
    cap.add_argument("--lo-offset", type=float, default=0.0)
    cap.add_argument("--lead-s", type=float, default=0.02, help="Noise-only RX time before the burst")
    cap.add_argument("--tail-s", type=float, default=0.02)
    cap.add_argument("--note", default="", help="Cables, attenuator model, anything about the setup")
    cap.add_argument("--allow-non-x410", action="store_true")
    args = p.parse_args(argv)
    return cmd_probe(args) if args.command == "probe" else cmd_capture(args)


if __name__ == "__main__":
    raise SystemExit(main())
