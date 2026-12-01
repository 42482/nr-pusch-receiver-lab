"""X410 loopback tooling without hardware: DSP round trip, a fake UHD device, decode with B0."""

import enum
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest

import numpy as np

from fm_receiver.hardware import x410_dsp as dsp
from fm_receiver.hardware import x410_uhd
from fm_receiver.runtime import prepare_cache

ROOT = Path(__file__).resolve().parents[1]
prepare_cache(ROOT)


def fake_uhd(latency=29, gain=0.03 * np.exp(0.7j), noise_std=2e-5, overflow_at=None, tx_events=(), stale_ack=False,
             late_stale_ack=False):
    """Mimics the UHD 4.x Python calls x410_uhd makes; TX samples loop back to RX after `latency`."""
    uhd = types.ModuleType("uhd")
    t_base = time.time()

    class TimeSpec:
        def __init__(self, secs=0.0):
            self.secs = float(secs)

        def get_real_secs(self):
            return self.secs

    class StreamMode(enum.Enum):
        num_done = 1

    class RXMetadataErrorCode(enum.Enum):
        none = 0
        timeout = 1
        overflow = 8

    class TXMetadataEventCode(enum.Enum):
        burst_ack = 1
        underflow = 2
        time_error = 8

    class StreamCMD:
        def __init__(self, mode):
            self.mode, self.num_samps, self.stream_now, self.time_spec = mode, 0, True, TimeSpec()

    class RXMetadata:
        def __init__(self):
            self.error_code, self.has_time_spec, self.time_spec = RXMetadataErrorCode.none, False, TimeSpec()
            self.end_of_burst = False

        def strerror(self):
            return str(self.error_code)

    class TXMetadata:
        def __init__(self):
            self.start_of_burst = self.end_of_burst = self.has_time_spec = False
            self.time_spec = TimeSpec()

    class TXAsyncMetadata:
        event_code, has_time_spec, time_spec = None, False, TimeSpec()

    class TuneRequest:
        def __init__(self, freq, lo_off=0.0):
            self.target_freq, self.lo_off = freq, lo_off

    class StreamArgs:
        def __init__(self, cpu, otw):
            self.cpu_format, self.otw_format, self.channels = cpu, otw, []

    class Sensor:
        def to_pp_string(self):
            return "lo_locked: true"

    class Link:
        """Shared state: TX writes, RX reads once the TX burst is complete."""
        def __init__(self, rate):
            self.rate, self.tx, self.tx_time, self.done = rate, [], None, threading.Event()
            self.cmd = None
            self.async_events = [(TXMetadataEventCode.burst_ack, None)] if stale_ack else []

    class TxStream:
        def __init__(self, link):
            self.link = link

        def get_max_num_samps(self):
            return 2000

        def send(self, samples, md, timeout=0.1):
            assert samples.ndim == 2 and samples.shape[0] == 1 and samples.dtype == np.complex64
            if md.start_of_burst:
                self.link.tx, self.link.tx_time = [], md.time_spec.get_real_secs()
                self.link.done.clear()
            self.link.tx.append(samples[0].copy())
            if md.end_of_burst:
                assert not md.start_of_burst
                stale = [(TXMetadataEventCode.burst_ack, 0.001)] if late_stale_ack else []
                self.link.async_events += stale + [(e, None) for e in tx_events] + [
                    (TXMetadataEventCode.burst_ack, self.link.tx_time + 0.01)]
                self.link.done.set()
            return samples.shape[1]

        def recv_async_msg(self, md, timeout=0.1):
            if not self.link.async_events:
                time.sleep(min(timeout, 0.01))
                return False
            md.event_code, when = self.link.async_events.pop(0)
            md.has_time_spec = when is not None
            md.time_spec = TimeSpec(when or 0.0)
            return True

    class RxStream:
        def __init__(self, link):
            self.link, self.data, self.pos, self.overflowed = link, None, 0, False

        def get_max_num_samps(self):
            return 1500

        def issue_stream_cmd(self, cmd):
            assert cmd.mode == StreamMode.num_done and not cmd.stream_now
            self.link.cmd, self.data, self.pos, self.overflowed = cmd, None, 0, False
            self.link.done.clear()

        def _build(self):
            link, cmd = self.link, self.link.cmd
            tx = np.concatenate(link.tx)
            out = np.zeros(cmd.num_samps, np.complex128)
            start = int(round((link.tx_time - cmd.time_spec.get_real_secs()) * link.rate)) + latency
            out[start:start + len(tx)] = gain * tx[:max(0, len(out) - start)]
            rng = np.random.default_rng(3)
            out += noise_std * (rng.standard_normal(len(out)) + 1j * rng.standard_normal(len(out)))
            if overflow_at is not None:  # 300 samples lost in the transport
                out = np.concatenate([out[:overflow_at], out[overflow_at + 300:], np.zeros(300)])
            self.data = out.astype(np.complex64)

        def recv(self, buf, md, timeout=0.1):
            md.has_time_spec = False
            if self.link.cmd is None or (self.data is not None and self.pos >= len(self.data)):
                time.sleep(min(timeout, 0.01))
                md.error_code = RXMetadataErrorCode.timeout
                return 0
            if self.data is None:
                if not self.link.done.wait(min(timeout, 0.05)):
                    md.error_code = RXMetadataErrorCode.timeout
                    return 0
                self._build()
            if overflow_at is not None and not self.overflowed and self.pos >= overflow_at:
                self.overflowed = True
                md.error_code = RXMetadataErrorCode.overflow
                return 0
            md.error_code = RXMetadataErrorCode.none
            if self.pos == 0:
                md.has_time_spec, md.time_spec = True, self.link.cmd.time_spec
            limit = buf.shape[1] if overflow_at is None or self.overflowed else min(buf.shape[1], overflow_at - self.pos)
            n = min(limit, len(self.data) - self.pos)
            buf[0, :n] = self.data[self.pos:self.pos + n]
            self.pos += n
            return n

    class MultiUSRP:
        def __init__(self, args):
            self.args, self.rate, self.freq, self.gain = args, {}, {}, {}
            self.ant = {"tx": "TX/RX0", "rx": "RX1"}
            self.link = None

        def get_pp_string(self):
            return "Device: X400-Series Device\n  Mboard 0: x410"

        def get_mboard_name(self):
            return "x410"

        def get_master_clock_rate(self):
            return 245.76e6

        def get_tx_antennas(self, ch):
            return ["TX/RX0", "CAL_LOOPBACK"]

        def get_rx_antennas(self, ch):
            return ["TX/RX0", "RX1", "CAL_LOOPBACK"]

        def set_tx_antenna(self, a, ch):
            self.ant["tx"] = a

        def set_rx_antenna(self, a, ch):
            self.ant["rx"] = a

        def get_tx_antenna(self, ch):
            return self.ant["tx"]

        def get_rx_antenna(self, ch):
            return self.ant["rx"]

        def set_tx_rate(self, r, ch):
            self.rate["tx"] = 245.76e6 / round(245.76e6 / r)

        def set_rx_rate(self, r, ch):
            self.rate["rx"] = 245.76e6 / round(245.76e6 / r)

        def get_tx_rate(self, ch):
            return self.rate["tx"]

        def get_rx_rate(self, ch):
            return self.rate["rx"]

        def set_tx_freq(self, tune, ch):
            self.freq["tx"] = tune.target_freq
            return "tune ok"

        def set_rx_freq(self, tune, ch):
            self.freq["rx"] = tune.target_freq
            return "tune ok"

        def get_tx_freq(self, ch):
            return self.freq["tx"]

        def get_rx_freq(self, ch):
            return self.freq["rx"]

        def set_tx_gain(self, g, ch):
            self.gain["tx"] = g

        def set_rx_gain(self, g, ch):
            self.gain["rx"] = g

        def get_tx_gain(self, ch):
            return self.gain["tx"]

        def get_rx_gain(self, ch):
            return self.gain["rx"]

        def get_rx_sensor_names(self, ch):
            return ["lo_locked"]

        def get_tx_sensor_names(self, ch):
            return ["lo_locked"]

        def get_rx_sensor(self, name, ch):
            return Sensor()

        def get_tx_sensor(self, name, ch):
            return Sensor()

        def get_mboard_sensor_names(self, mb):
            return []

        def _link(self):
            if self.link is None:
                self.link = Link(self.rate["rx"])
            return self.link

        def get_tx_stream(self, args):
            return TxStream(self._link())

        def get_rx_stream(self, args):
            return RxStream(self._link())

        def set_time_now(self, spec):
            nonlocal t_base
            t_base = time.time() - spec.get_real_secs()

        def get_time_now(self):
            return TimeSpec(time.time() - t_base)

    uhd.usrp = types.SimpleNamespace(MultiUSRP=MultiUSRP, StreamArgs=StreamArgs)
    uhd.types = types.SimpleNamespace(
        TimeSpec=TimeSpec, StreamMode=StreamMode, StreamCMD=StreamCMD, RXMetadata=RXMetadata,
        RXMetadataErrorCode=RXMetadataErrorCode, TXMetadata=TXMetadata, TXAsyncMetadata=TXAsyncMetadata,
        TXMetadataEventCode=TXMetadataEventCode, TuneRequest=TuneRequest)
    uhd.get_version_string = lambda: "fake-4.x"
    return uhd


class X410DspTests(unittest.TestCase):
    def test_layout_and_round_trip(self):
        layout = dsp.Layout().validate()
        self.assertEqual(layout.sample_rate_hz, 3.84e6)
        self.assertEqual(layout.slot_samples, 3840)  # 1 ms slot
        self.assertNotIn(0, set(layout.bins.tolist()))
        rng = np.random.default_rng(0)
        grid = (rng.standard_normal((3, 14, 48)) + 1j * rng.standard_normal((3, 14, 48))).astype(np.complex64)
        _, pre = dsp.make_preamble(layout)
        _, marker = dsp.make_preamble(layout, 411)
        burst, info = dsp.build_burst(grid, layout, pre, marker)
        starts = info["guard_samples"] + np.arange(3) * layout.frame_samples
        np.testing.assert_allclose(dsp.demodulate(burst / info["scale"], starts, layout), grid, atol=1e-4)
        with self.assertRaises(ValueError):
            dsp.Layout(offset_bins=0).validate()  # PUSCH on DC
        with self.assertRaises(ValueError):
            dsp.Layout(fft_size=128, offset_bins=32).validate()  # beyond 60% of Nyquist


class X410FakeDeviceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(dir=ROOT.parent)
        cls.bundle = Path(cls.tmp.name) / "bundle"
        subprocess.run([sys.executable, str(ROOT / "scripts/x410_capture.py"), "generate",
                        "--output", str(cls.bundle), "--frames", "16"], check=True, capture_output=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def capture(self, name, gains="0", **fake):
        out = Path(self.tmp.name) / name
        original = x410_uhd._uhd
        x410_uhd._uhd = lambda: fake_uhd(**fake)
        try:
            self.last_code = x410_uhd.main(["capture", "--bundle", str(self.bundle), "--device", "type=fake", "--freq", "2.4e9",
                           "--tx-gain", gains, "--rx-gain", "10", "--attenuation-db", "40", "--output", str(out),
                           "--lead-s", "0.01", "--tail-s", "0.01"])
        finally:
            x410_uhd._uhd = original
        return out

    def decode(self, capture, name, *extra, expect=0):
        out = Path(self.tmp.name) / name
        run = subprocess.run([sys.executable, str(ROOT / "scripts/x410_capture.py"), "decode", "--bundle",
                              str(self.bundle), "--capture", str(capture), "--output", str(out), *extra],
                             capture_output=True, text=True)
        self.assertEqual(run.returncode, expect, run.stderr[-2000:])
        return out, run.stdout

    def test_clean_capture_decodes(self):
        out = self.capture("clean")
        record = dsp.load_json(out / "capture" / "capture.json")
        self.assertEqual(record["events"], [])
        self.assertEqual(record["quick_check"]["status"], "ok")
        self.assertTrue(record["timing"]["tx_burst_ack"])
        self.assertEqual(record["quick_check"]["latency_samples"], 29)
        decoded, _ = self.decode(out / "capture", "clean_dec")
        report = dsp.load_json(decoded / "report.json")
        self.assertEqual(report["status"], "ok")
        self.assertGreater(report["label_coherence_median"], 0.9)
        self.assertEqual(report["receivers"]["b0"]["frames"], 16)
        self.assertEqual(report["receivers"]["b0"]["block_errors"], 0)

    def test_gain_sweep_writes_one_capture_per_gain(self):
        out = self.capture("sweep", gains="0,5")
        self.assertEqual(sorted(p.name for p in out.iterdir() if p.is_dir()), ["g00_tx0dB", "g01_tx5dB"])
        _, stdout = self.decode(out, "sweep_dec")
        self.assertIn("g01_tx5dB", stdout)

    def test_overflow_invalidates_later_frames(self):
        layout = dsp.Layout()
        lead = int(0.01 * layout.sample_rate_hz)
        guard = dsp.load_json(self.bundle / "waveform.json")["burst"]["guard_samples"]
        at = lead + guard + 29 + 10 * layout.frame_samples + 100  # inside frame 10
        out = self.capture("overflow", overflow_at=at)
        record = dsp.load_json(out / "capture" / "capture.json")
        self.assertEqual([e["kind"] for e in record["events"]], ["rx_overflow"])
        decoded, _ = self.decode(out / "capture", "overflow_dec")
        usable = np.load(decoded / "observations.npz")["usable"]
        self.assertEqual(usable.tolist(), [True] * 10 + [False] * 6)
        report = dsp.load_json(decoded / "report.json")
        self.assertEqual(report["receivers"]["b0"]["block_errors"], 0)

    def test_tx_underflow_is_refused_by_default(self):
        out = self.capture("underflow", gains="0,5", tx_events=(fake_uhd().types.TXMetadataEventCode.underflow,))
        self.assertEqual(self.last_code, 2)  # sweep stopped by stream events
        self.assertIn("stopped: stream events", (out / "summary.txt").read_text())
        out = self.capture("underflow1", tx_events=(fake_uhd().types.TXMetadataEventCode.underflow,))
        record = dsp.load_json(out / "capture" / "capture.json")
        self.assertIn("tx_underflow", [e["kind"] for e in record["events"]])
        decoded, _ = self.decode(out / "capture", "underflow_dec", expect=3)
        report = dsp.load_json(decoded / "report.json")
        self.assertEqual(report["status"], "refused_tx_events")
        self.assertIsNone(report["receivers"]["b0"]["bler"])

    def test_stale_ack_does_not_hide_this_capture(self):
        out = self.capture("stale", stale_ack=True, tx_events=(fake_uhd().types.TXMetadataEventCode.time_error,))
        record = dsp.load_json(out / "capture" / "capture.json")
        self.assertEqual(record["timing"]["stale_async_messages"], 1)
        self.assertIn("tx_time_error", [e["kind"] for e in record["events"]])

    def test_stale_ack_after_drain_is_ignored(self):
        out = self.capture("late_stale", late_stale_ack=True,
                           tx_events=(fake_uhd().types.TXMetadataEventCode.time_error,))
        record = dsp.load_json(out / "capture" / "capture.json")
        self.assertEqual(record["timing"]["stale_async_messages"], 1)
        self.assertIn("tx_time_error", [e["kind"] for e in record["events"]])
        self.assertTrue(record["timing"]["tx_burst_ack"])

    def test_single_tone_is_not_a_burst(self):
        layout = dsp.Layout()
        bundle = x410_uhd.load_bundle(self.bundle)
        meta = bundle["meta"]
        lead = 76800
        n = lead + len(bundle["burst"]) + 76800
        rng = np.random.default_rng(1)
        iq = 1e-4 * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
        k = np.arange(n)
        tone_bin = layout.bins[10]
        iq[lead:lead + len(bundle["burst"])] += 0.05 * np.exp(2j * np.pi * tone_bin * k[:len(bundle["burst"])] / 256)
        with self.assertRaises(dsp.SyncError):
            dsp.synchronize(iq.astype(np.complex64), bundle["preambles"], layout, meta["num_frames"],
                            lead + meta["burst"]["guard_samples"], (lead // 10, lead - lead // 10))

    def test_multitone_spur_is_not_a_burst(self):
        layout = dsp.Layout()
        bundle = x410_uhd.load_bundle(self.bundle)
        meta = bundle["meta"]
        lead, length = 76800, len(bundle["burst"])
        rng = np.random.default_rng(2)
        iq = 1e-4 * (rng.standard_normal(lead + length + lead) + 1j * rng.standard_normal(lead + length + lead))
        k = np.arange(length)
        for b in layout.bins[::6]:  # 8 equal in-band tones
            iq[lead:lead + length] += 0.02 * np.exp(2j * np.pi * (b * k / 256 + rng.random()))
        with self.assertRaises(dsp.SyncError):
            dsp.synchronize(iq.astype(np.complex64), bundle["preambles"], layout, meta["num_frames"],
                            lead + meta["burst"]["guard_samples"], (lead // 10, lead - lead // 10))

    def test_tampered_or_incomplete_bundle_is_rejected_before_hardware(self):
        import shutil
        broken = Path(self.tmp.name) / "broken_bundle"
        shutil.copytree(self.bundle, broken)
        (broken / "labels.npz").unlink()
        with self.assertRaises(SystemExit):
            x410_uhd.load_bundle(broken)
        shutil.copy2(self.bundle / "labels.npz", broken / "labels.npz")
        np.save(broken / "marker.npy", np.load(broken / "preamble.npy"))
        with self.assertRaises(SystemExit):
            x410_uhd.load_bundle(broken)

    def test_noise_only_capture_fails_sync(self):
        out = self.capture("noise", gain=0.0)
        record = dsp.load_json(out / "capture" / "capture.json")
        self.assertEqual(record["quick_check"]["status"], "sync_failed")
        self.assertEqual(self.last_code, 3)
        decoded, _ = self.decode(out / "capture", "noise_dec", expect=3)
        self.assertEqual(dsp.load_json(decoded / "report.json")["status"], "sync_failed")

    def test_burst_outside_window_is_never_paired_with_wrong_labels(self):
        sim = Path(self.tmp.name) / "slip"
        subprocess.run([sys.executable, str(ROOT / "scripts/x410_capture.py"), "selftest", "--bundle",
                        str(self.bundle), "--output", str(sim), "--delay-samples", "3100"],
                       check=True, capture_output=True)
        self.assertEqual(dsp.load_json(sim / "capture.json")["quick_check"]["status"], "sync_failed")
        decoded, _ = self.decode(sim, "slip_dec", expect=3)
        self.assertEqual(dsp.load_json(decoded / "report.json")["status"], "sync_failed")

    def test_capture_requires_attenuation(self):
        with self.assertRaises(SystemExit):
            x410_uhd.main(["capture", "--bundle", str(self.bundle), "--device", "x", "--freq", "2.4e9",
                           "--tx-gain", "0", "--rx-gain", "0", "--attenuation-db", "20", "--output", "unused"])


class X410DatasetTests(unittest.TestCase):
    """A dataset is several ordinary bundles with global frame ids, captured part by part and merged on decode."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(dir=ROOT.parent)
        cls.dataset = Path(cls.tmp.name) / "dataset"
        subprocess.run([sys.executable, str(ROOT / "scripts/x410_capture.py"), "generate", "--output", str(cls.dataset),
                        "--frames", "6", "--frames-per-burst", "3"], check=True, capture_output=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def capture(self, name, *extra, gains="0", **fake):
        original = x410_uhd._uhd
        x410_uhd._uhd = lambda: fake_uhd(**fake)
        try:
            return x410_uhd.main(["capture", "--bundle", str(self.dataset), "--device", "type=fake", "--freq", "2.4e9",
                                  "--tx-gain", gains, "--rx-gain", "10", "--attenuation-db", "40", "--output",
                                  str(Path(self.tmp.name) / name), "--lead-s", "0.01", "--tail-s", "0.01", *extra])
        finally:
            x410_uhd._uhd = original

    def decode(self, capture, name, expect=0):
        out = Path(self.tmp.name) / name
        run = subprocess.run([sys.executable, str(ROOT / "scripts/x410_capture.py"), "decode", "--bundle",
                              str(self.dataset), "--capture", str(capture), "--output", str(out)],
                             capture_output=True, text=True)
        self.assertEqual(run.returncode, expect, run.stderr[-2000:])
        return out

    def test_parts_carry_global_frame_ids_and_distinct_labels(self):
        manifest = x410_uhd.load_dataset(self.dataset)["manifest"]
        self.assertEqual((manifest["num_frames"], manifest["num_parts"]), (6, 2))
        self.assertEqual([p["dir"] for p in manifest["parts"]], ["part_000", "part_001"])
        with np.load(self.dataset / "labels.npz") as labels:
            tb = labels["tb_bits"]
            self.assertEqual(tb.shape, (6, 848))
            self.assertEqual(labels["part"].tolist(), [0, 0, 0, 1, 1, 1])
        self.assertEqual(len({row.tobytes() for row in tb}), 6)
        for index, part in enumerate(manifest["parts"]):
            bundle = x410_uhd.load_bundle(self.dataset / part["dir"])
            self.assertEqual(bundle["meta"]["dataset_part"]["first_frame"], 3 * index)
            with np.load(self.dataset / part["dir"] / "labels.npz") as labels:
                self.assertEqual(labels["frame_ids"].tolist(), list(range(3 * index, 3 * index + 3)))
                np.testing.assert_array_equal(labels["tb_bits"], tb[3 * index:3 * index + 3])

    def test_tampered_dataset_is_rejected(self):
        import shutil
        broken = Path(self.tmp.name) / "broken_dataset"
        shutil.copytree(self.dataset, broken)
        shutil.copy2(broken / "part_000" / "waveform.json", broken / "part_001" / "waveform.json")
        with self.assertRaises(SystemExit):
            x410_uhd.load_dataset(broken)

    def test_stopped_capture_resumes_and_decodes_into_one_set(self):
        underflow = (fake_uhd().types.TXMetadataEventCode.underflow,)
        self.assertEqual(self.capture("cap", tx_events=underflow), 2)
        cap = Path(self.tmp.name) / "cap"
        self.assertTrue((cap / "part_000" / "capture.json").exists())
        self.assertFalse((cap / "part_001").exists())  # stopped after the first unclean part
        with self.assertRaises(SystemExit):  # an existing capture is never overwritten silently
            self.capture("cap")
        with self.assertRaises(SystemExit):  # resuming with other settings would mix two link conditions
            self.capture("cap", "--resume", gains="5")
        self.assertEqual(self.capture("cap", "--resume"), 0)
        self.assertTrue((cap / "part_000.failed1" / "capture.json").exists())
        for part in ("part_000", "part_001"):
            record = dsp.load_json(cap / part / "capture.json")
            self.assertEqual(record["quick_check"]["status"], "ok")
        self.assertEqual(self.capture("cap", "--resume"), 0)  # nothing left to do
        decoded = self.decode(cap, "cap_dec")
        with np.load(decoded / "observations.npz") as obs:
            self.assertEqual(obs["y"].shape, (6, 14, 48))
            self.assertEqual(obs["frame_ids"].tolist(), list(range(6)))
            self.assertTrue(obs["usable"].all())
        summary = dsp.load_json(decoded / "summary.json")
        self.assertEqual((summary["parts_ok"], summary["usable_frames"]), (2, 6))
        self.assertEqual(summary["receivers"]["b0"]["frames"], 6)
        self.assertEqual(summary["receivers"]["b0"]["block_errors"], 0)

    def test_unclean_part_is_left_out_of_the_merged_set(self):
        underflow = (fake_uhd().types.TXMetadataEventCode.underflow,)
        self.assertEqual(self.capture("cap_unclean", tx_events=underflow), 2)  # part_000 not clean, run stopped
        decoded = self.decode(Path(self.tmp.name) / "cap_unclean", "cap_unclean_dec", expect=3)
        summary = dsp.load_json(decoded / "summary.json")
        self.assertTrue(summary["parts"][0]["status"].startswith("invalid: not clean at capture"))
        self.assertEqual(summary["usable_frames"], 0)

    def test_damaged_or_foreign_parts_are_recaptured_and_never_merged(self):
        import shutil
        self.assertEqual(self.capture("cap_a"), 0)
        self.assertEqual(self.capture("cap_b", gains="5"), 0)
        a, b = Path(self.tmp.name) / "cap_a", Path(self.tmp.name) / "cap_b"
        # A part from another session (other TX gain) is not part of this capture.
        shutil.rmtree(a / "part_001")
        shutil.copytree(b / "part_001", a / "part_001")
        summary = dsp.load_json(self.decode(a, "cap_a_dec") / "summary.json")
        self.assertEqual(summary["parts"][1]["status"], "invalid: captured in another session (other link settings)")
        self.assertEqual(summary["usable_frames"], 3)
        # A part whose IQ is gone is recaptured by --resume, not counted as done.
        (a / "part_000" / "rx_iq.npy").unlink()
        self.assertEqual(self.capture("cap_a", "--resume"), 0)
        self.assertTrue((a / "part_000.failed1").exists() and (a / "part_001.failed1").exists())
        summary = dsp.load_json(self.decode(a, "cap_a_dec2") / "summary.json")
        self.assertEqual((summary["parts_ok"], summary["usable_frames"]), (2, 6))

    def test_single_bundle_without_frames_per_burst(self):
        out = Path(self.tmp.name) / "long_bundle"
        subprocess.run([sys.executable, str(ROOT / "scripts/x410_capture.py"), "generate", "--output", str(out),
                        "--frames", "5"], check=True, capture_output=True)
        self.assertTrue((out / "waveform.json").exists())
        self.assertFalse((out / "dataset.json").exists())

    def test_selftest_dataset_with_a_missing_part(self):
        import shutil
        sim = Path(self.tmp.name) / "sim"
        subprocess.run([sys.executable, str(ROOT / "scripts/x410_capture.py"), "selftest", "--bundle",
                        str(self.dataset), "--output", str(sim)], check=True, capture_output=True)
        shutil.rmtree(sim / "part_001")
        decoded = self.decode(sim, "sim_dec")
        summary = dsp.load_json(decoded / "summary.json")
        self.assertEqual(summary["parts_missing"], ["part_001"])
        self.assertEqual(summary["usable_frames"], 3)
        with np.load(decoded / "observations.npz") as obs:
            self.assertEqual(obs["usable"].tolist(), [True] * 3 + [False] * 3)
            self.assertEqual(obs["part"].tolist(), [0, 0, 0, -1, -1, -1])


if __name__ == "__main__":
    unittest.main()
