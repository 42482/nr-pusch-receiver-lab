"""Native-rate OFDM framing and synchronization for X410 cabled loopback (numpy only).

This module is copied next to the UHD capture tool on the radio host, so it must
import nothing but numpy and must stay Python 3.7 compatible.

Waveform (per frame): two identical band-limited preamble halves (M samples each,
no CP), then one 14-symbol PUSCH slot with 3GPP normal CP scaled to the FFT size.
Frame 0 uses a different preamble (the marker), so frame numbers are unambiguous.
The 48 PUSCH subcarriers are placed at FFT bins (k - 24 + offset) mod M, so the
grid can be moved away from DC (LO leakage, RX DC correction). FFTs are unitary,
so a frequency-domain grid round-trips exactly and per-RE noise variance equals
per-sample complex noise variance for white noise.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json

import numpy as np

SCHEMA = 2
MARKER_SEED_OFFSET = 1  # frame 0 carries a different preamble: no whole-frame ambiguity


@dataclass(frozen=True)
class Layout:
    fft_size: int = 256
    subcarrier_spacing_hz: float = 15e3
    num_subcarriers: int = 48
    offset_bins: int = 32
    num_symbols: int = 14

    def validate(self):
        m, k = self.fft_size, self.num_subcarriers
        if m < 128 or m & (m - 1):
            raise ValueError("fft_size must be a power of two >= 128 (integer 3GPP CP lengths)")
        if self.num_symbols != 14:
            raise ValueError("Only one 14-symbol slot per frame is supported")
        low, high = -(k // 2) + self.offset_bins, k - k // 2 - 1 + self.offset_bins
        if low <= 0 <= high:
            raise ValueError("offset_bins must move every PUSCH subcarrier off DC")
        if max(abs(low), abs(high)) > 0.6 * (m // 2):
            raise ValueError("Grid extends beyond 60% of Nyquist; increase fft_size or reduce offset_bins")
        return self

    @property
    def sample_rate_hz(self):
        return self.fft_size * self.subcarrier_spacing_hz

    @property
    def cp_samples(self):
        # Normal CP, 15 kHz: 160 (first symbol of each 0.5 ms) / 144 samples at 2048-FFT.
        scale = self.fft_size // 128
        return tuple((10 if l in (0, 7) else 9) * scale for l in range(self.num_symbols))

    @property
    def slot_samples(self):
        return self.num_symbols * self.fft_size + sum(self.cp_samples)

    @property
    def preamble_samples(self):
        return 2 * self.fft_size

    @property
    def frame_samples(self):
        return self.preamble_samples + self.slot_samples

    @property
    def bins(self):
        k = np.arange(self.num_subcarriers)
        return (k - self.num_subcarriers // 2 + self.offset_bins) % self.fft_size

    def to_json(self):
        value = asdict(self)
        value.update(sample_rate_hz=self.sample_rate_hz, cp_samples=list(self.cp_samples),
                     slot_samples=self.slot_samples, frame_samples=self.frame_samples)
        return value

    @classmethod
    def from_json(cls, value):
        return cls(**{name: value[name] for name in
                      ("fft_size", "subcarrier_spacing_hz", "num_subcarriers", "offset_bins", "num_symbols")}).validate()


def _ifft(bins_values, layout):
    full = np.zeros(bins_values.shape[:-1] + (layout.fft_size,), dtype=np.complex128)
    full[..., layout.bins] = bins_values
    return np.fft.ifft(full, axis=-1) * np.sqrt(layout.fft_size)


def _fft(samples, layout):
    return (np.fft.fft(samples, axis=-1) / np.sqrt(layout.fft_size))[..., layout.bins]


def make_preamble(layout, seed=410):
    """Unit-power QPSK on the PUSCH bins; returns (frequency values [K], time samples [2M])."""
    rng = np.random.default_rng(seed)
    freq = (rng.choice([-1.0, 1.0], layout.num_subcarriers)
            + 1j * rng.choice([-1.0, 1.0], layout.num_subcarriers)) / np.sqrt(2)
    freq = freq.astype(np.complex64)
    return freq, preamble_template(freq, layout)


def preamble_template(preamble_freq, layout):
    half = _ifft(np.asarray(preamble_freq, dtype=np.complex128), layout)
    return np.tile(half, 2).astype(np.complex64)


def modulate_slot(grid, layout):
    """grid [..., 14, K] -> time samples [..., slot_samples] with per-symbol CP."""
    grid = np.asarray(grid)
    if grid.shape[-2:] != (layout.num_symbols, layout.num_subcarriers):
        raise ValueError(f"Grid shape {grid.shape} does not match the layout")
    symbols = _ifft(grid, layout)
    parts = []
    for l, cp in enumerate(layout.cp_samples):
        parts += [symbols[..., l, layout.fft_size - cp:], symbols[..., l, :]]
    return np.concatenate(parts, axis=-1).astype(np.complex64)


def build_burst(grids, layout, preamble_time, marker_time, rms_dbfs=-20.0, guard_s=1e-3):
    """Frames [preamble | slot] x N (frame 0: marker preamble) between zero guards, at a target RMS level."""
    slots = modulate_slot(grids, layout)
    pre = np.array(np.broadcast_to(preamble_time, (len(slots), layout.preamble_samples)))
    pre[0] = marker_time
    frames = np.concatenate([pre, slots], axis=-1)
    body = frames.reshape(-1)
    scale = 10 ** (rms_dbfs / 20) / np.sqrt(np.mean(np.abs(body) ** 2))
    if scale * np.max(np.abs(body)) >= 0.9:
        raise ValueError("Requested RMS level would push peaks above 0.9 full scale")
    guard = np.zeros(int(round(guard_s * layout.sample_rate_hz)), dtype=np.complex64)
    burst = np.concatenate([guard, (scale * body).astype(np.complex64), guard])
    info = {"scale": float(scale), "guard_samples": int(len(guard)), "num_frames": int(len(slots)),
            "rms_dbfs": float(rms_dbfs), "peak_fs": float(scale * np.max(np.abs(body)))}
    return np.ascontiguousarray(burst), info


def sha256_array(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


# ---------------------------------------------------------------- receive side

class SyncError(RuntimeError):
    """The capture cannot be trusted for frame-to-label association."""


def _correlate(capture, template):
    n = len(capture) + len(template) - 1
    size = 1 << (n - 1).bit_length()
    corr = np.fft.ifft(np.fft.fft(capture, size) * np.conj(np.fft.fft(template, size)))
    return corr[:len(capture) - len(template) + 1]


def preamble_metric(capture, preamble_time, layout):
    """Non-coherent two-half preamble metric in [0, 1] for every start index.

    Each half is correlated on its own and the magnitudes are added, so a carrier
    offset that rotates one half against the other does not cancel the peak.
    """
    m = layout.fft_size
    capture = np.asarray(capture, dtype=np.complex128)
    half = np.asarray(preamble_time[:m], dtype=np.complex128)
    c = np.abs(_correlate(capture, half))
    n = len(capture) - 2 * m + 1
    if n <= 0:
        raise SyncError("Capture is shorter than one preamble")
    energy = np.convolve(np.abs(capture) ** 2, np.ones(2 * m), mode="valid")[:n]
    floor = max(1e-3 * float(np.median(energy)), 1e-30)
    reference = np.sum(np.abs(half) ** 2)
    return (c[:n] + c[m:m + n]) / np.sqrt(2 * reference * np.maximum(energy, floor))


def locate_frames(metric, marker_metric, layout, frames_in, expected_start):
    """Start of the sample-locked comb: marker at frame 0, base preamble at frames 1..frames_in-1.

    TX and RX share one device clock, so frame k starts exactly k*frame_samples after
    frame 0. The search stays within half a frame of the scheduled start; the marker
    makes a whole-frame slip score low even if the schedule were off.
    """
    period = layout.frame_samples
    search = period // 2 - 1
    lo = max(0, int(expected_start) - search)
    hi = min(len(metric) - 1 - (frames_in - 1) * period, int(expected_start) + search)
    if hi < lo:
        raise SyncError("Capture is too short for the scheduled burst")
    candidates = np.arange(lo, hi + 1)
    score = marker_metric[candidates].astype(np.float64)
    for offset in np.arange(1, frames_in) * period:
        score += metric[candidates + offset]
    best = int(np.argmax(score))
    start = int(candidates[best])
    return start, float(score[best] / frames_in), start in (lo, hi)


def estimate_cfo(capture, starts, layout, rate_hz):
    m = layout.fft_size
    total = 0j
    for s in starts:
        a, b = _fft(capture[s:s + m], layout), _fft(capture[s + m:s + 2 * m], layout)
        total += np.vdot(a, b)
    return float(np.angle(total) * rate_hz / (2 * np.pi * m))


def derotate(capture, cfo_hz, rate_hz):
    n = np.arange(len(capture))
    return (capture * np.exp(-2j * np.pi * cfo_hz * n / rate_hz)).astype(np.complex64)


def preamble_response(capture, starts, layout, preamble_freq, marker_freq):
    """Per-frame, per-bin preamble response (two halves averaged) divided by the known symbols."""
    m = layout.fft_size
    out = np.empty((len(starts), layout.num_subcarriers), dtype=np.complex128)
    for i, s in enumerate(starts):
        known = marker_freq if i == 0 else preamble_freq
        out[i] = 0.5 * (_fft(capture[s:s + m], layout) + _fft(capture[s + m:s + 2 * m], layout)) / known
    return out


def noise_per_re(noise_samples, layout):
    """Mean |FFT|^2 over the PUSCH bins of noise-only M-sample blocks (raw capture scale)."""
    m = layout.fft_size
    blocks = len(noise_samples) // m
    if blocks < 16:
        raise SyncError("Too few noise-only samples before the burst")
    x = np.asarray(noise_samples[:blocks * m], dtype=np.complex128).reshape(blocks, m)
    x = x - x.mean()
    return float(np.mean(np.abs(_fft(x, layout)) ** 2))


def demodulate(capture, starts, layout, backoff=None):
    """Slots after each preamble -> grids [N, 14, K]; window advanced into the CP, phase ramp removed."""
    m, cps = layout.fft_size, layout.cp_samples
    if backoff is None:
        backoff = min(cps) // 4
    ramp = np.exp(2j * np.pi * layout.bins * backoff / m)
    grids = np.empty((len(starts), layout.num_symbols, layout.num_subcarriers), dtype=np.complex64)
    for i, s in enumerate(starts):
        pos = int(s) + layout.preamble_samples
        for l, cp in enumerate(cps):
            first = pos + cp - backoff
            grids[i, l] = _fft(capture[first:first + m], layout) * ramp
            pos += cp + m
    return grids


def valid_length(capture_len, events, valid_samples=None):
    """Samples before the first RX stream break; nothing after it is on the sample-locked comb."""
    valid = capture_len if valid_samples is None else min(capture_len, int(valid_samples))
    for event in events:
        if event["kind"].startswith("rx_"):
            valid = min(valid, int(event["start_sample"]))
    return valid


def synchronize(capture, bundle_preambles, layout, num_frames, expected_start, noise_range,
                events=(), valid_samples=None, max_cfo_hz=2000.0, max_concentration=8.0):
    """Receive front end for one capture -> (grids, noise_var, starts, metrics, usable, quality).

    bundle_preambles = (preamble_freq, preamble_time, marker_freq, marker_time).
    Frame usability depends only on the comb being trustworthy and on where the RX
    stream broke, never on a frame's own metric (dropping weak frames biases BLER).
    Raises SyncError when frames cannot be tied to their labels.
    """
    preamble_freq, preamble_time, marker_freq, marker_time = bundle_preambles
    period, rate = layout.frame_samples, layout.sample_rate_hz
    full = np.asarray(capture, dtype=np.complex64).reshape(-1)
    valid = valid_length(len(full), events, valid_samples)
    x = full[:valid]
    n0, n1 = int(noise_range[0]), int(noise_range[1])
    if n1 > valid or n1 - n0 < 16 * layout.fft_size + layout.preamble_samples:
        raise SyncError("Too few noise-only samples before the burst")
    # Coarse DC removal before correlating (TX LO leakage + RX offset); the burst itself has zero mean.
    span = x[int(expected_start):int(expected_start) + num_frames * period]
    dc0 = complex(np.mean(span)) if len(span) else 0j
    x = x - np.complex64(dc0)
    metric = preamble_metric(x, preamble_time, layout)
    marker_metric = preamble_metric(x, marker_time, layout)
    floor = metric[n0:n1 - layout.preamble_samples]
    floor_mean, floor_std = float(np.mean(floor)), float(np.std(floor))
    frames_in = min(num_frames, (valid - int(expected_start)) // period)
    if frames_in < 1:
        raise SyncError("No complete frame before the end of valid samples")
    start, comb, at_edge = locate_frames(metric, marker_metric, layout, frames_in, expected_start)
    starts = start + np.arange(num_frames) * period
    threshold = max(floor_mean + 8 * floor_std / np.sqrt(frames_in), 2 * floor_mean)
    slip = max(floor_mean + 4 * floor_std, 0.5 * comb)
    before = float(metric[start - period]) if start >= period else None
    last = start + num_frames * period
    after = float(metric[last]) if last < len(metric) else None  # unknown when the stream broke early
    quality = {"first_frame_sample": int(start), "latency_samples": int(start) - int(expected_start),
               "valid_samples": int(valid), "frames_in_search": int(frames_in),
               "comb_metric": comb, "comb_threshold": threshold, "marker_metric": float(marker_metric[start]),
               "noise_metric_mean": floor_mean, "noise_metric_std": floor_std,
               "metric_before_first": before, "metric_after_last": after, "frames": int(num_frames)}
    if comb < threshold:
        raise SyncError(f"No preamble comb above the noise floor (metric {comb:.3f} < {threshold:.3f})")
    if at_edge:
        raise SyncError("Best comb sits on the search-window edge; the burst is not where it was scheduled")
    if marker_metric[start] < slip:
        raise SyncError("First-frame marker not found at the comb start: frame numbers are not trustworthy")
    # The marker must answer its own template far better than the base one, and frame 1 the reverse
    # (spurs and tones answer both alike).
    quality["marker_vs_base_frame0"] = float(marker_metric[start] / max(metric[start], 1e-12))
    if marker_metric[start] < 2 * metric[start]:
        raise SyncError("Frame 0 does not look like the marker preamble (tone/spur or wrong burst)")
    if frames_in > 1:
        quality["base_vs_marker_frame1"] = float(metric[start + period] / max(marker_metric[start + period], 1e-12))
        if metric[start + period] < 2 * marker_metric[start + period]:
            raise SyncError("Frame 1 does not look like the base preamble (tone/spur or wrong burst)")
    if (before is not None and before > slip) or (after is not None and after > slip):
        raise SyncError("A preamble lies one period outside the comb: frames would be paired with wrong labels")
    usable = (starts + period) <= valid
    good = starts[usable]
    dc = complex(np.mean(x[good[0]:good[-1] + period]))
    x = x - np.complex64(dc)
    cfo = estimate_cfo(x, good, layout, rate)
    corrected = derotate(x, cfo, rate)
    response = preamble_response(corrected, starts[usable], layout, preamble_freq, marker_freq)
    per_bin = np.mean(np.abs(response) ** 2, axis=0)
    concentration = float(per_bin.max() / per_bin.mean())
    quality["spectral_concentration"] = concentration
    if concentration > max_concentration:
        raise SyncError(f"Preamble energy sits in few subcarriers (max/mean {concentration:.1f}): a tone or spur, "
                        "not the burst")
    gains = np.ones(num_frames, dtype=np.complex128)
    gains[usable] = response.mean(axis=1)
    magnitude = float(np.mean(np.abs(gains[usable])))
    if not np.isfinite(magnitude) or magnitude <= 0:
        raise SyncError("Preamble gain is zero or not finite")
    noise_raw = noise_per_re(corrected[n0:n1], layout)
    if not np.isfinite(noise_raw) or noise_raw <= 0:
        raise SyncError("Noise estimate is zero or not finite")
    padded = np.zeros(len(full), dtype=np.complex64)
    padded[:valid] = corrected
    grids = demodulate(padded, starts, layout)
    # Canonical scale for neural receivers: average |h| = 1, per-frame phase removed.
    phase = np.where(usable, np.exp(1j * np.angle(gains)), 1.0)
    grids = (grids / (magnitude * phase)[:, None, None]).astype(np.complex64)
    grids[~usable] = 0
    noise = noise_raw / magnitude ** 2
    power = float(np.mean(np.abs(response) ** 2) - noise_raw / 2)
    quality.update({
        "dc_relative": float(abs(dc0 + dc) / (magnitude * np.sqrt(layout.num_subcarriers / layout.fft_size))),
        "cfo_hz": cfo, "cfo_out_of_range": bool(abs(cfo) > max_cfo_hz), "gain_magnitude": magnitude,
        "gain_magnitude_spread": float(np.std(np.abs(gains[usable])) / magnitude),
        "noise_per_re_raw": noise_raw, "noise_per_re": noise,
        "es_n0_db_estimate": float(10 * np.log10(magnitude ** 2 / noise_raw)),
        "es_n0_db_power": float(10 * np.log10(max(power, 1e-30) / noise_raw)),
        "usable_frames": int(usable.sum())})
    metrics = np.where(usable, metric[np.minimum(starts, len(metric) - 1)], np.nan)
    metrics[0] = marker_metric[start]
    return grids, noise, starts, metrics, usable, quality


def save_json(path, value):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def load_json(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)
