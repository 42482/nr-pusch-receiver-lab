"""Frequency-domain channel application; noise power is per complex sample."""

from dataclasses import asdict, dataclass
import hashlib
import math
import torch
from sionna.phy.constants import SPEED_OF_LIGHT
from sionna.phy.channel import AWGN, ApplyOFDMChannel, GenerateOFDMChannel
from sionna.phy.channel.tr38901 import TDL
from sionna.phy.utils import complex_normal, rand

from .config.schema import MOBILITY_CHANNELS, TDLConfig

AWGN_MU_RULE = "unit-modulus negative-sign DFT first U columns; [1,1] for (2,1)"
MU_TDL_NORMALIZATION = "per frame and UE, mean over antennas and OFDM grid"
_MU_TDL_SCENARIOS = ("tdl-a", "double-tdl", "tdl-c300", *MOBILITY_CHANNELS)
_STREAMS_PER_FRAME = 4
_TDL_NUM_SINUSOIDS = 20


@dataclass(frozen=True)
class DoubleTDLLink:
    profile: str
    delay_spread_s: float
    doppler_hz: float
    carrier_frequency_hz: float = 3.5e9
    spec_version: str = "19.2"
    normalize: bool = True

    @property
    def speed_mps(self):
        return self.doppler_hz * SPEED_OF_LIGHT / self.carrier_frequency_hz


DOUBLE_TDL = (DoubleTDLLink("B", 100e-9, 400.), DoubleTDLLink("C", 300e-9, 100.))
TDL_C300 = TDLConfig(delay_spread_s=300e-9, carrier_frequency_hz=3.5e9, speed_mps=3.0)
MOBILITY_SPEEDS = {"tdl-a-mob": (0., 40.), "tdl-a-fast": (30., 30.)}
MOBILITY_TDL = TDLConfig(delay_spread_s=100e-9, carrier_frequency_hz=3.5e9)


def mobility_identity(scenarios):
    return {
        scenario: {
            "profile": "A", "delay_spread_s": MOBILITY_TDL.delay_spread_s,
            "carrier_frequency_hz": MOBILITY_TDL.carrier_frequency_hz,
            "spec_version": MOBILITY_TDL.spec_version, "num_sinusoids": _TDL_NUM_SINUSOIDS,
            "min_speed_mps": low, "max_speed_mps": high,
            "speed_distribution": "fixed" if low == high else "uniform",
            "granularity": "per frame and UE link, shared by all antennas, taps and OFDM symbols",
            "stream": {"formula": "(little-endian SHA256(decimal data seed) first 8 bytes + "
                                  "streams_per_frame * frame_id + 2 + ue_index) modulo 2**64",
                       "streams_per_frame": _STREAMS_PER_FRAME, "draw": "Sionna 2.2.0 TDL first float32 draw"},
            "normalization": MU_TDL_NORMALIZATION,
            "record": "speed_mps[B,U], NaN on other channels in mixed training shards",
        }
        for scenario, (low, high) in MOBILITY_SPEEDS.items() if scenario in scenarios
    }


def mu_channel_identity(config, users, *, scenarios=()):
    identity = {
        "awgn_mu_h": AWGN_MU_RULE,
        "tdl_a": {"profile": "A", **asdict(config)},
        "double_tdl": [{**asdict(link), "speed_mps": link.speed_mps} for link in DOUBLE_TDL[:users]],
        "tdl_num_sinusoids": _TDL_NUM_SINUSOIDS,
        "tdl_normalization": MU_TDL_NORMALIZATION,
        "tdl_spatial_correlation": None,
        "noise": "per RX complex sample, N0=10**(-Es/N0_dB/10); passthrough uses receiver_noise_floor",
        "seed_strategy": {
            "formula": "(little-endian SHA256(decimal data seed) first 8 bytes + streams_per_frame * frame_id + stream) modulo 2**64",
            "streams_per_frame": _STREAMS_PER_FRAME,
            "stream_order": ["payload", "noise", "TDL UE0", "TDL UE1"],
            "test_data_seed": "point seed_base + channel index * channel_seed_stride + SNR index",
            "training_data_seed": "split seed base (train base includes run seed * stride)",
            "training_channel_and_snr": "one draw per effective generation batch, seeded by split base + group * batch size",
        },
    }
    if "tdl-c300" in scenarios:
        identity["tdl_c300"] = {"profile": "C", **asdict(TDL_C300)}
    mobility = mobility_identity(scenarios)
    if mobility:
        identity["mobility"] = mobility
    return identity


def mu_frame_seeds(data_seed, first_frame_id, batch_size):
    base = int.from_bytes(hashlib.sha256(str(data_seed).encode("ascii")).digest()[:8], "little")
    return [base + _STREAMS_PER_FRAME * (first_frame_id + i) for i in range(batch_size)]


class _SeededTDL(TDL):
    """Use a channel-local generator through the Sionna PHY RNG property."""

    @property
    def torch_rng(self):
        return self.rng


def esn0_to_no(snr_db: float) -> float:
    if not math.isfinite(snr_db):
        raise ValueError("Es/N0 must be finite")
    no = 10.0 ** (-snr_db / 10.0)
    if not math.isfinite(no) or no <= 0:
        raise ValueError("Es/N0 produces an invalid noise variance")
    return no


class SoftwareChannel:
    def __init__(self, device: str, resource_grid=None, config=None, *, seed=0):
        self.device = device
        self.awgn = AWGN(precision="single", device=device)
        self.resource_grid, self.config = resource_grid, config
        self.tdl = None
        self.last_h = None
        self.last_speed_mps = None
        self.diagnostics = {}
        self.layout_version = getattr(resource_grid, "layout_version", 1)
        if self.layout_version == 2:
            self.seed = seed
            self.next_frame_id = 0
            self.mu_rng = torch.Generator(device=device)
            self.speed_rng = None
            self.mu_tdl = {}
            self.apply_ofdm = ApplyOFDMChannel(precision="single", device=device)
            users, antennas = resource_grid.num_tx, resource_grid.num_rx_ant
            # Select exact representable roots for the supported powers-of-two R.
            roots = {1: (1,), 2: (1, -1), 4: (1, -1j, -1, 1j)}[antennas]
            self.mu_h = torch.tensor([[roots[(r * u) % antennas] for u in range(users)]
                                      for r in range(antennas)], dtype=torch.complex64, device=device)

    def __call__(self, x, scenario: str, snr_db: float | None, receiver_noise_floor: float, *,
                 frame_seeds=None, capture_noise=False):
        self.last_h = None
        self.last_speed_mps = None
        if self.layout_version == 2:
            if frame_seeds is not None:
                return self._apply_mu(x, scenario, snr_db, receiver_noise_floor, frame_seeds, capture_noise)
            seeds = mu_frame_seeds(self.seed, self.next_frame_id, len(x))
            result = self._apply_mu(x, scenario, snr_db, receiver_noise_floor, seeds, capture_noise)
            self.next_frame_id += len(x)
            return result
        if capture_noise:
            raise ValueError("Pre-addition noise capture requires layout_version=2")
        if scenario == "passthrough":
            return x.clone(), torch.tensor(receiver_noise_floor, device=self.device), torch.zeros_like(x)
        if scenario not in ("awgn", "tdl-a") or snr_db is None:
            raise ValueError("Expected passthrough, awgn or tdl-a with an Es/N0 value")
        no = torch.tensor(esn0_to_no(snr_db), dtype=torch.float32, device=self.device)
        clean = x
        if scenario == "tdl-a":
            if self.tdl is None:
                from sionna.phy.channel import OFDMChannel
                from sionna.phy.channel.tr38901 import TDL
                if self.resource_grid is None or self.config is None:
                    raise ValueError("TDL requires a resource grid and channel configuration")
                c, rg = self.config, self.resource_grid
                model = TDL("A", c.delay_spread_s, c.carrier_frequency_hz,
                            min_speed=c.speed_mps, max_speed=c.speed_mps,
                            precision="single", device=self.device, spec_version=c.spec_version)
                max_delay = float(model.delays.max())
                cp_s = rg.cyclic_prefix_length / (rg.fft_size * rg.subcarrier_spacing)
                if max_delay >= cp_s:
                    raise ValueError("TDL maximum delay exceeds CP; frequency-domain model is invalid")
                self.diagnostics = {"max_delay_s": max_delay, "cp_duration_s": cp_s,
                                    "symbol_constant_channel": True, "models_ici_isi": False}
                self.tdl = OFDMChannel(model, rg, normalize_channel=c.normalize,
                                       return_channel=True, precision="single", device=self.device)
            clean, self.last_h = self.tdl(x)
        y = self.awgn(clean, no)
        return y, no, y - clean

    def _tdl_links(self, scenario):
        if scenario not in self.mu_tdl:
            rg = self.resource_grid
            users, antennas = rg.num_tx, rg.num_rx_ant
            if scenario == "tdl-a":
                if self.config is None or not self.config.normalize:
                    raise ValueError("Multi-user TDL-A requires a normalized TDL configuration")
                profiles = [("A", self.config)] * users
            elif scenario == "double-tdl":
                profiles = [(link.profile, link) for link in DOUBLE_TDL[:users]]
            elif scenario == "tdl-c300":
                profiles = [("C", TDL_C300)] * users
            elif scenario in MOBILITY_SPEEDS:
                profiles = [("A", MOBILITY_TDL)] * users
            else:
                raise ValueError(f"Unknown multi-user TDL scenario: {scenario}")
            cp_s = rg.cyclic_prefix_length / (rg.fft_size * rg.subcarrier_spacing)
            channels, max_delays = [], []
            for ue, (profile, c) in enumerate(profiles):
                low, high = MOBILITY_SPEEDS.get(scenario, (c.speed_mps, c.speed_mps))
                model = _SeededTDL(profile, c.delay_spread_s, c.carrier_frequency_hz,
                                   num_sinusoids=_TDL_NUM_SINUSOIDS,
                                   min_speed=low, max_speed=high,
                                   num_rx_ant=antennas, num_tx_ant=1, precision="single",
                                   device=self.device, spec_version=c.spec_version)
                max_delay = float(model.delays.max())
                if max_delay >= cp_s:
                    raise ValueError(f"TDL UE {ue + 1} maximum delay exceeds CP; frequency-domain model is invalid")
                max_delays.append(max_delay)
                model.rng = self.mu_rng
                channels.append(GenerateOFDMChannel(model, rg, normalize_channel=c.normalize,
                                                    precision="single", device=self.device))
            diagnostics = {"max_delay_s": max(max_delays), "max_delay_s_per_ue": tuple(max_delays),
                           "cp_duration_s": cp_s, "symbol_constant_channel": True, "models_ici_isi": False}
            self.mu_tdl[scenario] = channels, diagnostics
        channels, self.diagnostics = self.mu_tdl[scenario]
        return channels

    def _apply_mu(self, x, scenario, snr_db, receiver_noise_floor, frame_seeds, capture_noise):
        self.diagnostics = {}
        rg = self.resource_grid
        shape = (rg.num_tx, 1, rg.num_ofdm_symbols, rg.fft_size)
        if x.shape[1:] != shape or len(x) != len(frame_seeds) or not len(x):
            raise ValueError(f"Expected multi-user TX grid [B,{','.join(map(str, shape))}] and one seed per frame")
        if scenario == "passthrough":
            variance = receiver_noise_floor
        elif scenario in ("awgn", *_MU_TDL_SCENARIOS) and snr_db is not None:
            variance = esn0_to_no(snr_db)
        else:
            raise ValueError(f"Expected passthrough or {', '.join(('awgn', *_MU_TDL_SCENARIOS))} with an Es/N0 value")
        no = torch.full((len(x),), variance, dtype=torch.float32, device=self.device)
        if scenario in _MU_TDL_SCENARIOS:
            links = []
            speed_links = []
            bounds = MOBILITY_SPEEDS.get(scenario)
            if scenario == "tdl-a-mob" and self.speed_rng is None:
                self.speed_rng = torch.Generator(device=self.device)
            for ue, channel in enumerate(self._tdl_links(scenario)):
                frames = []
                speeds = []
                for seed in frame_seeds:
                    link_seed = (seed + 2 + ue) % 2**64
                    self.mu_rng.manual_seed(link_seed)
                    frames.append(channel(1))
                    if scenario == "tdl-a-mob":
                        # Replay the Doppler draw in speed units without advancing the channel stream.
                        draw = rand((1,) * 8, dtype=torch.float32, device=self.device,
                                    generator=self.speed_rng.manual_seed(link_seed))
                        speeds.append(draw.reshape(()) * (bounds[1] - bounds[0]) + bounds[0])
                links.append(torch.cat(frames))
                if speeds:
                    speed_links.append(torch.stack(speeds))
            self.last_h = torch.cat(links, dim=3)
            if speed_links:
                self.last_speed_mps = torch.stack(speed_links, dim=1)
            elif bounds is not None:
                self.last_speed_mps = no.new_full((len(x), rg.num_tx), bounds[0])
        else:
            self.last_h = self.mu_h[None, None, :, :, None, None, None].expand(
                len(x), 1, -1, -1, 1, *x.shape[-2:])
        clean = self.apply_ofdm(x, self.last_h)
        if scenario == "passthrough":
            return clean, no, torch.zeros_like(clean)
        noise = []
        for seed in frame_seeds:
            self.mu_rng.manual_seed((seed + 1) % 2**64)
            noise.append(complex_normal(clean.shape[1:], var=variance, precision="single",
                                        device=self.device, generator=self.mu_rng))
        samples = torch.stack(noise)
        y = clean + samples
        return y, no, samples if capture_noise else y - clean
