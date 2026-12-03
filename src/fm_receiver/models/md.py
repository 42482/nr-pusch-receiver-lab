"""Model-driven PUSCH channel estimation and soft detection."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from sionna.phy.ofdm import KBestDetector, LinearDetector

from ..channel_stats import ROBUST_DELAY_BINS, ROBUST_MAX_DELAY_S
from ..config.schema import require_md_layout
from ..receivers.detection import resolve_k
from ..sionna_adapter import demap_layers


MIN_PILOT_NOISE = 1e-12
MIN_DETECTOR_NOISE = 1e-6
MAX_LOG_VARIANCE_CORRECTION = 10.


def md_contract(config):
    """The definitions required to reconstruct and identify MD weights."""
    variant = config.validate().variant
    initial = {"cal": "frozen-ls-linear", "pdp": "uniform-pdp", "pdp-init": "uniform-pdp",
               "cnn": "frozen-ls-linear+zero-residual+zero-log-variance"}[variant]
    contract = {
        "version": 1, "variant": variant, "training_detector": "lmmse-maxlog",
        "initial_estimator": initial, "initial_variance_multiplier": 1., "initial_llr_scale": 1.,
    }
    if variant.startswith("pdp"):
        contract.update(delay_bins=ROBUST_DELAY_BINS, delay_grid_stop_s=ROBUST_MAX_DELAY_S,
                        initial_theta=0., pilot_noise_floor=MIN_PILOT_NOISE,
                        temporal_covariance="all-ones", pilot_observation="one-per-cdm-frequency-pair")
    if variant == "cnn":
        contract.update(position_reference="nearest-nonzero-ue-dmrs-per-axis",
                        residual_blocks=4, feature_channels=8)
    return contract


def _frame_noise(observation):
    return observation.no.reshape(-1).expand(len(observation.y))


def _pilot_coordinates(adapter):
    # The pilot pattern reserves the full DMRS symbol. Each UE transmits only
    # on the nonzero entries of its own CDM group.
    pilots = adapter.resource_grid.pilot_pattern.pilots[:, 0]
    coordinates = torch.stack([grid.eq(1).nonzero() for grid in adapter.type_grid[:, 0]]).to(pilots.device)
    used = pilots.abs() > 0
    return coordinates[used].reshape(adapter.num_tx, 24, 2), pilots[used].reshape(adapter.num_tx, 24)


class Calibration(nn.Module):
    def __init__(self, device):
        super().__init__()
        self.variance_logits = nn.Parameter(torch.full((12, 14), math.log(math.expm1(.9)), device=device))
        self.llr_logits = nn.Parameter(torch.full((12, 14), math.log(math.expm1(1.)), device=device))

    def variance_multiplier(self):
        return (.1 + F.softplus(self.variance_logits)).T.repeat(1, 4)

    def llr_scale(self):
        return F.softplus(self.llr_logits).T.repeat(1, 4)


class PdpEstimator(nn.Module):
    def __init__(self, adapter):
        super().__init__()
        coordinates, pilots = _pilot_coordinates(adapter)
        device = pilots.device
        self.theta = nn.Parameter(torch.zeros(ROBUST_DELAY_BINS, device=device))
        self.register_buffer("pilot_coordinates", coordinates.reshape(adapter.num_tx, 12, 2, 2), persistent=False)
        self.register_buffer("pilots", pilots.reshape(adapter.num_tx, 12, 2), persistent=False)
        # The delay grid can give an almost rank-deficient covariance, especially
        # at low noise. Form the Gram matrices and solve in complex128.
        rg = adapter.resource_grid
        delays = torch.arange(ROBUST_DELAY_BINS, device=device, dtype=torch.float64)
        delays = delays * (ROBUST_MAX_DELAY_S / ROBUST_DELAY_BINS)
        carriers = torch.arange(rg.fft_size, device=device, dtype=torch.float64) * rg.subcarrier_spacing
        delay_basis = torch.exp(-2j * math.pi * carriers[:, None] * delays)
        self.register_buffer("delay_basis", delay_basis, persistent=False)
        self.register_buffer("delays", delays, persistent=False)
        self.register_buffer("projected_basis", delay_basis[self.pilot_coordinates[..., 1]].mean(-2),
                             persistent=False)
        self.register_buffer("pilot_noise_gain", self.pilots.abs().double().square().reciprocal().sum(-1) / 4,
                             persistent=False)
        self.num_symbols = rg.num_ofdm_symbols

    def power(self):
        power = F.softplus(self.theta.double())
        return power / power.sum()

    def frequency_covariance(self):
        return (self.delay_basis * self.power()) @ self.delay_basis.mH

    def pilot_observations(self, observation):
        symbols, carriers = self.pilot_coordinates.unbind(-1)
        y = observation.y[..., symbols, carriers]
        z = (y / self.pilots).mean(-1)
        # z = (y1/p1 + y2/p2)/2. Independent noise gives
        # E|n_z|² = N0*(1/|p1|² + 1/|p2|²)/4, or N0/4 with PUSCH DMRS power 2.
        noise = _frame_noise(observation)[:, None, None] * self.pilot_noise_gain
        return z, noise

    def forward(self, observation):
        z, noise = self.pilot_observations(observation)
        power = self.power()
        # A averages the two channel coordinates of each pilot pair.
        # AF is projected_basis, so these are R_f Aᴴ and A R_f Aᴴ.
        cross = (self.delay_basis * power) @ self.projected_basis.mH
        gram = (self.projected_basis * power) @ self.projected_basis.mH
        covariance = gram + torch.diag_embed(noise.clamp_min(MIN_PILOT_NOISE))
        chol = torch.linalg.cholesky(covariance)
        # Apply the same factor to A R_f and to each receive antenna's z.
        whitened_cross = torch.linalg.solve_triangular(chol, cross.mH, upper=False)
        rhs = z[:, 0].transpose(1, 2).transpose(-1, -2).to(chol.dtype)
        whitened_z = torch.linalg.solve_triangular(chol, rhs, upper=False)
        h = (whitened_cross.mH @ whitened_z).permute(0, 3, 1, 2).unsqueeze(1)
        posterior = (power.sum() - whitened_cross.abs().square().sum(-2)).clamp_min(0)
        # A static prior uses one and the same estimate for every OFDM symbol.
        h = h.to(observation.y.dtype)[..., None, None, :].expand(-1, -1, -1, -1, -1, self.num_symbols, -1)
        err = posterior.to(observation.y.real.dtype)[:, None, None, :, None, None, :].expand_as(h.real)
        return h, err


def _separable_conv(channels):
    return nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
                         nn.Conv2d(channels, channels, 1))


class PilotCnn(nn.Module):
    def __init__(self, adapter):
        super().__init__()
        coordinates, _ = _pilot_coordinates(adapter)
        pilot_symbols, pilot_carriers = coordinates.unbind(-1)
        users, _, symbols, carriers = adapter.type_grid.shape
        mask = torch.zeros((users, symbols, carriers), dtype=torch.float32, device=coordinates.device)
        mask[torch.arange(users, device=coordinates.device)[:, None], pilot_symbols, pilot_carriers] = 1.
        frequency = self._phase(pilot_carriers, carriers)[:, None, :].expand(-1, symbols, -1)
        time = self._phase(pilot_symbols, symbols)[:, :, None].expand(-1, -1, carriers)
        self.register_buffer("pilot_features", torch.stack(
            (mask, frequency.sin(), frequency.cos(), time.sin(), time.cos()), dim=1), persistent=False)
        self.stem = _separable_conv(8)
        self.blocks = nn.ModuleList(nn.Sequential(_separable_conv(8), nn.SiLU(), _separable_conv(8))
                                    for _ in range(4))
        self.readout = nn.Conv2d(8, 3, 1)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    @staticmethod
    def _phase(pilots, size):
        offsets = torch.arange(size, device=pilots.device) - pilots[..., None]
        nearest = offsets.abs().argmin(dim=1, keepdim=True)
        return offsets.gather(1, nearest).squeeze(1) * (2 * math.pi / size)

    def forward(self, observation, h, err):
        h_grid = h[:, 0, :, :, 0]
        batch, antennas, users, symbols, carriers = h_grid.shape
        pilots = self.pilot_features.expand(batch, antennas, -1, -1, -1, -1)
        log_noise = _frame_noise(observation).log10().reshape(batch, 1, 1, 1, 1, 1)
        log_noise = log_noise.expand(-1, antennas, users, -1, symbols, carriers)
        features = torch.cat((h_grid.real.unsqueeze(3), h_grid.imag.unsqueeze(3), pilots, log_noise), dim=3)
        x = F.silu(self.stem(features.reshape(-1, 8, symbols, carriers)))
        for block in self.blocks:
            x = x + block(x)
        correction = self.readout(x).reshape(batch, antennas, users, 3, symbols, carriers)
        real, imag, log_variance = correction.unbind(3)
        h = h + torch.complex(real, imag)[:, None, :, :, None]
        multiplier = log_variance.clamp(-MAX_LOG_VARIANCE_CORRECTION, MAX_LOG_VARIANCE_CORRECTION).exp()
        return h, err * multiplier[:, None, :, :, None]


class MdReceiver(nn.Module):
    def __init__(self, components, config, *, det="lmmse", k=None):
        super().__init__()
        adapter = components.adapter
        require_md_layout(adapter.layout_version, adapter.num_tx, adapter.num_rx_ant)
        self.config = config.validate()
        self.det = det
        self.users = adapter.num_tx
        self.qm = adapter.qm
        # Keep the link's frozen LS estimator and layer demapper out of the weight tree.
        object.__setattr__(self, "components", components)
        tx = adapter.transmitter
        self.calibration = Calibration(tx.device)
        self.pdp = PdpEstimator(adapter) if config.variant.startswith("pdp") else None
        self.cnn = PilotCnn(adapter).to(tx.device) if config.variant == "cnn" else None
        detector_args = dict(output="bit", resource_grid=adapter.resource_grid,
                             stream_management=components.stream_management, constellation_type="qam",
                             num_bits_per_symbol=self.qm, precision=tx.precision, device=tx.device)
        if det == "lmmse":
            self.detector = LinearDetector("lmmse", demapping_method="maxlog", **detector_args)
        elif det == "kbest":
            self.detector = KBestDetector(num_streams=self.users, k=resolve_k(self.qm, self.users, k), **detector_args)
        else:
            raise ValueError(f"Unknown MD detector: {det}")
        if config.variant == "pdp-init" or det == "kbest":
            self.requires_grad_(False)
        symbols, carriers = adapter.data_re_indices.to(tx.device).unbind(-1)
        self.register_buffer("data_indices", symbols * adapter.resource_grid.fft_size + carriers, persistent=False)
        basis = torch.eye(adapter.num_rx_ant, self.users, device=tx.device)
        self.register_buffer("erasure_basis", basis[None, None, :, :, None, None, None], persistent=False)

    def data_re_values(self, grid):
        """Gather data REs from a grid whose last axes are UE, symbol, carrier."""
        indices = self.data_indices.expand(*grid.shape[:-3], -1, -1)
        return grid.flatten(-2).gather(-1, indices)

    def estimate(self, observation):
        if self.pdp is not None:
            h, err = self.pdp(observation)
        else:
            no = _frame_noise(observation)[:, None, None]
            with torch.no_grad():
                h, err = self.components.receiver.channel_estimator(observation.y, no)
            if self.cnn is not None:
                h, err = self.cnn(observation, h, err)
        if self.config.variant != "pdp-init":
            err = err * self.calibration.variance_multiplier()
        return h, err.expand_as(h.real)

    def forward(self, observation):
        h, err = self.estimate(observation)
        no = _frame_noise(observation).clamp_min(MIN_DETECTOR_NOISE)[:, None, None]
        # Sionna's LMMSE gain normalization divides by zero for a missing
        # stream. Use a small dummy column for that solve and return zero LLRs
        # for the erased stream. The dummy power is 1e-6 of the thermal noise.
        noise_amplitude = no.sqrt()[..., None, None, None, None]
        erased = h.abs().amax(dim=2, keepdim=True) <= noise_amplitude * 1e-6
        safe_h = torch.where(erased, self.erasure_basis * noise_amplitude * 1e-3, h)
        raw = self.detector(observation.y, safe_h, err, no)
        mask = self.data_re_values(erased[:, 0, 0, :, 0])
        llr = raw.reshape(len(h), self.users, 1, -1, self.qm).masked_fill(mask[:, :, None, :, None], 0.)
        if self.det == "lmmse" and self.config.variant != "pdp-init":
            scale = self.data_re_values(self.calibration.llr_scale().expand(self.users, -1, -1))
            llr = llr * scale[:, None, :, None]
        return demap_layers(self.components, llr.flatten(-2)), h, err
