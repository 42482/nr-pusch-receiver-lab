"""2D LMMSE channel estimation under a diagonal residual covariance model."""

import numpy as np
import torch
from scipy.special import j0

from ..channel_stats import robust_frequency_covariance
from ..data.schema import ObservationBatch
from .symbols import data_grid_indices

DIAGONAL_LOADING = 1e-6
MIN_DATA_POWER = 1e-3


def _prior_covariance(resource_grid):
    rf = robust_frequency_covariance(resource_grid)
    times = np.arange(resource_grid.num_ofdm_symbols) * resource_grid.ofdm_symbol_duration
    rt = j0(2 * np.pi * 500 * np.abs(times[:, None] - times)).astype(np.complex128)
    return np.kron(rt, rf)


def _finite(*tensors):
    return all(bool(torch.isfinite(tensor).all()) for tensor in tensors)


def _condition(cov, indices, gain, values, noise, *, reference):
    # Q = E[z h^H], C = E[z z^H], for z = diag(gain) h[indices] + n.
    q = gain[:, None] * cov.index_select(0, indices)
    c = q.index_select(1, indices) * gain.conj()
    c.diagonal().add_(noise + DIAGONAL_LOADING)
    if not _finite(c):
        return None, False, True
    if reference:
        weights, info = torch.linalg.solve_ex(c, q)
        if int(info) != 0:
            return None, True, False
        mean = weights.mH @ values
        reduction = (q.conj() * weights).sum(dim=0).real
    else:
        chol, info = torch.linalg.cholesky_ex(c)
        if int(info) != 0:
            return None, True, False
        # A single factor is shared across RX antennas and posterior diagonal RHS.
        whitened = torch.linalg.solve_triangular(chol, torch.cat((q, values), dim=1), upper=False)
        projected, whitened_y = whitened.split((cov.shape[0], values.shape[1]), dim=1)
        mean = projected.mH @ whitened_y
        reduction = (projected.real.square() + projected.imag.square()).sum(dim=0)
    variance = cov.diagonal().real - reduction
    if not _finite(mean, variance):
        return None, False, True
    return (mean, variance), False, False


class DataAidedChannelEstimator:
    """DA-CE and T0-2D for [B,1,R,14,48] observations.

    Supply [B,U,14,48] symbol moments and, for multi-UE data, the previous
    estimate [B,1,R,U,1,14,48] and a broadcastable error variance. All UEs use
    that same previous state. Return the channel, a posterior diagonal
    broadcastable to it, and diagnostics indexed by [B,U]. A failed estimate
    has zero channel mean and unit error variance, with its diagnostic set.
    """

    def __init__(self, adapter):
        self.layout_id = adapter.layout_id
        self.num_ues, self.num_rx_ant = adapter.num_tx, adapter.num_rx_ant
        rg = adapter.resource_grid
        self.grid_shape = (rg.num_ofdm_symbols, rg.fft_size)
        device = adapter.transmitter.device
        self.data_indices = data_grid_indices(adapter).to(device)
        self.cov128 = torch.as_tensor(_prior_covariance(rg), device=device)
        self.cov64 = self.cov128.to(torch.complex64)
        self.pilots = []
        for ue in range(self.num_ues):
            values = rg.pilot_pattern.pilots[ue, 0]
            positions = torch.where(adapter.type_grid[ue, 0].flatten() == 1)[0].to(device)
            active = values.abs() > 0
            self.pilots.append((positions[active], values[active]))

    @torch.inference_mode()
    def __call__(self, observation: ObservationBatch, x_mean=None, symbol_var=None,
                 h_prev=None, err_prev=None, *, pilot_only=False):
        return self._estimate(observation, x_mean, symbol_var, h_prev, err_prev,
                              pilot_only=pilot_only, reference=False)

    @torch.inference_mode()
    def estimate_reference(self, observation: ObservationBatch, x_mean=None, symbol_var=None,
                           h_prev=None, err_prev=None, *, pilot_only=False):
        """Complex128 direct solve of the same loaded system for numerical checks."""
        return self._estimate(observation, x_mean, symbol_var, h_prev, err_prev,
                              pilot_only=pilot_only, reference=True)

    def _estimate(self, observation, x_mean, symbol_var, h_prev, err_prev, *, pilot_only, reference):
        cov = self.cov128 if reference else self.cov64
        y, no = observation.y, observation.no
        batch = len(y)
        if observation.layout_id != self.layout_id:
            raise ValueError("Observation and DA-CE resource layouts differ")
        if y.shape != (batch, 1, self.num_rx_ant, *self.grid_shape) or y.device != cov.device:
            raise ValueError("Expected Y [B,1,R,14,48] on the estimator device")
        if no.shape not in ((), (batch,), (batch, 1), (batch, 1, 1)) or no.is_complex():
            raise ValueError("Expected scalar or per-frame real noise variance")
        no = no.reshape(-1).expand(batch).to(device=cov.device, dtype=cov.real.dtype)
        if bool(((no < 0) & torch.isfinite(no)).any()):
            raise ValueError("Noise variance must be nonnegative")
        y = y[:, 0].flatten(-2).to(cov.dtype)
        h_shape = (batch, 1, self.num_rx_ant, self.num_ues, 1, *self.grid_shape)
        if not pilot_only:
            symbol_shape = (batch, self.num_ues, *self.grid_shape)
            if x_mean is None or symbol_var is None or x_mean.shape != symbol_shape or symbol_var.shape != symbol_shape:
                raise ValueError("Expected DA-CE symbol means and variances [B,U,14,48]")
            x_mean = x_mean.flatten(-2).to(cov)
            symbol_var = symbol_var.flatten(-2).to(cov.real)
            if self.num_ues > 1:
                if h_prev is None or err_prev is None or h_prev.shape != h_shape:
                    raise ValueError("Multi-UE DA-CE requires the previous channel estimate and error variance")
                h_prev = h_prev[:, 0, :, :, 0].flatten(-2).to(cov)
                err = err_prev.broadcast_to(h_shape)[:, 0, :, :, 0].flatten(-2).to(cov.real).mean(dim=1)
                interference = h_prev * x_mean[:, None]
                # RX-averaged interferer power (and error variance if antenna
                # dependent) gives all receive antennas the same observation covariance.
                interference_var = h_prev.abs().square().mean(dim=1) * symbol_var + err

        h = cov.new_zeros(h_shape)
        variance = cov.real.new_ones((batch, 1, 1, self.num_ues, 1, *self.grid_shape))
        count = torch.zeros((batch, self.num_ues), dtype=torch.int64, device=cov.device)
        loaded = torch.zeros_like(count, dtype=cov.real.dtype)
        nonfinite = torch.zeros_like(count, dtype=torch.bool)
        failed = torch.zeros_like(nonfinite)
        variance_out_of_bounds = torch.zeros_like(count)
        for frame in range(batch):
            for ue, (pilot_indices, pilots) in enumerate(self.pilots):
                pilots = pilots.to(cov.dtype)
                indices = pilot_indices
                values = (y[frame, :, indices] / pilots).mT
                noise = no[frame] / pilots.abs().square()
                gain = torch.ones_like(pilots)
                if not pilot_only:
                    data = self.data_indices[ue]
                    data_gain = x_mean[frame, ue, data]
                    finite_gain = torch.isfinite(data_gain)
                    useful = (data_gain.abs().square() >= MIN_DATA_POWER) & finite_gain
                    count[frame, ue] = useful.sum()
                    selected = useful | ~finite_gain
                    data, data_gain = data[selected], data_gain[selected]
                    residual = y[frame, :, data].mT
                    data_noise = no[frame] + symbol_var[frame, ue, data]
                    if self.num_ues > 1:
                        # The frozen link has two UEs in the multi-user case.
                        other = 1 - ue
                        residual = residual - interference[frame, :, other, data].mT
                        data_noise = data_noise + interference_var[frame, other, data]
                    indices = torch.cat((indices, data))
                    gain = torch.cat((gain, data_gain))
                    values = torch.cat((values, residual))
                    noise = torch.cat((noise, data_noise))

                if not _finite(values, gain, noise):
                    nonfinite[frame, ue] = True
                    continue
                loaded[frame, ue] = DIAGONAL_LOADING
                estimate, bad_factor, bad_values = _condition(cov, indices, gain, values, noise, reference=reference)
                failed[frame, ue], nonfinite[frame, ue] = bad_factor, bad_values
                if estimate is None:
                    # Keep the zero-mean, unit-variance prior for a failed estimate.
                    continue
                mean, posterior = estimate
                h[frame, 0, :, ue, 0] = mean.mT.unflatten(-1, self.grid_shape)
                variance_out_of_bounds[frame, ue] = ((posterior < -1e-5) | (posterior > 1 + 1e-5)).sum()
                variance[frame, 0, 0, ue, 0] = posterior.clamp(0, 1).reshape(self.grid_shape)

        return h, variance, {"effective_data_re": count, "nonfinite": nonfinite, "factorization_failed": failed,
                             "diagonal_loading": loaded, "posterior_out_of_bounds": variance_out_of_bounds}
