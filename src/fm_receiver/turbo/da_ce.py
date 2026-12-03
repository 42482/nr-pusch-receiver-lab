"""2D LMMSE channel estimation under a diagonal residual covariance model."""

from dataclasses import replace

import numpy as np
from scipy.special import j0
import torch

from ..channel_stats import robust_frequency_covariance
from ..data.schema import ObservationBatch
from .symbols import data_grid_indices

DIAGONAL_LOADING = 1e-6
LOADINGS = tuple(DIAGONAL_LOADING * 10**step for step in range(5))
MIN_DATA_POWER = 1e-3


def _prior_covariance(resource_grid):
    rf = robust_frequency_covariance(resource_grid)
    times = np.arange(resource_grid.num_ofdm_symbols) * resource_grid.ofdm_symbol_duration
    rt = j0(2 * np.pi * 500 * np.abs(times[:, None] - times)).astype(np.complex128)
    return np.kron(rt, rf)


def _batch_condition(c, q, values, valid):
    diagonal = c.diagonal(dim1=-2, dim2=-1)
    diagonal.add_(DIAGONAL_LOADING)
    chol, info = torch.linalg.cholesky_ex(c)
    failed = (info != 0) & valid
    failures = failed.long()
    loading = valid.to(c.real.dtype) * DIAGONAL_LOADING

    # Compact the exceptional entries once. No host decisions or dynamic
    # indexing inside the retry loop. Keep each entry's first successful factor.
    retry = failed.nonzero().flatten()
    if retry.numel():
        systems = c.index_select(0, retry)
        retry_diag = systems.diagonal(dim1=-2, dim2=-1)
        retry_chol = chol.index_select(0, retry)
        pending = torch.ones_like(retry, dtype=torch.bool)
        retry_failures = failures.index_select(0, retry)
        retry_loading = loading.index_select(0, retry)
        for amount in LOADINGS[1:]:
            retry_diag.add_((amount - retry_loading)[:, None] * pending[:, None])
            candidate, info = torch.linalg.cholesky_ex(systems)
            retry_chol = torch.where(pending[:, None, None], candidate, retry_chol)
            retry_loading = torch.where(pending, amount, retry_loading)
            pending = pending & (info != 0)
            retry_failures = retry_failures + pending
        chol.index_copy_(0, retry, retry_chol)
        failed.index_copy_(0, retry, pending)
        failures.index_copy_(0, retry, retry_failures)
        loading.index_copy_(0, retry, retry_loading)

    # Substitute identity for lanes that failed all retries before the solve.
    chol.masked_fill_(failed[:, None, None], 0)
    chol.diagonal(dim1=-2, dim2=-1).masked_fill_(failed[:, None], 1)
    whitened = torch.linalg.solve_triangular(chol, torch.cat((q, values), dim=-1), upper=False)
    projected, whitened_y = whitened.split((q.shape[-1], values.shape[-1]), dim=-1)
    mean = projected.mH @ whitened_y
    reduction = (projected.real.square() + projected.imag.square()).sum(dim=-2)
    return mean, reduction, failed, failures, loading


def _reference_condition(cov, indices, gain, values, noise, keep, valid):
    """Frame/UE loop and direct solve with unusable observations removed."""
    size, antennas = cov.shape[0], values.shape[-1]
    mean = cov.new_zeros((len(gain), size, antennas))
    reduction = cov.real.new_zeros((len(gain), size))
    failed = torch.zeros_like(valid)
    failures = failed.long()
    loading = cov.real.new_zeros(valid.shape)
    for lane in range(len(gain)):
        if not bool(valid[lane]):
            continue
        selected = keep[lane]
        obs = indices[lane, selected]
        g = gain[lane, selected]
        q = g[:, None] * cov.index_select(0, obs)
        c = q.index_select(1, obs) * g.conj()
        c.diagonal().add_(noise[lane, selected])
        previous = 0
        for amount in LOADINGS:
            loading[lane] = amount
            c.diagonal().add_(amount - previous)
            previous = amount
            weights, info = torch.linalg.solve_ex(c, q)
            if int(info) == 0:
                mean[lane] = weights.mH @ values[lane, selected]
                reduction[lane] = (q.conj() * weights).sum(dim=0).real
                break
            failures[lane] += 1
        else:
            failed[lane] = True
    return mean, reduction, failed, failures, loading


class DataAidedChannelEstimator:
    """DA-CE and T0-2D for [B,1,R,14,48] observations.

    DA-CE accepts [B,U,14,48] symbol moments and the previous channel
    state. All UEs use the same previous state. Failed lanes retain that
    state when supplied, or the zero-mean, unit-variance prior otherwise.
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
        self.check_reference = False
        pilot_indices, pilots = [], []
        for ue in range(self.num_ues):
            values = rg.pilot_pattern.pilots[ue, 0]
            positions = torch.where(adapter.type_grid[ue, 0].flatten() == 1)[0].to(device)
            active = values.abs() > 0
            pilot_indices.append(positions[active])
            pilots.append(values[active])
        self.pilot_indices = torch.stack(pilot_indices)
        self.pilots = torch.stack(pilots)
        self.observation_indices = torch.cat((self.pilot_indices, self.data_indices), dim=-1)
        self.prior_rows = {
            True: self._prior_observations(self.pilot_indices),
            False: self._prior_observations(self.observation_indices),
        }

    def _prior_observations(self, indices):
        rows = self.cov64[indices]
        matrix = rows.gather(-1, indices[:, None, :].expand(-1, indices.shape[-1], -1))
        return rows, matrix

    @torch.inference_mode()
    def __call__(self, observation: ObservationBatch, x_mean=None, symbol_var=None,
                 h_prev=None, err_prev=None, *, pilot_only=False):
        h, error, diagnostics = self._estimate(observation, x_mean, symbol_var, h_prev, err_prev,
                                               pilot_only=pilot_only, reference=False)
        if self.check_reference:
            first = replace(observation, frame_ids=observation.frame_ids[:1], y=observation.y[:1],
                            no=observation.no[:1] if observation.no.ndim else observation.no)
            ref, _, ref_diagnostics = self.estimate_reference(
                first, x_mean[:1] if x_mean is not None else None, symbol_var[:1] if symbol_var is not None else None,
                h_prev[:1] if h_prev is not None else None,
                err_prev.broadcast_to(h_prev.shape)[:1] if h_prev is not None else None, pilot_only=pilot_only)
            checked = torch.zeros_like(diagnostics["fallback_used"])
            checked[:1] = ~(diagnostics["fallback_used"][:1] | ref_diagnostics["fallback_used"])
            relative_error = diagnostics["diagonal_loading"].new_zeros(checked.shape)
            numerator = torch.linalg.vector_norm(h[:1] - ref, dim=(1, 2, 4, 5, 6))
            denominator = torch.linalg.vector_norm(ref, dim=(1, 2, 4, 5, 6)).clamp_min(1e-30)
            relative_error[:1] = (numerator / denominator).masked_fill(~checked[:1], 0)
            diagnostics.update(reference_checked=checked, reference_relative_error=relative_error)
        return h, error, diagnostics

    @torch.inference_mode()
    def estimate_reference(self, observation: ObservationBatch, x_mean=None, symbol_var=None,
                           h_prev=None, err_prev=None, *, pilot_only=False):
        """Complex128 direct solve with a variable number of observations."""
        return self._estimate(observation, x_mean, symbol_var, h_prev, err_prev,
                              pilot_only=pilot_only, reference=True)

    def _data_observations(self, y, no, x_mean, symbol_var, h_prev, err_prev, h_shape):
        batch = len(y)
        symbol_shape = (batch, self.num_ues, *self.grid_shape)
        if x_mean is None or symbol_var is None or x_mean.shape != symbol_shape or symbol_var.shape != symbol_shape:
            raise ValueError("Expected DA-CE symbol means and variances [B,U,14,48]")
        indices = self.data_indices.expand(batch, -1, -1)
        x_mean = x_mean.flatten(-2).to(y)
        symbol_var = symbol_var.flatten(-2).to(y.real)
        gain = x_mean.gather(-1, indices)
        residual = y.transpose(1, 2)[:, self.data_indices]
        noise = no[:, None, None] + symbol_var.gather(-1, indices)
        if self.num_ues > 1:
            if h_prev is None:
                raise ValueError("Multi-UE DA-CE requires the previous channel estimate and error variance")
            previous = h_prev[:, 0, :, :, 0].flatten(-2).to(y)
            error = err_prev.broadcast_to(h_shape)[:, 0, :, :, 0].flatten(-2).to(y.real).mean(dim=1)
            # RX-averaged interferer power and error give every antenna the same
            # covariance. Both UEs see the same previous channel and APP state.
            interference = (previous * x_mean[:, None]).flip(2)
            interference_var = (previous.abs().square().mean(dim=1) * symbol_var + error).flip(1)
            antenna_indices = indices[:, None].expand(-1, self.num_rx_ant, -1, -1)
            residual = residual - interference.gather(-1, antenna_indices).permute(0, 2, 3, 1)
            noise = noise + interference_var.gather(-1, indices)

        power = gain.abs().square()
        finite = torch.isfinite(power) & torch.isfinite(noise) & torch.isfinite(residual).all(-1)
        keep = finite & (power >= MIN_DATA_POWER)
        return (gain.masked_fill(~keep, 0), residual.masked_fill(~keep[..., None], 0),
                noise.masked_fill(~keep, 1), keep, finite)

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
        lane_shape = (batch, self.num_ues)
        h_shape = (batch, 1, self.num_rx_ant, self.num_ues, 1, *self.grid_shape)
        if (h_prev is None) != (err_prev is None) or (h_prev is not None and h_prev.shape != h_shape):
            raise ValueError("Previous channel and error variance must be supplied together")

        pilots = self.pilots.to(cov)
        values = y.transpose(1, 2)[:, self.pilot_indices] / pilots[..., None]
        noise = no[:, None, None] / pilots.abs().square()
        gain = torch.ones_like(noise, dtype=cov.dtype)
        valid = torch.isfinite(values).all((-1, -2)) & torch.isfinite(noise).all(-1)
        # Replace the whole lane when a mandatory pilot is invalid.
        values = values.masked_fill(~valid[..., None, None], 0)
        noise = noise.masked_fill(~valid[..., None], 1)
        gain = gain.masked_fill(~valid[..., None], 0)
        keep = torch.ones_like(gain, dtype=torch.bool)
        nonfinite = ~valid
        count = torch.zeros_like(valid, dtype=torch.int64)
        nonfinite_data = torch.zeros_like(count)
        if not pilot_only:
            data_gain, data_y, data_noise, data_keep, finite = self._data_observations(
                y, no, x_mean, symbol_var, h_prev, err_prev, h_shape)
            gain = torch.cat((gain, data_gain), dim=-1)
            values = torch.cat((values, data_y), dim=-2)
            noise = torch.cat((noise, data_noise), dim=-1)
            keep = torch.cat((keep, data_keep), dim=-1)
            count = data_keep.sum(-1)
            nonfinite_data = (~finite).sum(-1)
            nonfinite = nonfinite | (nonfinite_data != 0)

        if reference:
            indices = self.pilot_indices if pilot_only else self.observation_indices
            mean, reduction, failed, failures, loading = _reference_condition(
                cov, indices.expand(batch, -1, -1).flatten(0, 1), gain.flatten(0, 1), values.flatten(0, 1),
                noise.flatten(0, 1), keep.flatten(0, 1), valid.flatten())
        else:
            rows, matrix = self.prior_rows[pilot_only]
            q = (gain[..., None] * rows).flatten(0, 1)
            c = (gain[..., None] * matrix * gain.conj().unsqueeze(-2)).flatten(0, 1)
            c.diagonal(dim1=-2, dim2=-1).add_(noise.flatten(0, 1))
            mean, reduction, failed, failures, loading = _batch_condition(
                c, q, values.flatten(0, 1), valid.flatten())

        posterior = cov.diagonal().real - reduction
        bad_solution = ~(torch.isfinite(mean).all((-1, -2)) & torch.isfinite(posterior).all(-1))
        fallback = ~valid | (failed | bad_solution).reshape(lane_shape)
        variance_out_of_bounds = ((posterior < -1e-5) | (posterior > 1 + 1e-5)).sum(-1)
        h = mean.reshape(*lane_shape, *self.grid_shape, self.num_rx_ant).permute(0, 4, 1, 2, 3)[:, None, :, :, None]
        variance = posterior.clamp(0, 1).reshape(*lane_shape, *self.grid_shape)[:, None, None, :, None]
        mask = fallback[:, None, None, :, None, None, None]
        if h_prev is None:
            h = h.masked_fill(mask, 0)
            variance = variance.masked_fill(mask, 1)
        else:
            h = torch.where(mask, h_prev.to(h), h)
            variance = torch.where(mask, err_prev.to(variance), variance)
        return h, variance, {
            "effective_data_re": count,
            "nonfinite": nonfinite | bad_solution.reshape(lane_shape),
            "nonfinite_data_re": nonfinite_data,
            "factorization_failed": failed.reshape(lane_shape),
            "factorization_failures": failures.reshape(lane_shape),
            "loading_retries": (failures - failed.long()).reshape(lane_shape),
            "diagonal_loading": loading.reshape(lane_shape),
            "fallback_used": fallback,
            "posterior_out_of_bounds": variance_out_of_bounds.reshape(lane_shape).masked_fill(fallback, 0),
        }
