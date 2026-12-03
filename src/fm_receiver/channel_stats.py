"""Covariance priors for the classical PUSCH channel estimators."""

import hashlib
from io import BytesIO
from pathlib import Path

import numpy as np

from .channels import MU_TDL_NORMALIZATION
from .data import shards


ROBUST_DELAY_BINS = 64
ROBUST_MAX_DELAY_S = 4.6875e-6


def robust_frequency_covariance(resource_grid):
    """Frequency prior from a uniformly weighted, discrete delay profile."""
    delays = np.arange(ROBUST_DELAY_BINS) * (ROBUST_MAX_DELAY_S / ROBUST_DELAY_BINS)
    carriers = np.arange(resource_grid.fft_size) * resource_grid.subcarrier_spacing
    differences = carriers[:, None] - carriers
    return np.exp(-2j * np.pi * differences[..., None] * delays).mean(axis=-1)


def robust_covariances(resource_grid):
    rf = robust_frequency_covariance(resource_grid)
    symbols = resource_grid.num_ofdm_symbols
    return rf.astype(np.complex64), np.ones((symbols, symbols), dtype=np.complex64)


def covariance_checks(rf, rt):
    checks = {}
    for name, matrix, size in (("R_f", rf, 48), ("R_t", rt, 14)):
        if matrix.shape != (size, size) or matrix.dtype.kind not in "iufc":
            raise ValueError(f"Expected numeric {name}[{size},{size}]")
        matrix = matrix.astype(np.complex128)
        if not np.isfinite(matrix).all():
            raise ValueError(f"Expected finite {name}")
        hermitian_error = float(np.max(np.abs(matrix - matrix.conj().T)))
        if hermitian_error > 1e-6:
            raise ValueError(f"{name} is not Hermitian")
        min_eigenvalue = float(np.linalg.eigvalsh(matrix)[0])
        if min_eigenvalue < -1e-6:
            raise ValueError(f"{name} is not positive semidefinite within complex64 tolerance")
        diagonal_mean = float(matrix.diagonal().real.mean())
        if abs(diagonal_mean - 1.) > 1e-3:
            raise ValueError(f"{name} diagonal mean differs from one")
        checks[name] = {"diagonal_mean": diagonal_mean, "max_hermitian_error": hermitian_error,
                        "min_eigenvalue": min_eigenvalue}
    return checks


def load_channel_stats(path, layout_id, *, expected_sha256=None):
    path = Path(path)
    metadata = shards.read_json(path.with_suffix(".json"))
    content = path.read_bytes()
    actual = hashlib.sha256(content).hexdigest()
    if (not isinstance(metadata, dict) or metadata.get("sha256") != actual
            or (expected_sha256 is not None and expected_sha256 != actual)):
        raise ValueError(f"Channel statistics SHA256 mismatch: {path}")
    if metadata.get("layout_id") != layout_id:
        raise ValueError(f"Channel statistics layout differs: {path}")
    if metadata.get("normalization") != MU_TDL_NORMALIZATION:
        raise ValueError(f"Channel statistics normalization differs: {path}")
    arrays = shards.load_npz(BytesIO(content), fields={"R_f", "R_t"}, field_error="Unexpected channel statistics fields")
    rf, rt = arrays["R_f"], arrays["R_t"]
    covariance_checks(rf, rt)
    return rf.astype(np.complex64, copy=False), rt.astype(np.complex64, copy=False)


def verify_covariance_reference(path, layout_id, metadata, rf, rt):
    """Verify the calibration setup and exact matrices before binding a new layout."""
    path = Path(path)
    reference = shards.read_json(path.with_suffix(".json"))
    fields = ("topology", "channel", "normalization", "device", "snr_db", "seed_base", "data_seed_rule",
              "first_frame_id", "batches", "batch_size", "frames", "link_samples")
    if any(reference.get(key) != metadata[key] for key in fields):
        raise ValueError(f"Channel statistics calibration differs from {path}")
    expected = load_channel_stats(path, layout_id)
    if any(actual.dtype != saved.dtype or actual.tobytes() != saved.tobytes()
           for actual, saved in zip((rf, rt), expected, strict=True)):
        raise ValueError(f"Channel statistics matrix bytes differ from {path}")
