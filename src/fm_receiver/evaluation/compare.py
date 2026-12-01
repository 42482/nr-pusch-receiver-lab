"""Threshold crossings and paired bootstrap for persisted receiver evaluations."""

import numpy as np


def x10(snr, errors, frames):
    """Return the sustained 10% crossing (or its grid endpoint) and censoring kind.

    The final axis of errors is the increasing SNR grid. Frame counts can be
    constant or given per point. Earlier passes followed by failures are ignored.
    """
    snr = np.asarray(snr, dtype=float)
    errors = np.asarray(errors, dtype=np.int64)
    if (snr.ndim != 1 or not snr.size or not np.isfinite(snr).all()
            or (np.diff(snr) <= 0).any() or errors.shape[-1:] != snr.shape):
        raise ValueError("x10 requires an increasing finite SNR grid matching the counts")
    frames = np.broadcast_to(frames, snr.shape)
    if (frames <= 0).any() or (errors < 0).any() or (errors > frames).any():
        raise ValueError("Invalid block error or frame counts")
    passed = 10 * errors <= frames
    suffix = np.logical_and.accumulate(passed[..., ::-1], axis=-1)[..., ::-1]
    first = suffix.argmax(axis=-1)
    found = suffix[..., -1]
    kind = np.where(found, np.where(first == 0, "le", "exact"), "gt")
    value = np.where(found, snr[0], snr[-1])
    exact = kind == "exact"
    hi = first[exact]
    lo = hi - 1
    curves = errors[exact]
    rows = np.arange(len(hi))
    errors_hi = curves[rows, hi]
    y_lo, y_hi = curves[rows, lo] / frames[lo], errors_hi / frames[hi]
    fraction = (0.1 - y_lo) / (y_hi - y_lo)
    log_interp = y_hi > 0
    log_lo, log_hi = np.log10(y_lo[log_interp]), np.log10(y_hi[log_interp])
    fraction[log_interp] = (-1.0 - log_lo) / (log_hi - log_lo)
    value[exact] = np.where(10 * errors_hi == frames[hi], snr[hi],
                            snr[lo] + fraction * (snr[hi] - snr[lo]))
    return value, kind


def x10_bounds(values, kinds):
    lo = np.where(kinds == "le", -np.inf, values)
    hi = np.where(kinds == "gt", np.inf, values)
    return np.stack((lo, hi), axis=-1)


def difference_bounds(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return np.stack((a[..., 0] - b[..., 1], a[..., 1] - b[..., 0]), axis=-1)


def percentile_bound(samples, percentile, fallback):
    with np.errstate(invalid="ignore"):
        value = np.percentile(samples, percentile, method="linear")
    if not np.isfinite(value):
        value = np.percentile(samples, percentile, method=fallback)
    return float(value)


def bootstrap_counts(frame_ids, block_errors, replicates, *, seed):
    """Resample a shared set of frame positions at each point.

    Inputs are seed -> (channel, snr_db) -> array. Frame IDs have shape
    (frames,), with corresponding boolean errors of shape (receivers, frames).
    Return counts of shape (replicates, receivers) at each seed and point.
    """
    if not frame_ids or frame_ids.keys() != block_errors.keys() or replicates <= 0:
        raise ValueError("Bootstrap needs matching seeds and positive replicates")
    points = next(iter(frame_ids.values())).keys()
    if not points or any(ids.keys() != points or block_errors[key].keys() != points
                         for key, ids in frame_ids.items()):
        raise ValueError("Bootstrap point coverage differs between seeds")
    sampled = {key: {} for key in frame_ids}
    rng = np.random.default_rng(seed)
    for point in sorted(points):
        reference = None
        aligned = {}
        for key in frame_ids:
            ids, errors = frame_ids[key][point], block_errors[key][point]
            if ids.ndim != 1 or ids.dtype != np.int64 or not len(ids):
                raise ValueError(f"Expected nonempty int64 frame IDs at {point}, seed {key}")
            order = np.argsort(ids)
            ordered = ids[order]
            if (ordered[1:] == ordered[:-1]).any():
                raise ValueError(f"Repeated frame IDs at {point}, seed {key}")
            if reference is None:
                reference = ordered
            elif not np.array_equal(ordered, reference):
                raise ValueError(f"Frame IDs differ at {point}, seed {key}")
            if errors.ndim != 2 or errors.dtype != np.bool_ or errors.shape[1] != len(ids):
                raise ValueError(f"Invalid block error array at {point}, seed {key}")
            aligned[key] = errors[:, order]
        indices = rng.integers(len(reference), size=(replicates, len(reference)))
        for key, errors in aligned.items():
            sampled[key][point] = np.stack([curve[indices].sum(axis=-1) for curve in errors], axis=-1)
    return sampled


def summarize(seed, channel, names, snr, frames, counts, sampled_counts, comparisons, *, point_only=()):
    """Build x10 and paired delta rows for one seed and channel."""
    values, kinds = x10(snr, counts, frames)
    bounds = x10_bounds(values, kinds)
    sampled = x10_bounds(*x10(snr, sampled_counts, frames))
    x_rows = [dict(seed=seed, channel=channel, receiver=name, x10=float(value), kind=str(kind),
                   x10_lo=float(lo), x10_hi=float(hi))
              for name, value, kind, (lo, hi) in zip(names, values, kinds, bounds, strict=True)]
    indices = {name: i for i, name in enumerate(names)}
    delta_rows = []
    for effect, pairs in comparisons.items():
        for a, b in pairs:
            i, j = indices[a], indices[b]
            lo, hi = map(float, difference_bounds(bounds[i], bounds[j]))
            row = dict(effect=effect, seed=seed, channel=channel, a=a, b=b,
                       delta_lo=lo, delta_hi=hi, delta=lo if lo == hi else None)
            if effect not in point_only:
                samples = difference_bounds(sampled[:, i], sampled[:, j])
                row.update(ci_lo=percentile_bound(samples[:, 0], 2.5, "lower"),
                           ci_hi=percentile_bound(samples[:, 1], 97.5, "higher"))
            row["censored"] = bool(np.isinf([lo, hi, row.get("ci_lo", 0), row.get("ci_hi", 0)]).any())
            delta_rows.append(row)
    return x_rows, delta_rows


def winner(intervals, arm_order):
    """Return the arm whose upper bound precedes every other lower bound."""
    for i, arm in enumerate(arm_order):
        upper = intervals[arm][1]
        if all(upper < intervals[other][0] or (upper == intervals[other][0] and i < j)
               for j, other in enumerate(arm_order) if i != j):
            return arm
    return None


def comparison_tables(comparisons, delta_rows, seeds, channels):
    """Group single-factor differences by pair and channel for reporting."""
    deltas = {(row["effect"], row["channel"], row["seed"], row["a"], row["b"]): row for row in delta_rows}
    return {
        effect: [dict(channel=channel, a=a, b=b,
                      rows=[deltas[effect, channel, seed, a, b] for seed in seeds])
                 for a, b in pairs for channel in channels]
        for effect, pairs in comparisons.items()
    }


def two_repeats_detected(rows):
    return len(rows) == 2 and (all(row["ci_hi"] < 0 for row in rows) or all(row["ci_lo"] > 0 for row in rows))
