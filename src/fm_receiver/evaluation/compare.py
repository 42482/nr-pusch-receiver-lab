"""Threshold crossings and paired bootstrap for persisted receiver evaluations."""

from collections import defaultdict
from pathlib import Path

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
    (frames,). Boolean errors have shape (receivers, frames) for v1 or
    (receivers, frames, users) for v2. Counts replace the frame axis with
    a leading replicate axis. Use compare_evaluations to validate persisted v2 inputs.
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
            if (errors.ndim not in (2, 3) or errors.dtype != np.bool_ or errors.shape[1] != len(ids)
                    or (errors.ndim == 3 and errors.shape[2] not in (1, 2))):
                raise ValueError(f"Invalid block error array at {point}, seed {key}")
            aligned[key] = errors[:, order]
        indices = rng.integers(len(reference), size=(replicates, len(reference)))
        for key, errors in aligned.items():
            sampled[key][point] = np.stack([curve[indices].sum(axis=1) for curve in errors], axis=1)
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


def _load_mu_evaluation(directory):
    from .paired import mu_layout, read_per_frame, validate_mu_point
    from ..data.shards import read_json

    directory = Path(directory)
    manifest = read_json(directory / "manifest.json")
    layout = mu_layout(manifest)
    if (not layout or manifest.get("status") != "completed" or manifest.get("paired_observations") is not True
            or not manifest.get("per_frame")):
        raise ValueError("Expected a completed v2 paired evaluation with per-frame results")
    identity = manifest["identity"]
    dataset = manifest.get("dataset_sha256")
    if not isinstance(dataset, str) or not dataset or dataset != identity.get("dataset_sha256"):
        raise ValueError("Evaluation dataset identity differs")
    names = identity["receiver_order"]
    if not names or len(set(names)) != len(names) or set(names) != manifest["receivers"].keys():
        raise ValueError("Evaluation receiver identity differs")

    def point(entry):
        channel, snr = entry["channel"], entry["snr_db"]
        if not isinstance(channel, str) or not channel or type(snr) not in (int, float) or not np.isfinite(snr):
            raise ValueError("x10 requires test points with a channel and finite SNR")
        return channel, snr

    rows = read_json(directory / "metrics.json")
    grouped = defaultdict(list)
    for row in rows:
        grouped[point(row)].append(row)
    requested = {point(entry): entry["frames"] for entry in manifest["points"]}
    entries = manifest["per_frame"]
    if (len(rows) != manifest["rows"] or len(requested) != len(manifest["points"])
            or identity["points"] != [list(key) for key in requested]
            or tuple(map(point, entries)) != tuple(requested) or requested.keys() != grouped.keys()):
        raise ValueError("Evaluation point coverage differs")
    tb_size = manifest["tb_size"]
    ids, errors, digests, seen_ids = {}, {}, {}, set()
    for entry in entries:
        key = point(entry)
        values = grouped[key]
        frames = validate_mu_point(values, names, layout["ue_table"], tb_size, requested[key],
                                   fixed=manifest["evaluation"]["stop"] == "fixed")
        if entry["frames"] != frames:
            raise ValueError(f"Per-frame coverage differs at {key}")
        arrays = read_per_frame(directory, entry, values, tb_size, ue_table=layout["ue_table"])
        ids[key] = arrays["frame_ids"]
        if not seen_ids.isdisjoint(ids[key]):
            raise ValueError(f"Repeated frame IDs across points at {key}")
        seen_ids.update(ids[key])
        errors[key] = np.stack([arrays[f"{name}/tb_error"] for name in names])
        digests[key] = tuple(values[0][field] for field in ("input_sha256", "observation_sha256"))
    return (dataset, layout, requested, tb_size), names, ids, errors, digests


def compare_evaluations(evaluations, comparisons=None, *, replicates=10000, seed=0):
    """Return overall and per-UE x10/delta rows for seed -> v2 evaluation directory.

    Comparisons maps an effect name to receiver pairs (a, b) for x10(a) - x10(b).
    All evaluated receivers and training seeds share the same bootstrap draws.
    """
    from .metrics import ue_labels

    if not evaluations:
        raise ValueError("Provide at least one v2 evaluation")
    reference = None
    names, ids, errors = {}, {}, {}
    comparisons = {effect: tuple(pairs) for effect, pairs in (comparisons or {}).items()}
    for key, directory in evaluations.items():
        identity, names[key], ids[key], errors[key], digests = _load_mu_evaluation(directory)
        if reference is None:
            reference = identity
            first_ids = ids[key]
            first_digests = digests
        elif identity != reference:
            raise ValueError("Evaluation dataset, point coverage or ordered UE layout differs")
        elif any(not np.array_equal(first_ids[point], values) for point, values in ids[key].items()):
            raise ValueError("Evaluation frame IDs or order differ")
        elif digests != first_digests:
            raise ValueError("Evaluation paired input digests differ")
        if any(name not in names[key] for pairs in comparisons.values() for pair in pairs for name in pair):
            raise ValueError(f"Comparison receiver is missing for seed {key}")

    sampled = bootstrap_counts(ids, errors, replicates, seed=seed)
    _, layout, points, _ = reference
    users = layout["num_tx"]
    labels = ue_labels(layout["ue_table"])
    x_rows, delta_rows = [], []
    for key in evaluations:
        for channel in sorted({channel for channel, _ in points}):
            grid = sorted(point for point in points if point[0] == channel)
            snrs = [snr for _, snr in grid]
            frames = np.array([len(ids[key][point]) for point in grid])
            counts = np.stack([errors[key][point].sum(axis=1) for point in grid], axis=-1)
            draws = np.stack([sampled[key][point] for point in grid], axis=-1)
            for label in labels:
                ue = label["ue"]
                if ue is None:
                    actual, resampled, totals = counts.sum(axis=1), draws.sum(axis=2), frames * users
                else:
                    actual, resampled, totals = counts[:, ue], draws[:, :, ue], frames
                xs, deltas = summarize(key, channel, names[key], snrs, totals, actual, resampled, comparisons)
                x_rows.extend(row | label for row in xs)
                delta_rows.extend(row | label for row in deltas)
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
