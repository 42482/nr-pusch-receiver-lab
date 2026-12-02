"""Validate paired evaluation rows and produce combined tables and plots."""

from collections import defaultdict
import math
from pathlib import Path

from .artifacts import write_csv
from .metrics import wilson95
from ..data.shards import empty_output, read_json, require_legacy_manifest
from ..paths import output_path, require_empty_output


def _point(row):
    if not isinstance(row, dict) or not {"channel", "snr_db"} <= row.keys():
        raise ValueError("Expected channel and SNR fields")
    channel, snr = row["channel"], row["snr_db"]
    if channel is None and snr is None:
        return channel, snr
    if isinstance(channel, str) and channel.strip() and type(snr) in (int, float):
        try:
            if math.isfinite(snr):
                return channel, snr
        except OverflowError:
            pass
    raise ValueError("Expected a channel and finite numeric SNR, or both null")


def _validated_rows(directory):
    manifest = read_json(directory / "manifest.json")
    if (not isinstance(manifest, dict) or manifest.get("status") != "completed"
            or manifest.get("paired_observations") is not True):
        raise ValueError(f"Evaluation is incomplete: {directory}")
    require_legacy_manifest(manifest, "Evaluation report", "Multi-user reporting is planned for M3.")
    dataset_name = manifest.get("dataset_name", directory.name)
    if not isinstance(dataset_name, str) or not dataset_name.strip():
        raise ValueError("Expected a dataset name")
    rows = read_json(directory / "metrics.json")
    if not isinstance(rows, list) or not rows or manifest.get("rows", len(rows)) != len(rows):
        raise ValueError("Evaluation row count differs")
    points = defaultdict(list)
    for row in rows:
        point = _point(row)
        if not isinstance(row.get("receiver"), str) or not row["receiver"].strip():
            raise ValueError("Expected a receiver name")
        if any(type(row.get(key)) is not int for key in ("total_blocks", "total_bits")):
            raise ValueError("Invalid sample count")
        points[point].append(row)
    entries = manifest.get("points", [])
    if not isinstance(entries, list):
        raise ValueError("Expected a list of evaluation points")
    requested = {}
    for entry in entries:
        point = _point(entry)
        frames = entry.get("frames")
        if type(frames) is not int or frames <= 0 or point in requested:
            raise ValueError(f"Invalid evaluation point: {point}")
        requested[point] = frames
    if requested and set(requested) != set(points):
        raise ValueError("Evaluation point coverage differs")
    receivers = manifest.get("receivers", {})
    rule = manifest.get("evaluation", {})
    if not isinstance(receivers, dict) or not isinstance(rule, dict):
        raise ValueError("Invalid evaluation receivers or stop rule")
    receivers = set(receivers)
    fixed = rule.get("stop") == "fixed"
    tb_size = manifest.get("tb_size")
    if tb_size is not None and (type(tb_size) is not int or tb_size <= 0):
        raise ValueError("Invalid transport block size")
    for point, values in points.items():
        names = {row["receiver"] for row in values}
        if len(names) != len(values) or (receivers and names != receivers):
            raise ValueError(f"Receiver coverage differs at {point}")
        digest_fields = ["input_sha256"]
        if any("observation_sha256" in row for row in values):
            digest_fields.append("observation_sha256")
        for field in digest_fields:
            digest = values[0].get(field)
            if not isinstance(digest, str) or not digest or any(row.get(field) != digest for row in values):
                raise ValueError(f"Receivers did not use paired inputs at {point} ({field})")
        totals = {(row["total_blocks"], row["total_bits"]) for row in values}
        if len(totals) != 1:
            raise ValueError(f"Paired sample counts differ at {point}")
        blocks, bits = next(iter(totals))
        expected = requested.get(point, blocks)
        if (not 0 < blocks <= expected
                or (fixed and blocks != expected) or bits <= 0 or bits % blocks
                or (tb_size is not None and bits != blocks * tb_size)):
            raise ValueError(f"Invalid sample count at {point}")
        for row in values:
            count_fields = {"bit_errors": bits, "block_errors": blocks, "crc_failures": blocks}
            if any(type(row.get(key)) is not int or not 0 <= row[key] <= limit for key, limit in count_fields.items()):
                raise ValueError(f"Invalid error counts at {point}")
            if any(type(row.get(key)) not in (int, float) or not 0 <= row[key] <= 1 for key in ("bler", "ber")):
                raise ValueError(f"Invalid error rates at {point}")
            if (not math.isclose(row["bler"], row["block_errors"] / blocks)
                    or not math.isclose(row["ber"], row["bit_errors"] / bits)):
                raise ValueError(f"Error rates differ from counts at {point}")
            row.update(wilson95(row["block_errors"], blocks))
    return dataset_name, rows


def _plot(output, evaluations, rate, total, y_label):
    import matplotlib.pyplot as plt

    panels = [(directory, channel, [row for row in rows if row["channel"] == channel])
              for directory, rows in evaluations for channel in dict.fromkeys(row["channel"] for row in rows)
              if channel is not None]
    cols = min(2, len(panels))
    nrows = (len(panels) + cols - 1) // cols
    fig, axes = plt.subplots(nrows, cols, figsize=(6 * cols, 4 * nrows), sharey=True, squeeze=False)
    for axis, (directory, channel, rows) in zip(axes.flat, panels):
        for name in dict.fromkeys(row["receiver"] for row in rows):
            values = sorted((row for row in rows if row["receiver"] == name), key=lambda row: row["snr_db"])
            line, = axis.semilogy([row["snr_db"] for row in values],
                                  [row[rate] or 1 / row[total] for row in values], "-", label=name)
            for marker, subset in (("o", [row for row in values if row[rate]]),
                                   ("v", [row for row in values if not row[rate]])):
                axis.scatter([row["snr_db"] for row in subset],
                             [row[rate] or 1 / row[total] for row in subset], marker=marker, color=line.get_color())
        source = f"{directory.parent.name}/{directory.name}" if directory.name == "output" else directory.name
        axis.set(title=f"{channel.upper()} · {source}", xlabel="Data-symbol Es/N0 (dB)", ylabel=y_label)
        axis.grid(True, which="both", alpha=.3)
        axis.legend()
    for axis in list(axes.flat)[len(panels):]:
        axis.set_visible(False)
    fig.suptitle("Downward triangles mark zero observed errors at 1/N")
    fig.tight_layout()
    for extension in ("png", "pdf"):
        fig.savefig(output / f"{rate}_all.{extension}", dpi=180)
    plt.close(fig)


def build_report(directories, output):
    directories = [Path(directory) for directory in directories]
    if not directories:
        raise ValueError("At least one evaluation directory is required")
    output = output_path(output, *directories)
    require_empty_output(output)
    evaluations = [(directory, *_validated_rows(directory)) for directory in directories]
    curves = [(directory, rows) for directory, _, rows in evaluations if any(row["channel"] is not None for row in rows)]
    links = "[Combined counts and Wilson intervals](metrics_all.csv)"
    if curves:
        links += " · BLER [PNG](bler_all.png) [PDF](bler_all.pdf) · BER [PNG](ber_all.png) [PDF](ber_all.pdf)"
    lines = ["# Paired receiver evaluation", "", links, ""]
    for directory, dataset_name, rows in evaluations:
        lines += [f"## {directory}", "",
                  "| Channel | Es/N0 (dB) | Receiver | TBs | BLER | Wilson 95% | BER |",
                  "| --- | ---: | --- | ---: | ---: | ---: | ---: |"]
        for row in rows:
            channel = dataset_name if row["channel"] is None else row["channel"]
            snr = "" if row["snr_db"] is None else f"{row['snr_db']:g}"
            lines.append(f"| {channel} | {snr} | {row['receiver']} | {row['total_blocks']} | "
                         f"{row['bler']:.6g} | [{row['bler_wilson95_lower']:.6g}, "
                         f"{row['bler_wilson95_upper']:.6g}] | {row['ber']:.6g} |")
        lines.append("")
    with empty_output(output):
        write_csv(output / "metrics_all.csv", [row for _, _, rows in evaluations for row in rows])
        if curves:
            _plot(output, curves, "bler", "total_blocks", "TB BLER")
            _plot(output, curves, "ber", "total_bits", "TB BER")
        (output / "README.md").write_text("\n".join(lines))
