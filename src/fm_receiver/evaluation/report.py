"""Validate paired evaluation rows and produce combined tables and plots."""

from collections import defaultdict
import math
from pathlib import Path
import re
from shutil import copytree

from .artifacts import write_csv
from .metrics import cluster95, wilson95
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
    layout = {}
    if manifest.get("layout_version") == 2:
        from .paired import mu_layout, validate_mu_point
        layout = mu_layout(manifest)
    else:
        require_legacy_manifest(manifest, "Evaluation report", "Expected a v2 evaluation manifest for multi-user data.")
    ue_table = layout.get("ue_table")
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
    if (requested or layout) and set(requested) != set(points):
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
        if layout:
            validate_mu_point(values, receivers, ue_table, tb_size, requested[point], fixed=fixed)
            for row in values:
                if row["ue"] is None:
                    row.update(cluster95(row["frame_block_error_histogram"]))
                else:
                    row.update(wilson95(row["block_errors"], row["total_blocks"]))
            continue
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
    return dataset_name, rows, layout


def _display_channel(channel, layout):
    return "tdl-b" if channel == "double-tdl" and layout.get("num_tx") == 1 else channel


def _display_ue(row):
    if row["ue"] is None:
        return "Overall"
    return f"UE {row['ue']} (port {row['port']}, RNTI {row['rnti']})"


def _plot(output, evaluations, rate, total, y_label, *, wide=False):
    import matplotlib.pyplot as plt

    panels = [(directory, _display_channel(channel, layout), layout,
               [row for row in rows if row["channel"] == channel])
              for directory, rows, layout in evaluations for channel in dict.fromkeys(row["channel"] for row in rows)
              if channel is not None]
    cols = min(3 if wide else 2, len(panels))
    nrows = (len(panels) + cols - 1) // cols
    fig, axes = plt.subplots(nrows, cols, figsize=((7 if wide else 6) * cols, 4 * nrows),
                            sharey=True, squeeze=False)
    if wide:
        names = list(dict.fromkeys(row["receiver"] for _, rows, _ in evaluations for row in rows))
        colors = plt.get_cmap("tab20").colors
        styles = {name: {"color": colors[i % len(colors)], "linestyle": ("-", "--", ":", "-.")[i % 4]}
                  for i, name in enumerate(names)}
    for axis, (directory, channel, layout, rows) in zip(axes.flat, panels):
        groups = defaultdict(list)
        for row in rows:
            if wide and row.get("ue") is not None:
                continue
            name = f"{row['receiver']} · {_display_ue(row)}" if layout and not wide else row["receiver"]
            groups[name].append(row)
        for name, group in groups.items():
            values = sorted(group, key=lambda row: row["snr_db"])
            line, = axis.semilogy([row["snr_db"] for row in values],
                                  [row[rate] or 1 / row[total] for row in values], label=name,
                                  **(styles[name] if wide else {"linestyle": "-"}))
            for marker, subset in (("o", [row for row in values if row[rate]]),
                                   ("v", [row for row in values if not row[rate]])):
                axis.scatter([row["snr_db"] for row in subset],
                             [row[rate] or 1 / row[total] for row in subset], marker=marker, color=line.get_color())
        source = f"{directory.parent.name}/{directory.name}" if directory.name == "output" else directory.name
        axis.set(title=f"{channel.upper()} · {source}", xlabel="Data-symbol Es/N0 (dB)", ylabel=y_label)
        axis.grid(True, which="both", alpha=.3)
        if not wide:
            axis.legend()
    for axis in list(axes.flat)[len(panels):]:
        axis.set_visible(False)
    fig.suptitle("Downward triangles mark zero observed errors at 1/N")
    if wide:
        handles = [plt.Line2D([], [], label=name, **style) for name, style in styles.items()]
        fig.legend(handles=handles, loc="lower center", ncols=min(len(handles), 8), fontsize=9)
    fig.tight_layout(rect=(0, .06 if wide else 0, 1, 1))
    for extension in ("png", "pdf"):
        fig.savefig(output / f"{rate}_all.{extension}", dpi=180)
    plt.close(fig)


def build_report(directories, output, *, wide=False, analyses=()):
    directories = [Path(directory) for directory in directories]
    analyses = [Path(directory) for directory in analyses]
    if not directories:
        raise ValueError("At least one evaluation directory is required")
    output = output_path(output, *directories, *analyses)
    require_empty_output(output)
    evaluations = [(directory, *_validated_rows(directory)) for directory in directories]
    curves = [(directory, rows, layout) for directory, _, rows, layout in evaluations
              if any(row["channel"] is not None for row in rows)]
    links = ("[Combined counts and 95% intervals](metrics_all.csv)" if any(layout for _, _, _, layout in evaluations)
             else "[Combined counts and Wilson intervals](metrics_all.csv)")
    if curves:
        links += " · BLER [PNG](bler_all.png) [PDF](bler_all.pdf) · BER [PNG](ber_all.png) [PDF](ber_all.pdf)"
    lines = ["# Paired receiver evaluation", "", links, ""]
    for directory, _, _, _ in evaluations:
        manifest = read_json(directory / "manifest.json")
        pusch = manifest.get("pusch")
        if pusch is None:
            continue
        if pusch != manifest["identity"].get("pusch"):
            raise ValueError(f"Inconsistent PUSCH identity in {directory}")
        lines += [f"- {directory}: table {pusch['mcs_table']} MCS {pusch['mcs_index']}, "
                  f"Qm={pusch['num_bits_per_symbol']}, K/E={pusch['tb_size']}/{pusch['num_coded_bits']}, "
                  f"target rate {pusch['target_coderate']:.5f}, TB/E {pusch['effective_information_coderate']:.5f}, "
                  f"(TB+CRC)/E {pusch['effective_coderate_with_crc']:.5f}, "
                  f"{pusch['ldpc_base_graph'].upper()}/Z={pusch['ldpc']['z']}, {pusch['codec']['tb_crc']}."]
        for name, detector in manifest["receivers"].items():
            options = ", ".join(f"{key}={detector[key]}" for key in ("k", "l", "beta", "microbatch", "re_chunk",
                                                                    "candidate_chunk") if key in detector)
            if options:
                lines.append(f"  - {name} ({options})")
        lines.append("")
    copies = {}
    for directory in analyses:
        manifest = read_json(directory / "manifest.json")
        topology = manifest.get("topology", "")
        if (manifest.get("status") != "completed" or not isinstance(topology, str)
                or not re.fullmatch(r"u\d+r\d+", topology)
                or topology in copies or not (directory / "README.md").is_file()):
            raise ValueError(f"Invalid topology analysis: {directory}")
        copies[topology] = directory
        label = {"c_turbo_analysis": "turbo receiver analysis",
                 "c2_analysis": "C2 feedback analysis",
                 "c3_analysis": "C3 input and capacity ablations",
                 "c4_analysis": "C4 pilot dependence and 64QAM raw-LS",
                 "c5_analysis": "C5 pilot IQ masking",
                 "c6_analysis": "C6 MCS 9 pilot IQ masking",
                 "c7_analysis": "C7 MCS 9 raw LS and pilot IQ masking",
                 "c8_analysis": "C8 MCS 9 raw LS and pilot IQ masking for B1-mob and B1-turbo",
                 "nrx_long_analysis": "NRX training budget analysis",
                 "multi_mcs_analysis": "MCS 9, 16 and 22 comparison"}.get(manifest.get("kind"),
                                                                       "paired analysis and MD training checks")
        lines.append(f"- [{topology} {label}](analysis/{topology}/README.md)")
    if wide:
        lines.extend(["", "The plots show overall curves. The combined CSV includes counts and intervals for every UE.", ""])
    for directory, dataset_name, rows, layout in (() if wide else evaluations):
        lines += [f"## {directory}", ""]
        if layout:
            lines += ["Overall BLER intervals resample complete frames. Per-UE intervals use Wilson's method.", ""]
            if any(row["channel"] == "double-tdl" for row in rows):
                if layout["num_tx"] == 1:
                    lines += ["TDL-B uses the first link of this project's Double-TDL setting.", ""]
                else:
                    lines += ["Double-TDL uses this project's setting with normalized TDL-B/TDL-C and Es/N0.", ""]
                lines += ["The original NRX setup uses fixed profiles, unnormalized channels and Eb/N0. "
                          "Numerical comparisons require matched channel and SNR settings.", ""]
            lines += ["| Channel | Es/N0 (dB) | Receiver | UE | Frames | TBs | BLER | BLER 95% | BER |",
                      "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
        else:
            lines += ["| Channel | Es/N0 (dB) | Receiver | TBs | BLER | Wilson 95% | BER |",
                      "| --- | ---: | --- | ---: | ---: | ---: | ---: |"]
        for row in rows:
            channel = dataset_name if row["channel"] is None else row["channel"]
            snr = "" if row["snr_db"] is None else f"{row['snr_db']:g}"
            label = f"{_display_ue(row)} | {row['frames']} | " if layout else ""
            interval = "bler_cluster95" if layout and row["ue"] is None else "bler_wilson95"
            lines.append(f"| {_display_channel(channel, layout)} | {snr} | {row['receiver']} | "
                         f"{label}{row['total_blocks']} | {row['bler']:.6g} | "
                         f"[{row[f'{interval}_lower']:.6g}, {row[f'{interval}_upper']:.6g}] | {row['ber']:.6g} |")
        lines.append("")
    with empty_output(output):
        for topology, directory in copies.items():
            copytree(directory, output / "analysis" / topology)
        write_csv(output / "metrics_all.csv", [row for _, _, rows, _ in evaluations for row in rows])
        if curves:
            _plot(output, curves, "bler", "total_blocks", "TB BLER", wide=wide)
            _plot(output, curves, "ber", "total_bits", "TB BER", wide=wide)
        (output / "README.md").write_text("\n".join(lines))
