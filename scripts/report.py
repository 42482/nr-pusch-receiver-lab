#!/usr/bin/env python3
"""Combine paired evaluations into CSV, plots and Markdown tables."""

import argparse
from pathlib import Path

from fm_receiver.paths import data_path
from fm_receiver.runtime import prepare_cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluations", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wide", action="store_true", help="Plot overall curves with legends for many receivers")
    parser.add_argument("--analysis", action="append", type=Path, default=[], help="Include a topology analysis")
    args = parser.parse_args()
    prepare_cache(Path(__file__).resolve().parents[1])
    from fm_receiver.evaluation.report import build_report

    try:
        build_report(args.evaluations, data_path(args.output), wide=args.wide, analyses=args.analysis)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
