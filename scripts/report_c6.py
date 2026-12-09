#!/usr/bin/env python3
"""Build the C6 report from the evaluations bound by its analysis."""

import argparse
from pathlib import Path
import sys

from fm_receiver.data import shards
from fm_receiver.paths import output_path
from fm_receiver.runtime import prepare_cache

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import c6_common as c6  # noqa: E402
from scripts.analyze_c5 import evaluation_digests  # noqa: E402
from scripts.check_c6_gate_failure import read_qualification  # noqa: E402


def report(main_run, analysis, output, *, qualification=None, study=c6, qualification_reader=read_qualification):
    from fm_receiver.evaluation.report import build_report

    failed = [] if qualification is None else qualification_reader(main_run, qualification)
    evaluations = study.report_inputs(main_run, failed)
    output = output_path(output, *evaluations, analysis, *((main_run,) if qualification is not None else ()))
    manifest = shards.read_json(analysis / "manifest.json")
    label = study.MAIN_PIPELINE.split("_", 1)[0]
    if (manifest["kind"] != f"{label}_analysis" or manifest["failed_gates"] != [list(pair) for pair in failed]
            or manifest["report_evaluations"] != evaluation_digests(evaluations)):
        raise ValueError(f"{label.upper()} report inputs differ from the verified analysis")
    build_report(evaluations, output, wide=True, analyses=[analysis])


def main(*, report_fn=report, description=__doc__):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--main-run", type=Path, required=True)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--qualification", type=Path)
    args = parser.parse_args()
    prepare_cache(ROOT)
    try:
        report_fn(args.main_run, args.analysis, args.output, qualification=args.qualification)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
