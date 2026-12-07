#!/usr/bin/env python3
"""Qualify a formal C6 run whose only failures were overfit gates."""

import argparse
import json
from pathlib import Path
import sys

from fm_receiver.data import shards
from fm_receiver.paths import output_path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import c6_common as c6  # noqa: E402
from scripts.check_c5_gate_failure import qualify_gate_failures  # noqa: E402


def qualify(main_run):
    return qualify_gate_failures(main_run, c6, kind="c6_gate_fallback_qualification")


def read_qualification(main_run, path):
    record = json.loads(path.read_bytes())
    if record != qualify(main_run):
        raise ValueError("The main run or report inputs changed since C6 gate fallback qualification")
    return [tuple(pair) for pair in record["failed_gates"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        output = output_path(args.output, args.main_run, *c6.datasets().values())
        record = qualify(args.main_run)
        with shards.empty_output(output):
            shards.write_json(output / "manifest.json", record)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
