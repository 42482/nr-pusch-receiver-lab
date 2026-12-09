#!/usr/bin/env python3
"""Build the C7 report from the verified analysis and its bound evaluations."""

from functools import partial
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import c7_common as c7, report_c6 as shared  # noqa: E402
from scripts.check_c7_gate_failure import read_qualification  # noqa: E402

report = partial(shared.report, study=c7, qualification_reader=read_qualification)


if __name__ == "__main__":
    shared.main(report_fn=report, description=__doc__)
