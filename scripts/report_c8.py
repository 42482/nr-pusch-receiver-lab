#!/usr/bin/env python3
"""Build the C8 report from the evaluations bound by its analysis."""

from functools import partial
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import c8_common as c8, report_c6 as shared  # noqa: E402
from scripts.check_c8_gate_failure import read_qualification  # noqa: E402

report = partial(shared.report, study=c8, qualification_reader=read_qualification)

if __name__ == "__main__":
    shared.main(report_fn=report, description=__doc__)
