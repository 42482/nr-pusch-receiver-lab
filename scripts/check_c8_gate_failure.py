#!/usr/bin/env python3
"""Inspect terminal C8 gate dispatches or qualify a pure formal gate failure.

Use the controller-only worker configuration for preflight and start.
Wait for the controller to exit, then use --inspect. An overfit_failed
gate rules out resume. A fallback_eligible result permits the C8 fallback
graph. Preserve the main run on mixed or unconfirmed failures.

On no_overfit_failed, verify each unknown job before using --reset-unknown.
Read the training manifests and cumulative elapsed times before any resume.
If any trainer has exhausted its configured 12 hours, preserve the run
and report the failure. Controller deadlines and worker limits can be
extended separately with --max-hours and --job-max-hours.
"""

from functools import partial
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import c8_common as c8, check_c7_gate_failure as shared  # noqa: E402
from scripts.check_c5_gate_failure import qualify_gate_failures  # noqa: E402

KIND = "c8_gate_fallback_qualification"


def qualify(main_run):
    with shared.stopped_controller(main_run):
        return qualify_gate_failures(main_run, c8, kind=KIND,
                                     verify_gate=partial(shared.gate_status, study=c8))


inspect = partial(shared.inspect, study=c8, qualifier=qualify)
read_qualification = partial(shared.read_qualification, qualifier=qualify, label="C8")

if __name__ == "__main__":
    shared.main(study=c8, qualifier=qualify, inspector=inspect, description=__doc__)
