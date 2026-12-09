#!/usr/bin/env python3
"""Evaluate H0 against the reference for one seed and dataset role."""

from functools import partial
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import c7_common as c7, evaluate_c6 as shared  # noqa: E402

evaluate_arm = partial(shared.evaluate_arm, study=c7)


if __name__ == "__main__":
    shared.main(study=c7, description=__doc__)
