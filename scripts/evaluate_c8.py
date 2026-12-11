#!/usr/bin/env python3
"""Evaluate one C8 arm and seed on a frozen dataset."""

from functools import partial
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import c8_common as c8, evaluate_c6 as shared  # noqa: E402

evaluate_arm = partial(shared.evaluate_arm, study=c8)

if __name__ == "__main__":
    shared.main(study=c8, description=__doc__)
