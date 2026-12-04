#!/usr/bin/env python3
"""Native TensorFlow worker. Predict with --checkpoint-dir DIR --checkpoint last|best|anchor40k."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fm_receiver.nrx.native import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main(ROOT))
