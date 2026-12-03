#!/usr/bin/env python3
"""Verify the B1 and NRX training artifacts for one M5 topology and seed."""

import argparse
from pathlib import Path

from fm_receiver.data import shards
from fm_receiver.paths import output_path
from fm_receiver.training.m5 import check_training


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b1", required=True, type=Path)
    parser.add_argument("--nrx", required=True, type=Path)
    parser.add_argument("--topology", required=True, choices=("u1r4", "u2r4"))
    parser.add_argument("--seed", required=True, type=int, choices=(42, 43))
    parser.add_argument("--mcs", type=int, choices=(9, 16, 22), default=9)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    try:
        output = output_path(args.output, args.b1, args.nrx)
        manifest = check_training(args.b1, args.nrx, args.topology, args.seed, smoke=args.smoke, mcs=args.mcs)
        with shards.empty_output(output):
            shards.write_json(output / "manifest.json", manifest)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
