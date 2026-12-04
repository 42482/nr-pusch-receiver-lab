#!/usr/bin/env python3
"""Verify M5 training artifacts or a C2 B1 artifact for one topology and seed."""

import argparse
from pathlib import Path
from shutil import copyfile

from fm_receiver.data import shards
from fm_receiver.paths import output_path
from fm_receiver.training.m5 import check_training


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b1", required=True, type=Path)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--nrx", type=Path)
    selection.add_argument("--b1-c2", choices=("mob", "turbo"))
    parser.add_argument("--topology", required=True, choices=("u1r4", "u2r4"))
    parser.add_argument("--seed", required=True, type=int, choices=(42, 43))
    parser.add_argument("--mcs", type=int, choices=(9, 16, 22), default=9)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    try:
        if args.b1_c2:
            from fm_receiver.training.c2 import check_c2_training

            if args.mcs != 9:
                parser.error("--b1-c2 requires MCS 9")
            output = output_path(args.output, args.b1)
            manifest = check_c2_training(args.b1, args.b1_c2, args.topology, args.seed, smoke=args.smoke)
        else:
            output = output_path(args.output, args.b1, args.nrx)
            manifest = check_training(args.b1, args.nrx, args.topology, args.seed, smoke=args.smoke, mcs=args.mcs)
        with shards.empty_output(output):
            if args.b1_c2:
                history = output / "history.jsonl"
                copyfile(args.b1 / "history.jsonl", history)
                if shards.sha256(history) != manifest["validation_history_sha256"]:
                    raise ValueError("Copied C2 validation history SHA256 differs")
            shards.write_json(output / "manifest.json", manifest)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
