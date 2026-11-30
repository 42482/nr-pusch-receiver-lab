#!/usr/bin/env python3
"""Verify dataset shards, optionally checking their labels with the common BP decoder."""

import argparse
from pathlib import Path

from fm_receiver.paths import output_path
from fm_receiver.runtime import prepare_cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--oracle", action="store_true")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    prepare_cache(Path(__file__).resolve().parents[1])
    from fm_receiver.evaluation.oracle import check_dataset

    try:
        check_dataset(args.dataset, output_path(args.output, args.dataset), oracle=args.oracle, device=args.device)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
