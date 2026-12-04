#!/usr/bin/env python3
"""Verify that a v2 testset's generation coordinates pair across DMRS slots."""

import argparse
from dataclasses import replace
from pathlib import Path

from fm_receiver.config import load_link_config, load_testset
from fm_receiver.data import shards
from fm_receiver.data.slot_pair import probe_slot_pair
from fm_receiver.paths import output_path
from fm_receiver.runtime import resolve_device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--testset", type=Path, required=True)
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--target-system", type=Path)
    target.add_argument("--slot", type=int, default=7)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--channel", default="tdl-a")
    parser.add_argument("--snr-db", type=float, default=2.)
    parser.add_argument("--frame-offset", type=int, default=0)
    parser.add_argument("--frames", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        testset, source, _ = load_testset(args.testset)
        if args.target_system is None:
            target = replace(source, system=replace(source.system, slot_number=args.slot)).validate()
        else:
            target, _ = load_link_config(args.target_system)
        output = output_path(args.output, args.testset, *([args.target_system] if args.target_system else []))
        record = probe_slot_pair(testset, source, target, device=resolve_device(args.device),
                                 channel=args.channel, snr_db=args.snr_db,
                                 offset=args.frame_offset, frames=args.frames)
        with shards.empty_output(output):
            shards.write_json(output / "manifest.json", record)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
