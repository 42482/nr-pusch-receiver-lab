#!/usr/bin/env python3
"""Prepare a pinned NRX experiment for the isolated TensorFlow worker."""

import argparse
from pathlib import Path
import subprocess

from fm_receiver.config import load_experiment
from fm_receiver.data.shards import write_json
from fm_receiver.nrx.experiment import resolve_native_experiment
from fm_receiver.nrx.upstream import prepare_sources
from fm_receiver.paths import data_path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--portable", action="store_true",
                        help="Store pinned sources alongside the experiment descriptor")
    args = parser.parse_args()
    try:
        output = data_path(args.output)
        if args.output.expanduser().is_symlink() or output.exists():
            raise FileExistsError(f"Output file already exists: {args.output}")
        experiment, _ = load_experiment(args.experiment)
        if experiment.receiver.kind != "nrx":
            raise ValueError("nrx_prepare requires an NRX experiment")
        subprocess.run([str(ROOT / ".conda/nrx-reference/bin/python"), "-I",
                        str(ROOT / "src/fm_receiver/nrx/environment.py"), str(ROOT)], check=True,
                       stdout=subprocess.DEVNULL)
        destination = data_path(output.parent / "upstream") if args.portable else None
        upstream = prepare_sources(ROOT, experiment.source, destination=destination)
        if args.portable:
            upstream["upstream"] = destination.name
        write_json(output, resolve_native_experiment(experiment, ROOT, upstream), overwrite=False)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
