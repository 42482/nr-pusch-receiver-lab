#!/usr/bin/env python3
"""Generate the local-only C7 main and gate fallback pipelines."""

import argparse
from functools import partial
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import c7_common as c7, generate_c6_pipelines as shared  # noqa: E402

main_graph = partial(shared.main_graph, study=c7, arms=c7.ARMS, local_arms=c7.ARMS)
fallback_graph = partial(shared.fallback_graph, study=c7)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare the generated TOML bytes")
    args = parser.parse_args()
    for name, build in ((c7.MAIN_PIPELINE, main_graph), (c7.FALLBACK_PIPELINE, fallback_graph)):
        path = shared.PIPELINES / f"{name}.toml"
        rendered = shared.render(name, build(), generator="scripts/generate_c7_pipelines.py", nrx=False)
        data = rendered.encode("utf-8")
        if args.check:
            if not path.is_file() or path.read_bytes() != data:
                parser.error(f"Out-of-date generated pipeline {path}")
        else:
            path.write_bytes(data)


if __name__ == "__main__":
    main()
