#!/usr/bin/env python3
"""Generate or byte-check the C8 main and gate fallback pipelines."""

from functools import partial
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import c8_common as c8, generate_c6_pipelines as shared  # noqa: E402

main_graph = partial(shared.main_graph, study=c8, arms=c8.ARMS, local_arms=c8.ARMS)
fallback_graph = partial(shared.fallback_graph, study=c8)

if __name__ == "__main__":
    shared.generate(c8, main_graph, fallback_graph, generator="scripts/generate_c8_pipelines.py", description=__doc__)
