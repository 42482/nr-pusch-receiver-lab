#!/usr/bin/env python3
"""Check raw-LS masking for J1 and every forward round of J2."""

from functools import partial
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import c8_common as c8, check_c6_features as shared  # noqa: E402
from scripts.check_c7_features import compare_features  # noqa: E402


def compare_turbo_features(source, target, components, config):
    raw = compare_features(source, target, components, config)
    return raw | shared.compare_turbo_features(source, target, components, config)


check_features = partial(shared.check_features, study=c8, comparator=compare_features,
                         turbo_comparator=compare_turbo_features)

if __name__ == "__main__":
    shared.main(study=c8, comparator=compare_features, turbo_comparator=compare_turbo_features, description=__doc__)
