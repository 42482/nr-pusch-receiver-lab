"""Shared execution provenance for the controller and detached workers."""

import hashlib

from ..provenance import source_hashes


def implementation_hashes(root):
    hashes = source_hashes(root)
    for path in sorted((root / "environments/nrx").rglob("*")):
        if path.is_file():
            hashes[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes
