"""Check the native environment without loading either ML framework."""

import hashlib
import importlib.metadata as metadata
from pathlib import Path
import sys


def validate(root):
    root = Path(root).resolve()
    prefix = Path(sys.prefix).resolve()
    if prefix != Path(sys.base_prefix).resolve() or not prefix.is_relative_to(root / ".conda"):
        raise ValueError("NRX requires an independent project Conda prefix")
    if sys.version_info[:2] != (3, 10):
        raise ValueError("NRX requires Python 3.10")
    definitions = root / "environments/nrx"
    digest = hashlib.sha256(b"".join((definitions / name).read_bytes() for name in
                            ("conda-linux-64.lock", "requirements.lock.txt"))).hexdigest()
    if (prefix / ".nrx-reference-locks").read_text().split()[0] != digest:
        raise ValueError("NRX environment lock fingerprint changed; rebuild the environment")
    versions = {}
    for line in (definitions / "requirements.lock.txt").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        name, expected = line.split("==")
        versions[name] = metadata.version(name)
        if versions[name] != expected:
            raise ValueError(f"NRX dependency differs from lock: {name}")
    if list(metadata.distributions(name="torch")):
        raise ValueError("The native NRX environment must not contain PyTorch")
    return {"prefix": str(prefix), "lock_sha256": digest, "versions": versions}


if __name__ == "__main__":
    import json
    print(json.dumps(validate(Path(sys.argv[1])), indent=2))
