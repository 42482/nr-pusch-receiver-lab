#!/usr/bin/env python3
"""Verify the B1 and NRX training artifacts for one M5 topology and seed."""

import argparse
from pathlib import Path

from fm_receiver.data import shards
from fm_receiver.decoders.tb import bp20_contract
from fm_receiver.nrx.native import last_checkpoint
from fm_receiver.paths import output_path
from fm_receiver.training.checkpoint import read_checkpoint


def check_training(b1, nrx, topology, seed, *, smoke=False):
    step = 1 if smoke else 40000
    formal = not smoke
    b1_manifest, nrx_manifest = (shards.read_json(path / "manifest.json") for path in (b1, nrx))
    for name, manifest in (("B1", b1_manifest), ("NRX", nrx_manifest)):
        if (manifest.get("status") != "completed" or type(manifest.get("step")) is not int
                or manifest["step"] != step or manifest.get("formal_training") is not formal
                or (formal and (manifest.get("diagnostic") or manifest.get("formal") is False))):
            raise ValueError(f"{name} must be completed at step {step} with the expected formal_training flag")
    label = f"b1_mu_{topology}"
    if (b1_manifest.get("label") != label or b1_manifest.get("stage") != "outer"
            or type(b1_manifest.get("seed")) is not int or b1_manifest["seed"] != seed):
        raise ValueError("B1 training topology, stage or seed differs")
    if nrx_manifest["identity"].get("overfit") is not False:
        raise ValueError("Expected an NRX training run")
    _, nrx_identity = last_checkpoint(nrx, nrx_manifest)
    if nrx_identity["training_seed"] != seed:
        raise ValueError("NRX training seed differs")

    digest = b1_manifest.get("last_checkpoint_sha256")
    if not isinstance(digest, str) or not digest:
        raise ValueError("B1 manifest is missing the committed last.pt SHA256")
    checkpoint, actual = read_checkpoint(b1 / "last.pt", "cpu", b1_manifest["layout_id"],
                                         bp_contract=bp20_contract(), sha256=digest)
    signature = checkpoint["signature"]
    if (type(checkpoint.get("step")) is not int or checkpoint["step"] != step
            or signature.get("seed") != seed or signature.get("label") != label
            or signature.get("overfit") is not False):
        raise ValueError("B1 last.pt topology, seed or step differs")
    return {"status": "completed", "topology": topology, "training_seed": seed, "step": step,
            "formal_training": formal, "b1_last_sha256": actual, "nrx": nrx_identity}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--b1", required=True, type=Path)
    parser.add_argument("--nrx", required=True, type=Path)
    parser.add_argument("--topology", required=True, choices=("u1r4", "u2r4"))
    parser.add_argument("--seed", required=True, type=int, choices=(42, 43))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    try:
        output = output_path(args.output, args.b1, args.nrx)
        manifest = check_training(args.b1, args.nrx, args.topology, args.seed, smoke=args.smoke)
        with shards.empty_output(output):
            shards.write_json(output / "manifest.json", manifest)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
