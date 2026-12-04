"""Verification shared by the M5 training check and downstream imports."""

import json
from pathlib import Path

from ..data import shards
from ..decoders.tb import bp20_contract
from ..nrx.native import last_checkpoint
from .checkpoint import read_checkpoint


def _check_budget(name, manifest, step, formal):
    if (manifest.get("status") != "completed" or type(manifest.get("step")) is not int
            or manifest["step"] != step or manifest.get("formal_training") is not formal
            or (formal and (manifest.get("diagnostic") or manifest.get("formal") is False))):
        raise ValueError(f"{name} must be completed at step {step} with the expected formal_training flag")


def check_b1_training(b1, topology, seed, *, smoke=False, mcs=9):
    step = 1 if smoke else 40000
    b1_manifest = shards.read_json(b1 / "manifest.json")
    _check_budget("B1", b1_manifest, step, not smoke)
    label = f"b1_mu_{'' if mcs == 9 else f'mcs{mcs}_'}{topology}"
    if (b1_manifest.get("label") != label or b1_manifest.get("stage") != "outer"
            or type(b1_manifest.get("seed")) is not int or b1_manifest["seed"] != seed):
        raise ValueError("B1 training topology, stage or seed differs")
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
    return b1_manifest, signature, actual


def check_training(b1, nrx, topology, seed, *, smoke=False, mcs=9):
    step = 1 if smoke else 40000
    formal = not smoke
    b1_manifest, signature, actual = check_b1_training(b1, topology, seed, smoke=smoke, mcs=mcs)
    nrx_manifest = shards.read_json(nrx / "manifest.json")
    _check_budget("NRX", nrx_manifest, step, formal)
    if nrx_manifest["identity"].get("overfit") is not False:
        raise ValueError("Expected an NRX training run")
    _, nrx_identity = last_checkpoint(nrx, nrx_manifest)
    if nrx_identity["training_seed"] != seed:
        raise ValueError("NRX training seed differs")
    result = {"status": "completed", "topology": topology, "training_seed": seed, "step": step,
              "formal_training": formal, "b1_last_sha256": actual, "nrx": nrx_identity}
    if mcs != 9:
        from ..builders import build_pusch
        from ..config import load_link_config

        root = Path(__file__).resolve().parents[3]
        link, _ = load_link_config(root / f"configs/system/pusch_4prb_mcs{mcs}_{topology}.toml")
        adapter = build_pusch(link, "cpu").adapter
        layout_id, pusch = adapter.layout_id, shards.pusch_identity(adapter.metadata())
        checkpoint_config = json.loads(json.dumps(signature["config"]))
        expected_config = json.loads(json.dumps(link.to_dict()))
        if (b1_manifest["layout_id"] != layout_id or nrx_manifest["identity"].get("layout_id") != layout_id
                or nrx_manifest["identity"].get("pusch") != pusch
                or checkpoint_config != b1_manifest["config"]
                or any(checkpoint_config[section] != expected_config[section] for section in ("system", "dmrs"))):
            raise ValueError("B1 or NRX training MCS and layout differ")
        result.update(layout_id=layout_id, pusch=pusch)
    return result
