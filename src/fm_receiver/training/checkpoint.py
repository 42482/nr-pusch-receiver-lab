"""Atomic, layout-checked experiment checkpoints."""

from contextlib import contextmanager
import hashlib
import io
from pathlib import Path
import os
import random
import numpy as np
import torch

from ..config import InnerModelConfig, ModelConfig, OuterModelConfig
from ..config.loader import parse_model_config
from ..models.outer import feedback_contract
from ..provenance import changed_files, source_hashes as source_hashes
from .stages import CHECKPOINT_NETWORKS, STAGES


def checkpoint_source_changes(checkpoint, hashes):
    recorded = checkpoint.get("source_hashes", {})
    return {"source_hashes_match": recorded == hashes, "source_changes": changed_files(recorded, hashes)}


def atomic_save(value, path):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def random_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_random(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


@contextmanager
def preserve_random_state():
    state = random_state()
    try:
        yield
    finally:
        restore_random(state)


def load_checkpoint(path, device, layout_id, codec_id=None, *, bp_contract=None, model_kind="outer"):
    # Only load checkpoints produced by this project from trusted experiment storage.
    value = torch.load(path, map_location=device, weights_only=False)
    if value.get("format_version") not in (1, 2):
        raise ValueError("Unsupported checkpoint format")
    if value.get("layout_id") != layout_id:
        raise ValueError("Checkpoint resource/codec layout mismatch")
    if bp_contract is not None:
        if (value["format_version"] != 2 or value.get("bp_contract") != bp_contract
                or "codec_layout_id" in value or value.get("model_kind") != model_kind):
            raise ValueError(f"Checkpoint BP20 contract mismatch for layout_version=2 model_kind={model_kind}")
    elif "codec_layout_id" not in value or value["codec_layout_id"] != codec_id:
        raise ValueError("Checkpoint resource/codec layout mismatch")
    return value


def read_checkpoint(path, device, layout_id, codec_id=None, *, bp_contract=None, model_kind="outer", sha256=None):
    """Load a checkpoint and its SHA256 from the same bytes, so a recorded digest always names the loaded weights."""
    data = Path(path).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if sha256 is not None and digest != sha256:
        raise ValueError(f"Checkpoint changed after it was verified: {path}")
    return load_checkpoint(io.BytesIO(data), device, layout_id, codec_id,
                           bp_contract=bp_contract, model_kind=model_kind), digest


def checkpoint_model_config(value):
    present = {key for key in CHECKPOINT_NETWORKS if value.get(key) is not None}
    if value["format_version"] == 1:
        if "md" in present:
            raise ValueError("MD requires a format 2 checkpoint")
        return ModelConfig(outer=OuterModelConfig() if "outer" in present else None,
                           inner=InnerModelConfig() if "inner" in present else None)
    kind = value.get("model_kind")
    if kind not in STAGES or set(STAGES[kind].networks) != present:
        raise ValueError("Checkpoint model_kind does not match its network weights")
    config = parse_model_config(value.get("model_config"))
    if {key for key in CHECKPOINT_NETWORKS if getattr(config, key) is not None} != present:
        raise ValueError("Checkpoint model_config does not match its network weights")
    feedback = feedback_contract(config.outer)
    if value.get("feedback_contract") != feedback or (feedback is not None and (
            kind != "outer" or value.get("signature", {}).get("feedback_contract") != feedback)):
        raise ValueError("Checkpoint B1-turbo feedback contract mismatch")
    if kind == "md":
        from ..models.md import md_contract
        if config.md.variant == "pdp-init" or value.get("md_contract") != md_contract(config.md):
            raise ValueError("Checkpoint MD initialization contract mismatch")
    return config


def resume_signature_matches(checkpoint, signature):
    recorded = checkpoint["signature"]
    if checkpoint["format_version"] == 1:
        return _legacy_resume_matches(recorded, signature)
    # These limits could change on resume before stage configuration was recorded.
    adjustable = {"steps", "microbatch", "patience", "max_hours"}

    # Fields added later with defaults that keep earlier behaviour; absent means the default.
    defaults = {"chest_loss_weight": 0.0}

    def identity(value):
        stage = {**defaults, **value["stage_config"]}
        value = {**value, "stage_config": {key: setting for key, setting in stage.items() if key not in adjustable}}
        model = value.get("model_config")
        if isinstance(model, dict) and isinstance(model.get("outer"), dict):
            value["model_config"] = {**model, "outer": {"chest_readout": False, "feedback_rounds": 0,
                                                      **model["outer"]}}
        return value

    return identity(recorded) == identity(signature)


def _legacy_resume_matches(recorded, signature):
    # Format 1 omitted settings that were fixed in its training implementation.
    if signature["gradient_clip"] != 1.0:
        return False
    if signature["overfit"]:
        overfit = signature["overfit_config"]
        if (overfit["frames"], overfit["channel"], overfit["snr_db"], overfit["seed_base"],
                overfit["mapper_ber_max"]) != (64, "awgn", 2., 100000, 1e-3):
            return False
    else:
        channels = ("awgn",) if signature["stage"] == "decoder" else ("awgn", "tdl-a")
        weights = (1.,) if signature["stage"] == "decoder" else (.5, .5)
        if signature["stage_config"]["data"] != {
                "channels": channels, "channel_weights": weights, "snr_db": (-4., 12.),
                "train_seed_base": 1000000, "seed_stride": 100000, "validation_seed_base": 50000000}:
            return False
    config = signature["config"]
    link_check = config["link_check"]
    legacy_link = {
        "system": config["system"], "dmrs": config["dmrs"], "receiver": config["baseline"],
        "runtime": config["runtime"], "samples": config["samples"],
        "evaluation": {key: value for key, value in link_check.items() if key != "channel"},
        "channel": {"kind": link_check["channel"], **config["tdl"]},
    }
    keys = ("stage", "seed", "overfit", "weight_decay")
    stage_keys = ("batch_size", "validation_frames", "eval_interval", "learning_rate")
    return recorded == {"config": legacy_link, **{key: signature[key] for key in keys},
                        **{key: signature["stage_config"][key] for key in stage_keys}}
