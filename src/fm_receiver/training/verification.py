"""Verify completed v2 training against a requested experiment and step."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path

from .checkpoint import checkpoint_model_config
from .stages import STAGES, TrainOptions
from .trainer import RESOURCE_OVERRIDES, build_training, completed_checkpoint, training_signature


def check_experiment_training(run, experiment, stage, seed, steps):
    run = Path(run)
    manifest_bytes = (run / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    if experiment.link.system.layout_version != 2 or stage not in STAGES:
        raise ValueError("Training verification requires a v2 PyTorch training stage")
    # The training CLI records the execution device in place of the configured device selector.
    runtime = replace(experiment.link.runtime, device=manifest["device"])
    experiment = replace(experiment, link=replace(experiment.link, runtime=runtime))
    overrides = manifest["options"]["stage_overrides"]
    if set(overrides) - RESOURCE_OVERRIDES or manifest["options"]["overfit"]:
        raise ValueError("Training verification requires a formal run with only resource overrides")
    options = TrainOptions.from_experiment(experiment, stage, seed, **overrides)
    if options.steps != steps:
        raise ValueError("Requested step count differs from training steps in the experiment TOML")
    model, _, network = build_training(experiment, "cpu", options)
    layout_id = model.components.adapter.layout_id
    signature = training_signature(experiment, options)
    checkpoint, digest = completed_checkpoint(run / "last.pt", manifest, layout_id, signature, model_kind=stage)
    checkpoint_config = checkpoint_model_config(checkpoint)
    for key in STAGES[stage].networks:
        module = getattr(network, key)
        if getattr(checkpoint_config, key) != module.config:
            raise ValueError(f"Checkpoint {key} model configuration differs from the experiment")
        module.load_state_dict(checkpoint[key], strict=True)
    result = {"status": "completed", "kind": "experiment_training_check", "label": experiment.label,
              "stage": stage, "seed": seed, "step": steps, "formal_training": True, "layout_id": layout_id,
              "last_checkpoint_sha256": digest, "signature": manifest["signature"],
              "training_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest()}
    if "training_extension" in manifest:
        result["training_extension"] = manifest["training_extension"]
    return result
