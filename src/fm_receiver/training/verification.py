"""Verify completed v2 training against a requested experiment and step."""

from dataclasses import replace
import hashlib
import json
from pathlib import Path
from shutil import copyfile

from ..data import shards

from .checkpoint import checkpoint_model_config
from .stages import STAGES, TrainOptions
from .trainer import (RESOURCE_OVERRIDES, build_training, completed_checkpoint, training_signature,
                      verify_training_identity)


def check_experiment_training(run, experiment, stage, seed, steps, *, smoke=False, allow_instability=False):
    run = Path(run)
    manifest_bytes = (run / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    if experiment.link.system.layout_version != 2 or stage not in STAGES:
        raise ValueError("Training verification requires a v2 PyTorch training stage")
    # The training CLI records the execution device in place of the configured device selector.
    runtime = replace(experiment.link.runtime, device=manifest["device"])
    experiment = replace(experiment, link=replace(experiment.link, runtime=runtime))
    overrides = manifest["options"]["stage_overrides"]
    allowed_overrides = RESOURCE_OVERRIDES | ({"steps", "validation_frames"} if smoke else set())
    if (set(overrides) - allowed_overrides or manifest["options"]["overfit"]
            or smoke and "steps" not in overrides):
        raise ValueError("Training verification requires a formal run with only resource overrides")
    options = TrainOptions.from_experiment(experiment, stage, seed, **overrides)
    if options.steps != steps:
        raise ValueError("Requested step count differs from training steps in the experiment TOML")
    model, _, network = build_training(experiment, "cpu", options)
    layout_id = model.components.adapter.layout_id
    signature = training_signature(experiment, options)
    unstable = (allow_instability and manifest.get("status") == "failed"
                and manifest.get("instability") == "nonfinite_loss_or_gradient")
    if unstable:
        verify_training_identity(manifest, layout_id, signature)
        if manifest.get("formal_training") is not (not smoke) or not 0 <= manifest["step"] <= steps:
            raise ValueError("Invalid training instability record")
        digest = None
    else:
        checkpoint, digest = completed_checkpoint(run / "last.pt", manifest, layout_id, signature,
                                                  model_kind=stage, formal=not smoke)
        checkpoint_config = checkpoint_model_config(checkpoint)
        for key in STAGES[stage].networks:
            module = getattr(network, key)
            if getattr(checkpoint_config, key) != module.config:
                raise ValueError(f"Checkpoint {key} model configuration differs from the experiment")
            module.load_state_dict(checkpoint[key], strict=True)
    result = {"status": "completed", "kind": "experiment_training_check", "label": experiment.label,
              "stage": stage, "seed": seed, "step": manifest["step"], "target_steps": steps,
              "formal_training": not smoke, "layout_id": layout_id,
              "instability": manifest.get("instability") if unstable else None,
              "elapsed_seconds": manifest["elapsed_seconds"],
              "trainable_parameters": sum(p.numel() for p in network.parameters() if p.requires_grad),
              "last_checkpoint_sha256": digest, "signature": manifest["signature"],
              "training_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest()}
    if "training_extension" in manifest:
        result["training_extension"] = manifest["training_extension"]
    return result


def copy_verified(source, target, digest=None):
    digest = shards.sha256(source) if digest is None else digest
    target.parent.mkdir(parents=True, exist_ok=True)
    copyfile(source, target)
    if shards.sha256(target) != digest:
        raise ValueError(f"Copied training artifact differs from its SHA256: {source.name}")
    return digest


def stage_checked_training(run, output, check, *, anchor=False):
    """Stage the files consumed by evaluation, analysis and optional training extension."""
    run, output = Path(run), Path(output)
    prefix = Path("training") if anchor else Path()
    files = {}

    def copy(name, digest=None, *, destination=None):
        relative = prefix / (destination or name)
        files[str(relative)] = copy_verified(run / name, output / relative, digest)

    checkpoint = check["last_checkpoint_sha256"]
    if checkpoint is not None:
        copy("last.pt", checkpoint)
    copy("manifest.json", check["training_manifest_sha256"], destination=None if anchor else "training_manifest.json")
    if (run / "history.jsonl").is_file():
        copy("history.jsonl")
    elif checkpoint is not None:
        raise ValueError("Completed training is missing its validation history")
    if anchor:
        copy("resolved_config.json")
        if (run / "best.pt").is_file():
            copy("best.pt")
        manifest = shards.read_json(output / prefix / "manifest.json")
        for key in ("training_speeds", "validation_speeds"):
            if key in manifest:
                record = manifest[key]
                shards.verify_file(run, record["path"], record["sha256"])
                copy(record["path"], record["sha256"])
    return check | {"files": files, "checkpoint_path": str(prefix / "last.pt") if checkpoint else None,
                    "history_path": str(prefix / "history.jsonl") if str(prefix / "history.jsonl") in files else None}
