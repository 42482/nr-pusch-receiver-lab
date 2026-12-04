"""Acceptance for the fixed-step C2 B1 training artifacts."""

from dataclasses import asdict, fields
import json
from pathlib import Path

import numpy as np

from ..builders import build_pusch
from ..channels import mobility_identity
from ..config import StageConfig, load_experiment
from ..data import shards
from ..decoders.tb import bp20_contract
from ..models.outer import feedback_contract
from .checkpoint import checkpoint_model_config, read_checkpoint, resume_signature_matches
from .stages import TrainOptions
from .trainer import RESOURCE_OVERRIDES, TRAIN_SPEED_FILE, VALIDATION_SPEED_FILE


def check_c2_training(directory, variant, topology, seed, *, smoke=False):
    directory = Path(directory)
    manifest = shards.read_json(directory / "manifest.json")
    label = f"b1_{variant}_{topology}"
    root = Path(__file__).resolve().parents[3]
    experiment, _ = load_experiment(root / f"configs/experiments/{label}.toml")
    diagnostic = {"steps": 1, "validation_frames": 4} if smoke else {}
    options = TrainOptions.from_experiment(experiment, "outer", seed, **diagnostic)
    model = experiment.model.outer
    feedback = feedback_contract(model)
    mobility = mobility_identity(options.data.channels)
    layout_id = build_pusch(experiment.link, "cpu").adapter.layout_id
    overrides = manifest.get("options", {}).get("stage_overrides", {})
    if (manifest.get("status") != "completed" or manifest.get("formal_training") is not (not smoke)
            or manifest.get("step") != options.steps or manifest.get("label") != label
            or manifest.get("layout_id") != layout_id or manifest.get("seed") != seed
            or manifest.get("feedback_contract") != feedback
            or {key: value for key, value in overrides.items() if key not in RESOURCE_OVERRIDES} != diagnostic):
        raise ValueError("C2 training must be completed with its configured topology, seed and budget")
    digest = manifest.get("last_checkpoint_sha256")
    if not digest:
        raise ValueError("C2 training is missing the committed last.pt SHA256")
    checkpoint, actual = read_checkpoint(directory / "last.pt", "cpu", layout_id,
                                         bp_contract=bp20_contract(), sha256=digest)
    signature = checkpoint["signature"]
    config = experiment.link.to_dict()
    actual_device = signature["config"]["runtime"]["device"]
    if actual_device not in (config["runtime"]["device"], manifest["device"]):
        raise ValueError("C2 checkpoint runtime device differs from the training manifest")
    config["runtime"]["device"] = actual_device
    stage_config = asdict(options)
    expected = {"label": label, "stage": "outer", "seed": seed, "overfit": False, "overfit_config": None,
                "stage_config": {field.name: stage_config[field.name] for field in fields(StageConfig)},
                "model_config": {"outer": model.to_dict(), "inner": None}, "config": config,
                "mobility": mobility, "gradient_clip": options.gradient_clip, "weight_decay": options.weight_decay}
    if feedback:
        expected["feedback_contract"] = feedback
    if (checkpoint.get("step") != options.steps or checkpoint_model_config(checkpoint).outer != model
            or not resume_signature_matches(checkpoint, expected)
            or json.loads(json.dumps(signature)) != manifest.get("signature")):
        raise ValueError("C2 checkpoint step, model configuration or data identity differs")
    validation = checkpoint["validation"]
    history = [json.loads(line) for line in (directory / "history.jsonl").read_text().splitlines()]
    schedule = sorted(set(range(options.eval_interval, options.steps + 1, options.eval_interval)) | {options.steps})
    if ([row["step"] for row in history] != schedule
            or validation["step"] != options.steps or validation["metrics"] != manifest.get("validation")
            or history[-1] != {"step": options.steps, "elapsed_seconds": validation["elapsed_seconds"],
                               **validation["metrics"]}):
        raise ValueError("C2 validation history differs from the checkpoint or validation schedule")
    users = experiment.link.system.num_tx
    for row in history:
        rounds = row.get("rounds", [row])
        if ((feedback and [metrics.get("round") for metrics in rounds] != list(range(1, feedback["rounds"] + 1)))
                or any(metrics["frames"] != options.validation_frames
                       or [ue["ue"] for ue in metrics["per_ue"]] != list(range(users)) for metrics in rounds)):
            raise ValueError("C2 validation is missing configured rounds or UE frame counts")
    train_trace, val_trace = (manifest[key] for key in ("training_speeds", "validation_speeds"))
    frames = options.steps * options.batch_size
    if (train_trace["path"], val_trace["path"], train_trace["frames"]) != (
            TRAIN_SPEED_FILE, VALIDATION_SPEED_FILE, frames):
        raise ValueError("C2 speed trace identity differs")
    train_path = shards.verify_file(directory, TRAIN_SPEED_FILE, train_trace["sha256"])
    val_path = shards.verify_file(directory, VALIDATION_SPEED_FILE, val_trace["sha256"])
    training = np.fromfile(train_path, dtype="<f4")
    validation = shards.load_npz(val_path, fields={"frame_ids", "speed_mps"})
    if (training.size != frames * users or validation["speed_mps"].shape != (options.validation_frames, users)
            or not np.array_equal(validation["frame_ids"], np.arange(options.validation_frames))
            or any(not ((values >= 0) & (values <= 40)).all() for values in (training, validation["speed_mps"]))):
        raise ValueError("C2 recorded training or validation speeds differ from the mobility contract")
    return {"status": "completed", "label": label, "training_seed": seed, "step": options.steps,
            "formal_training": not smoke, "layout_id": layout_id, "last_checkpoint_sha256": actual,
            "feedback_contract": feedback, "validation_history_sha256": shards.sha256(directory / "history.jsonl"),
            "validation_speed_sha256": val_trace["sha256"], **({"diagnostic": True, "formal": False} if smoke else {})}
