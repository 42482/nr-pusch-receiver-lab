"""Optimization, validation and checkpoint recovery for all training stages."""

from dataclasses import asdict, fields, replace
from pathlib import Path
import json
import math
import os
from shutil import copyfile
import signal
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..channels import mobility_identity
from ..config import Experiment, StageConfig
from ..data.schema import ReceiverResult
from ..data.shards import save_npz, sha256, verify_file, writer_lock
from ..decoders.tb import bp20_contract, decode_mapper_oracle
from ..e2e_model import E2EModel
from ..models.outer import OuterTransformer, feedback_contract
from ..models.gecct import GroupedECCT
from ..models.md import MdReceiver, md_contract
from ..provenance import changed_files, collect
from ..receivers.neural import NeuralReceiverNetwork
from ..runtime import seed_all, environment_snapshot
from ..sionna_adapter import CodingAdapter
from ..evaluation.artifacts import json_default, resolve_artifact, run_config_copies, save_run_config, write_json
from ..evaluation.metrics import ErrorCounts, ue_labels
from .checkpoint import (atomic_save, checkpoint_model_config, checkpoint_source_changes, load_checkpoint,
                         preserve_random_state, random_state, read_checkpoint, restore_random,
                         resume_signature_matches)
from .data import TrainingData
from .stages import CHECKPOINT_NETWORKS, STAGES, check_training_layout


# At 20 dB the AWGN-MU fixture produces logits in the hundreds. Temper only
# its optimization logits so BCE has a representable gradient in float32.
MD_FIXTURE_LLR_SCALE = 1. / 40
TRAIN_SPEED_FILE = "training_speed_mps.f32"
VALIDATION_SPEED_FILE = "validation_speed_mps.npz"


class TrainingInstability(FloatingPointError):
    """A nonfinite training or validation result eligible for instability recording."""


def build_training(experiment: Experiment, device, options):
    check_training_layout(experiment, options.stage)
    config = experiment.link
    seed_all(options.seed, device, config.runtime.cpu_threads)
    model = E2EModel(config, device, options.seed)
    codec = None
    if config.system.layout_version == 1:
        codec = CodingAdapter(model.components.adapter.encoder, model.components.receiver.decoder)
    stage = STAGES[options.stage]
    outer = OuterTransformer(model.components.adapter, experiment.model.outer) if "outer" in stage.networks else None
    inner = GroupedECCT(codec, experiment.model.inner) if "inner" in stage.networks else None
    md = None
    if "md" in stage.networks:
        if experiment.model.md is None or experiment.model.md.variant == "pdp-init":
            raise ValueError("MD training requires a trainable model.md")
        md = MdReceiver(model.components, experiment.model.md)
    networks = NeuralReceiverNetwork(model.components, outer, codec, inner, front=stage.front, md=md).to(device)
    if options.chest_loss_weight > 0:
        if outer is None or not outer.config.chest_readout or stage.front != "outer":
            raise ValueError("chest_loss_weight needs a trained outer receiver with model.outer.chest_readout = true")
        networks.chest_loss_weight = options.chest_loss_weight
    return model, codec, networks


def _backward_batch(data, networks, options, step, microbatch):
    scale = MD_FIXTURE_LLR_SCALE if options.stage == "md" and options.overfit else 1.
    for offset in range(0, options.batch_size, microbatch):
        batch = data.batch(step, offset, microbatch)
        if networks.feedback_rounds:
            weight = microbatch / (options.batch_size * networks.feedback_rounds)
            for llr, _ in networks.turbo_rounds(batch.observation):
                loss = F.binary_cross_entropy_with_logits(llr, batch.labels.mapper_bits)
                if not bool(torch.isfinite(loss)):
                    raise TrainingInstability("Nonfinite B1-turbo training loss")
                (weight * loss).backward()
            continue
        loss, _, _, _ = networks.loss(batch, llr_scale=scale)
        if not bool(torch.isfinite(loss)):
            raise TrainingInstability("Nonfinite training loss")
        (loss * microbatch / options.batch_size).backward()


def _gradient_report(module):
    named = [(name, p) for name, p in module.named_parameters() if p.requires_grad]
    gradients = [torch.stack((p.grad.isfinite().all(), p.grad.ne(0).any())) if p.grad is not None else
                 torch.zeros(2, dtype=torch.bool, device=p.device) for _, p in named]
    flags = torch.stack(gradients).tolist()
    return {"finite": all(finite for finite, _ in flags), "nonzero": any(nonzero for _, nonzero in flags),
            "parameters": {name: {"present": p.grad is not None, "finite": finite, "nonzero": nonzero}
                           for (name, p), (finite, nonzero) in zip(named, flags, strict=True)}}


def optimizer_step(data, networks, optimizer, options, step, microbatch):
    """Retry only forward/backward OOMs; effective data/batch stays unchanged."""
    while True:
        optimizer.zero_grad(set_to_none=True)
        try:
            _backward_batch(data, networks, options, step, microbatch)
            break
        except torch.cuda.OutOfMemoryError:
            optimizer.zero_grad(set_to_none=True)
            if microbatch == 1:
                raise
            microbatch //= 2
            while options.batch_size % microbatch:
                microbatch -= 1
            torch.cuda.empty_cache()
            print(f"CUDA OOM: retrying unchanged effective batch with microbatch={microbatch}", flush=True)
    if networks.md is not None:
        report = _gradient_report(networks.md)
        if not report["finite"] or not report["nonzero"]:
            bad = [name for name, flags in report["parameters"].items() if not flags["finite"]]
            raise FloatingPointError(f"MD gradients failed: missing/nonfinite={bad}, nonzero={report['nonzero']}")
    for name in ("outer", "inner"):
        module = getattr(networks, name)
        if module is not None:
            grads = [p.grad for p in module.parameters() if p.grad is not None]
            if not all(bool(torch.isfinite(g).all()) for g in grads):
                raise TrainingInstability(f"Nonfinite gradient in {name}")
            if not any(bool((g != 0).any()) for g in grads):
                raise FloatingPointError(f"Missing/nonfinite gradient in {name}")
    nn.utils.clip_grad_norm_(networks.parameters(), options.gradient_clip, error_if_nonfinite=True)
    optimizer.step()
    return microbatch


@torch.no_grad()
def _validate_turbo(data, networks, options):
    adapter = networks.components.adapter
    labels = ue_labels([asdict(ue) for ue in adapter.ue_table])[1:]
    total = options.overfit_config.frames if options.overfit else options.validation_frames
    rounds = networks.feedback_rounds
    masked = networks.outer.config.zero_pilot_y
    output_checks = {"nonfinite_error": TrainingInstability} if masked else {}
    counts = [ErrorCounts() for _ in range(rounds)]
    names = ("mapper_bce", "mapper_bit_errors", "input_saturation_rate", "app_saturation_rate",
             "feedback_nonfinite_frames", "feedback_mean_power", "wrong_to_right", "right_to_wrong")
    totals = torch.zeros((rounds, len(names), adapter.num_tx), dtype=torch.float64, device=data.model.device)
    for offset in range(0, total, options.microbatch):
        size = min(options.microbatch, total - offset)
        batch = data.batch(0, offset, size, validation=True)
        target = batch.labels.mapper_bits
        previous = None
        for index, (llr, result) in enumerate(networks.turbo_rounds(batch.observation, decode=True, **output_checks)):
            counts[index].update(batch.labels.tb_bits, result)
            wrong = (result.tb_hat != batch.labels.tb_bits).any(dim=-1)
            diagnostics = result.diagnostics
            values = [
                F.binary_cross_entropy_with_logits(llr, target, reduction="none").sum(dim=(0, 2)),
                ((llr > 0) != target.bool()).sum(dim=(0, 2)),
                diagnostics["input_saturation_rate"].sum(dim=0),
                diagnostics["app_saturation_rate"].sum(dim=0),
                (~diagnostics["feedback_finite"]).sum(dim=0),
                diagnostics["feedback_mean_power"].sum(dim=0),
            ]
            totals[index, :len(values)] += torch.stack(values)
            if previous is not None:
                totals[index, -2] += (previous & ~wrong).sum(dim=0)
                totals[index, -1] += (~previous & wrong).sum(dim=0)
            previous = wrong
    ue_bits = total * adapter.encoder.n
    records = []
    for index, (counter, values) in enumerate(zip(counts, totals.transpose(1, 2).tolist(), strict=True), 1):
        per_ue = []
        for label, ue, values_for_ue in zip(labels, counter.per_ue, values, strict=True):
            bce, errors, saturation, app_saturation, nonfinite, power, improved, regressed = values_for_ue
            per_ue.append(label | ue.to_dict(include_frames=True) | {
                "mapper_bce": bce / ue_bits, "mapper_ber": errors / ue_bits,
                "mapper_bit_errors": int(errors), "mapper_total_bits": ue_bits,
                "input_saturation_rate": saturation / total, "app_saturation_rate": app_saturation / total,
                "feedback_nonfinite_frames": int(nonfinite), "feedback_mean_power": power / total,
                **({"wrong_to_right": int(improved), "right_to_wrong": int(regressed)} if index > 1 else {}),
            })
        records.append({"round": index, "per_ue": per_ue, **counter.to_dict(include_frames=True),
                        **{name: sum(ue[name] for ue in per_ue) / len(per_ue) for name in (
                            "mapper_bce", "mapper_ber", "input_saturation_rate", "app_saturation_rate")},
                        "mapper_bit_errors": sum(ue["mapper_bit_errors"] for ue in per_ue),
                        "mapper_total_bits": ue_bits * adapter.num_tx})
    last = {key: value for key, value in records[-1].items() if key != "round"}
    loss = sum(row["mapper_bce"] for row in records) / rounds
    if masked and (not math.isfinite(loss) or any(not math.isfinite(row["mapper_bce"]) for row in records)):
        raise TrainingInstability("Nonfinite B1-turbo validation Mapper BCE")
    return last | {"rounds": records, "loss": loss}


@torch.no_grad()
def validate(data, networks, options):
    networks.eval()
    if networks.feedback_rounds:
        try:
            return _validate_turbo(data, networks, options)
        finally:
            networks.train()
    adapter = networks.components.adapter
    multi_user = adapter.layout_version == 2
    counts = ErrorCounts()
    total_loss = total_bce = errors = bits = total_chest = 0
    saturated = 0
    ce_error_sum = ce_coefficients = 0
    chest_by_channel, frames_by_channel = {"awgn": 0., "tdl_a": 0.}, {"awgn": 0, "tdl_a": 0}
    total = options.overfit_config.frames if options.overfit else options.validation_frames
    for offset in range(0, total, options.microbatch):
        size = min(options.microbatch, total - offset)
        batch = data.batch(0, offset, size, validation=True)
        front_output = None
        if networks.md is not None:
            front_output = networks.front_llr(batch.observation)
            names = ("llr", "h_hat", "err_var")
            flags = torch.stack([value.isfinite().all() for value in front_output]).tolist()
            if not all(flags):
                raise MdValidationError(dict(zip(names, flags, strict=True)))
            if networks.md.det == "kbest":
                saturated += int(front_output[0].abs().eq(20.).sum())
            elif networks.md.pdp is not None and batch.h_true is not None and not options.overfit:
                delta = front_output[1][:, 0, :, :, 0] - batch.h_true[:, 0, :, :, 0]
                error_grid = networks.md.data_re_values(delta)
                ce_error_sum += float(error_grid.abs().square().sum())
                ce_coefficients += error_grid.numel()
        loss, bce, error, output = networks.loss(batch, decode=True, track_ues=multi_user, front_output=front_output)
        counts.update(batch.labels.tb_bits, ReceiverResult(*output))
        total_loss += float(loss) * size
        total_bce += float(bce) * size
        if networks.chest_loss_weight > 0:
            total_chest += networks.last_chest_mse * size
            # Each validation microbatch comes from one channel group; AWGN batches carry no h_true.
            channel = "awgn" if batch.h_true is None else "tdl_a"
            chest_by_channel[channel] += networks.last_chest_mse * size
            frames_by_channel[channel] += size
        errors += error
        bits += batch.labels.mapper_bits.numel()
    networks.train()
    extra = {}
    if networks.md is not None:
        extra.update(finite={"h_hat": True, "err_var": True, "llr": True})
        if networks.md.det == "kbest":
            extra.update(llr_saturation_rate=saturated / bits)
        if ce_coefficients:
            extra.update(channel_mse_data_re=ce_error_sum / ce_coefficients)
    if networks.chest_loss_weight > 0:
        extra = {"chest_mse": total_chest / total,
                 "chest_weighted_over_bce": networks.chest_loss_weight * total_chest / max(total_bce, 1e-30),
                 **{f"chest_mse_{c}": chest_by_channel[c] / frames_by_channel[c]
                    for c in chest_by_channel if frames_by_channel[c]}}
    if multi_user:
        ue_errors = errors.tolist()
        errors = sum(ue_errors)
        ue_bits = bits // adapter.num_tx
        labels = ue_labels([asdict(ue) for ue in adapter.ue_table])[1:]
        extra.update(mapper_bit_errors=errors, mapper_total_bits=bits,
                     per_ue=[label | counter.to_dict(include_frames=True) |
                             {"mapper_bit_errors": error, "mapper_total_bits": ue_bits,
                              "mapper_ber": error / ue_bits}
                             for label, counter, error in zip(labels, counts.per_ue, ue_errors, strict=True)])
    return {"loss": total_loss / total, "mapper_bce": total_bce / total,
            "mapper_ber": errors / bits, **extra, **counts.to_dict(include_frames=multi_user)}


class MdValidationError(FloatingPointError):
    def __init__(self, finite):
        self.finite = finite
        super().__init__(f"MD validation outputs must be finite: {finite}")


@torch.no_grad()
def _save_pdp(output, pdp):
    path = output / "pdp.npz"
    power = pdp.power()
    delays = pdp.delays
    save_npz(path, R_f=pdp.frequency_covariance().cpu().numpy(), delays_s=delays.cpu().numpy(),
             power=power.cpu().numpy())
    return {"path": path.name, "sha256": sha256(path), "delay_mean_s": float(power @ delays),
            "delay_second_moment_s2": float(power @ delays.square())}


def oracle_check(model, codec):
    """Verify the link's Mapper-to-TB recovery and the legacy CodingAdapter's parity mapping."""
    with torch.no_grad():
        batch = model.generate(4, "passthrough")
        if model.components.adapter.layout_version == 2:
            bits, crc = decode_mapper_oracle(model.components.receiver.decoder, batch.labels.mapper_bits)
            torch.testing.assert_close(bits, batch.labels.tb_bits, rtol=0, atol=0)
            if not bool(crc.all()):
                raise AssertionError("Oracle NR recovery CRC failure")
            return {"oracle_tb_crc": True, "bp_contract": bp20_contract()}
        code = codec.code_labels(batch.labels.tb_bits)
        if not bool((codec.syndrome(code) == 0).all()):
            raise AssertionError("Legal codewords fail parity checks")
        llr = (2 * batch.labels.mapper_bits - 1) * 20
        observed = codec.to_code_llr(llr)
        torch.testing.assert_close((observed[:, :codec.sent] > 0).float(),
                                   code[:, :codec.sent], rtol=0, atol=0)
        bits, crc = codec.to_tb((2 * code - 1) * 20)
        torch.testing.assert_close(bits, batch.labels.tb_bits, rtol=0, atol=0)
        if not bool(crc.all()):
            raise AssertionError("Oracle NR recovery CRC failure")
    return {"parity_zero": True, "mapper_correspondence": True,
            "oracle_tb_crc": True, **codec.metadata()}


# Wall-clock budget and memory partitioning do not change the experiment's data or optimizer.
RESOURCE_OVERRIDES = frozenset({"max_hours", "microbatch"})


def _formal_training(options):
    """Formal runs use the TOML training schedule and permit resource-only CLI overrides."""
    return not options.overfit and not set(options.stage_overrides) - RESOURCE_OVERRIDES


def training_signature(experiment, options):
    is_md = options.stage == "md"
    model_keys = CHECKPOINT_NETWORKS if is_md else ("outer", "inner")
    models = {key: getattr(experiment.model, key) for key in model_keys}
    model_config = {key: (value.to_dict() if key == "outer" else asdict(value)) if value is not None else None
                    for key, value in models.items()}
    option_values = asdict(options)
    signature = {"label": experiment.label, "stage": options.stage,
                 "stage_config": {item.name: option_values[item.name] for item in fields(StageConfig)},
                 "model_config": model_config, "seed": options.seed, "overfit": options.overfit,
                 "overfit_config": option_values["overfit_config"] if options.overfit else None,
                 "gradient_clip": options.gradient_clip, "weight_decay": options.weight_decay,
                 "config": experiment.link.to_dict()}
    if is_md:
        signature["md_contract"] = md_contract(experiment.model.md)
        if options.overfit:
            signature["fixture_bce_llr_scale"] = MD_FIXTURE_LLR_SCALE
    if options.stage == "outer" and (feedback := feedback_contract(experiment.model.outer)):
        signature["feedback_contract"] = feedback
    if mobility := mobility_identity((options.overfit_config.channel,) if options.overfit else options.data.channels):
        signature["mobility"] = mobility
    return signature


def _json_identity(value):
    return json.loads(json.dumps(value, default=json_default))


def verify_training_identity(manifest, layout_id, signature):
    expected = _json_identity(signature)
    if (manifest.get("label") != expected["label"] or manifest.get("signature") != expected
            or manifest.get("layout_id") != layout_id
            or manifest.get("bp_contract") != bp20_contract()
            or any(manifest.get(key) != expected[key] for key in
                   ("stage", "seed", "config", "stage_config", "model_config"))):
        raise ValueError("Training manifest data/model signature or layout differs from the experiment")
    return expected


def completed_checkpoint(path, manifest, layout_id, signature, *, model_kind, formal=True):
    """Verify a completed v2 run against an independently reconstructed signature."""
    steps = signature["stage_config"]["steps"]
    if (manifest.get("status") != "completed" or manifest.get("formal_training") is not formal
            or manifest.get("label") != signature["label"] or manifest.get("step") != steps):
        raise ValueError("Expected completed formal training with the requested label and step"
                         if formal else "Expected completed diagnostic training with the requested label and step")
    expected = verify_training_identity(manifest, layout_id, signature)
    digest = manifest.get("last_checkpoint_sha256")
    if not digest:
        raise ValueError("Completed formal training lacks a committed last.pt SHA256")
    checkpoint, actual = read_checkpoint(path, "cpu", layout_id, bp_contract=bp20_contract(),
                                         model_kind=model_kind, sha256=digest)
    if (checkpoint.get("step") != steps or checkpoint.get("stage") != model_kind
            or _json_identity(checkpoint.get("signature")) != expected
            or checkpoint.get("source_hashes") != manifest.get("source_hashes")
            or checkpoint.get("training_extension") != manifest.get("training_extension")):
        raise ValueError("Last checkpoint step, signature or provenance differs from the training manifest")
    models = {key: signature["model_config"][key] for key in STAGES[model_kind].networks}
    if _json_identity(checkpoint.get("model_config")) != _json_identity(models):
        raise ValueError("Last checkpoint model configuration differs from the experiment")
    return checkpoint, actual


def _extension_checkpoint(path, experiment, options, layout_id, signature, device, *, smoke=False):
    source = path.parent
    manifest = json.loads((source / "manifest.json").read_text())
    start = manifest.get("step")
    if type(start) is not int or not 0 < start < options.steps:
        raise ValueError("Training extension requires a strict increase in steps")
    if smoke and options.steps != start + 1:
        raise ValueError("Diagnostic extension must run exactly one update after the anchor")
    patience = manifest.get("signature", {}).get("stage_config", {}).get("patience")
    if type(patience) is not int or options.patience < patience:
        raise ValueError("Training extension may only increase patience")
    source_config = _json_identity(experiment.to_dict())
    source_config["training"]["stages"][options.stage].update(steps=start, patience=patience)
    if json.loads((source / "resolved_config.json").read_text()) != source_config:
        raise ValueError("Training extension requires identical experiment configuration except steps and patience")
    source_signature = signature | {"stage_config": signature["stage_config"] | {"steps": start, "patience": patience}}
    checkpoint, digest = completed_checkpoint(path, manifest, layout_id, source_signature, model_kind=options.stage)
    if (manifest.get("device") != device or not checkpoint.get("optimizer", {}).get("state")
            or not {"python", "numpy", "torch", "cuda"} <= checkpoint.get("random_state", {}).keys()
            or device.startswith("cuda") and len(checkpoint["random_state"]["cuda"]) != torch.cuda.device_count()):
        raise ValueError("Training extension requires the original device configuration, AdamW and RNG state")
    return checkpoint, {"source_checkpoint": str(path), "source_checkpoint_sha256": digest,
                        "start_step": start, "steps": {"source": start, "target": options.steps},
                        "patience": {"source": patience, "target": options.patience},
                        "source_elapsed_seconds": checkpoint["elapsed_seconds"]}, manifest


def _speed_values(batch):
    if batch.speed_mps is None:
        return np.full(batch.labels.tb_bits.shape[:2], np.nan, dtype="<f4")
    return batch.speed_mps.cpu().numpy().astype("<f4", copy=False)


def _open_speed_trace(output, frame_count, users):
    path = output / TRAIN_SPEED_FILE
    offset = frame_count * users * np.dtype("<f4").itemsize
    size = path.stat().st_size if path.exists() else 0
    if size < offset:
        raise ValueError("Training speed trace is shorter than the committed checkpoint")
    stream = path.open("r+b" if path.exists() else "w+b")
    # A crash can leave a trace suffix from updates that are absent from last.pt.
    stream.truncate(offset)
    stream.seek(offset)
    return stream


def _save_validation_speeds(data, options, output):
    total = options.overfit_config.frames if options.overfit else options.validation_frames
    arrays = [_speed_values(data.batch(0, offset, min(options.batch_size, total - offset), validation=True))
              for offset in range(0, total, options.batch_size)]
    save_npz(output / VALIDATION_SPEED_FILE, frame_ids=np.arange(total), speed_mps=np.concatenate(arrays))


def _overfit_passed(metrics, options):
    if "rounds" in metrics:
        rounds = metrics["rounds"]
        if not all(ue["feedback_nonfinite_frames"] == 0 and ue["feedback_mean_power"] > 0
                   for ue in rounds[1]["per_ue"]):
            return False
        metrics = rounds[-1]
    if options.mcs_index != 9 and (metrics["crc_failures"] != 0 or
                                  any(ue["crc_failures"] for ue in metrics["per_ue"])):
        return False
    return metrics["block_errors"] == 0 and (
        not STAGES[options.stage].check_mapper_ber or
        all(ue["mapper_ber"] <= options.overfit_config.mapper_ber_max
            for ue in metrics.get("per_ue", (metrics,))))


def _md_fixture_passed(fixture, steps):
    initial, final = fixture.get("initial"), fixture.get("final")
    return all(
        record and record["step"] == expected_step
        and all(record["finite"].values())
        and record["gradients"]["finite"] and record["gradients"]["nonzero"]
        and all(ue["mapper_bit_errors"] == ue["block_errors"] == ue["crc_failures"] == 0
                for ue in record["per_ue"])
        for record, expected_step in ((initial, 0), (final, steps)))


def _write_validation_history(output, row):
    """Publish the latest checkpoint's validation row once, including after recovery."""
    path = output / "history.jsonl"
    history = path.read_text() if path.exists() else ""
    if history:
        last_step = json.loads(history.splitlines()[-1])["step"]
        if last_step > row["step"]:
            raise ValueError("Validation history is ahead of the checkpoint")
        if last_step == row["step"]:
            return
    temporary = path.with_suffix(".jsonl.tmp")
    temporary.write_text(history + json.dumps(row, allow_nan=False) + "\n")
    os.replace(temporary, path)


# Keep the MD history hook used by its recovery checks.
_write_md_history = _write_validation_history


# Files written while a run is set up, before its step-0 checkpoint; `.tmp` marks an interrupted publish.
# manifest.json is written first, so every other setup file implies a recorded identity.
SETUP_FILES = {"codec_checks.json", "environment.json", "resolved_config.json", "manifest.json", "configs", "last.pt"}
EXTENSION_FILES = ("history.jsonl", "best.pt", TRAIN_SPEED_FILE, VALIDATION_SPEED_FILE)


def _restart_record(output, signature):
    """The interrupted attempt's manifest, or None when it stopped before publishing one."""
    names = sorted(path.name for path in output.iterdir())
    manifest = output / "manifest.json"
    previous = json.loads(manifest.read_text()) if manifest.exists() else None
    setup_files = SETUP_FILES | set(EXTENSION_FILES) if previous and previous.get("training_extension") else SETUP_FILES
    unexpected = [name for name in names if name.removesuffix(".tmp") not in setup_files]
    if unexpected:
        raise ValueError(f"Resume found no last.pt in {output} and files a setup does not write: {unexpected}")
    if previous is None:
        if any(not name.endswith(".tmp") for name in names):
            raise ValueError(f"Resume found no last.pt and no manifest in {output}; it records no run identity")
        return None
    recorded = previous.get("signature")
    if recorded is None:
        raise ValueError(f"Resume found no last.pt in {output} and a manifest without a training signature; "
                         "move the directory away to start over")
    if not resume_signature_matches({"format_version": 2, "signature": recorded}, signature):
        raise ValueError("Resume requires identical data/optimizer configuration")
    return previous


def _init_identity(records):
    return [(record["path"], record.get("reference"), record["sha256"]) for record in records]


def train(experiment: Experiment, device, options, output, root, resume=False,
          allow_source_change=False, *, init=None, config_files=(), artifact_root=None, extend_from=None,
          extension_smoke=False):
    check_training_layout(experiment, options.stage)
    options.validate()
    init = {} if init is None else init
    if options.stage == "md" and init:
        raise ValueError("MD training uses built-in initialization")
    if init.keys() - {"outer", "inner"}:
        raise ValueError("Checkpoint initialization requires outer or inner network names")
    output = Path(output)
    if extension_smoke and (options.overfit or set(options.stage_overrides) - RESOURCE_OVERRIDES != {"steps"}
                            or not (resume or extend_from is not None)):
        raise ValueError("Diagnostic extension requires an explicit step limit on an extension run")
    if extend_from is not None:
        extend_from = Path(extend_from).resolve()
        if resume or init or (experiment.receiver.kind, experiment.link.system.layout_version, options.stage) != (
                "b1", 2, "outer"):
            raise ValueError("Training extension requires a new B1 v2 outer run without --resume or --init")
        if ((not _formal_training(options) and not extension_smoke) or options != type(options).from_experiment(
                experiment, options.stage, options.seed, **options.stage_overrides)):
            raise ValueError("Training extension requires formal options with the new step limit in TOML")
        if output.resolve().is_relative_to(extend_from.parent) or extend_from.is_relative_to(output.resolve()):
            raise ValueError("Training extension output must be separate from the source run")
    if not resume:
        output.mkdir(parents=True, exist_ok=False)
    with writer_lock(output):
        return _train(experiment, device, options, output, root, resume, allow_source_change,
                      init, config_files, artifact_root or root, extend_from, extension_smoke)


def _train(experiment, device, options, output, root, resume, allow_source_change, init, config_files, artifact_root,
           extend_from, extension_smoke):
    stage = STAGES[options.stage]
    model, codec, networks = build_training(experiment, device, options)
    is_md = networks.md is not None
    signature = training_signature(experiment, options)
    feedback = signature.get("feedback_contract")
    mobility = signature.get("mobility")
    record_validation = is_md or bool(feedback) or bool(mobility)
    write_history = _write_md_history if is_md else _write_validation_history
    md_fixture = {} if is_md and options.overfit else None
    layout_id = model.components.adapter.layout_id
    if codec is None:
        binding = {"bp_contract": bp20_contract()}
        decoder_record = binding
        checkpoint_checks = binding | ({"model_kind": "md"} if is_md else {})
    else:
        binding = {"codec_layout_id": codec.layout_id}
        decoder_record = {"codec": codec.metadata()}
        checkpoint_checks = {"codec_id": codec.layout_id}
    data = TrainingData(model, options)
    config = experiment.link
    provenance = collect(root)
    hashes = provenance["file_hashes"]
    start_step, best_score, stale, previous_elapsed = 0, None, 0, 0.
    microbatch = options.microbatch
    option_values = asdict(options)
    if options.mcs_index == 9:
        option_values.pop("mcs_index")
    stage_config = signature["stage_config"]
    model_config = signature["model_config"]
    model_keys = tuple(model_config)
    checkpoint_models = {key: model_config[key] for key in stage.networks}
    if is_md:
        contract = signature["md_contract"]
    if md_fixture is not None:
        md_fixture.update(bce_llr_scale=MD_FIXTURE_LLR_SCALE, frames=options.overfit_config.frames,
                          target_steps=options.steps)
    resume_source_changes = []
    init_checkpoints = []
    validation_record = None
    initial_validation = None
    recorded_signature = _json_identity(signature)
    formal = _formal_training(options)
    extension = None
    anchor_manifest = None
    restart = None
    if resume and not (output / "last.pt").exists():
        # Interrupted before the step-0 checkpoint: nothing was committed, so start over in place
        # once the interrupted attempt's identity is confirmed.
        restart = _restart_record(output, recorded_signature)
        if restart and (extension := restart.get("training_extension")):
            if (restart["signature"] != recorded_signature or (not formal and not extension_smoke) or init
                    or restart.get("formal_training") is not formal):
                raise ValueError("Extension restart requires the original target training configuration")
            extend_from = Path(extension["source_checkpoint"])
        elif extension_smoke:
            raise ValueError("Diagnostic extension restart needs an extension manifest")
        resume = False
    if extend_from is not None:
        checkpoint, verified, anchor_manifest = _extension_checkpoint(
            extend_from, experiment, options, layout_id, signature, device, smoke=extension_smoke)
        if extension is not None and extension != verified:
            raise ValueError("Training extension anchor changed after the interrupted setup")
        extension = verified
        previous = anchor_manifest
    if resume or extension is not None:
        manifest_path = output / "manifest.json"
        if resume:
            previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
            if is_md and previous.get("status") == "completed":
                digest = previous.get("last_checkpoint_sha256")
                if not digest:
                    raise ValueError("Completed MD run lacks a committed last.pt SHA256")
                checkpoint, _ = read_checkpoint(output / "last.pt", device, layout_id,
                                                **checkpoint_checks, sha256=digest)
            else:
                checkpoint = load_checkpoint(output / "last.pt", device, layout_id, **checkpoint_checks)
            extension = checkpoint.get("training_extension")
            if extension is not None and (previous.get("training_extension") != extension
                    or checkpoint["signature"] != signature or (not formal and not extension_smoke) or init
                    or previous.get("formal_training") is not formal):
                raise ValueError("Extension resume requires the original target training configuration")
            if extension_smoke and extension is None:
                raise ValueError("Diagnostic extension resume needs an extension checkpoint")
            if not resume_signature_matches(checkpoint, signature):
                raise ValueError("Resume requires identical data/optimizer configuration")
        recorded_models = checkpoint_model_config(checkpoint)
        for key in model_keys:
            module = getattr(networks, key)
            expected = module.config if module is not None else None
            if getattr(recorded_models, key) != expected:
                raise ValueError(f"Resume {key} model configuration differs from the experiment")
        previous_hashes = checkpoint["source_hashes"]
        if previous_hashes != hashes and not allow_source_change:
            raise ValueError("Resume source differs; use --allow-source-change to continue")
        init_checkpoints = previous.get("init_checkpoints", [])
        resume_source_changes = previous.get("resume_source_changes", [])
        if is_md:
            initial_validation = checkpoint["initial_validation"]
            if checkpoint["step"] > 0 and initial_validation is None:
                raise ValueError("MD checkpoint is missing step-0 validation")
        if previous_hashes != hashes:
            resume_source_changes.append({"step": checkpoint["step"],
                                          "source_changes": changed_files(previous_hashes, hashes),
                                          "previous_provenance": checkpoint.get("provenance", {"file_hashes": previous_hashes}),
                                          "provenance": provenance})

    for key in ("outer", "inner"):
        path = init.get(key)
        if path:
            record, expected = {}, None
            if isinstance(path, str) and path.startswith("@"):
                reference = path
                path, expected = resolve_artifact(reference, artifact_root)
                record["reference"] = reference
            pretrained, record["sha256"] = read_checkpoint(path, device, layout_id,
                                                           sha256=expected, **checkpoint_checks)
            module = getattr(networks, key)
            if module is None or pretrained.get(key) is None:
                raise ValueError("Checkpoint does not contain requested network")
            if getattr(checkpoint_model_config(pretrained), key) != module.config:
                raise ValueError(f"Pretrained {key} model configuration differs from the experiment")
            module.load_state_dict(pretrained[key])
            init_checkpoints.append({"path": str(path), **record, **checkpoint_source_changes(pretrained, hashes)})
    if not resume and any(not init.get(key) for key in stage.required_init):
        raise ValueError(f"{options.stage.capitalize()} training requires both pretrained checkpoints")
    if restart is not None and extension is None:
        if _init_identity(restart.get("init_checkpoints", [])) != _init_identity(init_checkpoints):
            raise ValueError("Resume initialization checkpoints differ from the interrupted run")
        previous_hashes = restart["source_hashes"]
        resume_source_changes = restart.get("resume_source_changes", [])
        if previous_hashes != hashes:
            if not allow_source_change:
                raise ValueError("Resume source differs; use --allow-source-change to continue")
            resume_source_changes.append({"step": 0, "source_changes": changed_files(previous_hashes, hashes),
                                          "previous_provenance": restart.get("provenance",
                                                                             {"file_hashes": previous_hashes}),
                                          "provenance": provenance})
    optimizer = torch.optim.AdamW(networks.parameters(), lr=options.learning_rate,
                                  weight_decay=options.weight_decay)
    if resume or extension is not None:
        for key in stage.networks:
            getattr(networks, key).load_state_dict(checkpoint[key])
        optimizer_state = checkpoint["optimizer"]
        if anchor_manifest is not None:
            expected_groups = optimizer.state_dict()["param_groups"]
            state = optimizer_state["state"]
            if (optimizer_state["param_groups"] != expected_groups
                    or set(state) != {p for group in expected_groups for p in group["params"]}
                    or any(not {"step", "exp_avg", "exp_avg_sq"} <= item.keys()
                           or item["step"].item() != checkpoint["step"] for item in state.values())):
                raise ValueError("Training extension requires the complete AdamW state at the source step")
        optimizer.load_state_dict(optimizer_state)
        restore_random(checkpoint["random_state"])
        start_step, best_score, stale = checkpoint["step"], checkpoint["best_score"], checkpoint["stale"]
        previous_elapsed = checkpoint["elapsed_seconds"]
        microbatch = min(options.microbatch, checkpoint.get("microbatch", options.microbatch))
        # Older checkpoints carry no validation record; they revalidate at their next interval.
        recorded = checkpoint.get("validation")
        if recorded is not None and recorded["step"] == start_step:
            validation_record = recorded
        if md_fixture is not None:
            md_fixture.update(checkpoint["md_fixture"])
            md_fixture["target_steps"] = options.steps
    status = {"status": "running", "label": experiment.label, "stage": options.stage,
              "stage_config": stage_config, "model_config": model_config, "seed": options.seed,
              "options": option_values, "config": config.to_dict(), "source_hashes": hashes,
              "config_files": run_config_copies(config_files),
              "provenance": provenance, "init_checkpoints": init_checkpoints,
              "resume_source_changes": resume_source_changes,
              "layout_id": layout_id, **decoder_record,
              "device": device, "formal_training": formal, "signature": recorded_signature}
    if extension is not None:
        # A diagnostic extension uses the same anchor and commits one additional update.
        status["training_extension"] = extension
    if is_md:
        status.update(md_contract=contract, trainable_parameters=sum(p.numel() for p in networks.parameters()
                                                                     if p.requires_grad))
    if feedback:
        status["feedback_contract"] = feedback
    if md_fixture is not None:
        status.update(md_fixture=md_fixture, overfit_passed=False)
    # The identity is published before any other file, so a restart can always check it.
    write_json(output / "manifest.json", status)
    save_run_config(output, config_files, experiment)
    with preserve_random_state():
        write_json(output / "codec_checks.json", oracle_check(model, codec))
        write_json(output / "environment.json", environment_snapshot(device))
    if anchor_manifest is not None:
        trace_hashes = {anchor_manifest[key]["path"]: anchor_manifest[key]["sha256"]
                        for key in ("training_speeds", "validation_speeds") if key in anchor_manifest}
        if mobility and not {TRAIN_SPEED_FILE, VALIDATION_SPEED_FILE} <= trace_hashes.keys():
            raise ValueError("Training extension requires the committed source mobility traces")
        for name in EXTENSION_FILES:
            source = extend_from.parent / name
            if name in trace_hashes:
                source = verify_file(extend_from.parent, name, trace_hashes[name])
            if source.is_file():
                temporary = output / (name + ".tmp")
                copyfile(source, temporary)
                os.replace(temporary, output / name)
    stopped = []
    old_handlers = {}
    for sig in (signal.SIGTERM, signal.SIGINT):
        old_handlers[sig] = signal.signal(sig, lambda signum, frame: stopped.append(signum))
    started = time.monotonic()
    metrics = None if validation_record is None else validation_record["metrics"]
    if metrics is not None:
        status["validation"] = metrics
    step = start_step
    validated_step = start_step if not is_md or validation_record is not None else None
    speed_stream = None

    def validation_due():
        if md_fixture is not None:
            return step in (0, options.steps)
        return step % options.eval_interval == 0 or step == options.steps

    def save(improved_score=None):
        nonlocal best_score, stale
        if speed_stream is not None:
            speed_stream.flush()
            os.fsync(speed_stream.fileno())
        value = {"format_version": 2, "stage": options.stage, "model_kind": options.stage,
                 "model_config": checkpoint_models, "signature": signature,
                 "layout_id": layout_id, **binding,
                 "source_hashes": hashes, "provenance": provenance,
                 "step": step, "best_score": best_score if improved_score is None else improved_score,
                 "stale": stale if improved_score is None else 0,
                 "microbatch": microbatch,
                 # The overfit gate is decided from this record if a resume starts at this step.
                 "validation": validation_record if validation_record and validation_record["step"] == step else None,
                 "optimizer": optimizer.state_dict(), "random_state": random_state(),
                 "elapsed_seconds": previous_elapsed + time.monotonic() - started,
                 **{key: getattr(networks, key).state_dict() if key in stage.networks else None
                    for key in model_keys}}
        if is_md:
            value["md_contract"] = contract
            value["initial_validation"] = initial_validation
        if feedback:
            value["feedback_contract"] = feedback
        if md_fixture is not None:
            value["md_fixture"] = md_fixture
        if extension is not None:
            value["training_extension"] = extension
        if improved_score is not None:
            atomic_save(value, output / "best.pt")
            # Advance the score published in last only once best is committed.
            best_score, stale = improved_score, 0
        atomic_save(value, output / "last.pt")

    def run_validation(network):
        nonlocal microbatch
        while True:
            try:
                return validate(data, network, replace(options, microbatch=microbatch))
            except torch.cuda.OutOfMemoryError:
                if microbatch == 1:
                    raise
                microbatch //= 2
                while options.batch_size % microbatch:
                    microbatch -= 1
                torch.cuda.empty_cache()

    def validation_row(record):
        return {"step": record["step"],
                "elapsed_seconds": record.get("elapsed_seconds", previous_elapsed + time.monotonic() - started),
                **record["metrics"]}

    def commit_validation():
        nonlocal metrics, validation_record, initial_validation, validated_step, stale
        metrics = run_validation(networks)
        if experiment.receiver.kind == "b1" and not math.isfinite(metrics["mapper_bce"]):
            raise TrainingInstability("Nonfinite validation Mapper BCE")
        if mobility and not (output / VALIDATION_SPEED_FILE).exists():
            _save_validation_speeds(data, options, output)
        if md_fixture is not None:
            endpoint = "initial" if step == 0 else "final"
            record = md_fixture[endpoint] = {"step": step, "per_ue": metrics["per_ue"], "finite": metrics["finite"]}
            networks.zero_grad(set_to_none=True)
            try:
                # Probe a fixed effective batch at both endpoints without changing the weights.
                _backward_batch(data, networks, options, 0, microbatch)
                record["gradients"] = _gradient_report(networks.md)
            finally:
                networks.zero_grad(set_to_none=True)
        validation_record = {"step": step, "metrics": metrics}
        if record_validation:
            validation_record["elapsed_seconds"] = previous_elapsed + time.monotonic() - started
            if is_md and step == 0:
                initial_validation = validation_record
        score = tuple(metrics[key] for key in stage.score_metrics)
        if best_score is None or score < tuple(best_score):
            save(score)
        else:
            stale += 1
            save()
        validated_step = step
        row = validation_row(validation_record)
        if record_validation:
            write_history(output, row)
        else:
            with (output / "history.jsonl").open("a") as stream:
                stream.write(json.dumps(row) + "\n")
        print(f"{options.stage} seed={options.seed} step={step}: "
              f"loss={metrics['loss']:.6g}, mapper BER={metrics['mapper_ber']:.6g}, "
              f"TB BLER={metrics['bler']:.6g}", flush=True)
        status.update(step=step, validation=metrics, microbatch=microbatch)
        write_json(output / "manifest.json", status)

    try:
        if not resume:
            # The first validation can fail to commit, even on a one-step run.
            save()
        if mobility:
            speed_stream = _open_speed_trace(output, start_step * options.batch_size, model.components.adapter.num_tx)
            status["training_speeds"] = {"path": TRAIN_SPEED_FILE, "dtype": "<f4",
                                         "axes": ["training_frame", "ue"]}
        if validation_record is not None and (record_validation or config.system.layout_version == 2):
            write_history(output, validation_row(validation_record))
        if is_md and step in (0, options.steps) and validation_record is None:
            commit_validation()
        while step < options.steps:
            # A resume can start after a stop condition was committed but before the status was written.
            if options.overfit and not is_md and metrics is not None and _overfit_passed(metrics, options):
                status["status"] = "completed"
                break
            if not options.overfit and not is_md and stale >= options.patience:
                status["status"] = "early_stopped"
                break
            if stopped or previous_elapsed + time.monotonic() - started >= options.max_hours * 3600:
                status["status"] = "interrupted" if stopped else "budget_exhausted"
                break
            networks.train()
            microbatch = optimizer_step(data, networks, optimizer, options, step, microbatch)
            if speed_stream is not None:
                speed_stream.write(_speed_values(data.batch(step, 0, options.batch_size)).tobytes())
            step += 1
            if validation_due():
                commit_validation()
                if options.overfit and not is_md and _overfit_passed(metrics, options):
                    status["status"] = "completed"
                    break
                if stale >= options.patience and not options.overfit and not is_md:
                    status["status"] = "early_stopped"
                    break
        else:
            status["status"] = "completed"
        if (is_md and not options.overfit and status["status"] == "completed"
                and networks.md.config.variant in ("pdp", "cnn")):
            if options.mcs_index == 9:
                with preserve_random_state():
                    md = MdReceiver(model.components, networks.md.config, det="kbest")
                    md.load_state_dict(networks.md.state_dict())
                    migrated = NeuralReceiverNetwork(model.components, front="md", md=md)
                    status["kbest_validation"] = {"det": "kbest", "llr_scale": 1., **run_validation(migrated)}
            if networks.md.pdp is not None:
                status["pdp"] = _save_pdp(output, networks.md.pdp)
        save()
        if options.overfit:
            passed = (_md_fixture_passed(md_fixture, options.steps) if is_md else
                      metrics is not None and _overfit_passed(metrics, options))
            status["overfit_passed"] = passed
            if not passed and status["status"] == "completed":
                status["status"] = "overfit_failed"
        status.update(step=step, elapsed_seconds=previous_elapsed + time.monotonic() - started)
        if config.system.layout_version == 2 and status["status"] == "completed":
            status["last_checkpoint_sha256"] = sha256(output / "last.pt")
        if speed_stream is not None:
            status["training_speeds"].update(frames=step * options.batch_size,
                                             sha256=sha256(output / TRAIN_SPEED_FILE))
            validation_speeds = output / VALIDATION_SPEED_FILE
            if validation_speeds.exists():
                status["validation_speeds"] = {"path": VALIDATION_SPEED_FILE, "sha256": sha256(validation_speeds)}
        write_json(output / "manifest.json", status)
        return status
    except BaseException as exc:
        if validated_step == step or not validation_due():
            save()
        status.update(status="failed", step=step, error=str(exc))
        if isinstance(exc, TrainingInstability):
            status.update(instability="nonfinite_loss_or_gradient",
                          elapsed_seconds=previous_elapsed + time.monotonic() - started)
        if isinstance(exc, MdValidationError) and md_fixture is not None:
            endpoint = "initial" if step == 0 else "final"
            md_fixture[endpoint] = {"step": step, "finite": exc.finite}
        write_json(output / "manifest.json", status)
        raise
    finally:
        if speed_stream is not None:
            speed_stream.close()
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)
