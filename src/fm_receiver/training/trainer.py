"""Optimization, validation and checkpoint recovery for all training stages."""

from dataclasses import asdict, fields, replace
from pathlib import Path
import json
import signal
import time

import torch
from torch import nn

from ..config import Experiment, StageConfig
from ..data.schema import ReceiverResult
from ..data.shards import sha256, writer_lock
from ..decoders.tb import bp20_contract, decode_mapper_oracle
from ..e2e_model import E2EModel
from ..models.outer import OuterTransformer
from ..models.gecct import GroupedECCT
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
from .stages import STAGES, check_training_layout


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
    networks = NeuralReceiverNetwork(model.components, outer, codec, inner, front=stage.front).to(device)
    if options.chest_loss_weight > 0:
        if outer is None or not outer.config.chest_readout or stage.front != "outer":
            raise ValueError("chest_loss_weight needs a trained outer receiver with model.outer.chest_readout = true")
        networks.chest_loss_weight = options.chest_loss_weight
    return model, codec, networks


def optimizer_step(data, networks, optimizer, options, step, microbatch):
    """Retry only forward/backward OOMs; effective data/batch stays unchanged."""
    while True:
        optimizer.zero_grad(set_to_none=True)
        try:
            for offset in range(0, options.batch_size, microbatch):
                batch = data.batch(step, offset, microbatch)
                loss, _, _, _ = networks.loss(batch)
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("Nonfinite training loss")
                (loss * microbatch / options.batch_size).backward()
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
    for name in ("outer", "inner"):
        module = getattr(networks, name)
        if module is not None:
            grads = [p.grad for p in module.parameters() if p.grad is not None]
            if not grads or not all(bool(torch.isfinite(g).all()) for g in grads) or not any(
                    bool((g != 0).any()) for g in grads):
                raise FloatingPointError(f"Missing/nonfinite gradient in {name}")
    nn.utils.clip_grad_norm_(networks.parameters(), options.gradient_clip, error_if_nonfinite=True)
    optimizer.step()
    return microbatch


@torch.no_grad()
def validate(data, networks, options):
    networks.eval()
    adapter = networks.components.adapter
    multi_user = adapter.layout_version == 2
    counts = ErrorCounts()
    total_loss = total_bce = errors = bits = total_chest = 0
    chest_by_channel, frames_by_channel = {"awgn": 0., "tdl_a": 0.}, {"awgn": 0, "tdl_a": 0}
    total = options.overfit_config.frames if options.overfit else options.validation_frames
    for offset in range(0, total, options.microbatch):
        size = min(options.microbatch, total - offset)
        batch = data.batch(0, offset, size, validation=True)
        loss, bce, error, output = networks.loss(batch, decode=True, track_ues=multi_user)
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
    return not options.overfit and not set(options.stage_overrides) - RESOURCE_OVERRIDES


def _overfit_passed(metrics, options):
    return metrics["block_errors"] == 0 and (
        not STAGES[options.stage].check_mapper_ber or
        all(ue["mapper_ber"] <= options.overfit_config.mapper_ber_max
            for ue in metrics.get("per_ue", (metrics,))))


# Files written while a run is set up, before its step-0 checkpoint; `.tmp` marks an interrupted publish.
# manifest.json is written first, so every other setup file implies a recorded identity.
SETUP_FILES = {"codec_checks.json", "environment.json", "resolved_config.json", "manifest.json", "configs", "last.pt"}


def _restart_record(output, signature):
    """The interrupted attempt's manifest, or None when it stopped before publishing one."""
    names = sorted(path.name for path in output.iterdir())
    unexpected = [name for name in names if name.removesuffix(".tmp") not in SETUP_FILES]
    if unexpected:
        raise ValueError(f"Resume found no last.pt in {output} and files a setup does not write: {unexpected}")
    manifest = output / "manifest.json"
    if not manifest.exists():
        if any(not name.endswith(".tmp") for name in names):
            raise ValueError(f"Resume found no last.pt and no manifest in {output}; it records no run identity")
        return None
    previous = json.loads(manifest.read_text())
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
          allow_source_change=False, *, init=None, config_files=(), artifact_root=None):
    check_training_layout(experiment, options.stage)
    options.validate()
    init = {} if init is None else init
    if init.keys() - {"outer", "inner"}:
        raise ValueError("Checkpoint initialization requires outer or inner network names")
    output = Path(output)
    if not resume:
        output.mkdir(parents=True, exist_ok=False)
    with writer_lock(output):
        return _train(experiment, device, options, output, root, resume, allow_source_change,
                      init, config_files, artifact_root or root)


def _train(experiment, device, options, output, root, resume, allow_source_change, init, config_files, artifact_root):
    stage = STAGES[options.stage]
    model, codec, networks = build_training(experiment, device, options)
    layout_id = model.components.adapter.layout_id
    if codec is None:
        binding = {"bp_contract": bp20_contract()}
        decoder_record = binding
        checkpoint_checks = binding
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
    stage_config = {item.name: option_values[item.name] for item in fields(StageConfig)}
    model_config = {key: value for key, value in asdict(experiment.model).items() if key in ("outer", "inner")}
    checkpoint_models = {key: model_config[key] for key in ("outer", "inner")
                         if getattr(networks, key) is not None}
    signature = {"label": experiment.label, "stage": options.stage,
                 "stage_config": stage_config, "model_config": model_config,
                 "seed": options.seed, "overfit": options.overfit,
                 "overfit_config": option_values["overfit_config"] if options.overfit else None,
                 "gradient_clip": options.gradient_clip,
                 "weight_decay": options.weight_decay,
                 "config": config.to_dict()}
    resume_source_changes = []
    init_checkpoints = []
    validation_record = None
    recorded_signature = json.loads(json.dumps(signature, default=json_default))
    restart = None
    if resume and not (output / "last.pt").exists():
        # Interrupted before the step-0 checkpoint: nothing was committed, so start over in place
        # once the interrupted attempt's identity is confirmed.
        restart = _restart_record(output, recorded_signature)
        resume = False
    if resume:
        checkpoint = load_checkpoint(output / "last.pt", device, layout_id, **checkpoint_checks)
        if not resume_signature_matches(checkpoint, signature):
            raise ValueError("Resume requires identical data/optimizer configuration")
        recorded_models = checkpoint_model_config(checkpoint)
        for key in ("outer", "inner"):
            module = getattr(networks, key)
            expected = module.config if module is not None else None
            if getattr(recorded_models, key) != expected:
                raise ValueError(f"Resume {key} model configuration differs from the experiment")
        previous_hashes = checkpoint["source_hashes"]
        if previous_hashes != hashes and not allow_source_change:
            raise ValueError("Resume source differs; use --allow-source-change to continue")
        manifest_path = output / "manifest.json"
        if manifest_path.exists():
            previous = json.loads(manifest_path.read_text())
            init_checkpoints = previous.get("init_checkpoints", [])
            resume_source_changes = previous.get("resume_source_changes", [])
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
    if restart is not None:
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
    if resume:
        for key in ("outer", "inner"):
            if getattr(networks, key) is not None:
                getattr(networks, key).load_state_dict(checkpoint[key])
        optimizer.load_state_dict(checkpoint["optimizer"])
        restore_random(checkpoint["random_state"])
        start_step, best_score, stale = checkpoint["step"], checkpoint["best_score"], checkpoint["stale"]
        previous_elapsed = checkpoint["elapsed_seconds"]
        microbatch = min(options.microbatch, checkpoint.get("microbatch", options.microbatch))
        # Older checkpoints carry no validation record; they revalidate at their next interval.
        recorded = checkpoint.get("validation")
        if recorded is not None and recorded["step"] == start_step:
            validation_record = recorded
    status = {"status": "running", "label": experiment.label, "stage": options.stage,
              "stage_config": stage_config, "model_config": model_config, "seed": options.seed,
              "options": option_values, "config": config.to_dict(), "source_hashes": hashes,
              "config_files": run_config_copies(config_files),
              "provenance": provenance, "init_checkpoints": init_checkpoints,
              "resume_source_changes": resume_source_changes,
              "layout_id": layout_id, **decoder_record,
              "device": device, "formal_training": _formal_training(options), "signature": recorded_signature}
    # The identity is published before any other file, so a restart can always check it.
    write_json(output / "manifest.json", status)
    save_run_config(output, config_files, experiment)
    with preserve_random_state():
        write_json(output / "codec_checks.json", oracle_check(model, codec))
        write_json(output / "environment.json", environment_snapshot(device))
    stopped = []
    old_handlers = {}
    for sig in (signal.SIGTERM, signal.SIGINT):
        old_handlers[sig] = signal.signal(sig, lambda signum, frame: stopped.append(signum))
    started = time.monotonic()
    metrics = None if validation_record is None else validation_record["metrics"]
    if metrics is not None:
        status["validation"] = metrics
    step = start_step
    validated_step = start_step

    def validation_due():
        return step % options.eval_interval == 0 or step == options.steps

    def save(improved_score=None):
        nonlocal best_score, stale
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
                 "outer": networks.outer.state_dict() if networks.outer is not None else None,
                 "inner": networks.inner.state_dict() if networks.inner is not None else None}
        if improved_score is not None:
            atomic_save(value, output / "best.pt")
            # Advance the score published in last only once best is committed.
            best_score, stale = improved_score, 0
        atomic_save(value, output / "last.pt")

    try:
        if not resume:
            # The first validation can fail to commit, even on a one-step run.
            save()
        while step < options.steps:
            # A resume can start after a stop condition was committed but before the status was written.
            if options.overfit and metrics is not None and _overfit_passed(metrics, options):
                status["status"] = "completed"
                break
            if not options.overfit and stale >= options.patience:
                status["status"] = "early_stopped"
                break
            if stopped or previous_elapsed + time.monotonic() - started >= options.max_hours * 3600:
                status["status"] = "interrupted" if stopped else "budget_exhausted"
                break
            networks.train()
            microbatch = optimizer_step(data, networks, optimizer, options, step, microbatch)
            step += 1
            if validation_due():
                while True:
                    try:
                        metrics = validate(data, networks, replace(options, microbatch=microbatch))
                        break
                    except torch.cuda.OutOfMemoryError:
                        if microbatch == 1:
                            raise
                        microbatch //= 2
                        while options.batch_size % microbatch:
                            microbatch -= 1
                        torch.cuda.empty_cache()
                validation_record = {"step": step, "metrics": metrics}
                score = tuple(metrics[key] for key in stage.score_metrics)
                improved = best_score is None or score < tuple(best_score)
                if improved:
                    save(score)
                else:
                    stale += 1
                    save()
                validated_step = step
                row = {"step": step, "elapsed_seconds": previous_elapsed + time.monotonic() - started,
                       **metrics}
                with (output / "history.jsonl").open("a") as stream:
                    stream.write(json.dumps(row) + "\n")
                print(f"{options.stage} seed={options.seed} step={step}: "
                      f"loss={metrics['loss']:.6g}, mapper BER={metrics['mapper_ber']:.6g}, "
                      f"TB BLER={metrics['bler']:.6g}", flush=True)
                status.update(step=step, validation=metrics, microbatch=microbatch)
                write_json(output / "manifest.json", status)
                if options.overfit and _overfit_passed(metrics, options):
                    status["status"] = "completed"
                    break
                if stale >= options.patience and not options.overfit:
                    status["status"] = "early_stopped"
                    break
        else:
            status["status"] = "completed"
        save()
        if options.overfit:
            passed = metrics is not None and _overfit_passed(metrics, options)
            status["overfit_passed"] = passed
            if not passed and status["status"] == "completed":
                status["status"] = "overfit_failed"
        status.update(step=step, elapsed_seconds=previous_elapsed + time.monotonic() - started)
        if config.system.layout_version == 2 and status["status"] == "completed":
            status["last_checkpoint_sha256"] = sha256(output / "last.pt")
        write_json(output / "manifest.json", status)
        return status
    except BaseException as exc:
        if validated_step == step or not validation_due():
            save()
        status.update(status="failed", step=step, error=str(exc))
        write_json(output / "manifest.json", status)
        raise
    finally:
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)
