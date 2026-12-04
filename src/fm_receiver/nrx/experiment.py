"""Resolve and identify native NRX experiments without importing either framework."""

from dataclasses import asdict
import json
from pathlib import Path

from .. import provenance
from ..config.pusch import V2_MCS
from ..config.schema import NrxCycleConfig, require_nrx_layout
from ..data.shards import fingerprint, pusch_identity, require_legacy_manifest


TOPOLOGY_FIELDS = ("layout_version", "num_tx", "num_rx_ant", "ue_table")
CYCLE_PROTOCOL = "cycle-640k-v1"
CYCLE_FRAMES = 640_000
CYCLE_ANCHOR = 40_000
CYCLE_TRAINING = {"steps": 200_000, "batch_size": 16, "eval_interval": 2500,
                  "validation_frames": 4096, "patience": 20}


def cycle_config(experiment):
    raw = experiment.get("nrx_cycle")
    if raw is None:
        return None
    if not isinstance(raw, dict) or raw.get("protocol") != CYCLE_PROTOCOL:
        raise ValueError("Unknown NRX cycle protocol")
    try:
        config = NrxCycleConfig(**{key: value for key, value in raw.items() if key != "protocol"}).validate()
    except TypeError as exc:
        raise ValueError("Invalid NRX cycle manifest bindings") from exc
    training = experiment["training"]
    if (tuple(experiment.get(key) for key in TOPOLOGY_FIELDS[:3]) != (2, 2, 4)
            or tuple(training["seeds"]) != (42, 43)
            or any(type(training[key]) is not int or training[key] != expected
                   for key, expected in CYCLE_TRAINING.items())):
        raise ValueError("NRX cycle requires the fixed u2r4 200k/16/2500/4096/20 protocol with seeds 42 and 43")
    return config


def _implementation(record):
    locks = {name: digest for name, digest in record["environment_locks"].items()
             if Path(name).parent == Path("environments/nrx")}
    return record["file_hashes"] | locks


def resolve_native_experiment(experiment, root, upstream):
    """Build a JSON-ready descriptor from an NRX experiment and prepared sources."""
    if experiment.receiver.kind != "nrx":
        raise ValueError("The native worker requires an NRX experiment")
    system = experiment.link.system
    require_nrx_layout(system.layout_version, system.num_tx, system.num_rx_ant)
    model = {"name": "NRX-matched", **asdict(experiment.model.nrx)}
    training = experiment.training
    stage, overfit = training.stages["nrx"], training.overfit
    options = {key: getattr(stage, key) for key in ("steps", "batch_size", "microbatch", "eval_interval",
                                                    "validation_frames", "patience", "learning_rate")}
    options.update(seeds=training.seeds, weight_decay=training.weight_decay, gradient_clip=training.gradient_clip,
                   overfit_steps=overfit.max_steps, overfit_eval_interval=overfit.eval_interval)
    data = {"shard_frames": experiment.data.shard_frames, "training": asdict(stage.data),
            "overfit": {key: getattr(overfit, key) for key in ("frames", "channel", "snr_db", "seed_base",
                                                             "mapper_ber_max")}}
    source = asdict(experiment.source)
    lock = upstream["upstream_lock"]
    if source != {key: lock[key] for key in source}:
        raise ValueError("Prepared upstream source differs from the experiment")
    resolved = {
        "format": 2, "label": experiment.label, "model": model, "training": options, "data": data,
        "source": source, "sources": {"upstream": str(upstream["upstream"]), "upstream_lock": lock},
        "system_config": experiment.link.to_dict(), "implementation": _implementation(provenance.collect(root)),
    }
    if system.layout_version == 2:
        resolved.update(layout_version=2, num_tx=system.num_tx, num_rx_ant=system.num_rx_ant,
                        ue_table=[asdict(ue) for ue in experiment.link.ue_table])
        if system.mcs_index != 9:
            resolved["pusch"] = pusch_identity(V2_MCS[system.mcs_index].layout, mcs_index=system.mcs_index)
    if experiment.nrx_cycle is not None:
        resolved["nrx_cycle"] = {"protocol": CYCLE_PROTOCOL, **asdict(experiment.nrx_cycle)}
        cycle_config(resolved)
    # Match what the native process sees, including lists for TOML tuples.
    return json.loads(json.dumps(resolved))


def experiment_fingerprint(experiment):
    multi_user = experiment.get("layout_version") == 2
    if not multi_user or "legacy" in experiment:
        require_legacy_manifest(experiment, "NRX experiment", "Use a v2 NRX descriptor for multi-user data.")
    source = experiment["sources"]
    if "legacy" in experiment:
        # The 11-25 checkpoints include the original implementation in their identity.
        value = {key: item for key, item in experiment.items() if key not in ("sources", "legacy")}
        value["legacy_tag"] = experiment["legacy"]["tag"]
        value["provenance"] = {key: source[key] for key in ("upstream_lock", "frozen_hashes", "checkpoint_hashes")}
    elif experiment.get("format") == 2:
        value = {key: experiment[key] for key in ("format", "label", "model", "training", "data", "source")}
        value["upstream_lock"] = source["upstream_lock"]
        config = experiment["system_config"]
        value["system_config"] = {key: config[key] for key in ("system", "dmrs")}
        if multi_user:
            value.update({key: experiment[key] for key in TOPOLOGY_FIELDS})
            mcs = config["system"]["mcs_index"]
            if mcs != 9:
                expected = pusch_identity(V2_MCS[mcs].layout, mcs_index=mcs)
                if experiment.get("pusch") != expected:
                    raise ValueError("NRX descriptor PUSCH identity differs from the configured MCS")
                value["pusch"] = expected
        if cycle_config(experiment) is not None:
            value["nrx_cycle"] = experiment["nrx_cycle"]
    else:
        raise ValueError("Unsupported native NRX experiment format")
    return fingerprint(value)


def implementation_record(root, experiment):
    record = provenance.collect(root)
    hashes = _implementation(record)
    return {"implementation_changes": provenance.changed_files(experiment["implementation"], hashes),
            "implementation_hashes": hashes, "provenance": record}


def validate_source_change(action, changes, allow_source_change=False):
    if action == "train" and any(changes.values()) and not allow_source_change:
        raise ValueError("Training implementation differs; use --allow-source-change to continue")
