"""Resolve and identify native NRX experiments without importing either framework."""

from dataclasses import asdict
import json
from pathlib import Path

from .. import provenance
from ..config.pusch import V2_MCS
from ..config.schema import require_nrx_layout
from ..data.shards import fingerprint, pusch_identity, require_legacy_manifest


TOPOLOGY_FIELDS = ("layout_version", "num_tx", "num_rx_ant", "ue_table")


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
