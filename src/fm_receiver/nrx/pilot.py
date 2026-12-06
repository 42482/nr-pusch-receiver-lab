"""Verify the source checkpoint and layouts for a native NRX slot override."""

import numpy as np

from ..config.loader import link_from_dataset
from ..config.pusch import v2_layout_id
from ..data.shards import load_npz, pusch_identity, read_json, read_manifest, sha256, verify_file
from .experiment import TOPOLOGY_FIELDS


def _m5_source_binding(checkpoint_dir, descriptor_sha256, saved, training, source):
    """Bind old M5 NRX weights to the slot-0 layout checked by the joint B1/NRX import."""
    imported = checkpoint_dir.resolve().parent
    record_path = imported / "manifest.json"
    digest = sha256(record_path)
    record = read_json(record_path)
    files = record["files"]
    expected = {"status": "completed", "formal_training": True, "step": 40000,
                "topology": f"u{source['num_tx']}r{source['num_rx_ant']}",
                "training_seed": training["training_seed"], "nrx": training}
    if (checkpoint_dir.resolve() != imported / "nrx" or training["checkpoint_selection"] != "last"
            or training["training_step"] != 40000 or saved.get("formal_training") is not True
            or any(record.get(key) != value for key, value in expected.items())
            or record.get("prepared_experiment_sha256") != descriptor_sha256
            or record.get("nrx_experiment_fingerprint") != saved["identity"]["experiment"]
            or any(files.get(f"nrx/{name}") != value
                   for name, value in training["checkpoint_identity"]["file_sha256"].items())):
        raise ValueError("NRX M5 import does not bind the descriptor and selected checkpoint")
    train_check, b1 = (read_json(verify_file(imported, name, files[name]))
                       for name in ("train_check.json", "b1/manifest.json"))
    for name in ("nrx/manifest.json", "nrx/resume.json"):
        verify_file(imported, name, files[name])
    if (any(train_check.get(key) != value for key, value in expected.items())
            or b1["layout_id"] != source["layout_id"]
            or b1.get("last_checkpoint_sha256") != record["b1_last_sha256"]
            or train_check.get("b1_last_sha256") != record["b1_last_sha256"]
            or any(b1["config"][key] != source["system_config"][key] for key in ("system", "dmrs"))):
        raise ValueError("NRX M5 import does not bind the source layout")
    return {"m5_import_sha256": digest, "m5_train_check_sha256": files["train_check.json"]}


def _verified_grid(directory, metadata):
    grid = load_npz(verify_file(directory, metadata["layout_file"], metadata["layout_sha256"]),
                    fields={"type_grid", "pilots", "data_re_indices"}, field_error="Unexpected layout fields")
    link = link_from_dataset(metadata["system_config"])
    if (link.system.layout_version != 2
            or v2_layout_id(link.system, link.ue_table, metadata["layout"]["cyclic_prefix_samples"], grid)
            != metadata["layout_id"]):
        raise ValueError("NRX pilot override requires verified v2 layout bytes")
    return grid


def pilot_override(source_dir, target_dir, checkpoint_dir, experiment, descriptor_sha256, metadata, saved, training):
    source = read_manifest(source_dir)
    identity = saved["identity"]
    system = experiment["system_config"]["system"]
    if (experiment.get("format") != 2 or experiment.get("layout_version") != 2
            or "legacy" in experiment or source["identity"].get("kind") != "test"
            or source.get("diagnostic") or source.get("formal") is False or system["slot_number"] != 0
            or any(source["system_config"][key] != experiment["system_config"][key] for key in ("system", "dmrs"))
            or any(source.get(key) != experiment[key] for key in TOPOLOGY_FIELDS)):
        raise ValueError("NRX pilot override source must be the frozen slot 0 test layout for the descriptor")
    source_grid = _verified_grid(source_dir, source)
    target_grid = _verified_grid(target_dir, metadata)
    left, right = (record["system_config"] for record in (source, metadata))
    target_slot = right["system"]["slot_number"]
    if (left["system"] | {"slot_number": target_slot} != right["system"]
            or any(left[key] != right[key] for key in ("dmrs", "receiver"))
            or {key: value for key, value in source["layout"].items() if key != "layout_id"}
            != {key: value for key, value in metadata["layout"].items() if key != "layout_id"}
            or any(not np.array_equal(source_grid[key], target_grid[key]) for key in ("type_grid", "data_re_indices"))
            or not np.array_equal(source_grid["pilots"] != 0, target_grid["pilots"] != 0)):
        raise ValueError("NRX pilot override requires identical v2 PUSCH structure")
    if (target_slot == 0 or source["layout_id"] == metadata["layout_id"]
            or np.array_equal(source_grid["pilots"], target_grid["pilots"])):
        raise ValueError("NRX pilot override requires a different slot and different pilot values")
    pusch = pusch_identity(source["layout"])
    if ("pusch" in identity or "pusch" in experiment or "cycle" in identity) and identity.get("pusch") != pusch:
        raise ValueError("NRX checkpoint PUSCH identity differs from the source layout")
    binding = {}
    if "layout_id" not in identity and system["mcs_index"] == 9 and "cycle" not in identity:
        binding = _m5_source_binding(checkpoint_dir, descriptor_sha256, saved, training, source)
    elif identity.get("layout_id") != source["layout_id"]:
        raise ValueError("NRX checkpoint layout differs from the source layout")
    override = {"source_layout_id": source["layout_id"], "target_layout_id": metadata["layout_id"],
                "overrides": {"slot_number": {"source": 0, "target": target_slot}},
                "source_experiment_fingerprint": identity["experiment"],
                "source_descriptor_sha256": descriptor_sha256,
                "source_dataset_sha256": sha256(source_dir / "manifest.json"),
                "target_dataset_sha256": sha256(target_dir / "manifest.json"), **training, **binding}
    return experiment | {"system_config": metadata["system_config"]}, target_grid, override
