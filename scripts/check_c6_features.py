#!/usr/bin/env python3
"""Check paired masking and all three feedback rounds through the C6 receiver."""

import argparse
from pathlib import Path
import sys

import torch

from fm_receiver.builders import build_pusch
from fm_receiver.config import load_experiment
from fm_receiver.config.loader import link_from_dataset
from fm_receiver.data import shards
from fm_receiver.evaluation.paired import _check_layout
from fm_receiver.models.outer import OuterTransformer
from fm_receiver.paths import output_path
from fm_receiver.receivers.neural import NeuralReceiverNetwork
from fm_receiver.runtime import seed_all
from fm_receiver.sionna_adapter import verify_slot_override

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import c6_common as c6  # noqa: E402
from scripts.check_c5_features import compare_features, read_observation, require_same_bytes  # noqa: E402


@torch.inference_mode()
def compare_turbo_features(source, target, components, config):
    source_outer, target_outer = (OuterTransformer(link.adapter, config).eval() for link in components)
    target_outer.load_state_dict(source_outer.state_dict())
    expected_feedback = []
    runs = []
    for observation, link, outer in zip((source, target), components, (source_outer, target_outer), strict=True):
        adapter = link.adapter
        network = NeuralReceiverNetwork(link, outer).eval()
        supplied_app = torch.linspace(-2., 2., adapter.encoder.n, device=observation.y.device,
                                      dtype=observation.y.real.dtype)
        supplied_app = supplied_app.expand(len(observation.y), adapter.num_tx, -1)
        expected_feedback.append(network.feedback_features(supplied_app))
        iq_end = 2 * adapter.num_rx_ant
        ls_end = iq_end * (1 + adapter.num_tx)
        data_mask = torch.zeros_like(adapter.pilot_mask.flatten(1))
        data_mask.scatter_(1, outer.data_indices, True)
        snapshots = []

        def inspect_embedding(_, inputs):
            features = inputs[0]
            iq, ls, side, feedback = features.split((iq_end, ls_end - iq_end,
                adapter.num_tx + int(config.noise_feature), 3 * adapter.num_tx), dim=1)
            feedback = feedback.unflatten(1, (adapter.num_tx, 3))
            if (torch.count_nonzero(iq[..., adapter.pilot_mask.any(0)])
                    or not torch.isfinite(ls).all() or not torch.isfinite(feedback).all()
                    or torch.count_nonzero(feedback.flatten(-2).masked_select(~data_mask[None, :, None]))):
                raise ValueError("Invalid masked IQ, interpolated LS or feedback tensor")
            snapshots.append((iq, ls, side, feedback))

        handle = outer.embedding.register_forward_pre_hook(inspect_embedding)
        try:
            results = tuple(network.turbo_rounds(observation, decode=True))
        finally:
            handle.remove()
        if len(results) != 3 or len(snapshots) != 3:
            raise ValueError("C6 requires three checked B1-turbo rounds")
        runs.append((outer._v2_y_and_scale2(observation.y[:, 0]), snapshots))

    (source_grid, source_rounds), (target_grid, target_rounds) = runs
    for left, right, field in zip(source_grid, target_grid, ("masked y", "scale2"), strict=True):
        require_same_bytes(left, right, field)
    require_same_bytes(*expected_feedback, "feedback given identical APP")
    differences = []
    for index, (left, right) in enumerate(zip(source_rounds, target_rounds, strict=True)):
        require_same_bytes(left[0], right[0], "normalized y")
        require_same_bytes(left[2], right[2], "pilot masks and log-noise")
        if index == 0:
            require_same_bytes(left[3], right[3], "neutral feedback")
        differences.append(float((left[1] - right[1]).abs().max()))
    return {"ls_max_abs_difference": max(differences), "feedback_rounds_checked": 3}


def check_features(binding_dirs, *, study=c6, comparator=None):
    bindings = [study.read_binding(path, seed) for path, seed in zip(binding_dirs, study.SEEDS, strict=True)]
    seed_all(study.SEEDS[0], "cpu")
    datasets = study.datasets()
    observations, components, links, digests = [], [], [], {}
    for role in ("b", "pilot7"):
        directory = datasets[role]
        digest = shards.sha256(directory / "manifest.json")
        if any(study.dataset_digest(binding, role) != digest for binding in bindings):
            raise ValueError("Feature dataset differs from the frozen bindings")
        metadata = shards.read_manifest(directory)
        link = link_from_dataset(metadata["system_config"])
        if link.system.slot_number != study.SLOTS[role]:
            raise ValueError("Feature dataset slot differs")
        links.append(link)
        component = build_pusch(link, "cpu")
        _check_layout(directory, metadata, component.adapter)
        components.append(component)
        observations.append(read_observation(directory, metadata, study.FEATURE_POINT, study.FEATURE_FRAMES))
        digests[role] = digest
    verify_slot_override(links[0], components[0].adapter, links[1], components[1].adapter)
    require_same_bytes(observations[0].frame_ids, observations[1].frame_ids, "frame IDs")
    require_same_bytes(observations[0].no, observations[1].no, "noise variance")
    arms = {}
    for arm in study.ARMS:
        experiment, _ = load_experiment(study.experiment_path(arm))
        compare = comparator or (compare_turbo_features if arm == "g2" else compare_features)
        arms[arm] = compare(*observations, components, experiment.model.outer)
    return {"status": "completed", "kind": f"{study.MAIN_PIPELINE.split('_', 1)[0]}_feature_check",
            "point": list(study.FEATURE_POINT), "frames": study.FEATURE_FRAMES, "dataset_sha256": digests, "arms": arms}


def main(*, study=c6, comparator=None, description=__doc__):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--binding", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        output = output_path(args.output, *args.binding, *study.datasets().values())
        record = check_features(args.binding, study=study, comparator=comparator)
        with shards.empty_output(output):
            shards.write_json(output / "manifest.json", record)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
