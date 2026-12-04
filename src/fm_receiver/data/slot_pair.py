"""Verify pairing of generated PUSCH frames across a DMRS slot change."""

import torch

from .datasets import testset_coordinates
from ..e2e_model import E2EModel
from ..runtime import seed_all
from ..sionna_adapter import verify_slot_override


def verify_paired_frames(source, target, data_mask):
    """Compare generated frames whose noise fields hold the original noise draws."""
    a, b = source.observation, target.observation
    fields = {"frame_ids": (a.frame_ids, b.frame_ids),
              "tb_bits": (source.labels.tb_bits, target.labels.tb_bits),
              "mapper_bits": (source.labels.mapper_bits, target.labels.mapper_bits),
              "h_true": (source.h_true, target.h_true),
              "noise_variance": (a.no, b.no),
              "pre_addition_noise": (source.noise, target.noise),
              "data_re_y": (a.y[..., data_mask], b.y[..., data_mask])}
    for name, (left, right) in fields.items():
        if left is None or right is None or left.dtype != right.dtype or not torch.equal(left, right):
            raise ValueError(f"Across-slot pairing failed for {name}")
    return list(fields)


@torch.inference_mode()
def probe_slot_pair(testset, source_link, target_link, *, device, channel, snr_db, offset, frames):
    testset.validate()
    point = (channel, snr_db)
    coordinates = testset_coordinates(testset)
    if point not in coordinates or offset < 0 or frames <= 0 or offset + frames > testset.frames_per_point:
        raise ValueError("Probe must use existing testset coordinates")
    point_index, seed = coordinates[point]
    start = point_index * testset.frames_per_point + offset
    models = []
    for link in (source_link, target_link):
        seed_all(testset.seed_base, device, link.runtime.cpu_threads)
        models.append(E2EModel(link, device, testset.seed_base))
    source, target = (model.components.adapter for model in models)
    override = verify_slot_override(source_link, source, target_link, target)
    batches = []
    for model in models:
        model.next_frame_id = start
        batches.append(model.generate(frames, *point, data_seed=seed, capture_noise=True))
    # Check every resource element that carries data for at least one UE.
    checks = verify_paired_frames(*batches, source.data_mask.any(dim=0))
    return {"status": "completed", "kind": "slot_pair_probe", "testset": testset.name,
            "device": device, "y_dtype": str(batches[0].observation.y.dtype),
            "noise_dtype": str(batches[0].noise.dtype), "channel": channel, "snr_db": snr_db,
            "point_seed": seed, "first_frame_id": start, "last_frame_id": start + frames - 1,
            "frames": frames, "exact_matches": checks, "pilot_support_equal": True,
            "pilot_values_differ": True, **override}
