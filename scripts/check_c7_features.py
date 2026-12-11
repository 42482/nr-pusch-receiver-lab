#!/usr/bin/env python3
"""Check H0 masking and raw-LS normalization on the frozen paired observations."""

from dataclasses import replace
from pathlib import Path
import sys

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from fm_receiver.models.outer import OuterTransformer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import c7_common as c7, check_c6_features as shared  # noqa: E402
from scripts.check_c5_features import require_same_bytes  # noqa: E402


class CaptureRawLS(TorchDispatchMode):
    """Observe the complex LS numerator at the production normalization division."""

    def __init__(self, channels):
        self.channels = channels
        self.divisions = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        if func is torch.ops.aten.div.Tensor:
            numerator, denominator = args
            if (numerator.ndim == 4 and numerator.shape[1] == self.channels and numerator.is_complex()
                    and denominator.shape == (numerator.shape[0], 1, 1, 1)):
                self.divisions.append((numerator, denominator))
        return result


def snapshot(outer, observation):
    iq_count = 2 * observation.y.shape[2]
    ls_count = iq_count * outer.num_tx
    y, scale2 = outer._v2_y_and_scale2(observation.y[:, 0])
    with CaptureRawLS(ls_count // 2) as capture:
        features = outer.v2_features(observation)
    if len(capture.divisions) != 1:
        raise ValueError("Expected one raw-LS normalization division")
    (raw_ls, scale), = capture.divisions
    require_same_bytes(scale, scale2.sqrt(), "LS scale")
    ls = raw_ls / scale
    expected = torch.stack((ls.real, ls.imag), dim=2).flatten(1, 2)
    require_same_bytes(features[:, iq_count:iq_count + ls_count], expected, "normalized raw LS")
    return raw_ls, y, scale2, features[:, :iq_count], features[:, iq_count + ls_count:]


@torch.inference_mode()
def compare_features(source, target, components, config):
    if (config.input_features, config.zero_pilot_y, config.noise_feature) != ("raw-ls", True, True):
        raise ValueError("Raw-LS feature check requires masked pilot IQ and log-noise")
    paired = []
    for observation, component in zip((source, target), components, strict=True):
        outer = OuterTransformer(component.adapter, config).eval()
        raw_ls, y, scale2, normalized_y, side = snapshot(outer, observation)
        outer.config = replace(config, zero_pilot_y=False)
        unmasked_ls, unmasked_y, _, unmasked_iq, _ = snapshot(outer, observation)
        require_same_bytes(raw_ls, unmasked_ls, "raw LS before division by scale")
        pilot = outer.pilot_mask.any(0)
        require_same_bytes(y[..., ~pilot], unmasked_y[..., ~pilot], "data IQ across mask settings")
        if torch.count_nonzero(y[..., pilot]) or torch.count_nonzero(normalized_y[..., pilot]):
            raise ValueError("Masked pilot IQ must be zero")
        raw_pilots = unmasked_y[..., pilot]
        if (not torch.all(raw_pilots != 0)
                or not torch.all(unmasked_iq[..., pilot].square().sum(dim=1) > 0)):
            raise ValueError("Unmasked pilot IQ must be present on every pilot RE")
        paired.append((y, scale2, normalized_y, side))
    for left, right, field in zip(*paired, ("masked y", "scale2", "normalized y", "pilot masks and log-noise"),
                                  strict=True):
        require_same_bytes(left, right, field)
    return dict.fromkeys(c7.FEATURE_ASSERTIONS, True)


def check_features(binding_dirs):
    return shared.check_features(binding_dirs, study=c7, comparator=compare_features)


if __name__ == "__main__":
    shared.main(study=c7, comparator=compare_features, description=__doc__)
