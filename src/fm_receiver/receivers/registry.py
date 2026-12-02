"""Construct receivers by kind and load compatible neural checkpoints."""

from collections.abc import Mapping
from pathlib import Path

from ..config.schema import require_legacy_layout
from ..models.gecct import GroupedECCT
from ..models.outer import OuterTransformer
from ..provenance import source_hashes
from ..sionna_adapter import CodingAdapter
from ..training.checkpoint import checkpoint_model_config, checkpoint_source_changes, read_checkpoint
from ..training.stages import STAGES
from .neural import NeuralReceiver, NeuralReceiverNetwork
from .nrx import NrxReplayReceiver


_NEURAL_STAGES = {"b1": "outer", "b2": "joint", "decoder": "decoder"}


def load_networks(checkpoint_path, components, codec, device, *, hashes=None, sha256=None):
    require_legacy_layout(components.adapter.layout_version, "Neural checkpoints",
                          "Multi-user B1 support is planned for M4. G-ECCT supports 1T1R v1 only.")
    # sha256: the digest an evaluation recorded; the loaded bytes must still match it.
    value, _ = read_checkpoint(checkpoint_path, device, components.adapter.layout_id, codec.layout_id, sha256=sha256)
    config = checkpoint_model_config(value)
    outer, inner = None, None
    if config.outer is not None:
        outer = OuterTransformer(components.adapter, config.outer).to(device)
        outer.load_state_dict(value["outer"])
        outer.eval()
    if config.inner is not None:
        inner = GroupedECCT(codec, config.inner).to(device)
        inner.load_state_dict(value["inner"])
        inner.eval()
    front = "outer" if outer is not None else "soft_detection"
    network = NeuralReceiverNetwork(components, outer, codec, inner, front=front).eval()
    if hashes is None:
        hashes = source_hashes(Path(__file__).resolve().parents[3])
    return network, checkpoint_source_changes(value, hashes)


def build_receiver(kind, components, codec=None, *, checkpoint=None, device=None,
                   nrx_predictions=None, hashes=None, checkpoint_sha256=None):
    """Use frame_ids, y, llr and layout_id as NRX replay arguments."""
    if kind in ("b0", "nrx"):
        if checkpoint is not None:
            raise ValueError(f"Receiver kind {kind!r} does not use a neural checkpoint")
        if kind == "b0":
            return components.receiver
        require_legacy_layout(components.adapter.layout_version, "NRX", "Multi-user NRX support is planned for M5.")
        if nrx_predictions is None:
            raise ValueError("NRX replay requires predictions")
        if isinstance(nrx_predictions, Mapping):
            return NrxReplayReceiver(components, **nrx_predictions)
        return NrxReplayReceiver(components, *nrx_predictions)
    if kind not in _NEURAL_STAGES:
        raise ValueError(f"Unknown receiver kind: {kind!r}")
    if kind == "b1":
        require_legacy_layout(components.adapter.layout_version, "B1", "Multi-user B1 support is planned for M4.")
    else:
        require_legacy_layout(components.adapter.layout_version, f"{kind}/G-ECCT",
                              "G-ECCT supports the 1T1R v1 layout only.")
    if checkpoint is None:
        raise ValueError(f"Receiver kind {kind!r} requires a checkpoint")
    if codec is None:
        codec = CodingAdapter(components.adapter.encoder, components.receiver.decoder)
    if device is None:
        device = components.adapter.encoder.device
    network, source = load_networks(checkpoint, components, codec, device, hashes=hashes, sha256=checkpoint_sha256)
    expected = STAGES[_NEURAL_STAGES[kind]].networks
    present = tuple(key for key in ("outer", "inner") if getattr(network, key) is not None)
    if present != expected:
        raise ValueError(f"Checkpoint weights do not match receiver kind {kind!r}: expected {', '.join(expected)}")
    return NeuralReceiver(network, source)
