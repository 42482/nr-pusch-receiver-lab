"""Construct receivers by kind and load compatible neural checkpoints."""

from collections.abc import Mapping
from pathlib import Path

from ..config.schema import require_b1_layout, require_legacy_layout, require_nrx_layout
from ..decoders.tb import bp20_contract
from ..models.gecct import GroupedECCT
from ..models.outer import OuterTransformer
from ..provenance import source_hashes
from ..sionna_adapter import CodingAdapter
from ..training.checkpoint import checkpoint_model_config, checkpoint_source_changes, read_checkpoint
from ..training.stages import STAGES
from .neural import NeuralReceiver, NeuralReceiverNetwork
from .nrx import NrxReplayReceiver


_NEURAL_STAGES = {"b1": "outer", "b2": "joint", "decoder": "decoder"}
_LAYOUT_SUPPORT = {
    kind: (f"{kind}/G-ECCT", "G-ECCT supports the 1T1R v1 layout only.") for kind in ("b2", "decoder")
}


def check_receiver_layout(kind, layout_version, *, num_tx=1, num_rx_ant=1):
    if kind == "b1":
        require_b1_layout(layout_version, num_tx, num_rx_ant)
    if kind == "nrx":
        require_nrx_layout(layout_version, num_tx, num_rx_ant)
    if kind in _LAYOUT_SUPPORT:
        require_legacy_layout(layout_version, *_LAYOUT_SUPPORT[kind])
    if kind in ("kbest", "ep") and layout_version != 2:
        raise ValueError(f"Receiver {kind} requires layout_version=2")


def load_networks(checkpoint_path, components, codec, device, *, hashes=None, sha256=None):
    adapter = components.adapter
    # sha256: the digest an evaluation recorded; the loaded bytes must still match it.
    if adapter.layout_version == 2:
        value, _ = read_checkpoint(checkpoint_path, device, adapter.layout_id,
                                   bp_contract=bp20_contract(), sha256=sha256)
    else:
        value, _ = read_checkpoint(checkpoint_path, device, adapter.layout_id, codec.layout_id, sha256=sha256)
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
    """Use frame_ids, y, llr and layout_id as NRX replay arguments, plus layout and no for v2."""
    adapter = components.adapter
    check_receiver_layout(kind, adapter.layout_version, num_tx=adapter.num_tx, num_rx_ant=adapter.num_rx_ant)
    if kind in ("b0", "nrx", "kbest", "ep"):
        if checkpoint is not None:
            raise ValueError(f"Receiver kind {kind!r} does not use a neural checkpoint")
        if kind == "b0":
            return components.receiver
        if kind in ("kbest", "ep"):
            from ..builders import build_ep_receiver, build_kbest_receiver
            builder = build_kbest_receiver if kind == "kbest" else build_ep_receiver
            return builder(components)
        if nrx_predictions is None:
            raise ValueError("NRX replay requires predictions")
        if isinstance(nrx_predictions, Mapping):
            return NrxReplayReceiver(components, **nrx_predictions)
        return NrxReplayReceiver(components, *nrx_predictions)
    if kind not in _NEURAL_STAGES:
        raise ValueError(f"Unknown receiver kind: {kind!r}")
    if checkpoint is None:
        raise ValueError(f"Receiver kind {kind!r} requires a checkpoint")
    if codec is None and adapter.layout_version == 1:
        codec = CodingAdapter(adapter.encoder, components.receiver.decoder)
    if device is None:
        device = adapter.encoder.device
    network, source = load_networks(checkpoint, components, codec, device, hashes=hashes, sha256=checkpoint_sha256)
    expected = STAGES[_NEURAL_STAGES[kind]].networks
    present = tuple(key for key in ("outer", "inner") if getattr(network, key) is not None)
    if present != expected:
        raise ValueError(f"Checkpoint weights do not match receiver kind {kind!r}: expected {', '.join(expected)}")
    return NeuralReceiver(network, source)
