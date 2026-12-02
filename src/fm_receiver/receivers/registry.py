"""Construct receivers by kind and load compatible neural checkpoints."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
import re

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
RECEIVER_REFERENCES = {"b0": None, "kbest": None, "ep": None, "b1": "checkpoint", "b2": "checkpoint",
                       "decoder": "checkpoint", "nrx": "predictions", "classical": None}


def _validate_classical(ce, det, stats, stats_sha256):
    if ce not in ("ls", "lmmse-robust", "lmmse-stats", "genie") or det not in ("lmmse", "kbest"):
        raise ValueError("Classical receivers require valid ce and det options")
    if ce == "lmmse-stats":
        if not isinstance(stats, (str, Path)) or not str(stats).strip():
            raise ValueError("lmmse-stats requires stats=<path>")
        if stats_sha256 is not None and (not isinstance(stats_sha256, str)
                                        or not re.fullmatch(r"[0-9a-f]{64}", stats_sha256)):
            raise ValueError("stats_sha256 must be a lowercase SHA256 digest")
    elif stats is not None or stats_sha256 is not None:
        raise ValueError("Only lmmse-stats uses a statistics file")


@dataclass(frozen=True)
class ReceiverSpec:
    name: str
    kind: str
    reference: str | None = None
    checkpoint_sha256: str | None = None
    ce: str | None = None
    det: str | None = None
    stats: str | Path | None = None
    stats_sha256: str | None = None

    def __post_init__(self):
        if self.kind == "classical":
            if self.reference is not None or self.checkpoint_sha256 is not None:
                raise ValueError("Classical receivers take ce, det and optional statistics options")
            _validate_classical(self.ce, self.det, self.stats, self.stats_sha256)
        elif any(option is not None for option in (self.ce, self.det, self.stats, self.stats_sha256)):
            raise ValueError("CE, detector and statistics options require kind=classical")

    @property
    def perfect_csi(self):
        return self.kind == "classical" and self.ce == "genie"


def parse_receiver(value):
    name, sep, description = value.partition("=")
    kind, separator, options = description.partition(":")
    if not sep or not name or not re.fullmatch(r"[\w.-]+", name) or kind not in RECEIVER_REFERENCES:
        raise ValueError(f"Expected receiver NAME=KIND[:key=value,...]: {value}")
    if kind == "classical":
        parsed = {}
        for item in options.split(","):
            key, equals, option = item.partition("=")
            if key not in ("ce", "det", "stats", "stats_sha256") or key in parsed or not equals or not option.strip():
                raise ValueError(f"Invalid classical receiver option: {item!r}")
            parsed[key] = option
        return ReceiverSpec(name, kind, **parsed)
    key = RECEIVER_REFERENCES[kind]
    option, equals, reference = options.partition("=")
    if key is None:
        if separator:
            raise ValueError(f"Receiver {kind} takes no options")
        return ReceiverSpec(name, kind)
    if not separator or option != key or not equals or not reference.strip() or "," in reference:
        raise ValueError(f"Receiver {kind} requires exactly one {key}=value option")
    return ReceiverSpec(name, kind, reference)


def check_receiver_layout(kind, layout_version, *, num_tx=1, num_rx_ant=1):
    if kind == "b1":
        require_b1_layout(layout_version, num_tx, num_rx_ant)
    if kind == "nrx":
        require_nrx_layout(layout_version, num_tx, num_rx_ant)
    if kind in _LAYOUT_SUPPORT:
        require_legacy_layout(layout_version, *_LAYOUT_SUPPORT[kind])
    if kind in ("kbest", "ep", "classical") and layout_version != 2:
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
                   nrx_predictions=None, hashes=None, checkpoint_sha256=None,
                   ce=None, det=None, stats=None, stats_sha256=None):
    """Use frame_ids, y, llr and layout_id as NRX replay arguments, plus layout and no for v2."""
    adapter = components.adapter
    check_receiver_layout(kind, adapter.layout_version, num_tx=adapter.num_tx, num_rx_ant=adapter.num_rx_ant)
    if kind == "classical":
        from ..builders import build_classical_receiver
        if checkpoint is not None or checkpoint_sha256 is not None:
            raise ValueError("Classical receivers do not use neural checkpoints")
        _validate_classical(ce, det, stats, stats_sha256)
        return build_classical_receiver(components, ce, det, stats=stats, stats_sha256=stats_sha256)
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
