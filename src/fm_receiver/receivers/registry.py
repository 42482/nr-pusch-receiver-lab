"""Construct receivers by kind and load compatible neural checkpoints."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
import re

from ..config.schema import (B1_TURBO_ROUNDS, MdModelConfig, require_b1_layout, require_legacy_layout,
                             require_md_layout, require_nrx_layout)
from ..config import load_experiment
from ..decoders.tb import bp20_contract
from ..models.gecct import GroupedECCT
from ..models.md import MdReceiver
from ..models.outer import OuterTransformer, feedback_contract
from ..provenance import source_hashes
from ..sionna_adapter import CodingAdapter, verify_slot_override
from ..training.checkpoint import checkpoint_model_config, checkpoint_source_changes, read_checkpoint
from ..training.stages import STAGES
from .neural import NeuralReceiver, NeuralReceiverNetwork
from .detection import resolve_k
from .nrx import NrxReplayReceiver
from ..turbo.receiver import ITERATIONS, VARIANTS


_NEURAL_STAGES = {"b1": "outer", "b1-turbo": "outer", "b2": "joint", "decoder": "decoder"}
_LAYOUT_SUPPORT = {
    kind: (f"{kind}/G-ECCT", "G-ECCT supports the 1T1R v1 layout only.") for kind in ("b2", "decoder")
}
RECEIVER_REFERENCES = {"b0": None, "kbest": None, "ep": None, "b1": "checkpoint", "b2": "checkpoint",
                       "decoder": "checkpoint", "nrx": "predictions", "classical": None, "md": "checkpoint",
                       "turbo": None, "t0-2d": None, "oracle-data": None, "b1-turbo": "checkpoint"}
ROUND_DIAGNOSTIC_KINDS = ("turbo", "t0-2d", "oracle-data", "b1-turbo")


def _validate_turbo(variant, iterations):
    if variant not in VARIANTS or type(iterations) is not int or iterations != ITERATIONS:
        raise ValueError(f"Turbo receivers require variant={'/'.join(VARIANTS)} and iterations={ITERATIONS}")


def _validate_classical(ce, det, stats, stats_sha256):
    if (ce not in ("ls", "lmmse-robust", "lmmse-stats", "genie")
            or det not in ("lmmse", "kbest", "exhaustive-maxlog")):
        raise ValueError("Classical receivers require valid ce and det options")
    if ce == "lmmse-stats":
        if not isinstance(stats, (str, Path)) or not str(stats).strip():
            raise ValueError("lmmse-stats requires stats=<path>")
        if stats_sha256 is not None and (not isinstance(stats_sha256, str)
                                        or not re.fullmatch(r"[0-9a-f]{64}", stats_sha256)):
            raise ValueError("stats_sha256 must be a lowercase SHA256 digest")
    elif stats is not None or stats_sha256 is not None:
        raise ValueError("Only lmmse-stats uses a statistics file")


def _validate_md(variant, det, checkpoint, checkpoint_sha256):
    config = MdModelConfig(variant).validate()
    if det not in ("lmmse", "kbest"):
        raise ValueError("MD receivers require det=lmmse or det=kbest")
    if variant == "pdp-init":
        if checkpoint is not None or checkpoint_sha256 is not None:
            raise ValueError("MD-PDP-init uses a frozen initialization without a checkpoint")
    elif not isinstance(checkpoint, (str, Path)) or not str(checkpoint).strip():
        raise ValueError(f"MD-{variant.upper()} requires checkpoint=<path>")
    if checkpoint_sha256 is not None and (not isinstance(checkpoint_sha256, str)
                                          or not re.fullmatch(r"[0-9a-f]{64}", checkpoint_sha256)):
        raise ValueError("checkpoint_sha256 must be a lowercase SHA256 digest")
    return config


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
    variant: str | None = None
    iterations: int | None = None
    k: int | None = None
    l: int | None = None  # noqa: E741
    beta: float | None = None
    microbatch: int | None = None
    re_chunk: int | None = None
    candidate_chunk: int | None = None
    pilot_override: bool = False
    pilot_source: str | Path | None = None

    def __post_init__(self):
        if type(self.pilot_override) is not bool:
            raise ValueError("pilot_override must be true or false")
        if self.pilot_override:
            if (self.kind not in ("b1", "b1-turbo") or not self.reference or not self.pilot_source
                    or (self.checkpoint_sha256 is None and not str(self.reference).startswith("@"))):
                raise ValueError("pilot_override requires B1, pilot_source and a checkpoint with a verified SHA256")
        elif self.pilot_source is not None:
            raise ValueError("pilot_source requires pilot_override=true")
        if self.kind in ("b1", "b1-turbo") and self.checkpoint_sha256 is not None and (
                not isinstance(self.checkpoint_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", self.checkpoint_sha256)):
            raise ValueError("checkpoint_sha256 must be a lowercase SHA256 digest")
        for name in ("k", "l", "microbatch", "re_chunk", "candidate_chunk"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"Detector option {name} must be a positive integer")
        if self.k is not None and self.kind != "kbest" and self.det != "kbest":
            raise ValueError("k requires a K-best detector")
        if (self.l is not None or self.beta is not None) and self.kind != "ep":
            raise ValueError("l and beta require an EP detector")
        if self.beta is not None and (type(self.beta) not in (int, float) or not 0 <= self.beta <= 1):
            raise ValueError("EP beta must be in [0, 1]")
        if self.candidate_chunk is not None and self.det != "exhaustive-maxlog":
            raise ValueError("candidate_chunk requires exhaustive-maxlog")
        if (self.microbatch is not None or self.re_chunk is not None) and self.kind not in ("classical", "kbest", "ep"):
            raise ValueError("Detector chunk options require a classical detector")
        if self.kind not in ("turbo", "b1-turbo") and self.iterations is not None:
            raise ValueError("Iterations require kind=turbo")
        if self.kind == "classical":
            if self.reference is not None or self.checkpoint_sha256 is not None or self.variant is not None:
                raise ValueError("Classical receivers take ce, det and optional statistics options")
            _validate_classical(self.ce, self.det, self.stats, self.stats_sha256)
        elif self.kind == "md":
            if any(option is not None for option in (self.ce, self.stats, self.stats_sha256)):
                raise ValueError("MD receivers take variant, det and optional checkpoint options")
            _validate_md(self.variant, self.det, self.reference, self.checkpoint_sha256)
        elif self.kind == "turbo":
            if any(option is not None for option in (self.reference, self.checkpoint_sha256, self.ce, self.det,
                                                      self.stats, self.stats_sha256)):
                raise ValueError("Turbo receivers take variant and iterations")
            _validate_turbo(self.variant, self.iterations)
        elif self.kind == "b1-turbo":
            if (not self.reference or self.iterations not in (None, B1_TURBO_ROUNDS)
                    or any(option is not None for option in (self.ce, self.det, self.stats,
                                                              self.stats_sha256, self.variant))):
                raise ValueError("B1-turbo requires a checkpoint and three rounds")
            object.__setattr__(self, "iterations", B1_TURBO_ROUNDS)
        elif self.kind in ("t0-2d", "oracle-data") and (self.reference is not None or self.checkpoint_sha256 is not None):
            raise ValueError(f"Receiver {self.kind} uses no checkpoint")
        elif any(option is not None for option in (self.ce, self.det, self.stats, self.stats_sha256, self.variant)):
            raise ValueError("CE, detector, statistics and variant options require classical, MD or turbo receivers")

    @property
    def perfect_csi(self):
        return (self.kind == "classical" and self.ce == "genie") or (
            self.kind == "turbo" and self.variant == "genie-t1")

    @property
    def logical_names(self):
        if self.iterations is None:
            return (self.name,)
        return tuple(f"{self.name}@{step}" for step in range(1, self.iterations + 1))

    def detector_options(self, qm, users):
        options = {key: getattr(self, key) for key in ("microbatch", "re_chunk") if getattr(self, key) is not None}
        if self.kind == "kbest" or self.det == "kbest":
            options["k"] = resolve_k(qm, users, self.k)
        if self.kind == "ep":
            options.update(l=10 if self.l is None else self.l, beta=0.9 if self.beta is None else self.beta)
        if self.det == "exhaustive-maxlog":
            options.setdefault("re_chunk", 16)
            options["candidate_chunk"] = 128 if self.candidate_chunk is None else self.candidate_chunk
        return options


def parse_receiver(value):
    name, sep, description = value.partition("=")
    kind, separator, options = description.partition(":")
    if not sep or not name or not re.fullmatch(r"[\w.-]+", name) or kind not in RECEIVER_REFERENCES:
        raise ValueError(f"Expected receiver NAME=KIND[:key=value,...]: {value}")
    if kind in ("b1", "b1-turbo", "classical", "md", "turbo", "kbest", "ep"):
        chunks = ("microbatch", "re_chunk")
        neural = ("checkpoint", "checkpoint_sha256", "pilot_override", "pilot_source")
        allowed = {"b1": neural, "b1-turbo": neural,
                   "classical": ("ce", "det", "stats", "stats_sha256", "k", "candidate_chunk", *chunks),
                   "md": ("variant", "det", "checkpoint", "checkpoint_sha256", "k"),
                   "turbo": ("variant", "iterations"), "kbest": ("k", *chunks), "ep": ("l", "beta", *chunks)}[kind]
        parsed = {}
        for item in options.split(",") if separator else ():
            key, equals, option = item.partition("=")
            if key not in allowed or key in parsed or not equals or not option.strip():
                raise ValueError(f"Invalid {kind} receiver option: {item!r}")
            parsed[key] = option
        if "checkpoint" in parsed:
            parsed["reference"] = parsed.pop("checkpoint")
        if kind in ("b1", "b1-turbo") and "reference" not in parsed:
            raise ValueError(f"Receiver {kind} requires checkpoint=value")
        if "pilot_override" in parsed:
            if parsed["pilot_override"] not in ("true", "false"):
                raise ValueError("pilot_override must be true or false")
            parsed["pilot_override"] = parsed["pilot_override"] == "true"
        if "iterations" in parsed:
            if parsed["iterations"] != str(ITERATIONS):
                raise ValueError("Turbo receivers require iterations=4")
            parsed["iterations"] = ITERATIONS
        for key in ("k", "l", "microbatch", "re_chunk", "candidate_chunk", "beta"):
            if key in parsed:
                parsed[key] = float(parsed[key]) if key == "beta" else int(parsed[key])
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


def check_receiver_layout(kind, layout_version, *, num_tx=1, num_rx_ant=1, mcs_index=9):
    if kind in ("b1", "b1-turbo"):
        require_b1_layout(layout_version, num_tx, num_rx_ant)
    if kind == "nrx":
        require_nrx_layout(layout_version, num_tx, num_rx_ant)
    if kind == "md":
        require_md_layout(layout_version, num_tx, num_rx_ant)
    if kind in _LAYOUT_SUPPORT:
        require_legacy_layout(layout_version, *_LAYOUT_SUPPORT[kind])
    if kind in ("kbest", "ep", "classical", *ROUND_DIAGNOSTIC_KINDS) and layout_version != 2:
        raise ValueError(f"Receiver {kind} requires layout_version=2")
    if kind in ROUND_DIAGNOSTIC_KINDS and mcs_index != 9:
        raise ValueError(f"Receiver {kind} requires MCS 9")


def load_networks(checkpoint_path, components, codec, device, *, hashes=None, sha256=None):
    adapter = components.adapter
    # sha256: the digest an evaluation recorded; the loaded bytes must still match it.
    if adapter.layout_version == 2:
        value, _ = read_checkpoint(checkpoint_path, device, adapter.layout_id,
                                   bp_contract=bp20_contract(), sha256=sha256)
    else:
        value, _ = read_checkpoint(checkpoint_path, device, adapter.layout_id, codec.layout_id, sha256=sha256)
    return _network_from_checkpoint(value, components, codec, device, hashes)


def _network_from_checkpoint(value, components, codec, device, hashes):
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
    source = checkpoint_source_changes(value, hashes)
    if network.feedback_rounds:
        source["feedback_contract"] = feedback_contract(config.outer)
    return network, source


def build_pilot_override_receiver(spec, checkpoint, checkpoint_sha256, target_link, components, device, hashes):
    """Load verified source weights for paired evaluation on a different v2 slot."""
    from ..builders import build_pusch

    adapter = components.adapter
    check_receiver_layout(spec.kind, adapter.layout_version, num_tx=adapter.num_tx,
                          num_rx_ant=adapter.num_rx_ant, mcs_index=adapter.pusch_config.tb.mcs_index)
    if (not spec.pilot_override or adapter.layout_version != 2 or not checkpoint_sha256
            or spec.checkpoint_sha256 not in (None, checkpoint_sha256)):
        raise ValueError("pilot_override requires B1 v2 evaluation and a verified checkpoint SHA256")
    experiment, _ = load_experiment(spec.pilot_source)
    if experiment.receiver.kind != spec.kind or experiment.link.system.layout_version != 2:
        raise ValueError("pilot_source must be the original v2 training experiment for the requested receiver kind")
    source_adapter = build_pusch(experiment.link, device).adapter
    state, digest = read_checkpoint(checkpoint, device, source_adapter.layout_id,
                                    bp_contract=bp20_contract(), sha256=checkpoint_sha256)
    config = checkpoint_model_config(state)
    expected_rounds = B1_TURBO_ROUNDS if spec.kind == "b1-turbo" else 0
    if config.outer != experiment.model.outer or config.outer.feedback_rounds != expected_rounds:
        raise ValueError("Checkpoint model configuration differs from the original B1 experiment")
    override = verify_slot_override(experiment.link, source_adapter, target_link, components.adapter)
    network, provenance = _network_from_checkpoint(state, components, None, device, hashes)
    return NeuralReceiver(network, provenance | {"pilot_override": override | {"source_checkpoint_sha256": digest}})


def build_receiver(kind, components, codec=None, *, checkpoint=None, device=None,
                   nrx_predictions=None, hashes=None, checkpoint_sha256=None,
                   ce=None, det=None, stats=None, stats_sha256=None, variant=None, iterations=None,
                   k=None, l=None, beta=None, microbatch=None, re_chunk=None, candidate_chunk=None):  # noqa: E741
    """Use frame_ids, y, llr and layout_id as NRX replay arguments, plus layout and no for v2."""
    adapter = components.adapter
    check_receiver_layout(kind, adapter.layout_version, num_tx=adapter.num_tx, num_rx_ant=adapter.num_rx_ant,
                          mcs_index=adapter.pusch_config.tb.mcs_index)
    if kind in ("turbo", "t0-2d", "oracle-data"):
        ReceiverSpec(kind, kind, reference=checkpoint, checkpoint_sha256=checkpoint_sha256,
                     ce=ce, det=det, stats=stats, stats_sha256=stats_sha256, variant=variant, iterations=iterations)
        if kind == "turbo":
            from ..turbo.receiver import TurboReceiver
            return TurboReceiver(components, variant, iterations)
        if kind == "t0-2d":
            from ..turbo.receiver import PilotOnly2DReceiver
            return PilotOnly2DReceiver(components)
        from ..turbo.oracle import OracleDataReceiver
        return OracleDataReceiver(components)
    if kind == "classical":
        from ..builders import build_classical_receiver
        if checkpoint is not None or checkpoint_sha256 is not None:
            raise ValueError("Classical receivers do not use neural checkpoints")
        _validate_classical(ce, det, stats, stats_sha256)
        return build_classical_receiver(components, ce, det, stats=stats, stats_sha256=stats_sha256,
                                        k=k, microbatch=microbatch, re_chunk=re_chunk, candidate_chunk=candidate_chunk)
    if kind == "md":
        config = _validate_md(variant, det, checkpoint, checkpoint_sha256)
        source = None
        md = MdReceiver(components, config, det=det, k=k)
        if checkpoint is not None:
            state, digest = read_checkpoint(checkpoint, device or adapter.encoder.device, adapter.layout_id,
                                            bp_contract=bp20_contract(), model_kind="md", sha256=checkpoint_sha256)
            if checkpoint_model_config(state).md != config:
                raise ValueError("Checkpoint MD variant differs from the requested variant")
            md.load_state_dict(state["md"])
            if hashes is None:
                hashes = source_hashes(Path(__file__).resolve().parents[3])
            source = checkpoint_source_changes(state, hashes) | {"sha256": digest}
        network = NeuralReceiverNetwork(components, front="md", md=md).eval().requires_grad_(False)
        return NeuralReceiver(network, source)
    if kind in ("b0", "nrx", "kbest", "ep"):
        if checkpoint is not None:
            raise ValueError(f"Receiver kind {kind!r} does not use a neural checkpoint")
        if kind == "b0":
            return components.receiver
        if kind in ("kbest", "ep"):
            from ..builders import build_ep_receiver, build_kbest_receiver
            chunks = dict(microbatch=microbatch, re_chunk=re_chunk)
            if kind == "kbest":
                return build_kbest_receiver(components, k=k, **chunks)
            return build_ep_receiver(components, l=10 if l is None else l, beta=0.9 if beta is None else beta, **chunks)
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
    if bool(network.feedback_rounds) != (kind == "b1-turbo"):
        raise ValueError(f"Checkpoint feedback configuration differs from receiver kind {kind!r}")
    return NeuralReceiver(network, source)
