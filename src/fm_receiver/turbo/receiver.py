"""Classical outer iterations with cold-start BP20 and explicit genie CSI."""

from dataclasses import dataclass, field

import torch
from sionna.phy.ofdm import LinearDetector

from ..builders import build_classical_receiver
from ..data.schema import ReceiverResult
from ..receivers.baseline import require_finite
from .da_ce import DataAidedChannelEstimator
from .detect import MapperPICDetector
from .soft_bp import SoftBPDecoder
from .symbols import mapper_llr_to_symbols

PILOT_2D_VARIANTS = ("t2-2d", "t3-2d")
DATA_AIDED_VARIANTS = ("t2", "t3", *PILOT_2D_VARIANTS)
VARIANTS = ("t1", "t2", "t3", "genie-t1", *PILOT_2D_VARIANTS)
ITERATIONS = 4


@dataclass
class SoftReceiverResult(ReceiverResult):
    app: torch.Tensor | None = None
    extrinsic: torch.Tensor | None = None
    diagnostics: dict = field(default_factory=dict)


class SoftLMMSEReceiver:
    def __init__(self, components):
        self.adapter = adapter = components.adapter
        self.bp = SoftBPDecoder(adapter)
        tx = adapter.transmitter
        self.linear = LinearDetector("lmmse", "bit", "maxlog", adapter.resource_grid, components.stream_management,
                                     "qam", 2, precision=tx.precision, device=tx.device)

    def _noise(self, observation):
        if observation.layout_id != self.adapter.layout_id:
            raise ValueError("Observation and receiver resource layouts differ")
        no, batch = observation.no, len(observation.y)
        if no.shape not in ((), (batch,), (batch, 1), (batch, 1, 1)):
            raise ValueError("Expected scalar or per-frame receiver noise variance")
        return no.reshape(batch, 1, 1) if no.ndim else no

    def _decode(self, llr, h, error, ce_diagnostics=None, *, hard_result=None):
        require_finite("detector LLR", llr)
        tb, crc, app, extrinsic, saturation = self.bp.decode_soft(llr, hard_result=hard_result)
        return SoftReceiverResult(tb, crc, llr, h, error, app, extrinsic, saturation | (ce_diagnostics or {}))

    def _decode_linear(self, y, no, h, error, diagnostics, *, neutral_prior=False):
        llr = self.linear(y, h, error, no).squeeze(2)
        if neutral_prior:
            # The zero channel mean of the prior gives no information about the bits.
            llr = llr.masked_fill(diagnostics["fallback_used"][..., None], 0)
        return self._decode(llr, h, error, diagnostics)


class PilotOnly2DReceiver(SoftLMMSEReceiver):
    def __init__(self, components):
        super().__init__(components)
        self.estimator = DataAidedChannelEstimator(self.adapter)

    @torch.inference_mode()
    def __call__(self, observation):
        no = self._noise(observation)
        h, error, diagnostics = self.estimator(observation, pilot_only=True)
        return self._decode_linear(observation.y, no, h, error, diagnostics, neutral_prior=True)


class TurboReceiver(SoftLMMSEReceiver):
    def __init__(self, components, variant, iterations=ITERATIONS):
        if variant not in VARIANTS or type(iterations) is not int or iterations != ITERATIONS:
            raise ValueError("Turbo requires a supported variant and iterations=4")
        super().__init__(components)
        self.variant, self.iterations = variant, iterations
        if variant in PILOT_2D_VARIANTS:
            self.first = PilotOnly2DReceiver(components)
            self.estimator = self.first.estimator
        else:
            ce = "genie" if variant == "genie-t1" else "lmmse-robust"
            self.first = build_classical_receiver(components, ce, "lmmse")
            self.estimator = DataAidedChannelEstimator(self.adapter) if variant in DATA_AIDED_VARIANTS else None
        self.pic = MapperPICDetector(components) if variant in ("t1", "t3", "genie-t1", "t3-2d") else None

    @torch.inference_mode()
    def __call__(self, observation):
        if self.variant == "genie-t1":
            raise ValueError("Genie requires infer_genie(observation, csi)")
        return self._iterate(observation, self.first(observation))

    @torch.inference_mode()
    def infer_genie(self, observation, csi):
        if self.variant != "genie-t1":
            raise ValueError("Only genie-t1 accepts perfect CSI")
        return self._iterate(observation, self.first.infer_genie(observation, csi))

    def _iterate(self, observation, first):
        y, no = observation.y, self._noise(observation)
        if not isinstance(first, SoftReceiverResult):
            first = self._decode(first.llr, first.h_hat, first.err_var, hard_result=(first.tb_hat, first.tb_crc))
        rounds = [first]
        for _ in range(1, self.iterations):
            previous = rounds[-1]
            h, error, diagnostics = previous.h_hat, previous.err_var, {}
            if self.estimator is not None:
                x, v = mapper_llr_to_symbols(previous.app, self.adapter)
                h, error, diagnostics = self.estimator(observation, x, v, h, error)
            if self.pic is None:
                result = self._decode_linear(y, no, h, error, diagnostics)
            else:
                llr = self.pic(y, h, previous.extrinsic.unsqueeze(2), error, no)
                result = self._decode(llr, h, error, diagnostics)
            rounds.append(result)
        return tuple(rounds)
