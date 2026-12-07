import torch
from ..data.schema import ObservationBatch, ReceiverResult


def require_finite(name, tensor, *, error=FloatingPointError):
    if not bool(torch.isfinite(tensor).all()):
        raise error(f"Non-finite values in {name}")


def validate_output(bits, crc, llr, batch, users, tb_size, coded_bits):
    if bits.shape != (batch, users, tb_size) or crc.shape != (batch, users) or llr.shape != (batch, users, coded_bits):
        raise ValueError("Receiver TB, CRC or Mapper LLR axes differ from the configured PUSCH layout")


class BaselineReceiver:
    """Official PUSCHReceiver with observable, explicitly injected components."""

    def __init__(self, receiver, channel_estimator, decoder, layout_id, *, rx_grid_shape=None, bit_shape=None):
        self.receiver = receiver
        self.channel_estimator = channel_estimator
        self.decoder = decoder
        self.layout_id = layout_id
        self.rx_grid_shape = rx_grid_shape
        self.bit_shape = bit_shape

    def __call__(self, observation: ObservationBatch) -> ReceiverResult:
        return self._infer(observation)

    def _infer(self, observation, csi=None):
        if observation.layout_id != self.layout_id:
            raise ValueError("Observation and receiver resource layouts differ")
        no = observation.no
        if self.rx_grid_shape is not None:
            if observation.y.shape[1:] != self.rx_grid_shape:
                raise ValueError(f"Expected Y with shape [B,{','.join(map(str, self.rx_grid_shape))}]")
            batch_size = len(observation.y)
            if observation.no.shape not in ((), (batch_size,), (batch_size, 1), (batch_size, 1, 1)):
                raise ValueError("Expected scalar or per-frame receiver noise variance")
            if no.ndim:
                no = no.reshape(batch_size, 1, 1)
        require_finite("Y", observation.y)
        require_finite("noise variance", observation.no)
        if not bool((observation.no > 0).all()):
            raise ValueError("Receiver noise variance must be positive")
        intermediate = {}

        def capture_estimate(module, args, output):
            intermediate["h_hat"], intermediate["err_var"] = output

        def capture_decoder_input(module, args):
            intermediate["llr"] = args[0]

        if csi is None:
            handles = [self.channel_estimator.register_forward_hook(capture_estimate)]
            inputs = (observation.y, no)
        else:
            handles = []
            intermediate.update(h_hat=csi, err_var=csi.real.new_zeros(1))
            inputs = (observation.y, no, csi)
        handles.append(self.decoder.register_forward_pre_hook(capture_decoder_input))
        try:
            bits, crc = self.receiver(*inputs)
        finally:
            for handle in handles:
                handle.remove()
        if self.bit_shape is not None:
            validate_output(bits, crc, intermediate["llr"], len(observation.y), *self.bit_shape)
        for name, value in intermediate.items():
            require_finite(name, value)
        require_finite("decoded bits", bits)
        return ReceiverResult(bits, crc, **intermediate)


class GenieReceiver(BaselineReceiver):
    def __init__(self, receiver, decoder, layout_id, *, rx_grid_shape, num_tx, bit_shape=None):
        super().__init__(receiver, "perfect", decoder, layout_id, rx_grid_shape=rx_grid_shape, bit_shape=bit_shape)
        rx, antennas, symbols, carriers = rx_grid_shape
        self.csi_grid_shape = (rx, antennas, num_tx, 1, symbols, carriers)

    def __call__(self, observation):
        raise ValueError("Genie requires infer_genie(observation, csi)")

    def infer_genie(self, observation: ObservationBatch, csi: torch.Tensor) -> ReceiverResult:
        shape = (len(observation.y), *self.csi_grid_shape)
        if csi.shape != shape or csi.dtype != torch.complex64 or csi.device != observation.y.device:
            raise ValueError(f"Expected complex64 CSI with shape {shape} on the observation device")
        require_finite("perfect CSI", csi)
        return self._infer(observation, csi)
