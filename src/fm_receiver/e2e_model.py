"""Transmit/channel orchestration; receivers can reuse the same observations."""

import torch
from .builders import build_pusch
from .channels import SoftwareChannel, mu_frame_seeds
from .config import LinkConfig
from .data.schema import ObservationBatch, SimulatedBatch, TxLabels


class E2EModel:
    def __init__(self, config: LinkConfig, device: str, seed: int):
        self.config, self.device = config, device
        self.seed = seed
        self.components = build_pusch(config, device)
        self.channel = SoftwareChannel(device, self.components.adapter.resource_grid, config.tdl)
        # Payload generation is independent of channel randomness and device.
        self.payload_rng = torch.Generator(device="cpu").manual_seed(seed)
        self.next_frame_id = 0

    @property
    def receiver(self):
        return self.components.receiver

    def generate(self, batch_size: int, scenario: str, snr_db: float | None = None, *,
                 data_seed=None, capture_noise=False):
        """Generate frames. With capture_noise, return the v2 noise samples before addition."""
        adapter = self.components.adapter
        frame_seeds = None
        if adapter.layout_version == 2:
            if batch_size <= 0:
                raise ValueError("A multi-user generation batch must contain at least one frame")
            frame_seeds = mu_frame_seeds(self.seed if data_seed is None else data_seed,
                                        self.next_frame_id, batch_size)
            frames = [torch.randint(0, 2, (adapter.num_tx, adapter.encoder.k),
                                    generator=self.payload_rng.manual_seed(seed % 2**64), dtype=torch.int64)
                      for seed in frame_seeds]
            bits = torch.stack(frames).to(device=self.device, dtype=torch.float32)
        else:
            bits = torch.randint(0, 2, (batch_size, 1, adapter.encoder.k),
                                 generator=self.payload_rng, dtype=torch.int64).to(
                                     device=self.device, dtype=torch.float32)
        x, mapper_bits = adapter.transmit(bits)
        y, no, noise = self.channel(x, scenario, snr_db,
                                     self.config.link_check.receiver_noise_floor, frame_seeds=frame_seeds,
                                     capture_noise=capture_noise)
        frame_ids = torch.arange(self.next_frame_id, self.next_frame_id + batch_size)
        self.next_frame_id += batch_size
        observation = ObservationBatch(frame_ids, y, no, adapter.layout_id)
        return SimulatedBatch(observation, TxLabels(bits, mapper_bits), x, noise, self.channel.last_h,
                              self.channel.last_speed_mps)
