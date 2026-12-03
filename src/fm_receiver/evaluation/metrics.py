from dataclasses import dataclass, field, fields
import math
from typing import ClassVar

import numpy as np


def noise_totals(noise):
    return (float(noise.abs().square().double().sum().item()),
            float(noise.real.square().double().sum().item()),
            float(noise.imag.square().double().sum().item()), noise.numel())


def wilson95(errors, total):
    z = 1.959963984540054
    p = errors / total
    scale = 1 + z*z/total
    centre = (p + z*z/(2*total)) / scale
    half = z * math.sqrt(p*(1-p)/total + z*z/(4*total*total)) / scale
    return {"bler_wilson95_lower": max(0., centre - half), "bler_wilson95_upper": min(1., centre + half)}


def cluster95(histogram):
    """Percentile bootstrap of complete frames, grouped by their TB error count."""
    frames = sum(histogram)
    users = len(histogram) - 1
    errors = np.arange(users + 1)
    # These multinomial draws give the same distribution as drawing N frame IDs
    # with replacement and summing the error counts for those frames.
    draws = np.random.default_rng(0).multinomial(frames, np.asarray(histogram) / frames, size=10000)
    lower, upper = np.percentile((draws @ errors) / (frames * users), [2.5, 97.5])
    return {"bler_cluster95_lower": float(lower), "bler_cluster95_upper": float(upper)}


def ue_labels(ue_table):
    return [{"ue": None, "port": None, "rnti": None},
            *({"ue": index, "port": ue["port"], "rnti": ue["n_rnti"]}
              for index, ue in enumerate(ue_table))]


class MapperCounts:
    def __init__(self, qm, users):
        self.qm = qm
        self.bits = 0
        self.errors = np.zeros((users, qm), dtype=np.int64)
        self.saturated = np.zeros_like(self.errors)
        self.bce = np.zeros((users, qm), dtype=np.float64)

    def update(self, truth, llr):
        import torch.nn.functional as F

        if llr is None or llr.shape != truth.shape or not llr.isfinite().all():
            raise ValueError("Expected finite Mapper LLRs in the layout's [B,U,E] order")
        lanes = llr.reshape(len(llr), llr.shape[1], -1, self.qm)
        target = truth.reshape_as(lanes)
        self.bits += len(llr) * lanes.shape[2]
        self.errors += ((lanes > 0) != target.bool()).sum((0, 2)).cpu().numpy()
        self.saturated += lanes.abs().ge(20.).sum((0, 2)).cpu().numpy()
        bce = F.binary_cross_entropy_with_logits(lanes, target.to(lanes.dtype), reduction="none")
        self.bce += bce.double().sum((0, 2)).cpu().numpy()

    def rows(self, ue_table):
        for ue in ue_labels(ue_table)[1:]:
            i = ue["ue"]
            for lane in range(self.qm):
                errors = int(self.errors[i, lane])
                yield ue | {"bit_lane": lane, "mapper_total_bits": self.bits, "mapper_bit_errors": errors,
                            "mapper_ber": errors / self.bits, "mapper_bce": float(self.bce[i, lane] / self.bits),
                            "llr_abs_ge_20_rate": float(self.saturated[i, lane] / self.bits)}


@dataclass
class ErrorCounts:
    bit_errors: int = 0
    total_bits: int = 0
    block_errors: int = 0
    total_blocks: int = 0
    crc_failures: int = 0
    noise_energy: float = 0.
    noise_real_energy: float = 0.
    noise_imag_energy: float = 0.
    noise_samples: int = 0
    frames: int = field(default=0, init=False)
    per_ue: list["ErrorCounts"] = field(default_factory=list, init=False)
    frame_block_error_histogram: list[int] = field(default_factory=list, init=False)
    _sample_fields: ClassVar = ("frames", "per_ue", "frame_block_error_histogram")

    def update(self, truth, result, noise=None, *, track_ues=True):
        if truth.shape != result.tb_hat.shape:
            raise ValueError("Transmitted and decoded TB shapes differ")
        if tuple(result.tb_crc.shape) != tuple(truth.shape[:-1]):
            raise ValueError("TB CRC shape does not match the block axes")
        if not bool(((truth == 0) | (truth == 1)).all()):
            raise ValueError("TB labels must be binary")
        if not bool(((result.tb_hat == 0) | (result.tb_hat == 1)).all()):
            raise ValueError("Decoded TB values must be binary")
        if self.frames and bool(self.per_ue) != (track_ues and truth.ndim == 3):
            raise ValueError("Cannot change UE tracking between updates")
        errors = (truth != result.tb_hat).sum(dim=-1)
        failed = (~result.tb_crc.bool())
        if track_ues and truth.ndim == 3:
            users = truth.shape[1]
            if not self.per_ue:
                self.per_ue = [ErrorCounts() for _ in range(users)]
                self.frame_block_error_histogram = [0] * (users + 1)
            if len(self.per_ue) != users:
                raise ValueError("Cannot change the number of UEs between updates")
            for ue, counter in enumerate(self.per_ue):
                counter._add_errors(errors[:, ue], failed[:, ue], truth.shape[-1])
            error_counts = errors.ne(0).sum(dim=1)
            for count, frequency in enumerate(error_counts.bincount(minlength=users + 1).tolist()):
                self.frame_block_error_histogram[count] += frequency
        self._add_errors(errors, failed, truth.shape[-1])
        if noise is not None:
            self.add_noise(*noise_totals(noise))

    def _add_errors(self, errors, failed, tb_size):
        self.frames += len(errors)
        self.bit_errors += int(errors.sum().item())
        self.total_bits += errors.numel() * tb_size
        self.block_errors += int(errors.count_nonzero().item())
        self.total_blocks += errors.numel()
        self.crc_failures += int(failed.sum().item())

    def reached(self, target):
        return all(counter.block_errors >= target for counter in (self.per_ue or (self,)))

    def add_noise(self, energy, real_energy, imag_energy, samples):
        self.noise_energy += energy
        self.noise_real_energy += real_energy
        self.noise_imag_energy += imag_energy
        self.noise_samples += samples

    def to_dict(self, *, include_frames=False):
        result = {item.name: getattr(self, item.name) for item in fields(self) if item.name not in self._sample_fields}
        if include_frames:
            result["frames"] = self.frames
        result.update(ber=self.bit_errors / self.total_bits if self.total_bits else None,
                      bler=self.block_errors / self.total_blocks if self.total_blocks else None,
                      measured_noise_variance=self.noise_energy / self.noise_samples
                      if self.noise_samples else None)
        return result

    def rows(self, ue_table):
        """Serialize the overall row followed by the UEs in layout order."""
        if not ue_table:
            yield self.to_dict() | wilson95(self.block_errors, self.total_blocks)
            return
        for labels, counter in zip(ue_labels(ue_table), [self, *self.per_ue], strict=True):
            row = labels | counter.to_dict(include_frames=True)
            if counter is self:
                histogram = self.frame_block_error_histogram
                row.update(frame_block_error_histogram=histogram, **cluster95(histogram))
            else:
                row.update(wilson95(counter.block_errors, counter.total_blocks))
            yield row

    def validate_noise(self, expected_no):
        if not self.noise_samples or expected_no <= 0:
            raise ValueError("Noise validation needs nonzero expected variance and samples")
        # Eight standard errors, with a 3% floor for floating point subtraction.
        tolerance = max(.03, 8 / math.sqrt(self.noise_samples))
        for energy, expected in ((self.noise_energy, expected_no),
                                 (self.noise_real_energy, expected_no / 2),
                                 (self.noise_imag_energy, expected_no / 2)):
            actual = energy / self.noise_samples
            if abs(actual / expected - 1) > tolerance:
                raise AssertionError(f"Measured AWGN power {actual} differs from expected {expected}")
        return True
