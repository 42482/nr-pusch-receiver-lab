"""Memory-bounded soft detectors for the common OFDM receiver chain."""

import torch
from torch import nn
from sionna.phy.mapping import Constellation
from sionna.phy.ofdm import OFDMDetector


def resolve_k(qm, users, k=None):
    maximum = 2 ** (qm * users)
    if k is None and qm == 2:
        return maximum
    if type(k) is not int or not 1 <= k <= maximum:
        raise ValueError(f"K-best requires explicit k in [1, {maximum}] for this link")
    return k


class DetectorMicrobatch(nn.Module):
    def __init__(self, detector, size):
        super().__init__()
        self.detector = detector
        self.size = size

    def forward(self, y, h, err, no):
        err = torch.as_tensor(err, device=y.device).broadcast_to(h.shape)
        no = torch.as_tensor(no, device=y.device)
        no = no.reshape(no.shape + (1,) * (3 - no.ndim)).broadcast_to(y.shape[:3])
        return torch.cat([self.detector(*part) for part in zip(*(value.split(self.size)
                                                               for value in (y, h, err, no)), strict=True)])


class DetectorReChunks(nn.Module):
    def __init__(self, detector, size):
        super().__init__()
        self.detector = detector
        self.size = size

    def forward(self, y, h, covariance):
        batches = zip(y.flatten(0, -2).split(self.size), h.flatten(0, -3).split(self.size),
                      covariance.flatten(0, -3).split(self.size), strict=True)
        return torch.cat([self.detector(*batch) for batch in batches]).unflatten(0, y.shape[:-1])


class ExhaustiveMaxLog(nn.Module):
    """Exact max-log minima over the Cartesian product of UE constellations."""

    def __init__(self, qm, users, *, candidate_chunk=128, precision=None, device=None):
        super().__init__()
        if type(candidate_chunk) is not int or candidate_chunk < 1:
            raise ValueError("candidate_chunk must be a positive integer")
        points = Constellation("qam", qm, precision=precision, device=device).points.detach()
        symbol_ids = torch.arange(len(points), device=points.device)
        paths = torch.cartesian_prod(*([symbol_ids] * users)).reshape(-1, users)
        lanes = torch.arange(qm - 1, -1, -1, device=points.device)
        self.register_buffer("symbols", points[paths].T.contiguous(), persistent=False)
        self.register_buffer("ones", paths[..., None].bitwise_right_shift(lanes).bitwise_and(1).bool(),
                             persistent=False)
        self.candidate_chunk = candidate_chunk

    def forward(self, y, h, covariance):
        factor = torch.linalg.cholesky(covariance)
        y = torch.linalg.solve_triangular(factor, y.unsqueeze(-1), upper=False)
        h = torch.linalg.solve_triangular(factor, h, upper=False)
        minimum = y.real.new_full((*y.shape[:-2], *self.ones.shape[1:]), torch.inf)
        zero, one = minimum, minimum
        for symbols, ones in zip(self.symbols.split(self.candidate_chunk, dim=-1),
                                 self.ones.split(self.candidate_chunk), strict=True):
            distance = (y - h @ symbols).abs().square().sum(-2)[..., None, None]
            zero = torch.minimum(zero, distance.masked_fill(ones, torch.inf).amin(dim=-3))
            one = torch.minimum(one, distance.masked_fill(~ones, torch.inf).amin(dim=-3))
        return (zero - one).clamp(-20., 20.)


class ExhaustiveOfdmDetector(OFDMDetector):
    def __init__(self, output, resource_grid, stream_management, num_bits_per_symbol, *, hard_out=False,
                 candidate_chunk=128, precision=None, device=None):
        if output != "bit" or hard_out:
            raise ValueError("Exhaustive max-log requires soft bit output")
        detector = ExhaustiveMaxLog(num_bits_per_symbol, stream_management.num_streams_per_rx,
                                    candidate_chunk=candidate_chunk, precision=precision, device=device)
        super().__init__(detector, output, resource_grid, stream_management, precision=precision, device=device)
