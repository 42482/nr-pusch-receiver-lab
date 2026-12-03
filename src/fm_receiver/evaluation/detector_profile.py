"""Calibration-only detector latency, memory and retained-list diagnostics."""

import time

import torch
from sionna.phy.mimo import KBestDetector

from ..receivers.detection import ExhaustiveMaxLog


class DetectorProfile:
    def __init__(self, adapter, device):
        self.device = torch.device(device)
        self.users = adapter.num_tx
        self.data = adapter.data_mask[0].flatten()
        if not torch.equal(adapter.data_mask, adapter.data_mask[:1].expand_as(adapter.data_mask)):
            raise ValueError("Detector profiling requires shared data REs across UEs")
        self.lanes = torch.arange(adapter.qm - 1, -1, -1, device=device)
        self.measured_frames = 0
        self.seconds = 0.
        self.peak = 0
        self.peak_increment = 0
        self.warmed = set()
        self.missing = 0
        self.hypotheses = 0

    def infer(self, receiver, batch, csi):
        detector = receiver.receiver._mimo_detector
        inputs = []
        handle = detector.register_forward_pre_hook(lambda module, args: inputs.append(args))
        try:
            result = receiver(batch) if csi is None else receiver.infer_genie(batch, csi)
        finally:
            handle.remove()
        args, = inputs
        size = len(batch.y)
        # The detection inside the receiver warms the current shape. Time a
        # second detector-only invocation without the list diagnostic hook.
        cuda = self.device.type == "cuda"
        if size not in self.warmed:
            self.warmed.add(size)
            detector(*args)
        if cuda:
            torch.cuda.synchronize(self.device)
            allocated = torch.cuda.memory_allocated(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        start = time.perf_counter()
        detector(*args)
        if cuda:
            torch.cuda.synchronize(self.device)
            peak = torch.cuda.max_memory_allocated(self.device)
            self.peak = max(self.peak, peak)
            self.peak_increment = max(self.peak_increment, peak - allocated)
        self.seconds += time.perf_counter() - start
        self.measured_frames += size

        lists = [module.list2llr for module in detector.modules() if isinstance(module, KBestDetector)]
        if lists:
            list2llr, = lists
            self._count_hypotheses(detector, list2llr, args)
        elif any(isinstance(module, ExhaustiveMaxLog) for module in detector.modules()):
            self.hypotheses += int(self.data.sum()) * size * self.users * len(self.lanes)
        return result

    def _count_hypotheses(self, detector, list2llr, args):
        offset = 0
        mask = self.data.to(self.device)
        counts = torch.zeros(2, dtype=torch.int64, device=self.device)

        def record(module, inputs):
            nonlocal offset
            paths = inputs[3]
            bits = paths[..., None].bitwise_right_shift(self.lanes).bitwise_and(1).bool()
            missing = bits.all(dim=1) | ~(bits.any(dim=1))
            keep = mask[torch.arange(len(paths), device=self.device).add(offset).remainder(len(mask))]
            counts[0] += (missing & keep[:, None, None]).sum()
            counts[1] += keep.sum() * missing.shape[1] * missing.shape[2]
            offset += len(paths)

        hook = list2llr.register_forward_pre_hook(record)
        try:
            detector(*args)
        finally:
            hook.remove()
        missing, total = counts.tolist()
        self.missing += missing
        self.hypotheses += total

    def summary(self):
        cuda = self.device.type == "cuda"
        return {"timed_frames": self.measured_frames, "detector_ms_per_frame": 1000 * self.seconds / self.measured_frames,
                "peak_allocated_bytes": self.peak if cuda else None,
                "peak_increment_bytes": self.peak_increment if cuda else None,
                "missing_counterhypotheses": self.missing if self.hypotheses else None,
                "counterhypotheses_total": self.hypotheses or None,
                "missing_counterhypothesis_rate": self.missing / self.hypotheses if self.hypotheses else None}
