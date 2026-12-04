"""Deterministic training and validation batches indexed by data coordinates."""

import random

import torch

from ..data.schema import ObservationBatch, SimulatedBatch, TxLabels
from ..runtime import seed_all
from .checkpoint import preserve_random_state


class TrainingData:
    def __init__(self, model, options):
        self.model = model
        self.options = options
        self._cache = {}

    def batch(self, step, offset, size, validation=False):
        # Seeds depend on data coordinates, not mutable process history/checkpoint time.
        options = self.options
        index = offset if validation else step * options.batch_size + offset
        if options.overfit:
            index %= options.overfit_config.frames
        group, within = divmod(index, options.batch_size)
        if within + size > options.batch_size:
            raise ValueError("A microbatch cannot cross an effective-batch data boundary")
        distribution = options.overfit_config if options.overfit else options.data
        key = (validation, options.overfit, group, options.stage, options.seed, options.batch_size, distribution)
        if key not in self._cache:
            if not validation and not options.overfit:
                self._cache = {k: v for k, v in self._cache.items() if k[0] or k[1]}
            self._cache[key] = self._generate_group(group, validation)
        batch = self._cache[key]
        part = slice(within, within + size)
        obs = batch.observation
        no = obs.no[part] if obs.no.ndim else obs.no
        return SimulatedBatch(ObservationBatch(obs.frame_ids[part], obs.y[part], no, obs.layout_id),
                              TxLabels(batch.labels.tb_bits[part], batch.labels.mapper_bits[part]),
                              batch.tx_grid[part], batch.noise[part],
                              batch.h_true[part] if batch.h_true is not None else None,
                              batch.speed_mps[part] if batch.speed_mps is not None else None)

    def _generate_group(self, group, validation):
        model, options = self.model, self.options
        if options.overfit:
            overfit = options.overfit_config
            base = overfit.seed_base
            scenario, snr = overfit.channel, overfit.snr_db
        else:
            data = options.data
            base = data.validation_seed_base if validation else data.train_seed_base + options.seed * data.seed_stride
            rng = random.Random(base + group * options.batch_size)
            scenario = data.channels[-1]
            if len(data.channels) > 1:
                draw = rng.random()
                total_weight = sum(data.channel_weights)
                cumulative = 0.
                for channel, weight in zip(data.channels[:-1], data.channel_weights):
                    cumulative += weight / total_weight
                    if draw < cumulative:
                        scenario = channel
                        break
            snr = rng.uniform(*data.snr_db)
        if model.config.system.layout_version == 2:
            with torch.no_grad():
                model.next_frame_id = group * options.batch_size
                return model.generate(options.batch_size, scenario, snr, data_seed=base)
        with preserve_random_state(), torch.no_grad():
            data_seed = base + group * options.batch_size
            seed_all(data_seed, model.device, model.config.runtime.cpu_threads)
            model.payload_rng.manual_seed(data_seed + 1)
            model.next_frame_id = group * options.batch_size
            return model.generate(options.batch_size, scenario, snr)
