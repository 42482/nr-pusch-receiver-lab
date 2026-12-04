"""Training options and the behavior of each training stage."""

from dataclasses import dataclass, fields, replace

from ..config import Experiment, OverfitConfig, StageConfig
from ..config.schema import require_b1_layout, require_legacy_layout, require_md_layout, require_nrx_layout


@dataclass(frozen=True)
class TrainingStage:
    networks: tuple[str, ...]
    front: str
    score_metrics: tuple[str, ...]
    check_mapper_ber: bool
    required_init: tuple[str, ...] = ()


STAGES = {
    "outer": TrainingStage(("outer",), "outer", ("mapper_bce",), check_mapper_ber=True),
    "md": TrainingStage(("md",), "md", ("mapper_bce",), check_mapper_ber=True),
    "decoder": TrainingStage(("inner",), "soft_detection", ("bler", "loss"), check_mapper_ber=False),
    "joint": TrainingStage(("outer", "inner"), "outer", ("bler", "loss"),
                           check_mapper_ber=True, required_init=("outer", "inner")),
}

CHECKPOINT_NETWORKS = ("outer", "inner", "md")
MD_FIXTURE_SNR_DB = {9: 20., 16: 16., 22: 28.}


def check_training_layout(experiment, stage):
    system = experiment.link.system
    version = system.layout_version
    if stage in ("decoder", "joint"):
        require_legacy_layout(version, f"{stage} training/G-ECCT", "G-ECCT supports the 1T1R v1 layout only.")
    elif stage == "outer":
        require_b1_layout(version, system.num_tx, system.num_rx_ant)
        if experiment.model.outer.feedback_rounds and (version, system.mcs_index) != (2, 9):
            raise ValueError("B1-turbo training requires layout_version=2 and MCS 9")
    elif stage == "md":
        require_md_layout(version, system.num_tx, system.num_rx_ant)
    elif stage == "nrx":
        require_nrx_layout(version, system.num_tx, system.num_rx_ant)


@dataclass(frozen=True, kw_only=True)
class TrainOptions(StageConfig):
    stage: str
    seed: int
    overfit: bool
    overfit_config: OverfitConfig
    weight_decay: float
    gradient_clip: float
    stage_overrides: dict
    mcs_index: int = 9

    @classmethod
    def from_experiment(cls, experiment: Experiment, stage: str, seed: int, *,
                        overfit=False, **overrides):
        check_training_layout(experiment, stage)
        return cls.for_data(experiment, stage, seed, overfit=overfit, **overrides)

    @classmethod
    def for_data(cls, experiment: Experiment, stage: str, seed: int, *, overfit=False, **overrides):
        """Resolve the simulation schedule without constructing a receiver."""
        training = experiment.training
        if training is None or stage not in training.stages:
            raise ValueError(f"Experiment {experiment.label!r} has no stage {stage!r}")
        config = training.stages[stage]
        if overfit:
            config = replace(config, steps=training.overfit.max_steps,
                             eval_interval=training.overfit.eval_interval)
        config = replace(config, **overrides)
        return cls(**{item.name: getattr(config, item.name) for item in fields(StageConfig)},
                   stage=stage, seed=seed, overfit=overfit, overfit_config=training.overfit,
                   weight_decay=training.weight_decay, gradient_clip=training.gradient_clip,
                   stage_overrides=overrides, mcs_index=experiment.link.system.mcs_index).validate()

    def validate(self):
        super().validate()
        if self.seed < 0:
            raise ValueError("Training seed must be nonnegative")
        if self.overfit and self.overfit_config.frames % self.batch_size:
            raise ValueError("Overfit effective batch size must divide the fixed frame pool")
        if self.stage == "md":
            if self.init or self.chest_loss_weight or (self.weight_decay, self.gradient_clip) != (0., 1.):
                raise ValueError("MD requires built-in initialization, Mapper BCE, weight_decay=0 and gradient_clip=1")
            fixture = self.overfit_config
            snr = MD_FIXTURE_SNR_DB[self.mcs_index]
            if self.overfit and (fixture.channel, fixture.snr_db, fixture.mapper_ber_max) != ("awgn", snr, 0.):
                raise ValueError(f"MD fixture requires zero Mapper BER on AWGN-MU at {snr:g} dB")
        return self
