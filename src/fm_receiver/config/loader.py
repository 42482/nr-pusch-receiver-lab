"""Strict TOML loading with relative system includes."""

from dataclasses import fields, replace
from os.path import abspath
from pathlib import Path
from typing import get_args, get_origin

from .profiles import validate_profile
from .schema import (
    BaselineConfig, DMRSConfig, DataConfig, EvaluationConfig, Experiment, ExperimentDataConfig,
    ExperimentEvaluationConfig, InnerModelConfig, LinkCheckConfig, LinkConfig, MdModelConfig, ModelConfig, NrxModelConfig,
    NrxCycleConfig, NrxSourceConfig, OuterModelConfig, OverfitConfig, ReceiverConfig, RuntimeConfig, SamplesConfig,
    StageConfig, SystemConfig, TDLConfig, TestsetConfig, TrainingConfig, require_b1_layout, require_legacy_layout,
    require_md_layout, require_nrx_layout,
)

DEFAULT_LINK_CHECK = Path("configs/link_checks/b0_awgn.toml")
TDL_LINK_CHECK = Path("configs/link_checks/b0_tdl.toml")
ROUND1_SYSTEM = Path("configs/system/pusch_4prb_mcs9.toml")
SYSTEM_SECTIONS = dict(system=SystemConfig, dmrs=DMRSConfig, baseline=BaselineConfig, tdl=TDLConfig)
LINK_SECTIONS = dict(link_check=LinkCheckConfig, samples=SamplesConfig, runtime=RuntimeConfig)
V2_LINK_CHECK_SNR_DB = {16: (3., 5., 7., 9., 11., 13., 15.), 22: (9., 11., 13., 15., 17., 19., 21.)}


def _table(values, known, name):
    if not isinstance(values, dict):
        raise ValueError(f"{name} must be a TOML table")
    unknown = values.keys() - known
    if unknown:
        raise ValueError(f"Unknown {name} keys: {sorted(unknown)}")
    return values


def _value(value, expected, name):
    if get_origin(expected) is tuple:
        if not isinstance(value, (list, tuple)):
            raise ValueError(f"{name} must be an array")
        item_type, _ = get_args(expected)
        return tuple(_value(item, item_type, name) for item in value)
    if expected is float and type(value) in (int, float):
        return float(value)
    if type(value) is not expected:
        raise ValueError(f"{name} must have type {expected.__name__}")
    return value


def _section(cls, values, **nested):
    schema = {item.name: item.type for item in fields(cls)}
    _table(values, schema.keys(), cls.__name__)
    parsed = {key: _value(value, schema[key], f"{cls.__name__}.{key}")
              for key, value in values.items() if key not in nested}
    try:
        return cls(**parsed, **nested)
    except TypeError as exc:
        raise ValueError(f"Incomplete {cls.__name__}: {exc}") from exc


def _read(path):
    import tomllib

    with path.open("rb") as stream:
        return tomllib.load(stream)


def _toml_path(path):
    path = Path(path)
    resolved = path.resolve()
    for filename in (path, resolved):
        if filename.suffix != ".toml":
            raise ValueError(f"Configuration file must end in .toml: {filename}")
    return resolved


def _system(raw):
    _table(raw, SYSTEM_SECTIONS.keys() | {"profile"}, "system file")
    profile = _value(raw["profile"], str, "profile") if "profile" in raw else None
    link = LinkConfig(profile=profile, **{name: _section(cls, raw.get(name, {}))
                                        for name, cls in SYSTEM_SECTIONS.items()})
    if link.system.layout_version == 1 and ("n_rntis" in raw.get("system", {}) or "ports" in raw.get("dmrs", {})):
        raise ValueError("system.n_rntis and dmrs.ports require layout_version=2")
    if link.system.layout_version == 2 and link.system.mcs_index in V2_LINK_CHECK_SNR_DB:
        link = replace(link, link_check=replace(link.link_check, snr_db=V2_LINK_CHECK_SNR_DB[link.system.mcs_index]))
    return link


def _included_system(path, raw):
    reference = Path(_value(raw.get("system"), str, "system"))
    if reference.is_absolute():
        raise ValueError("system must be a relative path")
    # Keep the included filename even when it is itself a symlink.
    source = Path(abspath(path.parent / reference))
    resolved = _toml_path(source)
    if not any(parent.name == "configs" and resolved.is_relative_to(parent) for parent in path.parents):
        raise ValueError("The configuration and its system file must share a configs/ ancestor")
    return _system(_read(resolved)), source


def _validate_link(config):
    config.validate()
    validate_profile(config)
    return config


def load_link_config(path: str | Path) -> tuple[LinkConfig, tuple[Path, ...]]:
    """Load a link check or a standalone system file, with its source paths."""
    path = _toml_path(path)
    raw = _read(path)
    if "system" not in raw or isinstance(raw["system"], dict):
        return _validate_link(_system(raw)), (path,)
    _table(raw, LINK_SECTIONS.keys() | {"system"}, "link check file")
    config, source = _included_system(path, raw)
    sections = {name: _section(cls, raw.get(name, {})) for name, cls in LINK_SECTIONS.items()}
    if "snr_db" not in raw.get("link_check", {}):
        sections["link_check"] = replace(sections["link_check"], snr_db=config.link_check.snr_db)
    config = replace(config, **sections)
    return _validate_link(config), (path, source)


def parse_model_config(raw):
    """Parse model settings from a TOML table or checkpoint metadata."""
    _table(raw, {"outer", "inner", "md"}, "model")
    return ModelConfig(
        outer=_section(OuterModelConfig, raw["outer"]).validate() if "outer" in raw else None,
        inner=_section(InnerModelConfig, raw["inner"]).validate() if "inner" in raw else None,
        md=_section(MdModelConfig, raw["md"]).validate() if "md" in raw else None,
    )


def _training(raw, stages):
    _table(raw, {"seeds", "weight_decay", "gradient_clip", "overfit", "stages"}, "training")
    overfit = _section(OverfitConfig, raw.get("overfit", {})).validate()
    stage_tables = _table(raw.get("stages"), stages, "training.stages")
    if not stage_tables:
        raise ValueError("training.stages must contain at least one stage")
    parsed = {}
    for name, values in stage_tables.items():
        _table(values, {item.name for item in fields(StageConfig)}, f"training.stages.{name}")
        data = _section(DataConfig, values.get("data", {}))
        init = _table(values.get("init", {}), {"outer", "inner"}, f"training.stages.{name}.init")
        init = {key: _value(value, str, f"init.{key}") for key, value in init.items()}
        if any(not value.strip() for value in init.values()):
            raise ValueError("Stage initialization references must be nonempty")
        parsed[name] = _section(StageConfig, values, data=data, init=init).validate()
    return _section(TrainingConfig, raw, overfit=overfit, stages=parsed).validate()


def _nrx_experiment(raw, label, link, receiver):
    from ..nrx.upstream import load_upstream_lock

    source = _section(NrxSourceConfig, raw.get("source", {}))
    load_upstream_lock(Path(__file__).resolve().parents[3], source)
    models = _table(raw.get("model", {}), {"nrx"}, "model")
    model = ModelConfig(nrx=_section(NrxModelConfig, models.get("nrx", {})).validate())
    training = _training(raw.get("training"), {"nrx"})
    stage = training.stages["nrx"]
    if stage.init or training.overfit.frames % stage.batch_size:
        raise ValueError("NRX requires empty stage initialization and batch-aligned overfit frames")
    data = _section(ExperimentDataConfig, raw.get("data", {}))
    if data.shard_frames <= 0:
        raise ValueError("data.shard_frames must be positive")
    evaluation = None
    if link.system.layout_version == 1 or "evaluation" in raw:
        evaluation = _section(ExperimentEvaluationConfig, raw.get("evaluation", {}))
        if not evaluation.testset.strip() or Path(evaluation.testset).is_absolute():
            raise ValueError("evaluation.testset must be a relative path")
    cycle = _section(NrxCycleConfig, raw["nrx_cycle"]).validate() if "nrx_cycle" in raw else None
    return Experiment(label, link, receiver, model, training, source, data, evaluation, cycle)


def load_experiment(path: str | Path, *, for_dataset_export=False) -> tuple[Experiment, tuple[Path, ...]]:
    """Load the experiment and the system it references."""
    path = _toml_path(path)
    nrx_sections = {"source", "data", "evaluation", "nrx_cycle"}
    raw = _table(_read(path), {"label", "system", "receiver", "model", "training", "runtime"} | nrx_sections,
                 "experiment file")
    label = _value(raw.get("label"), str, "label")
    if not label.strip():
        raise ValueError("Experiment label must be nonempty")
    link, source = _included_system(path, raw)
    link = _validate_link(replace(link, runtime=_section(RuntimeConfig, raw.get("runtime", {}))))
    receiver = _section(ReceiverConfig, raw.get("receiver", {}))
    if receiver.kind == "nrx":
        system = link.system
        require_nrx_layout(system.layout_version, system.num_tx, system.num_rx_ant)
        return _nrx_experiment(raw, label, link, receiver), (path, source)
    _table(raw, raw.keys() - nrx_sections, "experiment file")
    if receiver.kind == "b0":
        if "model" in raw or "training" in raw:
            raise ValueError("b0 experiments have no model or training")
        return Experiment(label, link, receiver), (path, source)
    if receiver.kind == "md":
        system = link.system
        require_md_layout(system.layout_version, system.num_tx, system.num_rx_ant)
        model = parse_model_config(_table(raw.get("model", {}), {"md"}, "model"))
        if model.md is None or model.md.variant == "pdp-init":
            raise ValueError("MD training requires model.md.variant = cal, pdp or cnn")
        training = _training(raw.get("training"), {"md"})
        stage = training.stages["md"]
        if stage.init or stage.chest_loss_weight:
            raise ValueError("MD training uses built-in initialization and Mapper BCE")
        if (training.weight_decay, training.gradient_clip) != (0., 1.):
            raise ValueError("MD training requires weight_decay=0 and gradient_clip=1")
        return Experiment(label, link, receiver, model, training), (path, source)
    if receiver.kind not in ("b1", "b1-turbo", "b2"):
        raise ValueError(f"Unknown receiver kind: {receiver.kind!r}")
    if receiver.kind == "b2":
        require_legacy_layout(link.system.layout_version, "B2/G-ECCT (decoder and joint)",
                              "G-ECCT supports the 1T1R v1 layout only.")
    elif not for_dataset_export:
        require_b1_layout(link.system.layout_version, link.system.num_tx, link.system.num_rx_ant)
    model = parse_model_config(_table(raw.get("model", {}), {"outer", "inner"}, "model"))
    if model.outer is None or (model.inner is not None) != (receiver.kind == "b2"):
        raise ValueError("b1 requires model.outer and b2 requires model.outer and model.inner")
    model.outer.validate(layout_version=link.system.layout_version)
    if link.system.layout_version == 2 and model.outer.chest_readout:
        raise ValueError("chest_readout is unsupported for B1 layout_version=2")
    if (bool(model.outer.feedback_rounds) != (receiver.kind == "b1-turbo")
            or model.outer.feedback_rounds and (link.system.layout_version, link.system.mcs_index) != (2, 9)):
        raise ValueError("Feedback requires receiver.kind=b1-turbo, layout_version=2 and MCS 9")
    stages = {"outer"} if receiver.kind in ("b1", "b1-turbo") else {"decoder", "joint"}
    training = _training(raw.get("training"), stages)
    return Experiment(label, link, receiver, model, training), (path, source)


def load_testset(path: str | Path) -> tuple[TestsetConfig, LinkConfig, tuple[Path, ...]]:
    """Load the testset, its physical link and both source paths."""
    path = _toml_path(path)
    raw = _read(path)
    testset = _section(TestsetConfig, raw, evaluation=parse_evaluation(raw.get("evaluation", {})))
    link, source = _included_system(path, raw)
    testset.validate_layout(link.system.layout_version)
    return testset.validate(), _validate_link(link), (path, source)


def parse_evaluation(raw, **overrides):
    return replace(_section(EvaluationConfig, raw), **overrides).validate()


def link_from_dataset(raw):
    """Read the system_config stored by the shard protocol."""
    channel = raw["channel"].copy()
    scenario = channel.pop("kind")
    system = {key: raw[key] for key in ("system", "dmrs")}
    system.update(baseline=raw["receiver"], tdl=channel)
    if "profile" in raw:
        system["profile"] = raw["profile"]
    return _validate_link(replace(
        _system(system),
        runtime=_section(RuntimeConfig, raw["runtime"]),
        samples=_section(SamplesConfig, raw["samples"]),
        link_check=_section(LinkCheckConfig, {**raw["evaluation"], "channel": scenario}),
    ))
