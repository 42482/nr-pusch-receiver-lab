"""Typed configuration independent of the PHY and ML frameworks."""

from dataclasses import asdict, dataclass, field, replace
import math
import re

from .pusch import V2_MCS


LEGACY_CHANNELS = ("awgn", "tdl-a")
MOBILITY_CHANNELS = ("tdl-a-mob", "tdl-a-fast")
CHANNELS = (*LEGACY_CHANNELS, "double-tdl", "tdl-c300", *MOBILITY_CHANNELS)
B1_TURBO_ROUNDS = 3


@dataclass(frozen=True)
class SystemConfig:
    num_tx: int = 1
    num_layers: int = 1
    num_tx_ant: int = 1
    num_rx_ant: int = 1
    n_size_bwp: int = 4
    num_ofdm_symbols: int = 14
    subcarrier_spacing_khz: int = 15
    cyclic_prefix: str = "normal"
    precoding: str = "non-codebook"
    mcs_table: int = 1
    mcs_index: int = 9
    n_cell_id: int = 1
    n_rnti: int = 1
    slot_number: int = 0
    frame_number: int = 0
    layout_version: int = 1
    n_rntis: tuple[int, ...] = ()


@dataclass(frozen=True)
class DMRSConfig:
    mapping_type: str = "A"
    config_type: int = 1
    type_a_position: int = 2
    length: int = 1
    additional_position: int = 0
    port: int = 0
    num_cdm_groups_without_data: int = 2
    n_scid: int = 0
    ports: tuple[int, ...] = ()


@dataclass(frozen=True)
class UeConfig:
    port: int
    n_rnti: int
    tb_n_id: int
    dmrs_n_id: tuple[int, int]
    n_scid: int


def require_legacy_layout(layout_version, consumer, support):
    if layout_version != 1:
        raise ValueError(f"{consumer} requires layout_version=1. {support}")


def require_b1_layout(layout_version, num_tx, num_rx_ant):
    if layout_version == 2 and (num_tx, num_rx_ant) not in ((1, 4), (2, 4), (2, 2)):
        raise ValueError("B1 requires v2 topology (U,R) in {(1,4), (2,4), (2,2)}")


def require_nrx_layout(layout_version, num_tx, num_rx_ant):
    if layout_version != 1 and (layout_version, num_tx, num_rx_ant) not in ((2, 1, 4), (2, 2, 4)):
        raise ValueError("NRX supports v2 topologies (1,4) and (2,4), and the v1 layout")


def require_md_layout(layout_version, num_tx, num_rx_ant):
    if (layout_version, num_tx, num_rx_ant) not in ((2, 1, 4), (2, 2, 4)):
        raise ValueError("MD requires layout_version=2 and topology (1,4) or (2,4)")


@dataclass(frozen=True)
class BaselineConfig:
    interpolation: str = "lin"
    equalizer: str = "lmmse"
    demapping: str = "maxlog"
    num_bp_iter: int = 20
    cn_update: str = "boxplus-phi"
    precision: str = "single"


@dataclass(frozen=True)
class RuntimeConfig:
    device: str = "cuda:0"
    seed: int = 42
    cpu_threads: int = 4


@dataclass(frozen=True)
class LinkCheckConfig:
    channel: str = "awgn"
    batch_size: int = 16
    passthrough_tbs: int = 256
    receiver_noise_floor: float = 1e-6
    snr_db: tuple[float, ...] = (-4., -2., 0., 2., 4., 6., 8.)
    min_tbs: int = 256
    max_tbs: int = 4096
    target_block_errors: int = 100


@dataclass(frozen=True)
class SamplesConfig:
    num_frames: int = 64
    snr_db: float = 2.
    seed: int = 43


@dataclass(frozen=True)
class TDLConfig:
    delay_spread_s: float = 100e-9
    carrier_frequency_hz: float = 3.5e9
    speed_mps: float = 3.0
    normalize: bool = True
    spec_version: str = "19.2"


@dataclass(frozen=True)
class LinkConfig:
    system: SystemConfig = field(default_factory=SystemConfig)
    dmrs: DMRSConfig = field(default_factory=DMRSConfig)
    baseline: BaselineConfig = field(default_factory=BaselineConfig)
    tdl: TDLConfig = field(default_factory=TDLConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    link_check: LinkCheckConfig = field(default_factory=LinkCheckConfig)
    samples: SamplesConfig = field(default_factory=SamplesConfig)
    profile: str | None = None

    def validate(self):
        s, d, r, e = self.system, self.dmrs, self.baseline, self.link_check
        if type(s.layout_version) is not int or s.layout_version not in (1, 2):
            raise ValueError("system.layout_version must be 1 or 2")
        if s.layout_version == 1:
            if s.n_rntis != () or d.ports != ():
                raise ValueError("system.n_rntis and dmrs.ports require layout_version=2")
            if (s.num_tx, s.num_layers, s.num_tx_ant, s.num_rx_ant) != (1, 1, 1, 1):
                raise ValueError("The link supports one user, one layer and 1Tx/1Rx only")
        else:
            self._validate_v2()
        if s.cyclic_prefix != "normal" or s.num_ofdm_symbols != 14:
            raise ValueError("The link requires normal CP and 14 symbols")
        if s.precoding != "non-codebook":
            raise ValueError("The link requires non-codebook precoding")
        if not 1 <= s.n_size_bwp <= 275 or s.subcarrier_spacing_khz not in (15, 30, 60, 120):
            raise ValueError("Invalid PRB allocation or subcarrier spacing")
        if s.mcs_table not in range(1, 5) or s.mcs_index not in range(29):
            raise ValueError("Invalid MCS table or index")
        if not 0 <= s.n_cell_id <= 1007 or not 0 <= s.n_rnti <= 65535:
            raise ValueError("Invalid cell ID or RNTI")
        if not 0 <= s.frame_number < 1024 or not 0 <= s.slot_number < 10 * s.subcarrier_spacing_khz // 15:
            raise ValueError("Invalid frame or slot number")
        if (d.mapping_type not in ("A", "B") or d.config_type not in (1, 2)
                or d.type_a_position not in (2, 3) or d.length not in (1, 2)
                or d.additional_position not in range(4) or d.port not in range(12)
                or d.num_cdm_groups_without_data not in (1, 2, 3) or d.n_scid not in (0, 1)):
            raise ValueError("Invalid DMRS settings")
        if (r.interpolation not in ("nn", "lin", "lin_time_avg")
                or r.equalizer not in ("lmmse", "zf", "mf") or r.demapping not in ("maxlog", "app")
                or r.precision != "single"):
            raise ValueError("Unsupported baseline receiver settings")
        if r.num_bp_iter <= 0 or r.cn_update not in ("boxplus-phi", "boxplus", "minsum"):
            raise ValueError("Invalid BP decoder settings")
        for name in ("batch_size", "passthrough_tbs", "min_tbs", "max_tbs", "target_block_errors"):
            if getattr(e, name) <= 0:
                raise ValueError(f"link_check.{name} must be positive")
        if e.min_tbs > e.max_tbs:
            raise ValueError("min_tbs cannot exceed max_tbs")
        if not math.isfinite(e.receiver_noise_floor) or e.receiver_noise_floor <= 0:
            raise ValueError("receiver_noise_floor must be finite and positive")
        if not e.snr_db or any(not math.isfinite(v) for v in e.snr_db):
            raise ValueError("snr_db must contain finite values")
        if any(a >= b for a, b in zip(e.snr_db, e.snr_db[1:])):
            raise ValueError("snr_db must be strictly increasing")
        if self.samples.num_frames <= 0 or not math.isfinite(self.samples.snr_db):
            raise ValueError("Invalid sample export settings")
        if self.runtime.cpu_threads <= 0 or min(self.runtime.seed, self.samples.seed) < 0:
            raise ValueError("Invalid thread count or random seed")
        ch = self.tdl
        channels = CHANNELS if s.layout_version == 2 else LEGACY_CHANNELS
        if e.channel not in channels:
            raise ValueError(f"link_check.channel must be {' or '.join(channels)}")
        if any(not math.isfinite(v) or v <= 0 for v in
               (ch.delay_spread_s, ch.carrier_frequency_hz)):
            raise ValueError("Channel delay spread and frequency must be finite and positive")
        if not math.isfinite(ch.speed_mps) or ch.speed_mps < 0 or ch.spec_version != "19.2":
            raise ValueError("Invalid channel speed or unsupported TDL specification")
        if s.layout_version == 2 and not ch.normalize:
            raise ValueError("layout_version=2 requires per-link TDL normalization")
        return self

    def _validate_v2(self):
        s, d = self.system, self.dmrs
        dimensions = (s.num_tx, s.num_rx_ant, s.num_layers, s.num_tx_ant)
        if (any(type(value) is not int for value in dimensions)
                or s.num_tx not in (1, 2) or s.num_rx_ant not in (1, 2, 4)
                or (s.num_layers, s.num_tx_ant) != (1, 1)):
            raise ValueError("layout_version=2 supports U in {1, 2}, R in {1, 2, 4}, and one antenna and layer per UE")
        if s.n_rnti != SystemConfig.n_rnti or d.port != DMRSConfig.port:
            raise ValueError("layout_version=2 requires default scalar n_rnti and dmrs.port")
        if (not isinstance(s.n_rntis, tuple) or len(s.n_rntis) != s.num_tx
                or any(type(rnti) is not int or not 1 <= rnti <= 65519 for rnti in s.n_rntis)
                or len(set(s.n_rntis)) != s.num_tx):
            raise ValueError("system.n_rntis must contain one distinct RNTI in [1, 65519] per UE")
        if (not isinstance(d.ports, tuple) or len(d.ports) != s.num_tx
                or any(type(port) is not int or port not in (0, 2) for port in d.ports)
                or len(set(d.ports)) != s.num_tx):
            raise ValueError("dmrs.ports must contain one distinct port from {0, 2} per UE")
        if ((s.n_size_bwp, s.subcarrier_spacing_khz, s.mcs_table, s.n_cell_id) != (4, 15, 1, 1)
                or type(s.mcs_table) is not int or type(s.mcs_index) is not int or s.mcs_index not in V2_MCS):
            raise ValueError("layout_version=2 requires 4 PRB, 15 kHz, MCS table 1 index 9, 16 or 22, and n_cell_id=1")
        if replace(d, ports=()) != DMRSConfig():
            raise ValueError("layout_version=2 requires the frozen DMRS settings, including n_scid=0")
        if self.baseline != BaselineConfig():
            raise ValueError("layout_version=2 requires the frozen lin/LMMSE/maxlog and BP20 settings")

    @property
    def ue_table(self):
        return tuple(UeConfig(port, rnti, self.system.n_cell_id, (1, 1), self.dmrs.n_scid)
                     for port, rnti in zip(self.dmrs.ports, self.system.n_rntis, strict=True))

    def to_dict(self):
        value = asdict(self)
        if self.system.layout_version == 1:
            del value["system"]["layout_version"], value["system"]["n_rntis"], value["dmrs"]["ports"]
        return value


def _validate_transformer(config):
    if (min(config.d_model, config.num_layers, config.num_heads, config.ffn_dim) <= 0
            or config.d_model % config.num_heads or not 0 <= config.dropout <= 1):
        raise ValueError("Invalid Transformer dimensions, heads or dropout")


@dataclass(frozen=True)
class OuterModelConfig:
    embed_channels: tuple[int, ...] = (64, 128)
    kernel_size: int = 3
    d_model: int = 128
    num_layers: int = 2
    num_heads: int = 8
    ffn_dim: int = 512
    dropout: float = 0.0
    noise_feature: bool = True
    # Extra readout of the channel on every RE, supervised by the true channel during training only.
    chest_readout: bool = False
    feedback_rounds: int = 0
    input_features: str = "ls"
    zero_pilot_y: bool = False

    def to_dict(self):
        result = asdict(self)
        if not self.feedback_rounds:
            del result["feedback_rounds"]
        if self.input_features == "ls":
            del result["input_features"]
        if not self.zero_pilot_y:
            del result["zero_pilot_y"]
        return result

    def validate(self, *, layout_version=None):
        _validate_transformer(self)
        if (not self.embed_channels or min(self.embed_channels) <= 0
                or self.embed_channels[-1] != self.d_model):
            raise ValueError("Outer embedding channels must be positive and end at d_model")
        if self.kernel_size < 1 or self.kernel_size % 2 == 0:
            raise ValueError("Outer embedding kernel_size must be positive and odd")
        if (type(self.feedback_rounds) is not int or self.feedback_rounds not in (0, B1_TURBO_ROUNDS)
                or self.feedback_rounds and (self.chest_readout or self.dropout)):
            raise ValueError("B1-turbo requires three rounds, zero dropout and no channel readout")
        if self.input_features not in ("ls", "cdm-ls", "raw-ls", "pilot-symbols", "y-only"):
            raise ValueError(f"Unknown outer input_features: {self.input_features!r}")
        if self.input_features != "ls" and layout_version not in (None, 2):
            raise ValueError("Non-default input_features require layout_version=2")
        if self.feedback_rounds and self.input_features not in ("ls", "raw-ls"):
            raise ValueError("Non-default input_features other than raw-ls require no feedback_rounds")
        if type(self.zero_pilot_y) is not bool:
            raise ValueError("zero_pilot_y must be a bool")
        if self.zero_pilot_y and (layout_version not in (None, 2)
                                  or self.input_features not in ("ls", "cdm-ls", "raw-ls")):
            raise ValueError("zero_pilot_y requires layout_version=2 and LS input features")
        return self


@dataclass(frozen=True)
class InnerModelConfig:
    d_model: int = 128
    num_layers: int = 2
    num_heads: int = 8
    ffn_dim: int = 512
    dropout: float = 0.0
    llr_clip: float = 20.0

    def validate(self):
        _validate_transformer(self)
        if not math.isfinite(self.llr_clip) or self.llr_clip <= 0:
            raise ValueError("Inner llr_clip must be finite and positive")
        return self


@dataclass(frozen=True)
class NrxModelConfig:
    iterations: int
    state_dim: int
    init_units: tuple[int, ...]
    aggregate_units: tuple[tuple[int, ...], ...]
    state_units: tuple[tuple[int, ...], ...]
    readout_units: tuple[int, ...]
    initial_channel_estimate: str
    convolution: str
    multiloss: bool
    channel_auxiliary_loss: bool

    def validate(self):
        if self.initial_channel_estimate != "ls-nearest":
            raise ValueError("NRX initial_channel_estimate must be ls-nearest")
        if self.channel_auxiliary_loss:
            raise ValueError("NRX channel_auxiliary_loss must be false")
        if self.convolution not in ("sepconv", "conv"):
            raise ValueError("NRX convolution must be sepconv or conv")
        if min(self.iterations, self.state_dim) <= 0:
            raise ValueError("NRX iterations and state_dim must be positive")
        if len(self.aggregate_units) != self.iterations or len(self.state_units) != self.iterations:
            raise ValueError("NRX aggregate_units and state_units need one array per iteration")
        if any(width <= 0 for units in (self.init_units, self.readout_units,
                                        *self.aggregate_units, *self.state_units) for width in units):
            raise ValueError("NRX layer widths must be positive")
        return self


@dataclass(frozen=True)
class MdModelConfig:
    variant: str

    def validate(self):
        if self.variant not in ("cal", "pdp", "cnn", "pdp-init"):
            raise ValueError("MD variant must be cal, pdp, cnn or pdp-init")
        return self


@dataclass(frozen=True)
class ModelConfig:
    outer: OuterModelConfig | None = None
    inner: InnerModelConfig | None = None
    nrx: NrxModelConfig | None = None
    md: MdModelConfig | None = None


@dataclass(frozen=True)
class DataConfig:
    channels: tuple[str, ...]
    channel_weights: tuple[float, ...]
    snr_db: tuple[float, ...]
    train_seed_base: int
    seed_stride: int
    validation_seed_base: int

    def validate(self):
        if (not self.channels or len(set(self.channels)) != len(self.channels)
                or any(channel not in CHANNELS for channel in self.channels)):
            raise ValueError("data.channels must list distinct supported channels")
        if (len(self.channel_weights) != len(self.channels)
                or any(not math.isfinite(weight) or weight < 0 for weight in self.channel_weights)
                or not 0 < sum(self.channel_weights) < math.inf):
            raise ValueError("data.channel_weights must give each channel a weight with positive finite total")
        if (len(self.snr_db) != 2 or any(not math.isfinite(snr) for snr in self.snr_db)
                or self.snr_db[0] > self.snr_db[1]):
            raise ValueError("data.snr_db must give a finite [low, high] range")
        if min(self.train_seed_base, self.seed_stride, self.validation_seed_base) < 0:
            raise ValueError("Data seed bases and stride must be nonnegative")
        return self


@dataclass(frozen=True)
class OverfitConfig:
    frames: int
    channel: str
    snr_db: float
    seed_base: int
    max_steps: int
    eval_interval: int
    mapper_ber_max: float

    def validate(self):
        if min(self.frames, self.max_steps, self.eval_interval) <= 0 or self.seed_base < 0:
            raise ValueError("Overfit counts must be positive and seed_base nonnegative")
        if self.channel not in CHANNELS or not math.isfinite(self.snr_db):
            raise ValueError("Invalid overfit channel or SNR")
        if not 0 <= self.mapper_ber_max <= 1:
            raise ValueError("overfit.mapper_ber_max must be between zero and one")
        return self


@dataclass(frozen=True)
class StageConfig:
    steps: int
    learning_rate: float
    batch_size: int
    microbatch: int
    eval_interval: int
    validation_frames: int
    patience: int
    max_hours: float
    data: DataConfig
    init: dict[str, str] = field(default_factory=dict)
    # Weight of the channel-estimate MSE added to the training loss (needs model.outer.chest_readout).
    chest_loss_weight: float = 0.0

    def validate(self):
        if min(self.steps, self.batch_size, self.microbatch, self.eval_interval,
               self.validation_frames, self.patience) <= 0:
            raise ValueError("Training counts must be positive")
        if not math.isfinite(self.chest_loss_weight) or self.chest_loss_weight < 0:
            raise ValueError("chest_loss_weight must be finite and nonnegative")
        if self.batch_size % self.microbatch:
            raise ValueError("microbatch must divide effective batch size")
        if any(not math.isfinite(x) or x <= 0 for x in (self.max_hours, self.learning_rate)):
            raise ValueError("Invalid training budget or learning rate")
        self.data.validate()
        return self


@dataclass(frozen=True)
class TrainingConfig:
    seeds: tuple[int, ...]
    weight_decay: float
    gradient_clip: float
    overfit: OverfitConfig
    stages: dict[str, StageConfig]

    def validate(self):
        if not self.seeds or min(self.seeds) < 0 or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("training.seeds must list distinct nonnegative seeds")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("training.weight_decay must be finite and nonnegative")
        if not math.isfinite(self.gradient_clip) or self.gradient_clip <= 0:
            raise ValueError("training.gradient_clip must be finite and positive")
        return self


@dataclass(frozen=True)
class ReceiverConfig:
    kind: str


@dataclass(frozen=True)
class NrxSourceConfig:
    repository: str
    commit: str


@dataclass(frozen=True)
class NrxCycleConfig:
    train_42_sha256: str
    train_43_sha256: str
    validation_sha256: str

    def validate(self):
        hashes = tuple(asdict(self).values())
        if len(set(hashes)) != len(hashes) or any(not re.fullmatch(r"[0-9a-f]{64}", value) for value in hashes):
            raise ValueError("NRX cycle requires distinct SHA256 digests for two training manifests and shared validation")
        return self


@dataclass(frozen=True)
class ExperimentDataConfig:
    shard_frames: int


@dataclass(frozen=True)
class ExperimentEvaluationConfig:
    testset: str


@dataclass(frozen=True)
class Experiment:
    label: str
    link: LinkConfig
    receiver: ReceiverConfig
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig | None = None
    source: NrxSourceConfig | None = None
    data: ExperimentDataConfig | None = None
    evaluation: ExperimentEvaluationConfig | None = None
    nrx_cycle: NrxCycleConfig | None = None

    def to_dict(self):
        value = asdict(self)
        value["link"] = self.link.to_dict()
        if self.model.outer is not None:
            value["model"]["outer"] = self.model.outer.to_dict()
        if self.nrx_cycle is None:
            del value["nrx_cycle"]
        if self.model.md is None:
            value["model"].pop("md")
        if self.receiver.kind != "nrx":
            value["model"].pop("nrx")
            for key in ("source", "data", "evaluation"):
                value.pop(key)
        return value


@dataclass(frozen=True)
class EvaluationConfig:
    stop: str = "fixed"
    min_frames: int = 256
    target_block_errors: int = 100
    digest: str = "shard"

    def validate(self):
        if self.stop not in ("fixed", "adaptive") or self.digest not in ("batch", "shard"):
            raise ValueError("Invalid evaluation stop or digest")
        if self.stop == "adaptive" and self.digest == "shard":
            raise ValueError("The shard digest requires fixed stopping")
        if min(self.min_frames, self.target_block_errors) <= 0:
            raise ValueError("Evaluation thresholds must be positive")
        return self


@dataclass(frozen=True)
class TestsetConfig:
    name: str
    system: str
    channels: tuple[str, ...]
    snr_db: tuple[float, ...]
    seed_base: int
    channel_seed_stride: int = 10000
    frames_per_point: int = 4096
    batch_size: int = 16
    shard_frames: int = 1024
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    store_channel: bool = False

    def validate(self):
        if not self.name.strip():
            raise ValueError("Testset name must be nonempty")
        if type(self.store_channel) is not bool:
            raise ValueError("Testset store_channel must be a boolean")
        if (not self.channels or len(set(self.channels)) != len(self.channels)
                or any(channel not in CHANNELS for channel in self.channels)):
            raise ValueError("Testset channels must be distinct supported channels")
        if (not self.snr_db or len(set(self.snr_db)) != len(self.snr_db)
                or any(not math.isfinite(snr) for snr in self.snr_db)):
            raise ValueError("Testset snr_db must contain distinct finite values")
        if self.seed_base < 0 or self.channel_seed_stride < len(self.snr_db):
            raise ValueError("Invalid testset seed base or overlapping channel seed ranges")
        if min(self.frames_per_point, self.batch_size, self.shard_frames) <= 0:
            raise ValueError("Testset frame counts must be positive")
        self.evaluation.validate()
        return self

    def validate_layout(self, layout_version):
        if layout_version == 1:
            if any(channel not in LEGACY_CHANNELS for channel in self.channels):
                raise ValueError("The selected testset channel requires layout_version=2")
            if self.store_channel:
                raise ValueError("Testset store_channel requires layout_version=2")
