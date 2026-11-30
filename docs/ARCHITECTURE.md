# 架构与数据契约

本文说明 v0.3 的模块分工、数据流和各层之间的接口。如何定义和运行实验见 [EXPERIMENTS.md](EXPERIMENTS.md)，
NRX 的独立环境与原生进程见 [NRX.md](NRX.md)，X410 采集契约见 [X410_INTERFACE.md](X410_INTERFACE.md)。

## 1. 组织原则

仓库结构参考 [NVlabs/neural_rx](https://github.com/NVlabs/neural_rx)：**一个配置文件描述一个实验**，`label` 串起配置、权重和结果；
脚本只是薄入口，解析配置后调用库。在此之上保留本项目的几条约束：

- 接收机只看观测，不看发送真值。观测、标签与预测分别存放，推理路径不打开标签文件。
- 所有接收机在同一批观测上比较，结果保留原始错误计数和输入摘要，而不只是 BER/BLER。
- Sionna 的私有属性访问集中在 `phy` 适配层；升级 Sionna 时只需核对这一处。
- 权重按**兼容性**加载（格式、资源布局、编码布局、模型配置、`state_dict` 严格匹配），源码版本只作为来源记录。
- NRX 使用官方 TensorFlow 实现和独立 Conda 环境，两套环境只通过文件交换。

## 2. 目录

```
configs/
  system/          物理链路（system、dmrs、baseline、tdl），可带 profile 断言
  link_checks/     B0 链路检查（直通、AWGN/TDL 扫描、样本导出）
  experiments/     一个文件一个实验：b0、b1、b2、nrx_matched
  testsets/        独立测试集：信道、SNR 网格、种子方案、停止规则、输入摘要定义
  artifacts/       历史权重与预测的登记表（路径 + SHA256）
  pipelines/       声明式任务图（round1、nrx_matched）
src/fm_receiver/
  config/          类型化配置与严格加载
  builders.py  channels.py  e2e_model.py  sionna_adapter.py    链路构建、软件信道、发射与 Sionna 适配
  models/          外接收 Transformer、分组 G-ECCT
  receivers/       B0、神经接收机网络、NRX 预测回放、注册表
  decoders/        公共 TB 译码器
  data/            观测/标签数据类、无框架分片协议、数据集生成、样本导出
  training/        确定性数据流、阶段定义、通用训练器、检查点
  evaluation/      统一配对评估、指标、报表、链路检查、BP 预言机
  hardware/        X410 IQ 采集契约与离线前端
  nrx/             原生 TF 前端、NRX 环境校验、上游源码、原生实验描述
  jobs/            任务图、控制器、worker、SSH 传输
  provenance.py  runtime.py  paths.py  cli.py
scripts/           每个任务一个入口（见 EXPERIMENTS.md）
environments/      main/：主环境定义与锁文件；nrx/：NRX 独立环境定义、锁文件与上游源码锁
tests/             单元与集成测试；tests/golden/ 为重构验收套件
```

## 3. 数据流

```
已知 TB 比特 ──CRC/LDPC/速率匹配/交织/扰码──▶ Mapper 比特 ──QPSK + DMRS──▶ 发射资源网格
                                                                  │
                                        软件信道（直通 / AWGN / TDL-A）或 X410 离线前端
                                                                  ▼
                                    ObservationBatch(frame_ids, y, no, layout_id)
                    ┌──────────────┬──────────────┬──────────────┬──────────────┐
                    B0             B1             B2             NRX（文件回放）
             LS+LMMSE+软解调  LS→Transformer   LS→Transformer   原生 CGNN 预测
                    └───── Mapper LLR ─────┘         │                 │
                         公共 BP（20 次）         G-ECCT          公共 BP
                                    ▼
                       ReceiverResult(tb_hat, tb_crc, llr, …) ──与 TxLabels 比较──▶ 计数
```

当前链路（`configs/system/pusch_4prb_mcs9.toml`，长度由 Sionna 生成器回读）：

| 项目 | 取值 |
| --- | --- |
| 资源和天线 | 1 用户、1 层、1T1R，4 PRB（48 子载波）、14 OFDM 符号、15 kHz、normal CP |
| 调制与编码 | MCS 表 1 索引 9，QPSK，目标码率 679/1024；每 TB 848 信息比特、624 数据 RE、1248 Mapper 比特 |
| DMRS | 映射 A、type 1、位置 2、length 1、additional position 0、port 0、CDM groups without data 2、nSCID 0 |
| 信道 | 直通、AWGN、归一化 TDL-A（100 ns 时延扩展、3.5 GHz、3 m/s） |
| 传统接收 | LS 线性插值、LMMSE 均衡、max-log 软解映射、20 次 BP（校验节点 boxplus-phi） |
| 逻辑时域网格 | 48 点 FFT、每符号 4 个 CP 样本、720 ksample/s；X410 的实际参数以设备回读为准 |

B1 把接收网格与 LS 估计的实虚部及归一化噪声特征经两层卷积嵌入，加位置与资源类型嵌入后送入 Transformer，输出 Mapper LLR。
B1/B2 的两段 Transformer 均为 2 层、128 维、8 头、FFN 512、Pre-LN、dropout 0。G-ECCT 输入解扰后的 LLR 幅值与校验子，
按 QPSK 两位分组，用校验关系构造注意力掩码，显式区分已发送位、穿孔位（输入零 LLR）与已知填充位（固定为 0）；
编码适配只覆盖单码块、RV0 与当前速率匹配，超出范围的配置会报错。

## 4. 接口

| 接口 | 定义 |
| --- | --- |
| 观测 | `ObservationBatch(frame_ids, y, no, layout_id)`；`y` 为 `complex64[B,1,1,符号数,子载波数]`，`no` 为正的复噪声方差（标量或 `[B,1,1]`，二者数值结果相同） |
| 标签 | `TxLabels(tb_bits, mapper_bits)`；只在训练与评估中读取 |
| 软信息 | `float32[B,1,编码比特数]`，`log(P(1)/P(0))`，正值倾向于 1；顺序为 OFDM 符号、子载波、QPSK 位 |
| 接收机输出 | `ReceiverResult(tb_hat, tb_crc, llr, h_hat, err_var)`；信息比特错误、错误块与 CRC 失败分别计数 |
| 资源布局 | `layout_id` 由资源类型网格、导频与编码参数哈希得到；`PuschAdapter.metadata()` 给出 TB 长度、编码比特数、符号数、FFT 点数等 |
| 编码布局 | `CodingAdapter` 的 `layout_id`：校验矩阵与码位排列（已发送位、穿孔位、已知填充位）；只支持单码块、RV0 |

## 5. 配置

`config/` 包用冻结 dataclass 描述所有配置，加载时拒绝未知字段与错误类型。

- `LinkConfig`：物理链路与运行设置。`validate()` 只检查能力限制（单用户、单层、1T1R、normal CP、14 符号等）；
  `profile = "round1"` 另行断言首轮冻结的 MCS 1/9、4 PRB 与 DMRS。
- `Experiment`：`label`、链路、`receiver.kind`（`b0`/`b1`/`b2`/`nrx`）、模型超参、训练阶段。
  每个阶段给出步数、学习率、批大小、验证与早停，以及数据分布（信道权重、SNR 范围、种子基数）。
- `TestsetConfig`：信道与 SNR 点、点种子 `seed_base + 信道序号 × channel_seed_stride + SNR 序号`、每点帧数、分片大小，
  以及评估规则（固定或自适应停止、输入摘要按 16 帧批次或按分片计算）。

## 6. 训练

- `training/data.py:TrainingData`：批次只由数据坐标（阶段、种子、组号）决定。每组先 `seed_all(组种子)`，
  再用 `random.Random(组种子)` 抽信道（单信道时不抽）和 SNR；因此中断恢复、换 microbatch 都不改变训练数据。
- `training/stages.py`：三个阶段的差异集中声明。`outer` 只训外接收、以 Mapper BCE 选模；
  `decoder` 只训 G-ECCT、输入为传统软检测 LLR；`joint` 从两个预训练检查点初始化，以 (BLER, loss) 选模。
- `receivers/neural.py:NeuralReceiverNetwork`：推理 `forward` 与训练 `loss` 共用同一前向。PHY 组件不进入模块树，
  `state_dict` 只含 `outer.*`、`inner.*`。
- `training/trainer.py`：microbatch 与 OOM 回退、梯度检查与裁剪、验证、早停、预算与信号处理、检查点。

## 7. 检查点与来源

- PyTorch 检查点格式 2：`model_kind`、`model_config`、各网络 `state_dict`、`layout_id`、`codec_layout_id`、优化器与随机状态、
  训练签名、`provenance`。格式 1（2026-11-16 的历史权重）按首轮默认模型配置读取。
- `provenance.collect()` 记录 git 提交、工作区改动摘要、源码与环境锁哈希。加载权重不要求源码一致；
  续训遇源码变化默认拒绝，`--allow-source-change` 放行并记录。运行中的流水线控制器发现源码变化会停止。
- NRX 的 TF 检查点按原生实验描述的指纹识别。format 2 指纹绑定实验标识、模型、训练、数据、上游源码以及物理配置的 `system` 和 `dmrs`。
  11-25 的历史描述沿用原公式。恢复前核对实际检查点前缀下的完整文件哈希；续训以首次训练时记录的实现哈希判断源码是否变化。

## 8. 数据集与评估

- 分片协议（`data/shards.py`，不导入任何 ML 框架）：每个数据集一个 `manifest.json`，内含资源布局、每个分片的
  观测文件（`frame_ids`、`layout_id`、`y`、`no`）与标签文件（`frame_ids`、`tb_bits`、`mapper_bits`）及其 SHA256。
  预测目录另有 manifest，绑定数据集 manifest 的 SHA256，分片为 `frame_ids`、`layout_id`、`llr`。形状一律由布局元数据给出。
- `data/datasets.py`：按测试集配置或实验训练阶段生成数据集；任意测试点可单独生成，结果与完整顺序生成相同。
- `evaluation/paired.py`：同一数据集上运行若干接收机（`b0`、`b1`、`b2`、`decoder`、`nrx`），逐点、逐 16 帧批次累计计数，
  按测试集规则停止，输出计数、BLER Wilson 95% 区间与输入摘要。训练类数据集（无 SNR 点）视为一个点。
- `evaluation/report.py`：核验同一点各接收机的历史输入摘要和观测摘要一致，合并为 CSV、Markdown 表与 BER/BLER 图。
  观测摘要按 16 帧批次绑定帧号、接收网格、噪声方差、TB 比特和资源布局。训练类数据集的单点进入表格和 CSV。

## 9. 编排

`jobs/` 读取 `configs/pipelines/*.toml`：任务名、依赖、运行环境（main/nrx）、是否需要 GPU、节点偏好、命令模板、续训条件与冒烟参数。
控制器在 Screen 中运行，按 GPU UUID 加锁分配，记录心跳与预算，向远端推送依赖输出并回收结果。
每个任务都是一条普通命令，也可以脱离流水线单独运行。

## 10. 改动入口

| 任务 | 先看 |
| --- | --- |
| 波形、信道或资源配置 | [系统配置](../configs/system/)、[配置包](../src/fm_receiver/config/)、[组件构建](../src/fm_receiver/builders.py)、[信道](../src/fm_receiver/channels.py)、[链路生成](../src/fm_receiver/e2e_model.py) |
| Sionna 位序、扰码和布局 | [Sionna 适配层](../src/fm_receiver/sionna_adapter.py)、[公共译码器](../src/fm_receiver/decoders/tb.py) |
| 新实验或消融 | [实验配置](../configs/experiments/)、[阶段定义](../src/fm_receiver/training/stages.py)、[训练器](../src/fm_receiver/training/trainer.py) |
| B1/B2 或新接收机 | [models](../src/fm_receiver/models/)、[神经接收机网络](../src/fm_receiver/receivers/neural.py)、[注册表](../src/fm_receiver/receivers/registry.py) |
| 独立评估和指标 | [测试集配置](../configs/testsets/)、[数据集生成](../src/fm_receiver/data/datasets.py)、[配对评估](../src/fm_receiver/evaluation/paired.py)、[报表](../src/fm_receiver/evaluation/report.py) |
| NRX 适配 | [原生进程](../src/fm_receiver/nrx/native.py)、[实验描述](../src/fm_receiver/nrx/experiment.py)、[分片协议](../src/fm_receiver/data/shards.py)、[LLR 回放](../src/fm_receiver/receivers/nrx.py) |
| X410 | [采集与离线前端](../src/fm_receiver/hardware/capture.py)、[接口清单](X410_INTERFACE.md) |
| 后台执行 | [流水线定义](../configs/pipelines/)、[任务执行器](../src/fm_receiver/jobs/) |

涉及波形或编码的改动先跑直通、Mapper/CRC 预言机和固定帧检查，再进入完整训练。新实验使用单独的配置文件和输出目录；
可移植的报告至少包含配置、源码与权重哈希、设备与依赖、种子、各点原始计数和曲线。
