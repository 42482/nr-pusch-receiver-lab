# NR PUSCH Receiver Lab

小规模、可复现的 NR PUSCH 神经接收机研究平台：在固定链路上比较传统接收机、FM-Receiver 类 Transformer 外接收与 G-ECCT、
以及官方 NRX 前端，并为仿真到 X410 实测的适配实验准备统一的数据与评估接口。

| 接收机 | 链路 |
| --- | --- |
| B0 | LS 线性插值 → LMMSE 均衡与 max-log 软解调 → 20 次 BP |
| B1 | 接收网格与 LS 估计 → 2 层 Transformer 外接收 → 同一 BP |
| B2 | B1 的外接收 + 分组 G-ECCT，三阶段训练（外接收、译码器、联合） |
| NRX-matched | 官方 CGNN 前端（TensorFlow 原生实现、独立环境）→ 同一 BP |

研究问题、文献、已有结果与下一步见 [RESEARCH.md](docs/RESEARCH.md)。正式结果：
[2026-11-16 B0/B1/B2](reports/2026-11-16/README.md) · [2026-11-25 四组对照](reports/nrx-20261125T091237/README.md)。

## 仓库结构

参考 [NVlabs/neural_rx](https://github.com/NVlabs/neural_rx)：一个配置文件描述一个实验，脚本只解析配置并调用库。

- [configs/](configs/) 物理链路、链路检查、实验、测试集、历史权重登记与流水线
- [src/fm_receiver/](src/fm_receiver/) 链路、模型、接收机、数据集、训练、评估、NRX 原生进程与任务执行器
- [scripts/](scripts/) 每个任务一个入口
- [tests/](tests/) 单元与集成测试；[tests/golden/](tests/golden/) 是对历史结果的逐位验收
- [reports/](reports/) 可随 Git 分发的正式结果与核验记录
- [environments/](environments/) 主环境（`main/`）与 NRX 独立环境（`nrx/`）的定义与锁文件
- [docs/](docs/) [研究背景与进展](docs/RESEARCH.md) · [架构与数据契约](docs/ARCHITECTURE.md) ·
  [定义与运行实验](docs/EXPERIMENTS.md) · [NRX](docs/NRX.md) · [X410 接口](docs/X410_INTERFACE.md)

版本变化见 [CHANGELOG](CHANGELOG.md)。

## 环境

支持 Linux x86_64，需先安装 Conda；GPU 机器需提供兼容的 NVIDIA 驱动，CPU 检查可指定 `--device cpu`。
主环境锁定 Python 3.11.15、PyTorch 2.11.0+cu128、Sionna 2.2.0；NRX 环境锁定 Python 3.10.22、TensorFlow 2.15.1、Sionna 0.18.0。
两者都按锁文件安装在仓库内的独立 Conda 前缀。

```bash
bash scripts/setup_env.sh          # → .conda/fm-receiver
bash scripts/setup_nrx_env.sh      # → .conda/nrx-reference（只在运行 NRX 时需要）
```

`setup_env.sh` 支持 `--prefix PATH`（安装到全新目录）、`--offline --wheelhouse PATH` 与 `--conda-lock FILE`；
依赖变更后用 `scripts/export_env.sh <已验证前缀>` 重新导出锁文件，并在新前缀中重建、测试后再提交。
主环境定义为 [environments/main/](environments/main/) 下的 `environment.yml`、`conda-linux-64.lock`、
`requirements.lock.txt`，以及根目录的 [pyproject.toml](pyproject.toml)。

## 快速开始

以下命令均在仓库根目录运行，`PY=./.conda/fm-receiver/bin/python`。

```bash
# 测试；golden 需要历史权重与数据集（不随 Git 分发），需显式运行
$PY -m unittest discover -s tests -t . -v
$PY -m unittest tests.golden.golden_suite -v

# B0 链路检查：Hello World、无噪声直通、AWGN 扫描、OFDM 往返、CPU/GPU 对照、样本导出
$PY -I scripts/validate_link.py --device cuda:0

# 训练一个实验阶段（配置决定模型、数据分布与优化器）
$PY -I scripts/train.py --experiment configs/experiments/b1.toml --stage outer --seed 42 --output results/runs/b1/outer_42

# 生成独立测试集，并在同一批观测上比较接收机
$PY -I scripts/make_dataset.py --testset configs/testsets/nrx_matched_test.toml --output results/datasets/nrx_matched_test
$PY -I scripts/evaluate.py --dataset results/datasets/nrx_matched_test --output results/runs/eval_42 \
    --receiver b0=b0 --receiver b1=b1:checkpoint=@round1/train_outer_42 --receiver b2=b2:checkpoint=@round1/joint_42
$PY -I scripts/report.py --output results/runs/eval_42/report results/runs/eval_42

# 完整流水线（Screen 后台、按 GPU UUID 分配、可恢复）
bash scripts/run_jobs.sh start --pipeline configs/pipelines/round1.toml
bash scripts/run_jobs.sh status --pipeline configs/pipelines/round1.toml
```

各命令的参数、配置字段、流水线格式、多机配置与恢复方式见 [EXPERIMENTS.md](docs/EXPERIMENTS.md)。

## 随 Git 分发的内容

源码、配置、环境锁文件、测试、文档和小型报告随 Git 分发。环境、缓存、运行结果（`results/`）、权重、原始数据与
本地 worker 配置（`configs/workers.local.toml`）不进入 Git；生成数据的根目录默认是 checkout 的上级目录，可用
`FM_RECEIVER_DATA_ROOT` 改变。

历史 B1/B2/G-ECCT 权重与 11-25 的 NRX 预测登记在 [configs/artifacts/](configs/artifacts/)，命令中以 `@round1/...`、
`@nrx_matched/...` 引用，加载前核对 SHA256。复算历史结果或运行 golden 套件需另行取得这些文件并放到登记的路径。
新实验使用新的配置文件和输出目录；[reports/](reports/) 中的原始计数不因后续版本改写。

## 链路约定

固定配置为 1 用户、1 层、1T1R，4 PRB（48 子载波）、14 OFDM 符号、15 kHz，QPSK、MCS 表 1 索引 9；
每 TB 848 信息比特、1248 Mapper 比特、624 数据 RE，DMRS 位于符号 2。软件信道为直通、AWGN 与归一化 TDL-A。
AWGN 横轴为数据符号 Es/N0，复噪声方差 `10**(-EsN0_dB/10)`。LLR 为 `log(P(1)/P(0))`，正值倾向于 1。
图中零错误点以 1/N 处的倒三角表示观察到零错误，不是误码率估计；CSV 保留原始计数与 Wilson 95% 区间。
完整参数见 [ARCHITECTURE.md](docs/ARCHITECTURE.md#3-数据流)。

## 参考

- [Sionna PUSCH 教程](https://nvlabs.github.io/sionna/phy/tutorials/notebooks/5G_NR_PUSCH.html) ·
  [PUSCHReceiver](https://nvlabs.github.io/sionna/phy/api/nr/sionna.phy.nr.PUSCHReceiver.html) ·
  [TBDecoder](https://nvlabs.github.io/sionna/phy/api/nr/sionna.phy.nr.TBDecoder.html)
- NRX 前端直接加载 [NVlabs/neural_rx](https://github.com/NVlabs/neural_rx) 固定提交的源码，第三方源码与其许可证保持独立。
