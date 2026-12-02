# NRX-matched

第四组接收机使用官方 NRX 的 CGNN 前端：沿用官方 TensorFlow 实现，通信配置和训练规模匹配本项目的单用户 4 PRB 链路，
不代表原论文多用户实验的复现。B0/B1/NRX 共用同一个 20 次 BP TB 译码器，B2 使用 G-ECCT。
2026-11-25 的正式结果见 [报告](../reports/nrx-20261125T091237/README.md)，接入验证见 [nrx-integration](../reports/nrx-integration/README.md)。

## 环境与上游源码

NRX 安装在独立前缀 `.conda/nrx-reference`（Python 3.10.22、TensorFlow 2.15.1、Sionna 0.18.0、NumPy 1.26.4），
与主环境 `.conda/fm-receiver` 互不导入对方框架，只通过数据集分片与 JSON 交换数据。

```bash
bash scripts/setup_nrx_env.sh              # 按 environments/nrx/ 的锁文件安装；--prefix 可安装到全新目录验证
```

可设置 `NRX_PIP_INDEX`、`NRX_CONDA_CHANNEL` 选择镜像，或用 `NRX_WHEELHOUSE` 与 `NRX_PIP_OFFLINE=true` 离线安装；
更新依赖时由维护者执行 `--bootstrap`，重新验证后提交锁文件。TensorFlow 使用环境自带的 CUDA 工具：

```bash
NV=$PWD/.conda/nrx-reference/lib/python3.10/site-packages/nvidia/cuda_nvcc
export PATH="$NV/bin:$PATH" XLA_FLAGS="--xla_gpu_cuda_data_dir=$NV"
```

流水线会为 nrx 环境的任务自动设置这两项。官方仓库固定到 `b22b9ceccb7a7eb953314ae9ada5e847f6028324`，
文件哈希在 [environments/nrx/upstream.json](../environments/nrx/upstream.json)。准备阶段优先从相邻的 `neural_rx` 仓库导出该提交，
否则克隆官方仓库，核验后放在 `.cache/nrx/upstream/<commit>`；运行时直接加载其中的 `utils/neural_rx.py`，不修改参考工程，
第三方源码遵守上游 `LICENSE.txt`。

## 模型与训练

[configs/experiments/nrx_matched.toml](../configs/experiments/nrx_matched.toml)：2 次 CGNN 迭代、状态维度 56、初始化 `[128,128]`、
聚合 `[[64],[64]]`、状态更新 `[[128,128],[128,128]]`、读出 `[128]`、可分离卷积、最近邻 LS 初始化，
保留官方接收功率归一化，训练目标为两次迭代 BCE 的平均，关闭真实信道辅助损失与可训练星座（140246 参数）。
训练数据坐标与 B1 外接收阶段相同（AWGN/TDL-A 各半、Es/N0 均匀取 [-4, 12] dB）；最多 20000 步、有效 batch 16、
microbatch 4、AdamW 学习率 1e-3、衰减 1e-4、梯度裁剪 1；每 250 步按 4096 帧验证集的末次迭代 Mapper BCE 选最佳权重，
连续 8 次不改善早停。正式训练前先在固定 64 帧上过门限（Mapper BER ≤ 1e-3、TB 全对，最多 4000 步）。

## 运行

整条流程：

```bash
bash scripts/run_jobs.sh start --pipeline configs/pipelines/nrx_matched.toml
```

任务依次为：准备实验描述 → 导出 overfit/验证数据 → 公共 BP 预言机检查 → 原生前向探针 → 两个种子的固定帧门限 →
导出训练数据 → 正式训练 → 生成测试集 → 原生推理 → 四组配对评估 → 报表。每一步也可单独运行：

| 步骤 | 命令 |
| --- | --- |
| 准备 | `$PY -I scripts/nrx_prepare.py --experiment configs/experiments/nrx_matched.toml --output <目录>/experiment.json` |
| 数据 | `$PY -I scripts/make_dataset.py --experiment configs/experiments/nrx_matched.toml --stage nrx --seed 42 --kind train --output <目录>` |
| 预言机 | `$PY -I scripts/check_dataset.py --dataset <overfit 数据> --oracle --output <目录>` |
| 探针 / 训练 / 推理 | `$NRX -I scripts/nrx_worker.py {probe,train,predict} --experiment <experiment.json> --dataset <数据> ...` |
| 评估 | `$PY -I scripts/evaluate.py --dataset <测试集> --receiver nrx=nrx:predictions=<预测目录> ... --output <目录>` |

其中 `PY=./.conda/fm-receiver/bin/python`、`NRX=./.conda/nrx-reference/bin/python`。原生训练的 `--overfit` 门限把预测交给主环境的
`evaluate.py` 在 CPU 上用公共 BP 解码。中断后对同一输出目录加 `--resume` 恢复：从 `resume.json` 指向的检查点继续；
首个检查点提交前中断（只有 `manifest.json`）时在原目录从头开始，源码相对中断那次有变化时同样需要 `--allow-source-change` 并记录。`resume.json` 同时记录提交步的验证结果，
门限已在该步通过时续训直接完成。

## 接口与身份

- 原生进程只读观测分片（`frame_ids`、`layout_id`、`y`、`no`），推理不打开标签文件；预测分片为 `frame_ids`、`layout_id`、
  `llr:float32[B,1,编码比特数]`，预测 manifest 绑定数据集 manifest 的 SHA256。主环境回放时核对帧号、原始观测与布局后才译码。
- 启动时核对两版 Sionna 的资源类型网格、DMRS 复数值与数据 RE 坐标，并用位置标记验证原生 demapper 的位序；形状来自数据集布局。
- 原生实验描述（`experiment.json`）由 `nrx_prepare.py` 从实验配置生成（format 2）。TF 检查点按描述的指纹识别：
  v1 布局的 format 2 指纹绑定模型、训练、数据、标签、系统/DMRS 配置与上游源码；11-25 的历史描述沿用原公式，因此历史检查点仍可直接推理
  （golden G9 验证输出与历史预测逐位相同）。训练遇到实现变化默认拒绝，`--allow-source-change` 放行并记录；推理只记录差异。

## NRX-MU

[单 UE、四接收天线](../configs/experiments/nrx_mu_u1r4.toml)与[双 UE、四接收天线](../configs/experiments/nrx_mu_u2r4.toml)
使用 `layout_version=2`。模型与训练超参沿用 NRX-matched。训练和验证暂用各半的 AWGN-MU 与 TDL-A，
每个生成批的 Es/N0 从 [-4, 12] dB 均匀抽样。正式 M5 测试集待标定。

- `make_dataset.py --stage nrx --kind train|validation|overfit` 导出 schema 2。标签是主环境 Mapper 实际接收的加扰后比特
  `[B,U,1248]`。实验指纹额外绑定布局版本、`num_tx`、`num_rx_ant` 和有序 UE 表。
- TF 推理签名接收 `complex64[B,1,R,T,F]` 的 y。worker 按 UE 表构建 PUSCH 配置列表，并逐字节核对资源类型、pilots 和数据 RE 坐标。
  最近邻 LS 结果按 `[B,U,F,T,2R]` 排列，其中 `F=48`、`T=14`，最后一轴与上游和单天线路径相同，
  先放各天线实部、再放各天线虚部：`[Re(h₀), …, Re(h_{R−1}), Im(h₀), …, Im(h_{R−1})]`。active mask `[B,U]` 与训练 MCS mask `[B,U,1]` 均全 1。
- 预测分片的 `llr` 为 `float32[B,U,1248]`。回放校验数据集 manifest 的 SHA256、布局 ID、有序 UE 表、分片与帧号，
  然后使用公共 BP20 逐 UE 译码。验证日志按总体和各 UE 报告 Mapper BCE/BER，最佳检查点按总体 Mapper BCE 选择。
- 固定帧门槛使用同一份 64 帧 AWGN-MU 数据训练与验证，Es/N0 为 2 dB，最多 4000 步。
  每个 UE 的 Mapper BER 须 ≤ 1e-3，且全部 `64×U` 个 TB 须逐比特正确并通过 CRC。

在仓库根目录运行两个拓扑的 GPU 门槛（种子 42）。`CUDA_VISIBLE_DEVICES` 选择一块 GPU。

```bash
set -e
PY=./.conda/fm-receiver/bin/python
NRX=./.conda/nrx-reference/bin/python
NV="$PWD/.conda/nrx-reference/lib/python3.10/site-packages/nvidia/cuda_nvcc"
export PATH="$NV/bin:$PATH" XLA_FLAGS="--xla_gpu_cuda_data_dir=$NV"
export CUDA_VISIBLE_DEVICES=0
run="results/nrx-mu-overfit/$(date -u +%Y%m%dT%H%M%SZ)-seed42"
for topology in u1r4 u2r4; do
    config="configs/experiments/nrx_mu_${topology}.toml"
    out="$run/$topology"
    "$PY" -I scripts/nrx_prepare.py --experiment "$config" --output "$out/experiment.json"
    "$PY" -I scripts/make_dataset.py --experiment "$config" --stage nrx --seed 42 \
        --kind overfit --device cpu --output "$out/data"
    "$NRX" -I scripts/nrx_worker.py train --experiment "$out/experiment.json" \
        --dataset "$out/data" --validation "$out/data" --output "$out/train" \
        --seed 42 --device cuda --overfit
done
```

## 11-25 运行

原始运行目录 `results/nrx/20261125T091237/`（不在 Git 中）保存完整日志、数据集链接、两个种子的检查点与预测。
两个种子分别在两个节点上训练，测试集在第二个节点生成，跨节点的数据摘要与 B0 计数一致。该运行使用 v0.2 的调度与冻结源码引导；
其预测与历史 B1/B2 权重已登记在 [configs/artifacts/](../configs/artifacts/)，测试集位于该运行的 `data/test`，可用当前评估器直接复算。
