# 定义与运行实验

模块与数据契约见 [ARCHITECTURE.md](ARCHITECTURE.md)。以下命令在仓库根目录运行，`PY=./.conda/fm-receiver/bin/python`，
所有生成文件必须位于数据根目录（默认是仓库的上级目录，可用 `FM_RECEIVER_DATA_ROOT` 改变）之下。

## 1. 配置

| 目录 | 一个文件描述 | 关键字段 |
| --- | --- | --- |
| `configs/system/` | 物理链路 | `[system]`、`[dmrs]`、`[baseline]`（传统接收机）、`[tdl]`；`profile = "round1"` 断言首轮冻结参数 |
| `configs/link_checks/` | B0 链路检查 | `system`、`[link_check]`（信道、SNR 网格、停止条件）、`[samples]`、`[runtime]` |
| `configs/experiments/` | 一个实验 | `label`、`system`、`[receiver] kind`、`[model.*]`、`[training]`（种子、overfit 门限、`[training.stages.<阶段>]` 与其 `data`） |
| `configs/testsets/` | 一个独立测试集 | 信道、SNR 点、`seed_base`、每点帧数、分片大小、`[evaluation]`（`stop`、`digest`） |
| `configs/artifacts/` | 一组已有产物 | 每项 `path` 与 `sha256`；命令中以 `@登记表/名称` 引用 |
| `configs/pipelines/` | 一条流水线 | 任务、依赖、环境、GPU 需求、命令模板（第 4 节） |

加载器拒绝未知节、未知字段与类型错误。修改实验时复制一个实验文件、改 `label` 和要变的字段，不要改动已用于正式结果的文件。
实验、测试集、链路检查和系统配置的文件名须以 `.toml` 结尾。引用 `system` 时使用相对路径，解析符号链接后两份文件须共享同一个名为 `configs` 的祖先目录。

`training.stages.*.init` 和 NRX 实验的 `evaluation.testset` 只记录实验意图。实际的初始化权重和测试集路径由命令行或流水线提供。

## 2. 单步命令

| 任务 | 命令 |
| --- | --- |
| B0 链路检查 | `$PY -I scripts/validate_link.py [--config configs/link_checks/b0_tdl.toml] [--scenario passthrough] --device cuda:0` |
| TDL-A 诊断与扫描 | `$PY -I scripts/validate_tdl.py --output <目录>` |
| 训练一个阶段 | `$PY -I scripts/train.py --experiment <实验> --stage <outer|decoder|joint> --seed 42 --output <目录>` |
| 生成测试集 | `$PY -I scripts/make_dataset.py --testset <测试集> --output <目录> [--points awgn:4,tdl-a:12]` |
| 导出训练数据 | `$PY -I scripts/make_dataset.py --experiment <实验> --stage <阶段> --seed 42 --kind train|validation|overfit --output <目录>` |
| 核验数据集 | `$PY -I scripts/check_dataset.py --dataset <目录> --output <目录> [--oracle]` |
| 配对评估 | `$PY -I scripts/evaluate.py --dataset <目录> --receiver NAME=KIND[:key=value] ... --output <目录>` |
| 报表 | `$PY -I scripts/report.py --output <目录> <评估目录> ...` |
| X410 离线接口演示 | `$PY -I scripts/x410_offline.py --output <目录>` |

训练：
- `--overfit` 在固定 64 帧上训练到门限（外接收与联合阶段要求 Mapper BER ≤ 1e-3 且 TB 全对；译码器阶段只要求 TB 全对），未通过返回非零。
- 联合阶段用 `--init outer=<b1 的 best.pt> --init inner=<decoder 的 best.pt>` 初始化。
- `--steps`、`--learning-rate` 等覆盖项会使运行标记为非正式；`--max-hours`、`--microbatch` 只影响资源，不影响正式性。
- 中断后用同一命令加 `--resume` 续训；源码有变化时默认拒绝，`--allow-source-change` 显式放行并记录。
  `last.pt` 记录提交步的验证结果，早停或过拟合门限已在该步成立时续训直接结束；manifest 以改名方式原子写入。
  第 0 步检查点写出前中断（没有 `last.pt`）时，`--resume` 在原目录从头开始，前提是与中断的那次运行身份一致：
  manifest（启动时最先写出）中的训练签名与初始化权重 SHA256 相同，源码变化同样需要 `--allow-source-change` 并记录；
  目录中有启动阶段不会写的文件、或有启动文件却没有 manifest 时拒绝。
- NRX 的训练集或验证集标为 `diagnostic` 时，训练也标为非正式，manifest 的 `diagnostic_datasets` 列出对应输入。
  正式训练还要求训练集为 `train` 且有 `steps × batch_size` 帧，验证集为 `validation` 且有 `validation_frames` 帧。不匹配项记录在 `dataset_mismatches`。

评估：
- 接收机规格：`b0=b0`、`b1=b1:checkpoint=<路径或 @round1/train_outer_42>`、`b2=b2:checkpoint=...`、
  `decoder=decoder:checkpoint=<只含 G-ECCT 的检查点>`（软检测 LLR + G-ECCT，用于诊断）、`nrx=nrx:predictions=<预测目录>`。
- 停止规则与输入摘要默认取自测试集配置：`round1_paired` 为自适应（至少 256 帧且所有接收机都达到 100 个错误块）、
  按 16 帧批次摘要；`nrx_matched_test` 为每点固定 4096 帧、按分片摘要。可用 `--stop`、`--min-frames`、`--target-block-errors`、`--digest` 覆盖。
- `--column training_seed=42` 为每行加常量列，便于合并多个种子的结果。
- 训练类数据集（无 SNR 点）作为一个点评估。

## 3. 测试集与独立性

- 测试集的每个点只依赖自己的种子（`seed_base + 信道序号 × 10000 + SNR 序号`），可以只生成部分点，结果与完整生成相同。
- 训练、验证、测试的种子基数互不重叠（训练 `1000000 + 种子 × 100000`，验证 `50000000`，测试 70000000 / 91000000）。
  新的正式比较应使用新的测试集配置（新 `seed_base`），不要在已分析过的测试集上选模。
- 同一评估点的各接收机共享输入摘要。报表核对历史定义的 `input_sha256` 和新结果的 `observation_sha256`。
- 测试集帧号在数据集内全局唯一。Round 1 的 v0.2 进程内评估在每个点从 0 编号。帧号不参与错误计数或历史 `input_sha256`。
- 训练读取器 `Reader` 每次只校验当前分片。跨分片帧号唯一性由生成器保证，并由 `check_dataset.py` 在整个数据集上核验。

## 4. 流水线

`configs/pipelines/round1.toml` 复现 2026-11-16 的 B0/B1/B2 流程（16 个任务），`nrx_matched.toml` 复现 2026-11-25 的 NRX 流程（17 个任务）。

```toml
name = "round1"
max_hours = 24.0            # 整条流水线墙钟预算
job_max_hours = 8.0         # 单任务上限
[matrix]
seed = [42, 43]             # 名称含 {seed} 的任务按此展开

[[jobs]]
name = "joint_{seed}"
deps = ["train_outer_{seed}", "train_decoder_{seed}"]
environment = "main"        # main 或 nrx（见 [environments.*]）
gpu = true
prefer = "remote"           # local 或 remote
command = ["scripts/train.py", "--experiment", "{root}/configs/experiments/b2.toml", "--stage", "joint",
           "--seed", "{seed}", "--output", "{output}", "--max-hours", "{job_hours}",
           "--init", "outer={job:train_outer_{seed}}/best.pt", "--init", "inner={job:train_decoder_{seed}}/best.pt"]
resume_when = "last.pt"     # 重试时输出中有此文件则保留输出并追加 resume_args，否则归档旧输出重新开始
resume_args = ["--resume"]
smoke_args = ["--steps", "2", "--batch-size", "2", "--microbatch", "2", "--validation-frames", "4", "--eval-interval", "2"]
```

模板变量：`{root}`、`{run}`、`{output}`（`{run}/jobs/<任务>/output`）、`{job:<任务>}`（依赖任务的输出目录，只能引用传递依赖）、
矩阵变量与 `{job_hours}`。命令首项若是相对的 `.py` 路径，就用所选环境的 Python 以 `-I` 运行。
命令里的 `.toml` 参数展开后须位于 `{root}/configs/` 内。相对参数以 checkout 根目录为基准。

远端任务使用登记权重时，在任务中同时声明 `artifacts` 和 `--artifact-root`。以下任务从暂存目录加载外接收权重，并从依赖任务取得译码器权重。

```toml
[[jobs]]
name = "joint_from_registry_42"
deps = ["train_decoder_42"]
environment = "main"
prefer = "remote"
artifacts = ["@round1/train_outer_42"]
command = ["scripts/train.py", "--experiment", "{root}/configs/experiments/b2.toml", "--stage", "joint",
           "--seed", "42", "--output", "{output}", "--max-hours", "{job_hours}",
           "--artifact-root", "{output}/../inputs", "--init", "outer=@round1/train_outer_42",
           "--init", "inner={job:train_decoder_42}/best.pt"]
```

```bash
bash scripts/run_jobs.sh preflight --pipeline configs/pipelines/round1.toml   # 节点、GPU 与环境能力
bash scripts/run_jobs.sh prepare   --pipeline configs/pipelines/round1.toml   # 部署远端主环境并核对源码，不启动任务
bash scripts/run_jobs.sh start     --pipeline configs/pipelines/round1.toml [--smoke] [--max-hours 24]
bash scripts/run_jobs.sh status    --pipeline configs/pipelines/round1.toml [--run <运行目录>]
bash scripts/run_jobs.sh resume    --pipeline configs/pipelines/round1.toml --run <运行目录> [--max-hours 24] [--job-max-hours 12] [--reset-unknown]
```

- 运行目录为 `results/runs/<流水线>/<UTC 时间戳>/`，`state.json` 记录每个任务的状态、节点、GPU UUID 与心跳，任务日志在 `jobs/<任务>/job.log`。
- 控制器在 Screen 中运行，启动时等到新控制进程写回心跳才确认；脱离终端用 `Ctrl-a d`，重新连接的命令会在启动时打印。
- GPU 任务按 UUID 加锁并设置 `CUDA_VISIBLE_DEVICES`；NRX 原生进程要求恰好看到一张 GPU。
- `resume` 把失败、中断、预算耗尽的任务重置为待运行；运行中的控制器发现源码变化会停止，恢复要求源码一致。
- `resume` 默认沿用 `state.json` 中的绝对截止时间。预算已过期时，显式传入 `--max-hours` 可从恢复时刻重新计时。
- 训练器按累计耗时检查单任务上限。若任务已用完 8 小时，可用 `resume --job-max-hours 12` 把累计上限提高到 12 小时。
  `{job_hours}` 始终传入累计上限。worker 的本次超时取累计上限和流水线剩余时间的较小值，到时发送 `SIGTERM`，训练器保存恢复状态后退出。
  例如任务已用 8 小时、上限调到 12 小时、流水线还剩 4 小时时，训练器收到 12 小时，worker 本次运行至多 4 小时。
- 恢复时，控制器通过任务的 Screen 会话和派发状态文件确认是否已启动。两者均不存在时自动重新排队，并记录原因。
- `status` 会列出 `unknown` 任务对应的节点和 Screen 会话。人工检查会话后，可用 `resume --reset-unknown` 重试这些任务，并在 `state.json` 留下记录。
- `--smoke` 用各任务的 `smoke_args` 把规模缩到秒级，最终状态为 `diagnostic_completed`，产物标记为非正式，不能作为验收。
- 多机：复制 `configs/workers.example.toml` 为 `configs/workers.local.toml`（Git 忽略），填写节点地址、项目目录与 GPU 数。
  缺省时只用当前机器。远端主环境由 `prepare` 部署。NRX 环境需在节点上预先用 `setup_nrx_env.sh` 安装，未安装的节点不会被分配 NRX 任务。
  连接使用系统 SSH 与项目内的连接复用 socket，不保存密码。
  远端 worker 只部署当前 Git 提交中的 `src/`、`scripts/`、`configs/`、`environments/` 和 `pyproject.toml`。
  这些路径的工作区和暂存区须与该提交一致。只允许 Git 已忽略的 `__pycache__`、`*.egg-info`、`*.pyc` 和 `configs/workers.local.toml` 作为额外条目，且源码哈希仍须与快照一致。
  本地检查未通过时，该 worker 在部署任何文件之前失败，控制器仍可将任务分配给可用的本地 worker。
  四个受管目录按镜像同步，会自动删除多余文件，但保留 `__pycache__`、`*.egg-info`、`*.tmp` 以及各镜像目录根下的 `workers.local.toml`。部署范围外的旧文件保留。
- 使用远端 worker 时，运行目录须在 checkout 根目录内。流水线的实验、测试集和系统配置位于 checkout 的 `configs/` 中，由源码一致性检查覆盖。

## 5. 增加一个实验

以「6 层 G-ECCT」为例：

1. 复制 `configs/experiments/b2.toml` 为 `b2_l6.toml`，改 `label` 与 `[model.inner] num_layers = 6`。
2. `--overfit` 先过固定帧门限，再训练 `decoder` 与 `joint` 阶段。联合阶段可通过 `--init outer=@round1/train_outer_42`
   初始化外接收，并通过 `--init inner=<decoder 的 best.pt>` 初始化译码器。登记产物按 SHA256 核验，解析出的路径和摘要写入训练 manifest。
3. 在开发集（新的测试集配置或验证数据）上比较并选定配置；最终比较使用未分析过的新测试集，记录全部计数。
4. 需要批量运行时，复制一份流水线文件并改任务命令。

新模型应输出与 `ObservationBatch` 对齐的 Mapper LLR 或解码结果，接入 `receivers/registry.py`，复用公共评估与报表。

## 6. 复现历史结果

- `tests/golden/golden_suite.py` 用历史权重与数据集（不随 Git 分发，见 README）逐位核对：固定批次上的 B0/B1/B2 输出、11-25 测试集计数与输入摘要、
  11-16 自适应评估计数、CPU 训练轨迹、数据分片字节和 NRX 原生推理（约 2.5 分钟）。
- 完整重算：对 `results/nrx/20261125T091237/data/test` 按第 2 节运行四组接收机并与
  [11-25 报告](../reports/nrx-20261125T091237/metrics_all.csv) 比较；用 `round1_paired` 测试集重算 11-16 的 108 行。
