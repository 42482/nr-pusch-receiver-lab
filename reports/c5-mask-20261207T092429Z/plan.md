# C5 方案：输入中把 y 的导频 RE 置零（v1，2026-12-07）

## 背景

- C4（报告 `reports/c4-pilot-20261206T190549Z/`）的结论：
  - 所有用插值 LS 输入的 2 UE B1 都背下了固定 DMRS，换到 slot 7 就失效。
  - 64QAM 下，改用 raw-LS 只能部分解决：E1（4 层）换时隙仍损失 0.17–0.26 dB。
  - E1 在 slot 0 的 TDL-A 上与 D1 等效，但在 TDL-C 300 ns 上更差：17.5–20 dB 窗口 BLER 为 0.104 / 0.095，D1 为 0.069 / 0.064。
- 事后诊断：保留 raw-LS，只把 y 在导频 RE 上置零，E0、E1 的 BER 升到 2–5 倍；同样操作对 MCS 9 的 A2 没有影响。所以 64QAM 下，网络仍从 y 的导频 RE 上读固定导频。
- 由此推断：
  - 记忆的通道是 y 在导频 RE 上的取值，而不是插值 LS。插值 LS 用当前时隙的真实导频计算，本身与时隙无关。
  - 只要把 y 在导频 RE 上置零，网络就无从得知导频值。
  - 对 raw-LS 输入来说这不丢信息：导频 RE 上 y = raw-LS × p，而 p 正是我们不想让网络看到的量。
- 本阶段于 2026-12-07 获批。

## 研究问题

- **Q1（时隙不变性）**：置零后，插值 LS 输入（F0）与 raw-LS 输入（F1）在 slot 7 上是否与 slot 0 观测等效？按构造，答案应为"是"。这一项主要用来核实实现正确。
- **Q2（代价）**：在 slot 0 上，置零是否带来损失？
  - F0 − D1、F1 − E1、F0 − F1；
  - 看 TDL-A x10、TDL-C 300 ns、Double-TDL。
  - 特别关注：F0 能否保留 D1 在 TDL-C 上的稳健性。
- **Q3（推荐）**：按预设规则，在 F0、F1 中选出 64QAM 下的最终多用户 B1；两者都不合格时不推荐。

## 实验臂

都在 (2,4) MCS 22 下训练，4 层，参数量与对应对照相同，因为输入通道数不变。

| 臂 | 定义 | 对照 |
| --- | --- | --- |
| F0 | D1（`configs/experiments/c3/d1.toml`，插值 LS，4 层）+ `zero_pilot_y = true` | D1 |
| F1 | E1（`configs/experiments/c4/e1.toml`，raw-LS，4 层）+ `zero_pilot_y = true` | E1 |

- **训练**：种子 42、43，4 万步，不早停，主比较用 `last.pt`。
  - 训练坐标与 D1、E1 完全相同：`train_seed_base`、`seed_stride`、`validation_seed_base`、过拟合门的设置、SNR 范围、批大小、学习率都相同。
  - 两个臂与对照之间只差 `zero_pilot_y` 这一项和 label。
- **标签**：`c5_f0_mcs22_u2r4`、`c5_f1_mcs22_u2r4`。
- **配置文件**：`configs/experiments/c5/f0.toml`、`f1.toml`，内容复制 D1、E1 后只加一行。

## 代码改动

### 1. `OuterModelConfig.zero_pilot_y: bool = False`（`config/schema.py`）

- 值为 False 时，`to_dict()` 不输出这个键，所以旧实验的描述、指纹和检查点身份都不变。
- 校验规则：为 True 时要求：
  - `layout_version == 2`；
  - `feedback_rounds == 0`；
  - `input_features ∈ {"ls", "cdm-ls", "raw-ls"}`，因为另外两种模式置零没有意义。
- 不满足时报错。

### 2. `OuterTransformer.v2_features`（`models/outer.py`）

- `zero_pilot_y` 为 True 时：
  - 先把 y 在"任一 UE 的导频 RE"上置零：`self.pilot_mask.any(0)`，形状 [14,48]。
  - 再用置零后的 y 计算 `scale2`，也就是用数据 RE 的能量除以整个网格的 RE 数。
  - LS 的计算不变：raw-LS 和 cdm-LS 仍用未置零的 y；插值 LS 来自外部的 `h_hat`。
  - LS 与 y 用同一个 `scale` 归一化。
- 这样做的结果：在逐帧配对的 slot 0 / slot 7 数据上，y 通道、导频掩码通道和噪声通道在两个时隙下逐位相同，只有 LS 通道会不同（导频旋转后的噪声样本不同）。
- `zero_pilot_y` 为 False 时，代码路径与现在逐位相同。

### 3. 其他

- 参数与缓冲区不变。旧检查点仍能严格加载。
- `pilot_override` 已支持任意 b1 输入模式，不需要改动；请核实 F0 的插值 LS 在 slot 7 上取自 slot 7 的估计器。
- 不改训练器、数据生成和评估器的接口。

## 测试（CPU，进 `tests/`）

- `zero_pilot_y=False`：特征张量与改动前逐位相同，D1、E1 的配置描述和哈希不变。
- `zero_pilot_y=True`：
  - y 通道在导频 RE 上为 0，在数据 RE 上等于 y / scale；
  - `scale2` 按定义计算；
  - LS 通道与不置零时只差 scale 这一个标量因子。
- **时隙不变性的合成测试**：构造两个观测，数据 RE 相同，导频 RE 上的 y 分别按两组不同的导频生成。检查 y、掩码、噪声通道逐位相同。
- 校验规则：在 layout v1、`feedback_rounds`、`y-only`、`pilot-symbols` 下打开开关时报错。
- 新配置可以加载，参数量等于 D1、E1 的参数量（892,556）。

## 流水线 `configs/pipelines/c5_mask.toml`

尽量复用 C4 的脚本与函数（`scripts/c4_common.py`、`evaluate_c4.py`、`analyze_c4.py`、`generate_c4_pipelines.py`）。
具体做法由实现者决定：可以参数化，也可以新建薄脚本 `*_c5.py`。

- **导入**（每个种子一个，CPU）：核对 C4 正式运行的输入，并记录 SHA256：
  - `results/runs/c4_formal` 的 `state.json` 状态为 completed；
  - `import_frozen_mcs22_{seed}` 的绑定；
  - `eval_slot{0,7}_mcs22_{seed}` 的 manifest 与逐帧文件；
  - `testset_slot7_mcs22`；
  - `check_pairing_mcs22`（判定为 exact）；
  - `e1_check_{seed}`。
- **训练**（每个臂每个种子一组，`local_only = false`）：`gate → train（--record-instability）→ check`，与 C4 的 E0、E1 相同。
- **特征核对**（CPU，1 个任务）：
  - 取 slot 0 测试集（`multi_mcs_formal/testset_mcs22_u2r4`）与 slot 7 测试集（`c4_formal/testset_slot7_mcs22`）的 TDL-A 前 64 帧，用 F0、F1 的配置构造特征（不需要权重；插值 LS 分别用各自时隙的估计器）。
  - 断言 y、掩码、噪声通道逐位相同，并记录 LS 通道的差异。
  - 失败则阻断评估。
- **评估**（每个种子 2 个，`local_only = true`，只用控制节点的 GPU，与 C4 的评估环境一致）：
  - slot 0：在 `multi_mcs_formal/testset_mcs22_u2r4`（TDL-A、TDL-C300、Double-TDL 全部点）上评估 F0、F1，加上不变参考列 `ls-lmmse`，`--per-frame`。
  - slot 7：在 `c4_formal/testset_slot7_mcs22`（TDL-A）上用 `pilot_override` 评估 F0、F1，加上 `b0` 一致性列，`--per-frame`。
  - **一致性核对**：
    - slot 0 的 `ls-lmmse` 列与冻结评估逐帧完全相同；
    - slot 7 的 `b0` 列与 C4 的 slot 7 评估逐帧完全相同；
    - 不一致则分析任务报错，不做判定。
- **分析** `analyze_c5`（CPU）。
- **报告**：`scripts/report.py`。

## 分析口径（沿用 C4，除特别说明外）

- **x10**：持续低于 10% BLER 的交点，截尾保留界。
- **窗口 BLER**：
  - TDL-A 取 12–16 dB；
  - TDL-C300 与 Double-TDL 取 17.5–20 dB；
  - 各 SNR 点等权，TB 跨 UE 合并。
- **统计**：整帧配对 bootstrap，B = 2000，rng 种子 20261207，两个训练种子分别报告。
- **分类**：沿用 C4 v4 的五条规则（强退化、观测等效、退化/改善、种子间不一致、无法判定），δ = 0.25 dB。

### 预列比较（a − b，逐帧配对，每个种子分别计算）

1. **时隙变化**：F0@7 − F0@0、F1@7 − F1@0（TDL-A x10 与窗口 BLER）。
2. **slot 0 下的代价**：F0 − D1、F1 − E1、F0 − F1、F1 − D1。
   - 指标：TDL-A x10；TDL-C300 x10 与窗口 BLER；Double-TDL 窗口 BLER。
   - 分类只针对 TDL-A x10。其余指标报告点估计和区间。
3. **描述性比较**：F0、F1 分别对 stats-kbest、MD-PDP（slot 0，同上指标）。
4. **跨时隙预算**：F0@7 − D1@0、F1@7 − D1@0（TDL-A x10）。

### 推荐规则（Q3，先写死）

- **合格条件**：臂 X ∈ {F0, F1} 同时满足：
  - (a) X 的时隙变化判为"观测等效"；
  - (b) 两个种子上，X@7 − D1@0 的 TDL-A x10 区间上界都 ≤ +0.25 dB。
- 任一种子训练不稳定或缺失，该臂不合格。
- **只有一个臂合格**：推荐它。
- **两个臂都合格**：推荐 TDL-C300 17.5–20 dB 窗口 BLER 较低的臂，取两个种子点估计的平均。差值 < 0.005 时，推荐 F0。
- **都不合格**：不推荐；下一步考虑训练时随机化时隙。
- **TDL-C 保持**（附加的描述性标签）：推荐臂在两个种子上 X − D1 的 TDL-C300 窗口 BLER 区间上界都 ≤ +0.01。这个标签不影响推荐结果。
- 结论只适用于 (2,4) MCS 22 TDL-A 训练这一配置。

## 事后诊断（不进判定，在临时目录中做）

- 用 F0、F1 的 `last.pt`，在 TDL-A 14 dB 下取 128 帧。
- 把 LS 通道置零，记录 BER，确认网络确实在用 LS。

## 执行顺序与算力

1. **代码与测试**：一步实现，审查后提交。
   - 新分支 `c5-mask` 基于 `c4-pilot`（51dc527）。
   - 全部测试通过后，用 `generate` 的 `--check` 校验流水线，然后提交。
2. **冒烟**：1 步训练，评估只取前缀点。
3. **冻结**：记录提交号。
4. **正式运行**：`results/runs/c5_formal`。
   - 训练 4 × 约 2.2 GPU·h：远程节点可用时 6 张卡并行，约 2.5 小时；否则用控制节点的 3 张卡，约 4.5 小时。
   - 评估约 1 小时。
   - 远程的 SSH 主连接大约在 2026-12-07 16:30 UTC 过期，正式运行应在此之前结束；来不及就只用控制节点。
5. **收尾**：报告 `reports/c5-mask-<时间戳>/`，RESEARCH.md §3.14，更新 memory。只在本地提交。

## 风险

- 插值 LS 在导频 RE 上做了 CDM 平均和插值，与原始观测不同。F0 可能因此损失少量信息，F0 − D1 会量化这部分代价。
- 置零后用数据 RE 计算 scale，归一化常数与 D1、E1 相差一个近似固定的因子。这对学习的影响可以忽略，但它是两组之间的第二处差异，在报告中写明。
- 一致性核对要求 GPU 结果逐帧相同，所以评估只在控制节点上运行，与 C4 相同。

## v2 修订（处理第 1 轮审查意见；与前文冲突时以此为准）

### 机理表述收窄

- 撤回"按构造必然等效""网络无从得知导频值""不丢信息"三处表述，改为：
  - 置零后，原始导频 IQ 及其能量不再进入 y、scale 和噪声通道。
  - LS 通道仍携带导频观测：其中的噪声项随导频相位旋转，所以配对帧在两个时隙下的 LS 不会逐位相同。
  - 掩码、位置编码和资源类型在两个时隙下相同。B1 不输入估计误差方差。
- "导频 RE 上 y = raw-LS × p"只在 p 已知时可逆。F1 相对 E1 是否有损失，由实验来回答。
- **Q1 改写为待验证的性能假设**：置零后的 F0、F1 在 slot 7 上与 slot 0 观测等效。判定按下文的分类规则。

### 归一化

- 置零后，`scale2` 取置零后的 y 在整个网格上的均方，并作为最终定义。
- 当前网格有 672 个 RE，其中 48 个为导频 RE。新旧 scale 之比随帧变化（TDL-A 14 dB 前 64 帧约为 0.960–0.967）。
- **F0 − D1、F1 − E1 衡量的是"置零加上归一化调整"的合计效果**，报告中不归因于其中任何一项。

### 实现细节

- **`zero_pilot_y` 必须是严格的 bool。**
- **校验分两处：**
  - 配置解析时第一遍调用 `validate()`，`layout_version` 未知，此时允许；
  - 实验加载和模型构造时，在 layout v1 下打开开关就报错；
  - 与 `feedback_rounds > 0`、`pilot-symbols`、`y-only` 同时使用都报错。
- **不能原地修改。** raw-LS 和 CDM-LS 先用原始 y 计算；置零只作用在局部张量上，不改 `observation.y`。评估器会把同一个 `ObservationBatch` 依次传给多个接收机，原地修改会污染后续接收机的输入。
- **配置身份：**
  - 为 True 时，开关写入训练签名和 checkpoint 的 `model_config`；
  - 为 False 时省略，旧配置、旧签名、旧特征都不变。

### C5 自己的输入绑定（`scripts/verify_c5_inputs.py`，每个种子一个任务，CPU）

- **重新核对，并记录 SHA256：**
  - 两个数据集的 manifest 与 layout：slot 0 的 `multi_mcs_formal/testset_mcs22_u2r4`，slot 7 的 `c4_formal/testset_slot7_mcs22`；
  - `c4_formal/check_pairing_mcs22`，需判定为 exact；
  - 所用评估的 manifest 与逐帧文件：
    - `c3_formal/eval_d_{seed}`，含 d1 和 ls-lmmse；
    - `c4_formal/eval_slot0_mcs22_{seed}`，含 e1 和 ls-lmmse；
    - `c4_formal/eval_slot7_mcs22_{seed}`，含 d1、e1 和 b0；
    - `multi_mcs_formal/eval_mcs22_u2r4_{seed}`，含 stats-kbest、md-pdp 和 ls-lmmse；
  - checkpoint 身份：`c3_formal/d1_check_{seed}`、`c4_formal/e1_check_{seed}`，与上述评估中记录的摘要一致。
- **不只对 C4 的绑定文件做哈希**：它引用的外部冻结产物也要逐一重新核对。

### C5 自己的评估入口（`scripts/evaluate_c5.py`）

- 复用底层的 `evaluate()` 和校验函数。
- 参数：
  - 显式给定 `--slot {0,7}` 和 `--arm {f0,f1}`；
  - 预期的数据集摘要取自 C5 绑定，两个时隙都传入；
  - slot 7 的 `pilot_source` 用该臂自己的训练 TOML（`configs/experiments/c5/f0.toml`、`f1.toml`）。
- **评估任务按臂、种子、时隙拆开**，共 8 个任务，这样一个臂失败不会阻断另一个臂。
- **每个任务的列：**
  - slot 0：参考列 `ls-lmmse` 放第一列，然后是该臂；
  - slot 7：参考列 `b0` 放第一列，然后是该臂。
- **评估条件与 C4 相同**：batch 16，`--stop fixed`，`--per-frame`，`local_only = true`，同一软件环境。

### 一致性核对（分析中硬性检查）

- **比较的列与字段：**
  - slot 0：本任务的 `ls-lmmse` 列与 C4 同种子的 `eval_slot0_mcs22_{seed}` 比较；
  - slot 7：本任务的 `b0` 列与 C4 同种子的 `eval_slot7_mcs22_{seed}` 比较；
  - 逐帧比较 `tb_error`、`crc_ok`、`bit_errors`，以及有序帧号和输入数据集摘要。
- **不一致**：分析报错，不做判定。调查后另行决定，不自动重跑。
- **冒烟**：每点 16 帧，以保持正式运行的 batch 形状；用冻结结果的前 16 帧对同一核对做预检。

### 特征核对任务（`check_c5_features`，CPU）

- **输入**：两个数据集中同一个点（TDL-A 14 dB）的前 64 帧。
- **核对：**
  - 先核对布局、有序帧号和 `no`；
  - 再通过实际的特征组装路径断言：置零后的 y、`scale2`、归一化后的 y、log-noise 通道在两个时隙下逐字节相同；
  - LS 通道全部有限。
- **单元测试另外补一项**：在已知信道的合成样本上，用正确时隙的导频能恢复出预期的 LS；如果误用了 slot 0 的导频，测试应失败。

### 分类、截尾与缺失（可执行定义）

- **x10**：沿用 `evaluation/compare.py`，即持续 BLER ≤ 10% 的交点，在相邻点之间插值；在测试范围边界截尾，并保留界。
- **观测等效**（C4 v4）：
  - 两个种子的 x10 差都不截尾，且 95% 区间都在 [−δ, +δ] 内，δ = 0.25 dB；
  - 窗口 BLER 只用于 Q1 的"强退化"判定（两个种子的窗口 BLER 差都 > 0.5）；
  - 其余规则与 C4 v4 相同。
- **跨时隙预算**：两个种子的区间上界都必须有限且 ≤ +0.25 dB。缺种子、缺正式窗口，或上界不是有限值，都算不合格。
- **bootstrap**：
  - 在每个 SNR 点内重抽整帧，保留 UE 之间的配对；
  - 同一批比较共享同一组重抽；
  - 区间只反映冻结测试帧的不确定性。
- **补充一项预列比较**：时隙差之差，即 (F0@7 − F0@0) − (D1@7 − D1@0)，以及 F1 对 E1 的同类比较，用来量化置零减少了多少时隙惩罚。D1@7 与 E1@7 已有逐帧结果，不需要重新评估。D1@7 在 20 dB 内达不到 10%，所以这项差值会截尾，保留界。
- **stats-kbest、MD-PDP** 只放在描述表里。

### 训练不稳定与失败

- **不稳定**沿用 C3 的规则（`analyze_c3.stability`），满足任一条即算：
  - 损失或梯度非有限；
  - 连续 5 次验证的 BCE 高于此前最佳值的 1.2 倍。
- 被判为不稳定的"臂 × 种子"照常评估并报告，但该臂不合格。
- **过拟合门失败**（`train.py --overfit` 返回 `overfit_failed`）：该"臂 × 种子"判为"未过门"，该臂不合格。
  - 依赖它的训练和评估会被阻断，分析任务也会被阻断。
  - 此时启动预生成的后备流水线 `configs/pipelines/c5_mask_gate_fallback.toml`，新运行目录为 `results/runs/c5_fallback`。它包含：
    - `check_c5_gate_failure`：在 `c5_formal` 中核对哪些"臂 × 种子"的 gate 以 `overfit_failed` 结束，并核对其余所需任务都已完成。核对不通过就报错。
    - 分析与报告：引用 `c5_formal` 中已完成的产物，并把未过门的"臂 × 种子"标为不合格。
- **其他失败**（超时、崩溃、产物校验错误）不是科学结果：
  - 先用控制器的 `resume` 续跑；
  - 仍失败就停下，停下报告，不做判定。

### 推荐规则补充

- 两个臂都合格时，按 TDL-C300 17.5–20 dB 窗口 BLER 选择：取两个种子点估计的等权均值。
  - 均值之差的绝对值 < 0.005 时，选 F0；
  - 恰好等于 0.005 时，选均值较低的臂。
- 同时报告每个种子的 F0 − F1 差值与区间，不把基于点估计的选优写成"跨种子稳定占优"。
- **TDL-C 保持**：slot 0、17.5–20 dB 窗口下，X − D1 的绝对 BLER 增量的区间上界在两个种子上都 ≤ +0.01。这个标签只作描述。

### 测试补充

在原有清单之外，补充以下测试：

- **旧权重：**
  - 普通加载和 `pilot_override` 加载都能成功；
  - 特征和配置签名与改动前相同。
- **新 checkpoint：**
  - 存取一次后，`zero_pilot_y = True` 仍然保留；
  - 用错配的原训练 TOML 加载时报错。
- **原始观测不被修改**：`ls`、`cdm-ls`、`raw-ls` 三种模式下，`observation.y` 都保持原样。
- **流水线与分析**，覆盖以下情形：
  - 冻结文件被篡改、帧号错位；
  - 正式 batch 的前缀（16 帧）；
  - 单个"臂 × 种子"的 gate 失败，以及后备流水线的资格核对；
  - x10 截尾；
  - 推荐规则在 0.005 处的平局边界；
  - 冒烟产物不输出正式推荐。

### 算力与排程

- **训练预算（按 D1 的实测耗时）：**
  - F0 每次约 3.3 小时（C3 的 D1 为 3 小时 15 分 / 3 小时 28 分）；
  - F1 每次约 2.3 小时（C4 的 E1 为 2 小时 13 分 / 2 小时 14 分）；
  - 4 个训练合计约 11 GPU·h。
- **排程：**
  - 如果正式运行能在 2026-12-07 12:00 UTC 前开始，并且远程 SSH 主连接有效，训练可以用到远程节点：4 个训练并行，最慢的约 3.5 小时完成，产物在 16:30 UTC 前拉回。
  - 否则全部只用控制节点：3 张卡，端到端约 6–7 小时。
- **评估**始终只在控制节点上运行。

## v3 修订（处理第 2 轮审查意见；与前文冲突时以此为准）

### 背景表述

背景一节中"记忆的通道是 y 在导频 RE 上的取值，而不是插值 LS"这条推断，整体替换为：

- C4 的诊断显示，E0、E1 会利用 y 在导频 RE 上的取值。
- LS 输入（插值 LS 或 raw-LS）对时隙间性能差异有多大贡献，仍待本实验验证。

### 绑定与一致性核对

- **C5 绑定范围**：在 v2 列出的范围之外，所用评估的 `metrics.json` 也纳入 C5 绑定，并在使用时重新核对摘要。
- **正式一致性核对**，逐点比较以下各项：
  - `input_sha256`、`observation_sha256`；
  - 有序帧号；
  - 参考列的 `tb_error`、`crc_ok`、`bit_errors`。
- **冒烟一致性核对：**
  - 冒烟的数据集用两份正式测试集，本身不是诊断集；只把本次评估标为诊断。
  - 前缀长度作为参数，冒烟取 16。C4 的读取和前缀助手写死了 4 帧，C5 不沿用这一点。
  - 从冻结分片重新计算前 16 帧的 `input_sha256` 与 `observation_sha256`。整点的摘要与 16 帧前缀的摘要不同，所以不能直接拿整点摘要对比。
  - 参考列与冻结逐帧结果的前 16 帧比较。
- **特征核对的实现：**
  - 把置零与归一化抽成 `OuterTransformer` 的内部函数，特征核对与 `v2_features()` 共用；这个函数返回置零后的 y 和 `scale2`。
  - 已知信道的单元测试分两路：F0 要用到目标时隙的估计器，F1 要用到目标时隙的导频网格。

### 两类不稳定分开处理

- **连续 5 次验证 BCE 高于此前最佳值的 1.2 倍**：
  - 已有合规的 4 万步 `last.pt`，照常评估；
  - 该臂判为不合格并报告。
- **损失或梯度非有限**（`--record-instability`）：
  - 训练检查发布的记录中，`checkpoint_path` 和摘要都为空；
  - 对应的评估任务沿用 C4 的做法，只跑参照列，并发布"候选臂缺失：nonfinite"的记录；
  - 分析接受这份记录，该臂不合格；
  - 不加载中断点的权重来代替 4 万步的结果。

### gate 失败后备

- **启动时机**：主运行 `c5_formal` 进入终态（没有 running 或 pending 的任务）之后，才启动后备。
- **资格核对** `check_c5_gate_failure`，核对以下内容：
  - 每个 gate 最近一次派发的状态，以及训练 manifest 中的正式标志；只有以 `overfit_failed` 结束的 gate 算作"未过门"；
  - 允许缺失的下游任务精确列出：该"臂 × 种子"的 train、check，以及两个 eval，状态为 `blocked_dependency`；
  - 主运行中其他所有任务都必须是 completed。
- 核对通过后，资格记录绑定实际采用的产物路径与摘要。
- **主运行产物的读取**：后备流水线中的本地任务用显式的 `--main-run` 路径读取主运行产物。`{job:...}` 只引用后备流水线自身的依赖。
- **分析与报告**：按资格记录选取实际存在的评估目录。
- **四个 gate 全部失败时**仍要产出"不推荐"的报告。`report.py` 至少需要一个评估目录，此时显式使用已经核对过的 C4 冻结评估 `eval_slot0_mcs22_{seed}`。
- **后备的 worker 清单**：后备只用控制节点，显式传入 `--workers .cache/workers.controller-only.toml`。

### 失败并存时的恢复规则

普通 `resume` 会重置所有可重试的状态，包括 `overfit_failed` 和 `blocked_dependency`，并沿用原运行的 worker 列表。因此：

- **只有基础设施故障**（超时、崩溃、产物拉回失败）、没有任何 `overfit_failed` 时：可以用普通 `resume`。
- **只要出现任何 `overfit_failed`**：禁止对 `c5_formal` 使用普通 `resume`。
  - 如果同时还有基础设施故障，就停下，停下报告，不做判定；
  - 如果只有 gate 失败，就按上节启动后备。
- **测试**至少覆盖以下三种情形：
  - 非有限且没有权重；
  - 四个 gate 全部失败；
  - gate 失败与基础设施故障并存，此时资格核对必须拒绝。

### worker 清单与排程

- **能用远程节点的条件**：正式运行在 2026-12-07 12:00 UTC 前开始，且启动前 `ssh -O check` 通过。此时用默认的 `configs/workers.local.toml`。
  - 训练任务 `local_only = false`，评估任务 `local_only = true`。
  - 完成条件：远程训练的 check 产物在 16:30 UTC 前成功拉回。
  - 拉回前远程连接就过期的话，停下，等待重新建立连接；不改用其他方式。
- **否则**，主运行显式传入 `--workers .cache/workers.controller-only.toml`。
- **排程估算**：先用冒烟（正式 batch、16 帧前缀）的耗时重新估计本地评估尾段，8 个评估任务各自重复跑参照列；正式启动前把估算写进 RUNLOG。

## v4 修订（处理第 3 轮审查意见；与前文冲突时以此为准）

### gate 后备的资格条件（替换 v3 的对应条款）

- **主运行状态**：`c5_formal` 的 `state.json` 必须满足：
  - `formal = true`、`smoke = false`；
  - 运行以 `failed` 终止，没有 running 或 pending 的任务；
  - 至少一个 gate 为 `overfit_failed`。
- **gate 的身份**：gate 的训练 manifest 按定义写 `formal_training = false`，所以正式身份从主运行的 `state.json` 判断。对每个失败的 gate 核对：
  - 按当前 `dispatch` 读取 worker 状态与 gate manifest；
  - manifest 中 `options.overfit = true`、`status = overfit_failed`、`overfit_passed = false`；
  - 臂、种子和训练签名都与 C5 配置一致。
- **允许被阻断的任务**（状态为 `blocked_dependency`），精确限定为：
  - 失败 gate 所在"臂 × 种子"的 train、check 和两个 eval；
  - 主运行的 `analyze_c5` 和 `report`。
- 除上述任务外，主运行中所有任务都必须是 completed。
- **测试**使用与冻结 C4 gate 相同的真实 manifest 形状，覆盖三种情形：
  - 单个 gate 失败；
  - 四个 gate 全部失败；
  - gate 失败与基础设施故障并存，此时资格核对必须拒绝。

### 报告入口

- 后备使用 C5 自己的薄入口：读取资格记录，把核对过的评估目录动态交给 `build_report()`。四个 gate 全部失败时，交给它的是 C4 的 slot 0 冻结评估。
- C5 的分析目录要发布 `status = completed`、`topology = u2r4` 和 `README.md`，以满足报告对分析目录的约定。
- 主运行的报告也走这个入口。

### 采纳的建议

- **非有限训练的记录**：评估只跑参照列时，把缺失原因、臂、种子、slot 和训练检查摘要写入评估的 `identity.columns`。分析同时核对对应的训练检查记录。
- **冒烟耗时**：重新估算评估尾段时，把每个任务的固定开销（读取并校验整份 1,024 帧分片）与逐帧吞吐分开计算。
- **远程预检**：使用 controller 实际配置的 `ControlPath` 和端口。
