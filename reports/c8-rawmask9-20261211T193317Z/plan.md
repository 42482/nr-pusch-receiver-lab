# C8 方案：MCS 9 两 UE B1-mob、B1-turbo 改用 raw-LS 并对导频 IQ 置零（v1，2026-12-10）

## 背景

- **C6**（`reports/c6-mask9-20261207T170642Z/`）：插值 LS 加 y 导频 RE 置零后，B1-mob（G1）和 B1-turbo（G2）都与时隙无关，但在 slot 0 上有代价。`c2` TDL-A x10：
  - G1 − B1-mob：+0.23 / +0.09 dB，判为"时隙不变、有代价"；
  - G2@3 − b1t@3：+0.07 / +0.08 dB，判为"时隙不变、代价未定"。
  - 高速保持、反馈增益和移动性收益都保留了。
- **C7**（`reports/c7-rawmask9-20261209T071729Z/`）：B1-MU 改用 raw-LS 加置零（H0）后判为"无代价替代"，TDL-C 保持且种子稳定。
  - 置零时 raw-LS 比插值 LS 好 0.09–0.23 dB；
  - 给定 raw-LS，置零没有可分辨的代价。
- **目的**：把 raw-LS 加置零推广到 B1-mob 和 B1-turbo，使 MCS 9 的多用户 B1 系列统一用同一种输入。
- 本阶段于 2026-12-10 获批。

## 研究问题

- **Q1（时隙不变性）**：J1、J2 在 slot 7 上与 slot 0 是否观测等效？
- **Q2（相对原版的代价）**：slot 0 上 J − X 有无损失？覆盖 TDL-A、TDL-C300 和高速场景，B1-turbo 三轮都看。
- **Q3（相对插值版）**：J − G：置零条件下，raw-LS 是否在 B1-mob、B1-turbo 上也优于插值 LS？
- **Q4（采用与统一输入）**：逐个家族判定是否以 J 取代原版，并按预设映射给出 MCS 9 多用户 B1 系列的统一输入结论。

## 实验臂

| 臂 | 定义 | 原版对照 X | 插值置零对照 G |
| --- | --- | --- | --- |
| J1 | `configs/experiments/c6/g1.toml` 加 `input_features = "raw-ls"`，label `c8_j1_u2r4` | B1-mob（`b1mob`） | G1（`c6_formal`） |
| J2 | `configs/experiments/c6/g2.toml` 加 `input_features = "raw-ls"`，label `c8_j2_u2r4`，输出 j2@1–@3 | B1-turbo（b1t@1–@3） | G2@1–@3（`c6_formal`） |

- J1/J2 与 G1/G2 只差输入方式；训练坐标、步数（4 万）、种子（42、43）、过拟合门、反馈约定（3 轮，冷启动 BP20，BP 不参与求导，三轮 BCE 取平均）都相同。
- 参数量与 G1/G2 相同（494,980 / 498,436）。
- 另用 C7 的 H0（`c7_formal`）作描述性参照：J1 − H0 表示移动性训练在 raw-LS 加置零下的代价与收益。

## 代码改动

1. **`config/schema.py`**：允许 `feedback_rounds = 3` 与 `input_features = "raw-ls"` 同时使用（仍要求 layout v2）。其他非默认输入（`cdm-ls`、`pilot-symbols`、`y-only`）与反馈同时使用仍然报错。
2. **`receivers/neural.py` 的 `turbo_rounds`**：改为通过 `_outer_channel_estimate` 取信道估计。`ls` 输入时行为逐字节不变；`raw-ls` 时不计算插值 LS，结果中的 `h`、`err` 为 None（与非 turbo 的 raw-LS B1 一致）。核对评估器、训练器和诊断对 turbo 结果中 `h = None` 的处理。
3. **测试**：
   - 默认 B1-turbo（`ls`）的特征、配置、签名哈希和历史 checkpoint 加载都不变；
   - raw-LS 加置零的 B1-turbo：y 通道在导频 RE 上为 0；LS 通道为 raw-LS；反馈通道在非数据 RE 上为 0；
   - J2 的 checkpoint 存取后开关保留，用 `pilot_override` 加载成功；
   - schema 对其他非默认输入加反馈仍报错。
- J2 的训练不稳定处理沿用 C6 为置零 B1-turbo 加的 `TrainingInstability` 路径（验证阶段非有限的 LLR、APP、BCE）。

## 评估

所有评估用 `--stop fixed --per-frame`，batch 16，`local_only = true`。每个任务的第一列是参考接收机，与冻结结果逐帧硬核对。三种数据角色与 C6 完全相同：

| 角色 | 测试集 | 点 | 参考列 | X 的冻结来源 | G 的冻结来源 |
| --- | --- | --- | --- | --- | --- |
| `b` | `b_u2r4_test`，slot 0 | 33 个 TDL-A 点 | `ls-lmmse`（与 `c4_formal/eval_slot0_u2r4_{seed}` 核对） | `c4_formal/eval_slot0_u2r4_{seed}` | `c6_formal/eval_g{1,2}_b_{seed}` |
| `pilot7` | `c3_pilot_u2r4_test`，slot 7 | 33 个 TDL-A 点 | `ls-lmmse`（与 `c4_formal/eval_slot7_u2r4_{seed}` 核对） | `c4_formal/eval_slot7_u2r4_{seed}` | `c6_formal/eval_g{1,2}_pilot7_{seed}` |
| `c2` | `c2_u2r4_test`，slot 0 | 与 C6 相同的 84 点 | `b0`（与 `c2_formal/eval_u2r4_base` 核对） | `c2_formal/eval_u2r4_{seed}_neural` | `c6_formal/eval_g{1,2}_c2_{seed}` |

- H0 的冻结来源：`c7_formal/eval_h0_c2_{seed}`（只用于 `c2` 上的描述性 J1 − H0）。
- 任务拆分：臂 × 种子 × 角色，共 12 个评估任务；一个臂失败不阻断另一个臂。

## 分析口径（沿用 C4–C7）

- **δ = 0.1 dB**，整帧配对 bootstrap，B = 2000，rng 种子 20261210，两个种子分别报告；分类直接调用 C4 的 `classify`。
- **指标**：TDL-A、TDL-C300 主报 x10；TDL-A 另报 0–4 dB 窗口 BLER；高速场景（`tdl-a-fast`、Double-TDL）主报 6–10 dB 九点窗口 BLER（与 C2、C6 相同）。
- **曲线组装**：每组内各臂覆盖相同点集。

  | 组 | 点 | 臂 |
  | --- | --- | --- |
  | `b`（TDL-A） | 33 | J1、J2@1–3、B1-mob、b1t@1–3、G1、G2@1–3 |
  | `pilot7` | 33 | 同上 |
  | `c2` | 84 | 同上，加 H0 |

- **抽样**：每个种子单独抽样，种子顺序 42、43，每个种子内先 `b`+`pilot7` 共用一组配对抽样，再 `c2`。某个种子缺 J（经资格核对的 gate 失败，或已记录的无权重不稳定）时，仍照常抽样，冻结对照照常参与；该种子的 J 比较记为缺失。
- **预列比较**（每个种子分别计算；F ∈ {mob, turbo}，turbo 三轮都算）：

  | 编号 | 比较 | 数据 | 指标 | 分类 |
  | --- | --- | --- | --- | --- |
  | P1 | 时隙变化 J@7 − J@0 | `b`/`pilot7` | TDL-A x10（带 0–4 dB 窗口） | 是 |
  | P2 | 时隙差之差 (J@7 − J@0) − (X@7 − X@0) | `b`/`pilot7` | TDL-A x10 | 否 |
  | P3 | 代价 J − X | `c2` | TDL-A x10（分类）；TDL-C300 x10；两个高速窗口 | TDL-A 是 |
  | P4 | 跨时隙预算 J@7 − X@0 | `b`/`pilot7` | TDL-A x10 | 否 |
  | P5 | raw 对插值 J − G | `c2`（TDL-A 分类；TDL-C300、两个高速窗口描述）、`b`（TDL-A 分类） | 见左 | 两处 TDL-A 是 |
  | D1 | 反馈增益 J2@3 − J2@1 | `c2` | TDL-A、TDL-C300 x10，两个高速窗口 | 否 |
  | D2 | 完整设计 J2@3 − J1 | `c2` | 同上 | 否 |
  | D3 | 移动性训练 J1 − H0 | `c2` | 同上 | 否 |

- **只分类**：P1、P3 的 TDL-A、P5 两处的 TDL-A。只有 P1 传窗口。B1-turbo 的 P1/P3/P5 三轮都分类，采用判定只看第 3 轮。
- **截尾传播**：所有 x10 差用 `analyze_c3._contrast` 传播；`estimate_kind` 原样保留（`exact`、`censored`、`unavailable`）供分类使用；报告另据 `delta_lo/hi`、`ci_lo/hi` 标出界的形状；`differences.csv` 始终保留四个界的列，缺失行留空。"观测等效"要求两个种子的点差都未截尾。

## 采用规则与统一输入映射（先写死）

**每个家族的采用判定**：直接用 C6 的 `adoption()`，G 换成 J，turbo 以第 3 轮为准：
- 任一种子缺失、未过门或不稳定 → `unavailable`；
- P1 → 同 C6 的时隙分支；
- 代价：两个种子上 P3 TDL-A 与 P4 的上界都有限且 ≤ +0.1 dB → `no-cost replacement`；P3 或 P4 在某种子上下界 > +0.1 dB → `slot invariant with cost`；否则 `slot invariant, cost undetermined`。

**描述性标签**（不改变采用判定）：
- **高速保持**：两个种子上，P3 在 `tdl-a-fast` 和 Double-TDL 窗口上的 BLER 差（J − X，有符号）区间上界都 ≤ +0.005（与 C6 相同）。
- **TDL-C 保持**：两个种子上，P3 的 TDL-C300 x10 区间上界有限且 ≤ +0.1 dB；不成立时写作"未证实保持"并记录原因（超出、截尾或缺失）。
- **TDL-C 种子稳定**：J 两个种子的 `c2` TDL-C300 x10 都为 `kind == "exact"`，点估计相差 ≤ 0.3 dB。
- **反馈增益保留**（仅 turbo）：两个种子上，D1 的 TDL-A x10 区间上界 < 0。
- **P5 用词**：两处都判"改进" → "置零条件下，raw-LS 在两套 TDL-A 数据上优于插值 LS"；两处都判"观测等效" → "无可分辨差别"；其他 → "未定"。

**统一输入映射**（结论范围：(2,4) MCS 9、本训练分布、slot 7）：

| 条件 | 结论 |
| --- | --- |
| 两个家族都是 `no-cost replacement`，且都满足高速保持和 TDL-C 保持；turbo 满足反馈增益保留 | MCS 9 多用户 B1 系列统一用 raw-LS 加置零：B1-MU → H0，B1-mob → J1，B1-turbo → J2 作为新默认 |
| 两个家族都是 `no-cost replacement`，但有标签不满足 | 统一输入成立，相应家族在报告中标出风险（列出未满足的标签），提交决定是否采用 |
| 某个家族不是 `no-cost replacement`，但其 P5 TDL-A 两处都判"改进"或"观测等效" | 该家族的 J 是目前最好的时隙不变版本，但有代价或代价未定；提交决定 |
| 其他（时隙依赖仍在、未确立、无法判定，或 J 比 G 差） | 不采用，报告并排查 |

## 核对、绑定与失败处理

沿用 C6/C7：

- **冻结绑定**：每个种子绑定数据集、上表全部冻结评估（manifest、`metrics.json`、逐帧文件、列名）、原版与 G 的 checkpoint 身份（仅记录）、`c7_formal` 的 H0 评估，以及各运行的 `state.json`。
- **特征核对**（TDL-A 2 dB，64 帧，两个 slot）：
  - J 的 y 通道在导频 RE 上为 0；两个 slot 下置零后的 y、`scale2`、噪声通道逐字节相同；
  - 在每个 slot 内对同一份观测切换置零开关，截取除以 `scale` 前的 raw-LS，逐字节相同；
  - J2：第 1 轮的中性反馈两个 slot 逐字节相同；第 2、3 轮反馈有限，非数据 RE 上为 0。
- **训练不稳定**：J1 沿用 B1 的既有规则；J2 沿用 C6 的置零 B1-turbo 规则（非有限的验证 LLR、APP、BCE 记为 `TrainingInstability`；正式训练中验证 `mapper_bce` 非有限也走这条路径；训练完成但连续五次验证 BCE 高于此前最佳的 120% 时标为不稳定）。
- **gate 失败**：后备流水线 `c8_rawmask9_gate_fallback.toml`，运行目录 `results/runs/c8_fallback`。规则同 C7 v3–v5：
  - "主运行终止"指正式运行 `status=failed`，失败 gate 的下游及主分析、报告为 `blocked_dependency`，其余任务全部 `completed`；
  - 单个 gate 失败时保留其他结果；
  - 混合故障保留现场，停止科学判定并报告。
- **恢复**：
  - controller 运行时，gate 失败不触发任何操作，继续监控；
  - controller 退出后，核对 `state.json`，并按当前 `dispatch` 核对 worker 侧状态与产物 manifest；gate 结果无法确认时保留现场；
  - 只要存在 `overfit_failed`，禁止所有 `resume`；
  - 不存在时，`unknown` 任务逐个核实后才用 `resume --reset-unknown`；总期限已过时用 `--max-hours` 续预算。
- **冒烟**：每点 16 帧，坐标与 C6 相同。正常冒烟通过须满足：
  - 两个臂、两个种子都有可用权重；
  - 12 个评估都含 J 列，参考列 16 帧前缀与冻结结果一致；
  - P1–P5、D1–D3 的全部操作数都读到实际曲线；
  - 稀疏网格只做诊断，不做正式分类和采用判定。
  - 无权重、漏列、合法截尾由单元测试分别覆盖，漏列报错。
- **回归**：C4–C7 的生成检查逐字节通过；十份历史流水线 TOML 与 `216b9fa` 逐字节一致。

## 排程

- 只用控制节点，冒烟、正式、后备三个运行的 `start` 和预检都传 `--workers .cache/workers.controller-only.toml`；所有任务 `local_only = true`。
- J2 的两条链排在流水线最前面。
- 训练时长参照 C6：G2 约 4.4–4.5 小时，G1 约 1.3 小时。
  - 三张合格卡时：J2 两个种子并行，J1 在第三张卡上串行，训练约 4.5 小时，端到端约 6–7 小时；
  - 卡更少时相应延长；没有合格卡时等容量满足后再启动。
  - 这些都是基于启动快照的估算。
- GPU 为共享资源；控制器按显存空闲派发。

## 执行顺序

1. 方案审查。
2. 实现（新分支 `c8-rawmask9`，基于 `c7-rawmask9` 的 216b9fa）与审查；全量 CPU 测试、C4–C8 生成检查、ruff。
3. 冒烟 `results/runs/c8_smoke`。
4. 冻结提交号。
5. 正式运行 `results/runs/c8_formal`。
6. 报告 `reports/c8-rawmask9-<时间戳>/`，RESEARCH.md §3.17，更新 memory。
7. 只在本地提交；推送需要另行批准。

## v2 修订（第 1 轮修订；与前文冲突时以此为准）

### 逐家族决定与统一输入（替换"统一输入映射"表）

**先逐家族给出决定**（turbo 的采用判定和全部标签都取第 3 轮）。P5 两处（`c2`、`b`）的 TDL-A 分类记为 P5c、P5b。

| 家族决定 | 条件 |
| --- | --- |
| A "采用" | 采用状态为 `no-cost replacement`；高速保持；TDL-C 保持；turbo 还须"三轮较首轮有收益"；P5c、P5b 都不是 `degradation` 或 `strong degradation` |
| B "无代价，标签未满足" | 采用状态为 `no-cost replacement`；P5c、P5b 都不是退化；但 A 的某个标签不满足（列出未满足的标签） |
| C "相对 G 的候选" | 采用状态为 `slot invariant with cost` 或 `slot invariant, cost undetermined`；P5c、P5b 都不是退化 |
| D "不采用，排查" | 其他所有情况：`slot dependence remains`、两种 `slot invariance not established`、`unavailable`，或 P5c、P5b 任一处为退化 |

- P5 一处改进、一处观测等效，或一处为"种子间不一致""无法判定"，只要没有退化，都不阻止 A/B/C。
- **TDL-C 种子稳定只报告**，不进入任何门槛。

**再汇总统一输入**：
- 两个家族都是 A → "统一输入成立"：(2,4) MCS 9 的 B1-MU、B1-mob、B1-turbo 推荐配置分别为 `configs/experiments/c7/h0.toml`、`c8/j1.toml`、`c8/j2.toml`，作为后续实验（其他时隙、X410）的推荐配置；原有配置文件不改。
- 其他组合 → "统一输入待定"：逐家族列出决定、未满足的标签和 P3/P5 的大小，提交决定。一个家族 A、另一个家族 B/C/D 时，A 家族的 J 可单独作为该家族的推荐候选，同样提交决定。

### 臂到接收机的映射（补充"代码改动"）

- 预注册：`j1 → kind b1 → 列 j1`；`j2 → kind b1-turbo → 列 j2@1、j2@2、j2@3`。评估、候选读取、特征核对都共用这一份映射，不再沿用 C6 中写死的 `g2` 分支。
- slot 7 评估用 J 的训练 TOML（`configs/experiments/c8/j{1,2}.toml`）作 `pilot_source`。J2 按轮核对 `trajectory=j2`、`iteration=1/2/3`、同一权重 SHA 和 `0 → 7` override。

### 特征核对（替换 v1 中 J2 的特征条款）

在两个 slot 上对 J2 做真实的三轮前向，并挂钩截取：
- 归一化后的 raw-LS 通道；在同一份观测上切换置零开关时，除以 `scale` 前的 raw-LS 逐字节相同；
- 每轮反馈在非数据 RE 上为 0；第 1 轮中性反馈两个 slot 逐字节相同；第 2、3 轮有限；
- 插值信道估计器的调用次数为 0，三轮结果的 `h_hat`、`err_var` 都为 None。
J1 的特征核对同 C7（不含反馈）。

### 冻结绑定的点集与参考（补充"核对、绑定与失败处理"）

- **归档点集与分析点集分开**：
  - `c2_base` 和原版 `c2_formal/eval_u2r4_{seed}_neural` 各有 132 点：先验收完整归档，再显式选取 84 点（TDL-A、TDL-C300 各 33 点，`tdl-a-fast`、Double-TDL 各取 6–10 dB 的九点）；
  - G1/G2/H0 的 `c2` 归档直接按 84 点验收。
- **`c2` 的参考核对**：原版 `*_neural` 没有 `b0` 列，先与 `c2_base` 比帧序和输入、观测摘要；J、G、H0 的参考列都与 `c2_base/b0` 逐帧核对。
- **额外绑定**：`b_detect_formal/testset_u2r4`；`c3_formal/check_pilot_pairing` 及其源、目标数据摘要；H0 的 `c7_formal/h0_check_{seed}` 和评估记录中的权重 SHA。
- 跨 slot 只按 C3 配对凭证共享抽样；同 slot 的参考列才做逐帧字节核对。

### 分类、抽样与标签（补充"分析口径"和"采用规则"）

- **分类**：每个比较先输出两个种子的估计和区间，再把两个种子一起交给 C4 `classify`，每个比较只产生一个分类。只有 P1 传入完整的 0–4 dB 窗口。
- **抽样**：全程一个 `np.random.default_rng(20261210)`，按种子 42、43 的顺序，每个种子内先 `b`+`pilot7` 再 `c2`；缺臂时照常抽样。
- **代价规则的措辞**（与 C6 实现一致）：
  - "无代价替代"要求两个种子上 P3 TDL-A 和 P4 共四个 `ci_hi` 都有限且 ≤ +0.1 dB；
  - "有代价"指 P3 或 P4 中任一种子的 `ci_lo > +0.1 dB`。
- **高速保持**要求两个高速窗口都有完整的九点。
- **D1 的标签名**改为"三轮较首轮有收益"：两个种子上 D1 的 TDL-A x10 区间上界都 < 0。它只检验 J2 内部的迭代收益是否存在。
- **P2** 只报 x10（与 C7 一致）。
- **D2** 只在同一种子任一操作数合法缺失时留空。

### 失败处理（替换 v1 的"gate 失败"和"训练不稳定"条款）

- **gate 失败集合**按 `(arm, seed)` 锁定，预注册任意非空子集：单个、同一家族两个种子、跨家族、四个全失败。
  - 只有主运行终态、各 gate 当前 `dispatch`、worker 状态与 gate manifest 全部一致，且资格核对通过，才启动后备运行；
  - 四个全失败时，报告输入沿用两个种子的 C4 slot 0 冻结评估。
- **训练不稳定**分两类：
  - 记录为无权重（非有限损失或梯度、或 J2 验证阶段非有限的 LLR/APP/BCE）：该种子只发布参考列，相关比较留空；
  - 有权重但连续五次验证 BCE 都高于此前最佳的 120%：保留曲线，该家族采用判定为 `unavailable`。J2 用顶层 `mapper_bce`。
- 非 gate 的正式训练和冒烟训练都传 `--record-instability`。
- **验收用例**：无权重、漏列、纯 gate 失败、混合故障各有单元测试。

### 冒烟与排程（补充 v1）

- **冒烟**：
  - 逐任务核对完整的接收机列序，尤其每个 J2 任务的三轮；
  - 从冻结数据重算 16 帧前缀的两种摘要（输入、观测）；
  - 稀疏网格上的九点窗口标为"点集不足"，单点 BLER 只作诊断；
  - `--gate-smoke` 遇到 `overfit_failed` 也可能返回 0，所以冒烟验收直接检查四条训练链的权重和产物；正式的过拟合门由正式运行判定。
- **排程**：
  - controller 取启动快照中 `free_mib >= 8000` 的卡，按就绪任务顺序派发；
  - 6–7 小时是三卡估算；冒烟后按实际吞吐重算，并在冻结记录中写定总预算和单任务预算；
  - 恢复时，总期限用 `--max-hours`，单任务限额用 `--job-max-hours`。

### 措辞与范围

- **D3**（J1 − H0）是两套既定训练配置的描述性差值：二者除训练信道外，验证间隔和 `patience` 也不同。
- **结论范围**：slot 7 只验证了 TDL-A；TDL-C 和高速保持的证据都来自 slot 0。
- **"逐字节不变"的范围**：同一环境下，默认 `ls` B1-turbo 的三轮张量、序列化的模型配置、训练签名和旧 checkpoint 文件。新运行的源码来源记录会反映实现改动，这是预期的。

## v3 修订（第 2 轮修订；与前文冲突时以此为准）

### 后备资格的终态（补充 v2 的"失败处理"）

沿用 C7 的资格规则。controller 退出后，只有同时满足下列条件才启动后备运行：
- 正式主运行 `status=failed`；
- 失败集合里的 gate 都为 `overfit_failed`，各自的当前 `dispatch`、worker 状态和 gate manifest 一致；
- 这些链的下游任务以及主分析、报告为 `blocked_dependency`；
- 其余任务全部 `completed`。

任何额外故障（超时、OOM、校验失败、`unknown` 等），或当前 `dispatch` 无法确认时，保留现场，停止科学判定并报告。已通过 `check` 的无权重不稳定记录，按该 `(arm, seed)` 缺失处理，不算额外故障。

单元测试补两种情况：
- 一个 gate 失败，另一条链的评估超时：应判为混合故障；
- 一个 gate 失败，另一条链是合法的无权重不稳定：应通过资格核对。

### 三层时限（替换 v2 中恢复时限的说明）

| 时限 | 来源 | 恢复时如何延长 |
| --- | --- | --- |
| 总运行期限 | controller 的运行预算 | `resume --max-hours` |
| worker 单任务限额 | controller 的任务限额 | `resume --job-max-hours` |
| trainer 累计训练限额 | 训练配置 `max_hours = 12`，恢复时计入 checkpoint 已用时间 | 本阶段不延长 |

- G2 实测约 4.4 小时，离 12 小时很远。
- 如果某个训练耗尽 12 小时的累计限额，按训练失败处理并报告，不续跑。
- gate 命令保持资格核对期望的签名。

### J2 特征的逐轮预期值（补充 v2 的"特征核对"）

- 沿用 v1 的 y、`scale2`、噪声断言。
- **两个 slot、三轮前向**：把 embedding 实际收到的 LS 通道，与用该 slot 导频算出的 raw-LS 除以 `sqrt(scale2)` 的结果比对（浮点容差）。
- **首轮反馈**：数据 RE 上为 `[0, 0, 1]`，非数据 RE 上为 0。
- **默认 `ls` 的逐字节回归**跑真实的 `turbo_rounds`（同一环境下三轮的 LLR 和特征张量），不只调用 `_pilot_ls` 和 `v2_features`。

### 无权重与留空的落实（补充 v2）

- **非 gate 训练**传 `--record-instability`；随后的 `check` 保留 C6 的 `--allow-instability --stage-artifacts`，使参考列评估能继续。
- 只有受影响的 `(arm, seed)` 发布参考列；同种子的另一臂照常评估。
- **D2（以及所有预列行）的留空规则**：
  - 合法缺臂：保留预列行，标 `unavailable`，四个界留空；
  - 合法截尾：仅点差 `delta` 留空，保留界；
  - 冒烟网格不足：标为"点集不足"；
  - 正式运行中应有的列或点缺失：报错。

## 实现与操作注意

- 恢复前核对当前训练产物的 manifest 和累计耗时。若任一训练已耗尽 12 小时的累计限额，整次主运行都不再调用 `resume`：worker 超时与 trainer 预算耗尽都可能显示为 `budget_exhausted`，而 `resume` 会重置所有可重试任务，包括这条已耗尽的训练链。
