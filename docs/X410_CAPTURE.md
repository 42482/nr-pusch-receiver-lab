# X410 有线回环采数流程

单台 X410、单通道：TX/RX0 经固定衰减接到同一通道的 RX1，同一个 `MultiUSRP` 定时发射一段多帧 burst 并同时采集。
波形和标签由本项目的发射机生成，接收端直接复用 B0/B1/B2 接收机。

流程分三段，只有第二段需要在 X410 主机上运行：

1. 项目环境中 `generate`：生成波形包（发射 IQ、标签、参数、两个采集脚本）。
2. X410 主机上 `x410_uhd.py`：`probe`（不发射）→ `capture`（发射并采集），就地给出同步与信噪比检查。
3. 项目环境中 `decode`：同步、解调、B0（可选神经接收机）解码，输出 BLER/BER/EVM。

X410 主机只需要 Python ≥ 3.7、numpy 和 UHD Python 绑定，不需要 PyTorch 或 Sionna。

## 波形

| 参数 | 值 |
| --- | --- |
| 采样率 | 3.84 MS/s（245.76 MHz ÷ 64，整数抽取） |
| FFT / CP | 256 点；CP 20（每 0.5 ms 首符号）/ 18 样本，即 3GPP 正常 CP |
| PUSCH 网格 | 4 PRB、48 子载波、MCS 9、TB 848 比特，与 `configs/system/pusch_4prb_mcs9.toml` 相同 |
| 子载波位置 | 整体偏离 DC +480 kHz（32 个 bin），占 120–840 kHz，避开本振泄漏和接收 DC 校正 |
| 每帧 | 2×256 样本前导（带限 QPSK，两半相同；帧 0 用另一段标记前导）+ 1 ms slot = 4352 样本（1.133 ms） |
| 幅度 | 默认 RMS −20 dBFS，峰值约 0.37 FS |
| 默认帧数 | 200（约 227 ms）；BLER 曲线建议 1000 帧/点；训练集分段，见第 7 节 |

前导只用于定时、频偏和增益估计，不属于 NR 信号。同一设备的收发共用时钟、采样锁定，
因此帧 k 恰好位于帧 0 之后 k×4352 个样本。解码按这一梳状结构定位所有帧，帧号即 burst 中的位置。
帧 0 的标记前导、半帧以内的搜索窗和首尾外侧无前导的检查共同保证不会把整帧错配到别的标签上。
频偏按单设备共用参考时钟设计：两半前导的无歧义范围约 ±7.5 kHz，超过 2 kHz 即告警。

## 0. X410 主机准备

```bash
python3 -c "import uhd, numpy; print(uhd.get_version_string(), numpy.__version__)"
uhd_find_devices
uhd_usrp_probe --args "addr=<X410 地址>"
```

`uhd_usrp_probe` 报 FPGA 镜像与 UHD 版本不兼容时，先按提示更新镜像，再继续。
默认 3.84 MS/s 需要带 DUC/DDC 的镜像（`X4_200` 或 `UC_200`），主时钟 245.76 MHz；250 MHz 主时钟得不到精确的
3.84 MS/s，`CG_400` 镜像没有 DUC/DDC。
记录 UHD 版本、镜像版本和设备序列号；`capture` 也会把它们写进每次采集的 `capture.json`。

## 1. 射频连接（不发射时操作）

- 通道 0：**TX/RX0 → 衰减器与线缆 → RX1**。总衰减（含线缆）**实测 ≥ 40 dB**，衰减器的功率等级要高于 TX 最大输出。
- 禁止无衰减直连。`capture` 要求 `--attenuation-db` 填实测值，低于 40 dB 时拒绝运行。
- 记下衰减器型号、线缆和频点，采集时写进 `--note`。

## 2. 生成波形包（项目环境）

```bash
./.conda/fm-receiver/bin/python scripts/x410_capture.py generate \
    --output results/x410/<批次>/bundle --frames 200
```

输出目录 `bundle/` 包含 `tx_burst.npy`、`preamble.npy`、`marker.npy`、`labels.npz`、`waveform.json`、`system.toml`、
`x410_dsp.py`、`x410_uhd.py`。`probe --bundle` 和 `capture` 在接触设备前校验这些文件。生成时会检查系统参数与波形布局一致，并检查理想波形能逐点解回发射网格。把整个目录拷到 X410 主机，例如
`scp -r results/x410/<批次>/bundle <X410 主机>:~/x410/`。

不接硬件也可以先走一遍全流程：

```bash
./.conda/fm-receiver/bin/python scripts/x410_capture.py selftest --bundle <bundle> --output <sim> --es-n0-db 25
./.conda/fm-receiver/bin/python scripts/x410_capture.py decode --bundle <bundle> --capture <sim> --output <dec>
```

## 3. 探测（X410 主机，不发射）

```bash
cd ~/x410/bundle
python3 x410_uhd.py probe --device "addr=<X410 地址>" --bundle . --output probe.json
```

确认：`rate_check.exact` 为 True、`master_clock_rate_hz` 为 245.76e6、`tx_antennas` 含 TX/RX0、`rx_antennas` 含 RX1、
传感器显示 LO 已锁定。打印 `RATE MISMATCH` 时，在 `--device` 中加 `master_clock_rate=245.76e6` 后重新探测；
仍不行则检查 FPGA 镜像。UHD 初始化时设备可能用内部回环做射频数据转换器自校准，这不是本工具的发射。

## 4. 首次采集（X410 主机，从低增益开始）

```bash
python3 x410_uhd.py capture --bundle . --device "addr=<X410 地址>" --freq 2.4e9 \
    --tx-gain 0 --rx-gain 10 --attenuation-db <实测值> --output cap_001 --note "<衰减器、线缆>"
```

频点按实验室规定选择。每次采集结束会打印一行，例如
`[capture] tx_gain=0 dB status=ok EsN0~23.4 dB peak=0.12 FS usable=200/200 events=0`，有问题时行尾列出原因。

- `status=ok`：同步可信、无流事件、未削顶、全部帧可用。
- `status=check`：同步可信但有问题（流事件、削顶风险、频偏超过 2 kHz、断点后的帧不可用），看行尾原因。
- `status=sync_failed`：找不到高于噪声底的前导梳、找不到帧 0 标记、前导梳偏离预定位置，或前导能量集中在
  少数子载波（单音、杂散而非 burst）。
- 退出码：扫描因流事件中止为 2；否则有 `ok` 为 0，只有 `check` 为 1，全部失败为 3。

接收在第一个断点（溢出、错误、时间戳不连续）处停止，不拼接后续样本；扫增益时出现任何流事件即停止后续档位。

| 现象 | 处理 |
| --- | --- |
| `status=sync_failed`，或 `EsN0` 低于 5 dB | 先升 RX 增益（每次 +10 dB），再升 TX 增益；每次换新的 `--output` |
| `peak` 高于 0.8 FS（会提示削顶风险） | 降 RX 增益 |
| `events` 非 0：`rx_overflow`、`tx_underflow`、`tx_no_burst_ack` 等 | 主机或网络跟不上，重采；反复出现时减少帧数或检查网口 |
| `status=ok` 且 `EsN0` 在 20–30 dB | 链路正常，进入第 5 步 |

`EsN0` 是每个资源元素的信噪比估计（前导功率 ÷ burst 前静默段的噪声），口径与仿真的 Es/N0 相同。

## 5. 解码（项目环境）

```bash
scp -r <X410 主机>:~/x410/bundle/cap_001 results/x410/<批次>/
./.conda/fm-receiver/bin/python scripts/x410_capture.py decode --bundle results/x410/<批次>/bundle \
    --capture results/x410/<批次>/cap_001 --output results/x410/<批次>/dec_001
```

输出 `report.json`、`per_frame.csv`、`observations.npz`（接收机输入 `y`、`no`、帧号、可用标记），并打印一行汇总：

- `usable`：第一个接收断点之前的帧数。帧是否可用只看采集事件，不按单帧前导强弱剔除，避免低估 BLER。
- `status`：`ok` 才给出 BLER；`sync_failed`、`label_misaligned`（接收网格与对应发射网格不相关）、
  `refused_tx_events`（发射端出现欠载等，缺口位置未知）时不输出 BLER，`observations.npz` 中全部标为不可用。
- `EsN0est` 与 `EVMsc`：前者是前导相干估计（报告中另有按每子载波功率的 `es_n0_db_power`），
  后者用发射真值按子载波均衡后的信噪比，只作诊断。两者相差较大，说明有静默段测不到的
  发射端失真（相噪、非线性）。`EVMflat` 未均衡，包含线缆和滤波器的频率响应。
- `b0=`：B0 的 BLER（按 TB 比特比较）；`crc_failures` 和 `crc_pass_with_bit_errors` 另列。

参照：AWGN 仿真中 B0 的 BLER 在 Es/N0 = 4 dB 约 0.6、5 dB 约 0.01、6 dB 为 0。高信噪比采集上 B0 应全部正确。
加入神经接收机：`--receiver b1=b1:<checkpoint>`、`--receiver b2=b2:<checkpoint>`，可重复。

## 6. 信噪比扫描

```bash
python3 x410_uhd.py capture --bundle . --device "addr=<X410 地址>" --freq 2.4e9 \
    --tx-gain 0,3,6,9,12,15 --rx-gain <第 4 步定下的值> --attenuation-db <实测值> --output sweep_001
```

每个 TX 增益一个子目录，RX 峰值超过 0.8 FS 时自动停止后续更高的增益。解码时 `--capture` 指向 `sweep_001`，
会逐个解码并打印汇总表。BLER 曲线要覆盖 Es/N0 约 2–10 dB，用 `--frames 1000` 重新生成波形包。

## 7. 训练数据集（分段采集）

训练需要几万帧，单个 burst 不可行：50000 帧连续发射约 57 s，TX 文件约 1.7 GB，期间任何一次欠载都会让整段帧
无法对应标签。数据集把一条连续的载荷流切成等长的段，每段是一个普通波形包，帧号全局连续。

```bash
./.conda/fm-receiver/bin/python scripts/x410_capture.py generate \
    --output results/x410/<批次>/dataset_f50000 --frames 50000 --frames-per-burst 1000
```

- 指定 `--frames-per-burst` 且 `--frames` 更大时输出数据集，帧数必须是段长的整数倍；不指定时始终生成单个波形包（超过 2000 帧会提示改用分段）。
- 目录内容：`dataset.json`（清单与各段 SHA256）、`labels.npz`（全部 `tb_bits`、`mapper_bits`，`frame_ids` 为 0…N−1，
  `part` 为段号）、`system.toml`、两个采集脚本，以及 `part_000/ … part_049/`。每段是 1000 帧的普通波形包，
  其 `labels.npz` 用全局帧号并带 `tx_grid`。
- 载荷由一个种子连续生成，数据集默认种子 42000，单个波形包默认 41000。生成时只检查本次生成的 TB 互不相同：分别生成训练、验证、测试集时，每个都要显式给不同的 `--seed`，否则会复用同一批载荷。
- 每段 burst 1.135 s，50 段共约 57 s 发射；目录约 2 GB，整个拷到 X410 主机。
- 不接硬件时 `selftest --bundle <数据集>` 按段生成仿真采集，`decode` 用法与下面相同。

采集只用一个 TX 增益。先用单个波形包按第 4、6 步定好增益，再采数据集：

```bash
cd ~/x410/dataset_f50000
python3 x410_uhd.py capture --bundle . --device "addr=<X410 地址>" --freq 2.4e9 \
    --tx-gain <第 6 步定下的值> --rx-gain <值> --attenuation-db <实测值> --output cap_train_001 --note "<衰减器、线缆>"
```

- 逐段采集，每段打印一行状态，结果写到 `cap_train_001/part_XXX/`，本次设置记录在 `session.json`。
- 任何一段不是 `status=ok`（流事件、削顶、同步失败等）就停止，退出码为 2（流事件）或 1。排除原因后，在原命令后加
  `--resume` 续采：通过校验的段（现场检查为 ok、属于本段波形、属于本次会话、IQ 哈希一致）保留，其余改名为
  `part_XXX.failedN` 后重采。`--resume` 的设置必须与 `session.json` 一致，否则拒绝运行；每段记录会话 ID，
  解码只合并本次会话的段，避免同一份采集混入两种链路条件。采集期间目录里有 `capture.lock`，防止两个进程同时写。
- 另一个信噪比用新的 `--output` 重新采一遍，同一份载荷可以在多个信噪比下复用。
- X410 主机磁盘：每段原始 IQ 约 36 MB，50 段约 1.8 GB。

解码（项目环境）：

```bash
./.conda/fm-receiver/bin/python scripts/x410_capture.py decode --bundle results/x410/<批次>/dataset_f50000 \
    --capture results/x410/<批次>/cap_train_001 --output results/x410/<批次>/dec_train_001
```

每段的报告写在 `part_XXX/` 下。根目录的 `observations.npz` 合并全部帧：`y` 为 [N, 14, 48]，另有 `no`、`frame_ids`、
`part` 和 `usable`；未采集或被拒绝的段 `usable` 为假。`summary.json` 给出各段状态以及总 BLER 和 BER。
训练时按 `frame_ids` 与数据集的 `labels.npz` 对齐，只用 `usable` 为真的帧。

## 8. 数据记录

- 每次采集目录包含原始 IQ（`rx_iq.npy`）和 `capture.json`：请求值与回读值、设备与版本信息、定时、事件、就地检查结果。
  不要修改其中的文件；解码会核对 IQ 与波形包的 SHA256。
- 波形包与它的采集放在同一批次目录下。`results/` 不进 git。
- 训练、验证、测试数据按载荷和采集批次分开。

## 已知限制

- 帧定位依赖同一设备收发采样锁定，不适用于两台设备或空口。
- 噪声方差取自 burst 前的静默段，不含发射端噪声；按前导估计的复增益把信道平均幅度归一到 1，相位逐帧去除。
- `--lo-offset` 未在 X410 上验证，默认不用；当前靠数字偏移避开 DC。
