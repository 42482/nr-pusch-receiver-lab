# 共享实验结果

| 报告 | 内容 |
| --- | --- |
| [2026-11-16](2026-11-16/README.md) | 两种子 B0/B1/B2 同观测比较，108 行计数、来源哈希、BLER 图与 G-ECCT 诊断 |
| [nrx-20261125T091237](nrx-20261125T091237/README.md) | B0/B1/B2/NRX-matched 四组比较，144 行计数、Wilson 区间、BER/BLER 图、配置与核验 |
| [nrx-integration](nrx-integration/README.md) | NRX 接入的环境、位序、预言机与续训验证 |
| [b1-ablation-20261201T130543Z](b1-ablation-20261201T130543Z/README.md) | B1 信道估计辅助损失 × 深度预注册消融：开发集选优、确认集判定（N）、逐帧配对区间 |

`results/` 是本地原始运行目录，不随 Git 分发。这里保留可直接查看的小型结果，
不上传环境目录、模型权重、原始数据、SSH 配置或认证信息。机器可读记录中的主机名、GPU UUID 与本地路径
以 `controller`、`worker`、`controller-gpu0`、`<worker-root>` 等中性标签代替，原始记录保留在各运行目录。报告中的命令与路径对应各自生成时的版本。
