# 830M SWA / gRet 训练结果

六组均完成 40,000 步，最终 checkpoint 已通过 SHA-256 校验。最后一组 gRet Raw B 于北京时间 2026-12-07 10:08 完成并保存最终 checkpoint。六组共 48 次全量零样本评测于当天 10:30 核验结束。 [逐步数据与冻结配置](../../evaluation/830m_raw_kv_20261202)

| 架构 | 方法 | 最终验证 loss ↓ | 相对 Baseline Δ | 末 200 步训练 loss ↓ | VertiKV 效率提升 | 总训练用时 | 达到 Baseline 最终验证 loss 的用时差 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SWA | Baseline | 2.806927 | — | 2.782362 | 0.00% | 24:07:36 | — |
| SWA | Raw A | 2.798073 | −0.008854 | 2.773061 | +6.05% | 25:50:52 | **−12 分 56 秒** |
| SWA | Raw B | **2.794421** | **−0.012506** | **2.769067** | **+8.77%** | 26:32:25 | −4 分 21 秒 |
| gRet | Baseline | 2.776586 | — | 2.747098 | 0.00% | 28:27:29 | — |
| gRet | Raw A | 2.757185 | −0.019401 | 2.725133 | +15.13% | 30:24:50 | **−2 小时 25 分 13 秒** |
| gRet | Raw B | **2.753612** | **−0.022975** | **2.721476** | **+17.88%** | 31:04:21 | −2 小时 14 分 39 秒 |

Raw B 在两种架构上都取得最低的最终验证 loss 和最高的 VertiKV 效率。Raw A 在两种架构上都最快达到各自 Baseline 的最终验证 loss。总用时从正式训练启动计至最终 checkpoint 写盘。达标用时取每 250 步一次的验证中首次达到同架构 Baseline 最终 loss 的时间。VertiKV 效率按第 39,801–40,000 步的训练 loss 逐步对齐，以同架构 Baseline 为零增幅参照。 [汇总 CSV](../../evaluation/830m_raw_kv_20261202/summary.csv) · [效率计算口径](../analysis/VERTIKV_TRAINING_EFFICIENCY.md)

## 八项全量零样本评测

每个任务在同架构三组间使用同一题集和评测配置。宏平均对八项任务等权，结果来自单个训练 seed。 [SWA 逐任务成绩](../../evaluation/830m_raw_kv_20261202/downstream_swa.csv) · [gRet 逐任务成绩](../../evaluation/830m_raw_kv_20261202/downstream_gret.csv)

| 架构 | Baseline | Raw A | Raw B |
| --- | ---: | ---: | ---: |
| SWA | 44.41% | **46.94%（+2.53 pp）** | 46.75%（+2.34 pp） |
| gRet | 47.97% | **48.66%（+0.69 pp）** | 46.87%（−1.09 pp） |

Raw A 在两种架构上都取得最高宏平均。gRet Raw B 相对 Baseline 的下游差距主要来自 ARC-Easy 和 ARC-Challenge，分别低约 4.50 和 3.50 个百分点，SciQ 高 3.10 个百分点。验证 loss 与下游平均分分别支持不同的模型选择。

## 训练配置与数值记录

六组使用 24 层、宽度 1536、FFN 4608、独立输入与输出权重、固定版 FineWeb-Edu、FP16 混合精度、每步 262,144 tokens 和 seed 42。A/B 聚合前 12 层，同一架构三组的模型主干、训练配方、数据与执行选项相同。gRet 三组启用确定性算法和 `ddp_find_unused_parameters`，训练进程设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8`。两条 Baseline 与 A/B 的训练代码均来自 `9c2a695`。 [六份实际配置](../../evaluation/830m_raw_kv_20261202/configs) · [冻结代码版本](https://github.com/chestercc1997/yoco/tree/9c2a6957c8b425af1b6721eba40d4e1b0d8a73f0)

六组从第 0 步连续训练至 40,000 步，训练和验证 loss 有限。共记录 38 次 AMP 梯度溢出，其中 gRet Raw B 有 6 次，均在降低 loss scale 后用同一步数据重试成功。八卡日志未记录非有限前向或 checkpoint 恢复。 [逐步训练 CSV（gzip）](../../evaluation/830m_raw_kv_20261202/training_curves.csv.gz) · [验证曲线 CSV](../../evaluation/830m_raw_kv_20261202/validation_curves.csv) · [AMP 重试 CSV](../../evaluation/830m_raw_kv_20261202/amp_overflows.csv)
