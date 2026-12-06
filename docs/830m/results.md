# 830M SWA / gRet 训练结果

北京时间 2026-12-06 09:36 快照。两条新版 Baseline、SWA A/B 和 gRet A 已跑满 40,000 步。gRet B 正在训练，随后评测 gRet 的三组最终 checkpoint。 [逐步数据与冻结配置](../../evaluation/830m_raw_kv_20261202)

| 架构 | 方法 | 更新步数 | 最终验证 loss | 相对 Baseline Δ | 末 200 步训练 loss | VertiKV 效率提升 | 总训练用时 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SWA | Baseline | 40,000 | 2.806927 | — | 2.782362 | 0.00% | 24:07:36 |
| SWA | Raw A | 40,000 | 2.798073 | −0.008854 | 2.773061 | +6.05% | 25:50:52 |
| SWA | Raw B | 40,000 | **2.794421** | **−0.012506** | **2.769067** | **+8.77%** | 26:32:25 |
| gRet | Baseline | 40,000 | 2.776586 | — | 2.747098 | 0.00% | 28:27:29 |
| gRet | Raw A | 40,000 | 2.757185 | −0.019401 | 2.725133 | +15.13% | 30:24:50 |
| gRet | Raw B | 8,478 | 训练中 | — | — | — | 已跑 6:32:45 |

总用时从正式训练启动计至最终 checkpoint 写盘，进行中组计至最后一次成功更新。VertiKV 效率按第 39,801–40,000 步的训练 loss 逐步对齐，以同架构 Baseline 为零增幅参照。gRet A 首次在第 34,250 步达到 gRet Baseline 的最终验证 loss，比该 Baseline 早 **2 小时 25 分 13 秒**。 [汇总 CSV](../../evaluation/830m_raw_kv_20261202/summary.csv) · [效率计算口径](../analysis/VERTIKV_TRAINING_EFFICIENCY.md)

SWA 三组的八项全量零样本宏平均为 **44.41% / 46.94% / 46.75%**（Baseline / A / B）。A 和 B 分别比 Baseline 高 **2.53** 和 **2.34** 个百分点。每个任务在三组之间使用同一题集和评测配置。 [逐任务成绩](../../evaluation/830m_raw_kv_20261202/downstream_swa.csv)

六组使用 24 层、宽度 1536、FFN 4608、独立输入与输出权重、固定版 FineWeb-Edu、FP16 混合精度、每步 262,144 tokens 和 seed 42。A/B 聚合前 12 层，同一架构三组的模型主干、训练配方、数据与执行选项相同。gRet 三组启用确定性算法和 `ddp_find_unused_parameters`，训练进程设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8`。两条 Baseline 与 A/B 的训练代码均来自 `9c2a695`。 [六份实际配置](../../evaluation/830m_raw_kv_20261202/configs) · [冻结代码版本](https://github.com/chestercc1997/yoco/tree/9c2a6957c8b425af1b6721eba40d4e1b0d8a73f0)

快照中已记录的成功更新均连续，训练和验证 loss 有限。五条已完成的曲线共记录 32 次 AMP 梯度溢出，均经降 scale 和原步重试后继续。六组的八卡日志均只记录一次从第 0 步启动，无非有限前向或 checkpoint 恢复。 [逐步训练 CSV（gzip）](../../evaluation/830m_raw_kv_20261202/training_curves.csv.gz) · [验证曲线 CSV](../../evaluation/830m_raw_kv_20261202/validation_curves.csv) · [AMP 重试 CSV](../../evaluation/830m_raw_kv_20261202/amp_overflows.csv)
