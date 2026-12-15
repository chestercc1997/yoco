# YOCO 160M BF16 训练与下游结果

截至 2026-12-15，SWA 和 gRet 各有六组完成 40,000 步及八项全量零样本评测。各组使用固定 FineWeb-Edu sample-10BT、相同的样本顺序和 seed 42。序列长度为 2,048，每步处理 262,144 tokens。验证 loss 取第 40,000 步的 BF16 评估，训练 loss 取最后 200 步平均。下游宏平均按八项任务等权计算。[实际训练配置](configs/) · [完整数表](summary.csv) · [逐任务成绩和样本数](downstream.csv)

两种架构分别以各自的原版 YOCO Baseline 为 100%。训练效率是在第 39,801–40,000 步按相同 token 数配对，先逐步计算 `(组别训练 loss / Baseline 训练 loss)^(-1 / 0.057)`，再按步取平均并换算成百分比。[效率定义](../../docs/analysis/VERTIKV_TRAINING_EFFICIENCY.md)

原版 YOCO Baseline 用第 6 层输出生成共享 K/V。Shared A/B 让前 6 层共用一套 Norm 和 K/V Projection，Independent A/B 给每层各自一套。Native Baseline 直接用第 6 层的原生 K/V，Native A/B 对前 6 层各自的原生 K/V 加权。A 使用全局权重，B 使用按 token 计算的权重。

## 滑动窗口注意力（SWA）

| K/V 来源 | 方法 | 最终验证 loss ↓ | 相对原版 Baseline Δ | 末 200 步训练 loss ↓ | 训练效率 ↑ | 下游宏平均 ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Shared | Baseline | 3.21918 | — | 3.21519 | 100.00% | 42.45% |
| Independent | A | **3.18479** | −0.03439 | **3.18006** | **121.26%** | 42.99% |
| Independent | B | 3.18560 | −0.03358 | 3.18100 | 120.64% | 42.84% |
| Native | Baseline | 3.21902 | −0.00016 | 3.21466 | 100.29% | 42.43% |
| Native | A | 3.20760 | −0.01158 | 3.20315 | 106.81% | **43.41%** |
| Native | B | 3.20607 | −0.01311 | 3.20141 | 107.83% | 42.67% |

Independent A 的验证 loss 最低。Native A 的下游宏平均最高，比 Independent A 高 0.41 个百分点。SWA Shared A、B 已排队，当前仍缺与独立投影的同架构配对结果。

![SWA 六组 BF16 验证曲线](swa_validation_loss.png)

## 门控保留（gRet）

| K/V 来源 | 方法 | 最终验证 loss ↓ | 相对原版 Baseline Δ | 末 200 步训练 loss ↓ | 训练效率 ↑ | 下游宏平均 ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Shared | Baseline | 3.17045 | — | 3.16495 | 100.00% | 44.07% |
| Shared | A | **3.16636** | −0.00409 | **3.16161** | **101.87%** | **44.59%** |
| Shared | B | 3.16669 | −0.00376 | 3.16218 | 101.55% | 43.99% |
| Native | Baseline | 3.19442 | +0.02397 | 3.18945 | 87.35% | 42.15% |
| Native | A | 3.27304 | +0.10259 | 3.27051 | 56.25% | 40.44% |
| Native | B | 3.28271 | +0.11226 | 3.28089 | 53.21% | 40.64% |

Shared A 在已完成的 gRet 组里验证 loss 最低，下游宏平均最高。gRet 和 SWA 的 Self-Decoder 架构不同，比较投影方式时应使用同一架构内的结果。

![gRet 六组 BF16 验证曲线](gret_validation_loss.png)

## 逐步数据与可核验记录

- [480,000 条训练更新记录（压缩 CSV）](training_curves.csv.gz)
- [1,920 个 BF16 验证点](validation_curves.csv)
- [96 条全量下游评测成绩](downstream.csv)
- [各组完成时间、最终 checkpoint 和配置 SHA-256](provenance.json)
- [四批实验的冻结文件清单](frozen-files/)
