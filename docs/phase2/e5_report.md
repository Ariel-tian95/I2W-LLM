# E5 · E1a + crop 重排 + 属性提示词（零样本主结果）

> 运行：Kaggle T4，`i2w-e5-run`，2026-12-05
> 数据：FashionIQ val，6,016 查询 / 15,415 图
> 权重：`epoch_30.pt`，不训练、不碰 FashionIQ 三元组
> 口径：Top-100 重排序，不是全图库召回

## 1. 方法

```text
第一阶段（候选生成）
  图库：CLIP 全局 + 3 条水平带局部 token
  查询：官方 composed + 3 条带 q_local
  S_E1a = (1-λ)·cos(q_global,c_global) + λ·max_j max_k cos(q_local_j,c_local_k)
  λ = 0.25；取 Top-100

第二阶段（重排）
  S_crop = max(S_global, max_c cos(q_global, crop_c))     # 上/中/下 3 crop
  S_attr = max_p max_c cos(prompt_p, crop_c)              # 3 条 clean prompt
  S = (1-γ-δ)·S_E1a + γ·S_crop + δ·S_attr
  γ = 0.25, δ = 0.1
```

- 属性提示词：`a photo of a {category}, {cap1} and {cap2}` 及其两个单句版本。
- γ/δ 在 probe（偶数查询）上选，heldout（奇数查询）报告。
- 全图库 E1a 作为第一阶段；最终指标是 Top-100 内重排后的 R@K。

## 2. 全量结果

| 指标 | baseline | E5 | Δ |
| --- | --- | --- | --- |
| R@1 | 9.38 | 10.26 | +0.88 |
| R@5 | 21.53 | 23.01 | +1.48 |
| R@10 | 28.06 | **30.02** | **+1.96** |
| R@50 | 49.17 | **51.46** | **+2.29** |

（baseline 为配对分析里的加权平均；论文口径简单平均是 28.08 / 49.20。）

### heldout（未参与选参）

| 类别 | base R@10 | E5 R@10 | ΔR@10 | ΔR@50 |
| --- | --- | --- | --- | --- |
| dress | 22.82 | 25.00 | +2.18 | +2.18 |
| shirt | 29.93 | 31.70 | +1.77 | +1.37 |
| toptee | 30.71 | 32.45 | +1.73 | +1.22 |

三类全部提升，R@10 平均 +1.89。

## 3. 显著性

### McNemar（R@10）

| 类别 | 划分 | 错→对 | 对→错 | p |
| --- | --- | --- | --- | --- |
| dress | heldout | 39 | 17 | 0.0046 |
| dress | all | 77 | 39 | 0.00053 |
| shirt | heldout | 40 | 22 | 0.030 |
| shirt | all | 88 | 46 | 0.00036 |
| toptee | heldout | 32 | 15 | 0.019 |
| toptee | all | 74 | 36 | 0.00037 |

三类 heldout 都在 p < 0.05，全量都在 p < 0.001。

### Bootstrap 95% CI（heldout ΔR@10）

| 类别 | ΔR@10 | 95% CI |
| --- | --- | --- |
| dress | +2.18 | [+0.69, +3.67] |
| shirt | +1.77 | [+0.29, +3.34] |
| toptee | +1.73 | [+0.41, +3.06] |

三个 CI 都不含 0。

## 4. 属性子集

ΔR@10（E5 − baseline）：

| 属性 | dress | shirt | toptee | 平均 |
| --- | --- | --- | --- | --- |
| color | +1.91 | +2.47 | +2.53 | +2.31 |
| sleeve | +2.10 | +0.77 | +1.48 | +1.45 |
| length | +0.70 | +1.41 | +1.61 | +1.24 |
| fit | +3.08 | +0.00 | +0.64 | +1.24 |
| pattern | +2.59 | +3.03 | +1.46 | +2.36 |
| material | +3.39 | +0.00 | +0.00 | +1.13 |
| neckline | +4.23 | +3.27 | +2.30 | +3.27 |

所有属性平均为正；sleeve / length / fit 也有提升，但小于颜色/图案/领型。说明提升不是只靠颜色。

## 5. 结论

1. **零样本、训练-free 条件下，E5 达到 +1.96 R@10 / +2.29 R@50，且统计显著。**
2. 三个类别、三个 heldout CI 全部为正；不是单点或噪声。
3. 属性子集全部为正，形状属性也有提升，但幅度小于颜色/图案。
4. 关键不是单独改提示词，而是 **E1a 候选 + crop 重排 + 属性提示词** 三者叠加。
5. E5 明显优于 E1a（+0.90）和 E4（+0.55）；这是目前最好的零样本结果。

## 6. 局限

- **这是 Top-100 重排序**，不是全图库召回改进；R@100 天花板约 57–63。
- γ/δ 在 probe 上选，heldout 报告；配置空间 12 个，存在一定选择偏差，但邻近配置也大多为正。
- 属性标签是规则生成的，属性子集数字只作辅助。
- R@100 以内的目标才能被重排提上来；如果目标不在 Top-100，E5 无法救回。

## 7. 文件

- 指标：`results/e5/e5_out/e5_metrics.csv`
- 逐查询 rank：`results/e5/e5_out/ranks/`
- 分析：`results/e5/analysis/`
- 脚本：`experiments/e5_stack_rerank.py`、`experiments/analyze_e5.py`
- 日志：`results/e5_run_log.txt`
