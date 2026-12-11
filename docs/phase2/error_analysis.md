# Phase 2 · 属性级错误分析

> 数据：FashionIQ val，6,016 查询
> 基线：`epoch_30.pt`，Avg R@10 28.08 / R@50 49.20
> 标签：`experiments/build_diagnostic_queries.py` 的规则标注
> 注意：这里衡量的是“属性相关查询的检索成功率”，**不是“属性是否正确”**。

## 1. 方法

- 每条 val 查询用关键词规则打属性标签：color / sleeve / length / fit / pattern / material / neckline。
- 一条查询可以命中多个属性；统计时按多标签分别计入。
- 对每个属性子集，用基线保存的 `target_ranks.npy` 算 R@K；不重新跑检索。
- 规则标注会过度覆盖颜色（`darker/lighter/颜色名`很常见），所以“颜色子集”很大；不要把它当成人工 ground truth。

## 2. 三类结果

### dress

| 子集 | 查询数 | R@10 | R@50 |
| --- | --- | --- | --- |
| 全部 | 2017 | 23.65 | 45.81 |
| color | 1622 | **25.89** | 49.57 |
| material | 118 | 27.97 | 50.85 |
| pattern | 617 | 22.69 | 47.16 |
| length | 994 | 22.03 | 41.35 |
| sleeve | 906 | 20.31 | 42.60 |
| neckline | 260 | 20.00 | 47.31 |
| fit | 195 | **17.44** | 38.46 |
| no_change / control | 6 | 83.33 | 83.33 |

### shirt

| 子集 | 查询数 | R@10 | R@50 |
| --- | --- | --- | --- |
| 全部 | 2038 | 29.83 | 48.87 |
| color | 1740 | **30.86** | 50.92 |
| material | 21 | 38.10 | 52.38 |
| pattern | 363 | 28.93 | 50.69 |
| sleeve | 521 | 25.91 | 45.87 |
| length | 498 | 24.50 | 44.18 |
| neckline | 153 | 21.57 | 42.48 |
| fit | 52 | **21.15** | 32.69 |
| no_change / control | 5 | 80.00 | 80.00 |

### toptee

| 子集 | 查询数 | R@10 | R@50 |
| --- | --- | --- | --- |
| 全部 | 1961 | 30.75 | 52.93 |
| color | 1697 | **31.35** | 54.39 |
| material | 87 | 37.93 | 59.77 |
| pattern | 410 | 29.76 | 51.71 |
| fit | 156 | 27.56 | 53.21 |
| length | 747 | 27.18 | 49.93 |
| sleeve | 944 | 27.01 | 50.21 |
| neckline | 261 | **26.05** | 50.19 |
| no_change / control | 4 | 75.00 | 75.00 |

## 3. 观察

1. **颜色在三个类别里都高于整体**：
   - dress +2.24
   - shirt +1.03
   - toptee +0.60
2. **形状/结构类属性低于整体**：
   - dress：fit −6.21、neckline −3.65、sleeve −3.34、length −1.62
   - shirt：fit −8.68、neckline −8.26、length −5.33、sleeve −3.92
   - toptee：neckline −4.70、sleeve −3.74、length −3.57、fit −3.19
3. **material 和 control 的数字偏高，但样本太小**（material 21–118 条，control 4–6 条），不能据此说“材质容易”或“无变化查询简单”。
4. **很多失败是近失**：rank > 10 的查询里，rank 11–50 的占比不小：

| 类别 | rank>10 | 11–20 | 21–50 | 51–100 | >100 |
| --- | --- | --- | --- | --- | --- |
| dress | 1510 | 164 | 279 | 227 | 840 |
| shirt | 1356 | 160 | 210 | 195 | 791 |
| toptee | 1324 | 156 | 273 | 200 | 695 |

   dress 有 443 条、shirt 370 条、toptee 429 条落在 rank 11–50。说明不少查询“主体对了，但目标被挤到 10 名之外”，局部匹配/重排有空间。

## 4. 典型失败案例

| 类别 | 查询 | 标签 | rank | 说明 |
| --- | --- | --- | --- | --- |
| dress | “has thin straps” / “is more elegant and more frilly” | sleeve | 11 | 肩带/袖型，近失 |
| dress | “is more colorful and looser” / “more chest coverage and wider skirt” | fit | 15 | 版型/裙摆，近失 |
| dress | “is more covering around neck and belted” / “has a smaller collar” | neckline | 100 | 领型，完全错 |
| dress | “is shorter and has a belt” / “has floral pattern and more revealing” | length, pattern | 11 | 长度+图案，近失 |
| shirt | “is longer and has long sleeves” / “is much longer” | sleeve, length | 13 | 袖长/衣长，近失 |

完整失败案例：`results/phase2/analysis/failure_cases.csv`（4,190 条，rank>10）。

## 5. 说明什么问题

1. **不是“颜色分不清”**：颜色子集的检索成功率反而高于整体。
2. **是“空间/形状细节”更难**：袖长、衣长、版型、领型在三个类别里都低于整体。
3. 这和 Phase 2 探针的结论一致：问题不在“局部特征权重太小”（放大反而掉点），更像是在**压缩**和**候选匹配**环节丢失了空间结构。
4. 近失比例高，说明一个局部匹配/重排阶段有机会把 rank 11–50 的目标提上来。

## 6. 对下一步的约束

- Phase 4 的意图条件化 Query 应该优先编码 **sleeve / length / fit / neckline**，不要只围绕颜色。
- Phase 5 的多槽位压缩不要再用 `avgpool(4,1)` 把 4 个 latent 合并；要保留空间区域或槽位 token。
- Phase 6 的候选局部匹配值得优先做：候选图目前只有全局 768，补上 2×2 / 3 条带局部 token 后，才有“局部对局部”的比较。
- 第一版 E1a 应该做 **空间局部 token + 局部匹配**，训练-free，先验证方向；不要先做复杂意图模块。

## 7. 局限

- 属性标签是规则生成的，颜色被过度覆盖；子集大小和比例不是人工分布。
- 没有属性级 ground truth，不能说“模型把红色认成蓝色”；只能说“带某属性词的查询检索成功率低”。
- 近失的 rank 分布只说明有机会，不证明局部匹配一定能提上来；要用 E1a 的实际指标验证。

## 8. 文件

- `results/phase2/analysis/attribute_recall.csv`
- `results/phase2/analysis/failure_cases.csv`
- `results/phase2/analysis/probe_best.json`
- `results/phase2/gpu/phase2_out/probes/probe_metrics.csv`
- `docs/phase2/probe_report.md`
