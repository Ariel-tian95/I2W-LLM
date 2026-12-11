# Phase 1 · 代码接口与改进位置

> 目标：明确 Phase 4/5/6 能从哪里接进去，哪些接口不能动。
> 原则：`vendor/context-i2w/` 只读；新代码放 `src/`；保持官方权重可加载、可对照。

## 1. 推荐做法：子类化，不改官方文件

官方适配器 `IM2TEXT_OWM_Attn` 的 `forward` 是整体写的（`model.py:247-279`）。推荐：

1. 在 `src/intent_attention.py` 里 `class IntentConditionedAdapter(IM2TEXT_OWM_Attn)`。
2. 先调用 `load_state_dict(官方 state_dict_img2text)` 加载全部旧参数（0 缺 0 多）。
3. 再加新参数；新参数用 `strict=False` 或分两步加载。
4. 重写 `forward`，复用父类的 `to_c`、`W_R`、`VT_Extractor`、`layers`、`fc_out`、`layers_local`、`fc_out_local`、`avgpool`、`local_gate`。

这样：
- 官方权重可以直接装进新类，做 E0/E1 对照。
- `vendor/` 保持干净，随时能回到官方实现。
- 消融时只需切换子类，不用改官方代码。

## 2. 可注入点

| 编号 | 位置 | 现状 | 可做什么 | 约束/风险 | 对应阶段 |
| --- | --- | --- | --- | --- | --- |
| P1 | `adapter(text_cls, img_tokens) -> pseudo` | `(B,768)` + `(B,257,1024)` → `(B,768)` | 整体替换/包装适配器 | 输出必须 `(B,768)`，否则 `encode_text_img_retrieval` 不认 | Phase 4/5 |
| P2 | `VT_Extractor.latents` | `(4,1024)` 固定可学习 | FiLM 调制、替换、追加 intent query | 改数量会牵动 `avgpool(4,1)` 和权重形状 | Phase 4 |
| P3 | `ContextDependantAttention.forward(x, latents)` | query 来自 latents，KV 来自 `cat(x,latents)` | 传入新的 `latents`，复用已训练的 attention | 新 latent 与训练分布不同，可能 OOD | Phase 4 |
| P4 | IVS：`to_c` + `W_R` + 逐通道乘 | 文本只做通道门控 | 插值 `W_R`、加 FiLM、改 `to_c` | 不要把 `W_R` 当 token 选择器 | Phase 4/探针 |
| P5 | 融合 `x_global + x_local*tanh(g)` | 标量 gate | 槽位加权、gate 扫描、替换融合 | 槽位输出要先回到 `(B,768)` | Phase 5 |
| P6 | `encode_text_img_retrieval(tokens, pseudo, split_ind)` | 伪词替换位置 4 | 只能喂 `(B,768)` 伪词 | 不要改 `split_ind=49405`，不要改序列长度 77 | Phase 4/5 |
| P7 | 候选图特征 | 只有 `encode_image` `(N,768)` | 加 `encode_image_tokens` 的池化局部特征 | 原始 257×1024 太大，必须池化后缓存 | Phase 6 |
| P8 | 匹配分数 | 余弦排序 | 多分数加权 | 分数要校准，不能直接相加 | Phase 6 |

## 3. 各注入点的具体建议

### P1：适配器整体

- 第一版不要改 `forward` 的全部逻辑；只替换“VTE 输出 → x_local”这一段。
- 保留 `x_global` 原样，先验证意图条件化对局部分支的影响。
- 新模块输出 `(B,768)`，与 `x_local` 同维，才能做对照。

### P2/P3：VTE query

三种接法，按侵入性从小到大：

1. **FiLM 调制现有 latent**（最小改动）
   ```text
   latents' = latents * (1 + γ(text)) + β(text)
   ```
   `γ/β` 由文本向量经小 MLP 得到，形状 `(4,1024)`。训练-free 时 `γ=β=0`，退化为原模型，适合做对照。
2. **替换 query**（中等改动）
   ```text
   Q_j = to_c(slot_text_j)     # 768 -> 1024，复用已训练的 to_c
   ```
   把 `Q_j` 作为 `ContextDependantAttention` 的 latents 传入。注意 KV 也会把 `Q_j` 拼进去，改变注意力分布。
3. **并行意图注意力**（较大改动，但最干净）
   ```text
   L_j = Attention(Q_j, K(x), V(x))
   ```
   用一个新的 attention 分支，K/V 只来自图像 token，不把 Q 拼进 KV；输出池化到 `(B,768)`，再与 `x_local` 融合。
   可以复用官方 `ContextDependantAttention` 的权重做初始化，也可以新初始化。

建议顺序：先做 1（确认有没有信号），再做 3（结构上更符合 README 的 `Q_j=f_q(T_j)`），最后才考虑 2。

### P4：IVS

- IVS 目前是“逐 token 线性 + 逐通道门控”。它不选 token。
- 如果 Phase 2 的 IVS 探针（α 插值）显示旋转没有贡献，Phase 4 不要继续在 `W_R` 上加结构，直接把精力放到 VTE query。
- 如果显示有贡献，可以先做 `x' = (1-α)x + αW_R(x)` 的推理期插值，再考虑把 α 变成文本条件。

### P5：融合

- 原融合是 `x_global + x_local * tanh(g)`。
- 多槽位版本建议：
  ```text
  z_I = Norm(α_g z_g + α_m z_m + α_p z_p + α_l z_l)
  ```
  每个 `z_*` 都是 `(B,768)`。先做固定权重，再考虑文本条件权重。
- 不要直接把不同尺度的向量相加；先做 LayerNorm 或 L2 归一化。

### P6：伪词注入

- 只能喂 `(B,768)`；不要改成多个 token，除非同时改 `encode_text_img_retrieval` 和位置编码。
- `<|replace|>` id 固定 49405，位置固定 4；模板不要变，否则和官方基线不可比。
- 如果要多槽位伪词，先在适配器内部融合成一个 768 维，再注入。

### P7：候选图局部特征

- `encode_image_tokens` 返回 `(N,257,1024)`；原始缓存约 **1 MB/图**，15,415 图约 **16 GB**，不可接受。
- 可选压缩：
  - 2×2 空间平均池化 → `(N,4,1024)`，约 16 KB/图，15,415 图约 **250 MB**。
  - 用固定 latent 的 cross-attention 池化 → `(N,4,1024)` 或 `(N,4,768)`。
  - 只缓存 CLIP 全局 + 少量局部 crop。
- 先在 Phase 6 算清楚存储和编码时间，再决定方案。

### P8：匹配分数

- 全局分数 `S_g`、修改分数 `S_m`、保留分数 `S_p`、局部分数 `S_l` 的尺度不同。
- 先在同一批候选上做 z-score 或温度校准，再线性组合。
- `λ` 只在 probe 半集上选，held-out 报告。

## 4. 训练信号：Phase 3 必须定死

新模块如果需要可训练参数，只有三条合法路线：

| 路线 | 数据 | 成本 | 风险 |
| --- | --- | --- | --- |
| A. 训练-free | 无 | 最低 | 新 query 可能 OOD；效果有限 |
| B. CC3M 子集 | 通用图文 | 中 | caption 没有“修改意图”，学不到属性操作 |
| C. 属性数据（iMAT/Fashionpedia） | 属性标签 + 图像特征 | 低（特征已预计算） | 属性词表与 FashionIQ 不完全对齐；分片 12 损坏 |

**禁止**：用 FashionIQ 训练三元组、用测试目标图/标注更新参数、在测试时做参数更新。

建议：Phase 4 先做 A；如果 A 没信号，再评估 C。B 只在能构造出“保留/修改”监督时考虑。

## 5. 不能动的接口

1. `adapter` 输出必须是 `(B,768)`。
2. `encode_text_img_retrieval` 的 `img_tokens` 必须是 `(B,768)`，`split_ind` 必须是 49405。
3. 文本模板保持 `a photo of <|replace|> , {cap2} and {cap1}`。
4. 图库特征 `(N,768)` 必须 L2 归一化；composed 也必须归一化。
5. `vendor/context-i2w/` 不改；所有新代码在 `src/`。
6. 官方权重必须能 0 缺 0 多装进新类；否则无法做 E0 对照。

## 6. 已知风险

1. **OOD query**：VTE 的 `to_q` 是在固定 latent 上训练的；换成文本 query 后分布不同，可能注意力发散。先做 FiLM（接近原分布）或并行分支。
2. **avgpool 合并**：4 个 latent 被平均成 1 个，多槽位设计如果直接用 VTE 输出，槽位区分会被这一步抹掉。
3. **训练信号不足**：CC3M 没有“修改意图”，属性数据没有“组合查询”。训练-free 是最稳的第一版。
4. **候选局部特征存储**：原始 token 太大，必须先池化。
5. **评估泄漏**：任何在 val 上反复选参的做法都会高估；必须用 probe/held-out 半集。
6. **官方评估坑**：`evaluate_fashion` 返回 mixture；必须用 composed + `get_metrics_fashion`。

## 7. Phase 4 的第一版建议

1. 子类化适配器，先加载官方权重，跑通 E0（数字应与基线一致）。
2. 加 FiLM 调制（`γ/β` 初始化为 0），跑 E0'（应与 E0 完全一致）。
3. 用 Phase 3 的 intent 文本生成 `γ/β`，跑 E2。
4. 如果 E2 有提升，再做并行意图注意力分支；如果没有，先检查 intent 文本质量和 query 分布，不要直接加层。
