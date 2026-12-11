# Phase 1 · Context-I2W 结构分析

> 依据：`vendor/context-i2w` @ `80796c1`；权重 `epoch_30.pt`；本机实测（见 `verification.md`）。
> 本文只描述代码实际行为。论文措辞与代码不一致处，单独标注。

## 1. 一句话概括

参考图的 257 个 ViT token 先被修改文本做**逐通道门控**（IVS），再由 **4 个固定可学习 latent** 通过 6 层跨注意力摘出局部摘要（VTE）；局部摘要与 CLS 全局分支按 `tanh(local_gate)` 相加，得到 768 维伪词。伪词替换文本里的 `<|replace|>` token 嵌入，过 CLIP 文本 Transformer，取 EOT 作为组合查询。

## 2. 三个网络

| 组件 | 参数 | 是否训练 | 作用 |
| --- | --- | --- | --- |
| CLIP ViT-L/14（视觉 + 文本） | 427,616,513 | 冻结 | 图像 token、文本 CLS、组合查询 |
| `IM2TEXT_OWM_Attn` 适配器 | 68,471,297 | 训练 | IVS + VTE + 伪词生成 |
| 文本 Transformer（CLIP 内） | 包含在 CLIP 内 | 冻结 | 伪词替换后生成 composed 特征 |

- 视觉：patch 14，输入 224 → 16×16=256 patch + 1 CLS = 257 token，宽度 1024，24 层，16 头。
- 文本：上下文长度 77，宽度 768，12 层，12 头；词表 49,408；`<|replace|>` id = 49,405；EOT id = 49,407。
- 适配器构造参数（`repro/reproduce.py:147-154`）：`embed_dim=768`、`middle_dim=512`、`output_dim=768`、`n_layer=2`。

## 3. IVS：Intent View Selector

代码位置：[model.py:198-279](../../vendor/context-i2w/model/model.py#L198-L279)。

```text
c = to_c(text_cls)          # (B,768) -> (B,1024)
c = c.unsqueeze(1)          # (B,1,1024)
x = W_R(x)                  # 逐 token 线性变换，(B,257,1024)
x = x * c                   # 文本向量按通道广播到 257 个 token
```

关键事实：

1. `W_R` 是 `Linear(1024,1024,bias=False)` + `weight_norm`，逐 token 作用，**不在 token 之间混信息**。代码注释叫 `Selector`，论文叫 Context Rotator；它不是正交旋转矩阵，没有正交约束。
2. 文本 CLS 经 `to_c`（768→1024）后，与每个 token **逐通道相乘**。所以文本控制的是“每个通道开多大”，不是“选哪个 token”。
3. 真正决定“看哪里”的是后面的 VTE；IVS 只改变 token 的通道表示。
4. `to_c` 无 bias；`W_R` 有 weight_norm 的 `weight_g` / `weight_v`，没有 bias。

## 4. VTE：Visual Target Extractor

代码位置：[model.py:109-195](../../vendor/context-i2w/model/model.py#L109-L195)。

```text
x_local = VT_Extractor(x[:,1:,:].unsqueeze(1))
# 输入丢掉 CLS： (B,1,256,1024)
# 4 个 latent：  (4,1024) -> repeat -> (B,1,4,1024)
# 6 层：ContextDependantAttention + FeedForward，带残差
# 输出：        (B,1,4,1024)
```

`ContextDependantAttention` 的细节：

- query 只来自 latents：`q = to_q(latents)`。
- key/value 来自 `cat(x, latents)`：256 个 patch + 4 个 latent = 260 个 token。
- `dim_head=64`、`heads=8`、`inner_dim=512`；注意力形状 `(B,8,1,4,260)`。
- softmax 前减 `sim.amax(..., keepdim=True).detach()`，数值稳定写法。

关键事实：

1. **4 个 query 是固定可学习参数，不是文本生成的。** 文本只通过 IVS 的通道门控影响 K/V，不直接生成 query。
2. 4 个 latent 最后被 `AvgPool2d(kernel_size=(4,1))` 池化成 1 个向量，再走 `ln_post_local → proj_local → layers_local → fc_out_local`。也就是说，4 个 latent 的区分在融合前被平均掉了。
3. `VT_Extractor` 占适配器参数的主体：62,957,568 / 68,471,297 ≈ 92%。

## 5. 全局分支、局部融合与伪词

```text
x_global = ln_post(x[:,0,:]) @ proj        # (B,1024) -> (B,768)
x_global = layers(x_global) -> fc_out      # (B,768)
x_local  = ln_post_local(avgpool(VTE)) @ proj_local
x_local  = layers_local(x_local) -> fc_out_local   # (B,768)
pseudo   = x_global + x_local * tanh(local_gate)   # (B,768)
```

- 全局分支用的是 **CLS token 经 IVS 变换后的表示**，不是 `CLIP.encode_image` 的全局特征。
- 局部分支用的是 **256 个 patch token 经 VTE 的摘要**。
- `local_gate` 是标量，初始化 0；发布权重里 `local_gate=0.060785`，`tanh=0.060710`。
- **注意**：gate 小不等于贡献小。本机合成图实测 `||x_global||=5.34`、`||x_local||=25.75`、`||x_local*tanh||=1.56`，局部贡献约为全局的 29%（余弦 0.60）。真实查询上的比例要在 Phase 2 测，合成图数字不能当结论。

## 6. 伪词如何进入组合查询

代码位置：[model.py:759-790](../../vendor/context-i2w/model/model.py#L759-L790)。

```text
tokens = tokenize("a photo of <|replace|> , {cap2} and {cap1}")   # (B,77)
ind    = 位置 4（<|replace|> 的 token 位置）
x      = token_embedding(tokens)                                  # (B,77,768)
x      = cat([x[:,:ind], pseudo.view(B,1,768), x[:,ind+1:]], 1)   # 仍为 (B,77,768)
x      = x + positional_embedding
x      = text_transformer(x)                                      # 12 层，768
x      = ln_final(x)
composed = x[EOT 位置] @ text_projection                          # (B,768)
```

关键事实：

1. 伪词是**替换** `<|replace|>` 位置的 token 嵌入，不是拼接；序列长度保持 77。
2. `encode_text_img_retrieval` 用 `text[0]` 找 replace 位置，假设同一 batch 内位置一致；官方模板固定为 4，成立。
3. 适配器生成伪词时，输入文本 CLS 来自**同一个带 `<|replace|>` 的句子**；这个 token 是词表里的固定嵌入，不包含参考图信息。
4. 组合查询的 768 维与图库的 `encode_image` 768 维在同一 CLIP 空间，可直接余弦排序。

## 7. 检索路径

```text
图库：encode_image(img) -> (N,768) -> L2 normalize
查询：composed -> (B,768) -> L2 normalize
距离：1 - query @ gallery.T
排序：距离升序
指标：get_metrics_fashion -> R@1 / R@5 / R@10 / R@50 / R@100
```

- 官方 `evaluate_fashion()` 对 composed / image / text / mixture 四种特征循环算指标，**最后 return 的是 mixture**（`eval_utils.py:564-574`）。论文报的是 composed。复现必须自己对 composed 调 `get_metrics_fashion`（`eval_utils.py:596-608`）。
- `get_metrics_fashion` 用 `1 - ref @ image.T` 排序，所以输入特征必须已 L2 归一化；`reproduce.py` 已归一化。

## 8. 训练与零样本协议

- `src/trainer.py` 在 `get_loss_img2text*` 里用 `torch.no_grad()` 包住 CLIP 前向；`src/main.py` 只为 `img2text` 建 optimizer。也就是说 **CLIP 冻结，只训 68.47M 适配器**。
- 官方 README 说明训练数据是 Conceptual Captions（CC3M）；FashionIQ 只用于评估。
- 发布权重 `epoch=30`；checkpoint 里的 name 字段记录 `lr=0.0001`。
- 本研究的零样本声明应沿用这个协议：不使用 FashionIQ 训练三元组，不在测试时更新参数。

## 9. 与 README 三条改进方向的对应

| README 方向 | 代码对应位置 | 现状 |
| --- | --- | --- |
| 意图条件化局部注意力 | `VT_Extractor` 的 4 个 latent / `ContextDependantAttention.to_q` | query 固定，不由文本生成 |
| 细粒度语义保留 | `x_global`、`x_local`、`pseudo`；`local_gate`；`avgpool` 把 4 latent 压成 1 | 没有 Modify/Preserve 槽位；局部摘要被平均 |
| 多粒度跨模态匹配 | 图库只用 `encode_image` 全局 768；`encode_image_tokens` 的局部 token 未用于候选 | 候选侧只有全局特征 |

## 10. 关键观察与未决问题

1. **IVS 不是 token 选择器**：它是通道门控。任何“按意图选区域”的改动，应该落在 VTE 的 query 或 K/V 上，而不是继续加 `W_R`。
2. **VTE query 固定**：`Q_j=f_q(T_j)` 是真正的结构改动点；但替换 query 会让 VTE 进入训练时没见过的输入分布，需要小投影或 FiLM，不能直接把 CLIP 文本向量塞进去。
3. **4 个 latent 被 avgpool 合并**：这是细粒度信息的一个明确压缩点；Phase 5 的多槽位设计可以从这里切入，但要注意 `avgpool` 之后维度已经变成 1 个向量。
4. **local_gate 的实际贡献需要真实数据**：合成图约 29%，不能只用 0.06 这个数下结论。
5. **候选图像没有局部特征**：Phase 6 要补 `encode_image_tokens` 的离线缓存；这会增加图库特征体积（257×1024 per image），需要先算存储和耗时。
6. **FashionIQ caption 是相对描述**：`is darker`、`is more formal` 不显式写属性名；Phase 3 的解析器必须允许 `unknown`，不能硬映射。
7. **官方评估有坑**：`evaluate_fashion` 返回 mixture、坏图静默跳过、README 参数名错误、`load_model` 先下载 CLIP。Phase 2 必须走 `repro/reproduce.py` 或等价实现。

## 11. 本阶段结论

- 结构上，最干净的扩展点是 `IM2TEXT_OWM_Attn.forward`：输入 `(text_cls, img_tokens)`，输出 `(B,768)` 伪词。
- 意图条件化应改 VTE 的 query 或 latent 调制，不改 IVS 的 `W_R` 语义。
- 多槽位压缩要解决 `avgpool` 把 4 个 latent 合并的问题。
- 多粒度匹配要补候选图像的局部 token 特征。
- 以上都是结构判断，是否有效必须由 Phase 2 的真实基线和探针决定。

## 12. 四个验收问题的直接回答

### 12.1 原论文究竟在哪里进行视觉语义压缩？

有两处主要压缩：

1. **VTE 内部**：256 个 patch token（1024 维）经 6 层跨注意力压成 **4 个 latent**（1024 维），再经 `AvgPool2d((4,1))` 平均成 **1 个 1024 维向量**。这是局部信息压缩最狠的一步。
2. **融合与伪词**：全局 CLS 分支和局部摘要分别经 `proj` / `proj_local` 降到 **768 维**，相加成 1 个伪词；文本 Transformer 再把“伪词 + 修改文本”压成 **1 个 768 维 composed 特征**。

IVS 的逐通道门控也是筛选，但它不改变 token 数量，不是空间压缩。

### 12.2 原论文的局部注意力具体如何工作？

- **query**：4 个固定可学习 latent（`(4,1024)`），不是文本生成。
- **key/value**：`cat(256 patch tokens, 4 latents)` = 260 个 token，经 `to_kv` 得到。
- **注意力**：8 头 × 64 维，`softmax(QK^T/√d)`；注意力形状 `(B,8,1,4,260)`。
- **层数**：6 层 `ContextDependantAttention + FeedForward`，带残差，最后 LayerNorm。
- **文本的作用**：不生成 query；文本只通过 IVS 的 `to_c` 做逐通道门控，影响进入 VTE 的 K/V。
- **输出**：4 个 latent 摘要，被 avgpool 合并成 1 个向量。

### 12.3 哪个模块最适合引入意图条件化机制？

**VTE 的 query 侧**，也就是 `VT_Extractor.latents` / `ContextDependantAttention.to_q`。

原因：

- IVS 的 `W_R` 是逐 token 线性变换 + 通道门控，不做 token 间选择；继续改 `W_R` 不会产生“按意图看不同区域”的效果。
- VTE 的 query 决定“从 256 个 patch 里摘什么”，是空间选择真正发生的地方；把固定 latent 换成 `Q_j=f_q(T_j)`，才对应 README 的意图条件化。
- 但替换 query 会让 VTE 进入训练时没见过的输入分布；第一版建议先用 FiLM 调制或并行意图注意力分支，不要直接把 CLIP 文本向量塞进 `to_q`。

### 12.4 改进后的特征如何进入原有伪词映射和检索流程？

```text
新表示（任何来源） -> 必须是 (B,768)
  -> 替换或扩展 x_local / x_global
  -> pseudo = x_global + x_local * tanh(local_gate)      # (B,768)
  -> encode_text_img_retrieval(tokens, pseudo, split_ind=49405, repeat=False)
  -> 伪词替换文本位置 4
  -> CLIP 文本 Transformer -> EOT -> text_projection
  -> composed (B,768)
  -> L2 normalize
  -> composed @ gallery.T 排序
```

约束：

- 新表示必须回到 `(B,768)`，否则 `encode_text_img_retrieval` 的 `view(B,1,-1)` 会出错。
- 不要改 `<|replace|>` 的位置和 id；不要改文本模板。
- 图库侧目前只有 `encode_image` 的 `(N,768)`；多粒度匹配需要额外缓存候选局部特征，并在同一尺度上校准分数。

## 13. Phase 1 验收清单

- [x] 官方代码版本、权重 SHA256、适配器配置已记录。
- [x] 前向形状表已用真实前向验证。
- [x] IVS 的作用已确认：逐通道门控，不是 token 选择。
- [x] VTE 的 query 已确认：4 个固定可学习 latent，不是文本生成。
- [x] 局部信息压缩点已定位：VTE 4→1 的 avgpool、768 维伪词瓶颈。
- [x] 改进特征的注入路径已明确：回到 `(B,768)` → 伪词 → 文本 Transformer。
- [x] 候选侧只有全局特征，多粒度匹配需要补局部特征。
- [x] 评估协议卡已固定（composed、官方指标、四个坑、probe/held-out）。
- [ ] 真实基线数字（Phase 2，Kaggle）。
- [ ] 真实查询上的 local/global 范数比（Phase 2，Kaggle）。

前 8 项完成，Phase 1 可以验收；后 2 项属于 Phase 2，不在本阶段伪造。
