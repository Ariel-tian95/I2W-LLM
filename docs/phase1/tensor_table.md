# Phase 1 · 核心张量形状表

> 形状来自本机实测（`verification.md`）。`B` = batch，`N` = 图库大小。
> 视觉：ViT-L/14，224 输入，patch 14，16×16=256 patch，宽 1024，24 层，16 头。
> 文本：上下文 77，宽 768，12 层，12 头，词表 49,408。

## 1. 输入与 CLIP

| 阶段 | 张量 | 形状 | 来源/说明 |
| --- | --- | --- | --- |
| 图像输入 | `image` | `(B,3,224,224)` | 官方 `_transform`，`is_train=False` |
| 视觉 token | `img_tokens` | `(B,257,1024)` | `encode_image_tokens`，1 CLS + 256 patch |
| 视觉 CLS（全局） | `image_feat` | `(B,768)` | `encode_image`，图库用 |
| 文本 token | `tokens` | `(B,77)` | `<\|replace\|>` 在位置 4，EOT 在句末 |
| 文本 CLS | `text_cls` | `(B,768)` | `encode_text`，取 EOT 后 `text_projection` |

## 2. 适配器 IVS + VTE

| 阶段 | 张量 | 形状 | 说明 |
| --- | --- | --- | --- |
| 文本投影 | `c` | `(B,1024)` | `to_c(768→1024)`，无 bias |
| 文本广播 | `c` | `(B,1,1024)` | 对 257 个 token 广播 |
| 旋转后 token | `x` | `(B,257,1024)` | `W_R` 逐 token，weight_norm |
| 门控后 token | `x` | `(B,257,1024)` | `x * c` |
| CLS 分支 | `x_cls` | `(B,1024)` | `x[:,0,:]` |
| patch 分支 | `x_patch` | `(B,256,1024)` | `x[:,1:,:]`，再 `unsqueeze(1)` |
| VTE 输入 | `x_patch` | `(B,1,256,1024)` | `(b,T,F,D)` |
| VTE latent | `latents` | `(4,1024)` | 固定在 `VT_Extractor.latents` |
| VTE KV 输入 | `kv_input` | `(B,1,260,1024)` | 256 patch + 4 latent |
| VTE query | `q` | `(B,8,1,4,64)` | 8 头 × 64 维 |
| VTE key/value | `k,v` | `(B,8,1,260,64)` | 260 个 token |
| VTE 注意力 | `attn` | `(B,8,1,4,260)` | softmax 在 260 维 |
| VTE 输出 | `x_local` | `(B,1,4,1024)` | 6 层后 LayerNorm |
| 池化后 | `x_local` | `(B,1,1,1024)` | `AvgPool2d(4,1)` |
| 局部特征 | `x_local` | `(B,768)` | `squeeze` → `ln_post_local` → `proj_local` → MLP |
| 全局特征 | `x_global` | `(B,768)` | `ln_post` → `proj` → MLP |
| 伪词 | `pseudo` | `(B,768)` | `x_global + x_local * tanh(local_gate)` |

## 3. 伪词注入与组合查询

| 阶段 | 张量 | 形状 | 说明 |
| --- | --- | --- | --- |
| 文本嵌入 | `x` | `(B,77,768)` | `token_embedding(tokens)` |
| 替换后 | `x` | `(B,77,768)` | 位置 4 换成伪词，长度不变 |
| 加位置编码 | `x` | `(B,77,768)` | 文本 Transformer 输入 |
| 文本 Transformer | `x` | `(77,B,768)` | 内部转置为 LND |
| EOT 输出 | `x` | `(B,768)` | `ln_final` 后取 EOT |
| 组合查询 | `composed` | `(B,768)` | `@ text_projection` |
| 图库特征 | `gallery` | `(N,768)` | `encode_image`，L2 归一化 |
| 排序分数 | `dist` | `(B,N)` | `1 - composed @ gallery.T` |

## 4. 适配器参数

| 模块 | 参数量 | 形状/说明 |
| --- | --- | --- |
| `to_c` | 786,432 | `Linear(768,1024,bias=False)` |
| `W_R` | 1,049,600 | `Linear(1024,1024,bias=False)` + weight_norm |
| `ln_post` | 2,048 | `LayerNorm(1024)` |
| `ln_post_local` | 2,048 | `LayerNorm(1024)` |
| `proj` | 786,432 | `(1024,768)`，`nn.Parameter` |
| `proj_local` | 786,432 | `(1024,768)`，`nn.Parameter` |
| `VT_Extractor` | 62,957,568 | 4 latent + 6 层 attention/FF |
| `layers` | 656,384 | `768→512→512`，两层 Linear + bias |
| `fc_out` | 393,984 | `Linear(512,768)` |
| `layers_local` | 656,384 | 同 `layers` |
| `fc_out_local` | 393,984 | `Linear(512,768)` |
| `local_gate` | 1 | 标量 |
| **合计** | **68,471,297** | 约 68.5 M |

CLIP 主体：**427,616,513** 参数（冻结）。

## 5. 本机实测的关键数值

| 项 | 值 | 说明 |
| --- | --- | --- |
| `local_gate` | 0.060785 | 发布权重 |
| `tanh(local_gate)` | 0.060710 | 局部分支系数 |
| `‖x_global‖` | 5.3383 | 合成图，仅用于量级检查 |
| `‖x_local‖` | 25.7501 | 合成图 |
| `‖x_local*tanh(g)‖` | 1.5633 | 合成图 |
| 局部/全局范数比 | 0.2928 | 合成图；**不是**真实数据结论 |
| `cos(x_global, x_local*tanh)` | 0.6007 | 合成图 |
| 伪词范数 | 6.4007 | 合成图 |
| 适配器参数 | 68,471,297 | 与 checkpoint 的 `state_dict_img2text` 一致 |
| CLIP 参数 | 427,616,513 | 与 checkpoint 的 `state_dict` 一致 |

合成图只用于确认形状和量级；Phase 2 必须在真实查询上重测 `||x_local*tanh(g)||/||x_global||`。

## 6. 形状检查清单（改代码时必须保持）

1. `adapter(text_cls, img_tokens)` 输入 `(B,768)` + `(B,257,1024)`，输出 `(B,768)`。
2. 任何新的局部/槽位表示，最终都要回到 `(B,768)` 才能进 `encode_text_img_retrieval`。
3. `encode_text_img_retrieval` 的 `img_tokens` 必须是 `(B,768)`，`split_ind` 必须是 `<|replace|>` 的 id 49405。
4. 图库特征 `(N,768)` 必须 L2 归一化；composed 也必须 L2 归一化后再算余弦。
5. 如果改 VTE 的 latent 数量，`avgpool` 的 kernel 和 `VisualTargetExtractor.latents` 都要跟着改，且需要重新训练/适配。
