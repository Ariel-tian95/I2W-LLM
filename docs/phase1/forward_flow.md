# Phase 1 · 前向传播流程图

> 形状以 `B` 为 batch，`N` 为图库大小。所有形状来自本机实测（`verification.md`）。

## 1. 总流程

```mermaid
flowchart TD
    A["参考图<br/>(B,3,224,224)"] --> B["ViT-L/14 get_tokens<br/>24 层, 宽 1024"]
    B --> C["视觉 token<br/>(B,257,1024)<br/>1 CLS + 256 patch"]

    T["修改文本<br/>a photo of &lt;|replace|&gt; , cap2 and cap1"] --> TT["tokenize<br/>(B,77)"]
    TT --> TC["CLIP encode_text<br/>12 层, 宽 768"]
    TC --> TC2["文本 CLS<br/>(B,768)"]

    C --> IVS["IVS: W_R 逐 token<br/>(B,257,1024)"]
    TC2 --> TOC["to_c<br/>(B,1024) -> (B,1,1024)"]
    IVS --> MUL["逐通道相乘<br/>(B,257,1024)"]
    TOC --> MUL

    MUL --> CLS["CLS 分支<br/>(B,1024)"]
    MUL --> PATCH["patch 分支<br/>(B,256,1024)"]

    CLS --> G1["ln_post + proj<br/>(B,768)"]
    G1 --> G2["MLP: 768->512->512<br/>fc_out -> (B,768)"]
    G2 --> XG["x_global<br/>(B,768)"]

    PATCH --> VTE["VTE: 4 latents, 6 层<br/>(B,1,4,1024)"]
    VTE --> AP["avgpool (4,1)<br/>(B,1024)"]
    AP --> L1["ln_post_local + proj_local<br/>(B,768)"]
    L1 --> L2["MLP: 768->512->512<br/>fc_out_local -> (B,768)"]
    L2 --> XL["x_local<br/>(B,768)"]

    XG --> FUSE["x_global + x_local * tanh(local_gate)"]
    XL --> FUSE
    FUSE --> PW["伪词<br/>(B,768)"]

    TT --> EMB["token_embedding<br/>(B,77,768)"]
    PW --> REP["替换 &lt;|replace|&gt; 位置<br/>(B,77,768)"]
    EMB --> REP
    REP --> POS["+ positional_embedding"]
    POS --> TXT["CLIP 文本 Transformer<br/>12 层, 宽 768"]
    TXT --> EOT["取 EOT + text_projection"]
    EOT --> Q["组合查询<br/>(B,768)"]

    GAL["图库图片"] --> GE["CLIP encode_image<br/>(N,768)"]
    Q --> RANK["1 - Q @ G.T<br/>排序"]
    GE --> RANK
```

## 2. VTE 内部

```mermaid
flowchart TD
    X["patch token<br/>(B,1,256,1024)"] --> KV["cat(x, latents)<br/>(B,1,260,1024)"]
    L["4 个可学习 latent<br/>(4,1024) -> (B,1,4,1024)"] --> Q["to_q<br/>(B,1,4,512)"]
    KV --> KV2["to_kv -> K,V<br/>(B,1,260,512)"]
    Q --> ATT["attention<br/>softmax(QK^T/sqrt(d))<br/>(B,8,1,4,260)"]
    KV2 --> ATT
    ATT --> OUT["to_out<br/>(B,1,4,1024)"]
    L --> RES["+ residual"]
    OUT --> RES
    RES --> FF["FeedForward + residual"]
    FF --> NEXT["下一层，共 6 层"]
    NEXT --> NORM["LayerNorm<br/>(B,1,4,1024)"]
    NORM --> POOL["AvgPool2d(4,1)<br/>(B,1,1,1024)"]
```

## 3. 逐步说明

| 步骤 | 输入 | 操作 | 输出 | 备注 |
| --- | --- | --- | --- | --- |
| 1 | 参考图 | `_transform` + `encode_image_tokens` | `(B,257,1024)` | 不含 `ln_post` / `proj` |
| 2 | 修改文本 | `tokenize` | `(B,77)` | `<\|replace\|>` 在位置 4 |
| 3 | 文本 token | `encode_text` | `(B,768)` | 取 EOT |
| 4 | 文本 CLS | `to_c` | `(B,1024)` | 无 bias |
| 5 | 视觉 token | `W_R` | `(B,257,1024)` | 逐 token，weight_norm |
| 6 | 5 + 4 | 逐通道乘 | `(B,257,1024)` | 文本只做通道门控 |
| 7 | 6 的 CLS | `ln_post` + `proj` + MLP | `(B,768)` | 全局分支 |
| 8 | 6 的 patch | VTE + avgpool + `proj_local` + MLP | `(B,768)` | 局部分支 |
| 9 | 7 + 8 | `x_global + x_local * tanh(g)` | `(B,768)` | 伪词 |
| 10 | 伪词 + 文本嵌入 | 替换位置 4 | `(B,77,768)` | 长度不变 |
| 11 | 10 | 文本 Transformer + EOT + `text_projection` | `(B,768)` | composed |
| 12 | composed + 图库 | 余弦排序 | Top-K | 图库用 `encode_image` |

## 4. 容易看错的地方

1. **`encode_image_tokens` 不走 `ln_post` / `proj`**：它返回原始 1024 维 token；适配器自己再做 `ln_post` / `proj`。
2. **全局分支不是 `encode_image`**：它是 CLS token 经 `W_R` 和文本门控后的表示；`encode_image` 只用于图库。
3. **VTE 的 query 是固定 latent**：不是文本生成，也不是从图像 token 里选出来的。
4. **4 个 latent 被 avgpool 平均**：`AvgPool2d((4,1))` 把 4 个摘要压成 1 个，融合前已经丢失 latent 间的区分。
5. **伪词是替换不是拼接**：序列长度保持 77，位置 4 的 token 嵌入被 768 维伪词取代。
6. **IVS 没有 token 间交互**：`W_R` 逐 token 作用，token 之间的信息交换只发生在 VTE 的 attention 和文本 Transformer。
