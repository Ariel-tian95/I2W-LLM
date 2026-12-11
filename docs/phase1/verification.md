# Phase 1 · 本机实测记录

> 日期：2026-11-28
> 环境：Windows 11，Python 3.12.6，torch 2.5.1+cpu，CPU-only，约 8 GB 内存。
> 目的：确认结构分析中的形状和数值来自实际前向，不是纸面推断。

## 1. 独立自检

```bash
python repro/smoke_checkpoint.py
```

关键输出：

```text
[2/5] 权重加载 0.1s | epoch=30
[3/5] CLIP 构造 2.6s | vision_width=1024 embed_dim=768 context=77 vocab=49408
[4/5] 适配器装载 | missing=0 unexpected=0 | local_gate=0.060785 (tanh=0.060710)
[5/5] composed 前向 0.9s | shape=(2, 768) | replace_id=49405
[OK] 独立自检通过
```

说明：

- `state_dict` 直接构造 CLIP，0 缺 0 多。
- `state_dict_img2text` 装适配器，0 缺 0 多。
- `<|replace|>` token id = 49,405。
- composed 输出 `(2,768)`。

## 2. 参数统计

| 项 | 值 |
| --- | --- |
| `state_dict` 张量数 | 446 |
| `state_dict` 参数 | 427,616,513 |
| `state_dict_img2text` 张量数 | 91 |
| `state_dict_img2text` 参数 | 68,471,297 |
| 适配器子模块合计 | 68,471,297（含 `proj` / `proj_local` / `local_gate`） |

适配器分项：

```text
to_c                786,432
W_R               1,049,600
ln_post               2,048
ln_post_local         2,048
VT_Extractor     62,957,568
fc_out              393,984
layers              656,384
fc_out_local        393,984
layers_local        656,384
proj                786,432
proj_local          786,432
local_gate                1
```

## 3. 前向形状（合成图，batch=1）

| 张量 | 形状 |
| --- | --- |
| 图像输入 | `(1,3,224,224)` |
| `encode_image_tokens` | `(1,257,1024)` |
| 文本 token | `(1,77)` |
| `encode_text` | `(1,768)` |
| `to_c` | `(1,1024)` |
| `W_R` | `(1,257,1024)` |
| VTE 输出 | `(1,1,4,1024)` |
| avgpool | `(1,1,1,1024)` |
| `x_global` / `x_local` | `(1,768)` / `(1,768)` |
| 伪词 | `(1,768)` |
| composed | `(1,768)` |
| 文本 Transformer 内部 | `(77,1,768)` |

`<|replace|>` 位置：4；EOT 位置随 caption 长度变化，本例为 9。

## 4. 局部分支量级（合成图，仅量级检查）

固定一张 224×224 纯色图，文本 `a photo of <|replace|> , blue and red`：

| 量 | 值 |
| --- | --- |
| `‖x_global‖` | 5.3383 |
| `‖x_local‖` | 25.7501 |
| `tanh(local_gate)` | 0.060710 |
| `‖x_local * tanh(g)‖` | 1.5633 |
| 局部/全局范数比 | 0.2928 |
| `cos(x_global, x_local*tanh(g))` | 0.6007 |
| 伪词范数 | 6.4007 |

**结论边界**：这张纯色图只用于确认“gate 小 ≠ 贡献小”。真实查询上的比例必须在 Phase 2 用 FashionIQ 数据重测；本节数字不能写进研究结论。

## 5. 尚未验证

1. 真实 FashionIQ 查询上的 `‖x_local*tanh(g)‖/‖x_global‖`。
2. 全量 val 的 R@10 / R@50（本机没有图片）。
3. VTE 4 个 latent 的实际注意力分布。
4. `local_gate` 扫描和 IVS α 插值的效果（Phase 2）。
5. 新模块的接口实现（Phase 4 以后）。

## 6. 复现命令

```bash
cd I2W-experiment
python repro/smoke_checkpoint.py
```

如果只想看形状和参数量，不需要图片；如果要看真实指标，走 Kaggle（见 `protocol.md`）。
