# Phase 1 · 评估协议卡

> 每个实验复制一份，填好后和结果一起保存。没有协议卡的实验不进入汇总。
> 协议一旦固定，Phase 2–7 不再改；要改必须说明原因并重跑基线。

## 1. 数据集与划分

| 项 | 值 |
| --- | --- |
| 数据集 | FashionIQ（attribute manipulation） |
| 类别 | dress / shirt / toptee |
| 划分 | 官方 val |
| 图库 | 每个类别的官方 val 图片，文件名 `<image_id>.png` |
| 查询 | 官方 val captions；每条查询有 candidate / target / 两句 caption |
| 图片总数 | 15,415（以 `data/fashion_iq/image_manifest.csv.gz` 和 `preflight` 实际输出为准） |
| 图片副本 | WISER 镜像 `fashion-iq.7z`，SHA256 `06b4542d89b5e3b040017cd75e822236e094a110bde6a05ab06986e79d1ab1a8` |
| 标注来源 | `XiaoxiaoGuo/fashion-iq` 的 `captions/` 与 `image_splits/` |

## 2. 文本与特征

| 项 | 值 |
| --- | --- |
| 文本模板 | `a photo of <\|replace\|> , {cap2} and {cap1}` |
| 模板来源 | `src/data.py:234`；`repro/reproduce.py` 的 `TEXT_TEMPLATE` 与之一致 |
| `<\|replace\|>` id | 49,405；位置 4 |
| EOT id | 49,407 |
| 预处理 | `model.clip._transform(model.visual.input_resolution, is_train=False)`；RGB |
| 检索特征 | **composed**（不是 image / text / mixture） |
| 图库特征 | `CLIP.encode_image`，`(N,768)`，L2 归一化 |
| 查询特征 | `encode_text_img_retrieval` 输出，`(B,768)`，L2 归一化 |
| 相似度 | 余弦；`1 - q @ g.T` 后升序 |
| 指标函数 | 官方 `get_metrics_fashion`，R@1 / R@5 / R@10 / R@50 / R@100 |

## 3. 模型与权重

| 项 | 值 |
| --- | --- |
| 官方代码 | `vendor/context-i2w` @ `80796c1` |
| 权重 | `checkpoints/context_i2w/epoch_30.pt`，2,532,409,369 字节 |
| SHA256 | `155bb110234bc6aaba60045173eb6bfce402928ad288ba5188dbe13c46676eb4` |
| CLIP | ViT-L/14，冻结，427,616,513 参数 |
| 适配器 | `IM2TEXT_OWM_Attn`，68,471,297 参数 |
| 适配器配置 | `middle_dim=512`、`n_layer=2`、`output_dim=768` |
| 训练数据 | CC3M（官方协议）；FashionIQ 只用于评估 |
| `local_gate` | 0.060785（tanh 0.060710） |

## 4. 零样本声明（每个实验都要勾）

- [ ] 未使用 FashionIQ 训练三元组
- [ ] 未使用 FashionIQ 测试目标图或人工标注更新参数
- [ ] 未在测试时做参数更新
- [ ] 新增可训练模块的训练数据来源已写明（CC3M / 属性数据 / 无）
- [ ] 超参只在 probe 半集上选择，held-out 半集报告
- [ ] 使用的预训练模型来源已记录

任何一项做不到，必须在结果里明确标注“不是严格零样本”。

## 5. 必须绕开的四个坑

1. **`evaluate_fashion()` 返回的是 mixture**
   它循环算 composed / image / text / mixture，变量被覆盖，最后 `return metrics` 是 mixture（`eval_utils.py:564-574`）。论文报 composed。
   做法：只对 composed 调 `get_metrics_fashion`（`eval_utils.py:596-608`）；`repro/reproduce.py` 已这么做。

2. **坏图静默跳过**
   `FashionIQ.init_data()` 用 `try/except` 包住 `Image.open`，失败只打印 `cannot load` 然后继续（`data.py:196-204`）。查询数会悄悄变少。
   做法：跑 `repro/preflight.py`，核对查询数、图库覆盖、逐图解码。

3. **官方 README 参数名错误**
   实际是 `--eval_mode` / `--source-data`；README 写的 `--eval-mode` / `--source` 不存在，`--openai-pretrained` 也没有定义。
   做法：用 `repro/reproduce.py` 的 `--data-root` / `--checkpoint` / `--categories`。

4. **`load_model()` 先下载 1.7 GB CLIP 再覆盖**
   先 `load("ViT-L/14")` 下载，随后 `load_state_dict(checkpoint["state_dict"])` 全覆盖；下载的权重零贡献，无网会失败。
   做法：用 `build_model(state_dict)` 直接构造；`repro/reproduce.py` 已这么做。

## 6. 防止在 val 上调过头

1. 每个类别按查询下标固定分半：
   - probe：偶数下标
   - held-out：奇数下标
2. 生成并保存 `data/splits/probe_queries.json`，记录类别、下标、查询文本。
3. 所有 gate 系数、IVS α、槽位权重、匹配 λ 只在 probe 上选。
4. 最终报告用 held-out；全量 val 只用于和论文表对比。
5. 如果最终必须在全量 val 上报，写明“超参在 val 子集上选择”。

## 7. 基线与论文对照

论文 Table 4（zero-shot，R@10 / R@50）：

| 类别 | R@10 | R@50 |
| --- | --- | --- |
| Dress | 23.1 | 45.3 |
| Shirt | 29.7 | 48.6 |
| TopTee | 30.6 | 52.9 |
| **Average** | **27.8** | **48.9** |

判定规则：

- 先看查询数是否正确（preflight）。查询数不对，指标没有意义。
- 记录实际 R@10 / R@50 与论文的差值。
- 如果差值超过 2 个点，先查：数据副本、图片扩展名、模板、composed/mixture、坏图、权重版本。**不要先调参。**
- 差值在可接受范围内后，才进入 Phase 2 的探针。

## 8. 命令

### 本机（不需要图片）

```bash
python repro/smoke_checkpoint.py
```

### Kaggle：基线

```bash
python repro/preflight.py \
  --repo /kaggle/working/cir/repo \
  --data-root /kaggle/working/fashion-iq \
  --checkpoint /kaggle/input/context-i2w-ckpt/epoch_30.pt

python repro/reproduce.py \
  --repo /kaggle/working/cir/repo \
  --data-root /kaggle/working/fashion-iq \
  --checkpoint /kaggle/input/context-i2w-ckpt/epoch_30.pt \
  --out /kaggle/working/results/phase2/baseline \
  --categories dress,shirt,toptee --device cuda
```

（Kaggle 上代码包解压后的路径以实际挂载为准；本工作区对应 `--repo vendor/context-i2w`。）

### 探针

`experiments/phase2_probes.py` 复用同一份图库特征，只重算查询特征：

```bash
python experiments/phase2_probes.py \
  --repo /kaggle/working/cir/repo \
  --repro /kaggle/working/cir/repro \
  --data-root /kaggle/working/fashion-iq/fashion-iq \
  --checkpoint /kaggle/input/context-i2w-ckpt/epoch_30.pt \
  --out /kaggle/working/phase2_out/probes \
  --categories dress,shirt,toptee --probe both \
  --scales 1,2,4,8,16 --alphas 0,0.25,0.5,1 \
  --splits probe,heldout,all --device cuda
```

分析脚本：

```bash
python -I experiments/analyze_phase2.py \
  --baseline-dir results/phase2/baseline \
  --probe-csv results/phase2/probes/probe_metrics.csv \
  --diagnostics data/diagnostics \
  --out results/phase2/analysis
```

## 9. 运行记录模板

```json
{
  "experiment_id": "P2-gate-s4",
  "date": "2026-12-XX",
  "code_commit": "…",
  "official_code": "vendor/context-i2w @ 80796c1",
  "checkpoint_sha256": "155bb110…76eb4",
  "data": {
    "dataset": "FashionIQ val",
    "mirror_sha256": "06b4542d…",
    "manifest_rows": 15415,
    "categories": ["dress", "shirt", "toptee"]
  },
  "model": {
    "clip": "ViT-L/14",
    "adapter": "IM2TEXT_OWM_Attn",
    "middle_dim": 512,
    "n_layer": 2,
    "local_gate": 0.060785
  },
  "change": "local_gate 相对原始贡献缩放 s=4",
  "selection_split": "probe (even indices)",
  "report_split": "held-out (odd indices)",
  "metrics": {"R@1": null, "R@5": null, "R@10": null, "R@50": null},
  "runtime_seconds": null,
  "hardware": "Kaggle T4",
  "notes": ""
}
```

## 10. 一句话

**协议先于调参。** 查询数、composed 口径、模板、归一化、probe/held-out 任何一项没固定，后面的数字都不可比。
