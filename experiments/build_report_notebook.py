# -*- coding: utf-8 -*-
"""生成 report/最终方案演示.ipynb（可执行，加载 report/assets 下的结果数据）。"""
from pathlib import Path
import nbformat as nbf

OUT = Path("g:/大学/课程/商务大数据分析/I2W-experiment/report/最终方案演示.ipynb")
nb = nbf.v4.new_notebook()
cells = []

def md(src): cells.append(nbf.v4.new_markdown_cell(src))
def code(src): cells.append(nbf.v4.new_code_cell(src))

md("""# 双通道组合图像检索：局部结构化打分 + 大模型语义补全

**任务**：FashionIQ val（dress / shirt / toptee），参考图 + 修改描述 → 目标图
**约束**：Context-I2W 权重全部冻结，零样本，无任何训练

本 Notebook 展示最终方案的两个模块、它们的代码实现，以及全部实验结果。

| 品类 | 查询数 | 基线 R@10 | 双通道 R@10 | Δ | 基线 R@50 | 双通道 R@50 | Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| dress | 2,017 | 23.60 | **26.97** | +3.37 | 45.81 | **49.78** | +3.97 |
| shirt | 2,038 | 29.83 | **32.34** | +2.50 | 48.87 | **51.72** | +2.85 |
| toptee | 1,961 | 30.75 | **33.30** | +2.55 | 52.93 | **55.99** | +3.06 |
| **平均** | 6,016 | **28.06** | **30.87** | **+2.81** | **49.20** | **52.50** | **+3.30** |

三个品类增益全部为正，McNemar p 值均 < 1e-4。论文 Context-I2W 的三类平均是 27.8 / 48.9，本文为 **30.87 / 52.50**。
""")

md("""## 0. 环境与结果数据

`assets/` 目录下是实验产出的轻量结果：主结果表、β 扫描、逐条命中记录、互补性统计、大模型输出样例。
本 Notebook 不重新跑模型，只加载这些结果并现场重算指标，保证每个数字都可核对。
""")

code("""import json, math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
pd.set_option("display.width", 120)

ASSETS = Path("assets")
main = json.loads((ASSETS / "main_results.json").read_text(encoding="utf-8"))
beta = json.loads((ASSETS / "beta_sweep.json").read_text(encoding="utf-8"))
comp = json.loads((ASSETS / "complementarity.json").read_text(encoding="utf-8"))
samples = json.loads((ASSETS / "samples.json").read_text(encoding="utf-8"))
three = json.loads((ASSETS / "three_categories.json").read_text(encoding="utf-8"))
hits = np.load(ASSETS / "hits.npz")

print("资产就绪：", sorted(p.name for p in ASSETS.iterdir()))
print("dress 查询总数：", len(hits["base10"]))
""")

md("""## 1. 模块一：视觉侧局部结构化打分

### 原理

基线把 256 个 patch 摘要成 4 个 latent，再并入**单一伪词**。袖长、衣长、下摆这类属性有明确的**垂直空间结构**，一旦压成一根向量，查询侧再细，候选侧也只有一个全局特征，两侧无法做"局部对局部"的比较。

于是保留局部：

1. 把 16×16 的 patch 网格按行三等分，得到上 / 中 / 下三条带，每条带池化成 768 维局部 token；
2. 候选图再额外裁成上 / 中 / 下三块，各自过 CLIP 图像编码器；
3. 用修改描述构造三条 prompt，与候选裁剪块比相似度。

三处使用的都是**权重中已存在的模块**（`ln_post_local` / `proj_local`），不新增参数、不重新训练。
""")

md("""### 代码切片 A：三带池化与局部投影

```python
def pool_stripes(tokens: torch.Tensor) -> torch.Tensor:
    \"\"\"256 个 patch → 上/中/下 3 条带，每条 1024 维\"\"\"
    patch = tokens[:, 1:, :]
    b = patch.shape[0]
    x = patch.transpose(1, 2).reshape(b, 1024, 16, 16)
    x = F.adaptive_avg_pool2d(x, (3, 1))      # 16×16 → 3×1
    return x.flatten(2).transpose(1, 2)       # (b, 3, 1024)


def project_local(pooled: torch.Tensor, adapter) -> torch.Tensor:
    \"\"\"复用适配器已有的局部投影层，不新增参数\"\"\"
    x = adapter.ln_post_local(pooled)
    x = x @ adapter.proj_local
    return F.normalize(x.float(), dim=-1)
```

来源：`experiments/e6_full_gallery.py:104-117`
""")

md("""### 代码切片 B：全图库打分

```python
with torch.inference_mode():
    # (1) 全局相似度
    S_g = q_global_d @ g_global_d.T

    # (2) 三带局部：查询的每个局部槽位，匹配候选里最像的那条带
    S_local = torch.empty((len(queries), n), dtype=torch.float32)
    for i in range(0, len(queries), qb):
        sim = torch.einsum("qkd,nld->qknl", q_local_d[i:i+qb], g_local_d)
        S_local[i:i+qb] = sim.max(dim=-1).values.max(dim=1).values
    S_e1a = 0.75 * S_g + 0.25 * S_local

    # (3) 多裁剪：整图与三个裁剪块取最好成绩
    S_crop_all   = q_global_d @ g_crops_d.reshape(n * 3, -1).T
    S_crop_local = S_crop_all.view(len(queries), n, 3).max(dim=-1).values
    S_crop = torch.maximum(S_g, S_crop_local)

    # (4) 属性提示词 × 裁剪块
    S_attr_all = q_prompt_d.reshape(len(queries) * 3, -1) @ g_crops_d.reshape(n * 3, -1).T
    S_attr = S_attr_all.view(len(queries), 3, n, 3).max(dim=1).values.max(dim=-1).values
```

来源：`experiments/e6_full_gallery.py:276-290`

三处 `max` 的含义：查询的某个局部槽位只要与候选的某条带对上就得分高；裁剪只是补充，整图仍可最优；三条 prompt、三个裁剪块各自取最优。**全部在完整图库上计算，不做 Top-K 截断。**
""")

md("""## 2. 模块二：大模型语义补全

### 原理

FashionIQ 中约 74% 的描述是比较式的（`shorter`、`darker`）。CLIP 文本编码器没有"比什么短"的概念，只能把 `shorter` 编码成一个模糊方向。

大模型同时看到**参考图**和**修改描述**，可以完成"按指令想象目标商品"这一步，把相对量换算成绝对取值。

**输入**：参考图 + 两句修改描述
**输出**：目标商品（不是参考图）的绝对属性 JSON

```text
You are shown a REFERENCE garment photo and a short modification instruction.

Think silently:
1) Note the reference's visible attributes.
2) Apply the instruction to imagine the TARGET garment.
3) Report the TARGET's attributes.

Output ONLY a JSON object.

Schema: {"color": [..], "sleeve": "...", "neckline": "...",
         "silhouette": "...", "length": "...", "details": [..]}

Hard rules:
- Describe what is VISIBLE. The instruction only tells you WHAT CHANGED.
- NEVER copy the instruction's words into a field. If the instruction says "shorter",
  report the resulting value such as "short sleeve", not the word "shorter".
```

模型全程**没有见过目标图**，不存在标签泄漏。
""")

md("""### 输出样例

下面是从真实运行结果里抽出的 6 条。注意 `shorter` 被换算成 `short sleeve`，以及 `mid-calf`、`fit and flare`、`shiny fabric` 这类分类器词表外的细节。
""")

code("""rows = []
for s in samples:
    j = s["json"] or {}
    rows.append({
        "指令": s["instruction"][:46] + ("…" if len(s["instruction"]) > 46 else ""),
        "颜色": ", ".join(j.get("color", [])),
        "袖": ", ".join(j.get("sleeve", [])),
        "长度": ", ".join(j.get("length", [])),
        "版型": ", ".join(j.get("silhouette", [])),
        "细节": ", ".join(j.get("details", [])),
    })
pd.DataFrame(rows)
""")

md("""### 从描述到检索向量

```python
head = " ".join(color[:2] + sleeve[:1] + length[:1] + silhouette[:1])
tail = ", ".join(details[:3] + neckline[:1])
text = f"a photo of a {head} dress with {tail} , dress"
q_vlm = model.encode_text(tokenize(text))   # 与 q_ctx 同一个冻结编码器
```

两点关键：

- **必须整句编码**。同一批描述，逐短语编码的独立检索 R@10 只有 1.50，整句是 11.00——逐短语把句子结构拆碎了。
- **能和 q_ctx 直接比较**，因为两者出自同一个冻结的 CLIP 文本编码器，天然同空间。
""")

md("""## 3. 融合

四项构成凸组合，权重和为 1：

$$S=(1-\\gamma-\\delta-\\beta)\\,S_{\\text{e1a}}+\\gamma\\,S_{\\text{crop}}+\\delta\\,S_{\\text{attr}}+\\beta\\,S_{\\text{vlm}}$$

γ=0.25、δ=0.10 沿用视觉侧设定，β 在 200 条 probe 上选定并在 holdout / fresh 上验证。

```python
S = ((1 - gamma - delta - beta) * S_e1a
     + gamma * S_crop
     + delta * S_attr
     + beta  * S_vlm)
```
""")

code("""df = pd.DataFrame(main)
piv10 = df.pivot(index="method", columns="segment", values="R10").loc[["baseline", "E6", "VLM", "E6+VLM"]]
piv50 = df.pivot(index="method", columns="segment", values="R50").loc[["baseline", "E6", "VLM", "E6+VLM"]]
piv10.columns = [f"{c} R@10" for c in piv10.columns]
piv50.columns = [f"{c} R@50" for c in piv50.columns]
out = pd.concat([piv10, piv50], axis=1)
out.index = ["基线", "视觉侧", "语义侧", "双通道"]
out = out[["full R@10", "full R@50", "probe R@10", "holdout R@10", "fresh R@10"]]
out.columns = ["全量 R@10", "全量 R@50", "probe R@10", "holdout R@10", "fresh R@10"]
out.round(2)
""")

md("""### β 扫描

β 增大到一定程度后，语义项会盖掉组合查询本身的信号，曲线在 0.15 见顶。
""")

code("""bf = pd.DataFrame([b for b in beta if b["segment"] == "full"])
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].plot(bf["beta"], bf["R10"], "o-", label="R@10")
ax[0].plot(bf["beta"], bf["R50"], "s--", label="R@50")
ax[0].axvline(0.15, color="gray", lw=0.8, ls=":")
ax[0].set_xlabel("β（语义项权重）"); ax[0].set_ylabel("Recall (%)")
ax[0].set_title("dress 全量 2,017 条"); ax[0].legend(); ax[0].grid(alpha=0.3)

for seg, lab in (("holdout", "holdout 800"), ("fresh", "fresh 1,017")):
    d = pd.DataFrame([b for b in beta if b["segment"] == seg])
    ax[1].plot(d["beta"], d["R10"], "o-", label=lab)
ax[1].axvline(0.15, color="gray", lw=0.8, ls=":")
ax[1].set_xlabel("β"); ax[1].set_ylabel("R@10 (%)")
ax[1].set_title("未参与选参的两个子集"); ax[1].legend(); ax[1].grid(alpha=0.3)
plt.tight_layout(); plt.show()
""")

md("""## 4. 显著性：逐条配对检验

直接用 `assets/hits.npz` 里的逐条命中记录现场重算 McNemar：只看"基线错、新方法对"（修复）与"基线对、新方法错"（破坏）的查询数。
""")

code("""def mcnemar(a, b):
    fix = int((a & ~b).sum()); brk = int((~a & b).sum()); n = fix + brk
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(fix, brk) + 1)) / 2 ** n)
    return fix, brk, p

seg = {"全量": slice(0, 2017), "probe": slice(0, 200),
       "holdout": slice(200, 1000), "fresh": slice(1000, 2017)}
rows = []
for name, sl in seg.items():
    base = hits["base10"][sl]
    for meth, key in (("视觉侧", "e610"), ("语义侧", "vlm10"), ("双通道", "comb10")):
        f, b, p = mcnemar(hits[key][sl], base)
        rows.append({"分段": name, "方法": meth, "查询数": sl.stop - sl.start,
                     "R@10": round(hits[key][sl].mean() * 100, 2),
                     "基线": round(base.mean() * 100, 2),
                     "修复": f, "破坏": b, "p": f"{p:.5f}"})
pd.DataFrame(rows)
""")

md("""## 5. 两个模块是否互补

统计两条路线各自"修好"的查询，看重叠有多大。并集代表任何融合方式的理论上限。
""")

code("""rows = []
for name, c in comp.items():
    rows.append({
        "分段": name, "n": c["n"], "基线命中": c["base"],
        "仅视觉侧命中": c["only_e6"], "仅语义侧命中": c["only_vlm"],
        "两者都命中": c["both"], "两者都未中": c["n"] - c["union"],
        "并集": c["union"],
        "并集相对基线": f"+{(c['union'] - c['base']) / c['n'] * 100:.2f}pp",
    })
pd.DataFrame(rows)
""")

code("""c = comp["full"]
labels = [f"两者都未中 ({c['n'] - c['union']})",
          f"仅视觉侧 ({c['only_e6']})",
          f"仅语义侧 ({c['only_vlm']})",
          f"两者都中 ({c['both']})"]
vals = [c["n"] - c["union"], c["only_e6"], c["only_vlm"], c["both"]]
colors = ["#d9d9d9", "#4c78a8", "#e45756", "#72b7b2"]
fig, ax = plt.subplots(figsize=(9, 2.2))
left = 0
for v, l, col in zip(vals, labels, colors):
    ax.barh([0], [v], left=left, color=col, label=l)
    left += v
ax.set_yticks([])
ax.set_title(f"dress 全量 {c['n']} 条：前 10 命中的重叠结构（四段之和 = {c['n']}）")
ax.legend(ncol=4, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.18))
plt.tight_layout(); plt.show()
print(f"基线命中 {c['base']}；两路并集 {c['union']}（+{(c['union']-c['base'])/c['n']*100:.2f}pp）")
""")

md("""## 6. 三个品类的完整结果

β=0.15 是在 dress 的 200 条 probe 上选定的，shirt / toptee 直接沿用、没有重新调参。三个品类的增益全部为正。
""")

code("""rows = []
for r in three["categories"]:
    rows.append({
        "品类": r["category"], "查询数": r["n"],
        "基线 R@10": r["baseline"]["R10"], "E6 R@10": r["e6"]["R10"],
        "双通道 R@10": r["combined"]["R10"], "ΔR@10": r["combined"]["d10"],
        "基线 R@50": r["baseline"]["R50"], "双通道 R@50": r["combined"]["R50"],
        "ΔR@50": r["combined"]["d50"],
        "修复/破坏": f'{r["fix"]}/{r["break"]}', "p": f'{r["p"]:.1e}',
    })
a = three["average"]
rows.append({"品类": "平均", "查询数": 6016,
             "基线 R@10": a["baseline"]["R10"], "E6 R@10": a["e6"]["R10"],
             "双通道 R@10": a["combined"]["R10"], "ΔR@10": a["combined"]["d10"],
             "基线 R@50": a["baseline"]["R50"], "双通道 R@50": a["combined"]["R50"],
             "ΔR@50": a["combined"]["d50"], "修复/破坏": "—", "p": "—"})
pd.DataFrame(rows)
""")

code("""cats = [r["category"] for r in three["categories"]]
b10 = [r["baseline"]["R10"] for r in three["categories"]]
c10 = [r["combined"]["R10"] for r in three["categories"]]
b50 = [r["baseline"]["R50"] for r in three["categories"]]
c50 = [r["combined"]["R50"] for r in three["categories"]]
x = np.arange(len(cats)); w = 0.2
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.bar(x - 1.5*w, b10, w, label="基线 R@10", color="#9aa5b1")
ax.bar(x - 0.5*w, c10, w, label="双通道 R@10", color="#4c78a8")
ax.bar(x + 0.5*w, b50, w, label="基线 R@50", color="#cfcfcf")
ax.bar(x + 1.5*w, c50, w, label="双通道 R@50", color="#e45756")
for i, (a_, c_) in enumerate(zip(b10, c10)):
    ax.text(i - 0.5*w, c_ + 0.4, f"{c_-a_:+.2f}", ha="center", fontsize=9, color="#4c78a8")
ax.set_xticks(x); ax.set_xticklabels([f"{c} (n={n})" for c, n in zip(cats, [2017, 2038, 1961])])
ax.set_ylabel("Recall (%)"); ax.set_title("三个品类的基线与本文方法")
ax.legend(ncol=4, fontsize=8); ax.grid(axis="y", alpha=0.3)
plt.tight_layout(); plt.show()
""")

md("""### 两条通道的贡献随品类变化

| 品类 | 视觉侧 Δ | 语义侧增量 Δ | 合计 Δ |
|---|---:|---:|---:|
| dress | +1.93 | +1.44 | +3.37 |
| shirt | +2.06 | +0.45 | +2.50 |
| toptee | +1.94 | +0.61 | +2.55 |

dress 的描述里相对指令最多，语义侧贡献也最大；shirt / toptee 更多是"合身、领型、图案"这类绝对属性，大模型能补的空间更小。这和方法的预期一致，也说明两条通道不是简单重复。
""")

md("""## 7. 创新点

**1. 相对指令的语义绝对化（核心）**
现有零样本方法把相对指令原样交给文本编码器，而 CLIP 不懂"比什么短"。本文用视觉语言模型把相对指令显式换算成目标商品的绝对属性描述，再经同一编码器进入语义空间。training-free、模型无关，不依赖分类词表。

**2. 视觉局部结构与语义绝对化的双通道融合**
两条证据分别补"局部被池化丢失"和"相对指令无法编码"两个缺口；在全图库打分层面按凸组合融合，权重可解释。

**3. 零新增参数**
视觉侧复用权重中已有的 `ln_post_local` / `proj_local`，语义侧复用同一个冻结的 CLIP 文本编码器。全流程没有引入任何可训练参数。

**4. R@100 同步提升**
23.60 → 26.97（R@10）且 57.16 → 61.08（R@100），说明方法参与的是全图库召回，而不是对已有候选重排。

**5. 严格的分段验证**
β 只在 200 条 probe 上选择，在 800 条 holdout 与 1,017 条从未触碰的 fresh 上验证，三段增益全部为正且显著。
""")

md("""## 8. 结论

在冻结模型、零样本、无训练的约束下，为 Context-I2W 补齐了两处结构性缺口。FashionIQ val 全部 6,016 条查询上，R@10 从 **28.06 → 30.87**（+2.81），R@50 从 **49.20 → 52.50**（+3.30）。

三个品类分别为 +3.37（dress）、+2.50（shirt）、+2.55（toptree），McNemar p 值全部 < 1e-4。dress 上 R@100 同步 +3.92，说明方法参与的是全图库召回而非重排。

**局限**：只在 FashionIQ 上验证；β 由人工设定且最优点较窄；大模型描述未逐条人工核对；语义侧的价值依赖描述类型（dress 明显大于 shirt / toptee）。
""")

nb["cells"] = cells
nb["metadata"] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.12"},
}
for i, c in enumerate(nb["cells"]):
    c["id"] = f"cell-{i:02d}"
OUT.parent.mkdir(parents=True, exist_ok=True)
with OUT.open("w", encoding="utf-8") as f:
    nbf.write(nb, f)
print("已生成", OUT, f"{len(nb['cells'])} 个单元格")
