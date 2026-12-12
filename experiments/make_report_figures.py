# -*- coding: utf-8 -*-
"""生成 report/ 用的配图：结构图、结果对比、β 曲线、两路贡献。"""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path("g:/大学/课程/商务大数据分析/I2W-experiment")
ASSETS = ROOT / "report/assets"
three = json.loads((ASSETS / "three_categories.json").read_text(encoding="utf-8"))
beta = json.loads((ASSETS / "beta_sweep.json").read_text(encoding="utf-8"))

C_VIS = "#4c78a8"; C_SEM = "#f58518"; C_GAL = "#8c8c8c"; C_FUS = "#54a24b"
F_VIS = "#e8f0f8"; F_SEM = "#fdf0e2"; F_GAL = "#f0f0f0"; F_FUS = "#e9f5e6"


def box(ax, x, y, w, h, text, edge, face, size=9.5, weight="normal", ls="-"):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                                boxstyle="round,pad=0.02,rounding_size=0.12",
                                linewidth=1.1, edgecolor=edge, facecolor=face,
                                linestyle=ls, zorder=2))
    ax.text(x, y, text, ha="center", va="center", fontsize=size, weight=weight, zorder=3,
            linespacing=1.5)


def arrow(ax, x1, y1, x2, y2, color="#666666", ls="-", lw=1.2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                                 mutation_scale=11, linewidth=lw, color=color,
                                 linestyle=ls, shrinkA=2, shrinkB=2, zorder=1))


# ---------------- 图 1：整体结构 ----------------
fig, ax = plt.subplots(figsize=(14.0, 7.2))
ax.set_xlim(0, 14.0); ax.set_ylim(0, 7.2); ax.axis("off")
ax.text(0.35, 6.95, "双通道组合图像检索：整体结构", fontsize=15, weight="bold")

def chain(y, boxes, color, face, size=9.0):
    for x, w, t, wgt in boxes:
        box(ax, x, y, w, 0.52, t, color, face, size=size, weight=wgt)
    for i in range(len(boxes) - 1):
        x1 = boxes[i][0] + boxes[i][1] / 2
        x2 = boxes[i + 1][0] - boxes[i + 1][1] / 2
        arrow(ax, x1 + 0.03, y, x2 - 0.03, y, color)

# 行 1：视觉
ax.text(0.35, 6.18, "视觉", fontsize=9.5, color=C_VIS, weight="bold")
chain(5.85, [(1.35, 2.0, "参考图 $I_r$", "normal"),
             (3.75, 2.2, "CLIP 图像编码器\n(冻结)", "normal"),
             (6.15, 2.2, "256 patch → 三带池化", "normal"),
             (8.55, 1.9, "$q_{local}$ 3×768", "bold")], C_VIS, F_VIS, size=8.6)

# 行 2：语义
ax.text(0.35, 4.38, "语义", fontsize=9.5, color=C_SEM, weight="bold")
chain(4.05, [(1.25, 1.8, "参考图 +\n修改描述 $T$", "normal"),
             (3.25, 1.7, "Qwen2.5-VL\n3B", "bold"),
             (5.25, 1.7, "目标商品\nJSON", "normal"),
             (7.25, 2.0, "整句 → CLIP\n文本编码器 (冻结)", "normal"),
             (9.15, 1.5, "$q_{vlm}$\n768", "bold")], C_SEM, F_SEM, size=8.2)

# 行 3：基线
ax.text(0.35, 2.58, "基线", fontsize=9.5, color="#5b6b7c", weight="bold")
box(ax, 3.05, 2.25, 4.6, 0.52, "Context-I2W 主干（IVS + VTE + 伪词）", "#5b6b7c", "#eef1f4", size=9.0)
box(ax, 6.55, 2.25, 1.5, 0.52, "$q_{ctx}$ 768", "#5b6b7c", "#eef1f4", size=8.6, weight="bold")
arrow(ax, 5.38, 2.25, 5.78, 2.25, "#5b6b7c")

# 右列：候选侧
ax.text(11.7, 6.72, "候选侧", fontsize=9.5, color=C_GAL, weight="bold", ha="center")
box(ax, 11.7, 6.15, 2.8, 0.50, "图库 $\mathcal{G}$", C_GAL, F_GAL, size=9.0)
box(ax, 11.7, 5.38, 2.8, 0.50, "CLIP 图像编码器 (冻结)", C_GAL, F_GAL, size=8.4)
box(ax, 11.7, 4.61, 3.3, 0.50, "全局 / 三带局部 / 三个裁剪", C_GAL, F_GAL, size=8.4)
arrow(ax, 11.7, 5.90, 11.7, 5.64, C_GAL)
arrow(ax, 11.7, 5.13, 11.7, 4.87, C_GAL)

box(ax, 11.7, 3.35, 3.5, 0.92,
    "$S_{e1a}$ 三带匹配 · $S_{crop}$ 裁剪\n$S_{attr}$ 属性提示词 · $S_{vlm}$ 描述",
    "#7a7a7a", "#fafafa", size=8.4)
arrow(ax, 11.7, 4.36, 11.7, 3.82, C_GAL, lw=1.4)

box(ax, 11.7, 1.95, 3.1, 0.78,
    "$S=(1-\\gamma-\\delta-\\beta)S_{e1a}+\\gamma S_{crop}$\n$+\\delta S_{attr}+\\beta S_{vlm}$",
    C_FUS, F_FUS, size=8.6)
arrow(ax, 11.7, 2.89, 11.7, 2.35, C_FUS, lw=1.4)
box(ax, 11.7, 0.95, 3.1, 0.48, "全图库排序 → Top-K", C_FUS, F_FUS, size=9.0, weight="bold")
arrow(ax, 11.7, 1.56, 11.7, 1.20, C_FUS, lw=1.4)

# 三条查询向量汇入打分局
arrow(ax, 9.55, 5.85, 9.90, 3.72, C_VIS, lw=1.5)
arrow(ax, 9.95, 4.05, 9.92, 3.55, C_SEM, lw=1.5)
arrow(ax, 7.35, 2.25, 9.90, 3.15, "#5b6b7c", ls="--", lw=1.3)

ax.text(7.0, 0.32,
        "标注 (冻结) 的模块权重全部固定、不参与训练；凸组合权重 $\\gamma=0.25,\\ \\delta=0.10,\\ \\beta=0.15$",
        fontsize=8.8, color="#555555", ha="center")
plt.tight_layout()
fig.savefig(ASSETS / "fig_architecture.png", dpi=220, bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---------------- 图 2：三类结果 ----------------
cats = [c["category"] for c in three["categories"]]
b10 = [c["baseline"]["R10"] for c in three["categories"]]
c10 = [c["combined"]["R10"] for c in three["categories"]]
b50 = [c["baseline"]["R50"] for c in three["categories"]]
c50 = [c["combined"]["R50"] for c in three["categories"]]
ns = [c["n"] for c in three["categories"]]
d10 = [c["combined"]["d10"] for c in three["categories"]]
x = np.arange(len(cats)); w = 0.19
fig, ax = plt.subplots(figsize=(9.2, 3.9))
ax.bar(x - 1.5 * w, b10, w, label="基线 R@10", color="#b7c0c9", edgecolor="white", linewidth=1.0)
ax.bar(x - 0.5 * w, c10, w, label="本文 R@10", color=C_VIS, edgecolor="white", linewidth=1.0)
ax.bar(x + 0.5 * w, b50, w, label="基线 R@50", color="#dcdcdc", hatch="//",
       edgecolor="#aaaaaa", linewidth=1.0)
ax.bar(x + 1.5 * w, c50, w, label="本文 R@50", color="#e45756", edgecolor="white", linewidth=1.0)
for i, d in enumerate(d10):
    ax.text(i - 0.5 * w, c10[i] + 0.6, f"{d:+.2f}", ha="center", fontsize=9, color=C_VIS, weight="bold")
ax.set_xticks(x); ax.set_xticklabels([f"{c}\nn={n:,}" for c, n in zip(cats, ns)])
ax.set_ylabel("Recall (%)"); ax.set_ylim(0, 62)
ax.set_title("三个品类的基线与本文方法（FashionIQ val）")
ax.legend(ncol=4, fontsize=8.5, frameon=False)
ax.grid(axis="y", alpha=0.25); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
plt.tight_layout()
fig.savefig(ASSETS / "fig_results.png", dpi=220, bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---------------- 图 3：β 曲线 ----------------
bf = [b for b in beta if b["segment"] == "full"]
bh = [b for b in beta if b["segment"] == "holdout"]
fig, ax = plt.subplots(1, 2, figsize=(10.4, 3.4))
ax[0].plot([b["beta"] for b in bf], [b["R10"] for b in bf], "o-", color=C_VIS, label="R@10")
ax[0].plot([b["beta"] for b in bf], [b["R50"] for b in bf], "s--", color="#e45756", label="R@50")
ax[0].axvline(0.15, color="#999999", lw=0.9, ls=":")
ax[0].axhline(23.60, color="#bbbbbb", lw=0.8, ls="--")
ax[0].set_xlabel("β（语义项权重）"); ax[0].set_ylabel("Recall (%)")
ax[0].set_title("dress 全量 2,017 条"); ax[0].legend(frameon=False); ax[0].grid(alpha=0.25)
ax[1].plot([b["beta"] for b in bh], [b["R10"] for b in bh], "o-", color="#72b7b2", label="holdout 800")
ax[1].axvline(0.15, color="#999999", lw=0.9, ls=":")
ax[1].set_xlabel("β"); ax[1].set_ylabel("R@10 (%)")
ax[1].set_title("holdout（未参与选 β）"); ax[1].legend(frameon=False); ax[1].grid(alpha=0.25)
for a in ax:
    for s in ("top", "right"): a.spines[s].set_visible(False)
plt.suptitle("融合权重 β 的影响", fontsize=11.5, y=1.02)
plt.tight_layout()
fig.savefig(ASSETS / "fig_beta.png", dpi=220, bbox_inches="tight", facecolor="white")
plt.close(fig)

# ---------------- 图 4：两路贡献 ----------------
vis = [c["e6"]["d10"] for c in three["categories"]]
sem = [round(c["combined"]["d10"] - c["e6"]["d10"], 2) for c in three["categories"]]
fig, ax = plt.subplots(figsize=(7.6, 3.3))
x = np.arange(3); w = 0.42
ax.bar(x, vis, w, label="视觉侧（局部结构化打分）", color=C_VIS)
ax.bar(x, sem, w, bottom=vis, label="语义侧增量（大模型描述）", color=C_SEM)
for i in range(3):
    ax.text(i, vis[i] / 2, f"{vis[i]:+.2f}", ha="center", va="center", color="white",
            fontsize=9, weight="bold")
    ax.text(i, vis[i] + sem[i] + 0.12, f"{vis[i]+sem[i]:+.2f}", ha="center", fontsize=9.5, weight="bold")
ax.set_xticks(x); ax.set_xticklabels(cats); ax.set_ylabel("ΔR@10（相对基线）")
ax.set_ylim(0, 4.0)
ax.set_title("两路通道的贡献随品类变化")
ax.legend(frameon=False, fontsize=9, loc="upper right")
ax.grid(axis="y", alpha=0.25); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
plt.tight_layout()
fig.savefig(ASSETS / "fig_channels.png", dpi=220, bbox_inches="tight", facecolor="white")
plt.close(fig)

print("生成：")
for f in sorted(ASSETS.glob("fig_*.png")):
    print(" ", f.name, f"{f.stat().st_size/1024:.0f} KB")
