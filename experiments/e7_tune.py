# -*- coding: utf-8 -*-
"""在 probe（前 200 条）上重选 (γ, δ, β)，在 holdout（200–999）上验证。

E6 报告把 γ/δ 选在它的全量 probe 上；这里换成我们自己的子集，
看三个权重一起调能不能再挤出一点，以及是否过拟合。
"""
import json, math, itertools
from pathlib import Path
import numpy as np

ROOT = Path("g:/大学/课程/商务大数据分析")
FEAT = ROOT / "I2W-experiment/results/phase2/gpu/phase2_out/baseline/features"
E7 = ROOT / ".tmp/e7_out/e7"
G, C, A, V = (np.load(E7 / f"S_{x}_dress.npy") for x in ("e1a", "crop", "attr", "vlm"))
gids = json.loads((E7 / "gallery_ids.json").read_text(encoding="utf-8"))
caps = json.loads((ROOT / ".tmp/cap.dress.val.json").read_text(encoding="utf-8"))
gi = {g: i for i, g in enumerate(gids)}
tgt = np.array([gi[c["target"]] for c in caps])
N = V.shape[0]          # 1000
PROBE = (0, 200); HOLD = (200, N)

def tr(S):
    o = np.argsort(-S, axis=1)
    r = np.empty_like(o); r[np.arange(len(o))[:, None], o] = np.arange(1, S.shape[1] + 1)
    return r[np.arange(len(o)), tgt[:len(o)]]

def r10(sl, r): return (r[sl[0]:sl[1]] <= 10).mean() * 100

def mc(fix, brk):
    t = fix + brk
    if t == 0: return 1.0
    return min(1.0, 2 * sum(math.comb(t, i) for i in range(min(fix, brk) + 1)) / 2 ** t)

Qf = np.load(FEAT / "dress_query_features.npy").astype(np.float32)[:N]
Gf = np.load(FEAT / "dress_gallery_features.npy").astype(np.float32)
r_base = tr(Qf @ Gf.T)
print(f"probe 基线 R@10 {r10(PROBE, r_base):.2f} | holdout 基线 R@10 {r10(HOLD, r_base):.2f}")

results = []
for g, d, b in itertools.product([0.1, 0.2, 0.25, 0.3, 0.4], [0.0, 0.05, 0.1, 0.15, 0.2], [0.1, 0.15, 0.2, 0.25, 0.3]):
    if g + d + b > 1.0: continue
    S = (1 - g - d - b) * G[:N] + g * C[:N] + d * A[:N] + b * V
    r = tr(S)
    results.append((r10(PROBE, r), r10(HOLD, r), g, d, b))

results.sort(reverse=True)
print("\nprobe 上最好的 8 个配置：")
for p, h, g, d, b in results[:8]:
    print(f"  γ={g:<5} δ={d:<5} β={b:<5} probe {p:6.2f}  holdout {h:6.2f}")

# 按 holdout 排序（只作参考，不能用来选）
print("\nholdout 上最好的 5 个配置（仅供参考）：")
for p, h, g, d, b in sorted(results, key=lambda x: -x[1])[:5]:
    print(f"  γ={g:<5} δ={d:<5} β={b:<5} probe {p:6.2f}  holdout {h:6.2f}")

# 现方案
p0, h0 = next((p, h) for p, h, g, d, b in results if (g, d, b) == (0.25, 0.1, 0.15))
print(f"\n现方案 γ=0.25 δ=0.1 β=0.15: probe {p0:.2f}  holdout {h0:.2f}")
print(f"probe 最优相对现方案的 holdout 差: {results[0][1]-h0:+.2f}pp（若为负，说明按 probe 调参没有带来 holdout 收益）")
