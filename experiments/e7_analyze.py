# -*- coding: utf-8 -*-
"""E7 结果分析：E6 / VLM / E6+VLM 三种方案在 dress 上的逐条对照与显著性。"""
import json, math
from pathlib import Path
import numpy as np

ROOT = Path("g:/大学/课程/商务大数据分析")
FEAT = ROOT / "I2W-experiment/results/phase2/gpu/phase2_out/baseline/features"
E7 = ROOT / ".tmp/e7_out/e7"
G, C, A, V = (np.load(E7 / f"S_{x}_dress.npy") for x in ("e1a", "crop", "attr", "vlm"))
gids = json.loads((E7 / "gallery_ids.json").read_text(encoding="utf-8"))
caps = json.loads((ROOT / ".tmp/cap.dress.val.json").read_text(encoding="utf-8"))
tgt_ids = [c["target"] for c in caps]
gi = {g: i for i, g in enumerate(gids)}
tgt = np.array([gi[t] for t in tgt_ids])

Qf = np.load(FEAT / "dress_query_features.npy").astype(np.float32)
Gf = np.load(FEAT / "dress_gallery_features.npy").astype(np.float32)
gids_local = json.loads((FEAT / "dress_gallery_ids.json").read_text(encoding="utf-8"))
assert gids_local == gids, "图库顺序不一致"
S_base = Qf @ Gf.T

def ranks_of(S):
    o = np.argsort(-S, axis=1)
    r = np.empty_like(o); r[np.arange(len(o))[:, None], o] = np.arange(1, S.shape[1] + 1)
    return r

def true_rank(r):
    return r[np.arange(len(r)), tgt[:len(r)]]

def mcnemar(r_new, r_old, k=10):
    a = r_new <= k; b = r_old <= k
    f = int((a & ~b).sum()); br = int((~a & b).sum()); t = f + br
    if t == 0: return f, br, 1.0
    p = 2 * sum(math.comb(t, i) for i in range(min(f, br) + 1)) / 2 ** t
    return f, br, min(1.0, p)

r_base = ranks_of(S_base)
S_e6 = 0.65 * G + 0.25 * C + 0.10 * A
r_e6 = ranks_of(S_e6)

# VLM 单独（用原始组合查询 + β）
QV = np.load(ROOT / ".tmp/kaggle_vlm_q/vlm_q_dress.npy")
qv = QV / np.maximum(np.linalg.norm(QV, axis=1, keepdims=True), 1e-9)
r_vlm = ranks_of((Qf[:len(qv)] @ Gf.T) + 0.15 * (qv @ Gf.T))

betas = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3]
N = len(qv)
for lo, hi, tag in ((0, N, "前 1000 条"), (200, N, "holdout 200–999")):
    print(f"\n===== {tag}（n={hi-lo}）=====")
    print(f"{'方案':<18}{'R@10':>8}{'R@50':>8}{'vs基线':>9}{'修复/破坏':>11}{'p':>9}")
    def line(name, r, k=10):
        rn = true_rank(r)[lo:hi]
        rb = true_rank(r_base)[lo:hi]
        f, br, p = mcnemar(rn, rb)
        d = (rn <= 10).mean() * 100 - (rb <= 10).mean() * 100
        print(f"{name:<18}{(rn<=10).mean()*100:8.2f}{(rn<=50).mean()*100:8.2f}{d:+9.2f}{f'{f}/{br}':>11}{p:9.4f}")
    line("基线", r_base)
    line("E6", r_e6)
    line("VLM 单用 β=.15", r_vlm)
    for b in betas[1:]:
        S = S_e6[:N] + b * V[:N]
        r = ranks_of(S)
        line(f"E6+VLM β={b}", r)
