# -*- coding: utf-8 -*-
"""生成 report/ 用的轻量结果数据，供 notebook 直接加载与展示。"""
import json, math
from pathlib import Path
import numpy as np

ROOT = Path("g:/大学/课程/商务大数据分析")
FEAT = ROOT / "I2W-experiment/results/phase2/gpu/phase2_out/baseline/features"
E7 = ROOT / ".tmp/e7_out/e7"
OUT = ROOT / "I2W-experiment/report/assets"
OUT.mkdir(parents=True, exist_ok=True)

S_e1a = np.load(E7 / "S_e1a_dress.npy")
S_crop = np.load(E7 / "S_crop_dress.npy")
S_attr = np.load(E7 / "S_attr_dress.npy")
qv = np.load(ROOT / ".tmp/vlm_q_dress_full.npy").astype(np.float32)
Gf = np.load(FEAT / "dress_gallery_features.npy").astype(np.float32)
Qf = np.load(FEAT / "dress_query_features.npy").astype(np.float32)
gids = json.loads((E7 / "gallery_ids.json").read_text(encoding="utf-8"))
caps = json.loads((ROOT / ".tmp/cap.dress.val.json").read_text(encoding="utf-8"))
gi = {g: i for i, g in enumerate(gids)}
tgt = np.array([gi[c["target"]] for c in caps])
N = len(tgt)

S_vlm = qv @ Gf.T
S_base = Qf @ Gf.T
S_e6 = 0.65 * S_e1a + 0.25 * S_crop + 0.10 * S_attr

def tr(S):
    o = np.argsort(-S, axis=1)
    r = np.empty_like(o); r[np.arange(len(o))[:, None], o] = np.arange(1, S.shape[1] + 1)
    return r[np.arange(len(o)), tgt]

def mc(a, b, k=10):
    x = a <= k; y = b <= k
    f = int((x & ~y).sum()); br = int((~x & y).sum()); t = f + br
    p = 1.0 if t == 0 else min(1.0, 2 * sum(math.comb(t, i) for i in range(min(f, br) + 1)) / 2 ** t)
    return f, br, p

SEG = {"full": (0, N), "probe": (0, 200), "holdout": (200, 1000), "fresh": (1000, N)}
BETAS = [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4]

r_base = tr(S_base); r_e6 = tr(S_e6); r_vlm = tr(S_base + 0.15 * S_vlm)
r_comb = tr(0.50 * S_e1a + 0.25 * S_crop + 0.10 * S_attr + 0.15 * S_vlm)

# --- 主表 ---
rows = []
for seg, (lo, hi) in SEG.items():
    for name, r in (("baseline", r_base), ("E6", r_e6), ("VLM", r_vlm), ("E6+VLM", r_comb)):
        f, br, p = mc(r[lo:hi], r_base[lo:hi])
        rows.append({"segment": seg, "method": name,
                     "R10": round(float((r[lo:hi] <= 10).mean() * 100), 2),
                     "R50": round(float((r[lo:hi] <= 50).mean() * 100), 2),
                     "fix": f, "break": br, "p": float(f"{p:.6f}")})
(OUT / "main_results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")

# --- β 曲线 ---
bs = []
for b in BETAS:
    S = (1 - 0.25 - 0.10 - b) * S_e1a + 0.25 * S_crop + 0.10 * S_attr + b * S_vlm
    r = tr(S)
    for seg, (lo, hi) in SEG.items():
        bs.append({"beta": b, "segment": seg,
                   "R10": round(float((r[lo:hi] <= 10).mean() * 100), 2),
                   "R50": round(float((r[lo:hi] <= 50).mean() * 100), 2)})
(OUT / "beta_sweep.json").write_text(json.dumps(bs, ensure_ascii=False, indent=1), encoding="utf-8")

# --- 逐条命中，供 notebook 现场重算 ---
np.savez_compressed(OUT / "hits.npz",
                    base10=r_base <= 10, base50=r_base <= 50,
                    e610=r_e6 <= 10, e650=r_e6 <= 50,
                    vlm10=r_vlm <= 10, vlm50=r_vlm <= 50,
                    comb10=r_comb <= 10, comb50=r_comb <= 50)

# --- 互补性 ---
comp = {}
for seg, (lo, hi) in SEG.items():
    b = r_base[lo:hi] <= 10; e = r_e6[lo:hi] <= 10; v = r_vlm[lo:hi] <= 10
    comp[seg] = {"n": hi - lo, "base": int(b.sum()), "e6": int(e.sum()), "vlm": int(v.sum()),
                 "both": int((e & v).sum()), "only_e6": int((e & ~v).sum()),
                 "only_vlm": int((v & ~e).sum()), "union": int((e | v).sum())}
(OUT / "complementarity.json").write_text(json.dumps(comp, ensure_ascii=False, indent=1), encoding="utf-8")

# --- 样例描述 ---
src = [json.loads(Path(p).read_text(encoding="utf-8")) for p in
       (ROOT / ".tmp/out_vlm_p2b/vlm_p2/descriptions.json", ROOT / "descriptions.json",
        ROOT / ".tmp/out_full/vlm_p2_start1000/descriptions.json")]
allrows = sum(src, [])
samples = []
for i in (0, 3, 200, 640, 1000, 1500):
    r = allrows[i]
    samples.append({"index": i, "instruction": r["instruction"], "json": r["json"]})
(OUT / "samples.json").write_text(json.dumps(samples, ensure_ascii=False, indent=1), encoding="utf-8")

print("assets 生成完成：")
for f in sorted(OUT.iterdir()):
    print(f"  {f.name}  {f.stat().st_size/1024:.1f} KB")
