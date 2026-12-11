# -*- coding: utf-8 -*-
"""在 holdout 上比较"融合"与"重排"两种用法。

融合：q = normalize(q_ctx + β·q_vlm)，全局重算相似度
重排：只对基线前 K 名重新打分 score = sim + γ·vlm_sim，K 名以外不动
"""
import json, sys, math
from pathlib import Path
import numpy as np, torch

ROOT = Path("g:/大学/课程/商务大数据分析")
sys.path.insert(0, str(ROOT / ".tmp/repo_min"))
try:
    from pkg_resources import packaging; import packaging.version
except Exception:
    pass
from model.model import build_model
from third_party.open_clip.simple_tokenizer import SimpleTokenizer

TOK = SimpleTokenizer(); CTX = 77
FEAT = ROOT / "I2W-experiment/results/phase2/gpu/phase2_out/baseline/features"
START, END = 200, 1000
DESC = ROOT / "descriptions.json"

ck = torch.load(ROOT / "Composed-Image-Retrieval/checkpoints/context_i2w/epoch_30.pt", map_location="cpu", weights_only=False)
sd = {k.removeprefix("module."): v for k, v in ck["state_dict"].items()}
model = build_model(sd).float().eval(); del ck, sd

def to_ids(t):
    a = [TOK.encoder["<|startoftext|>"]] + TOK.encode(t)[:CTX - 2] + [TOK.encoder["<|endoftext|>"]]
    r = torch.zeros(CTX, dtype=torch.long); r[:len(a)] = torch.tensor(a); return r

@torch.no_grad()
def emb(texts, bs=64):
    out = []
    for i in range(0, len(texts), bs):
        f = model.encode_text(torch.stack([to_ids(x) for x in texts[i:i + bs]]))
        out.append((f / f.norm(dim=-1, keepdim=True)).numpy())
    return np.concatenate(out)

rows = json.load(open(DESC, encoding="utf-8"))
W = {"color": 1.0, "sleeve": 1.0, "silhouette": 1.0, "length": 1.0, "details": 0.8, "neckline": 0.4, "pattern": 0.8}
def fields(r):
    js = r["json"] or {}; d = {}
    for k in W:
        v = js.get(k, [])
        if isinstance(v, str): v = [v] if v else []
        d[k] = [str(x).strip().lower() for x in v if str(x).strip()]
    return d

texts, nfield = [], []
for r in rows:
    f = fields(r)
    nfield.append(sum(1 for k in W if f[k]))
    head = " ".join((f["color"][:2] + f["sleeve"][:1] + f["length"][:1] + f["silhouette"][:1])).strip()
    tail = ", ".join(f["details"][:3] + f["neckline"][:1])
    s = "a photo of a " + head + " dress"
    if tail: s += " with " + tail
    texts.append(" ".join(s.split()))
qv = emb(texts); qv /= np.maximum(np.linalg.norm(qv, axis=1, keepdims=True), 1e-9)

G = np.load(FEAT / "dress_gallery_features.npy").astype(np.float32)
Q = np.load(FEAT / "dress_query_features.npy").astype(np.float32)[START:END]
gids = json.loads((FEAT / "dress_gallery_ids.json").read_text(encoding="utf-8"))
tids = json.loads((FEAT / "dress_target_ids.json").read_text(encoding="utf-8"))[START:END]
gi = {g: i for i, g in enumerate(gids)}; tgt = np.array([gi[t] for t in tids])
n, m = len(tgt), len(gids)

def ranks(s):
    o = np.argsort(-s, axis=1)
    return np.array([int(np.where(o[i] == tgt[i])[0][0]) + 1 for i in range(n)])

def mcnemar(r_new, r_base, k=10):
    a = r_new <= k; b = r_base <= k
    fix = int((a & ~b).sum()); brk = int((~a & b).sum()); t = fix + brk
    if t == 0: return fix, brk, 1.0
    p = sum(math.comb(t, i) for i in range(min(fix, brk) + 1)) / 2 ** t * 2
    return fix, brk, min(1.0, p)

S = Q @ G.T
r_base = ranks(S)
base10 = (r_base <= 10).mean() * 100
base50 = (r_base <= 50).mean() * 100
print(f"holdout n={n}  基线 R@10 {base10:.2f}  R@50 {base50:.2f}")

def show(tag, r):
    f, b, p = mcnemar(r, r_base)
    print(f"  {tag:34s} R@10 {(r<=10).mean()*100:6.2f}  修复{f:3d}/破坏{b:3d} p={p:.4f}")

# 1. 全局融合（现有方案）
for b in (0.10, 0.15, 0.20):
    q = Q + b * qv; q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9)
    show(f"融合 β={b}", ranks(q @ G.T))

# 2. 只对前 K 名重排
order = np.argsort(-S, axis=1)
for K in (20, 50, 100):
    for g in (0.05, 0.1, 0.2, 0.3, 0.5, 1.0):
        S2 = S.copy()
        for i in range(n):
            idx = order[i, :K]
            S2[i, idx] = S[i, idx] + g * (G[idx] @ qv[i])
        show(f"重排 K={K} γ={g}", ranks(S2))

# 3. 融合 + 重排
q = Q + 0.15 * qv; q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9)
S3 = q @ G.T; o3 = np.argsort(-S3, axis=1)
for K in (20, 50):
    for g in (0.1, 0.2, 0.5):
        S4 = S3.copy()
        for i in range(n):
            idx = o3[i, :K]
            S4[i, idx] = S3[i, idx] + g * (G[idx] @ qv[i])
        show(f"融合0.15+重排 K={K} γ={g}", ranks(S4))

# 4. 自适应 β：描述字段越少，权重越小
nf = np.array(nfield, dtype=np.float32)
beta = np.where(nf >= 5, 0.15, np.where(nf >= 3, 0.10, 0.05))
q = Q + beta[:, None] * qv; q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9)
show("自适应 β（按字段数）", ranks(q @ G.T))
print(f"  字段数分布: {np.bincount(nf.astype(int))}")
