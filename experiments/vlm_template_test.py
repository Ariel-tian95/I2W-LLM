# -*- coding: utf-8 -*-
"""模板变体：同样是整句编码，换措辞/结构看 R@10 有没有变化。"""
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
def F(r):
    js = r["json"] or {}; d = {}
    for k in W:
        v = js.get(k, [])
        if isinstance(v, str): v = [v] if v else []
        d[k] = [str(x).strip().lower() for x in v if str(x).strip()]
    return d
dfs = [F(r) for r in rows]

def T1(d):  # 现方案
    head = " ".join(d["color"][:2] + d["sleeve"][:1] + d["length"][:1] + d["silhouette"][:1]).strip()
    tail = ", ".join(d["details"][:3] + d["neckline"][:1])
    s = "a photo of a " + head + " dress"
    return (" ".join((s + (" with " + tail if tail else "")).split()))

def T2(d):  # 更口语、字段带介词
    parts = ["a " + " ".join(d["color"][:2]) + " " + " ".join(d["silhouette"][:1]) + " dress"]
    if d["length"]: parts.append("in " + d["length"][0] + " length")
    if d["sleeve"]: parts.append("with " + d["sleeve"][0] + " sleeves")
    if d["neckline"]: parts.append("and a " + d["neckline"][0] + " neckline")
    if d["details"]: parts.append(", " + ", ".join(d["details"][:3]))
    return " ".join(" ".join(parts).split())

def T3(d):  # 逐字段成句再平均
    sents = []
    if d["color"]: sents.append("a photo of a " + " ".join(d["color"][:2]) + " dress")
    if d["sleeve"]: sents.append("a photo of a dress with " + d["sleeve"][0] + " sleeves")
    if d["length"]: sents.append("a photo of a " + d["length"][0] + " dress")
    if d["silhouette"]: sents.append("a photo of a " + d["silhouette"][0] + " dress")
    if d["neckline"]: sents.append("a photo of a dress with a " + d["neckline"][0] + " neckline")
    for x in d["details"][:3]: sents.append("a photo of a dress with " + x)
    return sents or ["a photo of a dress"]

def T4(d):  # 去掉 "a photo of"，直接从品类说起
    s = T1(d).replace("a photo of a ", "a ")
    return s

def T5(d):  # 加上品类强调两次
    s = T1(d)
    return s + " , dress"

def T6(d):  # 短句，只留最稳的五项
    head = " ".join(d["color"][:1] + d["sleeve"][:1] + d["length"][:1] + d["silhouette"][:1]).strip()
    return " ".join(("a photo of a " + head + " dress").split())

G = np.load(FEAT / "dress_gallery_features.npy").astype(np.float32)
Q = np.load(FEAT / "dress_query_features.npy").astype(np.float32)[START:END]
gids = json.loads((FEAT / "dress_gallery_ids.json").read_text(encoding="utf-8"))
tids = json.loads((FEAT / "dress_target_ids.json").read_text(encoding="utf-8"))[START:END]
gi = {g: i for i, g in enumerate(gids)}; tgt = np.array([gi[t] for t in tids]); n = len(tgt)

def ranks(s):
    o = np.argsort(-s, axis=1)
    return np.array([int(np.where(o[i] == tgt[i])[0][0]) + 1 for i in range(n)])
def mc(a, b, k=10):
    x = a <= k; y = b <= k
    f = int((x & ~y).sum()); br = int((~x & y).sum()); t = f + br
    if t == 0: return f, br, 1.0
    p = sum(math.comb(t, i) for i in range(min(f, br) + 1)) / 2 ** t * 2
    return f, br, min(1.0, p)

r_base = ranks(Q @ G.T)
print(f"基线 R@10 {(r_base<=10).mean()*100:.2f}  R@50 {(r_base<=50).mean()*100:.2f}")

def run(tag, vec):
    vec = vec / np.maximum(np.linalg.norm(vec, axis=1, keepdims=True), 1e-9)
    best = None
    for b in (0.1, 0.15, 0.2, 0.3):
        q = Q + b * vec; q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9)
        r = ranks(q @ G.T); v = (r <= 10).mean() * 100
        if best is None or v > best[1]: best = (b, v, r)
    b, v, r = best
    f, br, p = mc(r, r_base)
    print(f"  {tag:14s} β={b:<4} R@10 {v:6.2f}  修复{f:3d}/破坏{br:3d} p={p:.4f}")

run("T1 现方案", emb([T1(d) for d in dfs]))
run("T2 口语化", emb([T2(d) for d in dfs]))
avg = []
for d in dfs:
    e = emb(T3(d)); avg.append(e.mean(0))
run("T3 逐字段平均", np.stack(avg))
run("T4 去photo", emb([T4(d) for d in dfs]))
run("T5 重复品类", emb([T5(d) for d in dfs]))
run("T6 只留五项", emb([T6(d) for d in dfs]))
