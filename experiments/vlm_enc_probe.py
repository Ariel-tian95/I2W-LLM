# -*- coding: utf-8 -*-
"""诊断：VLM 独立查询只有 R@10=1.5，是描述不好还是"裸短语编码"不好？

对同一批 VLM 描述，比较三种文本编码方式：
  A bare    : 直接编码 "silver" / "short sleeve"
  B photo   : "a photo of a {phrase}"
  C sentence: 把字段拼成一句 "a photo of a {color} {sleeve} {length} {silhouette} dress, {details}"
"""
import json, os, sys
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
DESC = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / ".tmp/out_vlm_p2b/vlm_p2/descriptions.json"
W = {"color": 1.0, "sleeve": 1.0, "silhouette": 1.0, "length": 1.0, "details": 0.8, "neckline": 0.4, "pattern": 0.8}

ck = torch.load(ROOT / "Composed-Image-Retrieval/checkpoints/context_i2w/epoch_30.pt", map_location="cpu", weights_only=False)
sd = {k.removeprefix("module."): v for k, v in ck["state_dict"].items()}
model = build_model(sd).float().eval(); del ck, sd

def to_ids(t):
    ids = [TOK.encoder["<|startoftext|>"]] + TOK.encode(t)[:CTX - 2] + [TOK.encoder["<|endoftext|>"]]
    r = torch.zeros(CTX, dtype=torch.long); r[:len(ids)] = torch.tensor(ids); return r

@torch.no_grad()
def emb_batch(texts, bs=64):
    out = []
    for i in range(0, len(texts), bs):
        chunk = texts[i:i + bs]
        t = torch.stack([to_ids(x) for x in chunk])
        f = model.encode_text(t)
        out.append((f / f.norm(dim=-1, keepdim=True)).numpy())
    return np.concatenate(out)

rows = json.load(open(DESC, encoding="utf-8"))
print("描述条数:", len(rows))

def fields(r):
    js = r["json"] or {}
    d = {}
    for k in W:
        v = js.get(k, [])
        if isinstance(v, str): v = [v] if v else []
        d[k] = [str(x).strip().lower() for x in v if str(x).strip()]
    return d

# ---- A: bare phrase, 字段加权平均 ----
def build_bare():
    flat, meta = [], []
    for i, r in enumerate(rows):
        f = fields(r)
        for k, w in W.items():
            for p in f[k]:
                flat.append(p); meta.append((i, w))
    E = emb_batch(flat)
    acc = np.zeros((len(rows), 768), np.float32); wsum = np.zeros(len(rows), np.float32)
    for e, (i, w) in zip(E, meta):
        acc[i] += w * e; wsum[i] += w
    return acc / np.maximum(wsum[:, None], 1e-6), flat

# ---- B: "a photo of a {phrase}" ----
def build_photo():
    flat, meta = [], []
    for i, r in enumerate(rows):
        f = fields(r)
        for k, w in W.items():
            for p in f[k]:
                flat.append(f"a photo of a {p}"); meta.append((i, w))
    E = emb_batch(flat)
    acc = np.zeros((len(rows), 768), np.float32); wsum = np.zeros(len(rows), np.float32)
    for e, (i, w) in zip(E, meta):
        acc[i] += w * e; wsum[i] += w
    return acc / np.maximum(wsum[:, None], 1e-6), flat

# ---- C: 整句 ----
def build_sentence():
    texts = []
    for r in rows:
        f = fields(r)
        parts = []
        parts += f["color"][:2]
        parts += f["sleeve"][:1]
        parts += [x for x in f["length"][:1]]
        parts += f["silhouette"][:1]
        head = " ".join(parts).strip()
        tail = ", ".join(f["details"][:3] + f["neckline"][:1])
        s = "a photo of a " + (head if head else "") + " dress"
        if tail: s += " with " + tail
        texts.append(" ".join(s.split()))
    return emb_batch(texts), texts

G = np.load(FEAT / "dress_gallery_features.npy").astype(np.float32)
Q = np.load(FEAT / "dress_query_features.npy").astype(np.float32)[:len(rows)]
gids = json.loads((FEAT / "dress_gallery_ids.json").read_text(encoding="utf-8"))
tids = json.loads((FEAT / "dress_target_ids.json").read_text(encoding="utf-8"))[:len(rows)]
gidx = {g: i for i, g in enumerate(gids)}; tgt = np.array([gidx[t] for t in tids])

def R(s, k=10):
    o = np.argsort(-s, axis=1)
    return float(np.mean([int(np.where(o[i] == tgt[i])[0][0]) + 1 <= k for i in range(len(tgt))]) * 100)

print(f"\n基线（前 {len(rows)} 条）  R@10 {R(Q @ G.T):.2f}  R@50 {R(Q @ G.T, 50):.2f}")
for name, fn in (("A bare", build_bare), ("B photo", build_photo), ("C sentence", build_sentence)):
    E, dbg = fn()
    n = np.linalg.norm(E, axis=1, keepdims=True); E = E / np.maximum(n, 1e-9)
    print(f"{name:11s} R@10 {R(E @ G.T):6.2f}  R@50 {R(E @ G.T, 50):6.2f}   e.g. {dbg[:2]}")
    np.save(ROOT / f".tmp/vlmq_{name.split()[0].lower()}.npy", E)
