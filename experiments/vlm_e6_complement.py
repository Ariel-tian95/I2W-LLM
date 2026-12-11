# -*- coding: utf-8 -*-
"""VLM 路线与 E6（三带局部+多裁剪+属性提示词）的互补性分析。

只比较"查询是否进前 10"，看两种方法修复的是不是同一批查询。
若修复集合重叠少，说明两条路线可以叠加，并给出叠加的理论上限。
"""
import json, sys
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
E6 = ROOT / "I2W-experiment/results/e6/e6_out/ranks/score_g0.25_d0.1_dress.npy"
D1 = ROOT / ".tmp/out_vlm_p2b/vlm_p2/descriptions.json"   # 0–199
D2 = ROOT / "descriptions.json"                            # 200–999
BETA = 0.15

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

rows = json.loads(Path(D1).read_text(encoding="utf-8")) + json.loads(Path(D2).read_text(encoding="utf-8"))
caps = json.loads((ROOT / ".tmp/cap.dress.val.json").read_text(encoding="utf-8"))
assert all(r["candidate"] == caps[i]["candidate"] for i, r in enumerate(rows)), "顺序不一致"
N = len(rows); print(f"VLM 描述 {N} 条，顺序校验通过")

W = {"color": 1.0, "sleeve": 1.0, "silhouette": 1.0, "length": 1.0, "details": 0.8, "neckline": 0.4, "pattern": 0.8}
texts = []
for r in rows:
    js = r["json"] or {}
    g = lambda k: ([js.get(k)] if isinstance(js.get(k), str) else (js.get(k) or []))
    d = {k: [str(x).strip().lower() for x in g(k) if str(x).strip()] for k in W}
    head = " ".join((d["color"][:2] + d["sleeve"][:1] + d["length"][:1] + d["silhouette"][:1])).strip()
    tail = ", ".join(d["details"][:3] + d["neckline"][:1])
    s = "a photo of a " + head + " dress"
    if tail: s += " with " + tail
    texts.append(" ".join(s.split()))
qv = emb(texts); qv /= np.maximum(np.linalg.norm(qv, axis=1, keepdims=True), 1e-9)

G = np.load(FEAT / "dress_gallery_features.npy").astype(np.float32)
Q = np.load(FEAT / "dress_query_features.npy").astype(np.float32)[:N]
gids = json.loads((FEAT / "dress_gallery_ids.json").read_text(encoding="utf-8"))
tids = json.loads((FEAT / "dress_target_ids.json").read_text(encoding="utf-8"))[:N]
gi = {g: i for i, g in enumerate(gids)}; tgt = np.array([gi[t] for t in tids])
base_r = np.load(FEAT / "dress_target_ranks.npy")[:N]
e6_r = np.load(E6)[:N]

def ranks(s):
    o = np.argsort(-s, axis=1)
    return np.array([int(np.where(o[i] == tgt[i])[0][0]) + 1 for i in range(len(tgt))])

q = Q + BETA * qv; q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9)
vlm_r = ranks(q @ G.T)

for lo, hi, tag in ((0, N, "全部"), (200, N, "holdout 200–999")):
    b = (base_r[lo:hi] <= 10); v = (vlm_r[lo:hi] <= 10); e = (e6_r[lo:hi] <= 10)
    nb, nv, ne = b.sum(), v.sum(), e.sum()
    both_ve = (v & e).sum(); only_v = (v & ~e).sum(); only_e = (e & ~v).sum()
    union = (v | e).sum(); neither = (~v & ~e).sum()
    print(f"\n[{tag}] n={hi-lo}")
    print(f"  基线命中        {nb:4d}  ({nb/(hi-lo)*100:.2f}%)")
    print(f"  VLM  β=0.15     {nv:4d}  ({nv/(hi-lo)*100:.2f}%, vs 基线 {(v&~b).sum():+d})")
    print(f"  E6              {ne:4d}  ({ne/(hi-lo)*100:.2f}%, vs 基线 {(e&~b).sum():+d})")
    print(f"  两者共同修好    {both_ve:4d}   仅 VLM 修好 {only_v:4d}   仅 E6 修好 {only_e:4d}")
    print(f"  并集上限        {union:4d}  ({union/(hi-lo)*100:.2f}%, 相对基线 {(union-nb)/(hi-lo)*100:+.2f}pp)")
    print(f"  两者都没修好    {neither:4d}")
