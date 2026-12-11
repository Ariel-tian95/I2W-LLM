# -*- coding: utf-8 -*-
"""dress 全量 2,017 条：E6 + VLM 融合的最终结果。

分段报告：
  probe   0–199      选 β 用
  holdout 200–999    验证用
  fresh   1000–2016  全新未触碰（β 也没在这上面选过）
"""
import json, math, sys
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
E7 = ROOT / ".tmp/e7_out/e7"
D1 = ROOT / ".tmp/out_vlm_p2b/vlm_p2/descriptions.json"
D2 = ROOT / "descriptions.json"
D3 = ROOT / ".tmp/out_full/vlm_p2_start1000/descriptions.json"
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

rows = []
for p in (D1, D2, D3):
    rows += json.loads(Path(p).read_text(encoding="utf-8"))
caps = json.loads((ROOT / ".tmp/cap.dress.val.json").read_text(encoding="utf-8"))
assert len(rows) == len(caps) == 2017, (len(rows), len(caps))
bad = [i for i, (r, c) in enumerate(zip(rows, caps)) if r["candidate"] != c["candidate"]]
print(f"顺序校验：{len(rows)-len(bad)}/{len(rows)} 一致" + ("" if not bad else f"，首个不一致 {bad[0]}"))
assert not bad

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
    texts.append(" ".join(s.split()) + " , dress")
qv = emb(texts); qv /= np.maximum(np.linalg.norm(qv, axis=1, keepdims=True), 1e-9)

Qf = np.load(FEAT / "dress_query_features.npy").astype(np.float32)
Gf = np.load(FEAT / "dress_gallery_features.npy").astype(np.float32)
gids = json.loads((E7 / "gallery_ids.json").read_text(encoding="utf-8"))
assert gids == json.loads((FEAT / "dress_gallery_ids.json").read_text(encoding="utf-8"))
gi = {g: i for i, g in enumerate(gids)}
tgt = np.array([gi[c["target"]] for c in caps])

def tr(S):
    o = np.argsort(-S, axis=1)
    r = np.empty_like(o); r[np.arange(len(o))[:, None], o] = np.arange(1, S.shape[1] + 1)
    return r[np.arange(len(o)), tgt]

def mc(a, b, k=10):
    x = a <= k; y = b <= k
    f = int((x & ~y).sum()); br = int((~x & y).sum()); t = f + br
    return f, br, (1.0 if t == 0 else min(1.0, 2 * sum(math.comb(t, i) for i in range(min(f, br) + 1)) / 2 ** t))

r_base = tr(Qf @ Gf.T)
S_vlm = qv @ Gf.T

SEG = [("全量", 0, 2017), ("probe 0–199", 0, 200), ("holdout 200–999", 200, 1000), ("fresh 1000–2016", 1000, 2017)]

print(f"\n{'分段':<18}{'方案':<16}{'R@10':>8}{'R@50':>8}{'ΔR@10':>9}{'修复/破坏':>11}{'p':>9}")
for tag, lo, hi in SEG:
    for name, S in (("基线", Qf @ Gf.T),
                    ("E6", 0.65 * np.load(E7 / "S_e1a_dress.npy") + 0.25 * np.load(E7 / "S_crop_dress.npy") + 0.10 * np.load(E7 / "S_attr_dress.npy")),
                    ("E6+VLM β=.15", (0.50 * np.load(E7 / "S_e1a_dress.npy") + 0.25 * np.load(E7 / "S_crop_dress.npy") + 0.10 * np.load(E7 / "S_attr_dress.npy") + BETA * S_vlm))):
        rr = tr(S)[lo:hi]
        rb = r_base[lo:hi]
        f, br, p = mc(rr, rb)
        d = (rr <= 10).mean() * 100 - (rb <= 10).mean() * 100
        print(f"{tag:<18}{name:<16}{(rr<=10).mean()*100:8.2f}{(rr<=50).mean()*100:8.2f}{d:+9.2f}{f'{f}/{br}':>11}{p:9.4f}")
    print()

np.save(ROOT / ".tmp/vlm_q_dress_full.npy", qv.astype(np.float32))
print("已保存全量 VLM 查询向量 .tmp/vlm_q_dress_full.npy", qv.shape)
