# -*- coding: utf-8 -*-
"""Holdout 验证：第 200–1000 条 dress 查询（不参与选 β）。

对比：基线 / VLM 整句融合（β 扫描）/ 常数先验对照 / 随机对照。
显著性：逐条配对 McNemar（精确二项）。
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
CKPT = ROOT / "Composed-Image-Retrieval/checkpoints/context_i2w/epoch_30.pt"
DESC = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "descriptions.json"

ck = torch.load(CKPT, map_location="cpu", weights_only=False)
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
assert len(rows) == END - START, f"条数 {len(rows)} != {END-START}"

# ---- 顺序校验：必须和 cap 文件第 200–1000 条对得上 ----
caps = json.loads((ROOT / ".tmp/cap.dress.val.json").read_text(encoding="utf-8"))[START:END]
bad = [i for i, (r, c) in enumerate(zip(rows, caps)) if r["candidate"] != c["candidate"]]
print(f"顺序校验：{len(rows)-len(bad)}/{len(rows)} 条候选 id 与 cap[{START}:{END}] 一致"
      + ("" if not bad else f"  ✗ 首个不一致 idx={bad[0]}"))
if bad:
    sys.exit("顺序不一致，停止")

W = {"color": 1.0, "sleeve": 1.0, "silhouette": 1.0, "length": 1.0, "details": 0.8, "neckline": 0.4, "pattern": 0.8}
def fields(r):
    js = r["json"] or {}; d = {}
    for k in W:
        v = js.get(k, [])
        if isinstance(v, str): v = [v] if v else []
        d[k] = [str(x).strip().lower() for x in v if str(x).strip()]
    return d

texts = []
for r in rows:
    f = fields(r)
    head = " ".join((f["color"][:2] + f["sleeve"][:1] + f["length"][:1] + f["silhouette"][:1])).strip()
    tail = ", ".join(f["details"][:3] + f["neckline"][:1])
    s = "a photo of a " + head + " dress"
    if tail: s += " with " + tail
    texts.append(" ".join(s.split()))
qv = emb(texts)
qv /= np.maximum(np.linalg.norm(qv, axis=1, keepdims=True), 1e-9)

G = np.load(FEAT / "dress_gallery_features.npy").astype(np.float32)
Q = np.load(FEAT / "dress_query_features.npy").astype(np.float32)[START:END]
gids = json.loads((FEAT / "dress_gallery_ids.json").read_text(encoding="utf-8"))
tids = json.loads((FEAT / "dress_target_ids.json").read_text(encoding="utf-8"))[START:END]
gi = {g: i for i, g in enumerate(gids)}; tgt = np.array([gi[t] for t in tids])

def hitmask(s, k=10):
    o = np.argsort(-s, axis=1)
    return np.array([int(np.where(o[i] == tgt[i])[0][0]) + 1 <= k for i in range(len(tgt))], dtype=bool)
def R(m): return float(m.mean() * 100)

base = hitmask(Q @ G.T)
print(f"\n〔holdout {START}–{END}，n={len(rows)}〕")
print(f"基线                 R@10 {R(base):6.2f}  R@50 {R(hitmask(Q@G.T,50)):6.2f}")
print(f"VLM 独立             R@10 {R(hitmask(qv@G.T)):6.2f}  R@50 {R(hitmask(qv@G.T,50)):6.2f}")

def mcnemar(a, b):
    """a=新方案命中, b=基线命中；返回 (修复数, 破坏数, 精确二项 p)"""
    fix = int((a & ~b).sum()); brk = int((~a & b).sum())
    n = fix + brk
    if n == 0: return fix, brk, 1.0
    k = min(fix, brk)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n * 2
    return fix, brk, min(1.0, p)

print("\n=== β 扫描（holdout，未参与调参）===")
best = None
for b in (0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.8, 1.0):
    q = Q + b * qv; q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-9)
    s = q @ G.T; h = hitmask(s); h50 = hitmask(s, 50)
    d = R(h) - R(base); fx, bk, p = mcnemar(h, base)
    star = "  ←" if best is None or d > best[1] else ""
    if best is None or d > best[1]: best = (b, d, h)
    print(f"  β={b:<4} R@10 {R(h):6.2f} ({d:+.2f}pp)  R@50 {R(h50):6.2f}  修复{fx}/破坏{bk} p={p:.3f}{star}")

# 对照
prior = emb(["a photo of a dress"])[0]
for name, vec in (("常数先验 a dress", prior),):
    for b in (0.1, 0.15, 0.3):
        q = Q + b * vec; q /= np.linalg.norm(q, axis=1, keepdims=True)
        h = hitmask(q @ G.T); fx, bk, p = mcnemar(h, base)
        print(f"  {name} β={b:<4} R@10 {R(h):6.2f} ({R(h)-R(base):+.2f}pp) 修复{fx}/破坏{bk} p={p:.3f}")
rng = np.random.default_rng(0); r = rng.normal(size=768).astype(np.float32); r /= np.linalg.norm(r)
for b in (0.15,):
    q = Q + b * r; q /= np.linalg.norm(q, axis=1, keepdims=True)
    h = hitmask(q @ G.T); fx, bk, p = mcnemar(h, base)
    print(f"  随机向量     β={b:<4} R@10 {R(h):6.2f} ({R(h)-R(base):+.2f}pp) 修复{fx}/破坏{bk} p={p:.3f}")
