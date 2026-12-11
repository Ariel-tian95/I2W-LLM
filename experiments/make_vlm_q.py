# -*- coding: utf-8 -*-
"""把前 1000 条 dress 查询的 VLM 描述编码成 768 维查询向量，供 Kaggle 端融合使用。"""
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
OUT = ROOT / ".tmp/kaggle_vlm_q"; OUT.mkdir(parents=True, exist_ok=True)
D1 = ROOT / ".tmp/out_vlm_p2b/vlm_p2/descriptions.json"
D2 = ROOT / "descriptions.json"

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
assert all(r["candidate"] == caps[i]["candidate"] for i, r in enumerate(rows))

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
    texts.append(" ".join(s.split()) + " , dress")     # T5 模板

qv = emb(texts)
qv /= np.maximum(np.linalg.norm(qv, axis=1, keepdims=True), 1e-9)
np.save(OUT / "vlm_q_dress.npy", qv.astype(np.float32))
(OUT / "meta.json").write_text(json.dumps({
    "n": len(qv), "template": "T5", "note": "前 N 条 dress 查询，顺序同 cap.dress.val.json",
    "candidates": [r["candidate"] for r in rows][:5],
}, ensure_ascii=False, indent=1), encoding="utf-8")
print("saved", qv.shape, OUT / "vlm_q_dress.npy")
