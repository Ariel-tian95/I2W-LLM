# -*- coding: utf-8 -*-
"""把某一品类的大模型描述编码成查询向量，供 Kaggle 端融合使用。

用法：
    python make_vlm_q_cat.py shirt .tmp/out_shirt/vlm_shirt/descriptions.json
    python make_vlm_q_cat.py toptee <path>/descriptions.json
输出：.tmp/kaggle_vlm_q2/vlm_q_<category>.npy
"""
import json, sys
from pathlib import Path
import numpy as np, torch

CAT = sys.argv[1]
DESC = Path(sys.argv[2])
ROOT = Path("g:/大学/课程/商务大数据分析")
sys.path.insert(0, str(ROOT / ".tmp/repo_min"))
try:
    from pkg_resources import packaging; import packaging.version
except Exception:
    pass
from model.model import build_model
from third_party.open_clip.simple_tokenizer import SimpleTokenizer

TOK = SimpleTokenizer(); CTX = 77
WORD = {"toptee": "top"}.get(CAT, CAT)
OUT = ROOT / ".tmp/kaggle_vlm_q2"; OUT.mkdir(parents=True, exist_ok=True)

ck = torch.load(ROOT / "Composed-Image-Retrieval/checkpoints/context_i2w/epoch_30.pt",
                map_location="cpu", weights_only=False)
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

rows = json.loads(DESC.read_text(encoding="utf-8"))
cap_path = ROOT / ".tmp" / f"cap.{CAT}.val.json"
if not cap_path.exists():
    import urllib.request
    urllib.request.urlretrieve(
        f"https://raw.githubusercontent.com/XiaoxiaoGuo/fashion-iq/master/captions/cap.{CAT}.val.json", cap_path)
caps = json.loads(cap_path.read_text(encoding="utf-8"))
assert len(rows) == len(caps), f"条数不符 {len(rows)} vs {len(caps)}"
bad = [i for i, (r, c) in enumerate(zip(rows, caps)) if r["candidate"] != c["candidate"]]
assert not bad, f"顺序不一致，首个 {bad[:3]}"
print(f"{CAT}: {len(rows)} 条，顺序校验通过")

W = {"color": 1.0, "sleeve": 1.0, "silhouette": 1.0, "length": 1.0, "details": 0.8, "neckline": 0.4, "pattern": 0.8}
texts = []
for r in rows:
    js = r["json"] or {}
    g = lambda k: ([js.get(k)] if isinstance(js.get(k), str) else (js.get(k) or []))
    d = {k: [str(x).strip().lower() for x in g(k) if str(x).strip()] for k in W}
    head = " ".join((d["color"][:2] + d["sleeve"][:1] + d["length"][:1] + d["silhouette"][:1])).strip()
    tail = ", ".join(d["details"][:3] + d["neckline"][:1])
    s = f"a photo of a {head} {WORD}"
    if tail: s += " with " + tail
    texts.append(" ".join(s.split()) + f" , {WORD}")

qv = emb(texts)
qv /= np.maximum(np.linalg.norm(qv, axis=1, keepdims=True), 1e-9)
np.save(OUT / f"vlm_q_{CAT}.npy", qv.astype(np.float32))
print(f"已保存 {OUT / f'vlm_q_{CAT}.npy'}  {qv.shape}")
print("样例句子：")
for t in texts[:3]: print("  ", t)
