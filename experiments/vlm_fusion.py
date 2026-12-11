# -*- coding: utf-8 -*-
"""P2 评估：VLM 描述 → 独立查询 + 与组合查询融合（dress 前 200 条）。"""
import json, os, sys
from pathlib import Path
import numpy as np, torch
ROOT=Path("g:/大学/课程/商务大数据分析")
sys.path.insert(0,str(ROOT/".tmp/repo_min"))
try:
    from pkg_resources import packaging; import packaging.version
except Exception: pass
from model.model import build_model
from third_party.open_clip.simple_tokenizer import SimpleTokenizer
TOK=SimpleTokenizer(); CTX=77
FEAT=ROOT/"I2W-experiment/results/phase2/gpu/phase2_out/baseline/features"
CANDS=[Path(sys.argv[1])] if len(sys.argv)>1 else []
CANDS+=[Path.home()/"vlm_p2_start200/descriptions.json",
        Path.home()/"vlm_p2_start200/vlm_p2_start200/descriptions.json",
        Path.home()/"Downloads/descriptions.json",
        Path.home()/"vlm_p2/vlm_p2/descriptions.json",
        Path.home()/"vlm_p2/descriptions.json",
        ROOT/".tmp/out_vlm_p2/vlm_p2/descriptions.json",
        ROOT/".tmp/out_vlm_p2/descriptions.json"]
DESC=next((p for p in CANDS if p.exists()), None)
if DESC is None:
    sys.exit("找不到 descriptions.json，试过：\n" + "\n".join(str(p) for p in CANDS))
print("描述文件:", DESC)
W={"color":1.0,"sleeve":1.0,"silhouette":1.0,"length":1.0,"details":0.8,"neckline":0.4,"pattern":0.8}

ck=torch.load(ROOT/"Composed-Image-Retrieval/checkpoints/context_i2w/epoch_30.pt",map_location="cpu",weights_only=False)
sd={k.removeprefix("module."):v for k,v in ck["state_dict"].items()}
model=build_model(sd).float().eval(); del ck,sd
@torch.no_grad()
def emb(t):
    ids=[TOK.encoder["<|startoftext|>"]]+TOK.encode(t)[:CTX-2]+[TOK.encoder["<|endoftext|>"]]
    r=torch.zeros(1,CTX,dtype=torch.long); r[0,:len(ids)]=torch.tensor(ids)
    f=model.encode_text(r)[0]; return (f/f.norm()).numpy()

rows=json.load(open(DESC,encoding="utf-8"))
print("描述条数:",len(rows)," 解析成功:",sum(1 for r in rows if r["json"]))
qv=[]
for r in rows:
    js=r["json"] or {}
    acc=np.zeros(768,dtype=np.float32); wsum=0.0
    for k,w in W.items():
        v=js.get(k,[])
        if isinstance(v,str): v=[v] if v else []
        for phrase in v:
            phrase=str(phrase).strip()
            if not phrase: continue
            acc+=w*emb(phrase); wsum+=w
    qv.append(acc/max(wsum,1e-6))
qv=np.stack(qv)
n=np.linalg.norm(qv,axis=1,keepdims=True); qv=qv/np.maximum(n,1e-9)

G=np.load(FEAT/"dress_gallery_features.npy").astype(np.float32)
Q=np.load(FEAT/"dress_query_features.npy").astype(np.float32)[:len(qv)]
gids=json.loads((FEAT/"dress_gallery_ids.json").read_text(encoding="utf-8"))
tids=json.loads((FEAT/"dress_target_ids.json").read_text(encoding="utf-8"))[:len(qv)]
gidx={g:i for i,g in enumerate(gids)}; tgt=np.array([gidx[t] for t in tids])
sims=Q@G.T
def R(s,k=10):
    o=np.argsort(-s,axis=1)
    return float(np.mean([int(np.where(o[i]==tgt[i])[0][0])+1<=k for i in range(len(tgt))])*100)
print(f"\n基线（前 {len(qv)} 条）      R@10 {R(sims):.2f}  R@50 {R(sims,50):.2f}")
print(f"VLM 独立查询           R@10 {R(qv@G.T):.2f}  R@50 {R(qv@G.T,50):.2f}")
print("\n=== 融合 q_final = normalize(q_ctx + β·q_vlm) ===")
for b in (0.05,0.1,0.15,0.2,0.3,0.5,0.8,1.0):
    q=Q+b*qv; q/=np.maximum(np.linalg.norm(q,axis=1,keepdims=True),1e-9)
    s=q@G.T
    print(f"  β={b:<5} R@10 {R(s):6.2f}  R@50 {R(s,50):6.2f}")
