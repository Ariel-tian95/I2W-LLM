# -*- coding: utf-8 -*-
"""把"转移方向"信号接进检索：重排 vs 调查询向量。"""
import csv, json, re
from pathlib import Path
import numpy as np, torch
ROOT=Path("g:/大学/课程/商务大数据分析")
DELIV=ROOT/"Composed-Image-Retrieval/data/memberB/step5b/deliverable"
FEAT=ROOT/"I2W-experiment/results/phase2/gpu/phase2_out/baseline/features"
CAPS=ROOT/"I2W-experiment/data/diagnostics/raw/cap.dress.val.json"
G=np.load(FEAT/"dress_gallery_features.npy").astype(np.float32)
Q=np.load(FEAT/"dress_query_features.npy").astype(np.float32)
gids=json.loads((FEAT/"dress_gallery_ids.json").read_text(encoding="utf-8"))
tids=json.loads((FEAT/"dress_target_ids.json").read_text(encoding="utf-8"))
caps=json.loads(CAPS.read_text(encoding="utf-8"))
gidx={g:i for i,g in enumerate(gids)}
tgt=np.array([gidx[t] for t in tids]); ref=np.array([gidx[c["candidate"]] for c in caps])
fh=json.loads((DELIV/"frozen_heads.json").read_text(encoding="utf-8"))
vocab=json.loads((DELIV/"vocabulary.json").read_text(encoding="utf-8"))["attributes"]
W={}
for a,rec in fh["models"].items():
    ck=torch.load(DELIV/rec["file"],map_location="cpu",weights_only=True)
    W[a]=(ck["state_dict"]["weight"].numpy(),vocab[a]["classes"])
def row(a,c):
    w,cl=W[a]; return w[cl.index(c)] if c in cl else None
AX_S=row("sleeve_length","Long Sleeved")-row("sleeve_length","Short Sleeves")
AX_B=row("color","White")-row("color","Black")
PAT=[(re.compile(r"\b(shorter|shorten)\b"),"sleeve",-1),(re.compile(r"\b(longer|lengthen)\b"),"sleeve",1),
     (re.compile(r"\b(darker|deeper)\b"),"color",-1),(re.compile(r"\b(lighter|brighter|paler)\b"),"color",1)]
SW=re.compile(r"\bsleeve|\barm\b"); CW=re.compile(r"\b(colou?r|shade|tone)\b")
sig=np.zeros((len(Q),len(G)),np.float32); ok=np.zeros(len(Q),bool)
for i,c in enumerate(caps):
    t=" ".join(c["captions"]).lower()
    for p,kind,sgn in PAT:
        if p.search(t):
            if kind=="sleeve" and SW.search(t): ax,hit=sgn*AX_S,True
            elif kind=="color" and (CW.search(t) or "color" in t): ax,hit=sgn*AX_B,True
            else: continue
            if hit:
                d=G@ax; z=(d-d.mean())/(d.std()+1e-6)
                dz=(d-d[ref[i]]); dz=(dz-dz.mean())/(dz.std()+1e-6)
                sig[i]=dz; ok[i]=True
            break
sims=Q@G.T
def rk(s):
    o=np.argsort(-s,axis=1); return np.array([int(np.where(o[i]==tgt[i])[0][0])+1 for i in range(len(Q))])
def show(n,r):
    print(f"{n:32s} R@10 {(r<=10).mean()*100:6.2f}  R@50 {(r<=50).mean()*100:6.2f}  子集R@10 {(r[ok]<=10).mean()*100:6.2f}")
base=rk(sims); show("基线",base)
print(f"有转移信号的查询: {ok.sum()}")
for lam in (0.01,0.02,0.05,0.1,0.2):
    s=sims.copy(); s[ok]+=lam*sig[ok]; show(f"重排 λ={lam}",rk(s))
print()
# 调查询：Δq = Σ w g_c，w 用转移信号的正值部分
for a in (0.005,0.01,0.02,0.05):
    dq=np.zeros_like(Q)
    for i in np.where(ok)[0]:
        w=np.clip(sig[i],0,None)              # 只推向"更符合方向"的图
        if w.sum()<=0: continue
        w=w/w.sum()
        dq[i]=(w[:,None]*G).sum(0)
    n=np.linalg.norm(dq,axis=1,keepdims=True); dq/=np.maximum(n,1e-9)
    dq=dq-(np.sum(dq*Q,axis=1,keepdims=True))*Q
    dq/=np.maximum(np.linalg.norm(dq,axis=1,keepdims=True),1e-9)
    q2=Q+a*dq; q2/=np.linalg.norm(q2,axis=1,keepdims=True)
    show(f"调查询 α={a}",rk(q2@G.T))
