# -*- coding: utf-8 -*-
"""dev/holdout 验证：dev 上选 delta，holdout 上报告增益。"""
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
    w,cl=W[a]; return w[cl.index(c)]
AX=row("sleeve_length","Long Sleeved")-row("sleeve_length","Short Sleeves")
S=re.compile(r"\b(shorter|shorten)\b"); L=re.compile(r"\b(longer|lengthen)\b"); SW=re.compile(r"\bsleeve|\barm\b")
sig=np.zeros((len(Q),len(G)),np.float32); ok=np.zeros(len(Q),bool)
for i,c in enumerate(caps):
    t=" ".join(c["captions"]).lower()
    if not SW.search(t): continue
    if S.search(t): d=-1
    elif L.search(t): d=1
    else: continue
    v=G@(d*AX); v=v-v[ref[i]]; sig[i]=(v-v.mean())/(v.std()+1e-6); ok[i]=True
sims=Q@G.T
def ranks(score):
    o=np.argsort(-score,axis=1); return np.array([int(np.where(o[i]==tgt[i])[0][0])+1 for i in range(len(Q))])
def branch(delta):
    key=np.floor(sims/delta)
    return np.where(ok[:,None], key*1e6+sig*1e5, sims*1e3)
base=ranks(sims)
DELTAS=(0.004,0.006,0.008,0.01,0.012,0.015,0.02,0.03)
R={d:ranks(branch(d)) for d in DELTAS}
print(f"{'split':>5s} {'选中的delta':>12s} {'dev中选增益':>10s} {'holdout增益':>11s} {'holdout子集增益':>14s}")
hg=[];hs=[]
for seed in range(8):
    rng=np.random.default_rng(seed); idx=rng.permutation(len(Q)); h=len(Q)//2
    dev,hold=idx[:h],idx[h:]
    best=max(DELTAS,key=lambda d:(R[d][dev]<=10).mean()-(base[dev]<=10).mean())
    dg=(R[best][hold]<=10).mean()*100-(base[hold]<=10).mean()*100
    ds=((R[best][hold][ok[hold]]<=10).mean()-(base[hold][ok[hold]]<=10).mean())*100 if ok[hold].any() else 0
    hg.append(dg);hs.append(ds)
    print(f"{seed:5d} {best:12.3f} {(R[best][dev]<=10).mean()*100-(base[dev]<=10).mean()*100:+10.2f} {dg:+11.2f} {ds:+14.2f}")
print(f"\nholdout 平均增益：总 {np.mean(hg):+.2f}（标准差 {np.std(hg):.2f}）  "
      f"子集 {np.mean(hs):+.2f}（标准差 {np.std(hs):.2f}）")
