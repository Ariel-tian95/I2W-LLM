# -*- coding: utf-8 -*-
"""打平策略的稳定性检验：参数扫描 + 分半验证。"""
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
print(f"{'delta':>8s} {'R@10':>7s} {'Δ总':>7s} {'子集R@10':>9s} {'Δ子集':>7s}")
for d in (0.004,0.006,0.008,0.01,0.012,0.015,0.02,0.03):
    r=ranks(branch(d))
    print(f"{d:8.3f} {(r<=10).mean()*100:7.2f} {(r<=10).mean()*100-(base<=10).mean()*100:+7.2f} "
          f"{(r[ok]<=10).mean()*100:9.2f} {(r[ok]<=10).mean()*100-(base[ok]<=10).mean()*100:+7.2f}")
print("\n分半验证（delta=0.01）:")
r=ranks(branch(0.01)); rng=np.random.default_rng(0)
idx=rng.permutation(len(Q))
for part,name in ((idx[:len(Q)//2],"前半"),(idx[len(Q)//2:],"后半")):
    b=(base[part]<=10).mean()*100; a=(r[part]<=10).mean()*100
    bo=(base[part][ok[part]]<=10).mean()*100 if ok[part].any() else 0
    ao=(r[part][ok[part]]<=10).mean()*100 if ok[part].any() else 0
    print(f"  {name}: 总 {b:.2f}→{a:.2f} ({a-b:+.2f})   子集 {bo:.2f}→{ao:.2f} ({ao-bo:+.2f})")
