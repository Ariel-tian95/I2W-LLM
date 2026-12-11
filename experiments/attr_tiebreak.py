# -*- coding: utf-8 -*-
"""属性只用于打平：把相似度分桶，桶内按属性信号排序。"""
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
def rk(s):
    o=np.argsort(-s,axis=1); return np.array([int(np.where(o[i]==tgt[i])[0][0])+1 for i in range(len(Q))])
def show(n,r):
    print(f"{n:28s} R@10 {(r<=10).mean()*100:6.2f}  R@50 {(r<=50).mean()*100:6.2f}  子集R@10 {(r[ok]<=10).mean()*100:6.2f}")
show("基线",rk(sims))
# 分桶打平：桶宽 delta，桶内按 sig 排
for delta in (0.001,0.002,0.005,0.01,0.02):
    key=np.floor(sims/delta)
    score=key*1e6 + sig*ok[:,None]*1e5     # 桶优先，桶内用信号
    show(f"打平 delta={delta}", rk(score))
print()
# 只对袖长查询启用，其余保持原序（用极大偏移保证顺序不变）
for delta in (0.002,0.005,0.01):
    key=np.floor(sims/delta)
    branch=np.where(ok[:,None], key*1e6+sig*1e5, sims*1e3)
    show(f"仅袖长打平 delta={delta}", rk(branch))
