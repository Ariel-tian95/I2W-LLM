# -*- coding: utf-8 -*-
"""属性状态转移评价：用"相对参考图的变化方向"作为信号。"""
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
def row(attr,cls):
    w,c=W[attr]; return w[c.index(cls)] if cls in c else None

# 方向轴：正方向 = 变得更"多"
w_slv,_=W["sleeve_length"]
LONG=row("sleeve_length","Long Sleeved"); SHORT=row("sleeve_length","Short Sleeves")
AX_SLEEVE = LONG-SHORT                     # 正 = 更长
AX_BRIGHT = row("color","White")-row("color","Black")   # 正 = 更亮

# 解析比较级
PAT=[(re.compile(r"\b(shorter|shorten)\b"),"sleeve_short"),(re.compile(r"\b(longer|lengthen)\b"),"sleeve_long"),
     (re.compile(r"\b(darker|deeper)\b"),"color_dark"),(re.compile(r"\b(lighter|brighter|paler)\b"),"color_light")]
SLEEVE_WORDS=re.compile(r"\bsleeve|\barm\b")
COLOR_WORDS=re.compile(r"\b(colou?r|shade|tone)\b")
rows=[]
for i,c in enumerate(caps):
    t=" ".join(c["captions"]).lower(); d=None
    for p,kind in PAT:
        if p.search(t):
            if kind.startswith("sleeve") and SLEEVE_WORDS.search(t): d=(kind,AX_SLEEVE if kind=="sleeve_long" else -AX_SLEEVE); break
            if kind.startswith("color") and (COLOR_WORDS.search(t) or "color" in t):
                d=(kind, AX_BRIGHT if kind=="color_light" else -AX_BRIGHT); break
    if d: rows.append((i,d[0],d[1]))
print("可解析的相对修改:", len(rows), "/", len(caps))
from collections import Counter
print(Counter(k for _,k,_ in rows))

sims=Q@G.T; order=np.argsort(-sims,axis=1)
res={}
for i,kind,ax in rows:
    sc=G@ax                                   # 每张图在该轴上的投影
    delta=sc-sc[ref[i]]                       # 相对参考图的变化量
    top=[j for j in order[i][:10] if j!=tgt[i]]
    res.setdefault(kind,[]).append(float(delta[tgt[i]]-np.mean(delta[top])))
print("\n转移方向信号的判别力（目标 - 前10）：")
for k,v in res.items():
    v=np.array(v)
    print(f"  {k:14s} n={len(v):4d}  差 {v.mean():+.3f}  为正 {(v>0).mean()*100:5.1f}%")
allv=np.concatenate([np.array(v) for v in res.values()])
print(f"  {'合计':14s} n={len(allv):4d}  差 {allv.mean():+.3f}  为正 {(allv>0).mean()*100:5.1f}%")
