# -*- coding: utf-8 -*-
"""A 方案验证：把离散属性判定换成"相对参考图的连续属性增量"。

信号构造：score_c = (x_c - x_ref) · w_attr
其中 w_attr 是成员 B 线性头里该属性类别的权重行。
然后检验：目标图的 score 是否高于前 10 名干扰项。
"""
import csv, json, re, sys
from pathlib import Path
import numpy as np
import torch, torch.nn as nn

ROOT=Path("g:/大学/课程/商务大数据分析")
DELIV=ROOT/"Composed-Image-Retrieval/data/memberB/step5b/deliverable"
FEAT=ROOT/"I2W-experiment/results/phase2/gpu/phase2_out/baseline/features"
CAPS=ROOT/"I2W-experiment/data/diagnostics/raw/cap.dress.val.json"
SYN =ROOT/"Composed-Image-Retrieval/docs/attribute_mapping/text_synonyms.csv"

G=np.load(FEAT/"dress_gallery_features.npy").astype(np.float32)
Q=np.load(FEAT/"dress_query_features.npy").astype(np.float32)
gids=json.loads((FEAT/"dress_gallery_ids.json").read_text(encoding="utf-8"))
tids=json.loads((FEAT/"dress_target_ids.json").read_text(encoding="utf-8"))
caps=json.loads(CAPS.read_text(encoding="utf-8"))
gidx={g:i for i,g in enumerate(gids)}
tgt=np.array([gidx[t] for t in tids]); ref=np.array([gidx[c["candidate"]] for c in caps])

# ---- 读头权重 ----
fh=json.loads((DELIV/"frozen_heads.json").read_text(encoding="utf-8"))
vocab=json.loads((DELIV/"vocabulary.json").read_text(encoding="utf-8"))["attributes"]
W={}
for attr,rec in fh["models"].items():
    ck=torch.load(DELIV/rec["file"], map_location="cpu", weights_only=True)
    W[attr]=(ck["state_dict"]["weight"].numpy(), vocab[attr]["classes"])
    print(f"  {attr:17s} W {W[attr][0].shape}")

def axis(attr, cls):
    w,classes=W[attr]
    if cls not in classes: return None
    return w[classes.index(cls)]

# ---- 解析 ----
rows=list(csv.DictReader(open(SYN,encoding="utf-8-sig"))); ba={}
for r in rows:
    if r["status"] in ("mapped","plain"): ba.setdefault(r["attribute"],[]).append(r)
for a in ba: ba[a].sort(key=lambda r:-len(r["surface_form"]))
def parse(t):
    t=" ".join(t).lower(); out=set()
    for a in ("color","pattern","sleeve_length","neckline"):
        for r in ba.get(a,[]):
            s=r["surface_form"]
            if re.search(r"(?<![a-z])"+re.escape(s).replace(r"\ ",r"\s+")+r"(?![a-z])",t):
                out.add((a,r["target_class"]))
    return sorted(out)
cons=[parse(c["captions"]) for c in caps]

sims=Q@G.T; order=np.argsort(-sims,axis=1)

def constraint_score(attr, value):
    """返回 (n_gallery,) 的连续分数：该属性相对参考图的增量。"""
    w,classes=W[attr]
    if attr=="pattern":
        if value=="ANY_PATTERN": a=w.mean(0)                 # 有图案方向
        elif value=="PLAIN":     a=-w.mean(0)                # 无图案方向
        else: a=axis(attr,value)
    elif attr=="sleeve_length":
        if value=="ANY_SLEEVE":
            idx=[i for i,c in enumerate(classes) if c!="Sleeveless"]
            a=w[idx].mean(0)
        else: a=axis(attr,value)
    else:
        a=axis(attr,value)
    return None if a is None else G@a

print("\n=== 连续增量信号的判别力（目标 − 前10）===")
from collections import defaultdict
dd=defaultdict(list)
for i,c in enumerate(cons):
    if not c: continue
    top=[j for j in order[i][:10] if j!=tgt[i]]
    s=np.zeros(len(G),np.float32); n=0
    for a,v in c:
        sc=constraint_score(a,v)
        if sc is None: continue
        s+=sc-sc[ref[i]]; n+=1
        # 单属性也单独统计
        d=(sc[tgt[i]]-sc[ref[i]])-np.mean([sc[j]-sc[ref[i]] for j in top])
        dd[a].append(float(d))
    if n==0: continue
    s/=n
    dd["__ALL__"].append(float(s[tgt[i]]-s[top].mean()))

for k,v in sorted(dd.items(), key=lambda kv:-len(kv[1])):
    v=np.array(v)
    print(f"  {k:14s} n={len(v):5d}  目标-前10 {v.mean():+.4f}  为正比例 {(v>0).mean()*100:5.1f}%")
