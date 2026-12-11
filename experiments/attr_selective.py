# -*- coding: utf-8 -*-
"""按约束选择性分层，看前沿判别力是否在"稀有约束"上恢复。"""
import csv, json, re
from pathlib import Path
import numpy as np
ROOT=Path("g:/大学/课程/商务大数据分析")
FEAT=ROOT/"I2W-experiment/results/phase2/gpu/phase2_out/baseline/features"
CAPS=ROOT/"I2W-experiment/data/diagnostics/raw/cap.dress.val.json"
SYN =ROOT/"Composed-Image-Retrieval/docs/attribute_mapping/text_synonyms.csv"
CACHE=ROOT/"I2W-experiment/results/phase2/attr_preds_dress.json"
G=np.load(FEAT/"dress_gallery_features.npy").astype(np.float32)
Q=np.load(FEAT/"dress_query_features.npy").astype(np.float32)
gids=json.loads((FEAT/"dress_gallery_ids.json").read_text(encoding="utf-8"))
tids=json.loads((FEAT/"dress_target_ids.json").read_text(encoding="utf-8"))
caps=json.loads(CAPS.read_text(encoding="utf-8"))
gidx={g:i for i,g in enumerate(gids)}; tgt=np.array([gidx[t] for t in tids])
preds=json.loads(CACHE.read_text(encoding="utf-8"))
def val(p,a): r=p[a]; return r["v"] if r["s"]=="predicted" else None
col=[set(val(p,"color")) if val(p,"color") else set() for p in preds]
pat=[set(val(p,"pattern")) if val(p,"pattern") else set() for p in preds]
slv=[val(p,"sleeve_length") for p in preds]; nck=[val(p,"neckline") for p in preds]
any_pat=np.array([len(s)>0 for s in pat]); multi=np.array([len(s)>=2 for s in col])
hasslv=np.array([v not in (None,"Sleeveless") for v in slv])
rows=list(csv.DictReader(open(SYN,encoding="utf-8-sig"))); ba={}
for r in rows:
    if r["status"] in ("mapped","plain"): ba.setdefault(r["attribute"],[]).append(r)
for a in ba: ba[a].sort(key=lambda r:-len(r["surface_form"]))
def parse(t):
    t=" ".join(t).lower(); out=set()
    for a in ("color","pattern","sleeve_length","neckline"):
        for r in ba.get(a,[]):
            s=r["surface_form"]
            if re.search(r"(?<![a-z])"+re.escape(s).replace(r"\ ",r"\s+")+r"(?![a-z])",t): out.add((a,r["target_class"]))
    return sorted(out)
cons=[parse(c["captions"]) for c in caps]
def vec(a,v):
    if a=="color": return multi if v=="ANY_MULTI" else np.array([v in s for s in col])
    if a=="pattern":
        if v=="PLAIN": return ~any_pat
        if v=="ANY_PATTERN": return any_pat
        return np.array([v in s for s in pat])
    if a=="sleeve_length": return hasslv if v=="ANY_SLEEVE" else np.array([x==v for x in slv])
    if a=="neckline": return np.array([x==v for x in nck])
    return np.zeros(len(G),bool)
sims=Q@G.T; order=np.argsort(-sims,axis=1)

buckets={"稀有 (<5%)":[],"中等 (5-15%)":[],"常见 (>15%)":[]}
for i,c in enumerate(cons):
    if len(c)!=1: continue        # 只看单约束，避免混合
    a,v=c[0]; m=vec(a,v); rate=m.mean()
    top=[j for j in order[i][:10] if j!=tgt[i]]
    d=float(m[tgt[i]]-m[top].mean())
    k="稀有 (<5%)" if rate<0.05 else "中等 (5-15%)" if rate<0.15 else "常见 (>15%)"
    buckets[k].append((d,a,v,rate))
for k,v in buckets.items():
    if not v: continue
    ds=np.array([x[0] for x in v])
    print(f"{k:14s} n={len(v):4d}  目标-前10 {ds.mean():+.3f}  为正 {(ds>0).mean()*100:5.1f}%")
print("\n稀有约束明细（n>=15）：")
from collections import defaultdict
g=defaultdict(list)
for d,a,v,rate in buckets["稀有 (<5%)"]: g[(a,v)].append(d)
for (a,v),ds in sorted(g.items(), key=lambda kv:-len(kv[1])):
    if len(ds)<15: continue
    ds=np.array(ds)
    print(f"  {a+'='+v:26s} n={len(ds):3d}  差 {ds.mean():+.3f}  为正 {(ds>0).mean()*100:5.1f}%")
