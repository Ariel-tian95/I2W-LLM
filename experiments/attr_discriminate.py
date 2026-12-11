# -*- coding: utf-8 -*-
"""属性分数能否把目标与前排干扰项区分开。"""
import csv, json, re
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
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
sims=Q@G.T
order=np.argsort(-sims,axis=1)
res={"target":[0,0],"top10_other":[0,0]}; nq=0
for i,c in enumerate(cons):
    if not c: continue
    nq+=1
    s=np.mean([vec(a,v) for a,v in c],axis=0)
    res["target"][0]+=s[tgt[i]]; res["target"][1]+=1
    others=[j for j in order[i][:10] if j!=tgt[i]]
    res["top10_other"][0]+=s[others].mean(); res["top10_other"][1]+=1
print(f"有约束查询 {nq} 条")
for k,(a,b) in res.items():
    print(f"  {k:14s} 平均满足度 {a/max(b,1):.3f}")
# 分属性看
print("\n按单个属性拆分（S_a 只用该属性）：")
from collections import defaultdict
dd=defaultdict(lambda:[0,0])
for i,c in enumerate(cons):
    for a,v in c:
        m=vec(a,v)
        mine=[j for j in order[i][:10]]
        dd[a][0]+= (m[tgt[i]] - m[[j for j in mine if j!=tgt[i]]].mean())
        dd[a][1]+=1
for a,(d,n) in dd.items():
    print(f"  {a:14s} n={n:4d}  目标−前十均值 的平均差 {d/n:+.3f}")
