# -*- coding: utf-8 -*-
"""属性重排对"结果属性符合率"的影响（Recall 与一致性双指标）。"""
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
S=np.zeros((len(Q),len(G)),np.float32)
for i,c in enumerate(cons):
    if c: S[i]=np.mean([vec(a,v) for a,v in c],axis=0)
has=np.array([bool(c) for c in cons])
sims=Q@G.T
def evaluate(score,label):
    o=np.argsort(-score,axis=1)
    rank=np.array([int(np.where(o[i]==tgt[i])[0][0])+1 for i in range(len(Q))])
    top10=o[:, :10]
    cons_top=S[np.arange(len(Q))[:,None],top10].mean(1)         # 每条查询前10的平均满足度
    cons_top_has=cons_top[has].mean()
    # top-10 全满足的比例
    full=(S[np.arange(len(Q))[:,None],top10]>=0.999).mean(1)
    print(f"{label:16s} R@10 {(rank<=10).mean()*100:6.2f}  R@50 {(rank<=50).mean()*100:6.2f}  "
          f"前10满足度 {cons_top_has:.3f}  全满足比例 {full[has].mean()*100:5.1f}%")
    return rank
evaluate(sims,"基线")
for lam in (0.01,0.02,0.05,0.1,0.2,0.5,1.0):
    evaluate(sims+lam*S, f"λ={lam}")
