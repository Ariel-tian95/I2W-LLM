# -*- coding: utf-8 -*-
"""属性反馈移动 q：小步长 + 保守方向对照。"""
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
S_a=np.zeros((len(Q),len(G)),np.float32); has=np.array([bool(c) for c in cons])
for i,c in enumerate(cons):
    if c: S_a[i]=np.mean([vec(a,v) for a,v in c],axis=0)
sims=Q@G.T
def rk(s):
    o=np.argsort(-s,axis=1); return np.array([int(np.where(o[i]==tgt[i])[0][0])+1 for i in range(len(Q))])
def show(n,r): print(f"{n:40s} R@10 {(r<=10).mean()*100:6.2f}  R@50 {(r<=50).mean()*100:6.2f}   子集R@10 {(r[has]<=10).mean()*100:6.2f}")
base=rk(sims); show("基线",base)

Pv=np.exp(sims/0.05); Pv/=Pv.sum(1,keepdims=True)
Pa=np.exp(S_a/0.1); Pa/=Pa.sum(1,keepdims=True)
dq=(Pa-Pv)@G; dq/=np.maximum(np.linalg.norm(dq,axis=1,keepdims=True),1e-9)
print("\n[A] 朝属性方向走（含改变范数）")
for a in (0.002,0.005,0.01,0.02,0.05):
    q2=Q+a*dq; q2/=np.linalg.norm(q2,axis=1,keepdims=True); show(f"  alpha={a}",rk(q2@G.T))

print("\n[B] 只旋转（去掉沿 q 的分量）")
dnorm=np.linalg.norm(dq,axis=1,keepdims=True); dh=dq/dnorm
perp=dh-(np.sum(dh*Q,axis=1,keepdims=True))*Q
perp/=np.maximum(np.linalg.norm(perp,axis=1,keepdims=True),1e-9)
for a in (0.002,0.005,0.01,0.02,0.05):
    q2=Q+a*perp; q2/=np.linalg.norm(q2,axis=1,keepdims=True); show(f"  alpha={a}",rk(q2@G.T))

print("\n[C] 只远离违反者（负证据）")
bad=(S_a<0.5).astype(np.float32)              # 不满足任何约束的候选
Wb=bad/np.maximum(bad.sum(1,keepdims=True),1e-9)
dqb=-(Wb@G); dqb/=np.maximum(np.linalg.norm(dqb,axis=1,keepdims=True),1e-9)
for a in (0.002,0.005,0.01,0.02):
    q2=Q+a*dqb; q2/=np.linalg.norm(q2,axis=1,keepdims=True); show(f"  alpha={a}",rk(q2@G.T))
