# -*- coding: utf-8 -*-
"""属性反馈 → 查询向量移动的上限实验（dress，纯 CPU）。

不做重排，而是评估：如果把 q 按属性分布与视觉分布的差异移动，检索能否改善。
这是 IVS 测试时调整的理论上限。
"""
import csv, json, re, sys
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
gidx={g:i for i,g in enumerate(gids)}
tgt=np.array([gidx[t] for t in tids])
preds=json.loads(CACHE.read_text(encoding="utf-8"))

def val(p,a):
    r=p[a]; return r["v"] if r["s"]=="predicted" else None
col=[set(val(p,"color")) if val(p,"color") else set() for p in preds]
pat=[set(val(p,"pattern")) if val(p,"pattern") else set() for p in preds]
slv=[val(p,"sleeve_length") for p in preds]
nck=[val(p,"neckline") for p in preds]
any_pat=np.array([len(s)>0 for s in pat]); multi=np.array([len(s)>=2 for s in col])
hasslv=np.array([v not in (None,"Sleeveless") for v in slv])

rows=list(csv.DictReader(open(SYN,encoding="utf-8-sig")))
ba={}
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

def vec(a,v):
    if a=="color":
        return multi if v=="ANY_MULTI" else np.array([v in s for s in col])
    if a=="pattern":
        if v=="PLAIN": return ~any_pat
        if v=="ANY_PATTERN": return any_pat
        return np.array([v in s for s in pat])
    if a=="sleeve_length":
        return hasslv if v=="ANY_SLEEVE" else np.array([x==v for x in slv])
    if a=="neckline":
        return np.array([x==v for x in nck])
    return np.zeros(len(G),bool)

# 每个候选的属性满足度 s_a ∈ [0,1]
S_a=np.zeros((len(Q),len(G)),dtype=np.float32)
has=np.array([bool(c) for c in cons])
for i,c in enumerate(cons):
    if c: S_a[i]=np.mean([vec(a,v) for a,v in c],axis=0)

sims=Q@G.T
def rk(sim):
    o=np.argsort(-sim,axis=1)
    return np.array([int(np.where(o[i]==tgt[i])[0][0])+1 for i in range(len(Q))])
base=rk(sims)
def show(name,r):
    print(f"{name:34s} R@10 {(r<=10).mean()*100:6.2f}  R@50 {(r<=50).mean()*100:6.2f}")
    if has.any():
        print(f"{'':34s} 有约束子集 R@10 {(r[has]<=10).mean()*100:6.2f}  R@50 {(r[has]<=50).mean()*100:6.2f}")
show("基线",base)

# --------- 反馈方向：Δq = Σ (P_a - P_v) g_c ---------
for tau_v in (0.05,):
    Pv=np.exp(sims/tau_v); Pv/=Pv.sum(1,keepdims=True)
    for tau_a in (0.05,0.1,0.2):
        Pa=np.exp(S_a/tau_a); Pa/=Pa.sum(1,keepdims=True)
        dq=(Pa-Pv)@G
        n=np.linalg.norm(dq,axis=1,keepdims=True)
        dq=dq/np.maximum(n,1e-9)
        print(f"\n=== tau_v={tau_v} tau_a={tau_a}  Δq 范数均值 {n.mean():.4f} ===")
        for alpha in (0.05,0.1,0.2,0.4,0.8):
            q2=Q+alpha*dq
            q2/=np.linalg.norm(q2,axis=1,keepdims=True)
            show(f"alpha={alpha}", rk(q2@G.T))

# 只对有约束的查询移动
print("\n=== 只移动有约束的查询（tau_a=0.1, alpha 扫描）===")
Pv=np.exp(sims/0.05); Pv/=Pv.sum(1,keepdims=True)
Pa=np.exp(S_a/0.1); Pa/=Pa.sum(1,keepdims=True)
dq=(Pa-Pv)@G; dq/=np.maximum(np.linalg.norm(dq,axis=1,keepdims=True),1e-9)
for alpha in (0.1,0.2,0.4):
    q2=Q.copy(); q2[has]=Q[has]+alpha*dq[has]
    q2/=np.linalg.norm(q2,axis=1,keepdims=True)
    show(f"alpha={alpha}（仅约束子集）", rk(q2@G.T))
