# -*- coding: utf-8 -*-
"""按 README 第四阶段的完整流程：
   反馈信号 → 幅度限制 → 置信度门控 → 回退机制 → 重新检索
对比：无门控 / 有门控 / 门控+回退
"""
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
gidx={g:i for i,g in enumerate(gids)}
tgt=np.array([gidx[t] for t in tids]); ref=np.array([gidx[c["candidate"]] for c in caps])
preds=json.loads(CACHE.read_text(encoding="utf-8"))
CONF=np.load(ROOT/"I2W-experiment/results/phase2/attr_conf_dress.npy")
AI={"category":0,"color":1,"sleeve_length":2,"neckline":3,"pattern":4,"material_texture":5}

def val(p,a): r=p[a]; return r["v"] if r["s"]=="predicted" else None
def conf(p,a):
    c=p[a]["confidence"]; v=p[a]["v"]
    if isinstance(c,list): return float(np.mean(c)) if c else 0.0
    return float(c)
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

S=np.zeros((len(Q),len(G)),np.float32)          # 属性满足度 S_a(c)
REL=np.zeros(len(Q),np.float32)                 # 置信度门控分数
for i,c in enumerate(cons):
    if not c: continue
    S[i]=np.mean([vec(a,v) for a,v in c],axis=0)
    rc=np.mean([CONF[ref[i],AI[a]] for a,_ in c])            # 参考图属性置信度
    base=np.mean([vec(a,v).mean() for a,v in c])              # 约束选择性
    REL[i]=rc*(1-base)

sims=Q@G.T
Pv=np.exp(sims/0.05); Pv/=Pv.sum(1,keepdims=True)
Pa=np.exp(S/0.1);   Pa/=Pa.sum(1,keepdims=True)
dq=(Pa-Pv)@G
dq/=np.maximum(np.linalg.norm(dq,axis=1,keepdims=True),1e-9)
dq=dq-(np.sum(dq*Q,axis=1,keepdims=True))*Q                  # 锚点：只旋转
dq/=np.maximum(np.linalg.norm(dq,axis=1,keepdims=True),1e-9)

def topsy(s,i,k=10): 
    o=np.argsort(-s[i])[:k]; return o
def rank_of(s,i):
    o=np.argsort(-s[i]); return int(np.where(o==tgt[i])[0][0])+1

def run(alpha, gate_thr=None, fallback=False):
    Q2=Q.copy(); applied=0
    for i in range(len(Q)):
        if not cons[i]: continue
        if gate_thr is not None and REL[i] < gate_thr: continue
        q2=Q[i]+alpha*dq[i]; q2/=np.linalg.norm(q2)
        s_old=sims[i]; s_new=G@q2
        if fallback:
            # 只用属性满足度判断，不看目标
            old_sat=S[i][np.argsort(-s_old)[:10]].mean()
            new_sat=S[i][np.argsort(-s_new)[:10]].mean()
            if new_sat <= old_sat: continue
        Q2[i]=q2; applied+=1
    sim2=Q2@G.T
    r=np.array([rank_of(sim2,i) for i in range(len(Q))])
    top=np.argsort(-sim2,axis=1)[:,:10]
    sat=S[np.arange(len(Q))[:,None],top].mean(1)
    has=np.array([bool(c) for c in cons])
    return r, sat, applied

base_r=np.array([rank_of(sims,i) for i in range(len(Q))])
base_top=np.argsort(-sims,axis=1)[:,:10]
base_sat=S[np.arange(len(Q))[:,None],base_top].mean(1)
has=np.array([bool(c) for c in cons])
def show(name,r,sat,applied=None):
    extra=f"  施加 {applied}" if applied is not None else ""
    print(f"{name:26s} R@10 {(r<=10).mean()*100:6.2f}  R@50 {(r<=50).mean()*100:6.2f}  "
          f"前10满足度 {sat[has].mean():.3f}{extra}")

show("基线",base_r,base_sat)
print()
for a in (0.005,0.01,0.02):
    r,s,_=run(a); show(f"无门控 α={a}",r,s)
print()
thr=np.median(REL[has])
for a in (0.005,0.01,0.02):
    r,s,n=run(a,gate_thr=thr); show(f"门控 α={a}",r,s,n)
print()
for a in (0.005,0.01,0.02):
    r,s,n=run(a,gate_thr=thr,fallback=True); show(f"门控+回退 α={a}",r,s,n)
print("\n门控阈值:",round(float(thr),3)," 通过门控的查询:",int((REL[has]>=thr).sum()),"/",int(has.sum()))
