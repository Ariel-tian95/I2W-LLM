# -*- coding: utf-8 -*-
"""秩融合：视觉排名 + 属性排名。利用属性的全局判别力。"""
import csv, json, re
from pathlib import Path
import numpy as np, torch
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

fh=json.loads((DELIV/"frozen_heads.json").read_text(encoding="utf-8"))
vocab=json.loads((DELIV/"vocabulary.json").read_text(encoding="utf-8"))["attributes"]
W={}
for a,rec in fh["models"].items():
    ck=torch.load(DELIV/rec["file"],map_location="cpu",weights_only=True)
    W[a]=(ck["state_dict"]["weight"].numpy(), vocab[a]["classes"])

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
has=np.array([bool(c) for c in cons])

def axis(a,v):
    w,cls=W[a]
    if a=="pattern":
        if v=="ANY_PATTERN": return w.mean(0)
        if v=="PLAIN": return -w.mean(0)
    if a=="sleeve_length" and v=="ANY_SLEEVE":
        return w[[i for i,c in enumerate(cls) if c!="Sleeveless"]].mean(0)
    return w[cls.index(v)] if v in cls else None

# 属性分数矩阵（连续 logits 之和）
A=np.zeros((len(Q),len(G)),np.float32)
for i,c in enumerate(cons):
    tot=np.zeros(len(G),np.float32); n=0
    for a,v in c:
        ax=axis(a,v)
        if ax is None: continue
        tot+=G@ax; n+=1
    if n: A[i]=tot/n

sims=Q@G.T
def rk(s):
    o=np.argsort(-s,axis=1); return np.array([int(np.where(o[i]==tgt[i])[0][0])+1 for i in range(len(Q))])
def show(n,r):
    print(f"{n:30s} R@10 {(r<=10).mean()*100:6.2f}  R@50 {(r<=50).mean()*100:6.2f}  R@100 {(r<=100).mean()*100:6.2f}")

base=rk(sims); show("基线（纯视觉）",base)
ra=rk(A); show("纯属性排序",ra)
print(f"  有约束子集纯属性 R@10 {(ra[has]<=10).mean()*100:.2f}")

# 秩融合
ok=np.argsort(-sims,axis=1); oa=np.argsort(-A,axis=1)
rv=np.empty_like(ok); rA=np.empty_like(oa)
rv[np.arange(len(Q))[:,None],ok]=np.arange(1,len(G)+1)
rA[np.arange(len(Q))[:,None],oa]=np.arange(1,len(G)+1)
for lam in (0.2,0.5,1.0,2.0,5.0):
    s=1/(60+rv)+lam/(60+rA)
    show(f"RRF lambda={lam}", rk(s))
# 只在有约束的查询上融合
print("\n仅对有约束的查询融合：")
for lam in (0.5,1.0,2.0):
    s=1/(60+rv)+lam/(60+rA)
    s2=np.where(has[:,None],s,1/(60+rv))
    show(f"  lambda={lam}", rk(s2))
