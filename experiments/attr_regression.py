# -*- coding: utf-8 -*-
"""连续属性回归：用像素真值训练 768→连续量 的线性回归头，
再在 FashionIQ 上做"相对变化"信号测试。"""
import csv, glob, json, re
from pathlib import Path
import numpy as np

ROOT=Path("g:/大学/课程/商务大数据分析")
IMAT=ROOT/"Composed-Image-Retrieval/data/imat"
CONT=Path.home()/"cont_out/cont_out/cont.csv"
FEAT=ROOT/"I2W-experiment/results/phase2/gpu/phase2_out/baseline/features"
CAPS=ROOT/"I2W-experiment/data/diagnostics/raw/cap.dress.val.json"
TARGETS=["bright","sat","hue","hue2","aspect","fgfrac"]

# ---------- 1. 组装训练集 ----------
X=np.concatenate([np.load(p) for p in sorted(glob.glob(str(IMAT/"feats_*.npy")))])
ids=[]
for p in sorted(glob.glob(str(IMAT/"labels_*.jsonl"))):
    for line in open(p,encoding="utf-8"):
        ids.append(json.loads(line)["item_ID"])
print("特征", X.shape, "标签", len(ids))
cont={}
for r in csv.DictReader(open(CONT,encoding="utf-8")):
    if r["item_ID"] not in cont:
        cont[r["item_ID"]]=r
keep=[i for i,k in enumerate(ids) if str(k) in cont]
print("能对上的样本:", len(keep))
X=X[keep]; Y=np.array([[float(cont[str(ids[i])][t]) for t in TARGETS] for i in keep],dtype=np.float32)

# ---------- 2. 回归 ----------
rng=np.random.default_rng(20261204); idx=rng.permutation(len(X)); sp=int(len(X)*0.8)
tr,te=idx[:sp],idx[sp:]
def ridge(A,B,lam=10.0):
    mu=A.mean(0); sd=A.std(0)+1e-6
    A=(A-mu)/sd
    W=np.linalg.solve(A.T@A+lam*np.eye(A.shape[1]), A.T@(B-B.mean(0)))
    return W,mu,sd,B.mean(0)
W,mu,sd,ym=ridge(X[tr],Y[tr])
def pred(A): return ((A-mu)/sd)@W+ym
P=pred(X[te])
print("\n=== 回归 R²（测试集）===")
for j,t in enumerate(TARGETS):
    ss_res=((P[:,j]-Y[te,j])**2).sum(); ss_tot=((Y[te,j]-Y[te,j].mean())**2).sum()
    print(f"  {t:8s} R² = {1-ss_res/ss_tot:+.3f}   真值 std {Y[te,j].std():.3f}")
np.savez(ROOT/"I2W-experiment/results/phase2/cont_reg.npz", W=W,mu=mu,sd=sd,ym=ym)

# ---------- 3. FashionIQ 上的转移信号 ----------
G=np.load(FEAT/"dress_gallery_features.npy").astype(np.float32)
Q=np.load(FEAT/"dress_query_features.npy").astype(np.float32)
gids=json.loads((FEAT/"dress_gallery_ids.json").read_text(encoding="utf-8"))
tids=json.loads((FEAT/"dress_target_ids.json").read_text(encoding="utf-8"))
caps=json.loads(CAPS.read_text(encoding="utf-8"))
gidx={g:i for i,g in enumerate(gids)}
tgt=np.array([gidx[t] for t in tids]); ref=np.array([gidx[c["candidate"]] for c in caps])
PG=pred(G)                         # (3817, 6) 连续量预测
sims=Q@G.T; order=np.argsort(-sims,axis=1)

DARK=re.compile(r"\b(darker|deeper)\b"); LIGHT=re.compile(r"\b(lighter|brighter|paler)\b")
LONG=re.compile(r"\b(longer|lengthen)\b"); SHORT=re.compile(r"\b(shorter|shorten)\b")
res={}
for i,c in enumerate(caps):
    t=" ".join(c["captions"]).lower()
    j=None; sgn=0; kind=None
    if LIGHT.search(t): j, sgn, kind = 0, +1, "变亮"
    elif DARK.search(t): j, sgn, kind = 0, -1, "变暗"
    elif LONG.search(t): j, sgn, kind = 4, +1, "变长"
    elif SHORT.search(t): j, sgn, kind = 4, -1, "变短"
    if j is None: continue
    v=sgn*PG[:,j]; v=v-v[ref[i]]
    top=[k for k in order[i][:10] if k!=tgt[i]]
    res.setdefault(kind,[]).append(float(v[tgt[i]]-np.mean(v[top])))
print("\n=== 连续回归的转移信号（目标 - 前10）===")
allv=[]
for k,v in res.items():
    v=np.array(v); allv+=list(v)
    print(f"  {k:4s} n={len(v):4d}  差 {v.mean():+.3f}  为正 {(v>0).mean()*100:5.1f}%")
allv=np.array(allv)
print(f"  合计 n={len(allv):4d}  差 {allv.mean():+.3f}  为正 {(allv>0).mean()*100:5.1f}%")
