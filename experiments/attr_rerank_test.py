# -*- coding: utf-8 -*-
"""用成员 B 的六个属性头做一次离线重排对比（dress 类，纯 CPU）。

流程：基线余弦排序 → 候选属性预测 → 按描述解析出的约束打分 → 软重排 → 对比 R@K
"""
import csv, json, re, sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FEAT = ROOT/"I2W-experiment/results/phase2/gpu/phase2_out/baseline/features"
CAPS = ROOT/"I2W-experiment/data/diagnostics/raw/cap.dress.val.json"
SYN  = ROOT/"Composed-Image-Retrieval/docs/attribute_mapping/text_synonyms.csv"
DELIV= ROOT/"Composed-Image-Retrieval/data/memberB/step5b/deliverable"

sys.path.insert(0, str(DELIV))
import predict  # noqa: E402

G = np.load(FEAT/"dress_gallery_features.npy")
Q = np.load(FEAT/"dress_query_features.npy")
gids = json.loads((FEAT/"dress_gallery_ids.json").read_text(encoding="utf-8"))
tids = json.loads((FEAT/"dress_target_ids.json").read_text(encoding="utf-8"))
caps = json.loads(CAPS.read_text(encoding="utf-8"))
gidx = {g:i for i,g in enumerate(gids)}
tgt_idx = np.array([gidx[t] for t in tids])
ref_idx = np.array([gidx[c["candidate"]] for c in caps])

# ---------- 1. 候选属性 ----------
print("预测图库属性 ...", flush=True)
preds = []
for i in range(len(G)):
    preds.append(predict.predict_from_features(G[i].astype(np.float32)))

def fired(p, attr):           # 该属性被判定为"存在"的类别集合
    r = p[attr]
    return set(r["value"]) if isinstance(r["value"], list) else ({r["value"]} if r["status"]=="predicted" else set())

color_sets  = [fired(p,"color") for p in preds]
pattern_sets= [fired(p,"pattern") for p in preds]
sleeve_val  = [p["sleeve_length"]["value"] if p["sleeve_length"]["status"]=="predicted" else None for p in preds]
neck_val    = [p["neckline"]["value"] if p["neckline"]["status"]=="predicted" else None for p in preds]

# 预先把"某类别是否命中"做成布尔向量，方便向量化
COLORS, PATTERNS = sorted({c for s in color_sets for c in s}), sorted({c for s in pattern_sets for c in s})
color_hit = {c: np.array([c in s for s in color_sets]) for c in COLORS}
pat_hit   = {c: np.array([c in s for s in pattern_sets]) for c in PATTERNS}
any_pat   = np.array([len(s)>0 for s in pattern_sets])
multi_col = np.array([len(s)>=2 for s in color_sets])
any_sleeve= np.array([v is not None and v!="Sleeveless" for v in sleeve_val])

# ---------- 2. 解析描述 -> 约束 ----------
rows=list(csv.DictReader(open(SYN,encoding="utf-8-sig")))
by_attr={}
for r in rows:
    if r["status"] in ("mapped","plain"):
        by_attr.setdefault(r["attribute"],[]).append(r)
for a in by_attr: by_attr[a].sort(key=lambda r:-len(r["surface_form"]))

def parse(text):
    text=" ".join(text).lower(); out=[]
    for a in ("color","pattern","sleeve_length","neckline"):
        for r in by_attr.get(a,[]):
            t=r["surface_form"]
            if re.search(r"(?<![a-z])"+re.escape(t).replace(r"\ ",r"\s+")+r"(?![a-z])", text):
                out.append((a, r["target_class"]))
    # 去重
    return sorted(set(out))

cons=[parse(c["captions"]) for c in caps]
n_con=sum(1 for c in cons if c)
print(f"有约束的查询: {n_con}/{len(cons)}   约束类型: {Counter(a for c in cons for a,_ in c)}")

# ---------- 3. 约束满足向量 ----------
def sat_vector(attr, value):
    if attr=="color":
        if value=="ANY_MULTI": return multi_col
        return color_hit.get(value, np.zeros(len(G),bool))
    if attr=="pattern":
        if value=="PLAIN":     return ~any_pat
        if value=="ANY_PATTERN":return any_pat
        return pat_hit.get(value, np.zeros(len(G),bool))
    if attr=="sleeve_length":
        if value=="ANY_SLEEVE": return any_sleeve
        return np.array([v==value for v in sleeve_val])
    if attr=="neckline":
        return np.array([v==value for v in neck_val])
    return np.zeros(len(G),bool)

# ---------- 4. 重排 ----------
sims = Q @ G.T
def rerank(lam):
    ranks=np.empty(len(Q),dtype=int); sats=[]
    for i,q in enumerate(cons):
        s=sims[i].copy()
        if q:
            m=np.mean([sat_vector(a,v) for a,v in q],axis=0)
            s=s+lam*m
            sats.append(m[tgt_idx[i]])
        order=np.argsort(-s)
        ranks[i]=int(np.where(order==tgt_idx[i])[0][0])+1
    return ranks, sats

base,_=rerank(0.0)
print(f"\n基线      R@10 {(base<=10).mean()*100:6.2f}  R@50 {(base<=50).mean()*100:6.2f}")
for lam in (0.005,0.01,0.02,0.05,0.1):
    r,sats=rerank(lam)
    d10=(r<=10).mean()*100-(base<=10).mean()*100
    d50=(r<=50).mean()*100-(base<=50).mean()*100
    print(f"λ={lam:<5}  R@10 {(r<=10).mean()*100:6.2f} ({d10:+.2f})  R@50 {(r<=50).mean()*100:6.2f} ({d50:+.2f})")

# 只看有约束的查询
mask=np.array([bool(c) for c in cons])
print(f"\n有约束子集 {mask.sum()} 条：")
print(f"  基线     R@10 {(base[mask]<=10).mean()*100:6.2f}  R@50 {(base[mask]<=50).mean()*100:6.2f}")
for lam in (0.01,0.02,0.05):
    r,_=rerank(lam)
    print(f"  λ={lam:<5} R@10 {(r[mask]<=10).mean()*100:6.2f}  R@50 {(r[mask]<=50).mean()*100:6.2f}")
