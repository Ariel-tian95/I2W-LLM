# -*- coding: utf-8 -*-
"""属性分数在检索里的三种用法对比（dress，CPU）。"""
import csv, json, re, sys
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FEAT = ROOT/"I2W-experiment/results/phase2/gpu/phase2_out/baseline/features"
CAPS = ROOT/"I2W-experiment/data/diagnostics/raw/cap.dress.val.json"
SYN  = ROOT/"Composed-Image-Retrieval/docs/attribute_mapping/text_synonyms.csv"
DELIV= ROOT/"Composed-Image-Retrieval/data/memberB/step5b/deliverable"
EQ   = ROOT/"Composed-Image-Retrieval/docs/attribute_mapping/category_equivalence.csv"
CACHE= ROOT/"I2W-experiment/results/phase2/attr_preds_dress.json"

sys.path.insert(0, str(DELIV))
import predict

G=np.load(FEAT/"dress_gallery_features.npy"); Q=np.load(FEAT/"dress_query_features.npy")
gids=json.loads((FEAT/"dress_gallery_ids.json").read_text(encoding="utf-8"))
tids=json.loads((FEAT/"dress_target_ids.json").read_text(encoding="utf-8"))
caps=json.loads(CAPS.read_text(encoding="utf-8"))
gidx={g:i for i,g in enumerate(gids)}
tgt=np.array([gidx[t] for t in tids]); ref=np.array([gidx[c["candidate"]] for c in caps])

if CACHE.exists():
    preds=json.loads(CACHE.read_text(encoding="utf-8"))
    print("复用属性预测缓存")
else:
    print("预测图库属性 ...", flush=True)
    preds=[predict.predict_from_features(G[i].astype(np.float32)) for i in range(len(G))]
    slim=[{a:{"v":p[a]["value"],"s":p[a]["status"]} for a in p} for p in preds]
    CACHE.write_text(json.dumps(slim,ensure_ascii=False),encoding="utf-8")

def val(p,a):
    r=p[a]; v=r["v"] if "v" in r else r["value"]
    st=r["s"] if "s" in r else r["status"]
    return v if st=="predicted" else None
def as_set(v): return set(v) if isinstance(v,list) else ({v} if v else set())

col=[as_set(val(p,"color")) for p in preds]
pat=[as_set(val(p,"pattern")) for p in preds]
slv=[val(p,"sleeve_length") for p in preds]
nck=[val(p,"neckline") for p in preds]
cat=[val(p,"category") for p in preds]

fam={}
for r in csv.DictReader(open(EQ,encoding="utf-8-sig")): fam[r["class"]]=r["family"]
cand_fam=[fam.get(c) if c else None for c in cat]

# 解析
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

any_pat=np.array([len(s)>0 for s in pat])
multi=np.array([len(s)>=2 for s in col])
has_slv=np.array([v not in (None,"Sleeveless") for v in slv])
def vec(a,v):
    L=len(G)
    if a=="color":
        if v=="ANY_MULTI": return multi
        return np.array([v in s for s in col])
    if a=="pattern":
        if v=="PLAIN": return ~any_pat
        if v=="ANY_PATTERN": return any_pat
        return np.array([v in s for s in pat])
    if a=="sleeve_length":
        if v=="ANY_SLEEVE": return has_slv
        return np.array([x==v for x in slv])
    if a=="neckline":
        return np.array([x==v for x in nck])
    return np.zeros(L,bool)
V={(a,v):vec(a,v) for c in cons for a,v in c}
UNK={a:np.array([(val(p,a) is None) for p in preds]) for a in ("color","pattern","sleeve_length","neckline")}

sims=Q@G.T
def report(name, ranks):
    print(f"{name:26s} R@10 {(ranks<=10).mean()*100:6.2f}  R@50 {(ranks<=50).mean()*100:6.2f}")
    return ranks

def eval_ranks(score_fn):
    r=np.empty(len(Q),int)
    for i in range(len(Q)):
        s=score_fn(i)
        o=np.argsort(-s)
        r[i]=int(np.where(o==tgt[i])[0][0])+1
    return r

base=eval_ranks(lambda i: sims[i]); report("基线", base)

# A. 硬过滤：仅去掉"明确违反"的候选（未知的不动）
def filt_hard(i):
    s=sims[i].copy()
    for a,v in cons[i]:
        bad=(~V[(a,v)]) & (~UNK[a])
        s[bad]-=10.0
    return s
report("硬过滤（明确违反者降权）", eval_ranks(filt_hard))

# B. 只保留满足全部约束的候选（其余降权），未知视为不满足
def filt_strict(i):
    s=sims[i].copy()
    if cons[i]:
        m=np.all([V[c] for c in cons[i]],axis=0)
        s[~m]-=10.0
    return s
report("严格过滤（未知也算不满足）", eval_ranks(filt_strict))

# C. 保持约束：未在描述中提及的属性应与参考图一致
def preserve(i):
    s=sims[i].copy(); r=ref[i]; w=[]
    mentioned={a for a,_ in cons[i]}
    for a in ("color","pattern","sleeve_length","neckline"):
        if a in mentioned: continue
        rv = col[r] if a=="color" else pat[r] if a=="pattern" else ({slv[r]} if slv[r] else set()) if a=="sleeve_length" else ({nck[r]} if nck[r] else set())
        if not rv: continue
        if a in ("color","pattern"):
            same=np.array([bool(rv & s2) for s2 in (col if a=="color" else pat)])
        else:
            same=np.array([x in rv for x in (slv if a=="sleeve_length" else nck)])
        w.append(same)
    if w: s=s+0.02*np.mean(w,axis=0)
    return s
report("保持约束（未提及属性对齐参考图）", eval_ranks(preserve))

# D. 类别家族保持
def fam_preserve(i):
    s=sims[i].copy(); r=ref[i]
    if cand_fam[r]:
        same=np.array([c==cand_fam[r] for c in cand_fam])
        s=s+0.02*same
    return s
report("类别家族保持", eval_ranks(fam_preserve))
