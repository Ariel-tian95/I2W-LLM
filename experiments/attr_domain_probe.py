# -*- coding: utf-8 -*-
"""用描述里明确的属性要求做探针，估计属性模型在 FashionIQ 上的判别力。

对每条"明确说颜色/图案/袖长是什么"的查询：
  目标图满足该要求的比例   vs   图库随机图满足的比例
两者差距越大，说明属性信号越有判别力。
"""
import csv, json, re, sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
FEAT=ROOT/"I2W-experiment/results/phase2/gpu/phase2_out/baseline/features"
CAPS=ROOT/"I2W-experiment/data/diagnostics/raw/cap.dress.val.json"
SYN =ROOT/"Composed-Image-Retrieval/docs/attribute_mapping/text_synonyms.csv"
CACHE=ROOT/"I2W-experiment/results/phase2/attr_preds_dress.json"

gids=json.loads((FEAT/"dress_gallery_ids.json").read_text(encoding="utf-8"))
tids=json.loads((FEAT/"dress_target_ids.json").read_text(encoding="utf-8"))
caps=json.loads(CAPS.read_text(encoding="utf-8"))
gidx={g:i for i,g in enumerate(gids)}
tgt=np.array([gidx[t] for t in tids])
preds=json.loads(CACHE.read_text(encoding="utf-8"))

def val(p,a):
    r=p[a]; v=r["v"]; st=r["s"]
    return v if st=="predicted" else None
col=[set(val(p,"color")) if val(p,"color") else set() for p in preds]
pat=[set(val(p,"pattern")) if val(p,"pattern") else set() for p in preds]
slv=[val(p,"sleeve_length") for p in preds]
nck=[val(p,"neckline") for p in preds]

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

any_pat=np.array([len(s)>0 for s in pat]); multi=np.array([len(s)>=2 for s in col])
hasslv=np.array([v not in (None,"Sleeveless") for v in slv])
def vec(a,v):
    if a=="color":
        if v=="ANY_MULTI": return multi
        return np.array([v in s for s in col])
    if a=="pattern":
        if v=="PLAIN": return ~any_pat
        if v=="ANY_PATTERN": return any_pat
        return np.array([v in s for s in pat])
    if a=="sleeve_length":
        if v=="ANY_SLEEVE": return hasslv
        return np.array([x==v for x in slv])
    if a=="neckline":
        return np.array([x==v for x in nck])
    return np.zeros(len(gids),bool)

print(f"{'约束':28s} {'条数':>5s} {'目标满足率':>9s} {'图库基线率':>9s} {'提升倍数':>8s}")
by=__import__("collections").defaultdict(list)
for i,c in enumerate(cons):
    for a,v in c: by[(a,v)].append(i)
for (a,v),qs in sorted(by.items(), key=lambda kv:-len(kv[1])):
    if len(qs)<15: continue
    m=vec(a,v)
    rate_t=m[tgt[qs]].mean()*100
    rate_g=m.mean()*100
    lift=rate_t/max(rate_g,1e-6)
    print(f"{a+'='+v:28s} {len(qs):5d} {rate_t:8.1f}% {rate_g:8.1f}% {lift:8.2f}x")
