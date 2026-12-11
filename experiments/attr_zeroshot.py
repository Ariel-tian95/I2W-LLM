# -*- coding: utf-8 -*-
"""对比：iMaterialist 训练的头 vs CLIP 零样本提示词，在 FashionIQ 前沿的判别力。"""
import csv, json, re, sys
from pathlib import Path
import numpy as np, torch
ROOT=Path("g:/大学/课程/商务大数据分析")
REPO=ROOT/".tmp/repo_min"
DELIV=ROOT/"Composed-Image-Retrieval/data/memberB/step5b/deliverable"
CKPT=ROOT/"Composed-Image-Retrieval/checkpoints/context_i2w/epoch_30.pt"
FEAT=ROOT/"I2W-experiment/results/phase2/gpu/phase2_out/baseline/features"
CAPS=ROOT/"I2W-experiment/data/diagnostics/raw/cap.dress.val.json"
SYN =ROOT/"Composed-Image-Retrieval/docs/attribute_mapping/text_synonyms.csv"

sys.path.insert(0,str(REPO))
try:
    from pkg_resources import packaging  # noqa
    import packaging.version  # noqa
except Exception: pass
from model.model import build_model
from third_party.open_clip.simple_tokenizer import SimpleTokenizer
_TOK=SimpleTokenizer()
CTX=77
def tokenize(texts):
    out=[]
    for t in texts:
        ids=[_TOK.encoder["<|startoftext|>"]]+_TOK.encode(t)[:CTX-2]+[_TOK.encoder["<|endoftext|>"]]
        row=np.zeros(CTX,dtype=np.int64); row[:len(ids)]=ids
        out.append(torch.from_numpy(row))
    return torch.stack(out)

G=np.load(FEAT/"dress_gallery_features.npy").astype(np.float32)
Q=np.load(FEAT/"dress_query_features.npy").astype(np.float32)
gids=json.loads((FEAT/"dress_gallery_ids.json").read_text(encoding="utf-8"))
tids=json.loads((FEAT/"dress_target_ids.json").read_text(encoding="utf-8"))
caps=json.loads(CAPS.read_text(encoding="utf-8"))
gidx={g:i for i,g in enumerate(gids)}
tgt=np.array([gidx[t] for t in tids]); ref=np.array([gidx[c["candidate"]] for c in caps])

print("加载 CLIP（CPU）...", flush=True)
ck=torch.load(CKPT,map_location="cpu",weights_only=False)
sd={k.removeprefix("module."):v for k,v in ck["state_dict"].items()}
model=build_model(sd).float().eval()
del ck,sd

@torch.no_grad()
def text_emb(prompts):
    out=[]
    for p in prompts:
        t=tokenize([p])
        f=model.encode_text(t)
        out.append(f[0]/f[0].norm())
    return torch.stack(out).numpy()

# 词表
fh=json.loads((DELIV/"frozen_heads.json").read_text(encoding="utf-8"))
vocab=json.loads((DELIV/"vocabulary.json").read_text(encoding="utf-8"))["attributes"]
COLORS=vocab["color"]["classes"]; PATTERNS=vocab["pattern"]["classes"]
print("颜色类:",len(COLORS)," 图案类:",len(PATTERNS))
T_col=text_emb([f"a photo of a {c.lower()} dress" for c in COLORS])
T_pat=text_emb([f"a photo of a dress with {p.lower()} pattern" for p in PATTERNS])
S_col=G@T_col.T          # (3817, 20)
S_pat=G@T_pat.T

sims=Q@G.T; order=np.argsort(-sims,axis=1)

rows=list(csv.DictReader(open(SYN,encoding="utf-8-sig"))); ba={}
for r in rows:
    if r["status"] in ("mapped","plain"): ba.setdefault(r["attribute"],[]).append(r)
for a in ba: ba[a].sort(key=lambda r:-len(r["surface_form"]))
def parse(t):
    t=" ".join(t).lower(); out=set()
    for a in ("color","pattern"):
        for r in ba.get(a,[]):
            s=r["surface_form"]
            if re.search(r"(?<![a-z])"+re.escape(s).replace(r"\ ",r"\s+")+r"(?![a-z])",t): out.add((a,r["target_class"]))
    return sorted(out)
cons=[parse(c["captions"]) for c in caps]

def disc_color(cls):
    j=COLORS.index(cls); s=S_col[:,j]
    vs=[]
    for i,c in enumerate(cons):
        if ( "color", cls) not in c: continue
        top=[k for k in order[i][:10] if k!=tgt[i]]
        vs.append(float(s[tgt[i]]-s[top].mean()))
    return np.array(vs)
def disc_pat(cls):
    if cls=="ANY_PATTERN": s=S_pat.max(1)
    elif cls=="PLAIN":     s=-S_pat.max(1)
    else:
        if cls not in PATTERNS: return np.array([])
        s=S_pat[:,PATTERNS.index(cls)]
    vs=[]
    for i,c in enumerate(cons):
        if ("pattern", cls) not in c: continue
        top=[k for k in order[i][:10] if k!=tgt[i]]
        vs.append(float(s[tgt[i]]-s[top].mean()))
    return np.array(vs)

print("\n=== CLIP 零样本在 FashionIQ 前沿的判别力 ===")
allc=[]
for cls in COLORS:
    v=disc_color(cls)
    if len(v)>=15:
        allc+=list(v)
        print(f"  color={cls:10s} n={len(v):3d}  目标-前10 {v.mean():+.4f}  为正 {(v>0).mean()*100:5.1f}%")
if allc:
    a=np.array(allc); print(f"  颜色合计 n={len(a)}  差 {a.mean():+.4f}  为正 {(a>0).mean()*100:.1f}%")
allp=[]
for cls in ("ANY_PATTERN","PLAIN")+tuple(PATTERNS):
    v=disc_pat(cls)
    if len(v)>=15:
        allp+=list(v)
        print(f"  pattern={cls:14s} n={len(v):3d}  目标-前10 {v.mean():+.4f}  为正 {(v>0).mean()*100:5.1f}%")
if allp:
    a=np.array(allp); print(f"  图案合计 n={len(a)}  差 {a.mean():+.4f}  为正 {(a>0).mean()*100:.1f}%")
