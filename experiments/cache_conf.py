import json, sys
from pathlib import Path
import numpy as np
ROOT=Path("g:/大学/课程/商务大数据分析")
DELIV=ROOT/"Composed-Image-Retrieval/data/memberB/step5b/deliverable"
FEAT=ROOT/"I2W-experiment/results/phase2/gpu/phase2_out/baseline/features"
sys.path.insert(0,str(DELIV)); import predict
G=np.load(FEAT/"dress_gallery_features.npy").astype(np.float32)
ATTRS=["category","color","sleeve_length","neckline","pattern","material_texture"]
out=np.zeros((len(G),len(ATTRS)),np.float32)
for i in range(len(G)):
    p=predict.predict_from_features(G[i])
    for k,a in enumerate(ATTRS):
        c=p[a]["confidence"]
        out[i,k]=float(np.mean(c)) if isinstance(c,list) and c else (0.0 if isinstance(c,list) else float(c))
np.save(ROOT/"I2W-experiment/results/phase2/attr_conf_dress.npy", out)
print("写入", out.shape, "均值", out.mean(0).round(3))
