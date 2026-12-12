# -*- coding: utf-8 -*-
"""生成三类汇总结果，供 report/ 使用。"""
import json, math
from pathlib import Path

OUT = Path("g:/大学/课程/商务大数据分析/I2W-experiment/report/assets")
OUT.mkdir(parents=True, exist_ok=True)

# 内核输出里用原始（未舍入）指标算出的增量
DELTA = {"dress": (3.37, 3.97), "shirt": (2.50, 2.85), "toptee": (2.55, 3.06)}

def pval(f, b):
    t = f + b
    return 1.0 if t == 0 else min(1.0, 2 * sum(math.comb(t, i) for i in range(min(f, b) + 1)) / 2 ** t)

ROWS = [
    # 品类, n, 基线R10, 基线R50, E6 R10, E6 R50, 组合R10, 组合R50, 修复, 破坏, VLM单独R10
    ("dress",  2017, 23.60, 45.81, 25.53, 48.49, 26.97, 49.78, 108, 40, 25.09),
    ("shirt",  2038, 29.83, 48.87, 31.89, 51.42, 32.34, 51.72,  99, 48, None),
    ("toptee", 1961, 30.75, 52.93, 32.69, 55.07, 33.30, 55.99,  88, 38, None),
]

out = []
for cat, n, b10, b50, e10, e50, c10, c50, f, b, v10 in ROWS:
    out.append({
        "category": cat, "n": n,
        "baseline": {"R10": b10, "R50": b50},
        "e6": {"R10": e10, "R50": e50, "d10": round(e10 - b10, 2), "d50": round(e50 - b50, 2)},
        # Δ 取内核用未舍入值算出的结果，避免二次舍入造成 0.01 的偏差
        "combined": {"R10": c10, "R50": c50, "d10": DELTA[cat][0], "d50": DELTA[cat][1]},
        "vlm_only": {"R10": v10} if v10 else None,
        "fix": f, "break": b, "p": pval(f, b),
    })

avg = {
    "baseline": {"R10": round(sum(r["baseline"]["R10"] for r in out) / 3, 2),
                 "R50": round(sum(r["baseline"]["R50"] for r in out) / 3, 2)},
    "e6": {"R10": round(sum(r["e6"]["R10"] for r in out) / 3, 2),
           "R50": round(sum(r["e6"]["R50"] for r in out) / 3, 2)},
    "combined": {"R10": round(sum(r["combined"]["R10"] for r in out) / 3, 2),
                 "R50": round(sum(r["combined"]["R50"] for r in out) / 3, 2)},
}
avg["e6"]["d10"] = round(avg["e6"]["R10"] - avg["baseline"]["R10"], 2)
avg["e6"]["d50"] = round(avg["e6"]["R50"] - avg["baseline"]["R50"], 2)
avg["combined"]["d10"] = round(avg["combined"]["R10"] - avg["baseline"]["R10"], 2)
avg["combined"]["d50"] = round(avg["combined"]["R50"] - avg["baseline"]["R50"], 2)

data = {"categories": out, "average": avg,
        "paper": {"R10": 27.8, "R50": 48.9},
        "paper_by_cat": {"dress": {"R10": 23.1, "R50": 45.3},
                         "shirt": {"R10": 29.7, "R50": 48.6},
                         "toptee": {"R10": 30.6, "R50": 52.9}}}
(OUT / "three_categories.json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(data["average"], ensure_ascii=False))
print("saved", OUT / "three_categories.json")
