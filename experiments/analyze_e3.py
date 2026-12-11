#!/usr/bin/env python3
"""分析 E3 文本侧诊断：整体指标 + 属性子集对比。

输入：
  --e3-dir      E3 输出目录（含 e3_text_metrics.csv 与 ranks/）
  --diagnostics build_diagnostic_queries.py 的输出目录
  --out         分析输出目录

输出：
  e3_attribute_recall.csv   每个 variant/category/subset 的 R@K 与相对 official 的差值
  e3_variant_overall.csv    每个 variant 的三类加权平均
  e3_summary.json           关键对比摘要
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

CATS = ("dress", "shirt", "toptee")
ATTRS = ("color", "sleeve", "length", "fit", "pattern", "material", "neckline")
KS = (1, 5, 10, 50)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--e3-dir", required=True)
    p.add_argument("--diagnostics", required=True)
    p.add_argument("--out", required=True)
    return p.parse_args()


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def recall(ranks: np.ndarray, k: int) -> float:
    return float((ranks <= k).mean() * 100) if len(ranks) else float("nan")


def main() -> int:
    args = parse_args()
    e3_dir = Path(args.e3_dir)
    diag = Path(args.diagnostics)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    metrics = list(csv.DictReader((e3_dir / "e3_text_metrics.csv").open(encoding="utf-8")))
    variants = sorted({r["variant"] for r in metrics})
    tagged = read_jsonl(diag / "tagged_queries.jsonl")
    by_cat = defaultdict(list)
    for r in tagged:
        by_cat[r["category"]].append(r)
    for c in by_cat:
        by_cat[c].sort(key=lambda r: r["index"])

    rows = []
    official = {}
    for variant in variants:
        for cat in CATS:
            rank_path = e3_dir / "ranks" / f"{variant}_{cat}.npy"
            if not rank_path.is_file():
                continue
            ranks = np.load(rank_path)
            queries = by_cat.get(cat, [])
            n = min(len(ranks), len(queries))
            if n == 0:
                continue

            def add(subset: str, idxs: list[int]) -> None:
                idxs = [i for i in idxs if i < n]
                if not idxs:
                    return
                r = ranks[idxs]
                row = {"variant": variant, "category": cat, "subset": subset, "queries": len(idxs)}
                for k in KS:
                    row[f"R@{k}"] = round(recall(r, k), 4)
                rows.append(row)

            add("all", list(range(n)))
            for attr in ATTRS:
                add(attr, [i for i, q in enumerate(queries[:n]) if attr in q.get("attributes", [])])
            add("no_change", [i for i, q in enumerate(queries[:n]) if q.get("is_no_change")])

    # deltas vs official
    for row in rows:
        if row["variant"] == "composed_official":
            official[(row["category"], row["subset"])] = row
    for row in rows:
        ref = official.get((row["category"], row["subset"]))
        if ref:
            for k in KS:
                row[f"delta_R@{k}"] = round(row[f"R@{k}"] - ref[f"R@{k}"], 4)

    csv_path = out_dir / "e3_attribute_recall.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # overall weighted by queries
    overall = []
    for variant in variants:
        for split in ("all",):
            group = [r for r in metrics if r["variant"] == variant and r["split"] == split]
            if not group:
                continue
            w = np.array([float(r["queries"]) for r in group])
            row = {"variant": variant, "split": split, "categories": len(group)}
            for k in ("R@1", "R@5", "R@10", "R@50", "R@100"):
                row[k] = round(float(np.average([float(r[k]) for r in group], weights=w)), 4)
            overall.append(row)
    with (out_dir / "e3_variant_overall.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(overall[0].keys()))
        writer.writeheader()
        writer.writerows(overall)

    # key comparisons: attribute deltas of selected variants
    key_variants = ("composed_category", "composed_with", "text_only_clean", "image_only", "mixture")
    summary = {"variants": variants, "overall": overall, "attribute_deltas": {}}
    for variant in key_variants:
        d = {}
        for attr in ATTRS:
            vals = [r.get("delta_R@10") for r in rows if r["variant"] == variant and r["subset"] == attr]
            vals = [v for v in vals if v is not None]
            if vals:
                d[attr] = round(float(np.mean(vals)), 4)
        summary["attribute_deltas"][variant] = d
    (out_dir / "e3_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("overall:")
    for r in overall:
        print(f"  {r['variant']:<20} R@10={r['R@10']:.2f} R@50={r['R@50']:.2f}")
    print("\nattribute delta R@10 vs composed_official:")
    for variant, d in summary["attribute_deltas"].items():
        print(f"  {variant:<20} " + " ".join(f"{a}:{v:+.2f}" for a, v in d.items()))
    print(f"\n写出: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
