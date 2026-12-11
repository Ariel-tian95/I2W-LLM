#!/usr/bin/env python3
"""E5 结果分析：整体、属性子集、McNemar、bootstrap。

输入：
  --e5-dir        E5 输出目录（含 ranks/gamma*_delta*_{cat}.npy）
  --baseline-dir  phase2 基线输出（features/{cat}_target_ranks.npy）
  --diagnostics   属性标签（tagged_queries.jsonl）
  --out           分析输出
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

CATS = ("dress", "shirt", "toptee")
ATTRS = ("color", "sleeve", "length", "fit", "pattern", "material", "neckline")
KS = (1, 5, 10, 50)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--e5-dir", required=True)
    p.add_argument("--baseline-dir", required=True)
    p.add_argument("--diagnostics", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--gamma", type=float, default=0.25)
    p.add_argument("--delta", type=float, default=0.1)
    p.add_argument("--bootstrap", type=int, default=3000)
    return p.parse_args()


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def recall(ranks: np.ndarray, k: int) -> float:
    return float((ranks <= k).mean() * 100) if len(ranks) else float("nan")


def binom_two_sided(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n) * 2
    return min(1.0, p)


def mcnemar(base: np.ndarray, e5: np.ndarray, k: int) -> dict:
    bc = base <= k
    ec = e5 <= k
    b = int(np.sum(~bc & ec))
    c = int(np.sum(bc & ~ec))
    return {"k": k, "b_wrong_to_right": b, "c_right_to_wrong": c, "net": b - c, "p_two_sided": binom_two_sided(b, c)}


def bootstrap_delta(base: np.ndarray, e5: np.ndarray, k: int, rounds: int, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    bc = (base <= k).astype(np.float64)
    ec = (e5 <= k).astype(np.float64)
    n = len(bc)
    if n == 0:
        return {"delta": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    idx = rng.integers(0, n, size=(rounds, n))
    deltas = ec[idx].mean(axis=1) - bc[idx].mean(axis=1)
    return {"delta": round(float((ec.mean() - bc.mean()) * 100), 4),
            "ci_low": round(float(np.percentile(deltas, 2.5) * 100), 4),
            "ci_high": round(float(np.percentile(deltas, 97.5) * 100), 4)}


def main() -> int:
    args = parse_args()
    e5_dir = Path(args.e5_dir)
    base_dir = Path(args.baseline_dir)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    tagged = read_jsonl(Path(args.diagnostics) / "tagged_queries.jsonl")
    by_cat = defaultdict(list)
    for r in tagged:
        by_cat[r["category"]].append(r)
    for c in by_cat:
        by_cat[c].sort(key=lambda r: r["index"])

    rows = []
    sig = []
    summary = {"gamma": args.gamma, "delta": args.delta, "per_category": {}, "attribute_deltas": {}}

    for cat in CATS:
        base = np.load(base_dir / "features" / f"{cat}_target_ranks.npy")
        e5_path = e5_dir / "ranks" / f"gamma{args.gamma:g}_delta{args.delta:g}_{cat}.npy"
        e5 = np.load(e5_path)
        queries = by_cat.get(cat, [])
        n = min(len(base), len(e5), len(queries))
        base, e5 = base[:n], e5[:n]

        # splits
        for split, mask in (
            ("probe", np.array([q["index"] % 2 == 0 for q in queries[:n]])),
            ("heldout", np.array([q["index"] % 2 == 1 for q in queries[:n]])),
            ("all", np.ones(n, dtype=bool)),
        ):
            b, e = base[mask], e5[mask]
            row = {"category": cat, "split": split, "queries": int(mask.sum())}
            for k in KS:
                row[f"base_R@{k}"] = round(recall(b, k), 4)
                row[f"e5_R@{k}"] = round(recall(e, k), 4)
                row[f"delta_R@{k}"] = round(row[f"e5_R@{k}"] - row[f"base_R@{k}"], 4)
            rows.append(row)
            if split in ("heldout", "all"):
                for k in (10, 50):
                    m = mcnemar(b, e, k)
                    m.update({"category": cat, "split": split})
                    sig.append(m)

        # attributes (all split)
        for attr in ATTRS:
            idx = np.array([i for i, q in enumerate(queries[:n]) if attr in q.get("attributes", [])])
            if len(idx) == 0:
                continue
            b, e = base[idx], e5[idx]
            summary["attribute_deltas"].setdefault(attr, {})
            summary["attribute_deltas"][attr][cat] = {
                "n": int(len(idx)),
                "base_R@10": round(recall(b, 10), 4),
                "e5_R@10": round(recall(e, 10), 4),
                "delta_R@10": round(recall(e, 10) - recall(b, 10), 4),
                "base_R@50": round(recall(b, 50), 4),
                "e5_R@50": round(recall(e, 50), 4),
                "delta_R@50": round(recall(e, 50) - recall(b, 50), 4),
            }

    # overall weighted averages and significance
    all_rows = [r for r in rows if r["split"] == "all"]
    overall = {}
    for k in KS:
        w = np.array([r["queries"] for r in all_rows], dtype=float)
        overall[f"base_R@{k}"] = round(float(np.average([r[f"base_R@{k}"] for r in all_rows], weights=w)), 4)
        overall[f"e5_R@{k}"] = round(float(np.average([r[f"e5_R@{k}"] for r in all_rows], weights=w)), 4)
        overall[f"delta_R@{k}"] = round(overall[f"e5_R@{k}"] - overall[f"base_R@{k}"], 4)
    summary["overall_all"] = overall

    # bootstrap on heldout + all, per category
    boot = []
    for cat in CATS:
        base = np.load(base_dir / "features" / f"{cat}_target_ranks.npy")
        e5 = np.load(e5_dir / "ranks" / f"gamma{args.gamma:g}_delta{args.delta:g}_{cat}.npy")
        queries = by_cat.get(cat, [])
        n = min(len(base), len(e5), len(queries))
        base, e5 = base[:n], e5[:n]
        for split, mask in (
            ("heldout", np.array([q["index"] % 2 == 1 for q in queries[:n]])),
            ("all", np.ones(n, dtype=bool)),
        ):
            for k in (10, 50):
                d = bootstrap_delta(base[mask], e5[mask], k, args.bootstrap)
                boot.append({"category": cat, "split": split, "k": k, **d})
    summary["bootstrap"] = boot

    with (out / "e5_metrics_compare.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with (out / "e5_significance.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(sig[0].keys()))
        writer.writeheader()
        writer.writerows(sig)
    (out / "e5_analysis.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("overall (all):")
    for k in KS:
        print(f"  R@{k}: base {overall[f'base_R@{k}']:.2f} -> e5 {overall[f'e5_R@{k}']:.2f} "
              f"({overall[f'delta_R@{k}']:+.2f})")
    print("\nheldout per category:")
    for r in rows:
        if r["split"] == "heldout":
            print(f"  {r['category']:<7} base {r['base_R@10']:.2f} -> e5 {r['e5_R@10']:.2f} "
                  f"({r['delta_R@10']:+.2f}) | R@50 {r['delta_R@50']:+.2f}")
    print("\nMcNemar (R@10):")
    for m in sig:
        if m["k"] == 10:
            print(f"  {m['category']:<7} {m['split']:<8} b={m['b_wrong_to_right']:<4} c={m['c_right_to_wrong']:<4} "
                  f"p={m['p_two_sided']:.4g}")
    print("\nbootstrap ΔR@10 (heldout):")
    for b in boot:
        if b["split"] == "heldout" and b["k"] == 10:
            print(f"  {b['category']:<7} {b['delta']:+.2f} [{b['ci_low']:+.2f}, {b['ci_high']:+.2f}]")
    print("\nattribute ΔR@10:")
    for attr, d in summary["attribute_deltas"].items():
        vals = [v["delta_R@10"] for v in d.values()]
        print(f"  {attr:<9} " + " ".join(f"{c}:{v['delta_R@10']:+.2f}" for c, v in d.items())
              + f" | avg {np.mean(vals):+.2f}")
    print(f"\n写出: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
