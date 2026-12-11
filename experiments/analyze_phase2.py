#!/usr/bin/env python3
"""分析 Phase 2 的基线、属性子集和 gate/IVS 探针结果。

输入：
  --baseline-dir  reproduce.py 的输出目录（含 summary.json 与 features/）
  --probe-csv     phase2_probes.py 的 probe_metrics.csv
  --diagnostics   build_diagnostic_queries.py 的输出目录
  --out           分析输出目录

输出：
  attribute_recall.csv     每个类别/属性的 R@K（基于 target rank）
  failure_cases.csv        rank>10 的诊断查询
  probe_deltas.csv         每个探针配置相对 s=1 / alpha=1 的差值
  probe_best.json          在 probe 半集上选出的最佳配置，及 heldout 数字
  analysis_summary.json    整体摘要

注意：attribute_recall 衡量“属性相关查询的检索成功率”，不是“属性是否正确”。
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
    p.add_argument("--baseline-dir", required=True)
    p.add_argument("--probe-csv", required=True)
    p.add_argument("--diagnostics", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--failure-rank", type=int, default=10)
    return p.parse_args()


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def recall_at(ranks: np.ndarray, k: int) -> float:
    return float((ranks <= k).mean() * 100) if len(ranks) else float("nan")


def baseline_attribute_recall(baseline_dir: Path, diagnostics: Path, out_dir: Path) -> list[dict]:
    tagged = read_jsonl(diagnostics / "tagged_queries.jsonl")
    by_cat = defaultdict(list)
    for r in tagged:
        by_cat[r["category"]].append(r)

    rows = []
    for cat in CATS:
        ranks_path = baseline_dir / "features" / f"{cat}_target_ranks.npy"
        if not ranks_path.is_file():
            print(f"[WARN] 缺 {ranks_path}")
            continue
        ranks = np.load(ranks_path)
        queries = sorted(by_cat.get(cat, []), key=lambda r: r["index"])
        if len(queries) != len(ranks):
            print(f"[WARN] {cat}: 诊断 {len(queries)} 条 vs ranks {len(ranks)} 条，按较小长度截断")
        n = min(len(queries), len(ranks))

        def add(label: str, idxs: list[int]) -> None:
            idxs = [i for i in idxs if i < n]
            if not idxs:
                return
            r = ranks[idxs]
            row = {"category": cat, "subset": label, "queries": len(idxs),
                   "rank_mean": round(float(r.mean()), 2), "rank_median": int(np.median(r))}
            for k in KS:
                row[f"R@{k}"] = round(recall_at(r, k), 2)
            rows.append(row)

        add("all", list(range(n)))
        for attr in ATTRS:
            add(attr, [i for i, q in enumerate(queries[:n]) if attr in q.get("attributes", [])])
        add("no_change", [i for i, q in enumerate(queries[:n]) if q.get("is_no_change")])
        # 控制组按 primary_attribute == control 也算
        add("control", [i for i, q in enumerate(queries[:n]) if q.get("primary_attribute") == "control"])

    path = out_dir / "attribute_recall.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)
    return rows


def failure_cases(baseline_dir: Path, diagnostics: Path, out_dir: Path, threshold: int) -> list[dict]:
    tagged = read_jsonl(diagnostics / "tagged_queries.jsonl")
    by_cat = defaultdict(list)
    for r in tagged:
        by_cat[r["category"]].append(r)
    rows = []
    for cat in CATS:
        ranks_path = baseline_dir / "features" / f"{cat}_target_ranks.npy"
        if not ranks_path.is_file():
            continue
        ranks = np.load(ranks_path)
        queries = sorted(by_cat.get(cat, []), key=lambda r: r["index"])
        for i, q in enumerate(queries[: len(ranks)]):
            if ranks[i] > threshold and q.get("attributes"):
                rows.append({
                    "category": cat, "index": q["index"], "rank": int(ranks[i]),
                    "primary_attribute": q.get("primary_attribute"),
                    "attributes": ",".join(q.get("attributes", [])),
                    "candidate": q["candidate"], "target": q["target"],
                    "caption1": q["captions"][0], "caption2": q["captions"][1],
                })
    rows.sort(key=lambda r: (r["category"], r["rank"]))
    path = out_dir / "failure_cases.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)
    return rows


def read_probe_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("value", "queries", "gallery", "seconds", "rank_mean"):
            r[k] = float(r[k])
        for k in ("R@1", "R@5", "R@10", "R@50", "R@100"):
            r[k] = float(r[k])
    return rows


def probe_analysis(rows: list[dict], out_dir: Path) -> dict:
    # baseline: gate s=1, ivs alpha=1
    base = {}
    for r in rows:
        if (r["probe"] == "gate" and r["label"] == "s=1") or (r["probe"] == "ivs" and r["label"] == "alpha=1"):
            base[(r["probe"], r["category"], r["split"])] = r

    deltas = []
    for r in rows:
        b = base.get((r["probe"], r["category"], r["split"]))
        if not b:
            continue
        d = dict(r)
        for k in ("R@1", "R@5", "R@10", "R@50", "rank_mean"):
            d[f"delta_{k}"] = round(r[k] - b[k], 4)
        deltas.append(d)

    if deltas:
        path = out_dir / "probe_deltas.csv"
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(deltas[0].keys()))
            writer.writeheader()
            writer.writerows(deltas)

    # 在 probe 半集上按 R@10 选最佳；报告 heldout
    best = {}
    for probe in ("gate", "ivs"):
        for cat in CATS:
            cand = [r for r in rows if r["probe"] == probe and r["category"] == cat and r["split"] == "probe"]
            if not cand:
                continue
            winner = max(cand, key=lambda r: (r["R@10"], r["R@50"], -abs(r["value"] - 1.0)))
            held = [r for r in rows if r["probe"] == probe and r["category"] == cat
                    and r["split"] == "heldout" and r["label"] == winner["label"]]
            best[f"{probe}/{cat}"] = {
                "selected_on": "probe (even)",
                "label": winner["label"],
                "value": winner["value"],
                "probe": {k: winner[k] for k in ("queries", "R@1", "R@5", "R@10", "R@50", "rank_mean")},
                "heldout": ({k: held[0][k] for k in ("queries", "R@1", "R@5", "R@10", "R@50", "rank_mean")}
                            if held else None),
            }

    # 三类加权平均（按 queries 加权）
    overall = {}
    for probe in ("gate", "ivs"):
        for split in ("probe", "heldout", "all"):
            for label in sorted({r["label"] for r in rows if r["probe"] == probe and r["split"] == split}):
                group = [r for r in rows if r["probe"] == probe and r["split"] == split and r["label"] == label]
                if not group:
                    continue
                w = np.array([r["queries"] for r in group], dtype=float)
                key = f"{probe}/{split}/{label}"
                overall[key] = {
                    "categories": len(group),
                    "R@10": round(float(np.average([r["R@10"] for r in group], weights=w)), 4),
                    "R@50": round(float(np.average([r["R@50"] for r in group], weights=w)), 4),
                    "rank_mean": round(float(np.average([r["rank_mean"] for r in group], weights=w)), 4),
                }

    result = {"best_on_probe": best, "weighted_overall": overall}
    (out_dir / "probe_best.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


def main() -> int:
    args = parse_args()
    baseline_dir = Path(args.baseline_dir)
    diagnostics = Path(args.diagnostics)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = {}
    baseline_json = baseline_dir / "summary.json"
    if baseline_json.is_file():
        summary["baseline"] = json.loads(baseline_json.read_text(encoding="utf-8"))
        print("baseline:", json.dumps(summary["baseline"].get("comparison", {}), ensure_ascii=False))

    attr_rows = baseline_attribute_recall(baseline_dir, diagnostics, out_dir)
    print(f"attribute_recall: {len(attr_rows)} 行")
    for r in attr_rows:
        print(f"  {r['category']:<7} {r['subset']:<10} n={r['queries']:<5} R@10={r['R@10']:<6} R@50={r['R@50']}")

    fails = failure_cases(baseline_dir, diagnostics, out_dir, args.failure_rank)
    print(f"failure_cases (rank>{args.failure_rank}): {len(fails)} 条")

    probe_path = Path(args.probe_csv)
    if probe_path.is_file():
        probe_rows = read_probe_csv(probe_path)
        probe_result = probe_analysis(probe_rows, out_dir)
        summary["probe"] = probe_result
        print("probe best:", json.dumps(probe_result["best_on_probe"], ensure_ascii=False, indent=2)[:3000])
    else:
        print(f"[WARN] 缺 {probe_path}")

    (out_dir / "analysis_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("写出:", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
