#!/usr/bin/env python3
"""从 FashionIQ val 标注构建 Phase 2 诊断查询集。

输入是官方 cap.{dress,shirt,toptee}.val.json。输出：
  - data/diagnostics/tagged_queries.jsonl   全部查询 + 规则标签
  - data/diagnostics/attribute_queries.jsonl 每个类别最多 80 条属性查询
  - data/diagnostics/control_queries.jsonl   每个类别最多 10 条“无变化”对照
  - data/diagnostics/summary.json            计数、词表、生成参数
  - data/splits/probe_queries.json           每类 probe(偶数)/heldout(奇数) 下标

注意：这是规则标注，不是人工 ground truth。Phase 2 只把它当“筛选与分层”的工具；
属性是否正确仍要人工看 Top-K 或借助 CLIP 零样本分类器，并在报告里注明。

用法：
    python -I experiments/build_diagnostic_queries.py \
        --raw data/diagnostics/raw \
        --out data/diagnostics \
        --splits-out data/splits/probe_queries.json
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

LEXICON = {
    "color": [
        "red", "blue", "green", "black", "white", "grey", "gray", "brown", "pink",
        "purple", "yellow", "orange", "navy", "beige", "silver", "gold", "maroon",
        "burgundy", "teal", "turquoise", "olive", "cream", "ivory", "tan", "khaki",
        "darker", "lighter", "brighter", "color", "colour", "colored", "coloured",
        "shade", "hue", "pastel", "neon",
    ],
    "sleeve": [
        "sleeve", "sleeves", "sleeveless", "long sleeve", "short sleeve",
        "three quarter", "3/4 sleeve", "strap", "straps", "spaghetti strap",
    ],
    "length": [
        "long", "short", "longer", "shorter", "maxi", "mini", "midi", "knee",
        "ankle", "floor", "cropped", "crop", "above knee", "below knee",
    ],
    "fit": [
        "tight", "tighter", "loose", "looser", "fitted", "slim", "baggy",
        "relaxed", "oversized", "regular", "flare", "a line", "bodycon",
        "straight", "high waisted", "low waisted", "empire waist", "wrap",
    ],
    "pattern": [
        "stripe", "striped", "floral", "print", "printed", "pattern", "patterned",
        "polka", "plaid", "check", "checked", "chevron", "geometric", "solid",
        "plain", "pleated", "ruffle", "ruffled", "embroidered", "sequin",
    ],
    "material": [
        "cotton", "silk", "satin", "leather", "denim", "knit", "wool", "chiffon",
        "lace", "velvet", "linen", "synthetic", "shiny", "matte", "sheer",
        "suede", "mesh", "jersey", "tweed", "cashmere",
    ],
    "neckline": [
        "neck", "neckline", "collar", "v neck", "crew", "scoop", "turtleneck",
        "halter", "off shoulder", "one shoulder", "shoulder", "collarless",
    ],
}

PRESERVE_CUES = [
    "keep", "keeping", "kept", "retain", "retaining", "same", "still", "remain",
    "unchanged", "identical", "exactly", "no change", "not change",
]

PRIORITY = ["color", "sleeve", "length", "pattern", "material", "fit", "neckline"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", default="data/diagnostics/raw")
    p.add_argument("--out", default="data/diagnostics")
    p.add_argument("--splits-out", default="data/splits/probe_queries.json")
    p.add_argument("--per-category", type=int, default=80)
    p.add_argument("--controls-per-category", type=int, default=10)
    return p.parse_args()


def normalize(text: str) -> str:
    text = text.lower().replace("&", " and ")
    text = re.sub(r"[^a-z0-9/ ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def find_terms(text: str, terms: list[str]) -> list[str]:
    hits = []
    for term in terms:
        if " " in term or "/" in term:
            if term in text:
                hits.append(term)
        elif re.search(rf"\b{re.escape(term)}\b", text):
            hits.append(term)
    return sorted(set(hits))


def tag_query(category: str, index: int, item: dict) -> dict:
    caps = [str(c) for c in item.get("captions", [])]
    joined = normalize(" ".join(caps))
    evidence = {attr: find_terms(joined, terms) for attr, terms in LEXICON.items()}
    evidence = {k: v for k, v in evidence.items() if v}
    preserve = find_terms(joined, PRESERVE_CUES)
    attributes = [a for a in PRIORITY if a in evidence]
    no_attr = not attributes
    return {
        "category": category,
        "index": index,
        "candidate": str(item["candidate"]),
        "target": str(item["target"]),
        "captions": caps,
        "text": f"a photo of <|replace|> , {caps[1].strip()} and {caps[0].strip()}",
        "attributes": attributes,
        "evidence": evidence,
        "preserve_cues": preserve,
        "is_no_change": bool(no_attr and preserve),
        "primary_attribute": attributes[0] if attributes else ("control" if preserve else "unknown"),
    }


def stratified_select(rows: list[dict], per_category: int) -> list[dict]:
    """按属性（多标签）轮转选样，保证 sleeve/length/fit 等不被 color 淹没。"""
    groups = {attr: [r for r in rows if attr in r["attributes"]] for attr in PRIORITY}
    for g in groups.values():
        g.sort(key=lambda r: r["index"])
    selected = []
    seen = set()
    pos = {attr: 0 for attr in PRIORITY}
    keys = [attr for attr in PRIORITY if groups[attr]]
    while len(selected) < per_category and keys:
        progressed = False
        for attr in keys:
            if len(selected) >= per_category:
                break
            while pos[attr] < len(groups[attr]):
                r = groups[attr][pos[attr]]
                pos[attr] += 1
                if r["index"] not in seen:
                    selected.append(r)
                    seen.add(r["index"])
                    progressed = True
                    break
        if not progressed:
            break
    selected.sort(key=lambda r: r["index"])
    return selected


def main() -> int:
    args = parse_args()
    raw = Path(args.raw)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    splits_out = Path(args.splits_out)
    splits_out.parent.mkdir(parents=True, exist_ok=True)

    all_rows = []
    attribute_rows = []
    control_rows = []
    summary = {"per_category": {}, "lexicon": LEXICON, "preserve_cues": PRESERVE_CUES,
               "per_category_limit": args.per_category, "controls_limit": args.controls_per_category}
    splits = {}

    for category in ("dress", "shirt", "toptee"):
        items = json.loads((raw / f"cap.{category}.val.json").read_text(encoding="utf-8"))
        rows = [tag_query(category, i, item) for i, item in enumerate(items)]
        all_rows.extend(rows)

        selected = stratified_select(rows, args.per_category)
        attribute_rows.extend(selected)
        controls = [r for r in rows if r["is_no_change"]][: args.controls_per_category]
        control_rows.extend(controls)

        counts = Counter(r["primary_attribute"] for r in rows)
        summary["per_category"][category] = {
            "queries": len(rows),
            "tagged_attribute": sum(1 for r in rows if r["attributes"]),
            "no_change": sum(1 for r in rows if r["is_no_change"]),
            "primary_counts": dict(counts),
            "selected_attribute": len(selected),
            "selected_attribute_counts": dict(Counter(a for r in selected for a in r["attributes"])),
            "selected_controls": len(controls),
        }
        even = [r["index"] for r in rows if r["index"] % 2 == 0]
        odd = [r["index"] for r in rows if r["index"] % 2 == 1]
        splits[category] = {"probe_even": even, "heldout_odd": odd,
                            "counts": {"probe_even": len(even), "heldout_odd": len(odd)}}

    def write_jsonl(path: Path, rows: list[dict]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    write_jsonl(out / "tagged_queries.jsonl", all_rows)
    write_jsonl(out / "attribute_queries.jsonl", attribute_rows)
    write_jsonl(out / "control_queries.jsonl", control_rows)
    summary["totals"] = {
        "queries": len(all_rows),
        "tagged_attribute": sum(1 for r in all_rows if r["attributes"]),
        "no_change": sum(1 for r in all_rows if r["is_no_change"]),
        "selected_attribute": len(attribute_rows),
        "selected_attribute_counts": dict(Counter(a for r in attribute_rows for a in r["attributes"])),
        "selected_controls": len(control_rows),
    }
    summary["notes"] = [
        "规则标注用于筛选和分层，不是人工 ground truth。",
        "颜色词（darker/lighter/颜色名）覆盖了大多数 query，不能据此认为模型只改颜色。",
        "属性正确性仍需人工检查 Top-K 或 CLIP 零样本分类器辅助，并在报告里注明。",
    ]
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    splits_out.write_text(json.dumps(splits, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"tagged: {len(all_rows)} | attribute selected: {len(attribute_rows)} | controls: {len(control_rows)}")
    print(json.dumps(summary["totals"], ensure_ascii=False))
    for cat, s in summary["per_category"].items():
        print(cat, s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
