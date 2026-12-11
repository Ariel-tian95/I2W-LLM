#!/usr/bin/env python3
"""E3: 文本侧诊断——CLIP 对修改指令的编码是不是瓶颈？

比较这些变体（都用同一份图库全局特征）：

1. composed_official：官方模板 `a photo of <|replace|> , cap2 and cap1`
2. composed_swap：交换 cap1/cap2
3. composed_category：模板里加入类别词 `a {category} that is cap1 and cap2`
4. composed_with：`a photo of <|replace|> with cap1 and cap2`
5. text_only_official：只编码官方模板（含 <|replace|>，无参考图）
6. text_only_clean：只编码 `a photo of a {category}, cap1 and cap2`（无占位符）
7. image_only：参考图 CLIP 全局特征
8. mixture：image_only + text_only_official（官方 mixture）

如果 composed_category / composed_with 在 sleeve/length/fit 子集上明显优于 official，
说明文本提示/类别上下文是瓶颈；如果 text_only_clean 也明显更好，说明模板/相对 caption
的编码有问题。反之，文本侧不是主因。

不训练、不改权重，只换文本和打分。
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

METRIC_KEYS = ("R@1", "R@5", "R@10", "R@50", "R@100")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", required=True)
    p.add_argument("--repro", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--categories", default="dress,shirt,toptee")
    p.add_argument("--splits", default="probe,heldout,all")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-queries", type=int, default=0)
    p.add_argument("--max-gallery", type=int, default=0)
    p.add_argument("--middle-dim", type=int, default=512)
    p.add_argument("--n-layer", type=int, default=2)
    return p.parse_args()


def normalize_data_root(path: Path) -> Path:
    path = path.expanduser().resolve()
    if (path / "fashion-iq" / "json").is_dir():
        return path / "fashion-iq"
    return path


def split_indices(queries: list[dict], name: str) -> list[int]:
    if name == "all":
        return list(range(len(queries)))
    parity = 0 if name == "probe" else 1
    return [i for i, q in enumerate(queries) if int(q["index"]) % 2 == parity]


def global_from_tokens(tokens: torch.Tensor, model) -> torch.Tensor:
    cls = model.visual.ln_post(tokens[:, 0, :])
    x = cls @ model.visual.proj
    return F.normalize(x.float(), dim=-1)


def ranks_from_scores(scores: torch.Tensor, gallery_ids: list[str],
                      queries: list[dict], indices: list[int]) -> np.ndarray:
    with torch.no_grad():
        order = scores.argsort(dim=-1, descending=True)
        n_q, n_g = order.shape
        rank_of = torch.empty_like(order)
        rank_of.scatter_(1, order, torch.arange(1, n_g + 1).repeat(n_q, 1))
        gidx = {g: i for i, g in enumerate(gallery_ids)}
        return np.asarray([int(rank_of[i, gidx[queries[j]["target_id"]]]) for i, j in enumerate(indices)])


def metrics_from_ranks(ranks: np.ndarray) -> dict:
    out = {}
    for k in (1, 5, 10, 50, 100):
        out[f"R@{k}"] = round(float((ranks <= k).mean() * 100), 4) if len(ranks) else float("nan")
    out["rank_mean"] = round(float(ranks.mean()), 2) if len(ranks) else float("nan")
    out["rank_median"] = int(np.median(ranks)) if len(ranks) else -1
    return out


def load_queries(category: str, data_root: Path) -> list[dict]:
    raw = json.loads((data_root / "json" / f"cap.{category}.val.json").read_text(encoding="utf-8"))
    out = []
    for i, item in enumerate(raw):
        caps = [str(c).strip() for c in item.get("captions", [])]
        if len(caps) != 2:
            raise ValueError(f"{category} 第 {i} 条 captions 不是 2 句")
        out.append({"index": i, "reference_id": str(item["candidate"]),
                    "target_id": str(item["target"]), "cap1": caps[0], "cap2": caps[1]})
    return out


def build_variants(category: str, q: dict) -> dict[str, str]:
    c1, c2 = q["cap1"], q["cap2"]
    word = {"toptee": "top"}.get(category, category)
    return {
        "composed_official": f"a photo of <|replace|> , {c2} and {c1}",
        "composed_swap": f"a photo of <|replace|> , {c1} and {c2}",
        "composed_category": f"a photo of <|replace|> , a {word} that is {c1} and {c2}",
        "composed_with": f"a photo of <|replace|> with {c1} and {c2}",
        "text_only_official": f"a photo of <|replace|> , {c2} and {c1}",
        "text_only_clean": f"a photo of a {word}, {c1} and {c2}",
    }


def main() -> int:
    args = parse_args()
    repo = Path(args.repo).expanduser().resolve()
    repro_dir = Path(args.repro).expanduser().resolve()
    data_root = normalize_data_root(Path(args.data_root))
    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    ranks_dir = out_dir / "ranks"
    ranks_dir.mkdir(exist_ok=True)

    sys.path.insert(0, str(repro_dir))
    import reproduce as R  # noqa: E402

    R.setup_paths(repo)
    from model.clip import _transform  # noqa: E402
    from third_party.open_clip.clip import tokenize  # noqa: E402

    if args.device == "cuda" and not torch.cuda.is_available():
        print("[WARN] 没有 CUDA，退回 CPU")
        args.device = "cpu"
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    model, adapter, ckpt = R.build_from_checkpoint(
        Path(args.checkpoint).expanduser().resolve(), device, args.middle_dim, args.n_layer
    )
    transform = _transform(model.visual.input_resolution, is_train=False)
    split_token = int(tokenize(["<|replace|>"])[0, 1].item())

    categories = [x.strip() for x in args.categories.split(",") if x.strip()]
    splits = [x.strip() for x in args.splits.split(",") if x.strip()]
    rows = []

    for category in categories:
        images_dir = data_root / "images"
        split_file = data_root / "image_splits" / f"split.{category}.val.json"
        gallery_ids = R.load_ids(json.loads(split_file.read_text(encoding="utf-8")))
        queries = load_queries(category, data_root)

        if args.max_queries:
            queries = queries[: args.max_queries]
            if args.max_gallery:
                targets = []
                for q in queries:
                    if q["target_id"] not in targets:
                        targets.append(q["target_id"])
                rest = [g for g in gallery_ids if g not in set(targets)][: max(0, args.max_gallery - len(targets))]
                gallery_ids = targets + rest
        elif args.max_gallery:
            gallery_ids = gallery_ids[: args.max_gallery]

        missing = [g for g in gallery_ids if not (images_dir / f"{g}.png").is_file()]
        if missing:
            raise FileNotFoundError(f"{category}: 缺 {len(missing)} 张图库图片")
        absent = [q["target_id"] for q in queries if q["target_id"] not in set(gallery_ids)]
        if absent:
            raise ValueError(f"{category}: target 不在图库")

        print(f"\n[{category}] 图库 {len(gallery_ids)} / 查询 {len(queries)}", flush=True)

        # 图库全局特征
        t0 = time.time()
        g_chunks = []
        with torch.inference_mode():
            for images, _ in R.make_image_loader([images_dir / f"{g}.png" for g in gallery_ids],
                                                 transform, args.batch_size, args.workers):
                tokens = model.encode_image_tokens(images.to(device, non_blocking=True))
                g_chunks.append(global_from_tokens(tokens, model).cpu())
        g_global = torch.cat(g_chunks)
        print(f"  图库完成 {time.time() - t0:.0f}s", flush=True)

        # 查询：各变体
        chunks = {k: [] for k in ("composed_official", "composed_swap", "composed_category",
                                  "composed_with", "text_only_official", "text_only_clean",
                                  "image_only", "mixture")}
        order = []
        t0 = time.time()
        with torch.inference_mode():
            for images, idx in R.make_image_loader([images_dir / f"{q['reference_id']}.png" for q in queries],
                                                   transform, args.batch_size, args.workers):
                images = images.to(device, non_blocking=True)
                img_tokens = model.encode_image_tokens(images)
                image_global = global_from_tokens(img_tokens, model)
                chunks["image_only"].append(image_global.cpu())

                batch_q = [queries[i] for i in idx.tolist()]
                text_names = ("composed_official", "composed_swap", "composed_category", "composed_with",
                              "text_only_official", "text_only_clean")
                variant_texts = {name: [] for name in text_names}
                for q in batch_q:
                    v = build_variants(category, q)
                    for name in text_names:
                        variant_texts[name].append(v[name])

                for name in ("composed_official", "composed_swap", "composed_category", "composed_with"):
                    tokens = tokenize(variant_texts[name]).to(device)
                    text_cls = model.encode_text(tokens)
                    pseudo = adapter(text_cls, img_tokens)
                    composed = model.encode_text_img_retrieval(tokens, pseudo, split_ind=split_token, repeat=False)
                    chunks[name].append(F.normalize(composed.float(), dim=-1).cpu())

                for name in ("text_only_official", "text_only_clean"):
                    tokens = tokenize(variant_texts[name]).to(device)
                    feat = model.encode_text(tokens)
                    chunks[name].append(F.normalize(feat.float(), dim=-1).cpu())

                text_official = chunks["text_only_official"][-1].to(device)
                mix = image_global + text_official
                chunks["mixture"].append(F.normalize(mix.float(), dim=-1).cpu())
                order.extend(idx.tolist())

        if order != list(range(len(queries))):
            raise RuntimeError("查询顺序不一致")
        feats = {k: torch.cat(v) for k, v in chunks.items()}
        print(f"  查询完成 {time.time() - t0:.0f}s", flush=True)

        # 每个变体：分数 / ranks / 指标
        for name, q_feat in feats.items():
            scores = q_feat @ g_global.T
            for split in splits:
                idx = split_indices(queries, split)
                ranks = ranks_from_scores(scores[idx], gallery_ids, queries, idx)
                m = metrics_from_ranks(ranks)
                rows.append({"variant": name, "category": category, "split": split,
                             "queries": len(idx), "gallery": len(gallery_ids),
                             **{k: m[k] for k in METRIC_KEYS},
                             "rank_mean": m["rank_mean"], "rank_median": m["rank_median"]})
                if split == "all":
                    np.save(ranks_dir / f"{name}_{category}.npy", ranks)
            print(f"  [{name}] "
                  + " ".join(f"{s}:R@10={[r for r in rows if r['variant']==name and r['category']==category and r['split']==s][0]['R@10']:.2f}"
                             for s in splits), flush=True)

    csv_path = out_dir / "e3_text_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {"checkpoint_epoch": ckpt.get("epoch"), "categories": categories, "splits": splits,
               "variants": sorted({r["variant"] for r in rows}),
               "device": str(device), "smoke_test": bool(args.max_queries or args.max_gallery)}
    (out_dir / "e3_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n结果: {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
