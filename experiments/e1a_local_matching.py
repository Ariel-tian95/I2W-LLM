#!/usr/bin/env python3
"""E1a: training-free spatial local tokens + local-to-local matching.

思路（Phase 2 修订）：
- 查询：官方 composed 特征作为 q_global；参考图 patch 做 2x2 / 3 条带 / 4x4 池化，
  经 ln_post_local + proj_local 得到 q_local (K,768)。
- 候选：同一套空间池化，缓存/计算 c_local (N,K,768)。
- 分数：S = (1-lambda) * cos(q_global, c_global)
              + lambda * aggregate_j cos(q_local_j, c_local)
  其中内部 max 是“查询局部槽位匹配候选图最像的局部区域”。
- 全图库检索，不做 Top-K 重排。

不训练、不改官方权重。

用法（本地小样本）：
    python experiments/e1a_local_matching.py \
        --repo vendor/context-i2w --repro repro \
        --data-root /path/to/fashion-iq \
        --checkpoint checkpoints/context_i2w/epoch_30.pt \
        --out /tmp/e1a --categories dress --device cpu --workers 0 \
        --grids 2x2,3stripes --lambdas 0,0.5,1 --splits all

Kaggle 全量：
    python experiments/e1a_local_matching.py \
        --repo /kaggle/working/cir/repo --repro /kaggle/working/cir/repro \
        --data-root /kaggle/working/fashion-iq/fashion-iq \
        --checkpoint /kaggle/input/context-i2w-ckpt/epoch_30.pt \
        --out /kaggle/working/e1a_out --device cuda
"""
from __future__ import annotations

import argparse
import csv
import json
import math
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
    p.add_argument("--grids", default="2x2,3stripes,4x4")
    p.add_argument("--lambdas", default="0,0.1,0.25,0.5,0.75,1.0")
    p.add_argument("--aggs", default="max,mean", help="max=对查询区域取max; mean=对查询区域取mean")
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


def pool_tokens(tokens: torch.Tensor, mode: str) -> torch.Tensor:
    """tokens: (B,257,1024) -> (B,K,1024) 空间池化。"""
    patch = tokens[:, 1:, :]  # (B,256,1024)
    b = patch.shape[0]
    x = patch.transpose(1, 2).reshape(b, 1024, 16, 16)
    if mode == "2x2":
        x = F.adaptive_avg_pool2d(x, (2, 2))
    elif mode == "3stripes":
        x = F.adaptive_avg_pool2d(x, (3, 1))
    elif mode == "4x4":
        x = F.adaptive_avg_pool2d(x, (4, 4))
    else:
        raise ValueError(f"未知 pooling: {mode}")
    x = x.flatten(2).transpose(1, 2)  # (B,K,1024)
    return x


def project_local(pooled: torch.Tensor, adapter) -> torch.Tensor:
    """(B,K,1024) -> (B,K,768), 复用官方 ln_post_local + proj_local，并 L2 归一化。"""
    x = adapter.ln_post_local(pooled)
    x = x @ adapter.proj_local
    return F.normalize(x.float(), dim=-1)


def global_from_tokens(tokens: torch.Tensor, model) -> torch.Tensor:
    """用 patch tokens 的 CLS 算全局特征，避免重复 ViT 前向。"""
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


def recall(ranks: np.ndarray, k: int) -> float:
    return float((ranks <= k).mean() * 100) if len(ranks) else float("nan")


def metrics_from_ranks(ranks: np.ndarray) -> dict:
    out = {f"R@{k}": round(recall(ranks, k), 4) for k in (1, 5, 10, 50, 100)}
    out["rank_mean"] = round(float(ranks.mean()), 2) if len(ranks) else float("nan")
    out["rank_median"] = int(np.median(ranks)) if len(ranks) else -1
    return out


def main() -> int:
    args = parse_args()
    repo = Path(args.repo).expanduser().resolve()
    repro_dir = Path(args.repro).expanduser().resolve()
    data_root = normalize_data_root(Path(args.data_root))
    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(repro_dir))
    import reproduce as R  # noqa: E402

    R.setup_paths(repo)
    from model.clip import _transform  # noqa: E402
    from third_party.open_clip.clip import tokenize  # noqa: E402

    if args.device == "cuda" and not torch.cuda.is_available():
        print("[WARN] 没有 CUDA，退回 CPU（会非常慢）")
        args.device = "cpu"
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    print(f"从检查点构造模型: {args.checkpoint}")
    model, adapter, ckpt = R.build_from_checkpoint(
        Path(args.checkpoint).expanduser().resolve(), device, args.middle_dim, args.n_layer
    )
    transform = _transform(model.visual.input_resolution, is_train=False)
    metric_fn, metric_source = R.get_metric_fn(repo)
    print(f"指标函数: {metric_source}")

    grids = [x.strip() for x in args.grids.split(",") if x.strip()]
    lambdas = [float(x) for x in args.lambdas.split(",") if x.strip()]
    aggs = [x.strip() for x in args.aggs.split(",") if x.strip()]
    splits = [x.strip() for x in args.splits.split(",") if x.strip()]
    categories = [x.strip() for x in args.categories.split(",") if x.strip()]

    rows: list[dict] = []
    best_rows: list[dict] = []
    split_token = int(tokenize(["<|replace|>"])[0, 1].item())

    for category in categories:
        images_dir = data_root / "images"
        split_file = data_root / "image_splits" / f"split.{category}.val.json"
        gallery_ids = R.load_ids(json.loads(split_file.read_text(encoding="utf-8")))
        queries = R.read_captions(category, data_root)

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
            raise FileNotFoundError(f"{category}: 缺 {len(missing)} 张图库图片，例如 {missing[:3]}")
        absent = [q["target_id"] for q in queries if q["target_id"] not in set(gallery_ids)]
        if absent:
            raise ValueError(f"{category}: target 不在图库，例如 {absent[:3]}")

        print(f"\n[{category}] 图库 {len(gallery_ids)} / 查询 {len(queries)}", flush=True)

        # ---------- 图库：全局 + 各 grid 局部 ----------
        t0 = time.time()
        g_global_chunks = []
        g_local_chunks = {g: [] for g in grids}
        loader = R.make_image_loader([images_dir / f"{g}.png" for g in gallery_ids],
                                     transform, args.batch_size, args.workers)
        done = 0
        with torch.inference_mode():
            for images, _ in loader:
                images = images.to(device, non_blocking=True)
                tokens = model.encode_image_tokens(images)
                g_global_chunks.append(global_from_tokens(tokens, model).cpu())
                for g in grids:
                    pooled = pool_tokens(tokens, g)
                    g_local_chunks[g].append(project_local(pooled, adapter).cpu())
                done += images.shape[0]
                if done % max(args.batch_size * 10, 1) == 0 or done == len(gallery_ids):
                    print(f"  图库编码 {done}/{len(gallery_ids)}", flush=True)
        g_global = torch.cat(g_global_chunks)
        g_local = {g: torch.cat(v) for g, v in g_local_chunks.items()}
        print(f"  图库完成 {time.time() - t0:.0f}s | global {tuple(g_global.shape)} | "
              + " ".join(f"{g}:{tuple(g_local[g].shape)}" for g in grids), flush=True)

        # ---------- 查询：官方 composed + 各 grid 局部 ----------
        t0 = time.time()
        q_global_chunks = []
        q_local_chunks = {g: [] for g in grids}
        order = []
        qloader = R.make_image_loader([images_dir / f"{q['reference_id']}.png" for q in queries],
                                      transform, args.batch_size, args.workers)
        with torch.inference_mode():
            for images, idx in qloader:
                batch_texts = [queries[i]["text"] for i in idx.tolist()]
                tokens = tokenize(batch_texts).to(device)
                text_cls = model.encode_text(tokens)
                img_tokens = model.encode_image_tokens(images.to(device, non_blocking=True))
                pseudo = adapter(text_cls, img_tokens)
                composed = model.encode_text_img_retrieval(tokens, pseudo, split_ind=split_token, repeat=False)
                q_global_chunks.append(F.normalize(composed.float(), dim=-1).cpu())
                for g in grids:
                    q_local_chunks[g].append(project_local(pool_tokens(img_tokens, g), adapter).cpu())
                order.extend(idx.tolist())
        if order != list(range(len(queries))):
            raise RuntimeError("查询顺序不一致")
        q_global = torch.cat(q_global_chunks)
        q_local = {g: torch.cat(v) for g, v in q_local_chunks.items()}
        print(f"  查询完成 {time.time() - t0:.0f}s | global {tuple(q_global.shape)}", flush=True)

        # ---------- 基线：lambda=0 ----------
        S_g = q_global @ g_global.T
        baseline_ranks = {}
        for split in splits:
            idx = split_indices(queries, split)
            r = ranks_from_scores(S_g[idx], gallery_ids, queries, idx)
            baseline_ranks[split] = r
            m = metrics_from_ranks(r)
            print(f"  [baseline] {category}/{split}: "
                  + " ".join(f"{k}={m[k]:.2f}" for k in ("R@1", "R@10", "R@50")), flush=True)
            rows.append({"category": category, "split": split, "grid": "none", "agg": "none",
                         "lambda": 0.0, "queries": len(idx), "gallery": len(gallery_ids),
                         **{k: m[k] for k in METRIC_KEYS}, "rank_mean": m["rank_mean"],
                         "rank_median": m["rank_median"], "seconds": 0.0})

        # ---------- 各 grid / agg 的局部分数 ----------
        for grid in grids:
            c_local = g_local[grid]
            for agg in aggs:
                t0 = time.time()
                S_l = torch.empty((len(queries), len(gallery_ids)), dtype=torch.float32)
                qbatch = 32 if grid == "4x4" else 64
                with torch.inference_mode():
                    for i in range(0, len(queries), qbatch):
                        qb = q_local[grid][i:i + qbatch].to(device)
                        cb = c_local.to(device)
                        sim = torch.einsum("qkd,nld->qknl", qb, cb)  # (q,K,N,K)
                        sim = sim.max(dim=-1).values                 # (q,K,N)
                        if agg == "max":
                            s = sim.max(dim=1).values
                        elif agg == "mean":
                            s = sim.mean(dim=1)
                        else:
                            raise ValueError(agg)
                        S_l[i:i + qbatch] = s.cpu()
                print(f"  [local] {grid}/{agg} 完成 {time.time() - t0:.0f}s", flush=True)

                for lam in lambdas:
                    S = (1.0 - lam) * S_g + lam * S_l
                    for split in splits:
                        idx = split_indices(queries, split)
                        r = ranks_from_scores(S[idx], gallery_ids, queries, idx)
                        m = metrics_from_ranks(r)
                        rows.append({"category": category, "split": split, "grid": grid, "agg": agg,
                                     "lambda": lam, "queries": len(idx), "gallery": len(gallery_ids),
                                     **{k: m[k] for k in METRIC_KEYS}, "rank_mean": m["rank_mean"],
                                     "rank_median": m["rank_median"], "seconds": round(time.time() - t0, 1)})
                        if split == "probe":
                            best_rows.append({"category": category, "grid": grid, "agg": agg, "lambda": lam,
                                              "R@10": m["R@10"], "R@50": m["R@50"], "rank_mean": m["rank_mean"]})

        # 清理显存
        del g_global, g_local, q_global, q_local, S_g
        if device.type == "cuda":
            torch.cuda.empty_cache()

    csv_path = out_dir / "e1a_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # 在 probe 上按 R@10 选最佳，报告 heldout
    best = {}
    for cat in categories:
        cand = [r for r in best_rows if r["category"] == cat]
        if not cand:
            continue
        winner = max(cand, key=lambda r: (r["R@10"], r["R@50"], -abs(r["lambda"])))
        held = [r for r in rows if r["category"] == cat and r["split"] == "heldout"
                and r["grid"] == winner["grid"] and r["agg"] == winner["agg"] and r["lambda"] == winner["lambda"]]
        best[cat] = {"selected_on": "probe (even)", "grid": winner["grid"], "agg": winner["agg"],
                     "lambda": winner["lambda"],
                     "probe": {"R@10": winner["R@10"], "R@50": winner["R@50"], "rank_mean": winner["rank_mean"]},
                     "heldout": ({"R@10": held[0]["R@10"], "R@50": held[0]["R@50"], "rank_mean": held[0]["rank_mean"]}
                                 if held else None)}
    summary = {"checkpoint_epoch": ckpt.get("epoch"), "categories": categories, "grids": grids,
               "lambdas": lambdas, "aggs": aggs, "splits": splits, "best_on_probe": best,
               "device": str(device), "smoke_test": bool(args.max_queries or args.max_gallery)}
    (out_dir / "e1a_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n最佳配置（probe 选，heldout 报告）:")
    print(json.dumps(best, ensure_ascii=False, indent=2))
    print(f"结果: {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
