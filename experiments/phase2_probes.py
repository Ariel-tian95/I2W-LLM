#!/usr/bin/env python3
"""Phase 2 零训练探针：local_gate 缩放 + IVS 旋转插值。

不训练、不改权重，只改推理期的两个量：

1. gate 缩放 `s`
   原始融合：x = x_global + x_local * tanh(g0)
   要让局部贡献相对原始放大 s 倍，令 g_s = atanh(s * tanh(g0))。
   s=1 应与基线完全一致。

2. IVS 旋转强度 `alpha`
   x' = (1 - alpha) * x + alpha * W_R(x)
   alpha=1 是原始模型；alpha=0 是不做旋转。

图库只编码一次；每个配置只重算查询特征。
每个类别按查询下标奇偶分成 probe / heldout，另给 all。

用法（本地小样本）：
    python experiments/phase2_probes.py \
        --repo vendor/context-i2w --repro repro \
        --data-root /path/to/fashion-iq \
        --checkpoint checkpoints/context_i2w/epoch_30.pt \
        --out /tmp/phase2 --categories dress --device cpu --workers 0 \
        --scales 1,4 --alphas 0,1 --splits all

Kaggle 全量：
    python experiments/phase2_probes.py \
        --repo /kaggle/working/cir/repo --repro /kaggle/working/cir/repro \
        --data-root /kaggle/working/fashion-iq/fashion-iq \
        --checkpoint /kaggle/input/context-i2w-ckpt/epoch_30.pt \
        --out /kaggle/working/phase2_out --device cuda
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
import torch.nn as nn

METRIC_KEYS = ("R@1", "R@5", "R@10", "R@50", "R@100")


class InterpolatedWR(nn.Module):
    """把 W_R 的旋转强度插值：x' = (1-alpha) * x + alpha * W_R(x)。"""

    def __init__(self, inner: nn.Module, alpha: float):
        super().__init__()
        self.inner = inner
        self.alpha = float(alpha)

    def forward(self, x):
        return (1.0 - self.alpha) * x + self.alpha * self.inner(x)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", required=True, help="官方代码根目录（含 model/ 与 third_party/）")
    p.add_argument("--repro", required=True, help="repro 目录（含 reproduce.py）")
    p.add_argument("--data-root", required=True, help="fashion-iq 目录或其父目录")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--categories", default="dress,shirt,toptee")
    p.add_argument("--probe", choices=("gate", "ivs", "both"), default="both")
    p.add_argument("--scales", default="1,2,4,8,16", help="gate 相对原始贡献的缩放倍数")
    p.add_argument("--alphas", default="0,0.25,0.5,1", help="IVS 旋转插值系数")
    p.add_argument("--splits", default="probe,heldout,all", help="probe=偶数下标, heldout=奇数下标")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-queries", type=int, default=0)
    p.add_argument("--max-gallery", type=int, default=0)
    p.add_argument("--middle-dim", type=int, default=512)
    p.add_argument("--n-layer", type=int, default=2)
    p.add_argument("--save-features", action="store_true")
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


def target_ranks(ref_feats: torch.Tensor, gallery_feats: torch.Tensor,
                 gallery_ids: list[str], queries: list[dict], indices: list[int]) -> list[int]:
    with torch.no_grad():
        distances = 1 - ref_feats @ gallery_feats.T
        order = distances.argsort(dim=-1)
        n_q, n_g = order.shape
        rank_of = torch.empty_like(order)
        rank_of.scatter_(1, order, torch.arange(1, n_g + 1).repeat(n_q, 1))
        gidx = {g: i for i, g in enumerate(gallery_ids)}
        return [int(rank_of[i, gidx[queries[j]["target_id"]]]) for i, j in enumerate(indices)]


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

    scales = [float(x) for x in args.scales.split(",") if x.strip()]
    alphas = [float(x) for x in args.alphas.split(",") if x.strip()]
    splits = [x.strip() for x in args.splits.split(",") if x.strip()]
    categories = [x.strip() for x in args.categories.split(",") if x.strip()]

    orig_gate = float(adapter.local_gate.detach())
    orig_tanh = math.tanh(orig_gate)
    orig_wr = adapter.W_R

    rows: list[dict] = []
    features_dir = out_dir / "features"
    if args.save_features:
        features_dir.mkdir(parents=True, exist_ok=True)

    def apply_gate(scale: float) -> tuple[float, float]:
        tanh_target = min(scale * orig_tanh, 1.0 - 1e-6)
        gate_value = math.atanh(tanh_target)
        with torch.no_grad():
            adapter.local_gate.fill_(gate_value)
        return gate_value, tanh_target

    def restore_gate() -> None:
        with torch.no_grad():
            adapter.local_gate.fill_(orig_gate)

    def run_one(probe: str, category: str, label: str, value: float, detail: dict,
                gallery_ids: list[str], gallery_feats: torch.Tensor,
                queries: list[dict], images_dir: Path) -> None:
        started = time.time()
        query_feats, split_token = R.encode_queries(
            model, adapter, queries, images_dir, transform, device, args.batch_size, args.workers
        )
        elapsed = time.time() - started
        gallery_paths = [str(images_dir / f"{g}.png") for g in gallery_ids]
        for split in splits:
            idx = split_indices(queries, split)
            if not idx:
                continue
            ref = query_feats[idx]
            answers = [str(images_dir / f"{queries[i]['target_id']}.png") for i in idx]
            metrics = metric_fn(
                image_features=gallery_feats,
                ref_features=ref,
                target_names=gallery_paths,
                answer_names=answers,
                exp_type="composed",
            )
            ranks = target_ranks(ref, gallery_feats, gallery_ids, queries, idx)
            row = {
                "probe": probe,
                "category": category,
                "split": split,
                "label": label,
                "value": value,
                "detail": json.dumps(detail, ensure_ascii=False),
                "queries": len(idx),
                "gallery": len(gallery_ids),
                "seconds": round(elapsed, 1),
                "rank_mean": round(float(np.mean(ranks)), 2),
                "rank_median": int(np.median(ranks)),
            }
            for k in METRIC_KEYS:
                row[k] = round(float(metrics[k]), 4)
            rows.append(row)
            print(
                f"  [{probe}] {category}/{split} {label}: "
                + " ".join(f"{k}={row[k]:.2f}" for k in ("R@1", "R@10", "R@50"))
                + f" | {len(idx)} q / {len(gallery_ids)} g | {elapsed:.0f}s",
                flush=True,
            )
            if args.save_features and split == "all":
                np.save(features_dir / f"{probe}_{category}_{label}_query.npy", ref.numpy())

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
        t0 = time.time()
        gallery_feats = R.encode_gallery(
            model, [images_dir / f"{g}.png" for g in gallery_ids], transform, device, args.batch_size, args.workers
        )
        print(f"  图库编码完成 {time.time() - t0:.0f}s", flush=True)

        if args.probe in ("gate", "both"):
            print(f"  --- gate 扫描 (g0={orig_gate:.6f}, tanh={orig_tanh:.6f}) ---", flush=True)
            try:
                for s in scales:
                    g, t = apply_gate(s)
                    run_one("gate", category, f"s={s:g}", s, {"gate": g, "tanh": t},
                            gallery_ids, gallery_feats, queries, images_dir)
            finally:
                restore_gate()

        if args.probe in ("ivs", "both"):
            print("  --- IVS alpha 扫描 ---", flush=True)
            try:
                for alpha in alphas:
                    adapter.W_R = InterpolatedWR(orig_wr, alpha)
                    run_one("ivs", category, f"alpha={alpha:g}", alpha, {"alpha": alpha},
                            gallery_ids, gallery_feats, queries, images_dir)
            finally:
                adapter.W_R = orig_wr

    csv_path = out_dir / "probe_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "checkpoint": str(Path(args.checkpoint).expanduser().resolve()),
        "checkpoint_epoch": ckpt.get("epoch"),
        "data_root": str(data_root),
        "categories": categories,
        "scales": scales,
        "alphas": alphas,
        "splits": splits,
        "orig_gate": orig_gate,
        "orig_tanh": orig_tanh,
        "metric_function": metric_source,
        "device": str(device),
        "batch_size": args.batch_size,
        "rows": len(rows),
        "smoke_test": bool(args.max_queries or args.max_gallery),
    }
    (out_dir / "probe_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n结果: {csv_path} ({len(rows)} 行)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
