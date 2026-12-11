#!/usr/bin/env python3
"""E4: Top-100 + 多 crop CLIP 重排（训练-free，零样本）。

流程：
1. 官方 composed 查询 + 图库全局特征 → S_orig，取 Top-100。
2. 每张候选图额外编码 3 个垂直 crop：上 / 中 / 下 1/3。
3. S_crop = max(S_orig, max_c cos(q_global, crop_c))。
4. 在 Top-100 内重排：S = (1-γ)·S_orig + γ·S_crop。
5. 报告 Top-100 内的 R@10 / R@50；R@100 是重排天花板。

不训练、不改权重；这是重排序，不是全图库召回改进。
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
from PIL import Image
from torch.utils.data import DataLoader, Dataset

METRIC_KEYS = ("R@1", "R@5", "R@10", "R@50")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo", required=True)
    p.add_argument("--repro", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--categories", default="dress,shirt,toptee")
    p.add_argument("--gammas", default="0,0.1,0.25,0.5,0.75,1.0")
    p.add_argument("--topk", type=int, default=100)
    p.add_argument("--splits", default="probe,heldout,all")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--crop-batch-size", type=int, default=16)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-queries", type=int, default=0)
    p.add_argument("--max-gallery", type=int, default=0)
    p.add_argument("--middle-dim", type=int, default=512)
    p.add_argument("--n-layer", type=int, default=2)
    return p.parse_args()


class CropDataset(Dataset):
    """返回 (3 crops, index)，crops = 上/中/下 1/3。"""

    def __init__(self, paths: list[Path], transform):
        self.paths = paths
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        with Image.open(self.paths[i]) as im:
            im = im.convert("RGB")
            w, h = im.size
            y1 = max(1, h // 3)
            y2 = max(y1 + 1, 2 * h // 3)
            boxes = [(0, 0, w, y1), (0, y1, w, y2), (0, y2, w, h)]
            crops = [self.transform(im.crop(b)) for b in boxes]
        return torch.stack(crops), i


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


def global_from_tokens(tokens: torch.Tensor, model) -> torch.Tensor:
    cls = model.visual.ln_post(tokens[:, 0, :])
    x = cls @ model.visual.proj
    return F.normalize(x.float(), dim=-1)


def recall_at(ranks: np.ndarray, k: int) -> float:
    return float((ranks <= k).mean() * 100) if len(ranks) else float("nan")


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
    gammas = [float(x) for x in args.gammas.split(",") if x.strip()]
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

        # --- 图库全局 + 3 crops ---
        t0 = time.time()
        g_global_chunks = []
        g_crop_chunks = []
        paths = [images_dir / f"{g}.png" for g in gallery_ids]
        with torch.inference_mode():
            for images, _ in R.make_image_loader(paths, transform, args.batch_size, args.workers):
                tokens = model.encode_image_tokens(images.to(device, non_blocking=True))
                g_global_chunks.append(global_from_tokens(tokens, model).cpu())

            crop_loader = DataLoader(CropDataset(paths, transform), batch_size=args.crop_batch_size,
                                     shuffle=False, num_workers=args.workers, pin_memory=True)
            done = 0
            for crops, _ in crop_loader:
                b, k, c, h, w = crops.shape
                flat = crops.view(b * k, c, h, w).to(device, non_blocking=True)
                feats = model.encode_image(flat)
                feats = F.normalize(feats.float(), dim=-1).view(b, k, -1).cpu()
                g_crop_chunks.append(feats)
                done += b
                if done % max(args.crop_batch_size * 10, 1) == 0 or done == len(paths):
                    print(f"  crop 编码 {done}/{len(paths)}", flush=True)
        g_global = torch.cat(g_global_chunks)
        g_crops = torch.cat(g_crop_chunks)
        print(f"  图库完成 {time.time() - t0:.0f}s | global {tuple(g_global.shape)} | crops {tuple(g_crops.shape)}", flush=True)

        # --- 查询 composed ---
        t0 = time.time()
        q_chunks = []
        order = []
        with torch.inference_mode():
            for images, idx in R.make_image_loader([images_dir / f"{q['reference_id']}.png" for q in queries],
                                                   transform, args.batch_size, args.workers):
                batch_texts = [f"a photo of <|replace|> , {queries[i]['cap2']} and {queries[i]['cap1']}"
                               for i in idx.tolist()]
                tokens = tokenize(batch_texts).to(device)
                text_cls = model.encode_text(tokens)
                img_tokens = model.encode_image_tokens(images.to(device, non_blocking=True))
                pseudo = adapter(text_cls, img_tokens)
                composed = model.encode_text_img_retrieval(tokens, pseudo, split_ind=split_token, repeat=False)
                q_chunks.append(F.normalize(composed.float(), dim=-1).cpu())
                order.extend(idx.tolist())
        if order != list(range(len(queries))):
            raise RuntimeError("查询顺序不一致")
        q_global = torch.cat(q_chunks)
        print(f"  查询完成 {time.time() - t0:.0f}s", flush=True)

        # --- 分数 ---
        g_global_d = g_global.to(device)
        g_crops_d = g_crops.to(device)
        q_d = q_global.to(device)
        n = len(gallery_ids)
        with torch.inference_mode():
            S_orig = q_d @ g_global_d.T
            S_crop_all = q_d @ g_crops_d.reshape(n * 3, -1).T
            S_local = S_crop_all.view(len(queries), n, 3).max(dim=-1).values
            S_crop = torch.maximum(S_orig, S_local)

            top_scores, top_idx = S_orig.topk(min(args.topk, n), dim=1)
            S_crop_top = torch.gather(S_crop, 1, top_idx)

        gidx = {g: i for i, g in enumerate(gallery_ids)}
        target_idx = torch.tensor([gidx[q["target_id"]] for q in queries], device=device)

        for gamma in gammas:
            S_top = (1.0 - gamma) * top_scores + gamma * S_crop_top
            order_top = S_top.argsort(dim=-1, descending=True)
            # target 在 topk 内的位置；不在则 rank = topk + 1
            hit = (top_idx == target_idx[:, None])
            has = hit.any(dim=1)
            ranks = torch.full((len(queries),), args.topk + 1, dtype=torch.long)
            for qi in range(len(queries)):
                if not bool(has[qi]):
                    continue
                t = int(target_idx[qi])
                perm = order_top[qi]
                pos = int((top_idx[qi][perm] == t).nonzero()[0])
                ranks[qi] = pos + 1
            ranks = ranks.cpu().numpy()

            for split in splits:
                idx = split_indices(queries, split)
                r = ranks[idx]
                row = {"category": category, "split": split, "gamma": gamma,
                       "queries": len(idx), "gallery": len(gallery_ids), "topk": args.topk}
                for k in (1, 5, 10, 50):
                    row[f"R@{k}"] = round(recall_at(r, k), 4)
                row["ceiling_R@100"] = round(recall_at(r, args.topk), 4)
                row["rank_mean"] = round(float(r.mean()), 2)
                rows.append(row)
                if split == "all":
                    np.save(ranks_dir / f"gamma{gamma:g}_{category}.npy", ranks)
            print(f"  [gamma={gamma:g}] "
                  + " ".join(f"{s}:R@10={[x for x in rows if x['category']==category and x['split']==s and x['gamma']==gamma][0]['R@10']:.2f}"
                             for s in splits), flush=True)

        # 释放
        del g_global, g_crops, q_global, S_orig, S_crop, S_crop_all, S_local, S_crop_top, top_scores, top_idx
        if device.type == "cuda":
            torch.cuda.empty_cache()

    csv_path = out_dir / "e4_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # 用 probe 选 gamma，报告 heldout
    best = {}
    for cat in categories:
        cand = [r for r in rows if r["category"] == cat and r["split"] == "probe"]
        if not cand:
            continue
        winner = max(cand, key=lambda r: (r["R@10"], r["R@50"], -abs(r["gamma"] - 0.25)))
        held = [r for r in rows if r["category"] == cat and r["split"] == "heldout" and r["gamma"] == winner["gamma"]]
        best[cat] = {"gamma": winner["gamma"], "probe": {"R@10": winner["R@10"], "R@50": winner["R@50"]},
                     "heldout": ({"R@10": held[0]["R@10"], "R@50": held[0]["R@50"]} if held else None)}
    summary = {"checkpoint_epoch": ckpt.get("epoch"), "categories": categories, "gammas": gammas,
               "topk": args.topk, "splits": splits, "best_on_probe": best,
               "device": str(device), "smoke_test": bool(args.max_queries or args.max_gallery)}
    (out_dir / "e4_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n最佳 gamma（probe 选，heldout 报告）:")
    print(json.dumps(best, ensure_ascii=False, indent=2))
    print(f"结果: {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
