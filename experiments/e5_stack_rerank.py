#!/usr/bin/env python3
"""E5: E1a 局部匹配 + E4 crop 重排 + 属性提示词（训练-free，零样本）。

流程：
1. 图库：全局特征 + 3 条带局部特征（E1a）+ 上/中/下 3 个 crop 特征（E4）。
2. 查询：官方 composed（q_global）+ 3 条带 q_local + 3 条属性提示词。
3. 第一阶段：E1a 分数 S_E1a = (1-λ)S_g + λS_local，取 Top-100。
4. 重排：
   S_crop = max(S_g, max_c cos(q_global, crop_c))
   S_attr = max_p max_c cos(prompt_p, crop_c)
   S = (1-γ-δ)·S_E1a + γ·S_crop + δ·S_attr
5. γ/δ 在 probe 上选，heldout 报告；这是 Top-100 重排序。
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
    p.add_argument("--gammas", default="0,0.1,0.25,0.5")
    p.add_argument("--deltas", default="0,0.05,0.1")
    p.add_argument("--e1a-lambda", type=float, default=0.25)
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


def pool_stripes(tokens: torch.Tensor) -> torch.Tensor:
    """tokens (B,257,1024) -> 3 条水平带 (B,3,1024)。"""
    patch = tokens[:, 1:, :]
    b = patch.shape[0]
    x = patch.transpose(1, 2).reshape(b, 1024, 16, 16)
    x = F.adaptive_avg_pool2d(x, (3, 1))
    return x.flatten(2).transpose(1, 2)


def project_local(pooled: torch.Tensor, adapter) -> torch.Tensor:
    x = adapter.ln_post_local(pooled)
    x = x @ adapter.proj_local
    return F.normalize(x.float(), dim=-1)


def recall_at(ranks: np.ndarray, k: int) -> float:
    return float((ranks <= k).mean() * 100) if len(ranks) else float("nan")


def ranks_from_scores(scores: torch.Tensor, gallery_ids: list[str],
                      queries: list[dict], indices: list[int]) -> np.ndarray:
    scores = scores.detach().cpu()
    with torch.no_grad():
        order = scores.argsort(dim=-1, descending=True)
        n_q, n_g = order.shape
        rank_of = torch.empty_like(order)
        rank_of.scatter_(1, order, torch.arange(1, n_g + 1).repeat(n_q, 1))
        gidx = {g: i for i, g in enumerate(gallery_ids)}
        return np.asarray([int(rank_of[i, gidx[queries[j]["target_id"]]]) for i, j in enumerate(indices)])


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
    deltas = [float(x) for x in args.deltas.split(",") if x.strip()]
    splits = [x.strip() for x in args.splits.split(",") if x.strip()]
    rows = []

    for category in categories:
        images_dir = data_root / "images"
        split_file = data_root / "image_splits" / f"split.{category}.val.json"
        gallery_ids = R.load_ids(json.loads(split_file.read_text(encoding="utf-8")))
        queries = load_queries(category, data_root)
        word = {"toptee": "top"}.get(category, category)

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
        paths = [images_dir / f"{g}.png" for g in gallery_ids]

        # --- 图库：全局 + 3 条带 + 3 crops ---
        t0 = time.time()
        g_global_chunks, g_local_chunks, g_crop_chunks = [], [], []
        with torch.inference_mode():
            for images, _ in R.make_image_loader(paths, transform, args.batch_size, args.workers):
                tokens = model.encode_image_tokens(images.to(device, non_blocking=True))
                g_global_chunks.append(global_from_tokens(tokens, model).cpu())
                g_local_chunks.append(project_local(pool_stripes(tokens), adapter).cpu())

            crop_loader = DataLoader(CropDataset(paths, transform), batch_size=args.crop_batch_size,
                                     shuffle=False, num_workers=args.workers, pin_memory=True)
            done = 0
            for crops, _ in crop_loader:
                b, k, c, h, w = crops.shape
                flat = crops.view(b * k, c, h, w).to(device, non_blocking=True)
                feats = model.encode_image(flat)
                g_crop_chunks.append(F.normalize(feats.float(), dim=-1).view(b, k, -1).cpu())
                done += b
                if done % max(args.crop_batch_size * 10, 1) == 0 or done == len(paths):
                    print(f"  crop 编码 {done}/{len(paths)}", flush=True)
        g_global = torch.cat(g_global_chunks)
        g_local = torch.cat(g_local_chunks)
        g_crops = torch.cat(g_crop_chunks)
        print(f"  图库完成 {time.time() - t0:.0f}s | global {tuple(g_global.shape)} "
              f"local {tuple(g_local.shape)} crops {tuple(g_crops.shape)}", flush=True)

        # --- 查询：composed + 3 条带 + 3 prompts ---
        t0 = time.time()
        q_global_chunks, q_local_chunks, prompt_chunks = [], [], []
        order = []
        with torch.inference_mode():
            for images, idx in R.make_image_loader([images_dir / f"{q['reference_id']}.png" for q in queries],
                                                   transform, args.batch_size, args.workers):
                images = images.to(device, non_blocking=True)
                batch_q = [queries[i] for i in idx.tolist()]
                texts = [f"a photo of <|replace|> , {q['cap2']} and {q['cap1']}" for q in batch_q]
                tokens = tokenize(texts).to(device)
                text_cls = model.encode_text(tokens)
                img_tokens = model.encode_image_tokens(images)
                pseudo = adapter(text_cls, img_tokens)
                composed = model.encode_text_img_retrieval(tokens, pseudo, split_ind=split_token, repeat=False)
                q_global_chunks.append(F.normalize(composed.float(), dim=-1).cpu())
                q_local_chunks.append(project_local(pool_stripes(img_tokens), adapter).cpu())

                prompts = []
                for q in batch_q:
                    prompts.extend([
                        f"a photo of a {word}, {q['cap1']} and {q['cap2']}",
                        f"a photo of a {word}, {q['cap1']}",
                        f"a photo of a {word}, {q['cap2']}",
                    ])
                pfeat = model.encode_text(tokenize(prompts).to(device))
                pfeat = F.normalize(pfeat.float(), dim=-1).view(len(batch_q), 3, -1).cpu()
                prompt_chunks.append(pfeat)
                order.extend(idx.tolist())

        if order != list(range(len(queries))):
            raise RuntimeError("查询顺序不一致")
        q_global = torch.cat(q_global_chunks)
        q_local = torch.cat(q_local_chunks)
        q_prompts = torch.cat(prompt_chunks)
        print(f"  查询完成 {time.time() - t0:.0f}s", flush=True)

        # --- 分数 ---
        n = len(gallery_ids)
        g_global_d = g_global.to(device)
        g_local_d = g_local.to(device)
        g_crops_d = g_crops.to(device)
        q_global_d = q_global.to(device)
        q_local_d = q_local.to(device)
        q_prompt_d = q_prompts.to(device)

        with torch.inference_mode():
            S_g = q_global_d @ g_global_d.T

            # E1a local: max over query stripes and candidate stripes
            S_local = torch.empty((len(queries), n), dtype=torch.float32)
            qb = 64
            for i in range(0, len(queries), qb):
                sim = torch.einsum("qkd,nld->qknl", q_local_d[i:i + qb], g_local_d)
                S_local[i:i + qb] = sim.max(dim=-1).values.max(dim=1).values.cpu()
            S_e1a = (1.0 - args.e1a_lambda) * S_g + args.e1a_lambda * S_local.to(device)

            # E4 crop
            S_crop_all = q_global_d @ g_crops_d.reshape(n * 3, -1).T
            S_crop_local = S_crop_all.view(len(queries), n, 3).max(dim=-1).values
            S_crop = torch.maximum(S_g, S_crop_local)

            # attribute prompts vs crops
            p = q_prompt_d.shape[1]
            S_attr_all = q_prompt_d.reshape(len(queries) * p, -1) @ g_crops_d.reshape(n * 3, -1).T
            S_attr = S_attr_all.view(len(queries), p, n, 3).max(dim=1).values.max(dim=-1).values

            # 第一阶段 Top-100 by E1a
            top_scores, top_idx = S_e1a.topk(min(args.topk, n), dim=1)
            S_crop_top = torch.gather(S_crop, 1, top_idx)
            S_attr_top = torch.gather(S_attr, 1, top_idx)

        gidx = {g: i for i, g in enumerate(gallery_ids)}
        target_idx = torch.tensor([gidx[q["target_id"]] for q in queries], device=device)

        # E1a full-gallery baseline
        for split in splits:
            idx = split_indices(queries, split)
            ranks = ranks_from_scores(S_e1a[idx], gallery_ids, queries, idx)
            row = {"mode": "e1a_full", "category": category, "split": split,
                   "gamma": 0.0, "delta": 0.0, "queries": len(idx), "gallery": n}
            for k in (1, 5, 10, 50):
                row[f"R@{k}"] = round(recall_at(ranks, k), 4)
            row["ceiling_R@100"] = round(recall_at(ranks, 100), 4)
            row["rank_mean"] = round(float(ranks.mean()), 2)
            rows.append(row)
            if split == "all":
                np.save(ranks_dir / f"e1a_full_{category}.npy", ranks)

        for gamma in gammas:
            for delta in deltas:
                if gamma + delta > 1.0 + 1e-9:
                    continue
                S_top = (1.0 - gamma - delta) * top_scores + gamma * S_crop_top + delta * S_attr_top
                order_top = S_top.argsort(dim=-1, descending=True)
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
                    row = {"mode": "rerank", "category": category, "split": split,
                           "gamma": gamma, "delta": delta, "queries": len(idx), "gallery": n}
                    for k in (1, 5, 10, 50):
                        row[f"R@{k}"] = round(recall_at(r, k), 4)
                    row["ceiling_R@100"] = round(recall_at(r, args.topk), 4)
                    row["rank_mean"] = round(float(r.mean()), 2)
                    rows.append(row)
                    if split == "all":
                        np.save(ranks_dir / f"gamma{gamma:g}_delta{delta:g}_{category}.npy", ranks)
        print(f"  分数与重排完成", flush=True)

        del g_global, g_local, g_crops, q_global, q_local, q_prompts
        if device.type == "cuda":
            torch.cuda.empty_cache()

    csv_path = out_dir / "e5_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # 在 probe 上按 R@10 选全局 gamma/delta，报告 heldout
    best = {}
    rerank = [r for r in rows if r["mode"] == "rerank" and r["split"] == "probe"]
    configs = sorted({(r["gamma"], r["delta"]) for r in rerank})
    for gamma, delta in configs:
        probe = [r for r in rerank if r["gamma"] == gamma and r["delta"] == delta]
        held = [r for r in rows if r["mode"] == "rerank" and r["split"] == "heldout"
                and r["gamma"] == gamma and r["delta"] == delta]
        if len(probe) == len(categories) and len(held) == len(categories):
            best[f"g{gamma:g}_d{delta:g}"] = {
                "probe_avg_R@10": round(sum(r["R@10"] for r in probe) / len(probe), 4),
                "heldout_avg_R@10": round(sum(r["R@10"] for r in held) / len(held), 4),
                "probe_avg_R@50": round(sum(r["R@50"] for r in probe) / len(probe), 4),
                "heldout_avg_R@50": round(sum(r["R@50"] for r in held) / len(held), 4),
            }
    best_key = max(best, key=lambda k: (best[k]["probe_avg_R@10"], best[k]["heldout_avg_R@10"])) if best else None
    summary = {"checkpoint_epoch": ckpt.get("epoch"), "categories": categories,
               "gammas": gammas, "deltas": deltas, "e1a_lambda": args.e1a_lambda,
               "topk": args.topk, "splits": splits, "configs": best,
               "best_on_probe": best_key, "device": str(device),
               "smoke_test": bool(args.max_queries or args.max_gallery)}
    (out_dir / "e5_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(best, ensure_ascii=False, indent=2))
    print(f"结果: {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
