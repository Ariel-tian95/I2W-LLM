#!/usr/bin/env python3
"""把 I2W-experiment 运行所需的代码打进一个 Kaggle 数据集 zip。

包内结构：
    i2w_code/
      vendor/context-i2w/     # 官方代码
      repro/                  # 已验证的复现脚本
      experiments/phase2_probes.py

不包含：checkpoint、FashionIQ 图片、data/、docs/、results/。

用法：
    python experiments/build_kaggle_code.py
    python experiments/build_kaggle_code.py --out kaggle/phase2_dataset/i2w_experiment_code.zip
"""
from __future__ import annotations

import argparse
import os
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "kaggle" / "phase2_dataset" / "i2w_experiment_code.zip"
SKIP_DIRS = {"__pycache__", ".ipynb_checkpoints", ".git", ".pytest_cache"}
SKIP_SUFFIX = {".pyc", ".pyo"}


def iter_files(base: Path):
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for name in filenames:
            p = Path(dirpath) / name
            if p.suffix in SKIP_SUFFIX:
                continue
            yield p


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()
    out = Path(args.out).expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    sources = {
        ROOT / "vendor" / "context-i2w": "i2w_code/vendor/context-i2w",
        ROOT / "repro": "i2w_code/repro",
    }
    extra = [
        (ROOT / "experiments" / "phase2_probes.py", "i2w_code/experiments/phase2_probes.py"),
        (ROOT / "experiments" / "e1a_local_matching.py", "i2w_code/experiments/e1a_local_matching.py"),
        (ROOT / "experiments" / "e3_text_diagnostic.py", "i2w_code/experiments/e3_text_diagnostic.py"),
        (ROOT / "experiments" / "e4_rerank_crops.py", "i2w_code/experiments/e4_rerank_crops.py"),
        (ROOT / "experiments" / "e5_stack_rerank.py", "i2w_code/experiments/e5_stack_rerank.py"),
        (ROOT / "experiments" / "e6_full_gallery.py", "i2w_code/experiments/e6_full_gallery.py"),
        (ROOT / "data" / "fashion_iq" / "image_manifest.csv.gz",
         "i2w_code/data/fashion_iq/image_manifest.csv.gz"),
    ]

    count = 0
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for src, arcroot in sources.items():
            if not src.is_dir():
                raise FileNotFoundError(src)
            for p in iter_files(src):
                zf.write(p, f"{arcroot}/{p.relative_to(src).as_posix()}")
                count += 1
        for p, arcname in extra:
            if not p.is_file():
                raise FileNotFoundError(p)
            zf.write(p, arcname)
            count += 1

    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB, {count} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
