#!/usr/bin/env python3
"""Kaggle CPU 冒烟：验证 Phase 2 数据构建 + 基线 + 探针链路。

只跑 shirt 的 32 查询 / 256 图库，数字不能写报告。
GPU kernel 在排队时用这个先确认代码包、manifest、数据构建和探针脚本没问题。
"""
from __future__ import annotations

import glob
import gzip
import importlib
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

WORK = Path("/kaggle/working")
CODE = WORK / "cir"
OUT = WORK / "phase2_smoke_out"
PROBE_WORK = WORK / "probe"
DATA_OUT = WORK / "fashion-iq"


def log(*args):
    print(*args, flush=True)


def run(cmd):
    log("\n$ " + " ".join(str(x) for x in cmd))
    return subprocess.run([str(x) for x in cmd], check=True)


def ensure_deps():
    need = ["einops", "einops_exts", "ftfy", "regex", "braceexpand", "tqdm"]
    missing = []
    for name in need:
        try:
            importlib.import_module(name)
        except ImportError:
            missing.append(name)
    if missing:
        log("安装", missing)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-input", *missing], check=True)


def ensure_gz(path: Path):
    if path.exists():
        return
    plain = path.with_suffix("")
    if plain.is_file():
        with plain.open("rb") as fi, gzip.open(path, "wb") as fo:
            shutil.copyfileobj(fi, fo)


def unzip_fallback():
    for z in glob.glob("/kaggle/input/**/*.zip", recursive=True):
        dest = WORK / "_unzipped" / Path(z).stem
        if dest.exists():
            continue
        dest.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(z) as zf:
            zf.extractall(dest)


def find_code_root():
    for pat in ("/kaggle/input/**/vendor/context-i2w/model/model.py",
                "/kaggle/working/_unzipped/**/vendor/context-i2w/model/model.py"):
        for p in glob.glob(pat, recursive=True):
            repo = Path(p).parent.parent
            root = repo.parent.parent
            if (root / "repro/reproduce.py").is_file() and (root / "experiments/phase2_probes.py").is_file():
                return root
    return None


def find_manifest(root: Path):
    gz = sorted(glob.glob(str(root / "**" / "image_manifest.csv.gz"), recursive=True))
    if gz:
        return Path(gz[0])
    plain = sorted(glob.glob(str(root / "**" / "image_manifest.csv"), recursive=True))
    if plain:
        target = Path(str(plain[0]) + ".gz")
        ensure_gz(target)
        return target
    return None


def find_checkpoint():
    cands = sorted(glob.glob("/kaggle/input/**/*.pt", recursive=True), key=os.path.getsize, reverse=True)
    return Path(cands[0]) if cands else None


def find_data_root():
    for pat in ("/kaggle/input/**/json/cap.dress.val.json", "/kaggle/working/**/json/cap.dress.val.json"):
        for p in glob.glob(pat, recursive=True):
            root = Path(p).parent.parent
            if (root / "images").is_dir() and (root / "image_splits").is_dir():
                return root
    return None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    import torch
    log("torch:", torch.__version__, "| cuda:", torch.cuda.is_available())
    ensure_deps()
    unzip_fallback()
    root = find_code_root()
    if root is None:
        raise SystemExit("找不到代码根目录")
    log("代码根目录:", root)

    if CODE.exists():
        shutil.rmtree(CODE)
    CODE.mkdir(parents=True)
    shutil.copytree(root / "vendor/context-i2w", CODE / "repo")
    shutil.copytree(root / "repro", CODE / "repro")
    shutil.copytree(root / "experiments", CODE / "experiments")
    if (root / "data").is_dir():
        shutil.copytree(root / "data", CODE / "data")
    ensure_gz(CODE / "repo/third_party/open_clip/bpe_simple_vocab_16e6.txt.gz")
    manifest = find_manifest(CODE)
    if manifest is None:
        raise SystemExit("找不到 image_manifest.csv.gz")
    log("manifest:", manifest)

    ckpt = find_checkpoint()
    if ckpt is None:
        raise SystemExit("找不到 .pt")

    data_root = find_data_root()
    if data_root is None:
        if not (PROBE_WORK / "probe_report.json").is_file():
            run([sys.executable, "-u", CODE / "repro/probe_data_sources.py",
                 "--work-dir", PROBE_WORK, "--manifest", manifest])
        run([sys.executable, "-u", CODE / "repro/prepare_data.py",
             "--work-dir", PROBE_WORK, "--manifest", manifest, "--out", DATA_OUT])
        data_root = find_data_root()
    log("DATA_ROOT:", data_root)

    run([sys.executable, "-u", CODE / "repro/preflight.py",
         "--data-root", data_root, "--checkpoint", ckpt,
         "--out", OUT / "preflight.json"])

    run([sys.executable, "-u", CODE / "repro/reproduce.py",
         "--repo", CODE / "repo", "--data-root", data_root, "--checkpoint", ckpt,
         "--categories", "shirt", "--max-queries", "32", "--max-gallery", "256",
         "--batch-size", "16", "--workers", "2", "--device", "cpu",
         "--out", OUT / "baseline_smoke"])

    run([sys.executable, "-u", CODE / "experiments/phase2_probes.py",
         "--repo", CODE / "repo", "--repro", CODE / "repro",
         "--data-root", data_root, "--checkpoint", ckpt,
         "--out", OUT / "probes_smoke",
         "--categories", "shirt", "--max-queries", "32", "--max-gallery", "256",
         "--probe", "both", "--scales", "1,4", "--alphas", "0,1",
         "--splits", "all", "--device", "cpu", "--batch-size", "16", "--workers", "2"])

    (OUT / "DONE").write_text("ok\n", encoding="utf-8")
    log("\nCPU 冒烟完成")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
