#!/usr/bin/env python3
"""Kaggle script kernel: Phase 2 baseline + zero-training probes.

挂载：
  - arieltian95/i2w-experiment-code   （本工作区代码 zip）
  - arieltian95/context-i2w-ckpt      （epoch_30.pt）

流程：
  1. 定位并复制代码到 /kaggle/working/cir
  2. 修复 Kaggle 自动解压的 .gz（分词器词表、图片指纹）
  3. 跑 smoke_checkpoint.py（不依赖图片）
  4. 下载 WISER 镜像并构建 fashion-iq/（若没有现成数据）
  5. preflight.py
  6. reproduce.py 全量基线（dress/shirt/toptee）
  7. phase2_probes.py：gate 扫描 + IVS alpha 扫描
"""
from __future__ import annotations

import glob
import gzip
import importlib
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

WORK = Path("/kaggle/working")
CODE = WORK / "cir"
OUT = WORK / "phase2_out"
PROBE_WORK = WORK / "probe"
DATA_OUT = WORK / "fashion-iq"


def log(*args):
    print(*args, flush=True)


def run(cmd, **kwargs):
    log("\n$ " + " ".join(str(x) for x in cmd))
    return subprocess.run([str(x) for x in cmd], check=True, **kwargs)


def ensure_deps() -> None:
    need = ["einops", "einops_exts", "ftfy", "regex", "braceexpand", "tqdm"]
    missing = []
    for name in need:
        try:
            importlib.import_module(name)
        except ImportError:
            missing.append(name)
    if missing:
        log("安装缺失依赖:", " ".join(missing))
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-input", *missing], check=True)
        for name in missing:
            importlib.import_module(name)
        log("依赖安装完成")


def find_code_root() -> Path | None:
    roots = []
    patterns = [
        "/kaggle/input/**/vendor/context-i2w/model/model.py",
        "/kaggle/input/**/repo/model/model.py",
        "/kaggle/working/_unzipped/**/vendor/context-i2w/model/model.py",
        "/kaggle/working/_unzipped/**/repo/model/model.py",
    ]
    for pat in patterns:
        for p in glob.glob(pat, recursive=True):
            repo = Path(p).parent.parent
            if not ((repo / "third_party/open_clip/clip.py").is_file()
                    and (repo / "src/eval_utils.py").is_file()):
                continue
            for cand in (repo.parent.parent, repo.parent, repo.parent.parent.parent):
                if (cand / "repro/reproduce.py").is_file() and (cand / "experiments/phase2_probes.py").is_file():
                    roots.append(cand)
    return sorted(set(roots), key=lambda p: len(p.parts))[0] if roots else None


def unzip_fallback() -> None:
    dest_root = WORK / "_unzipped"
    for z in glob.glob("/kaggle/input/**/*.zip", recursive=True):
        dest = dest_root / Path(z).stem
        if dest.exists():
            continue
        log("解压", z)
        dest.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(z) as zf:
            zf.extractall(dest)


def ensure_gz(path: Path) -> None:
    if path.exists():
        return
    plain = path.with_suffix("")
    if plain.is_file():
        with plain.open("rb") as fi, gzip.open(path, "wb") as fo:
            shutil.copyfileobj(fi, fo)
        log("重新压缩", plain.name, "->", path.name)


def find_checkpoint() -> Path | None:
    cands = sorted(glob.glob("/kaggle/input/**/*.pt", recursive=True), key=os.path.getsize, reverse=True)
    return Path(cands[0]) if cands else None


def find_manifest(root: Path) -> Path | None:
    gz = sorted(glob.glob(str(root / "**" / "image_manifest.csv.gz"), recursive=True))
    if gz:
        return Path(gz[0])
    plain = sorted(glob.glob(str(root / "**" / "image_manifest.csv"), recursive=True))
    if plain:
        target = Path(str(plain[0]) + ".gz")
        ensure_gz(target)
        return target if target.is_file() else None
    return None


def find_data_root() -> Path | None:
    for pat in ("/kaggle/input/**/json/cap.dress.val.json",
                "/kaggle/working/**/json/cap.dress.val.json"):
        for p in glob.glob(pat, recursive=True):
            root = Path(p).parent.parent
            if (root / "images").is_dir() and (root / "image_splits").is_dir():
                return root
    return None


def prepare_data(code: Path, manifest: Path) -> Path:
    probe_report = PROBE_WORK / "probe_report.json"
    if not probe_report.is_file():
        run([sys.executable, "-u", code / "repro/probe_data_sources.py",
             "--work-dir", PROBE_WORK,
             "--manifest", manifest])
    run([sys.executable, "-u", code / "repro/prepare_data.py",
         "--work-dir", PROBE_WORK,
         "--manifest", manifest,
         "--out", DATA_OUT])
    root = find_data_root()
    if root is None:
        raise RuntimeError("prepare_data.py 之后仍找不到 fashion-iq 数据")
    return root


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    log("Python:", sys.version.split()[0])
    import torch
    log("torch:", torch.__version__, "| cuda:", torch.version.cuda, "| available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        log(f"GPU: {p.name} {p.total_memory / 1e9:.1f} GB")

    ensure_deps()
    unzip_fallback()
    root = find_code_root()
    if root is None:
        log("找不到代码根目录。检查 /kaggle/input/i2w-experiment-code 是否挂载。")
        return 2
    log("代码根目录:", root)

    if CODE.exists():
        shutil.rmtree(CODE)
    CODE.mkdir(parents=True)
    repo_src = root / "vendor/context-i2w"
    if not repo_src.is_dir():
        repo_src = root / "repo"
    shutil.copytree(repo_src, CODE / "repo")
    shutil.copytree(root / "repro", CODE / "repro")
    shutil.copytree(root / "experiments", CODE / "experiments")
    if (root / "data").is_dir():
        shutil.copytree(root / "data", CODE / "data")
    ensure_gz(CODE / "repo/third_party/open_clip/bpe_simple_vocab_16e6.txt.gz")
    manifest = find_manifest(CODE)
    if manifest is None and (root / "repro/image_manifest.csv.gz").is_file():
        manifest = CODE / "repro/image_manifest.csv.gz"
        shutil.copyfile(root / "repro/image_manifest.csv.gz", manifest)
    if manifest is None:
        raise FileNotFoundError("代码包里找不到 image_manifest.csv.gz")
    ensure_gz(manifest)
    log("代码已复制到", CODE)
    log("图片指纹:", manifest)

    ckpt = find_checkpoint()
    if ckpt is None:
        log("找不到 .pt 权重。检查 context-i2w-ckpt 数据集。")
        return 2
    log("权重:", ckpt, f"{ckpt.stat().st_size / 1e9:.2f} GB")

    # 先做不依赖图片的自检，失败就不要浪费数据准备时间
    run([sys.executable, "-u", CODE / "repro/smoke_checkpoint.py",
         "--repo", CODE / "repo", "--checkpoint", ckpt, "--device", "cuda"])

    data_root = find_data_root()
    if data_root is None:
        data_root = prepare_data(CODE, manifest)
    else:
        log("已有数据:", data_root)
    log("DATA_ROOT:", data_root)

    run([sys.executable, "-u", CODE / "repro/preflight.py",
         "--data-root", data_root, "--checkpoint", ckpt,
         "--out", OUT / "preflight.json"])

    t0 = time.time()
    run([sys.executable, "-u", CODE / "repro/reproduce.py",
         "--repo", CODE / "repo", "--data-root", data_root, "--checkpoint", ckpt,
         "--categories", "dress,shirt,toptee",
         "--batch-size", "64", "--workers", "4",
         "--out", OUT / "baseline"])
    log(f"基线耗时 {time.time() - t0:.0f}s")

    t0 = time.time()
    run([sys.executable, "-u", CODE / "experiments/phase2_probes.py",
         "--repo", CODE / "repo", "--repro", CODE / "repro",
         "--data-root", data_root, "--checkpoint", ckpt,
         "--out", OUT / "probes",
         "--categories", "dress,shirt,toptee",
         "--probe", "both",
         "--scales", "1,2,4,8,16",
         "--alphas", "0,0.25,0.5,1",
         "--splits", "probe,heldout,all",
         "--device", "cuda", "--batch-size", "64", "--workers", "4"])
    log(f"探针耗时 {time.time() - t0:.0f}s")

    summary = json.loads((OUT / "baseline/summary.json").read_text(encoding="utf-8"))
    log("\n基线:", json.dumps(summary.get("comparison", {}), ensure_ascii=False, indent=2))
    probe_summary = json.loads((OUT / "probes/probe_summary.json").read_text(encoding="utf-8"))
    log("探针:", json.dumps(probe_summary, ensure_ascii=False, indent=2))
    (OUT / "DONE").write_text("ok\n", encoding="utf-8")
    log("\n全部完成。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
