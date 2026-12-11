# Phase 2 GPU 手动运行

`phase2_gpu.ipynb` 是由 `kaggle/phase2_kernel/phase2_kaggle.py` 生成的单 cell notebook，内容和 CLI kernel 完全一致：

1. 复制代码、修复 `.gz`
2. `smoke_checkpoint.py`
3. 下载 WISER 镜像并构建 `fashion-iq/`
4. `preflight.py`
5. 全量基线（dress / shirt / toptee）
6. `phase2_probes.py`：gate + IVS 扫描

## 手动步骤

1. Kaggle → **Code** → **New Notebook**
2. 右上角 **File → Import Notebook**，上传本目录的 `phase2_gpu.ipynb`
3. 右侧 **Add Data**，挂载：
   - `arieltian95/i2w-experiment-code`
   - `arieltian95/context-i2w-ckpt`
4. 右侧 **Session options**：
   - Accelerator: **GPU T4 x1**
   - Internet: **On**
5. 点 **Run All**

预计 1.5–2 小时。日志会先出现 `[1/5] 权重=...`，然后 `[1/4] 拉官方标注`，最后 `DONE`。

## 跑完后

在 **Output** 里只下载 `phase2_out/`：

```
phase2_out/
├── baseline/summary.json
├── baseline/features/...
├── probes/probe_metrics.csv
├── probes/probe_summary.json
└── DONE
```

不要整个 Output 下载，`/kaggle/working` 里还有约 1.5 GB 的图片。

把 `phase2_out/` 放到 `I2W-experiment/results/phase2/gpu/`，然后运行：

```bash
python -I experiments/analyze_phase2.py \
  --baseline-dir results/phase2/gpu/baseline \
  --probe-csv results/phase2/gpu/probes/probe_metrics.csv \
  --diagnostics data/diagnostics \
  --out results/phase2/analysis
```
