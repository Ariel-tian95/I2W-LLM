# 文件来源与独立性说明

本目录 `I2W-experiment` 于 2026-11-28 从 `Composed-Image-Retrieval` 拷贝建立，目的是让本单人任务与小组项目完全独立。拷贝完成后，本任务不再读取或修改 Composed 目录。

## 来源版本

| 项 | 值 |
| --- | --- |
| 源仓库 | `g:\大学\课程\商务大数据分析\Composed-Image-Retrieval` |
| 官方代码 | 分支 `research/context-i2w-reproduction`，commit `80796c15e63379a8de0dd892f585c9786f9d879f` |
| 复现工具 | 工作区 `memberA` 分支，commit `8a27345bb85068f95a4e02e1bbe69133ae9f3115` |
| 官方上游 | <https://github.com/Pter61/context-i2w> （MIT） |
| 权重 | `epoch_30.pt`，2,532,409,369 字节，SHA256 `155bb110234bc6aaba60045173eb6bfce402928ad288ba5188dbe13c46676eb4` |

拷贝后已逐文件 `cmp` 校验，权重两边 SHA256 一致。唯一的内容修改：`repro/README.md` 与 `docs/baseline_reproduction.md` 里各把一处 Kaggle 代码包路径从 `大作业/kaggle_bundle/cir_repro_code.zip` 改为本工作区的 `kaggle/cir_repro_code.zip`。

## 拷贝清单

| 目标路径 | 来源 | 内容 |
| --- | --- | --- |
| `vendor/context-i2w/` | `git archive research/context-i2w-reproduction` | 官方代码 46 个文件（`model/`、`third_party/`、`src/`、`data/imgnet`、`results/baseline` 日志等） |
| `repro/reproduce.py` | `src/baseline/reproduce.py` | composed 前向 + 官方指标 |
| `repro/preflight.py` | `src/baseline/preflight.py` | 数据/权重体检 |
| `repro/prepare_data.py` | `src/dataset/prepare_data.py` | WISER 镜像 → 官方 `fashion-iq/` 结构 |
| `repro/probe_data_sources.py` | `src/dataset/probe_data_sources.py` | 数据来源探测与镜像比对 |
| `repro/extract_imat_features.py` | `src/dataset/extract_imat_features.py` | iMaterialist 流式抽样 + CLIP 特征 |
| `repro/context_i2w_fashioniq_eval.ipynb` | `notebooks/` | Kaggle 评估流程 |
| `repro/README.md` | `docs/baseline_reproduction.md` | 复现说明与四个坑 |
| `docs/baseline_reproduction.md` | `docs/` | 同上，文档区留档 |
| `docs/context_i2w_code_walkthrough.ipynb` | `docs/` | 官方模型逐行结构笔记 |
| `data/fashion_iq/image_manifest.csv.gz` | `data/fashion_iq/` | 15,415 张验证图的逐张指纹 |
| `data/imat/` | `data/imat/`（memberA 工作区） | iMaterialist 40k 图的 CLIP 特征与标签 |
| `checkpoints/context_i2w/epoch_30.pt` | `checkpoints/context_i2w/` | 官方权重 |
| `kaggle/cir_repro_code.zip` | `experiments/kaggle_bundle/` | 已实测的 v10 Kaggle 代码包 |

## 有意未拷贝的内容

以下属于小组项目"属性状态反馈更新 IVS"路线，而本研究计划明确不与其合并：

- 小组 `README.md`、`docs/member_a_plan.md`
- `src/attribute/`、`src/feedback/`、`src/evaluation/`、`src/utils/`（均为空或小组专用）
- `app/`（原型系统）
- `experiments/kaggle_bundle/_upload_ckpt/epoch_30.pt`（重复权重，2.4 GB）
- `.tmp/` 下的临时脚本与探测输出

## 已知问题

1. **`data/imat/feats_00012.npy` 是 0 字节**，而 `labels_00012.jsonl` 完整。该分片不可用，使用前需重新抽取。其余分片正常；最后一片 `00019` 的特征与标签行数一致（1088 条）。
2. `repro/` 下的脚本沿用 Kaggle 路径习惯（`/kaggle/input/...`）。本地运行需显式传参，例如：
   `python repro/reproduce.py --repo vendor/context-i2w --checkpoint checkpoints/context_i2w/epoch_30.pt ...`
3. 本机没有 FashionIQ 图片；图片仍按 WISER 镜像路线在 Kaggle 现场构建（见 `docs/baseline_reproduction.md`）。
4. `vendor/context-i2w/` 视为只读上游快照。本任务的修改放在 vendor 之外，便于和官方代码对照。

## 使用规则

- `vendor/context-i2w/` 不直接改。
- 每次实验记录：代码路径 + commit + 配置 + 指标 + 日志。
- 需要追溯时，看本文件上方两个 commit hash。
