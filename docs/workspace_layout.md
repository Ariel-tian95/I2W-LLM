# 工作区结构

```text
I2W-experiment/
├── README.md                     # 研究计划（八阶段）
├── docs/
│   ├── workspace_layout.md       # 本文件
│   ├── source_provenance.md      # 每个文件的来源、commit、已知问题
│   ├── baseline_reproduction.md  # 复现说明与四个坑
│   ├── execution_plan.md         # 八阶段逐步执行方案与门禁
│   ├── context_i2w_code_walkthrough.ipynb  # 官方模型逐行结构笔记
│   └── phase1/                   # Phase 1 交付物（结构、形状、接口、协议）
├── vendor/
│   └── context-i2w/              # 官方代码只读快照（46 个文件）
├── repro/                        # 已验证的复现工具
│   ├── reproduce.py              # composed 前向 + 官方指标
│   ├── preflight.py              # 数据/权重体检
│   ├── prepare_data.py           # WISER 镜像 → fashion-iq/
│   ├── probe_data_sources.py     # 数据来源探测
│   ├── extract_imat_features.py  # iMaterialist 特征抽取
│   ├── smoke_checkpoint.py       # 官方代码 + 权重独立自检
│   ├── context_i2w_fashioniq_eval.ipynb
│   └── README.md
├── checkpoints/
│   └── context_i2w/epoch_30.pt   # 2.4 GB，SHA256 见 source_provenance
├── data/
│   ├── fashion_iq/image_manifest.csv.gz
│   └── imat/                     # iMaterialist 特征与标签（分片 12 损坏）
├── kaggle/
│   └── cir_repro_code.zip        # 已实测的 v10 代码包
├── experiments/                  # 实验输出（git 忽略）
└── results/                      # 结果汇总（git 忽略）
```

## 职责划分

- `vendor/`：官方实现，不改。任何改动都通过包装/新增模块完成。
- `repro/`：把官方代码跑起来的脚手架，沿用小组已验证的实现。
- 新方法代码放到 `experiments/` 或后续新建的 `src/`，与 `vendor/` 分开。

## 常用入口

本地只看结构和权重（不需要图片）：

```bash
python repro/preflight.py --help
python repro/reproduce.py --help
python repro/smoke_checkpoint.py
```

Kaggle 上跑评估：

1. 把 `kaggle/cir_repro_code.zip` 作为代码数据集上传（或复用 `cir-repro-code`）。
2. 挂载 `context-i2w-ckpt`（`epoch_30.pt`）。
3. 用 `repro/context_i2w_fashioniq_eval.ipynb` 跑数据探测 → 建数据集 → 评估。

本地没有 FashionIQ 图片，不要在本机跑全量评估。
