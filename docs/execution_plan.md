# I2W-experiment 逐步执行方案

> 依据：`README.md` 的八阶段计划与第六节“给 Claude 的执行要求”。
> 本文件只把每个阶段拆成可执行步骤、产出物和验收门禁，不改变研究假设。
> 执行规则：**一次只做一个阶段**；每阶段结束由你验收，再决定是否进入下一阶段。

---

## 0. 当前状态（2026-11-28）

- 工作区已与 `Composed-Image-Retrieval` 切断，官方代码、权重、复现工具、数据指纹、iMAT 特征、Kaggle 代码包都已拷入。
- `python repro/smoke_checkpoint.py` 已通过：CLIP 装权重 0 缺 0 多，适配器 0 缺 0 多，composed 前向输出 `(2, 768)`。
- 发布权重 `local_gate = 0.060785`，`tanh ≈ 0.060710`：局部分支目前只以约 6% 的系数叠加到全局特征。**这是待验证的线索，不是结论**，还要比较 `x_local` 的范数。
- 本机 CPU-only、约 8 GB 内存；FashionIQ 图片不在本机，真实评估和训练走 Kaggle T4。
- 当前阶段：**Phase 1（结构分析与接口确认）**。在 Phase 1 验收前不改模型代码。

---

## 1. 执行原则

1. 只执行当前阶段明确指定的任务，不提前做下一阶段。
2. `vendor/context-i2w/` 视为只读上游；新代码放 `src/`，不要直接改官方文件。
3. 改代码前先读原始实现，确认输入输出、张量形状和调用关系。
4. 优先复用官方模块（CLIP、IVS、VTE、伪词替换、官方指标），不重复实现。
5. 代码能跑通不等于假设成立；只有对照实验和指标能证明模块有效。
6. 每次实验必须保存：配置、代码 commit、数据版本、指标、日志、必要的中间结果。
7. 没有实验依据的机制，不在文档里写成“已实现”或“已有效”。
8. 遇到论文结构与方案不兼容，先报告接口问题，不自行编造替代结构。
9. 不反复提交规划报告；按本文件执行，阶段结束交结果。
10. 每个阶段结束由你验收，验收通过才进入下一阶段。

---

## 2. 阶段总览

| 阶段 | 周 | 核心任务 | 主要产出 | 进入下一阶段的门禁 | 算力 |
| --- | --- | --- | --- | --- | --- |
| Phase 0 | 已完成 | 独立工作区 + 自检 | `repro/smoke_checkpoint.py`、来源文档 | smoke 通过 | 本机 CPU |
| Phase 1 | 第 1 周 | 原论文结构分析与复现接口确认 | 结构分析、张量表、接口说明、协议卡 | 能回答四个验收问题；基线协议固定 | 本机 CPU |
| Phase 2 | 第 2 周 | 细粒度信息损失诊断 + 零训练探针 | 真实基线、错误分析、gate/IVS 扫描 | 有证据说明问题在哪；知道简单局部增强是否有用 | Kaggle T4 |
| Phase 3 | 第 3 周 | 修改意图解析与语义槽位 | 解析器、槽位 schema、人工评测 | 解析准确率达标，或明确降级为原始文本意图 | 本机 + 可选 LLM |
| Phase 4 | 第 4 周 | 意图条件化局部注意力 | 新注意力模块、注意力对照、指标 | 相对基线/探针有可重复提升 | Kaggle T4 |
| Phase 5 | 第 5 周 | 细粒度语义压缩 | 方案 A/B、槽位对比、信息保留分析 | 新表示保留更多意图相关信息且不伤全局语义 | Kaggle T4 |
| Phase 6 | 第 6 周 | 候选图像多粒度匹配 | 离线特征、匹配模块、完整检索 | 全图库检索跑通，不是只重排 | Kaggle T4 |
| Phase 7 | 第 7 周 | 消融与对比实验 | E0–E5、消融表、失败案例 | 完整方法优于基线，且能解释提升来源 | Kaggle T4 |
| Phase 8 | 第 8 周 | 总结、写作、整理 | 论文初稿、图表、代码文档 | 结果可复现、数据使用记录完整 | 本机 |

如果实际时间少于 8 周，按第 12 节的裁剪顺序执行，不要压缩 Phase 1/2 的诊断。

### 2.1 调参发生在哪里

| 阶段 | 调什么 | 性质 | 数据/约束 |
| --- | --- | --- | --- |
| Phase 2 | `local_gate` 缩放 `s`、IVS 旋转强度 `α`、文本模板 | 推理期，不训练 | 只用 probe 半集选，held-out 报告 |
| Phase 4 | 意图 query 数量、注意力温度；若做可训练投影，还有 lr/epoch | 推理期或轻量训练 | 训练信号只能是 CC3M/属性数据，不能用 FashionIQ 三元组 |
| Phase 5 | `α_g / α_m / α_p / α_l` 融合权重 | 推理期规则或轻量训练 | probe 半集选，held-out 报告 |
| Phase 6 | `λ_g / λ_m / λ_p / λ_l` 匹配权重、分数校准 | 推理期 | probe 半集选，held-out 报告 |
| Phase 7 | 最终模型选择、消融配置 | 实验设计 | 全量 val 只用于最终报告，并注明选择过程 |

**现在不能调的**：多槽位/多粒度模块的权重（模块还不存在）、训练期 lr/weight decay（还没有训练任务）、任何需要 FashionIQ 训练三元组的参数。

---

## 3. 评估协议卡（每个实验都复制一份）

每个实验开始前填好，和结果一起保存。没有协议卡的实验不进入汇总。

| 项 | 内容 |
| --- | --- |
| 实验编号 | 例如 `P2-gate-s4` |
| 代码版本 | 本工作区 git commit（未提交时记录文件哈希） |
| 官方代码版本 | `vendor/context-i2w` @ `80796c1` |
| 权重 | `epoch_30.pt`，SHA256 `155bb110…76eb4` |
| 数据版本 | WISER 镜像 SHA256 `06b4542d…`；manifest 行数 15,415 |
| 数据划分 | FashionIQ val，dress / shirt / toptee |
| 图库 | 官方 val split 的全部图片，按 `<id>.png` |
| 查询 | 官方 val captions，模板 `a photo of <\|replace\|> , {cap2} and {cap1}` |
| 特征 | composed（不是 image / text / mixture） |
| 指标 | R@1 / R@5 / R@10 / R@50；补充 mAP、nDCG |
| 预处理 | 官方 `_transform(model.visual.input_resolution, is_train=False)` |
| 硬件 | Kaggle T4 / 本机 CPU；记录 batch size、workers、耗时 |
| 超参选择 | 只在 val 的 probe 半集上选；报告另一半的数字 |
| 零样本声明 | 未使用 FashionIQ 训练三元组；未用测试目标图或标注更新参数；无测试时参数更新 |

### 3.1 四个必须绕开的坑

1. 官方 `evaluate_fashion()` 返回的是 `mixture` 指标，不是论文口径的 `composed`。必须对 composed 特征单独调用 `get_metrics_fashion()`；`repro/reproduce.py` 已处理。
2. 官方 `FashionIQ.init_data()` 会静默跳过坏图，查询数会悄悄变少。跑之前用 `repro/preflight.py` 核对查询数、图库覆盖和逐图解码。
3. 官方 README 的参数名是错的（`--eval-mode` / `--source` 不存在）。用 `repro/reproduce.py` 的 `--data-root`、`--checkpoint`、`--categories`。
4. 官方 `load_model()` 会先下载 1.7 GB OpenAI CLIP 再被检查点覆盖。用 `build_model(state_dict)` 直接构造；`repro/reproduce.py` 已处理。

### 3.2 防止在 val 上调过头

Phase 2 的探针和 Phase 5/6 的权重选择，都不能在全量 val 上反复试。做法：

- 把每个类别的查询按固定规则分成 probe 半集和 held-out 半集（例如按查询下标奇偶）。
- 所有系数、阈值、模块选择只在 probe 半集上做。
- 最终报告用 held-out 半集；全量 val 只用于和论文表对比，并注明选择过程。
- 如果最终必须在全量 val 上报告，必须如实写“超参在 val 子集上选择”。

---

## 4. Phase 1：原论文结构分析与复现接口确认（第 1 周）

### 4.1 目标

在写任何新模块之前，把 Context-I2W 从输入到检索的完整路径、张量形状、可替换接口弄清楚。

### 4.2 步骤

1. **读论文方法部分**：IVS、VTE、伪词映射、训练目标、推理路径。只记录和本任务相关的部分。
2. **读官方代码**，重点文件与位置：
   - `vendor/context-i2w/model/model.py`
     - `IM2TEXT_OWM_Attn.__init__` / `forward`：适配器主体、`local_gate`、全局/局部分支融合。
     - `VisualTargetExtractor`：4 个可学习 latent、6 层 cross-attention。
     - `ContextDependantAttention`：query 只来自 latents，key/value 是图像 token + latents 拼接。
     - `CLIP.encode_image_tokens`：257 个 token（1 CLS + 256 patch），1024 维。
     - `CLIP.encode_text`：文本 CLS，768 维。
     - `CLIP.encode_text_img_retrieval`：伪词替换 `<|replace|>` 后过文本 Transformer，取 EOT。
   - `vendor/context-i2w/src/data.py`：FashionIQ 的文本模板、图片路径规则。
   - `vendor/context-i2w/src/eval_utils.py`：`get_metrics_fashion` 与 `evaluate_fashion` 的差异。
   - `repro/reproduce.py`：`build_from_checkpoint`、`encode_queries`，确认我们实际走的路径。
3. **画前向流程图**：从 `(B,3,224,224)` 到 `(B,768)` composed 特征，标出每一步的形状。
4. **填张量表**：至少覆盖参考图 token、文本 token、IVS 中间量、VTE latent、局部/全局特征、伪词、组合查询、图库特征。
5. **标出接口**：
   - `adapter(text_cls, img_tokens) -> pseudo_word` 是最自然的注入点。
   - `model.encode_text_img_retrieval(tokens, pseudo_words, split_ind, repeat)` 决定伪词如何进入文本。
   - `VT_Extractor` 的 4 个 latent 是固定可学习参数，不是文本生成；这是 Phase 4 的真正改动点。
   - `local_gate` 是标量；`W_R` 是 1024×1024 逐 token 变换；文本 CLS 只做逐通道门控，不选 token。
6. **写评估协议卡**（第 3 节），并把 Phase 2 要跑的基线命令固定下来。
7. **记录不兼容点**：如果 README 的假设与代码不符（例如“成员 C 的复现代码”不存在），写清楚实际对应关系，不改结构硬凑。

### 4.3 产出

```text
docs/phase1/
├── structure.md          # 模块职责与调用关系
├── forward_flow.md       # 前向流程图（mermaid 或图片）
├── tensor_table.md       # 核心张量形状表
├── interfaces.md         # 可替换/扩展接口与风险
└── protocol.md           # 评估协议卡
```

### 4.4 验收门禁

必须能明确回答 README 的四个问题：

1. 原论文究竟在哪里进行视觉语义压缩？
2. 原论文的局部注意力具体如何工作？
3. 哪个模块最适合引入意图条件化机制？
4. 改进后的特征如何进入原有伪词映射和检索流程？

另外回答：

- IVS 改变的是 token 选择还是通道门控？
- VTE 的 query 是固定的还是文本生成的？
- 局部特征在压缩过程中哪一步最可能丢信息？
- `local_gate=0.0607` 在真实前向里占多大比例？（Phase 2 用真实数据测）

**门禁未通过，不进入 Phase 2 的模块设计。**

### 4.5 时间与算力

- 2–3 个工作日，本机 CPU，不需要图片。
- 可以先跑 `python repro/smoke_checkpoint.py` 复验代码可用。

---

## 5. Phase 2：细粒度信息损失诊断与零训练探针（第 2 周）

### 5.1 目标

先拿到**真实基线**和**真实错误分布**，再判断问题出在局部特征提取、语义压缩还是最终匹配。这一阶段也是“调参”真正开始的地方。

### 5.2 步骤

1. **准备 Kaggle 环境**
   - 挂载 `cir-repro-code`（或上传 `kaggle/cir_repro_code.zip`）和 `context-i2w-ckpt`。
   - 按 `repro/context_i2w_fashioniq_eval.ipynb`：拉官方标注 → 下载 WISER 镜像（约 0.98 GB）→ `probe_data_sources.py` 判定 → `prepare_data.py` 生成 `fashion-iq/`。
   - 跑 `preflight.py`，确认查询数、图库覆盖、逐图解码无阻断问题。

2. **跑真实基线**
   - 三个类别全量，composed 特征，官方指标。
   - 保存 `summary.json`、每类 query/gallery 特征、target ranks。
   - 命令示例（Kaggle 上路径按实际挂载调整）：

     ```bash
     python repro/reproduce.py \
       --repo /kaggle/working/cir/repo \
       --data-root /kaggle/working/fashion-iq \
       --checkpoint /kaggle/input/context-i2w-ckpt/epoch_30.pt \
       --out /kaggle/working/results/phase2/baseline \
       --categories dress,shirt,toptee --device cuda
     ```

   - **基线数字必须来自实际运行**。如果和论文 Table 4（Dress 23.1/45.3、Shirt 29.7/48.6、TopTee 30.6/52.9、Avg 27.8/48.9）差很多，先查协议，不进入调参。

3. **建立诊断查询集**
   - 从 val captions 里按关键词筛出属性相关查询：颜色、袖长、版型、图案、材质、长短。
   - 每类抽 50–80 条，人工确认“修改属性”和“保留属性”，存 `data/diagnostics/attribute_queries.jsonl`。
   - 注意 FashionIQ caption 很多是相对描述（"is darker"、"is more formal"），不一定显式写属性名；解析规则要允许“属性未知”。

4. **错误分析**
   - 统计 target rank 分布、Top-10 命中率。
   - 人工看 100 个失败案例：主体正确但颜色错、颜色对但版型错、修改属性对但保留属性丢、多属性只生效一部分、注意力偏离。
   - 保存 Top-10 联系图或图片路径清单。
   - 注意：FashionIQ 没有属性级标注，属性正确性不能从 target ID 直接推出；要么人工看，要么用 CLIP 零样本属性分类器辅助，并注明是辅助证据。

5. **中间特征分析**
   - 对真实查询测 `||x_local * tanh(local_gate)|| / ||x_global||`，判断局部分支实际贡献。
   - 导出 VTE 的 4 个 latent 的注意力权重，看不同修改文本是否关注不同 patch。
   - 比较压缩前后：局部 token、VTE 输出、伪词、composed 特征。
   - 注意力热图只作为辅助证据，不作为“模型理解了属性”的证明。

6. **零训练探针 A：local_gate 扫描**
   - 只改推理，不训练。
   - 原始 `x = x_global + x_local * tanh(g0)`，`tanh(g0)=0.060710`。
   - 要得到相对原始贡献的缩放 `s`，令 `g_s = atanh(s * tanh(g0))`。
   - 建议 `s ∈ {1, 2, 4, 8, 16}`；`s=16` 时 `g_s ≈ 2.11`，已经接近 1，再大没有意义。
   - 固定图库特征，只重算查询特征；输出每个 `s` 的 R@1/5/10/50 和查询特征。
   - 在 probe 半集上选 `s`，held-out 半集报告。

7. **零训练探针 B：IVS 旋转强度**
   - 原始：`x = W_R(x)`，再与文本 CLS 逐通道相乘。
   - 插值：`x' = (1-α) * x + α * W_R(x)`，α ∈ {0, 0.25, 0.5, 1}。
   - α=0 等价于不做 IVS 旋转；α=1 是原始模型。
   - 同样固定图库，只重算查询；在 probe 半集选 α。

8. **简单局部增强对照 E1**
   - 定义要清楚：E1 = “VTE 输出不经 gate 直接融合”或“gate 固定为 1”，不是“再加一套 CLIP 局部特征”（后者是另一个实验）。
   - 如果 E1 或 gate 扫描已经能解释大部分提升，后面复杂模块的必要性要重新评估。

### 5.3 产出

```text
experiments/
├── phase2_baseline.sh          # 或 .py
├── phase2_probe_gate.py
└── phase2_probe_ivs.py
results/phase2/
├── baseline/summary.json
├── baseline/features/
├── probe_gate.csv
└── probe_ivs.csv
docs/phase2/
├── error_analysis.md
├── intermediate_features.md
└── probe_report.md
notebooks/
└── phase2_attention.ipynb
```

### 5.4 验收门禁

必须用实验证据回答：

1. 原模型是否存在细粒度属性区分不足？错误集中在哪些属性？
2. 问题主要发生在局部特征提取、语义压缩还是最终匹配？
3. 简单提高局部分支权重（gate）或去掉 IVS 旋转，指标有没有变化？变化多大？
4. 如果简单局部增强已经解决大部分问题，复杂意图模块还剩下多少空间？

**如果基线复现失败，停止本阶段后续，先修协议。**
**如果 gate/IVS 探针完全没有变化，不要假设“模块没调好”，先检查前向和指标是否真的生效。**

### 5.5 时间与算力

- Kaggle T4，1 周。
- 参考耗时（来自此前实测）：图库编码约 16.5 img/s；三类全量基线约 30–60 分钟；两个探针各 1–2 小时。
- 本机只做脚本调试，不跑全量。

---

## 6. Phase 3：修改意图解析与语义槽位（第 3 周）

### 6.1 目标

把修改文本拆成可指导视觉特征提取的意图单元：Modify / Preserve / Context，以及属性类别。

### 6.2 步骤

1. **定义输出 schema**（稳定、可序列化）
   ```json
   {
     "raw": "把红色衬衫改成蓝色，保留宽松版型",
     "subject": "衬衫",
     "intents": [
       {"op": "modify", "attribute": "color", "from": "red", "to": "blue", "text": "改成蓝色"},
       {"op": "preserve", "attribute": "fit", "value": "loose", "text": "保留宽松版型"}
     ],
     "unknown": []
   }
   ```
   - `op ∈ {modify, preserve, context}`；`attribute` 允许 `unknown`。
   - 不把未提及属性自动当成必须保留。

2. **先做规则版解析器**
   - 属性词典：颜色、袖长、版型、图案、材质、长度、领型。
   - 操作词：change / make / turn into / keep / retain / same / still；中文对应“改成/换成/保留/不变”。
   - FashionIQ 的相对描述单独处理：`darker/brighter` → color；`longer/shorter` → length/sleeve；`tighter/looser` → fit；`more formal` → style/unknown。
   - 多属性同时修改时输出多个 intent。

3. **再做可选 LLM 解析**
   - 只在规则覆盖不足时使用；要求固定 JSON 输出，并保留原始文本。
   - 记录模型名称、版本、prompt；不把 LLM 输出当成人工标注。
   - 不依赖 FashionIQ 标注训练。

4. **人工评测**
   - 从 val 抽 100 条 + 50 条自造多属性句，人工标 op/attribute。
   - 统计属性识别准确率、修改/保留关系准确率、多属性拆分准确率。
   - 记录失败类型。

5. **确定降级策略**
   - 如果解析准确率低于约定阈值（建议 80%），Phase 4 先不要用结构化槽位；退化为“整句文本作为一个 intent”，只做意图条件化 query，不做 Modify/Preserve 区分。
   - 这条必须写进报告，不能把错误意图硬喂给注意力模块。

### 6.3 产出

```text
src/intent_parser.py
data/intent/
├── schema.json
├── manual_eval.jsonl
└── parser_outputs.jsonl
docs/phase3/
├── intent_schema.md
└── parser_eval.md
```

### 6.4 验收门禁

- 解析器能稳定输出 schema，不崩溃、不丢字段。
- 人工评测准确率达到阈值，或明确降级。
- 能处理多属性修改；能标记 unknown。
- 不依赖 FashionIQ 训练三元组。

---

## 7. Phase 4：意图条件化局部注意力（第 4 周）

### 7.1 目标

让不同修改意图产生不同的局部视觉 Query，并验证它是否比原始固定 latent 的 VTE 更能保留属性差异。

### 7.2 设计选择（先做训练-free）

README 的公式是 `Q_j = f_q(T_j)`。`f_q` 有两种实现：

- **训练-free（默认先做）**：用冻结 CLIP 文本编码器编码槽位文本（如 "blue"、"long sleeve"），优先复用适配器里已有的 `to_c`（768→1024）做投影，作为 cross-attention 的 query；不要用随机投影，否则 query 空间和 VTE 训练时的 latent 空间对不上。
- **可训练（Phase 3 决定训练信号后再做）**：在 CC3M 子集或 iMAT 属性特征上训练轻量投影/门控。不得用 FashionIQ 训练三元组。

第一版只做训练-free，避免同时引入训练和结构两个变量。

### 7.3 步骤

1. **实现新适配器**
   - 在 `src/intent_attention.py` 里子类化或包装官方 `IM2TEXT_OWM_Attn`，复用其 `VT_Extractor`、`layers_local`、`fc_out_local` 等子模块。
   - 不修改 `vendor/`。
   - 保持参数命名兼容，先加载官方适配器权重，再加新参数，确保能对照。

2. **Query 生成**
   - 输入：Phase 3 的 intent 文本或整句文本。
   - 输出：每个 intent 一个 query `Q_j`（1024 维），或对 4 个 latent 做 FiLM 调制。
   - 第一版比较两种接法：
     - A. 替换/追加 VTE 的 query；
     - B. 用 intent 向量调制现有 4 个 latent（更保守，先验证有没有信号）。

3. **注意力计算**
   - `A_j = softmax(Q_j K(X)^T / sqrt(d))`，`L_j = A_j V(X)`。
   - 复用官方 `ContextDependantAttention` 的 key/value 构造方式。
   - 输出仍要能映射回伪词空间，保持 `(B,768)`。

4. **注意力对照**
   - 同一张参考图，分别用“改颜色 / 改袖长 / 改版型 / 保留鞋型改颜色”的文本，比较 4 个 latent 的关注区域。
   - 输出热图，但只作为辅助证据。

5. **指标对照**
   - 与 E0（原始）、E1（gate/简单局部增强）比较。
   - 在 probe 半集上调新模块的少量超参（如 query 数、温度），held-out 半集报告。

### 7.4 产出

```text
src/intent_attention.py
experiments/phase4_attention.py
notebooks/phase4_attention_viz.ipynb
docs/phase4/
├── design.md
└── attention_report.md
results/phase4/
├── metrics.csv
└── attention_maps/
```

### 7.5 验收门禁

- 新注意力在相同参考图、不同意图下产生有区分度的关注区域（辅助证据）。
- 更关键：相对 E0/E1 有可重复的 R@K 提升。
- 如果只是注意力权重变了、指标没变，**不能认定模块有效**，先分析原因，不进入 Phase 5。

---

## 8. Phase 5：细粒度语义压缩（第 5 周）

### 8.1 目标

把全局主体、修改属性、保留属性、局部视觉信息分开表示，再压缩成组合查询，验证是否比直接把局部特征加进去保留更多细节。

### 8.2 步骤

1. **构造多槽位表示**
   ```text
   Z_I = { z_global, z_modify, z_preserve, z_local }
   ```
   - `z_global`：CLIP CLS 或全局分支。
   - `z_modify` / `z_preserve`：由 Phase 3 的 intent 条件化注意力得到。
   - `z_local`：VTE 的局部摘要或补充局部特征。

2. **方案 A：意图权重融合**
   ```text
   z_I = Norm(α_g z_g + α_m z_m + α_p z_p + α_l z_l)
   ```
   - 第一版权重由意图类型和文本相似度给出固定规则，不先在 val 上拟合。
   - 如果要用可学习权重，训练信号只能用 CC3M/属性数据，不能用 FashionIQ。

3. **方案 B：分槽位伪词映射**
   - 每个槽位分别映射到官方伪词空间，再通过跨模态交互组合。
   - 先独立实现 A，再实现 B；不要一开始同时上。

4. **细粒度信息保留约束（候选）**
   ```text
   L_detail = Σ_j w_j (1 - Sim(z_j, ẑ_j))
   ```
   - 只作为候选，先验证它不是“让压缩前后向量相似”这种平凡解。
   - 如果没有训练信号，这一项先不做，只做推理期融合。

5. **对照实验**
   - 原始伪词
   - 多槽位直接拼接/相加
   - 意图权重融合
   - 加信息保留约束（如果训练）
   - 每项都在 probe 半集选超参，held-out 报告。

### 8.3 产出

```text
src/semantic_compression.py
experiments/phase5_compression.py
results/phase5/slot_comparison.csv
docs/phase5/compression_analysis.md
```

### 8.4 验收门禁

1. 新表示保留了更多与当前意图有关的细粒度信息（指标 + 案例分析）。
2. 不同槽位不是简单重复（槽位间相似度、消融）。
3. 细粒度增强没有严重损害主体整体语义。
4. 新表示仍能与 CLIP 候选图像特征有效匹配（不是只能在特征空间自洽）。

---

## 9. Phase 6：候选图像多粒度匹配（第 6 周）

### 9.1 目标

让候选图像不只用一个全局 CLIP 特征，而是全局 + 局部多粒度特征参与匹配；并且做全图库检索，不是只对 Top-K 重排。

### 9.2 步骤

1. **离线提取候选特征**
   - 全局：`model.encode_image` → `(N,768)`。
   - 局部：`model.encode_image_tokens` → `(N,257,1024)`，再压成 `(N,4,768)` 或若干区域特征。
   - 缓存到 `features/`，避免每次查询重编码图库。
   - 记录提取配置、图片顺序、特征文件哈希。

2. **设计匹配分数**
   ```text
   S(c) = λ_g S_g + λ_m S_m + λ_p S_p + λ_l S_l
   ```
   - 各分数先做尺度校准（z-score / 余弦统一 / 温度），不能直接假设同分布。
   - λ 在 probe 半集上选，held-out 报告。

3. **完整检索流程**
   - 输入参考图 + 修改文本
   - 解析意图
   - 生成意图条件化 query
   - 提取参考图局部特征
   - 生成组合查询表示
   - 读取候选图多粒度特征
   - 计算全局/局部匹配分数
   - 返回 Top-K

4. **诚实标注检索范围**
   - 如果只对固定候选集重排，报告里必须写“重排序”，不能声称改善全图库召回。

### 9.3 产出

```text
src/candidate_features.py
src/intent_matching.py
src/retrieval_pipeline.py
experiments/phase6_retrieval.py
docs/phase6/retrieval_report.md
results/phase6/
```

### 9.4 验收门禁

- 全图库检索端到端跑通，输出 Top-K 和指标。
- 多粒度匹配相对只用全局特征有可重复提升。
- 推理时间和显存可接受。

---

## 10. Phase 7：实验设计与消融（第 7 周）

### 10.1 实验组

| 编号 | 模型 | 目的 |
| --- | --- | --- |
| E0 | 原始 Context-I2W | 基线 |
| E1 | Context-I2W + 局部特征增强（gate/直接融合） | 检验局部特征价值 |
| E2 | Context-I2W + 意图条件化注意力 | 检验注意力机制价值 |
| E3 | Context-I2W + 多槽位语义压缩 | 检验语义压缩价值 |
| E4 | 意图条件化注意力 + 多槽位压缩 | 检验协同 |
| E5 | 完整模型 + 多粒度候选匹配 | 检验完整方法 |

### 10.2 消融

分别去掉：意图解析、意图条件化 Query、Modify Slot、Preserve Slot、细粒度保留约束、候选图像局部匹配。

### 10.3 指标

- 主：R@1 / R@5 / R@10 / R@50
- 补充：mAP、nDCG、属性级匹配准确率、细粒度错误率、推理时间、显存
- 所有指标来自实际运行；训练类实验记录随机种子和多次运行的均值/方差。
- R@K 用于全图库检索；属性级指标用于分析细粒度辨别能力。

### 10.4 失败案例

按 README 的六类检查：主体对颜色错、颜色对版型错、修改属性对但保留属性丢、多属性部分失效、注意力偏离、槽位冗余。

### 10.5 产出

```text
experiments/phase7_matrix.py
results/phase7/full_results.csv
docs/phase7/
├── ablation_report.md
└── failure_cases.md
results/phase7/visualizations/
```

### 10.6 验收门禁

- 完整方法优于原始 Context-I2W，并有 Recall@K 支持。
- 消融能说明提升来自哪些机制。
- 如果完整方法没有明显优于 E1，考虑简化，不强行保留无效模块。

---

## 11. Phase 8：总结、写作与整理（第 8 周）

### 11.1 内容

1. 研究背景与问题
2. Context-I2W 的不足与细粒度信息损失证据
3. 意图条件化局部注意力
4. 多槽位语义压缩
5. 候选图像多粒度匹配
6. 完整算法流程
7. 实验结果、消融、失败案例
8. 运行成本与数据使用记录

### 11.2 产出

```text
docs/phase8/
├── paper_draft.md
├── method_diagram.*
├── algorithm_flow.*
├── main_results_table.*
└── cost_analysis.md
```

### 11.3 验收门禁

- 结果可复现：配置、权重、数据版本、代码版本齐全。
- 零样本协议记录完整。
- 没有把未验证的机制写成已有效。

---

## 12. 时间不够时的裁剪顺序

按“先砍后面、先砍复杂模块”的原则：

1. 先砍 Phase 6 的候选局部匹配，只做全局特征全图库检索。
2. 再砍 Phase 5 的方案 B，只保留方案 A。
3. 再砍 Phase 4 的可训练版本，只保留训练-free。
4. 不砍 Phase 1/2 的诊断；没有基线，后面的数字都不可信。
5. 如果只剩 4 周：Phase 1 + Phase 2 + 简化版 Phase 4 + 写作。

---

## 13. 风险与停止规则

| 风险 | 表现 | 处理 |
| --- | --- | --- |
| 基线复现失败 | 与论文差很多、查询数不对 | 停止调参，先查协议、坏图、指标口径 |
| FashionIQ caption 太隐式 | 解析器大量 unknown | 降级为整句 intent，不硬分槽位 |
| 新模块需要训练但协议不允许 | 想用 FashionIQ 训练 | 改用 CC3M/属性数据，或做训练-free；写进报告 |
| val 调过头 | probe 提升、held-out 不提升 | 只在 probe 半集选参，held-out 报告 |
| 注意力好看但指标不涨 | 热图合理、R@K 不变 | 不认定模块有效，先分析 |
| 只做重排 | 候选集固定 | 报告写“重排序”，不声称全图库提升 |
| 模块越加越多 | 复杂但不如 E1 | 按 README 简化，不强行保留 |
| 时间不够 | 后期赶工 | 按第 12 节裁剪，不牺牲诊断 |

---

## 14. 现在开始做什么

当前只做 Phase 1，不写模型代码：

1. 跑一次 `python repro/smoke_checkpoint.py` 复验。
2. 按 4.2 读代码，填 `docs/phase1/tensor_table.md`。
3. 画前向流程图，写 `docs/phase1/structure.md`。
4. 写 `docs/phase1/interfaces.md`，明确 Phase 4/5 的注入点。
5. 填 `docs/phase1/protocol.md`。
6. 把四个验收问题的答案交给你检查。

Phase 1 验收通过后，再进 Phase 2 跑真实基线和 gate/IVS 探针。
