# SuperTuner 文档索引

版本：1.0（2026-12-04）。新增文档请同时在本文件登记，写清用途与状态。

项目准则在仓库根的 `AGENTS.md`，与任何历史记录冲突时以它为准。本文件只做导航。

## 一、架构与规范

| 文档 | 用途 | 状态 |
|---|---|---|
| `AGENTS.md` | 项目准则：主题边界、硬约束、现有资产、路线阶段、禁止事项 | 现行（v0.4） |
| `docs/ARCHITECTURE.md` | 控制面架构：显存规划器、编译层、执行监督、事件与接口、插件模型、ADR | 现行，含 v0.3 视频后端 |
| `MEMORY.md` | 项目记忆：关键事实与已完成的里程碑 | 持续更新 |

## 二、调研知识库（`docs/research/`）

### 市场与可行性

| 文档 | 内容 | 结论要点 |
|---|---|---|
| `00-synthesis.md` | 早期综合判断 | 定位为单卡训练的可执行性控制面 |
| `01-market.md` | 20 多个同类训练器的对比 | 视频训练官方下限 24GB；8–16GB 无现成可完成路径 |
| `02-feasibility.md` | 单卡训练的可行性 | 8GB 只够 LLM 7B/8B 的 QLoRA 与 Wan2.1 1.3B 低分辨率 |
| `03-stack.md` | 技术栈选型（17 个库） | torch 2.15 + transformers 5.22 + peft 0.21；不内嵌 AGPL/GPL 项目 |
| `05-video-lora-market-demand.md` | 视频 LoRA 的市场需求 | H3 LoRA 已在 12/20/24GB 卡上被社区跑通 |
| `06-operator-architecture-optimization.md` | 算子与架构优化 | 区分「训练可用（有反向）」与「仅推理」两类技术 |
| `07-free-compute.md` | 免费算力平台 | 首选 Kaggle Notebooks（T4×2、每周约 30 小时） |

### 同类框架逐个分析（`docs/research/04-consumer-frameworks/`）

| 文档 | 内容 |
|---|---|
| `00-overview.md` | 索引与核心结论 |
| `01-inference-ninfer-strata.md` | NInfer、NInfer-all、Strata 三个推理项目 |
| `02-fizgig.md` | Fizgig 训练工作台（最直接的竞品） |
| `03-lohan-ratel.md` | LoHan 与 Ratel（同一研究线的会议版） |
| `04-roundpipe-llmq.md` | RoundPipe 与 LLMQ（多卡与低精度训练） |
| `05-similar-and-market-gap.md` | 补充产品与市场空位 |

### H3 专项

| 文档 | 内容 |
|---|---|
| `08-trainer-code-analysis.md` | musubi 与 Fizgig 的源码级分析（含行号） |
| `09-vbench-feasibility.md` | VBench 在本机与远端的可行性、踩坑记录 |
| `10-h3-model-and-dataset.md` | H3 是什么模型、数据契约、候选数据集 |
| `11-lowvram-dit-pretraining.md` | 消费卡从零预训练 DiT 的可行性（结论：通用模型不可行） |
| `12-h3-consumer-training-community.md` | 24GB 单卡训 H3 视频 LoRA 的社区案例与配置 |
| `13-h3-video-datasets.md` | 27 个 HuggingFace 视频数据集的许可与可用性对比 |
| `14-h3-video-lora-first-run.md` | 首次 H3 视频 LoRA 的完整记录（数据、缓存、训练、出片） |
| `15-h3-quality-optimization.md` | 提升质量与提示词遵循度的十条建议 |
| `16-h3-speed-optimization.md` | 提升训练速度的可用手段（区分训练与推理） |
| `17-vbench-restore-plan.md` | VBench 在 product 上的恢复方案与实测 |
| `18-speed-benchmark-plan.md` | 与其他训练器做同条件速度对比的方案 |

## 三、开发计划（`docs/development/`）

| 文档 | 内容 |
|---|---|
| `02-adoption-plan.md` | 从调研到原子任务的采纳计划（AP-01 到 AP-11） |
| `03-gap-and-conflict-analysis.md` | 空白痛点排序（G1 到 G7）与冲突分析 |
| `04-v0.2-execution-plan.md` | v0.2 自校准与预算溯源的执行计划 |
| `05-experiment-harness.md` | 实验与评测框架的设计 |
| `06-stage2-execution-plan.md` | 阶段 2 六格矩阵的执行计划 |
| `07-stage2-finalization-plan.md` | 阶段 2 第三维定稿轮的计划 |
| `08-lessons-learned.md` | 经验记录：踩过的问题、原因与避免办法 |
| `h3-matrix-datasets.md` | 六档矩阵数据集的构成与缓存结果 |

### 评测工具（`docs/development/eval/`）

| 文件 | 用途 |
|---|---|
| `blind-eval-protocol.md` | 人工盲评协议（三轮：遵循度配对、质量排序、概念召回） |
| `blind_shuffle.py` | 生成匿名盲评素材与映射表 |
| `blind_eval_stats.py` | 盲评统计（胜出率、Krippendorff alpha） |
| `split_blind_scores.py` | 按格拆分评分 |
| `clip_prompt_adherence.py` | CLIP 提示词遵循度评分 |
| `render_cell_eval.py` / `render_base_eval.py` | 渲染各格与对照组的评测视频 |
| `reassemble_eval_mp4.py` | 把预览帧重新编码成 24fps 视频 |
| `summarize_ab.py` | A/B 结果汇总 |
| `train_matrix_cell.sh` / `train_ab_cell.sh` | 矩阵格与 A/B 格的训练脚本（路径走环境变量） |
| `vbench_setup.sh` | VBench 环境安装脚本 |
| `prompts/video_eval_h3_v1.json` | 13 条冻结的评测提示词 |
| `dev4090/` | 早期 dev4090 上的 VBench 安装与运行脚本（历史，环境已删除） |

## 四、实验结论（`docs/experiments/`）

| 文档 | 内容 |
|---|---|
| `stage2-matrix-results.md` | 阶段 2 全部实验结果：六格主矩阵、速度与显存、第三维定稿轮、CLIP 逐条核对 |
| `stage2-results.json` | 上述结果的机器可读版本 |

## 五、评审记录（`docs/reviews/`）

| 文档 | 内容 |
|---|---|
| `01-architecture-review.md` | v0.1 架构评审（B1–B4 与 M1–M14） |
| `02-v0.3-research-review.md` | v0.3 三份调研的交叉评审、风险清单与仲裁建议 |

## 六、阅读顺序建议

接手本项目时按这个顺序读，可以最快建立完整认识：

1. `AGENTS.md`：先知道主题边界与硬约束。
2. `docs/experiments/stage2-matrix-results.md`：先看已经测出什么结论。
3. `docs/research/14-h3-video-lora-first-run.md`：看第一次真跑通了什么。
4. `docs/development/08-lessons-learned.md`：避免重复踩同样的问题。
5. `docs/ARCHITECTURE.md`：再理解控制面的设计。
