# SuperTuner 文档索引

版本：v1.0（2026-12-04）。本文列出项目文档的位置与用途。新增文档后按所在分组补一行。

## 建议阅读顺序

1. 先读 `AGENTS.md`，确认主题、硬约束、资源快照约定和当前阶段。
2. 再读 `docs/ARCHITECTURE.md`，理解控制平面、执行后端、契约和事件模型。
3. 需要背景时读 `docs/research/00-synthesis.md`、`01-market.md`、`02-feasibility.md`。
4. 需要复现实验时读 `docs/development/06-stage2-execution-plan.md` 与 `docs/experiments/stage2-matrix-results.md`。
5. 需要判断下一步时读 `docs/development/08-lessons-learned.md` 与 `docs/reviews/02-v0.3-research-review.md`。

## 项目准则与架构

- `ARCHITECTURE.md`：系统架构、数据链、后端协议、执行计划、事件、SQLite 表、API、测试策略与 ADR。
- `README.md`：本文，文档索引。

## 调研结果

### 市场、可行性与技术栈

- `research/00-synthesis.md`：项目定位、显存分档真相、选型与不选型理由、优先级。
- `research/01-market.md`：竞品与市场空缺，重点是消费卡视频训练的可完成路径缺口。
- `research/02-feasibility.md`：8GB、16GB、24GB 各能做什么，H3 与 Wan 的显存事实。
- `research/03-stack.md`：torch、transformers、peft、accelerate、插件与依赖选择。
- `research/05-video-lora-market-demand.md`：市场要训练器还是要规划器，视频 LoRA 的真实需求。
- `research/06-operator-architecture-optimization.md`：训练兼容算子、H3 架构优化、Fizgig 实现细节。
- `research/07-free-compute.md`：免费算力平台，Kaggle 与 Colab 的可用性和限制。
- `research/08-trainer-code-analysis.md`：musubi 与 Fizgig 源码中与数据和训练方法有关的结论。

### 同类消费卡框架

- `research/04-consumer-frameworks/00-overview.md`：索引与总判断。
- `research/04-consumer-frameworks/01-inference-ninfer-strata.md`：NInfer、ninfer-all、Strata 的推理侧实现。
- `research/04-consumer-frameworks/02-fizgig.md`：Fizgig 的训练档位、换块、预览和工程特点。
- `research/04-consumer-frameworks/03-lohan-ratel.md`：LoHan 与 Ratel 的关系和适用边界。
- `research/04-consumer-frameworks/04-roundpipe-llmq.md`：RoundPipe 与 LLMQ 的多卡训练和低精度训练。
- `research/04-consumer-frameworks/05-similar-and-market-gap.md`：AirLLM、OneTrainer、Liger Kernel 与市场空缺。

### H3 训练、评测与下一步

- `research/09-vbench-feasibility.md`：VBench 6 维环境搭建、踩坑和 API 用法。
- `research/10-h3-model-and-dataset.md`：H3 模型机理、数据契约、公开数据集候选与许可。
- `research/11-lowvram-dit-pretraining.md`：消费卡从零预训练视频 DiT 的数量级评估。
- `research/12-h3-consumer-training-community.md`：24GB 单卡训练 H3 的社区案例与运行配置。
- `research/13-h3-video-datasets.md`：视频数据集候选、许可、重采样命令与验收断言。
- `research/14-h3-video-lora-first-run.md`：首个 H3 视频 LoRA 的完整执行记录。
- `research/15-h3-quality-optimization.md`：提示词遵循度与画质优化建议。
- `research/16-h3-speed-optimization.md`：训练与推理速度优化建议。
- `research/17-vbench-restore-plan.md`：在 product 恢复 VBench 环境的方案与执行记录。
- `research/18-speed-benchmark-plan.md`：同卡同数据速度对照的设计。
- `research/19-stage3-feasibility.md`：阶段 3 三选一的立项前置调研。
- `research/20-video-rl-reward.md`：视频扩散奖励反馈与离线奖励验证方案。
- `research/21-h3-long-video.md`：H3 长视频的单次采样边界、分段生成与续写方案。

## 开发与规划

- `development/02-adoption-plan.md`：同类经验的原子化采纳任务与验收标准。
- `development/03-gap-and-conflict-analysis.md`：空白痛点排序与历史事项评估。
- `development/04-v0.2-execution-plan.md`：v0.2 的 T1 至 T7 任务与状态。
- `development/05-experiment-harness.md`：实验与评测框架的原始提案。
- `development/06-stage2-execution-plan.md`：阶段 2 六格矩阵执行计划。
- `development/07-stage2-finalization-plan.md`：第三维定稿轮计划。
- `development/08-lessons-learned.md`：问题、原因、处理办法与长期规范。
- `development/h3-matrix-datasets.md`：六档 H3 矩阵数据集的构建与缓存记录。
- `development/eval/blind-eval-protocol.md`：人工盲评三轮协议与阈值。
- `development/eval/blind_eval_guide.md`：评审人操作指南。
- `development/eval/scenario_prompts.md`：四个应用场景的中英双语提示词包。
- `development/eval/dev4090/README.md`：dev4090 上 VBench 脚本的用法记录。

## 实验与结果

- `experiments/stage2-matrix-results.md`：六格矩阵、第三维、VBench、CLIP 与画质代理的完整结果。
- `experiments/stage2-quality-compare.md`：musubi 与 Fizgig 渲染质量的代理指标对照。
- `experiments/stage3-speed-compare.md`：musubi 与 Fizgig 同卡同数据速度对照的最终结论。
- `experiments/stage3-snapshot-2026-12-04.md`：速度对照开工前的资源快照。
- `experiments/resource-snapshots.md`：训练机资源快照的连续记录。
- `experiments/dsh-session-check.md`：会话目录检查与可复用记录。

## 评审

- `reviews/01-architecture-review.md`：v0.1 架构评审与整改项。
- `reviews/02-v0.3-research-review.md`：v0.3 三份调研的交叉评审与风险清单。

## 维护约定

新增文档时写明版本、日期、作者与状态。实验结果写入 `docs/experiments/`，调研写入 `docs/research/`，执行方案与评测协议写入 `docs/development/`。产物不提交到 `docs/`，视频与权重放在 `out/` 或远端工作目录。