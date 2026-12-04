# 阶段 2 定稿轮（第三维）：clean-end × TREAD 的 A/B 设计

- 版本：v1.0（2026-11-30）
- 状态：待批准开跑（设计完成，脚本就绪）
- 上游：docs/development/06-stage2-execution-plan.md（第 6 节开放项回填）、docs/research/15（#4/#5）、docs/experiments/stage2-matrix-results.md（六格结果）
- 机器：`ssh product`（RTX 4090 24GB，/mnt/vdb 余 46G）

## 1. 为什么是这两个变量

full 矩阵（帧数 73/124 × 数据量 3/9/30）六格全部完成：提示词遵循度（CLIP self-cosine）在 0.3219–0.3278 之间，极差 0.0059，best_is_self 全部 13/13。结论是两维在约 200 步预算内对提示词遵循度几乎无影响，瓶颈不在帧数和数据量。

docs/research/15 的 Top-10 里，与帧数、数据量正交且零/低显存代价的前两项是：

- **#4 clean-end**：家族选项 `H3_LOWNOISE_PCT`（CLI 名 `lownoise_pct`），控制多少训练 token 按"clean-end"处理。默认值 **60**，即六格未显式传参时都用的 60；对比值 8（研究建议把 low-noise 份额压到 8%）。只改损失权重分配，不改模型形状和显存。
- **#5 TREAD**：家族选项 `H3_TREAD`（CLI 名 `H3_TREAD`），token 路由优化——clip 步里一半视频 token 跳过中间 blocks。默认 **1**（ON）。关闭（=0）后所有 token 走完整路径，训练更慢，权重轨迹不同，用于隔离它的质量效应。注意 Fizgig 的 `--family_option` 是 `action="append"`（train.py:3454），可多次传，两参数同传不冲突。

block 20-49 vs 6-49、rank 16 vs 32、优化器 automagic3 vs adamw（research/15 的 #6/#7/#8）不进本轮，留后续独立 A/B，避免本轮变量数膨胀。

## 2. 格子定义（2x2 析因，锚点复用 M6）

在最优预算角（124 帧 x 30 段）上做完整 2x2 析因：

| 格 | clean-end (lownoise_pct) | TREAD | 说明 |
|---|---|---|---|
| **F0 = M6**（复用） | 60 | ON | 六格里 CLIP 最好的一格（0.3278），已是"clean-end 60 + TREAD ON"，直接复用，不重训 |
| F1 | 8 | ON | 第三维 A：clean-end 8 |
| F2 | 60 | ON | 与 M6 同配置的复训（200 步内权重漂移的噪声地板，见 §5） |
| F3 | 8 | OFF | 第三维 B：TREAD 关 |

固定变量（与 full 矩阵逐字一致）：底座 H3 pruned int8 convrot、de-distill v3 适配器强制 ON、LoRA rank 32 / alpha 32、adamw lr 1e-4、seed 42、`--blocks_to_swap -1`、`--precision auto`、turbo v4 EMA speed LoRA。数据集：`/mnt/vdb/fizgig/datasets/sunset_30_f124`（M6 已用过，30 段 24fps/124 帧，无需新建）。步数：7 epoch x 30 段 = **210 步**（M6 同为 210 步，口径可比）。

## 3. 预期时长与资源

- 每格约 210 步 x 23.12 s/step（M6 实测）≈ **1.4 小时/格**；F1+F2+F3 串行约 **4.2 小时**（TREAD OFF 的 F3 略慢，预计 +10–20%）。
- 显存：与 M6 同一配置族，M6 峰值 16.3GB；TREAD 只影响计算路由不改形状，预计峰值不变或略升。
- 磁盘：每格 checkpoint 约 0.6GB，新增 < 3GB，余量充足。
- **探针**：链式脚本先跑 F3probe（TREAD=0、1 epoch=30 步、`timeout 900`）验证 124 帧下 TREAD=0 不 OOM。探针通过才跑 F3；未通过则 F3 记为 not_feasible，只出 F1/F2 的单变量结论（clean-end），并把"TREAD=0 在 124 帧不可行"写入实验记录。

## 4. 评测协议（与 full 矩阵同口径）

- 渲染：`render_cell_eval.py`，冻结采样 turbo v4 EMA / 6 步 / strength 0.75 / CFG 1.0 / seed 42，preview worker 实际产出 12 帧 jpg，`assemble_mp4` 组装 24fps mp4。
- **缺陷修复（本轮前置）**：旧版 `assemble_mp4` 把每帧写两次（render_cell_eval.py:53-54、render_base_eval.py:50-52），导致 12 帧预览被写成 24 帧、动作半速播放。已改为每帧写一次；存量 mp4（BASE + M1–M6）用新脚本 `reassemble_eval_mp4.py` 从 `.clip` 帧目录重编（纯 CPU，旧 mp4 移入 `<cell>/mp4-dup-backup/` 不删除），manifest 记录 `reassembled` 元数据。
- 评分：`clip_prompt_adherence.py`（本地 CLIP vit-base-patch32，HF_HUB_OFFLINE，采 4 帧）。mp4 修正后重跑一遍存量评分，旧 `clip_scores.json` 先备份为 `clip_scores.json.dupfix`，新旧两版并排记录，确认半速帧是否曾拉低分数。
- 汇总：`summarize_ab.py --cells M6 F1 F2 F3 --anchor M6` 出对比表（mean self-cosine、best_is_self、相对 M6 的 delta）。
- 人工盲评：mp4 修正后用 `blind_shuffle.py --cells M6 F1 F2 F3 --base BASE/manifest.json` 重新生成定稿轮素材（旧六格素材保留作对照）。R1 遵循度 A/B（BASE vs 各格）、R2 格间质量排序、R3 域内概念召回。`blind_map.json` 打分前不得泄露。

## 5. 判定标准

- F2 与 M6 同配置，两者 CLIP 差值作为"同配置复训噪声地板"。若 |F2 − M6| ≈ 0.005（与六格极差同量级），则 F1/F3 与 M6 的差值只有大于该地板才可解释为变量效应；否则记"差异在噪声内，不下结论"。
- clean-end 效应 = mean(F1) − mean(M6)（同 TREAD ON）；TREAD 效应 = mean(F3) − mean(F1)（同 clean-end 8）或 mean(M6) − mean(F2)（同 clean-end 60）。两个估计互相印证。
- 速度维另出：F3（TREAD OFF）vs F1（TREAD ON）的 s/step 对比，量化 TREAD 的训练加速比（docs/research/16 统一口径：取第 6–30 步中位数）。

## 6. 产物与留痕

- 训练产物：product `/mnt/vdb/fizgig/outputs/{F1,F2,F3}-sunset.safetensors`（+ probe-f3-tread-off）。
- 渲染/评分：`/mnt/vdb/fizgig/eval/clips/{F1,F2,F3}/`（manifest.json + mp4 + clip_scores.json）。
- 日志：`/mnt/vdb/fizgig/matrix-{F1,F2,F3}.log`、`/mnt/vdb/fizgig/eval/ab-chain.log`。
- 结论：完成后追加到 `docs/experiments/stage2-matrix-results.md`（新节"第三维定稿轮"）并同步 AGENTS.md 资产表。
- 脚本落位：`docs/development/eval/{train_ab_cell.sh,summarize_ab.py,reassemble_eval_mp4.py}`；链式编排 `.drafts/dev4090/chain_ab.sh`（部署到 product 后执行）。

## 7. 风险与回退

| 风险 | 概率 | 处理 |
|---|---|---|
| TREAD=0 @124f OOM | 低（M6 峰值 16.3GB，TREAD 不改形状） | 900s 探针先行；OOM 则 F3 记 not_feasible，结论降级为单变量 |
| 210 步后 F1/F2/F3 仍无显著差 | 中（六格已显示预算内变量效应小） | 按 §5 判定标准如实记录"噪声地板内"，这本身就是定稿结论；下一步转 research/15 #6-#8 |
| 渲染 mp4 仍有帧数异常 | 低 | manifest 的 frames/src_frames 双重校验，异常格重渲 |
| product 中途断连 | 低 | nohup 后台 + 日志落盘，断连不丢进度；resume 靠 TRAIN_DONE 标记 |

## 8. 批准清单（开跑前需用户确认）

1. 批准在 product 上启动约 4–5 小时的 GPU 训练（F1→F2→F3 串行，含 15 分钟探针）。
2. 同意重编存量 mp4（半速帧缺陷修复，旧文件移入 mp4-dup-backup 不删除）并重跑存量 CLIP 评分。
3. 同意重新生成定稿轮盲评素材（旧素材保留，不覆盖）。
