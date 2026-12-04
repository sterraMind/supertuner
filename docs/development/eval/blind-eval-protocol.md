# H3 视频 LoRA — 人工盲评协议（阶段 2）

用途：在 CLIPScore（自动、弱信号）与 VBench 6 维（质量、无遵循度）之外，提供一个可复现、能区分矩阵格的人工评测。核心是**同 prompt 同 seed 成对比较**，不看绝对分，看格间相对差。

## 为什么需要盲评

- CLIP 的 `self_cosine` 绝对值对视频帧偏低（M1 mean 0.3246），只有格间相对差可信。
- VBench 6 维全是质量维，没有一个直接测「听不听 prompt」（详见 docs/research/15）。
- 训练数据全是 sunset 单概念，域外 prompt（人物/动作/风格）能否保持基础能力，只有人眼能快速判断。

## 评测对象

6 个矩阵格，每格 13 条冻结 prompt（docs/development/eval/prompts/video_eval_h3_v1.json），采样配置全局冻结（turbo v4 EMA / 6 步 / strength 0.75 / CFG 1.0 / 22 帧 / seed 42）：

| cell | 帧 | 数据段数 | 目的 |
|---|---|---|---|
| M1 | 73 | 3 | 少样本基线 |
| M2 | 73 | 9 | 数据量中档 |
| M3 | 73 | 30 | 数据量高档 |
| M4 | 124 | 3 | 长帧少样本 |
| M5 | 124 | 9 | 长帧中档 |
| M6 | 124 | 30 | 长帧高档 |

每格的 mp4 在 product:`/mnt/vdb/fizgig/eval/clips/M{1..6}/`，本机同步副本在 `out/h3-matrix/M{1..6}/`。

## 三轮盲评

### 轮 1：遵循度 A/B（最重要）

问题：LoRA 是否让模型更听 prompt？

- 每格每个 prompt，成对生成两段视频：`scale=0`（base，无 LoRA）与 `scale=1`（挂 LoRA），同 seed 同采样配置。
- 成对随机左右（A/B 顺序用固定 seed 打乱，记录映射表），评审人不知道哪段是 base。
- 评审问题（三选一）：「哪段更符合文字描述？」A / B / 一样。
- 记录 `adherence_win_rate = 挂LoRA胜出对数 / 有效对数`，按格与按 prompt 类别分别统计。

### 轮 2：格间质量排序

问题：哪一格画质/运动最好？

- 对同一条 prompt（每类抽 1 条，共 13 条），把 6 格的输出打乱顺序编号 1-6（不标 cell id）。
- 评审人按 3 个维度各打 1-5 分：
  - **画质**：清晰度、伪影、色彩自然度
  - **运动**：流畅度、有无突变/闪烁
  - **遵循**：画面是否出现 prompt 里的关键元素（expected_attributes 逐条核对）
- 统计每格 3 维均分 + 总分排序，与 CLIP self_cosine 排序对照（一致性检验）。

### 轮 3：概念召回（域内）

问题：sunset LoRA 是否把「sunset」概念焊进 trigger？

- 用 2 条域内 sunset prompt（in_domain_sunset_01/02），对每格生成视频。
- 评审问题：「是否出现日落暖光/水面/天空等 sunset 特征？」0/1。
- 若高档格（30 段）召回率反而低于低档（3 段），说明过训洗掉概念（docs/research/15 的 HF#27 现象）。

## 打乱与映射（保证盲评不泄漏）

- 用固定 seed（如 20261129）调用 `docs/development/eval/blind_shuffle.py` 生成映射表 `blind_map.json`：`<匿名编号> -> <cell/prompt/scale>`。
- 映射表评审结束后才公开；评审人只看匿名 mp4 与评分表。
- 文件名统一改 `A.mp4`/`B.mp4`（轮1）、`1.mp4`..`6.mp4`（轮2），去掉 cell id 与 scale 字样。

## 评分表

每轮一张 CSV，模板见 `docs/development/eval/blind_score_template.csv`：

- 轮1：`pair_id,prompt_id,choice(A/B/tie),reviewer,notes`
- 轮2：`prompt_id,anon_id,quality,motion,adherence,reviewer,notes`
- 轮3：`prompt_id,cell,sunset_present(0/1),reviewer,notes`

## 验收阈值（用于判断「超过市面训练器」）

> 说明：社区无 24GB H3 视频 LoRA 的公开盲评数字，阈值是我们自己的相对目标，不宣称对标某个具体竞品。

- 轮1：最佳格 adherence_win_rate ≥ 0.75（挂 LoRA 明显更听 prompt）。
- 轮2：最佳格总分显著高于 M1 基线（至少 +2 分/15），且与 CLIP self_cosine 排序 Spearman ≥ 0.6。
- 轮3：高档格（M3/M6）概念召回不低于低档（M1/M4），否则判为过训并回退步数。
- 速度维（不盲评）：s/step 取第 6-30 步中位数（docs/research/16 §6），124 帧格应 < 20 s/step，否则不满足「速度优化」目标。

## 产物路径

- 匿名 mp4：`out/h3-matrix/blind/round{1,2,3}/`
- 映射表：`out/h3-matrix/blind/blind_map.json`（评审结束前不提交）
- 评分表：`out/h3-matrix/blind/round{1,2,3}/scores.csv`
- 汇总结论：`docs/experiments/stage2-blind-eval.md`

## 状态

- [x] 协议定稿（2026-11-29）
- [x] 6 格渲染完成（chain_matrix.sh，2026-11-30）
- [x] 轮1/2/3 素材生成（blind_shuffle.py，2026-12-01）
  - 定稿轮比对范围：M6 / F1 / F2 / F3 四格（不是旧六格）。
  - 素材路径：product `/mnt/vdb/fizgig/eval/blind_final/`，本机副本 `out/h3-matrix/blind_final/`。
  - 轮1=52 对（13 prompt×4 格，base vs LoRA，A/B 打乱）；轮2=13 prompt（四格混排 1–4）；轮3=2 条域内 sunset。
  - 映射表 `blind_map.json` 评审结束后才公开，打分前不得泄露。
  - 本机评分页 `out/h3-matrix/blind_final/index.html`：三轮视频 A/B 与打分控件，评分存浏览器 localStorage，可导出 CSV。
- [ ] 人工评审执行（评分页已就绪，待评审人打分）
- [ ] 汇总结论落盘（评分完成后跑 blind_eval_stats.py）
