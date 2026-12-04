# 阶段 2 执行计划：H3 视频 LoRA full 单变量矩阵 + 评测闭环

- 版本：v1.0（2026-11-29）
- 状态：执行中（数据子集与调研代理并行）
- 目标（用户 m11685 原话）：「我要 Minimax H3 训练，并且比现在市面上所有训练器都牛逼。提示词遵循度、质量、速度优化。方案参考各路资料」
- 主线机器：`ssh product`（RTX 4090 24GB，主力）；VBench 在 `ssh dev4090`（WSL）
- 上游依据：AGENTS.md 阶段 2、docs/reviews/02、docs/research/14（首跑）、docs/research/12/13

---

## 1. 目标的可量化定义

「比市面所有训练器牛」必须落到数字，否则无法验收。三个维度各自定义指标、基线、目标：

| 维度 | 指标 | 首跑基线（sunset-v1） | 阶段 2 目标 | 测量方式 |
|---|---|---|---|---|
| 提示词遵循度 | CLIP 文本-帧相似度（cosine，0–1）+ expected_attributes 命中率 | 未测（首跑只有固定 sunset prompt） | 相对 base 提升且 ≥ 社区公开 LoRA 对照 | product 上 transformers CLIPModel，冻结 prompt 集逐条算 |
| 画质 | VBench 6 技术维（subject/bg consistency、motion smoothness、dynamic degree、aesthetic、imaging quality） | 未测 | 6 维均分 ≥ 首跑，且动态度/一致性不退步 | dev4090 VBench 0.1.5，evaluate() 读 json |
| 速度 | s/step（训练）+ s/条（独立渲染 22 帧 clip） | 11.85 s/step；149.8 s/条（768×1376 22 帧） | 单格 200 步总时长与 s/条可复现、可横向比较 | 训练日志 `11.8s/step` 行 + preview worker `*.done.json.seconds` |

说明：速度维度的「超过市面所有训练器」不可信——12 号调研已指出 24GB int8 视频 s/step 无公开直接数字，且不同训练器/精度/帧数不可比。因此速度目标改为「同一数据集、同一规格下可复现、可横向比较，并给出相对本基线的加速比」。

---

## 2. 矩阵设计（full：6 格）

固定变量（所有格一致，避免混淆单变量）：
- 底座：H3 pruned int8 convrot（fl2va）
- 训练适配器：de-distill v3 强制 ON（Fizgig `kind=fixed`，无法关闭）
- LoRA：rank 32 / alpha 32
- 优化器/学习率：首跑 adamw lr 1e-4 基线；docs/research/15 建议 adamw 是全精度单项最大收益、保持 1e-4（automagic3 起点 1e-6 放定稿轮 A/B）
- 注意力/编译：保持首跑默认（未测的后端切换不进 full 矩阵，避免变量污染）；`--compile_blocks auto` 作为定稿轮加速项（INT8 稳态约 2×、预热约 90s，docs/research/16）
- 分辨率：短边 768（竖屏 768×1376 或横屏 1376×768），缓存期超显存档自动降 800×448（首跑已发生 6/9 段）
- 步数：每格 200 步（首跑 18 步只验证链路，不足以看质量趋势）。**Fizgig 只有 `--max_train_epochs`、没有 `--max_train_steps`（train.py:3456），必须按段数换算**：3 段→67 epochs、9 段→23 epochs、30 段→7 epochs（每 epoch = 段数 步，batch=1/num_repeats=1）。用 `--save_every_n_epochs` 控制检查点密度。
- 精度/换块：`--blocks_to_swap -1`（Auto，让规划器选，首跑已证明手写 0 会 OOM）
- seed：42
- 内容：Pexels sunset 主题（单一概念，便于比较提示词遵循度）

单变量（两维正交）：

| 格 | 帧数 | 数据段数 | 备注 |
|---|---|---|---|
| M1 | 73 | 3 | 最小数据、低帧数 |
| M2 | 73 | 9 | 首跑规模 |
| M3 | 73 | 30 | 数据上限 |
| M4 | 124 | 3 | 高帧数、小数据 |
| M5 | 124 | 9 | 中档 |
| M6 | 124 | 30 | 高帧数、大数据（预计最慢，11.7GB→?，需先测 10 步峰值） |

每格训练前先跑 10 步测速/测峰值，若 124 帧 30 段峰值超 22GB 或 30s/step，降级该格到 90 帧（17×5+5，合法）并记录。

训练脚本统一形式（product，工作目录 `/mnt/vdb/fizgig/repo`）：

```
venv/bin/python -m fizgig.families.train \
  --family minimax \
  --dit /mnt/vdb/fizgig/repo/user_data/models/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors \
  --vae /mnt/vdb/fizgig/repo/user_data/models/vae/minimax_h3_video_vae_int8_convrot.safetensors \
  --text_encoder /mnt/vdb/fizgig/repo/user_data/models/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors \
  --dataset_config /mnt/vdb/fizgig/datasets/<档>/dataset.toml \
  --output_dir /mnt/vdb/fizgig/outputs --output_name <格名> \
  --precision auto --blocks_to_swap -1 --max_train_epochs <按段数换算> --save_every_n_epochs <epochs/4> --seed 42
```

`--max_train_steps` 在 Fizgig 不存在（已核实 train.py parser：3427 network_dim、3454 network_alpha、3455 learning_rate、3456 max_train_epochs、3464 seed、3578 lr_warmup_steps）。步数只能靠 epochs × 段数换算，验收时从日志 `step=N` 回读实际步数。

---

## 3. 评测协议

### 3.1 提示词遵循度（CLIP 文本-帧相似度）

- 环境：product venv 已有 transformers + CLIPModel（已验证加载成功，投影维度 512）。权重不能用 transformers 的 hf-mirror 在线拉（会报 `couldn't connect to hf-mirror.com`），已用 curl 直下 7 个文件到 `/mnt/vdb/fizgig/repo/user_data/clip/openai_clip_vit_base_patch32/`（config/tokenizer/vocab/merges/preprocessor + `pytorch_model.bin` 605MB；注意这个 repo 没有 safetensors 权重，只有 bin），加载时用 `HF_HUB_OFFLINE=1 ... from_pretrained('<本地路径>', local_files_only=True)`。
- prompt 集：docs/development/eval/prompts/video_eval_h3_v1.json（13 条：2 条域内 sunset + 11 条域外通用，73 帧/768×1376/24fps，采样配置全局冻结 turbo v4 EMA/8 步/强度1.0/CFG1.0/Euler/simple）。每条 prompt 生成一段独立 clip（不复用训练数据）。CLIP 评测脚本 docs/development/eval/clip_prompt_adherence.py 已在 product 冒烟通过（读 4 帧算 cosine）。
- 算法：对每条 clip 取均匀采样的 N 帧（建议 4 帧），用 CLIP 图像编码器取 embedding 求均值，与文本 embedding 算 cosine；对 expected_attributes 用简单关键词命中（attribute 字符串出现在 prompt 且 CLIP 相似度高于阈值）。
- 对照：base（同 prompt 无 LoRA）vs LoRA（scale 0.7 与 1.0 两档，首跑已知强度影响颜色召回）；报告差值。
- 局限：CLIP 是图像-文本模型，对时序不敏感，只作为「文本-画面内容匹配」的代理指标，必须与人工盲评一起看。

### 3.2 画质（VBench 6 技术维）

- 环境：dev4090 WSL `~/vbench-eval/`（6 维已跑通）。
- 流程：product 出片 → tar 打包 → scp 到 dev4090 → `VBench(device='cuda', full_info_dir=..., output_path=...)` + `evaluate(dimension_list=[6 dims], mode='custom_input')` → 读 `smoke_final_eval_results.json`（`evaluate()` 返回 None）。
- 结果回填到矩阵表，跨格比较同一 prompt 的 6 维分数。
- 注意：首跑 24 帧 clip（帧数 ≠ 17n+5 的训练规格，是预览组装），VBench 对 24 帧能算；若某维对短片不稳定，记录为「样本不足」。

### 3.3 速度

- 训练：从日志提 `11.8s/step` 与 `peak VRAM`，每格记 10 步测速与 200 步总和。
- 统一口径（docs/research/16 §6）：s/step 取优化步第 6–30 步中位数（排除第 1–5 步预热）；**预热秒数与缓存秒数单列，不并入 s/step**；峰值同时记 nvidia-smi 每 5 秒采样最大值与 torch.cuda.max_memory_allocated；每格按 A/B/B/A 交错跑两次取均值（消除机器波动）；固定帧数/分辨率/rank/段数/步数/适配器 ON/TREAD ON/检查点 ON/反向 bf16。
- 推理：preview worker `*.done.json.seconds`；首跑 149.8s/条（768×1376 22 帧，int8）。
- 加速比口径：相对本基线（sunset-v1），不是社区数字。

### 3.4 人工盲评

- 6 格 × 每条 prompt 出片后，与 base 与社区参考两两配对，随机左右，评分员对 expected_attributes 逐条 0/1，算 adherence rate 与 Krippendorff alpha。
- 在矩阵全部出片后统一做，避免边训边评引入记忆偏差。

---

## 4. 执行流程（每格 5 步）

1. 数据就绪（h3-matrix-data 代理产出）：确认 `<档>/dataset.toml` + cache 目录 + 24fps/17n+5/32 倍数断言。
2. 10 步试跑：确认 s/step、峰值显存、无 ClipRejected；124 帧高档特别关注 OOM。
3. 正式 200 步：nohup 后台跑，日志落 `/mnt/vdb/fizgig/train-<格>.log`，stdout 用 `tee`。
4. 出片：独立 preview worker（不是训练器内置预览）+ 自组 mp4（imageio_ffmpeg，24fps）；产物命名 `<格>-clip_24fps.mp4`。
5. 评测：CLIP（product）→ VBench（dev4090）→ 结果写入 `docs/experiments/stage2-matrix-results.md`。

---

## 5. 产物与留痕

- 训练产物：product `/mnt/vdb/fizgig/outputs/<格>.safetensors` + 本机 `out/h3-matrix/<格>/`（tar 传输）。
- 视频产物：`out/h3-matrix/<格>/<格>-clip_24fps.mp4` + 帧目录。
- 评测结果：`docs/experiments/stage2-matrix-results.md`（表格：格 / 步数 / 峰值 / s/step / CLIP / VBench 6 维 / 盲评 adherence）。
- 脚本：可复用脚本落 `docs/development/eval/` 或 `experiments/h3-matrix/`，不堆仓库根目录。
- 每个实验写清底座、机器、产物路径（AGENTS.md 硬约束 6）。

---

## 6. 待调研回填的开放项

- docs/research/15（h3-quality-research）：**已交付**。Top-10 建议确定第三维只挂 2 个——#4 clean-end（`lownoise_pct=60` vs `8`）、#5 TREAD（ON vs OFF，仅 124 帧格专测），零/低显存代价、与帧数和数据量正交；block 20-49 vs 6-49、rank 16 vs 32、optimizer automagic3 vs adamw 放定稿轮独立 A/B。评测配置全局冻结（turbo v4 EMA/8 步/强度 1.0/CFG 1.0/Euler/simple，trigger 只写一处）；步数协议：full 矩阵 200 步做方向筛查，定稿轮按数据量放大（3 段≈500 / 9 段≈1500 / 30 段≈3000 步）。
- docs/research/16（h3-speed-research）：✅ 已交付（185 行，可落地加速清单 15 项）。速度口径已按 §6 回填到 3.3 节（中位数/A-B-B-A/预热缓存单列）；首跑 `--blocks_to_swap -1` 单向 H2D 是已合入最优路径；`--compile_blocks auto`（INT8 稳态约 2×、预热 90s）放定稿轮加速项，不进 full 矩阵。
- docs/development/h3-matrix-datasets.md（h3-matrix-data）：三档数据与缓存是否 ready。
- 上述三者落地后，更新本计划第 2 节的固定变量与第 3 节的评测阈值，再开跑 M1。
