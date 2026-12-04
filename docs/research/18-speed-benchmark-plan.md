# 训练速度维同条件对照方案

**作者**：speed-research 子代理  
**日期**：2026-11-30  
**版本**：v1.0

---

## 问题描述

SuperTuner 阶段 2 的目标之一是 H3 视频 LoRA 训练的速度超过市面所有训练器。当前只有本训练器（Fizgig 驱动 H3，product 机 RTX 4090 24GB）在单卡上的绝对单步耗时，没有与其他训练器的同条件对照：

| 帧数 | 数据量（段） | 单步耗时 s/step（第 6-30 步中位数） | 峰值显存 |
|------|--------------|--------------------------------------|----------|
| 73   | 3/9/30       | 12.21 / 12.29 / 12.21                | 11.7-11.8 GB |
| 124  | 3/9/30       | 23.12 / 23.29 / 23.12                | 16.3 GB |

（数据来源：docs/experiments/stage2-matrix-results.md 六格速度表；配置为 rank32/alpha32、batch 1、800x448、nf4+swap40 自动规划、TREAD ON、de-distill adapter v3 固定 ON、每格 200 步。）

要支撑「速度超过市面训练器」的主张，必须在同一张卡、同一份数据、相同训练配置下对标 musubi-tuner、ai-toolkit 等公开训练器。本方案首先查清公开训练器对 H3（MiniMax H3）的支持情况，再给出可行的对照评测方案。

---

## 检索来源（真实打开过的 URL）

以下每条都是本次调研真实打开并读到正文的链接；读不到正文的（如 Reddit 帖）单独标注。

1. musubi-tuner README 与架构文档清单 - https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/README.md - 架构文档列表中明确包含 Minimax H3 与 Minimax H3 单帧两个文档页。
2. musubi-tuner H3 训练文档 - https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/docs/minimax_h3.md - musubi 支持 H3 的 T2VA、FL2VA、Ref2VA 视频 LoRA 训练，支持 pruned BF16 与 ConvRot INT8 基座，24GB 卡需配合块交换。
3. ai-toolkit README（Video 段）- https://raw.githubusercontent.com/ostris/ai-toolkit/main/README.md - 视频训练列表包含 MiniMaxAI/H3 与 H3 Ref2V。
4. kohya-ss/sd-scripts README - https://raw.githubusercontent.com/kohya-ss/sd-scripts/main/README.md - 仅支持图像模型（SD1.x/2.x、SDXL、SD3、FLUX.1、LUMINA、HunyuanImage-2.1、Anima、MOSS-Image），不支持任何视频模型。
5. Unsloth H3 文档 - https://unsloth.ai/docs/models/minimax-h3.md - H3 LoRA 训练 400 步约 36 分钟（约 5.4 s/step），RTX PRO 6000 96GB，峰值 49.7GB 显存，推荐 80GB 以上。
6. stuubzzz.studio H3 训练博客 - https://stuubzzz.studio/blog/train-minimax-h3-character-lora-ai-toolkit - ai-toolkit 0.13.23 在 RTX 5090 32GB 上训练 H3（minimax_h3_ref2va、rank16、Training Adapter、80% 层卸载），29 条 3 秒片段，4000 步约 15 GPU 小时，11.5-14.5 s/step，约 26GB 显存。
7. musubi-tuner issue #122 - https://github.com/kohya-ss/musubi-tuner/issues/122 - Wan2.1-1.3B T2V 在 4090 24GB 上 832x480x81 帧约 13 s/step（bf16+fp8_base、rank32）；报告者自述当时挂了 pytorch profiler，数字只能作量级参考。
8. civitai WAN2.1 LoRA 训练笔记 - https://civitai.com/articles/12980/wan21-lora-training-note - 24GB 显存训 Wan2.1-1.3B T2V 绰绰有余；14B 需约 36 个块的 CPU 交换，速度慢 5-10 倍。

未读到的来源（标注原因）：

- Reddit 帖 https://www.reddit.com/r/StableDiffusion/comments/1vxiw4d/（H3 LoRA on ai-toolkit，RTX 4090 + 64GB RAM）- reddit、old.reddit、r.jina.ai 三条路径均被网络策略拦截（403），本次未读到正文。「约 6.0 s/step」的数字来自 docs/research/16 汇总表对原帖的转述（作者自述），不能直接复核。
- AviadDahan/H3-Trainer、malcolmamal/maltrainer、ByteDance-Seed/VeOmni 的 H3 文档页：搜索索引中可见仓库与文档存在，正文未成功打开（README 或文档路径 404），只能确认仓库存在，不作为支持结论依据。

---

## 公开工具 H3 支持情况结论

| 训练器 | 是否支持 H3 | 依据 | 说明 |
|--------|------------|------|------|
| musubi-tuner（kohya-ss） | 支持 | 官方 README 文档清单含 Minimax H3 与 H3 单帧；docs/minimax_h3.md 正文 | 支持 T2VA/FL2VA/Ref2VA 视频 LoRA 训练；支持 pruned BF16（约 40GB）与 pruned ConvRot INT8（约 21GB）基座；24GB 卡需 --blocks_to_swap（最多 48/50 块）+ 文本编码器 --text_encoder_blocks_to_swap 50；训练适配器（de-distill）需 BF16 源 + --convrot_int8 |
| ai-toolkit（ostris） | 支持 | 官方 README Video 段列 MiniMaxAI/H3 与 H3 Ref2V；仓库内含 extensions_built_in/diffusion_models/minimax_h3/ 实现 | 社区实测可跑（stuubzzz 博客、Reddit 帖），5090 32GB + 大内存主机约 12 s/step |
| Unsloth | 支持 | 官方文档页 https://unsloth.ai/docs/models/minimax-h3.md | 桌面端 + 终端训练 H3 LoRA；官方基准在 RTX PRO 6000 96GB 上 400 步约 36 分钟（约 5.4 s/step），峰值 49.7GB，推荐 80GB 以上显存 |
| kohya-ss/sd-scripts | 不支持 | 官方 README Supported Models 段 | 纯图像训练脚本（SD1.x/2.x/SDXL/SD3/FLUX.1/LUMINA/HunyuanImage-2.1/Anima/MOSS-Image），无任何视频模型，无 H3 |
| 搜索索引中另见 | 存疑 | 搜索摘要 | AviadDahan/H3-Trainer、malcolmamal/maltrainer、ByteDance-Seed/VeOmni 均有 H3 相关文档或代码，但正文未打开验证；VeOmni 的 H3 示例面向 Ascend NPU，与 4090 对照无关 |

结论：任务书前提「公开训练器大多不支持 H3」与检索结果不符。截至本次检索，musubi-tuner、ai-toolkit、Unsloth 三个公开工具都已支持 H3 视频 LoRA 训练，其中 musubi-tuner 与 ai-toolkit 都支持 24GB 级别的消费卡训练（靠块交换/层卸载）。严格同条件对照因此可行。

---

## 量级参照（公开数字，注明出处）

以下公开数字与本项目条件（4090 24GB、H3、rank32、73 帧、0.36MP）不完全相同，只能作量级参照，不能当同条件结论：

| 来源 | 模型 | 卡 | 帧数/分辨率 | 配置要点 | s/step | 与本项目差异 |
|------|------|-----|--------------|----------|--------|--------------|
| musubi issue #122（2025-03） | Wan2.1-1.3B T2V | 4090 24GB | 81 帧 832x480 | bf16+fp8_base、rank32、adamw8bit | 约 13（自述，挂了 profiler 需打折） | 模型与帧数不同；Wan 1.3B 远小于 H3 33B，帧数与 H3 73 帧接近 |
| stuubzzz 博客（2026-11） | H3 | RTX 5090 32GB | 3 秒片段（约 73 帧） | rank16、80% 层卸载、Training Adapter、96GB 内存 | 11.5-14.5（约 12） | 卡不同（5090 vs 4090）、rank 不同（16 vs 32）、分辨率未写明 |
| Reddit 帖 1vxiw4d（转述） | H3 | 4090 24GB + 64GB RAM | 未写明 | 作者自述 | 约 6.0（docs/research/16 转述，原帖被拦无法复核） | 分辨率/帧数/rank 不明，置信度最低 |
| Unsloth 文档 | H3 | RTX PRO 6000 96GB | 未写明（默认 864x480、5.2 秒） | bf16 原版权重 | 约 5.4（36 分钟/400 步） | 卡与显存完全不同，只说明 H3 LoRA 训练本身的速度量级 |
| 本项目（docs/experiments/stage2-matrix-results.md） | H3 | 4090 24GB | 73 帧 / 124 帧，800x448 | rank32、nf4+swap40 自动、TREAD ON | 12.2（73 帧）/ 23.1（124 帧） | 本训练器 |

量级判断：在 73 帧这一档，本项目 4090 上 12.2 s/step 与公开社区数字（5090 上 ai-toolkit 约 12 s/step、4090 自述约 6 s/step）处于同一量级；124 帧档因帧数接近翻倍到 23.1 s/step，属正常增长。目前没有任何公开数字能在同卡同配置下证明本训练器更快，也没有证明更慢。

评测口径（沿用 docs/research/16 第 6 节）：s/step 取第 6-30 步的中位数，预热与缓存单独计时不计入；峰值显存用 nvidia-smi 5 秒采样峰值与 torch.cuda.max_memory_allocated 两法互证；rank、序列长度（帧数/分辨率）、batch、精度、卸载配置写进表头，控制变量不一致时不得直接比数。

---

## 推荐评测方案

### 方案 A：本训练器自比（最低成本，不装别家工具）

在 product 机上整理本训练器（Fizgig）在不同配置下的绝对速度：rank16 对 rank32、73 帧对 124 帧、块交换策略不同（swap40 固定 vs 其他）、TREAD 开对关（仅 124 帧档可测，73 帧档 24GB 卡无余量）。产出配置-速度敏感性表，说明哪些配置更快。此方案只能回答「本训练器内部哪个配置快」，不能支撑「超过市面训练器」的结论。

### 方案 B：musubi-tuner 严格同条件对照（推荐）

musubi-tuner 已确认支持 H3 且与本项目使用同一权重体系（Comfy-Org 发布的 pruned BF16 / pruned ConvRot INT8 基座、同一 24fps/17n+5 帧契约），是目前做严格同条件对照的最佳候选。做法：

1. 在 product 机（4090 24GB）上装 musubi-tuner（git clone + pip install，torch 2.6+ 即可，现有 venv 的 torch 2.15 满足）；
2. 用同一份 sunset 数据（9 段 x 73 帧、800x448 或 musubi 要求 32 倍数下的等价分辨率）、同 200 步、batch 1；
3. 基座选 pruned ConvRot INT8（约 21GB），配 --blocks_to_swap 使峰值低于 24GB，文本编码器用 ConvRot INT8 版 + --text_encoder_blocks_to_swap 50；rank 设 32 对齐本项目；
4. 记录 s/step（第 6-30 步中位数）与峰值显存；
5. 与本项目 M1 格（73 帧、12.2 s/step、11.7GB）逐项对照，差异归因写清楚（de-distill 处理方式不同：Fizgig 固定 ON 内置适配器 vs musubi 需 BF16 源合并适配器或改用 guidance loss）。

必须如实标注的不可完全对齐项：Fizgig 的 de-distill adapter v3 为 kind=fixed 无开关，musubi 的 training adapter 需 BF16 源权重合并（或改用 guidance loss，步时约 1.5 倍）；两者量化方案（Fizgig nf4+swap40 自动规划 vs musubi INT8+CPU 块交换）不同，显存路径不同。因此这是「同卡、同数据、同模型权重族」下的训练器对照，不是逐字节同配置。

### 方案 C：跨模型量级对照（补充，不替代 B）

同一张 4090 上，本训练器训 H3 的 s/step 与公开训练器训 Wan2.1-1.3B / HunyuanVideo 的公开 s/step 做量级比较。明确标注：模型架构、参数量、帧数、分辨率全部不同，仅作「同卡上不同规模模型」的量级参考，不能推出 H3 维度的胜负。

### 选择理由

推荐主做方案 B、辅以方案 A 的自比表，方案 C 只在需要对外展示时附一节。理由：方案 B 是目前唯一能做 H3 同条件对照的路径（公开工具已支持 H3），成本只是装一个训练器加两次 200 步训练（约 2 x 200 x 12 秒 约 80 分钟 GPU 时间）；方案 A 只能做内部敏感性，不能回答「超过市面训练器」；方案 C 跨模型比较说服力最弱，只作量级参考。

---

## 若做 B 需要的前置

1. product 机 GPU 空闲（AGENTS.md 快照：空闲 442MiB），磁盘 /mnt/vdb 余 55GB：musubi 仓库约 1-2GB + pruned INT8 基座约 21GB（若已有则免下载）+ ConvRot INT8 文本编码器约 25GB，若权重不重复下载则磁盘够；若需从 Comfy-Org 下载全套约 50GB，需先清出空间。
2. 网络：product 直连 hf-mirror（不要配代理），Comfy-Org/minimax_h3 权重经 hf-mirror 可下。
3. 依赖：musubi 要求 Python 3.10+、torch 2.6+、triton（Windows 无 triton 时 INT8 融合核走慢速反量化回退，显存节省不变但步时变慢，需如实记录）；product 是 Ubuntu，triton 可装。
4. 缓存：musubi 需先跑 VAE latent 缓存与文本编码器缓存，缓存时间单独记录不计入 s/step。
5. 数据：sunset 9 段 x 73 帧 mp4 已在 product 上（docs/experiments/stage2-matrix-results.md 同款），直接复用。
6. 对照格：先跑 73 帧 200 步一格即可得出结论方向；若需要 124 帧档再排第二格（预计单格约 1.3 小时 GPU 时间）。

---

## 诚实结论（能否宣称速度超过市面训练器）

不能。依据：

1. 现有数据全部是本训练器（Fizgig + H3，4090）的绝对单步耗时，没有任何一次与公开训练器在同一张卡、同一份数据、同一步数下跑过对照。
2. 公开量级数字（5090 上 ai-toolkit 约 12 s/step、4090 自述约 6 s/step、Unsloth 96GB 卡约 5.4 s/step）与本项目 12.2 s/step（73 帧、4090）处于同一量级，方向未定：既没有证据证明更快，也没有证据证明更慢；其中 4090 自述约 6 s/step 的 Reddit 帖无法复核，不能作为依据。
3. 在方案 B 的对照实验完成并归档之前，项目文档与对外表述只能写「H3 视频 LoRA 在单张 4090 上可训，速度处于公开社区数字的同一量级」，不能写「速度超过市面所有训练器」。

---

## 待用户决策

1. 是否批准在 product 机上安装 musubi-tuner 并执行方案 B 的 73 帧 200 步对照（预计占用 GPU 约 1.5-2 小时、磁盘增量取决于是否新下载权重）？
2. 对照的 de-distill 方式选哪种：musubi training adapter（需下载 pruned BF16 源权重约 40GB 做合并）还是 guidance loss（步时约 1.5 倍但直接吃 INT8 基座）？前者显存增量更大、更接近本项目内置适配器的语义；后者省权重但步时口径与本项目不可直接比。
3. 是否需要同时跑 ai-toolkit 作第二个对照（成本再加一个安装与一次训练，但覆盖社区最活跃的 H3 训练器）？

---

## 变更记录

| 版本 | 日期 | 作者 | 变更 |
|------|------|------|------|
| v1.0 | 2026-11-30 | speed-research 子代理 | 初版：检索确认 musubi-tuner/ai-toolkit/Unsloth 均支持 H3，推翻「公开工具不支持 H3」的初始前提；给出方案 B（musubi 同条件对照）推荐与前置条件 |