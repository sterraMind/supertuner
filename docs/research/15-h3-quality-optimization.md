# 15 · MiniMax-H3 视频 LoRA 训练质量与提示词遵循度优化方案

- 版本：v0.1（2026-11-29，调研代理 h3-quality-research 产出）
- 服务对象：阶段 2 full 矩阵（帧数 73/124 × 数据量 3/9/30 段，每格 200 步），本文给出矩阵**第三个变量维度**的候选清单与取值
- 出处类型标签：`第一方文档` = Fizgig/musubi/VBench 官方文档或源码；`源码` = 仓库代码/发布说明；`社区实测` = 有跑过实验的公开记录（fal、AcademiaSD、miles、Reddit、HF 讨论）；`推测` = 无公开来源，本文作者推断，必须实测后才能当作结论
- 网络来源优先第一方文档/源码，社区实测按"跑过实验、给得出数字或 A/B 结果"筛选；搜不到的一律写明"未找到"

## 0. 背景与方法

- 现状：product 4090 24GB + Fizgig（本地快照 `.drafts/Fizgig/`，约 v9.x），首跑 sunset 9 段 × 73 帧、rank32/alpha32、lr1e-4、automagic3、de-distill 适配器 v3 固定 ON（`kind=fixed`，CLI 无开关）、TREAD ON，11.85 s/step、峰值 11.7GB（见 [14](14-h3-video-lora-first-run.md)）。
- 方法：exa/research 网络搜索 + 本地 Fizgig 文档逐条核对。Fizgig 文档行号引用格式 `Fizgig:docs/MINIMAX_H3.md:99`，musubi 文档引用 `musubi:docs/minimax_h3.md`。
- 硬约束复核：H3 社区许可禁止用其产出/权重训练非 H3 模型 → **DMD/DMAD 蒸馏路线整体排除**（本文所有建议均为 H3 系内 LoRA 训练）；推理吞吐数字一律不作为训练证据；不内嵌 AGPL/GPL 代码（Fizgig 本身 Apache-2.0，musubi 代码 MIT，TREAD 论文代码 MIT）。
- 许可注意：miles 的 8 卡 t2va SFT 配方属社区实测（非第一方），本文只取其中的超参结论（lr 敏感性、数据质量门槛），不搬其代码。

## 1. 提示词遵循度（prompt adherence）

H3 发布检查点是 CFG 蒸馏的：按普通 flow-matching 目标训 LoRA 会把模型拖出引导空间，表现为视频越训越"洗白"并丢失提示词遵循，图像任务约 50 步内结构性崩坏。musubi 原文："Plain flow training is therefore not offered as a recipe"（`musubi:docs/minimax_h3.md`，`第一方文档`）。因此提示词遵循度不是单一开关，而是一组各自有独立证据的保护手段。

### 1.1 de-distill 训练适配器（基线，已固定 ON）

- 机制：冻结的第三方 LoRA 在每一步训练中以满强度随行，把梯度从"撤销蒸馏"转回"学主体"；预览时关闭、不写入产出 LoRA（`Fizgig:docs/MINIMAX_H3.md:58-62`，`第一方文档`）。
- musubi 三选一里它最便宜：无额外前向、任意精度底座可用，只需 BF16 源（预量化 INT8 件不能合并适配器）（`musubi:docs/minimapax_h3.md` Table A，`第一方文档`；本地核对 `docs/research/12` §3）。
- 社区实测（HF MiniMax-H3 discussion [#88](https://huggingface.co/MiniMaxAI/MiniMax-H3/discussions/88)）：官方确认发布权重是蒸馏的、微调"notoriously not good"，且明说社区 de-distillation adapters / base-preservation losses **都只是近似，没有官方完美解法**——即适配器 ON 是必要不充分条件，其余手段仍然要加。
- 24GB 显存影响：文件约 310MB、无额外前向，可忽略。
- 建议：**保持 ON**。Fizgig 里它是 `kind=fixed`，矩阵做不了 OFF 对照；OFF 对照只能走 musubi 路线（guidance loss 或裸 flow），属于阶段 2 之外的独立实验线。
- 出处：[musubi minimax_h3.md](https://github.com/kohya-ss/musubi-tuner/blob/main/docs/minimax_h3.md)、[HF #88](https://huggingface.co/MiniMaxAI/MiniMax-H3/discussions/88)、`Fizgig:docs/MINIMAX_H3.md:58-62`。

### 1.2 caption dropout（默认 0.05，保持开启）

- 机制：约 5% 的步骤用空 caption 训练，强迫身份/风格进入权重而不是与 caption 词汇绑定，同时保住生成时依赖的无条件行为。Fizgig 原话 "leave it on"（`Fizgig:docs/MINIMAX_H3.md:106`，`第一方文档`）。
- 社区实测（[AcademiaSD LoRAlab H3 仓库](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-MiniMax-H3)）：A/B 中**一个带 dropout 的文件夹胜过两个不带 dropout 的文件夹**；把 dropout 关掉是复现"音色完美、台词胡说"这类提示词遵循崩塌的标准操作。
- 推荐值：0.05（GUI 提供 0.05/0.10 两档，`Fizgig:docs/CLI.md:913`）。24GB 显存影响：空 caption 编码只算一次，无额外显存。
- 出处：[Fizgig CLI.md](https://github.com/shootthesound/Fizgig/blob/main/docs/CLI.md)、[AcademiaSD 仓库](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-MiniMax-H3)（`社区实测`）。

### 1.3 clean-end 比例（Training Structure / `lownoise_pct`）

- 机制：H3 的参考训练排程是 movement-first，干净端（低噪声、人脸与细节学习的区间）只占约 8%；Fizgig 把 LoRA 训练调到 **60%**（"Likeness and Style"），高值偏向细节/相似性/风格，低值偏向构图。`Fizgig:docs/MINIMAX_H3.md:96`、`Fizgig:docs/drivers/STILLS.md:147`（`第一方文档`）。
- 社区实测（Fizgig v8.7.x 发布说明，测的是 MOSS-Image 家族）：模型自带排程下"构图在 epoch 之间大幅跳动"，调高 clean-end 后"清晰、准确、无身体畸形、构图稳定"——该证据来自图像家族，迁移到 H3 属合理推断，**H3 上 60% vs 8% 的 A/B 无公开数据**（`推测` + `源码`）。
- 推荐值：`--family_option lownoise_pct=60`（即默认 Likeness and Style）；`highnoise_lr_pct` 保持 100（`Fizgig:docs/CLI.md:615,629`）。
- 24GB 显存影响：无（只改时间步分布）。
- **可作为矩阵第三维**：60 vs 8 两组，与帧数/数据量正交，成本为零。
- 出处：[Fizgig MINIMAX_H3.md](https://github.com/shootthesound/Fizgig/blob/main/docs/MINIMAX_H3.md)。

### 1.4 TREAD token routing（默认 ON，保持）

- 机制：每个 clip 步骤里随机一半视频 token 在 block 2 离开序列、block 47 原样返回，45/50 个 block 只处理一半 token，clip 步显著变快、显存下降；照片和 clip 静帧永远全量（静帧是锐利身份信号所在）。依据 [TREAD 论文 arXiv:2501.04765](https://arxiv.org/abs/2501.04765)（CompVis/LMU）（`Fizgig:docs/MINIMAX_H3.md:99`，`第一方文档`）。
- 关键事实：**训练出的 LoRA 是普通 LoRA**，TREAD 只影响训练时的路由，预览从不路由（`Fizgig:docs/MINIMAX_H3.md:99`）——即关闭 TREAD 训练出的权重在推理侧与开启时结构相同，可干净 A/B。
- 社区实测：Fizgig #282（CONTRIBUTORS.md:131）：96GB 卡 TREAD 关闭的 H3 clip 训练可以不开梯度检查点而不 OOM；v9.0.3 发布说明：40GB 以上卡若 TREAD 关闭或 Training mode 非 Default，会因省掉梯度检查点而 OOM（`源码`）。反过来说，**24GB 卡上 124 帧能不能跑，很大程度上取决于 TREAD 开着**（`推测`，与 [12](12-h3-consumer-training-community.md) §5.3 的速度外推一致）。
- 推荐值：保持 `tread=0.5@2-47`（首跑 `--family_option H3_TREAD=1` 已启用，见 [14](14-h3-video-lora-first-run.md)）。
- **可作为矩阵第三维**：ON vs OFF 仅对 124 帧格有意义（73 帧 OFF 预计仍可跑但变慢）；OFF 组若 OOM 则该格记"不可行"而非"质量差"。
- 出处：[Fizgig MINIMAX_H3.md](https://github.com/shootthesound/Fizgig/blob/main/docs/MINIMAX_H3.md)、[arXiv:2501.04765](https://arxiv.org/abs/2501.04765)。

### 1.5 训练 block 范围（20-49 vs 6-49）

- 机制：H3 身份住在后 30 个 block（20-49）；Default 模式只训 20-49，反向传播窗口 30 个 block，步数更快，且**保留模型先验（含提示词遵循）最好**；More Blocks（6-49）是"覆盖面"不是"质量"，可能影响运动能力，Fizgig 原话 "it is **not** a likeness upgrade"；其可能用途是训练运动概念。block 0-5 谁都不训（会扭曲解剖结构、把数据集颜色拉进渲染）。`Fizgig:docs/MINIMAX_H3.md:40-50`、`:101`（`第一方文档`）。
- 补充证据：v4.2.0 发布说明（照片步固定 20-49 的理由："best likeness and convergence speed while keeping the results from the model sharp and flexible"）；FINETUNE.md:87 全量微调对照中 Default 模式"在观感和**提示词遵循**上都明显更好"（`源码`）。
- 社区实测（musubi 侧）：身份类 LoRA 官方建议走 teacher matching；风格/运动类用 de-distill 适配器即可（`docs/research/08` 表第 2 行，转引 `musubi:docs/minimax_h3.md:113-151`）。
- 推荐值：Default（20-49）；目标是"运动概念"LoRA 时才试 6-49。
- 24GB 显存影响：6-49 的反向窗口 44 vs 30 个 block，步速明显变慢、激活显存更大，124 帧格风险最高。
- **可作为矩阵第三维**：`train_blocks` 20-49 vs 6-49，与帧数/数据量正交。
- 出处：[Fizgig MINIMAX_H3.md](https://github.com/shootthesound/Fizgig/blob/main/docs/MINIMAX_H3.md#training-mode)、[Fizgig FINETUNE.md](https://github.com/shootthesound/Fizgig/blob/main/docs/FINETUNE.md)。

### 1.6 优化器与学习率（automagic3 vs 全精度 adamw）

- Fizgig 第一方：所有 H3 预设默认跑 automagic3（起点 1e-6，按更新符号自适应升降学习率）；**全精度 adamw 实测是"H3 上单项最大相似性收益"**，想要固定学习率时选它（`Fizgig:docs/MINIMAX_H3.md:54-56`）。
- 社区实测（[AcademiaSD](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-MiniMax-H3)）：H3 的 LoRA 梯度幅度极小（平方梯度 ~1e-6），`adamw8bit` 的 8 位量化会摧毁低幅分量 → 姿态/发型/构图对但脸发软；**fp32 LoRA 权重 + fp32 Adam 状态**才保住细节。这是对 musubi runbook 里 `adamw8bit`（`musubi:docs/minimax_h3.md` 示例命令）的**直接反证**，两家冲突未裁决，24GB 上建议以全精度 adamw 为准（优化器状态在 rank32 LoRA 上约几百 MB，`推测`，无公开实测数字）。
- 学习率（路由相关，关键结论）：
  - de-distill LoRA 路线（Fizgig/musubi/fal）：lr 1e-4 常见（fal 最优配方 = rank16 + 5000 步 @1e-4、176 clips，`社区实测`，[fal](https://fal.ai/learn/devs/how-to-train-a-lora-for-minimax-h3)）；musubi 示例同为 1e-4 + adamw8bit。
  - 全量 SFT 路线（[miles/radixark](https://miles.radixark.com/docs/diffusion/models/h3/lora_sft_guide) 8 卡实测）：rank64/alpha128 下 3e-4 崩塌、1e-4 可见帧退化、5e-5 首 epoch 即过拟合、**3e-5 最优**、1e-5 欠拟合。
  - 结论：**lr 最优值随训练路线变化**，不能跨路线照搬；Fizgig 路线下 automagic3 的起点框应填 1e-6 而不是 AdamW 数字（`Fizgig:docs/MINIMAX_H3.md:54`）——首跑填的 1e-4 高于文档建议起点，`推测`为可优化点，需 A/B 验证。
- 过训防护（HF [#27](https://huggingface.co/MiniMaxAI/MiniMax-H3/discussions/27) 作者实测，`社区实测`）："长训会缓慢洗掉烘焙进权重的引导"→ 控制学习率、封顶步数、按视觉 A/B 选 checkpoint。
- **可作为矩阵第三维**：optimizer ∈ {automagic3@1e-6 起点, adamw 全精度@1e-4}。
- 出处：[Fizgig MINIMAX_H3.md](https://github.com/shootthesound/Fizgig/blob/main/docs/MINIMAX_H3.md#optimizer)、[AcademiaSD 仓库](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-MiniMax-H3)、[miles H3 LoRA SFT guide](https://miles.radixark.com/docs/diffusion/models/h3/lora_sft_guide)、[HF #27](https://huggingface.co/MiniMaxAI/MiniMax-H3/discussions/27)。

### 1.7 rank / dim

- 社区实测（[AcademiaSD](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-MiniMax-H3)，最直接的提示词遵循证据）：rank8 的"脸完美但不再听提示词；要海滩给卧室"——rank8 的 8 个方向被身份占满后挤掉底座用于构图的方向；**rank16 同时保住相似性和提示词遵循**（有身份空间且不驱逐其他方向）。
- 社区实测（[fal 16 组实验](https://fal.ai/learn/devs/how-to-train-a-lora-for-minimax-h3)）：写实风格适配器上 rank16 盲评胜过 rank32 与 rank64（更高 rank 是任务不需要的容量，文件大 2-4 倍）。
- 两来源都指向 **rank16 是甜点**；首跑 rank32 在 24GB 上显存代价不大（激活为主、参数少），保留为对照即可。
- 24GB 显存影响：rank 从 16→32，优化器状态与梯度约翻倍（LoRA 参数量小，总量仍是几百 MB 级，`推测`），远小于帧数/swap 的影响。
- **可作为矩阵第三维**：rank ∈ {16, 32}（32 为首跑基线）。
- 出处：[AcademiaSD 仓库](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-MiniMax-H3)、[fal H3 LoRA guide](https://fal.ai/learn/devs/how-to-train-a-lora-for-minimax-h3)。

### 1.8 推理侧强度（train/adapter strength 的部署侧对应）

- 训练侧：Fizgig 的 de-distill 适配器固定 strength 1.0（`kind=fixed`），无 CLI 开关（`Fizgig:docs/CLI.md:640`，`第一方文档`）。
- 部署侧：LoRA 加载强度 1.0 = 训练预期强度；0.6-0.8 是"轻手"（fal）；C3 社区实战（Reddit [1xbobrr](https://www.reddit.com/r/StableDiffusion/comments/1xbobrr/)）经验 LoRA 强度 0.8 是甜点（`社区实测`，见 [12](12-h3-consumer-training-community.md) C3 行）。
- 注意区分：**推理强度不改变训练学到的内容**，它只是部署旋钮；把它当训练证据是本项目的明令禁止项。
- 出处：[fal H3 LoRA guide](https://fal.ai/learn/devs/how-to-train-a-lora-for-minimax-h3)、`Fizgig:docs/CLI.md:640`。

## 2. 画质与时间一致性

### 2.1 EMA（默认 0.98，保持）

- 机制：checkpoint 与预览都从适配器近期步的滑动平均保存，每个 checkpoint 反映整个数据集而非 shuffle 尾部。Fizgig 四方 A/B（50 epochs）：**0.98 在后期 epoch 比关 EMA 高 5 个相似性点、epoch 间抖动减半、到达 50% 同样快**；0.99 平滑更多但不抬水平；0.995 只适合几百 epoch 的长训（`Fizgig:docs/MINIMAX_H3.md:107`，`第一方文档`）。
- 推荐值：`--ema_decay 0.98`（Fizgig CLI 默认，musubi 侧无对应项，属 Fizgig 路线收益）。24GB 显存影响：无（只是权重副本）。
- 出处：[Fizgig MINIMAX_H3.md](https://github.com/shootthesound/Fizgig/blob/main/docs/MINIMAX_H3.md)。

### 2.2 clip 静帧锐化（`clip_still_as_photo`，默认 ON，保持）

- 机制：缓存时对 clip 每一帧做人脸聚焦评分，把最锐利的人脸帧编码成静帧，用自己的步、带 clip 的 caption 训练——"每个主体一次锐利的第二视角，对 clip 步零成本"（`Fizgig:docs/MINIMAX_H3.md:100`，`第一方文档`）。
- 24GB 显存影响：静帧步按静帧计（远低于 clip 步），可忽略。
- 出处：[Fizgig MINIMAX_H3.md](https://github.com/shootthesound/Fizgig/blob/main/docs/MINIMAX_H3.md)。

### 2.3 数据饮食（动态度/形变控制的主战场）

- 数据量：**质量优于数量**。miles 8 卡实测：WISA-80K → 关键词召回 → Qwen2.5-VL-7B 逐帧打分 → 用 H3 自身生成同 prompt 对照 → 人工 GSB 盲评，筛完只有约 40% 幸存，**~200 段高质量 clip 在 10 个 epoch 收敛且胜过更大的松散数据池**（[miles](https://miles.radixark.com/docs/diffusion/models/h3/lora_sft_guide)，`社区实测`）。
- fal 16 组实测：10 段起步、最佳结果来自 50-200 段；**步数必须随数据量缩放**（53 段 1500 步胜、176 段要 3000+ 步；小数据跑 5000 步马拉松在盲评中输掉）（[fal](https://fal.ai/learn/devs/how-to-train-a-lora-for-minimax-h3)，`社区实测`）。
- 帧数/时长：3-15 秒、严格 24fps（23.976/25/30fps 都要重采样）、首尾帧要干净（裁掉淡入淡出/黑场）；24GB 卡 73-90 帧到 0.25MP、107-124 帧到 0.25MP（`Fizgig:docs/MINIMAX_H3.md:156-160`，`第一方文档`）。
- 慢动作素材教"梦幻漂浮"的动态感（fal 实录：真人素材 2/3 是慢放；setpts+atempo 重定时或 caption 成 slow motion）；**保留音轨**——H3 音视频联合训练，静音/噪声音轨会教会模型同样的东西（`社区实测`，[fal](https://fal.ai/learn/devs/how-to-train-a-lora-for-minimax-h3)；miles 侧对应 `--fsdp-supervised-streams visual`：噪声音轨编码后不入损失）。
- 分辨率分桶：32 的倍数、scale-to-fill + 中心裁剪（1280×704 / 1280×544 / 960×704），**混合随机分辨率浪费信号**（`社区实测`，fal）。fal 实测训练分辨率 `high` 对 768p 推理没有稳定收益——0.25MP 训练 + 768p 推理的组合已被验证够用。
- 来源多样性：单一来源的 clip 会带偏构图/布光；miles 用"每类素材限量 + VLM 打分"控分布（`社区实测`）。**静帧与 clip 的混合比例无公开最优值**（Fizgig 只说"photos teach look, clips teach motion"，`Fizgig:docs/MINIMAX_H3.md:140`）——3:9:30 数据量维度里静帧占比建议作为第三维的一个取值组（0%/50%/100% clip），`推测`。
- 多主体：Fizgig 原生支持两个主体/两个 trigger word 一个 LoRA，靠 trigger word 分隔（`Fizgig:docs/MINIMAX_H3.md:103`，`第一方文档`）。
- trigger word 设计（fal 明确警告）：**一个策略，二选一**——`trigger_phrase` 自动前缀，或写进 caption 文件（trigger_phrase 留空）；**两处重复会直接拉低提示词遵循度**；训练图 caption 不要带 trigger 短语（`社区实测`，[fal](https://fal.ai/learn/devs/how-to-train-a-lora-for-minimax-h3)）。

### 2.4 选题先于一切

- miles 实测：H3 底座在美学/画质上已经很强，**纯美学 LoRA 做不出价值**（其第一个 lighting LoRA 是负结果）；可行的差异化方向是底座相对弱的**物理动态**；投入数据工作前先用对照生成验证底座弱点（[miles](https://miles.radixark.com/docs/diffusion/models/h3/lora_sft_guide)，`社区实测`）。
- 边界提示（同文）：训练分布外的泛化有限（10 条分布外 prompt 6 胜 3 负 1 平）；满强度下多节拍事件的后半段会被"当前动态"吃掉、克制特写会被过度激化——这两类 badcase 靠降部署强度缓解，属推理侧。

## 3. 采样部署侧（推理技巧，非训练证据）

本节所有条目**只影响预览/成片观感，不改变训练 LoRA 学到的内容**，按项目规约不得当作训练质量的证据。

| 项 | 推荐值 | 出处（类型） |
|---|---|---|
| Turbo LoRA 选择 | `minimax_h3_turbo_v4_step600_ema`（larryvrh，Apache-2.0，~744MB），快速大运动 4 步场景才用 v1 step850 | [Larryvrh/ComfyUI-MiniMax-H3-Turbo](https://github.com/Larryvrh/ComfyUI-MiniMax-H3-Turbo)（源码/README）、[minimax3.com 工具页](https://minimax3.com/tools/minimax-h3-turbo)（`社区实测`） |
| 步数 | 4 = 下限，**6-8 = 质量甜点**，超过 8 过锐化无增益；ComfyUI 基座 20 步，运动质量要求高提到 ~25 | [minimax3.com](https://minimax3.com/tools/minimax-h3-turbo)、[ComfyUI 官方 H3 教程](https://docs.comfy.org/tutorials/video/minimax/minimax-h3-native)（`第一方文档`，Comfy-Org） |
| LoRA 强度 | 模型卡 1.0；社区（Kijai 转换件）收敛到 **0.6-0.8 配 6-10 步**，输出噪点偏多时从 1.0 往下降；模糊/涂抹向上 1.05-1.2，颗粒过强向下 0.8-0.95 | [minimax3.com](https://minimax3.com/tools/minimax-h3-turbo)、[minimaxh3.cc](https://minimaxh3.cc/guides/turbo-lora)（`社区实测`，模型卡与社区实践在此项上明确分歧） |
| CFG | **1.0**：turbo 是 guidance-free 蒸馏件，调高 CFG 是在跟蒸馏对抗，不会更锐 | [Larryvrh README](https://github.com/Larryvrh/ComfyUI-MiniMax-H3-Turbo)（`源码`） |
| 调度器 | simple（作者默认）；ComfyUI 原生节点走 stock Euler 采样 H3 音频干净，社区共识 8 步 | `Fizgig:docs/MINIMAX_H3.md:108`（`第一方文档`） |
| 训练器内置预览 | 蒸馏基座的中间态预览会"过曝"，不可信；C3 实战用独立渲染（8 步 + upscale + DLSS5）验收（Reddit [1xbobrr](https://www.reddit.com/r/StableDiffusion/comments/1xbobrr/)，`社区实测`）；Fizgig 24GB 卡的 clip 预览会钳到 22 帧（`Fizgig:docs/MINIMAX_H3.md:74`） | 同上 |
- 部署侧与训练证据的分界线：上表任何一项改变后，VBench/CLIPScore 分数变化只能归因于"采样配置"，不能归因于"训练质量"。矩阵评测时采样配置必须全局冻结（建议：turbo v4 EMA、8 步、强度 1.0、CFG 1.0、Euler、simple）。

## 4. 评测口径

### 4.1 VBench 六维里没有一个直接测提示词遵循度

- dev4090 装好的 6 个技术维是：subject_consistency 0.996 / background_consistency 0.997 / motion_smoothness 0.967 / dynamic_degree 0.0 / aesthetic_quality 0.227 / imaging_quality 0.302（[docs/research/09](09-vbench-feasibility.md) 实测，`第一方文档` = VBench 官方定义 + 本地实测）。
- VBench 官方分两组：Video Quality（7 维，含上述 6 个中的全部）与 Video-Condition Consistency（9 维：object_class / multiple_objects / human_action / color / spatial_relationship / scene / style / object_count 等，才是"提示词遵循"的语义维）。**已装的 6 维全部属于质量组，语义组需要 detectron2 而 dev4090 未装**（[docs/research/09](09-vbench-feasibility.md) §受阻维度，`第一方文档`；[VBench 官方](https://vchitect.github.io/VBench-project/)）。
- 因此 6 维里**最接近**提示词遵循度的是 dynamic_degree（"描述的运动是否发生"的粗代理），但它本质是质量维；真正的遵循度维度（object_class、human_action、spatial_relationship 等）目前不可用。

### 4.2 更直接的提示词遵循度指标（无需 detectron2）

- **CLIPScore**（文本-视频帧余弦相似度）：TS2 论文（[arXiv:2404.04251](https://arxiv.org/abs/2404.04251)，`第一方文档`）对 18 个提示词保真度指标做了严格基准：**廉价特征类指标（CLIPScore/ALIGNScore）在困难子集上与 VLM 系指标（TIFA/DSG/LLMScore/VIEScore）并列帕累托最优，且便宜约 6 个数量级**——VLM 指标没有显著胜出。这是"用 CLIPScore 做 H3 遵循度主指标"的最强公开依据。
- **关键词/物体召回**：从冻结 prompt 集提取关键名词短语，逐帧检测/CLIP 匹配召回率；无公开 H3 专用基准（`推测`，属自建指标，实现成本低）。
- **VQAScore / T5-CLIP**：可选补充，无 H3 专项证据（`推测`）。
- **同种子 A/B 人评**：fal 的结论——16 组实验里唯一扛住所有配置的评测方法是**同 prompt 同种子、scale 0 vs scale 1 的成对生成**（scale 0 = LoRA 数学上不存在）；不同 LoRA/强度下同种子构图会分叉，要比分布和细节而不是逐镜头（[fal](https://fal.ai/learn/devs/how-to-train-a-lora-for-minimax-h3)，`社区实测`）。HF #27 作者同样"按视觉 A/B 选 checkpoint"（`社区实测`）。
- 建议组合（阶段 2 评测口径，与 AGENTS.md 阶段 2 一致）：**VBench 6 技术维（质量/时间一致性）+ CLIPScore（遵循度主指标，product transformers 自带 CLIPModel）+ 关键词召回（自建）+ 人工同种子 A/B（裁判级）**。detectron2 语义组若后续装通，再补 8 个语义维。

## 5. 阶段 2 full 矩阵直接可用的 Top-10 建议（按预期收益排序）

矩阵骨架（AGENTS.md 阶段 2）：帧数 73/124 × 数据量 3/9/30 段，每格 200 步，de-distill 适配器固定 ON。**第三维候选**列标注哪些建议能升格为矩阵的第三个变量维度（每个第三维会把矩阵规模 ×N，按性价比最多选 2 个进 full 矩阵，其余作为定稿轮 A/B）。

| # | 建议 | 取值 | 预期收益（遵循度/画质/速度） | 24GB 显存影响 | 出处（类型） | 第三维候选 |
|---|---|---|---|---|---|---|
| 1 | EMA 0.98 保持开启 | `--ema_decay 0.98` | 画质：后期 +5 相似性点、epoch 间抖动减半 | 无 | `Fizgig:MINIMAX_H3.md:107`（第一方文档，四方 A/B） | 否（保持） |
| 2 | 数据饮食按"质量>数量"执行：30 段格用 GSB/VLM 门槛筛，慢放重定时、保留音轨、首尾帧裁剪、32 倍数分桶、0.25MP 训练 | 见 §2.3 | 画质+遵循度：miles/fal 两条独立实测链的最大收益来源 | 无（纯数据侧） | [miles](https://miles.radixark.com/docs/diffusion/models/h3/lora_sft_guide)、[fal](https://fal.ai/learn/devs/how-to-train-a-lora-for-minimax-h3)（社区实测） | 部分（静帧:clip 比例可作取值组） |
| 3 | caption dropout 保持 0.05 | `caption_dropout=0.05` | 遵循度：保住无条件行为，防"完美音色+胡言乱语" | 无 | `Fizgig:MINIMAX_H3.md:106` + [AcademiaSD](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-MiniMax-H3)（第一方+社区实测） | 否（保持） |
| 4 | clean-end 比例 60 vs 8 对照 | `lownoise_pct=60` vs `8` | 遵循度+画质：60% 是 Fizgig 对 H3 8% 参考排程的修正，方向有第一方依据、幅度待 A/B | 无 | `Fizgig:MINIMAX_H3.md:96`、`STILLS.md:147`（第一方文档）+ v8.7.x 发布说明（源码，MOSS 家族证据） | **是**（60 vs 8，成本为零） |
| 5 | TREAD 保持 ON；124 帧格专测 ON vs OFF | `tread=0.5@2-47` | 速度：clip 步显著加速；是 124 帧进 24GB 的关键杠杆 | 大（OFF 时 124 帧大概率 OOM 或被迫降 swap） | `Fizgig:MINIMAX_H3.md:99`（第一方文档）+ [arXiv:2501.04765](https://arxiv.org/abs/2501.04765)（论文）+ #282（源码） | **是**（ON vs OFF，仅 124 帧组） |
| 6 | 训练 block 范围 20-49 vs 6-49 对照 | Default vs More Blocks | 遵循度（保留先验）vs 运动概念覆盖；Fizgig 明示 6-49 非相似性升级、可能影响运动 | 中（反向窗口 44 vs 30 block，124 帧格风险最高） | `Fizgig:MINIMAX_H3.md:44-46`（第一方文档） | **是**（20-49 vs 6-49） |
| 7 | rank 16 vs 32 对照 | `--network_dim 16` vs `32` | 遵循度：rank8 级"脸对但不听提示词"的驱逐效应是 rank16 的直接证据；32 为首跑基线保留 | 小（几百 MB 级） | [AcademiaSD](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-MiniMax-H3)、[fal](https://fal.ai/learn/devs/how-to-train-a-lora-for-minimax-h3)（社区实测） | **是**（16 vs 32，与 #4/#5/#6 竞争第三维名额，建议定稿轮单独 A/B） |
| 8 | 优化器 automagic3（起点 1e-6）vs 全精度 adamw 1e-4 | 两组 | 画质/相似性：Fizgig 称全精度 adamw 是"单项最大收益"；AcademiaSD 反证 8bit 优化器毁细节 | 小-中（fp32 状态 > 8bit，rank32 下约几百 MB，推测） | `Fizgig:MINIMAX_H3.md:54-56`（第一方文档）+ [AcademiaSD](https://github.com/AcademiaSD/AcademiaSD_LoRAlab-MiniMax-H3)（社区实测） | **是**（候选，与 #4/#5/#6 竞争；automagic3 起点 1e-6 vs 首跑 1e-4 本身也是一个可测点） |
| 9 | 步数随数据量缩放，防过训 | 3 段≈500 步 / 9 段≈1500 步 / 30 段≈3000 步（full 矩阵 200 步格只做方向筛查，定稿轮按此放大） | 遵循度：过训洗掉烘焙引导（HF #27）+ 小数据大步数过拟合（fal 5000 步马拉松在 53 段上输给 1500 步） | 无（时间成本） | [fal](https://fal.ai/learn/devs/how-to-train-a-lora-for-minimax-h3)、[HF #27](https://huggingface.co/MiniMaxAI/MiniMax-H3/discussions/27)（社区实测） | 否（属于每格的步长协议） |
| 10 | trigger word 单策略 + 评测口径冻结 | trigger 只写一处；评测统一 turbo v4 EMA/8 步/强度 1.0/CFG 1.0/Euler/simple | 遵循度：重复 trigger 直接降遵循度；评测冻结保证矩阵内可比 | 无 | [fal](https://fal.ai/learn/devs/how-to-train-a-lora-for-minimax-h3)（社区实测）+ §3 全部来源 | 否（协议项） |

**第三维落位建议**（full 矩阵只挂 2 个）：#4 clean-end（60 vs 8）与 #5 TREAD（ON vs OFF）——两者零/低显存代价、CLI 一行开关、与帧数和数据量完全正交，且分别对应"遵循度"和"124 帧可行性"两条主线收益；#6/#7/#8 放定稿轮做四组独立 A/B（各 200-500 步、同一数据子集）。

## 6. 未找到公开依据的项（如实记录）

- H3 上 clean-end 60% vs 8% 的**直接** A/B 数据（现有 A/B 证据来自 MOSS-Image 家族，见 §1.3）。
- TREAD ON vs OFF 对**产出质量**（而非速度/显存）的影响：Fizgig 只说"untick to A/B"，公开材料里没有质量结论。
- 静帧与 clip 的混合比例最优值：Fizgig 只给方向（stills 教外观、clips 教运动），无数字。
- `lownoise_pct` 之外 musubi 侧的 `h3_visual_cond_clean=0.999`（[SECourses 默认](https://git.xszz.org/FurkanGozukara/SECourses_Musubi_Trainer/blob/main/minimax_h3_defaults.toml)，`第一方文档`）与 Fizgig `lownoise_pct` 不是同一概念（前者是条件干净概率，后者是时间步分布占比），勿混用。
- 24GB 卡上 TREAD OFF + 124 帧 0.25MP 是否可跑：无公开实测（miles 用 8 卡、Fizgig 表格只给 16/24/32GB 的 0.25MP 上限，未区分 TREAD 开关）。
