# 16 — MiniMax H3 视频 LoRA 训练与出片速度优化

版本：v1.0（2026-11-29）　维护者：SuperTuner 调研代理　状态：阶段 2 速度维度依据

## 1. 范围与记录约定

本文只处理两件事：H3 视频 LoRA 的**训练速度**，以及 H3 出片的**生成时间**。训练速度用每个优化步的墙钟秒数表示，写作 `s/step`。出片时间指一条视频从加载权重到 mp4 落盘的秒数。两者测量的工作完全不同。出片再快也不能证明训练更快，反过来也一样。本文不把推理吞吐写进训练的 s/step 对比。

每个结论后面附来源链接和出处类型标签。标签分六类：【第一方源码】【第一方文档】【第一方 issue/PR】【社区实测】【厂商文档】【论文】。凡属单一来源、推算、或非消费卡数据，正文会直接写明。网络资料核对到 2026-11-29。

强制约束重述：不在 H3 上做蒸馏类实验；不把 H3 的输出拿去训练非 H3 系模型；不引入 AGPL 或 GPL 代码进本项目。

## 2. 公开实测数据汇总（训练）

下表只列训练步时间，不列出片秒数。设备与规格不同，数字不能直接排名，只用来定位量级。

| 来源 | 设备与规格 | s/step | 峰值显存 | 备注 |
|---|---|---|---|---|
| 本地实测（[docs/research/14](../research/14-h3-video-lora-first-run.md)）【本地实测】 | product 4090 24GB，73 帧×9 段，rank32，nf4 + swap40 | 11.85 | 11.7GB | 18 步，预热与缓存另算 |
| [Fizgig issue #221](https://github.com/shootthesound/Fizgig/issues/221)【第一方 issue】 | Linux 3090，图片，Auto int8 | 0.99 | 6.9GB | 同机 bf16 为 1.34 s/step、11.2GB |
| [Fizgig issue #221](https://github.com/shootthesound/Fizgig/issues/221)【第一方 issue】 | Linux 3090，OneTrainer 同条件 | 1.12 | 未写 | Fizgig Auto 比它约快 12% |
| [Inline-Studio TRAINING.md](https://github.com/inlineresearch/Inline-Studio/blob/main/TRAINING.md)【第一方文档】 | L4 24GB，512px 图片，4-bit | 1.81 | 20.55GB | 768px 为 2.73 s/step |
| [Inline-Studio TRAINING.md](https://github.com/inlineresearch/Inline-Studio/blob/main/TRAINING.md)【第一方文档】 | L40S 48GB，512px / 768px | 0.63 / 0.77 | 20.6GB | 12 步、rank16、batch 1、检查点开启 |
| [Inline-Studio TRAINING.md](https://github.com/inlineresearch/Inline-Studio/blob/main/TRAINING.md)【第一方文档】 | T4 16GB，512px | 16.2 | 12.7GB | 字幕编码走 CPU，19 分钟 |
| [Inline-Studio v1.2.64](https://github.com/inlineresearch/Inline-Studio/releases/tag/v1.2.64)【第一方发布说明】 | RTX PRO 4500 Blackwell 32GB，512px，1 秒片段 | 3.01 | 20.9GB | 图片为 0.72 s/step；片段约为图片的 4 倍 |
| [musubi-tuner 12GB 记录](https://note.com/sepiablue/n/nc1ce412d6ea2?hl=en)【社区实测】 | RTX 4070 12GB，单帧，INT8 DiT | 9.9 | 6.5GB | 1000 步约 2 小时 45 分 |
| [ai-toolkit 4090 记录](https://www.reddit.com/r/StableDiffusion/comments/1vxiw4d/minimaxh3_lora_training_on_aitoolkit_64gb_ram_rtx/)【社区实测】 | 4090 24GB + 64GB 内存，Win11 | 约 6.0 | 未写 | 作者自述，需设置卸载深度环境变量 |
| [DiffSynth PR #1680](https://github.com/modelscope/DiffSynth-Studio/issues/1680)【第一方 PR】 | 8×B200，124 帧 480×832 | 2.47 | 91,610MiB | 原为 3.74；8 卡数据并行，单卡数字不适用 |
| [Unsloth 文档](https://unsloth.ai/docs/models/minimax-h3)【厂商文档】 | RTX PRO 6000 96GB，400 步 | 约 5.4 | 49.7GB | 36 分钟完成 400 步 |

本地 11.85 s/step 与 Inline-Studio 的 1.81 s/step 不矛盾。前者是 73 帧片段，后者是单张图片。Inline-Studio 自己给出片段约为图片 4 倍的实测关系（[v1.2.64](https://github.com/inlineresearch/Inline-Studio/releases/tag/v1.2.64)【第一方发布说明】）。Fizgig 文档给出更细的代价：22 帧约为单张图片的 7 倍，124 帧约为 37 倍（[MINIMAX_H3.md](https://github.com/shootthesound/Fizgig/blob/master/docs/MINIMAX_H3.md)【第一方文档】）。比较之前必须先对齐帧数与素材类型。

## 3. 训练加速手段逐条核对

### 3.1 精度基座：int8、NF4、4-bit

Fizgig 的 int8 基座相对 bf16 的误差约 0.17%，NF4 约 9.5%，HQQ 4-bit 约 4.8%。Auto 规划器不会自己选 4-bit，选 4-bit 要手工指定。在 12–24GB 显存级别开启块交换时，int8 反量化时间被传输时间掩盖，group16 与 NF4 每步时间接近；group8 在 16GB 上约慢 6%。大卡上不流式时，int8 每步约为 NF4 的两倍（[MINIMAX_H3.md](https://github.com/shootthesound/Fizgig/blob/master/docs/MINIMAX_H3.md)【第一方文档】）。

本地用 nf4 + swap40 是规划器在 24GB 上给出的方案。换成 int8 会提高驻留权重，是否还能保住 11.7GB 峰值需要实测。Inline-Studio 走另一条路：用未蒸馏的 FL2VA bf16 权重做 4-bit 量化，磁盘 62GB，预量化 40GB，量化后 11.7GB（[TRAINING.md](https://github.com/inlineresearch/Inline-Studio/blob/main/TRAINING.md)【第一方文档】）。这条路的基座与 Fizgig 的剪枝 int8 权重不同，不能把它的秒数直接搬过来。

### 3.2 ConvRot int8 反向：结论是不要改

Fizgig issue #221 明确写了两侧的差异。Fizgig 前向用 int8、反向保留精确 bf16；OneTrainer 的 INT_W8A8 前向和反向都用 int8。作者在同一 RunPod 上做 10 轮 A/B：int8 反向快 8–13%，但相似度下降。Krea 2 第 10 轮的相似度从精确反向的 0.47 降到 0.31；MOSS-Image 没有拿到速度收益。维护者的结论是保留精确反向（[issue #221](https://github.com/shootthesound/Fizgig/issues/221)【第一方 issue】）。

issue #78 测过融合 Triton INT8 GEMM。前向从 1.72 降到 1.18 s/it，梯度逐位一致，但人物身份相似度在所有数据集和轮次上都下降，内核因此没有合入（[issue #78](https://github.com/shootthesound/Fizgig/issues/78)【第一方 issue】）。

给阶段 2 的判断：不要为了这两项动源码。精确反向带来的不到 13% 速度差，换不来相似度损失。把"不启用 int8 反向"写进矩阵固定条件。

### 3.3 单向 H2D 块交换

Fizgig 的合并记录给出 RTX 5060 Ti 16GB、交换 19 层、关闭采样的实测，速度提升 2.7×（[issue #73](https://github.com/shootthesound/Fizgig/issues/73)【第一方 issue】）。Fizgig 文档用另一套测量基准写"单向交换约比来回搬运快 6.4×"，两套数字基准不同，不要相加或互换（[MINIMAX_H3.md](https://github.com/shootthesound/Fizgig/blob/master/docs/MINIMAX_H3.md)【第一方文档】）。

命令行文档写得很直白：交换本身是慢路径，时间约为不交换的 4.4 倍，CPU 占用约为 4 倍；`--blocks_to_swap -1` 让规划器先量化、再用最少的交换层数安排（[CLI.md](https://github.com/shootthesound/Fizgig/blob/master/docs/CLI.md)【第一方文档】）。本地首跑时手工写 0 在第 0 步就 OOM，写 -1 才能跑完，说明这个参数不能凭感觉填。

musubi-tuner 的 12GB 实测里，`--blocks_to_swap 48` 在第二次前向时报 `Block 0 was not returned to the GPU`，加上 `--block_swap_h2d_only` 才解决（[社区实测](https://note.com/sepiablue/n/nc1ce412d6ea2?hl=en)）。ai-toolkit 用 `AI_TOOLKIT_OFFLOAD_DEPTH` 控制环形预取深度，默认 4；旧的两槽设计只能让一次传输和一次计算重叠，加深环可以让 H2D 流保持忙碌（[第一方源码](https://github.com/ostris/ai-toolkit/blob/5497a001cb8752c665f93907a0393fc612116fd5/toolkit/memory_management/manager_modules.py)）。

### 3.4 torch.compile transformer blocks

Fizgig 的 `--compile_blocks auto|on|outside|off` 直接可用。文档写的是 INT8 路径稳定阶段约快 2 倍，一次性预热约 90 秒；`outside` 把检查点放在编译区外，显存行为接近即时执行模式；Windows 上需要 triton 和 MSVC Build Tools，缺了就退回未编译运行（[CLI.md](https://github.com/shootthesound/Fizgig/blob/master/docs/CLI.md)【第一方文档】）。

DiffSynth 的 PR 给出可核对的拆解。模块级 `torch.compile(dynamic=False)` 让 50 个 DiT block 共用一份编译结果，融合 RoPE、6 处 AdaLN 索引、RMSNorm、SwiGLU 和残差门控；编译区内的选择性激活检查点保留注意力输出、重算其余部分，每 block 约省 240MB。8×B200 上步时从 3.74 降到 2.47 秒，峰值显存从 81,408 增到 91,610 MiB（[PR #1680](https://github.com/modelscope/DiffSynth-Studio/issues/1680)【第一方 PR】）。Step 1 的预热在缓存命中时 11.34 秒，冷缓存 34.8 秒。这份数据只属于 8×B200。

### 3.5 注意力后端选择

DiffSynth issue #1687 在 8×B200 上跑 H3 FL2VA 第二阶段，原为 6.32 s/step。性能分析显示 FA2 是 sm80 时代的核，在这个形状下比 torch SDPA 的 cuDNN 后端慢。设 `DIFFSYNTH_ATTENTION_IMPLEMENTATION=torch` 后降到 3.80 s/step（[issue #1687](https://github.com/modelscope/DiffSynth-Studio/issues/1687)【第一方 issue】）。

PR #1680 补充了对照：只切后端、不改代码就从 6.30 降到 3.74 秒；该形状下 cuDNN 核每次 17.3ms，FA2 前向加反向 61.1ms。通过环境变量切 FlashAttention-4 反而变成 3.934 秒。Fizgig issue #221 也提到在 Windows 的 MOSS-Image 上 cuDNN SDPA 比默认后端约快 2.5 倍（[issue #221](https://github.com/shootthesound/Fizgig/issues/221)【第一方 issue】）。

这三项都指向同一件事：先测注意力后端，再考虑改模型代码。B200 上的结论不保证在 4090 上成立，所以矩阵里要留一次后端对照。

### 3.6 TREAD token routing

TREAD 来自论文 [arXiv 2501.04765](https://arxiv.org/abs/2501.04765)【论文】。Fizgig 从 v5.4.0 起默认开启（[发布说明](https://github.com/shootthesound/Fizgig/blob/master/docs/RELEASE_NOTES_v5.4.0.md)【第一方文档】）。具体做法是每个片段步随机取一半视频 token，在 block 2 离开序列、在 block 47 原样回来，于是 50 个 block 中有 45 个只处理一半 token。CLI 里写成 `tread=0.5@2-47`。图片始终走全量。预览不做路由，训练出来的 LoRA 是普通 LoRA（[MINIMAX_H3.md](https://github.com/shootthesound/Fizgig/blob/master/docs/MINIMAX_H3.md)【第一方文档】）。

issue #282 指出一个容易踩的坑：片段显存约减半是 TREAD 开启时的数字，作者当时的测量就开了 TREAD。规划器把片段走 TREAD 关掉或换成非默认模式时，每个 block 都会保留梯度检查点。因此显存记录必须同时写 TREAD 开关（[issue #282](https://github.com/shootthesound/Fizgig/issues/282)【第一方 issue】）。

阶段 2 把 TREAD 固定为默认开启，不把它当成单变量，除非另开一组专门测它。

### 3.7 梯度检查点

Fizgig 的 `--gradient_checkpointing auto|on` 中，auto 只在 40GB 以上、且实测峰值放得下、又没有块交换时才会关闭检查点，文档给出的收益是每步快 13–27%。24GB 卡会保持开启（[CLI.md](https://github.com/shootthesound/Fizgig/blob/master/docs/CLI.md)【第一方文档】）。issue #282 记录了关闭检查点的代价：9.09MP 规格需要约 63.8GB；`blocks_to_swap > 0` 会强制开启检查点（[issue #282](https://github.com/shootthesound/Fizgig/issues/282)【第一方 issue】）。

本地 4090 24GB 应保持 `on`。不要为了缩小 s/step 关掉它，那样会先 OOM。

### 3.8 batch size 与梯度累积

Fizgig 的数据集 TOML 支持 `batch_size=2/3/4/6/8`。在 H3 上，batch 里放的是图片，片段仍然独占一步，损失按图片数平均（[CLI.md](https://github.com/shootthesound/Fizgig/blob/master/docs/CLI.md)【第一方文档】）。A40 上 0.25MP、batch3 对 batch1 加三次梯度累积的测量：Qwen Image2.1 交换 8 层从 5.0 降到 1.9 秒每张，MOSS-Image int8 交换 8 层从 2.5 降到 1.4 秒每张。没有交换时收益小。每多一张图片在 0.25MP 下多占 0.2–0.75GB（[issue #221](https://github.com/shootthesound/Fizgig/issues/221)【第一方 issue】）。

限制条件要一起记下：batch 大于 1 不与滑块、编辑配对、DOP、LoRA Isolation、H3 参考蒸馏同时使用。阶段 2 的矩阵用片段，batch 对片段没有收益，所以不列为矩阵变量。

### 3.9 优化器与 EMA

Fizgig 可选 `muon`、`adamw8bit`、`adamw`、`adafactor`、`pagedadamw8bit`、`ademamix8bit`、`lion8bit`、`prodigy`、`automagic3`、`automagic4`。文档明确说 LoRA 的优化器状态只有几十 MB，换优化器的目的是调整更新行为，显存占用很小（[CLI.md](https://github.com/shootthesound/Fizgig/blob/master/docs/CLI.md)【第一方文档】）。H3 预设默认用 automagic3、初始学习率 1e-6，由更新符号自定学习率；LoRA Isolation 场景改用 adamw 2e-4（[MINIMAX_H3.md](https://github.com/shootthesound/Fizgig/blob/master/docs/MINIMAX_H3.md)【第一方文档】）。

EMA 0.98 在 50 轮四点对照中，后期相似度比关闭 EMA 高约 5 点，轮次间波动减半，速度与关闭时相同；0.995 反而落后（[MINIMAX_H3.md](https://github.com/shootthesound/Fizgig/blob/master/docs/MINIMAX_H3.md)【第一方文档】）。优化器更换在阶段 2 应作为质量变量，不要指望它带来速度增益。

### 3.10 缓存策略

Fizgig 命令行把工作分成三步：缓存 VAE latent、缓存文本编码、训练。latent 和向量跨轮次、跨运行复用，可用 `--skip_existing` 让再次运行更省时（[CLI.md](https://github.com/shootthesound/Fizgig/blob/master/docs/CLI.md)【第一方文档】）。issue #221 记录过一个具体故障：缓存目录放在机械磁盘上，磁盘占用 100%；挪到 NVMe 后恢复。后台预读下一轮缓存把模拟慢盘的 2.4–3.1 秒降到 1.6 秒（[issue #221](https://github.com/shootthesound/Fizgig/issues/221)【第一方 issue】）。

Inline-Studio 的瓶颈在字幕编码：文本编码器在 CPU 上以未量化精度运行，约 63GB 页面缓存，在 64GB 机器上常驻 59GB；26 张图片在 L40S 和 L4 上要 1 分钟，T4 上要 19 分钟，173 个片段缓存约 20 分钟（[TRAINING.md](https://github.com/inlineresearch/Inline-Studio/blob/main/TRAINING.md)【第一方文档】）。Unsloth 的做法是先加载文本编码器出字幕、再释放、然后加载视频模型（[厂商文档](https://unsloth.ai/docs/models/minimax-h3)）。

缓存时间必须单列。把它算进 s/step 会让首轮和其他轮次失去可比性。

### 3.11 多卡数据并行

DiffSynth 的例子用 8 进程数据并行、8×B200、torch 2.14.0+cu130，124 帧 480×832 带音频，14,912 个 token。编译前 3.74 s/step，编译后 2.47 s/step，峰值显存增加 10.2GB（[PR #1680](https://github.com/modelscope/DiffSynth-Studio/issues/1680)【第一方 PR】）。fal.ai 的托管训练指南默认 2000 步、rank32、学习率 2e-4，但它没有给单步秒数（[托管平台文档](https://fal.ai/learn/devs/how-to-train-a-lora-for-minimax-h3)）。

当前只有一张 4090。多卡数据只作为上限参考，不进入阶段 2 的计划。

## 4. 出片速度（与训练对比分开）

### 4.1 Turbo LoRA 强度与步数

Fizgig 自带 `minimax_h3_turbo_v4_step600.safetensors`，约 780MB。预览用法是 `--speed_lora --sample_steps 6 --speed_lora_strength 0.75`；文档同时写社区常用 8 步（[MINIMAX_H3.md](https://github.com/shootthesound/Fizgig/blob/master/docs/MINIMAX_H3.md)【第一方文档】）。ModelTC 的 Turbo 仓库列出 4 步 v0.1（544p，shift 12/3）、8 步 v1.0（544p 与 1344×768，后者 shift 6/3）等 checkpoint（[第一方源码](https://github.com/ModelTC/Minimax-H3-Turbo)）。

lightx2v 的讨论给出几组搭配：强度 1.00 配 4 步，0.50 配 8 步，0.50 配 10 步，对照不加载 Turbo 的 20 步。作者说超过 4 步也能用，另一位用户说 4 步在其环境下不出效果（[社区讨论](https://huggingface.co/lightx2v/Minimax-h3-Turbo/discussions/6)）。强度与步数要成对记录，单独写一个没有意义。

### 4.2 CFG-free 与训练适配器

H3 的 checkpoint 经过 guidance 蒸馏。Unsloth 明确写不启用 guidance（[厂商文档](https://unsloth.ai/docs/models/minimax-h3)）。Fizgig 的 minimax_image 家族用 6 步 CFG-free 采样，并要求训练适配器常开，否则人物容易变成漫画风格（[CLI.md](https://github.com/shootthesound/Fizgig/blob/master/docs/CLI.md)【第一方文档】）。

所以 CFG-free 是模型属性，阶段 2 无法把它当作开关切换。本地首跑的训练适配器 v3 是 `kind=fixed`，命令行没有开关，矩阵里也不把它当变量。

### 4.3 量化、块交换对出片的影响

Fizgig 文档给出 5090、512×512、6 步的实测：22 帧约 2 秒，124 帧约 11 秒另加 3 秒解码。视频 VAE 的 int8 量化把解码时间占比压到约 60%，显存约为 fp16 的一半（[MINIMAX_H3.md](https://github.com/shootthesound/Fizgig/blob/master/docs/MINIMAX_H3.md)【第一方文档】）。NF4 权重约 11GB、误差 9.5%，滑块循环 2.2 秒，int8 为 3.6 秒。模拟 24GB 显存、流式 18 层、1024×1024、56 帧、6 步约 80 秒，峰值 23GB。int8 注意力在 22 帧时每次调用约快 3 倍，在 56 帧和 1024 画布上约快 6–7 倍。

本地的出片起点是 768×1376、22 帧、Turbo 6 步约 150 秒一条（[docs/research/14](../research/14-h3-video-lora-first-run.md)【本地实测】）。分辨率和帧数都和上面的 5090 数据不同，不能对比。这些数字只用于推理优化记录。

### 4.4 SageAttention 与 FlashAttention 的训练/推理区分

Fizgig issue #52 对 SageAttention 的答复很清楚：它是只有前向、没有反向的核，训练步里用不上；预览每轮只有几步，不值得为它增加依赖（[issue #52](https://github.com/shootthesound/Fizgig/issues/52)【第一方 issue】）。

Nox 的实测属于推理侧。RTX 4080、1344×768、124 帧、I2V，cuDNN 为 147.8 秒墙钟、128.1 秒去噪；SageAttention2 降到 84.3 秒和 64.5 秒；加 15% 稀疏路由后到 66.7 秒和 46.8 秒。SageAttention2 把 QK 放到 INT8、PV 放到 FP8，输出相对 cuDNN 的 L2 差约 3.6%，余弦相似度 0.9994（[供应商博客](https://noxengine.dev/blog/sparse/)【仅推理】）。

结论：SageAttention 和稀疏路由只服务于出片，不进入训练 s/step 对比。训练侧的注意力后端问题在 3.5 节，两者不要混写。

## 5. 可行性分类

| 类别 | 手段 | 进入阶段 2 的方式 |
|---|---|---|
| 当前 Fizgig 直接可用 | `--compile_blocks auto`、`--blocks_to_swap -1`、`--gradient_checkpointing on`、`--optimizer_type automagic3`、`--precision auto`、数据集 `batch_size`、latent 与文本缓存、`tread=0.5@2-47` | 按单变量加入矩阵，改一项记一项 |
| 需换训练器或加启动参数 | musubi 的 `--block_swap_h2d_only`、DiffSynth 的 `DIFFSYNTH_ATTENTION_IMPLEMENTATION=torch`、ai-toolkit 的 `AI_TOOLKIT_OFFLOAD_DEPTH=4` | 先复现环境，再单独记一组对照 |
| 需改源码 | DiffSynth 的模块级编译加选择性检查点、Fizgig 的 int8 反向 | 前者只作为参考设计；后者不建议做 |
| 只适用于出片 | Turbo 步数与强度、CFG-free、SageAttention、稀疏路由、NF4 与块交换的出片参数 | 单独出片报告，不写进训练表 |

## 6. 阶段 2 统一记录方法

每个矩阵格子按下面八条写，任何一条缺失都不要拿去和别的格子比。

1. 时间项只写 `s/step（训练）`。记录优化步从前向开始到 `optimizer.step()` 结束的墙钟时间，取第 6 到第 30 步的中位数，第 1 到第 5 步排除。同时记下计时器与 CUDA event 的差值；DiffSynth 的报告显示两者可差在 1ms 内（[PR #1680](https://github.com/modelscope/DiffSynth-Studio/issues/1680)【第一方 PR】）。
2. 预热单列 `预热秒数`。编译缓存首次生成的时间不算进 s/step。编译缓存命中与未命中要分别标注。
3. 缓存单列 `缓存秒数`。latent 缓存、文本编码缓存、字幕编码耗时分别记，不并入 s/step（[CLI.md](https://github.com/shootthesound/Fizgig/blob/master/docs/CLI.md)【第一方文档】）。
4. 峰值显存写两个数：`nvidia-smi memory.used` 每 5 秒采样取最大，以及 `torch.cuda.max_memory_allocated()`。采样方法 DiffSynth 的 PR 用过（[PR #1680](https://github.com/modelscope/DiffSynth-Studio/issues/1680)【第一方 PR】）。
5. 格子按顺序 A、B、B、A 交错运行两次，报告两次中位数和差异。DiffSynth 的同条件运行间差异为 0.03–0.04%，可当作稳定性的参照（[PR #1680](https://github.com/modelscope/DiffSynth-Studio/issues/1680)【第一方 PR】）。
6. 固定规格写进表头：帧数 73/124、分辨率 0.25MP、rank32、片段数 3/9/30、步数 200、训练适配器 ON、TREAD 默认开启、梯度检查点 ON、反向精度保持 bf16。
7. 出片秒数另起一张表，字段写清分辨率、帧数、步数、Turbo 强度、是否 CFG-free。它不参与训练速度排名。
8. 记录模板：`日期 | 机器 | 帧数 | 片段数 | 精度 | 交换层数 | 编译开关 | 注意力后端 | TREAD | s/step 中位数 | 两次差异 | 峰值显存两类 | 预热秒数 | 缓存秒数 | 备注`。

## 7. 可落地的加速清单

收益栏写的都是来源中的实测变化，未标消费卡的数字已注明设备。风险栏写的是已知代价，均有来源记录。

| 手段 | 预期收益 | 是否需改源码 | 风险 |
|---|---|---|---|
| `--compile_blocks auto` | 稳定阶段约 2 倍，预热约 90 秒（[CLI.md](https://github.com/shootthesound/Fizgig/blob/master/docs/CLI.md)【第一方文档】） | 否 | Windows 需 triton 与 MSVC Build Tools；预热不能算进 s/step |
| `--blocks_to_swap -1` 单向 H2D | 相对来回搬运约 2.7×（[issue #73](https://github.com/shootthesound/Fizgig/issues/73)【第一方 issue】）；另一基准 6.4×（[MINIMAX_H3.md](https://github.com/shootthesound/Fizgig/blob/master/docs/MINIMAX_H3.md)【第一方文档】） | 否，已合入 | 交换本身是慢路径，时间约 4.4 倍；只在放不下时使用 |
| 注意力后端切 cuDNN SDPA | 6.32→3.80 秒，8×B200（[issue #1687](https://github.com/modelscope/DiffSynth-Studio/issues/1687)【第一方 issue】）；6.30→3.74 秒（[PR #1680](https://github.com/modelscope/DiffSynth-Studio/issues/1680)【第一方 PR】） | 否，只需后端开关 | 4090 上未测；B200 的结论不能假设在 4090 上成立 |
| 保持精确 bf16 反向 | 放弃 8–13% 的潜在速度，换回相似度（[issue #221](https://github.com/shootthesound/Fizgig/issues/221)【第一方 issue】） | 否 | 改 int8 反向会让 Krea 2 第 10 轮相似度从 0.47 降到 0.31 |
| TREAD 保持默认开启 | 片段步明显更快，片段显存约减半（[issue #282](https://github.com/shootthesound/Fizgig/issues/282)【第一方 issue】） | 否，已默认 | 显存记录必须写明开关；图片不受益 |
| 梯度检查点保持 ON | 关闭可快 13–27%（[CLI.md](https://github.com/shootthesound/Fizgig/blob/master/docs/CLI.md)【第一方文档】），但 24GB 必须开 | 否 | 关闭后在 9.09MP 需约 63.8GB；`blocks_to_swap > 0` 会强制开启 |
| 缓存目录放 NVMe 并开后台预读 | 模拟慢盘 2.4–3.1 秒降到 1.6 秒（[issue #221](https://github.com/shootthesound/Fizgig/issues/221)【第一方 issue】） | 否 | 缓存时间必须单列，不并入 s/step |
| 图片子集用 `batch_size=2` | 每张图 1.8–2.7 倍，A40 交换场景（[issue #221](https://github.com/shootthesound/Fizgig/issues/221)【第一方 issue】） | 否 | 片段仍独占一步；每多一张图 0.2–0.75GB；不与 DOP、Isolation 同用 |
| automagic3 加 EMA 0.98 | 速度中性，50 轮相似度约高 5 点（[MINIMAX_H3.md](https://github.com/shootthesound/Fizgig/blob/master/docs/MINIMAX_H3.md)【第一方文档】） | 否 | 作为质量变量，不要和速度变量混在一格 |
| 精度基座由 NF4 试改 int8 | 基座误差由 9.5% 降到 0.17%（[MINIMAX_H3.md](https://github.com/shootthesound/Fizgig/blob/master/docs/MINIMAX_H3.md)【第一方文档】）；速度随交换场景变化 | 否，`--precision auto` | 24GB 显存可能不足，先核对峰值再排进矩阵 |
| musubi `--block_swap_h2d_only` | 修复 12GB 卡第二次前向报错（[社区实测](https://note.com/sepiablue/n/nc1ce412d6ea2?hl=en)） | 需换训练器或加参数 | 换训练器要重新对齐适配器与数据契约 |
| ai-toolkit `AI_TOOLKIT_OFFLOAD_DEPTH=4` | 4090 24GB 约 6.0 s/step，作者自述（[社区实测](https://www.reddit.com/r/StableDiffusion/comments/1vxiw4d/minimaxh3_lora_training_on_aitoolkit_64gb_ram_rtx/)） | 需换训练器与环境变量 | 非第一方基准；需要 64GB 内存；Windows 卸载管理是故障来源 |
| DiffSynth 模块级编译加选择性检查点 | 1.51 倍，8×B200（[PR #1680](https://github.com/modelscope/DiffSynth-Studio/issues/1680)【第一方 PR】） | 需改源码 | 峰值多 10.2GB；没有消费卡实测 |
| SageAttention 与稀疏路由 | 出片 1.75 倍和 2.22 倍，RTX 4080（[供应商博客](https://noxengine.dev/blog/sparse/)【仅推理】） | 需改源码与依赖 | 只有前向，训练不可用；SSIM 0.924，不等于原始画质 |
| Turbo 6 步与 CFG-free | 出片时间下降，本地起点约 150 秒一条（[docs/research/14](../research/14-h3-video-lora-first-run.md)【本地实测】） | 否 | 仅用于出片表，不写进训练 s/step 对比 |

## 8. 未找到的数据

以下几项没有找到可信的消费卡一手数据，文档中不作结论：Fizgig 在 4090 上把 int8 基座与 nf4 基座做成同规格对照的秒数；SageAttention 三代在 H3 训练反向上的可用实现；TREAD 在 73 帧片段上的独立加速百分比；Inline-Studio 在 24GB 卡上的片段步时（发布说明写了未计时）。这些空白按"找不到就说明找不到"处理，等待阶段 2 本地测量补齐。
