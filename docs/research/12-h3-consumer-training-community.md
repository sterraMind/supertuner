# 12. 单张消费级 4090（24GB）上训练 MiniMax-H3 视频 LoRA：社区实操与可行性

版本：v1.0（2026-11-27）
调研人：h3-pretrain-feasibility（lead 指派的调研子代理）
方法：优先 `research`/`exa` 检索与抓取；GitHub API 与页面经本机代理 127.0.0.1:7897 抓取，原始材料落盘 `R:\temp\h3-research\`（mt-issues.json / fz-issues.json / minimax_h3_doc.md / inline-train.md / guide.txt / disc.json 等）。搜索结果一律按不可信外部资料对待，每条结论带来源 URL；引用本地已验证文档（`.drafts/Fizgig/docs/MINIMAX_H3.md`、`.drafts/musubi-tuner/docs/minimax_h3.md`）处单独标注「本地文档」。

范围限定：本文只谈 **H3 系模型的 LoRA 微调**（含图像 LoRA 作为对照），与「预训练一个全新小模型」严格区分，后者见第 4 节。

---

## 0. 结论先行（TL;DR）

1. **24GB 单卡训练 H3 视频 LoRA 是可行且有真实社区案例的**，但可行性的关键不是"能不能装下权重"，而是走哪条量化路线：
   - **4-bit 底座路线（Inline-Studio/OmniChar）**：底座常驻显存只有 11.7GB，实测 RTX 4080（24GB）上 512px 静帧 20.55GB/1.81 s/step，**512px 视频 clip（0.92–4.5 秒）峰值 20.4GB 与静帧几乎同价**，1 秒 clip 约 3.0–3.3 s/step（32GB 卡实测，24GB 卡同量级未单独计时）。这是目前 24GB 视频 LoRA 最干净的实测证据链。
   - **int8 pruned 底座路线（musubi-tuner / Fizgig）**：pruned INT8 ConvRot 底座约 21GB，24GB 卡需要把 40–48/50 个 DiT block 换出到内存，官方 musubi README 明确写「视频训练 24GB+、内存 64GB+」；Fizgig 官方文档给 4090 的预算是 73–124 帧 × 0.25MP（768×448 一档）。这条路能跑但慢（社区实测最差案例 123 s/step，48GB 3090 + 40 层换出）。
2. **H3 发布检查点是 CFG 蒸馏的，普通 flow-matching 目标的 LoRA 会把模型"洗出"蒸馏状态**（musubi 官方文档原话：视频训练会 wash out、丢提示词遵循；图像训练约 50 步内结构性崩坏，"因此不提供纯 flow 训练配方"）。社区共识解法 = **de-distill 训练适配器**（Circlestone rank-64 或 Ostris rank-32，加载为额外基座权重）或 **guidance loss**（`--h3_guidance_loss_scale 4.0`，任意底座可用、约 1.5 倍步成本）。Inline-Studio 文档对同一 checkpoint 的说法相反（称 FL2VA 未蒸馏、无需适配器），两家厂商文档直接冲突，按 musubi/ai-toolkit 文档执行更稳妥（与 HuggingFace 社区讨论 #88 的实测抱怨一致）。
3. **没有人把 H3 架构缩到 1–3B 从零预训练**。社区最接近的两件事都是"缩小+蒸馏"而非"从零"：fuyi25 的 H3-Tiny（33B→17B/14B 结构化剪枝 + OKD 教师蒸馏，2026-11 发布）和 woodfireind 的 MiniStack（把 32B 文本编码器蒸馏成 Qwen3-VL-4B 学生 + MLP 投影头，消费卡 GGUF 推理栈）。没人从零做的四个原因：技术报告未发布（架构细节、数据规模、稀疏注意力配方全部缺失）、训练数据与 caption 管线不开放、H3 社区许可排除 EU/UK/美/韩且禁止用 H3 权重训练非 H3 系模型、以及视频预训练的数据量对单卡消费者超出两个数量级。
4. **24GB 的显存预算**（musubi int8 路线）：pruned INT8 底座 21GB（可换出 48/50 块）+ 文本编码器 Qwen3-VL-32B（NVFP4 15.7GB，仅缓存阶段驻留后释放）+ 视频 VAE int8_convrot 约 2.8GB（latent 缓存阶段驻留后释放）+ 激活（梯度检查点 + 0.25MP 后每步仅数百 MB 量级）+ 优化器状态（仅 rank-16 LoRA 参数，约 0.5GB，adamw8bit）。三个大组件峰值**互不重叠**，所以瓶颈不是总和而是"底座 + 激活"或"文本编码器"各自那一关。
5. **给 SuperTuner 的可执行判断**：在 `kpai-cui-api-1`（4090 24GB）上，用已就位的 Fizgig 环境训 H3 视频 LoRA **能跑**：73 帧 × 0.25MP 起步（Fizgig 24GB 档官方预算），数据用 3–5 段 5 秒 124 帧 24fps 视频时降到 0.25MP 且可能需 TREAD/块窗口；速度预期 124 帧 0.25MP 约 10–40 s/step（由多个社区实测点外推，24GB 上无公开直接数字，见 5.3），500 步量级训练 = 2–8 小时，单卡可接受。必须带 de-distill 适配器（Fizgig 默认已接 Circlestone/Ostris）或开启 guidance loss，否则训出来的 LoRA 在视频任务上会 wash out。

---

## 1. 社区真实案例盘点（问题 1）

### 1.1 案例总表

| # | 案例 | 显卡/内存 | 路线（训练器） | 任务 | 显存/速度实测 | 来源 |
|---|---|---|---|---|---|---|
| C1 | u/ashishsanu（Inline-Studio，omnichar 出品） | L4 4080 24GB / L40S / RTX PRO 4500 / T4 | 4-bit 底座 + 4-bit Qwen3-VL，latent+caption 预缓存 | **视频 clip LoRA**（17n+5 网格，0.92–4.5s clips + 静帧混训） | L4(24GB)：512px 静帧 20.55GB、1.81 s/step；512px clips（0.92–4.5s）20.4GB（未计时）；RTX PRO 4500：1s clip 20.9GB、3.01 s/step；500 步 clip run 约 27 分钟训练 + 7 分钟加载；T4(16GB)：12.7GB、16.2 s/step（conditioner 落 CPU） | [Reddit r/StableDiffusion 1vhy5vl](https://www.reddit.com/r/StableDiffusion/comments/1vhy5vl/)（117 分，2026-08-07）；[omnichar discussion #31](https://github.com/orgs/omnichar/discussions/31)（v1.2.64 发布说明：clips 每步约 4 倍成本、显存几乎不增） |
| C2 | u/diogodiogod（musubi-tuner CLI） | RTX 4090 24GB | pruned INT8 ConvRot 底座（~21GB）+ 15 block 换出 CPU | **图像** LoRA（1024×1024，非视频） | 峰值 ~19–20GB，rank/alpha 16，bf16，2 epochs 训成 | [Reddit 1vfa048](https://www.reddit.com/r/StableDiffusion/comments/1vfa048/)（2026-08-04，全文已抓 [R:\temp\h3-research\](https://github.com/) 存档） |
| C3 | u/DeliciousGorilla（Fizgig headless） | 训练：租 H200；渲染：RTX 3090 | Fizgig，pruned int8 FL2VA + Circlestone de-distill 适配器 | **视频 LoRA（角色，含说话/语音 clip）** | 40 epochs（3,520 步）41 分钟（H200）；渲染 8 秒 864×480 clip 约 4.5 分钟（8 步 + upscale + DLSS5） | [Reddit 1xbobrr](https://www.reddit.com/r/StableDiffusion/comments/1xbobrr/)（2026-10-21，419 分）；续帖 [1xdy95o](https://www.reddit.com/r/StableDiffusion/comments/1xdy95o/) |
| C4 | lcdrzxlcdrzx「LCDR」runbook（musubi-tuner discussion #1061） | RTX 3080 20GB（冒烟）/ RTX 3090 48GB（训练） | pruned INT8 ConvRot + `--block_swap_h2d_only` + 48–50 层换出 | **视频 LoRA（Ref2VA-Omni，73 帧）** | 20GB：仅管线验证档（1-step 冒烟跑通，`--max_train_steps 1`）；48GB：768×1344 73 帧 40 层换出稳定，**约 123 s/优化器步**（作者标注为单配置实测，非通用基准） | [musubi-tuner discussion #1061](https://github.com/kohya-ss/musubi-tuner/discussions/1061)（2026-08-16）；配套仓库 [lcdrzxlcdrzx/minimax-h3-lora-runbook](https://github.com/lcdrzxlcdrzx/minimax-h3-lora-runbook)（中文文档，vendor 中立） |
| C5 | Fizgig issue 用户（RTX 4090 24GB + 128GB 内存） | 4090 24GB | Fizgig，完整非 pruned FL2VA（仅能 4-bit 加载）+ 混合图+视频数据集 | **视频 LoRA** | 报告"完整非 pruned 的 subject identity、时间稳定性、运动学习显著好于 pruned 变体"，并提出对完整 66GB 检查点做 INT8 训练支持（closed/completed） | [Fizgig issue #391](https://github.com/shootthesound/Fizgig/issues/391)（2026-11-21） |
| C6 | 4090 24GB + 64GB 内存，ostris ai-toolkit | 4090 24GB | ai-toolkit | 视频 LoRA | **失败案例**：加载 32B Qwen3-VL/视频 VAE 时 access violation，物理内存掉到 <1GB，未解决（说明 24GB 卡跑 ai-toolkit 路线的内存需求不低） | [Reddit 1vxiw4d](https://www.reddit.com/r/StableDiffusion/comments/1vxiw4d/)（2026-08-24） |
| C7 | 4090 24GB，Fizgig H3-Image edit LoRA | 4090 24GB | Fizgig | 图像编辑 LoRA | 日志：「24.2 GB free < 27 GB the resident encoder peaks at — streaming layers host-to-device」后 device mismatch 崩（文本编码器 H2D 流式路径被 encode_text_with_references 绕过）；同数据 48GB 卡正常 | [Fizgig issue #732](https://github.com/shootthesound/Fizgig/issues/732)（2026-11-13） |
| C8 | DiffSynth-Studio NF4 量化 LoRA 训练 | 单卡（用户自报 480p 124 帧） | DiffSynth-Studio | 视频 LoRA | 官方答复（issue #1624）：不量化时 124 帧 480p FL2VA 训练约 **78GB**，pruned 版约 **53GB**——即 24GB 必须走量化/DeepSpeed/降规格 | [DiffSynth-Studio issue #1624](https://github.com/modelscope/DiffSynth-Studio/issues/1624) |
| C9 | u/newaccount47（推理对照） | 4090 24GB | ComfyUI ref2va int8 | 推理（非训练） | 1344×768 141 帧 pass1 约 43 s/step（权重流式）；1920×1080 pass2 崩；可行路线 1152×640 + 1.5x latent upscale + Turbo 0.2 + RTX VSR，6 秒 clip 约 9 分钟 | [Reddit 1xk6dh8](https://www.reddit.com/r/StableDiffusion/comments/1xk6dh8/)（2026-10-31） |

### 1.2 对"24GB 训视频 LoRA"这个具体问题的直接回答

- **有真实案例**：C1（Inline-Studio，24GB 卡 512px 视频 clip 训练实测）是最直接的证据；C3（Fizgig 视频 LoRA）和 C5（4090 训完整非 pruned 的视频+图像混合 LoRA）证明 4090 用户群确实在做 H3 视频 LoRA，只是大训练量往往外发 H200（C3），24GB 本机做小数据集迭代。
- **最低显存档位**（Fizgig 官方档，本地文档 `MINIMAX_H3.md` + [Fizgig issue #92](https://github.com/shootthesound/Fizgig/issues/92) 等）：≤12GB 走 4-bit；15GB int8 约 36 块换出；22GB int8 约 14 块换出；30GB int8 无换出。musubi-tuner 官方 README 的表述是「**12GB+ 图像训练、24GB+ 视频训练**」，内存推荐 64GB+（[musubi-tuner README](https://github.com/kohya-ss/musubi-tuner)；[issoh.co.jp 日文汇总](https://www.issoh.co.jp/tech/details/16096/) 同样转述"官方推荐视频训练 24GB+"）。
- **帧数/分辨率档位**（Fizgig 本地文档 4090 24GB 预算表）：≤56 帧可到 0.5MP；73–90 帧 ≤0.25MP；107–124 帧 ≤0.25MP（16GB 卡仅 ≤56 帧 0.25MP）。0.25MP 即 768×448 一档（短边 768p 按数据契约对齐到 32 的倍数）。
- **速度**：24GB 卡上没有公开的直接视频训练 s/step 数字。可用的锚点：1 秒 clip 512px 3.01–3.26 s/step（32GB/Blackwell 卡，C1）；24GB 卡静帧 1.81 s/step（C1 L4 实测）；Fizgig 12GB 卡（RTX 5070）int8 + 40 块 H2D 环形换出 **~1.1 s/step**（[Fizgig issue #101 附正文](https://github.com/shootthesound/Fizgig/issues/101)）；musubi 在 B200（大卡）修复 RoPE 后 124 帧 768×448 达 2.8 s/step、1376×768 达 13.2 s/step（[musubi-tuner PR 讨论](https://github.com/kohya-ss/musubi-tuner/issues/1029)，见 [roadmap #1029](https://github.com/kohya-ss/musubi-tuner/issues/1029)）——大卡数字说明"124 帧 0.25MP 在 24GB 上大约是个位数到二十几 s/step"，但 24GB 换出 48 块后没有公开实测，本报告一律标注为外推。
- **中文社区现状**：知乎/B站的 H3 内容几乎全部是**推理部署**（[知乎《MiniMax H3 本地部署保姆级教程：8G显存就能跑的开源视频模型》](https://zhuanlan.zhihu.com/p/2070799408728367658)、[知乎《MiniMax H3 解析（初版）》](https://zhuanlan.zhihu.com/p/2067559506637217893)），训练侧只有教程视频与 GUI 工具宣传（[B站 BV1B5sF6FERT《H3 专属角色 LoRA 训练全流程》](https://www.bilibili.com/video/BV1B5sF6FERT)、[CSDN《LoRA 训练大师 5.5+ 支持 H3 I2V LoRA 训练》](https://blog.csdn.net/2601_95544990/article/details/164146346)），**没有查到中文社区 24GB 视频 LoRA 的完整 runbook**；深度 runbook 全部在英文 GitHub/Reddit（C4 的 lcdrzxlcdrzx runbook 是其中最完整的 vendor 中立版本，文档语言为英文+中文注释混合）。

---

## 2. H3 视频 LoRA 的典型配置与完整 runbook（问题 2）

### 2.1 典型参数汇总

| 参数 | musubi-tuner（官方配方） | Inline-Studio/OmniChar | Fizgig（本地文档 + C3 实战） |
|---|---|---|---|
| 底座 | `minimax_h3_fl2va_bf16.safetensors`（~62GB 磁盘文件，加载时转 pruned/INT8） | FL2VA bf16（~62GB），永远 4-bit 进显存（11.7GB） | `minimax_h3_fl2va_pruned_int8_convrot.safetensors`（~21GB）或完整 66GB（仅 4-bit） |
| 任务 | `--task t2va`（text-to-video+audio）或 ref2va | t2va 为主，FL2VA 首尾帧可用 | Default（t2va）/ More Blocks / ref2va_omni |
| 网络 | LoRA，目标 = 50 个主 DiT block 的 attn.qkv_proj / attn.out_proj / mlp.fc1 / mlp.fc2 | rank 16 默认 | rank 8（Fast 预设）或 16；**训练块 20–49**（Default），More Blocks 6–49；块 0–5 任何人都不训（会变形体/拉偏色） |
| rank/alpha | 16/16 | 16 | 16（C3：rank 16 + Automagic v3 + EMA 0.98） |
| 学习率 | 1e-4（adamw8bit） | 默认配方 | Automagic v3（起点 1e-6 自适应）；C3 实测可用 |
| 步数/轮数 | `--max_train_epochs 16`（按数据集定） | 500 步（173 段 1s clip 示例） | 预设 50 epoch（Fast）/ 60 epoch（rank16）；C3：40 epoch = 3,520 步 |
| 数据规模 | 官方示例数据集级（数十~上百样本） | 173 段 1s 像素风 clip（`trojblue/test-HunyuanVideo-pixelart-videos`）或 26 图；最短 22 帧（0.92s），更短自动跳过 | C3：8 张静帧 + 14 段说话 clip + 45 段语音 clip；SuperTuner 规划：3–5 段 5 秒 124 帧 |
| 分辨率 | 32 对齐、17n+5 帧向下取整；bucket 由数据集决定 | 512px 与 768px 打包序列 310 行 vs 630 行，"相对权重可忽略"→ 同价 | 0.25MP（默认，比 1MP 每步便宜 4 倍）/ 0.5MP |
| 优化器/杂项 | `--optimizer_type adamw8bit`，bf16 混合精度，grad ckpt，`--blocks_to_swap 48`，`--block_swap_h2d_only`（冻结底座专用加速） | 同上 + 4-bit | TREAD token routing（clip 步块 2 把一半视频 token 移出序列、块 47 接回，45/50 块处理一半 token，[arXiv 2501.04765](https://arxiv.org/abs/2501.04765)）；每 clip 最清晰人脸帧加训为静帧；EMA 0.98 默认 |
| 蒸馏损失 | 必须三选一（见第 3 节）：training adapter / guidance loss / teacher matching | **无**（文档称 FL2VA 未蒸馏） | training adapter（Circlestone rank-64 或 Ostris rank-32，Fizgig 已内置选择） |

### 2.2 Runbook 一：musubi-tuner 官方视频 LoRA 配方（24GB 可用，int8 底座）

来源：[musubi-tuner docs/minimax_h3.md](https://github.com/kohya-ss/musubi-tuner/blob/main/docs/minimax_h3.md)（已抓全文至 `R:\temp\h3-research\minimax_h3_doc.md`，58.7KB，2026-11 当前 main）。

```bash
# 数据：dataset.toml，batch_size 必须 = 1（梯度累积）；帧数 17n+5，几何 32 对齐
# 视频 LoRA（风格/运动/概念类目标）：FL2VA + de-distill 适配器（或 guidance loss）
accelerate launch --num_cpu_threads_per_process 1 --mixed_precision bf16 \
  minimax_h3_train_network.py \
  --dataset_config /data/h3/dataset.toml \
  --task t2va \
  --dit /models/minimax_h3_fl2va_bf16.safetensors \
  --int8_convrot_base \                          # 24GB 卡必须：INT8 ConvRot 量化加载（~21GB）
  --base_weights /models/adapter.safetensors \   # de-distill 适配器（需 BF16 底座源；INT8 预量化件不能合并，见下）
  --network_dim 16 --network_alpha 16 \
  --sdpa --mixed_precision bf16 --gradient_checkpointing \
  --blocks_to_swap 48 \                          # 最多 48/50 块换出内存
  --block_swap_h2d_only \                        # 冻结底座专用 H2D 单向换出（需 grad ckpt；比经典 D2H 往返快，本地文档 block_swap.md）
  --optimizer_type adamw8bit --learning_rate 1e-4 \
  --max_train_epochs 16 --save_every_n_epochs 1 \
  --output_dir /data/h3/output --output_name h3-lora
# guidance loss 替代适配器（任意底座含 INT8 预量化件，不用第三方文件）：
#   --h3_guidance_loss_scale 4.0 --h3_guidance_loss_sigma_min 0.15 \
#   --h3_guidance_loss_uncond_cache /data/h3/uncond.safetensors   # 约 1.5x 步成本（~85% 步多一次 no-grad forward）
# 或 teacher matching（身份类目标，首尾帧/参考帧条件）：
#   --h3_teacher_matching --h3_teacher_conditions first,last
```

要点：
- 24GB 卡走这条路的完整配套（本地文档 memory & speed 表）：`--int8_convrot_base`（pruned 21GB）+ `--blocks_to_swap 48` + 文本编码器 `--text_encoder_blocks_to_swap 50`（只剩 embedding/vision tower/norms/两层缓冲常驻）+ 主机内存 ~64GB。文本编码器 NVFP4 件 ~15.7GB（缓存阶段驻留后释放）。
- musubi 的 INT8 ConvRot 底座在 32GB 卡上已验证"不 swap 恰好装下 ~32.1/32.6GiB"（[issue #1123](https://github.com/kohya-ss/musubi-tuner/issues/1123)，5090 报告），24GB 必须 swap 48 块。
- 已知坑（musubi issues，[列表存档 R:\temp\h3-research\mt-issues.json](https://github.com/kohya-ss/musubi-tuner/issues)）：
  - #1123：5090 Windows 首步挂起（training loop backward/optimizer/accelerate 特有，推理正常）；`--blocks_to_swap 48` 时曾触发「block 0 … on cpu」swap 线程 bug——24GB 用户正好落在必须开 48 块换出的档位，选版本时注意。
  - #1059（closed）：pruned INT8 ConvRot backward 的 cuBLAS 不支持问题，已有 BF16 临时路径。
  - #1161（open）：通用 OOM 修复进行中。
  - SDPA int32 溢出：打包序列 ≥ ~100k 行时（约 15 秒 @1344×768）静默读错内存出纯噪声，107 帧内安全——**24GB 卡做 0.25MP×124 帧不受影响**（已修复：超限自动 `.contiguous()`）。
  - #1135：缓存阶段只载视频 VAE encoder 的优化（省缓存期显存）。

### 2.3 Runbook 二：Inline-Studio/OmniChar 4-bit 路线（24GB 最省显存）

来源：[inlineresearch/Inline-Studio TRAINING.md](https://github.com/inlineresearch/Inline-Studio/blob/main/TRAINING.md)（已抓全文至 `R:\temp\h3-research\inline-train.md`）+ [inlinestudio.art 指南](https://inlinestudio.art/lora-training/minimax-h3)（已抓至 `R:\temp\h3-research\guide.txt`）+ [omnichar discussion #31](https://github.com/orgs/omnichar/discussions/31)。

- 启动：H3 只有一种可训底座 = **FL2VA bf16（磁盘 ~62GB 文件）**，加载时流式 4-bit 量化（AdaLN 分解后 40GB → 显存 11.7GB）；pruned/fp8 文件只能生成不能训（缺 timestep 路径）。启动固定 ~7 分钟（流式加载 + 逐块分解量化）。
- 三段式缓存，显存峰值互不重叠：① latent 缓存（fp32 视频 VAE）峰值 10.8GB 后卸载；② caption 缓存（Qwen3-VL 32B 4-bit）峰值 20.5GB 后卸载；③ 训练 11.7GB（4-bit 底座 + 激活）。**所以 512px、768px、视频 clip 的显存几乎一样**——瓶颈是 32B conditioner 那一关，24GB 卡能常驻它。
- 数据：17n+5 网格 24fps，向下取整，最低 22 帧（0.92 秒）；更短的自动跳过并记录片名；clip 从起点截取一次固定窗口；caption 自动取中间帧；音频不训；静帧 + clip 可混同一数据集。
- 实测（12 步 rank16 batch1 grad ckpt，`max_memory_allocated`）：512px 静帧 L40S 20.6GB / **L4(24GB) 20.55GB** / RTX PRO 4500 20.49GB / T4 12.7GB；512px clips 0.92–4.5s 全部 20.4GB（L4）；173 段 1s clip 500 步实测 20.9GB（RTX PRO）。
- 速度：静帧 1.81 s/step（L4 24GB）；1 秒 clip 3.26 s/step（Blackwell，≈静帧 4.5 倍）；1500 步静帧 L4 约 45 分钟，500 步 clips 约 27 分钟 + 7 分钟加载。
- 16GB 卡：conditioner 落 CPU 后峰值 12.7GB 但 16.2 s/step（T4 实测），caption pass 1 分钟 → 19 分钟，需 64GB 内存；FAQ 原文：「24GB 是门槛」。
- 该路线的蒸馏立场与 musubi 相反（见第 3 节冲突说明）。

### 2.4 Runbook 三：Fizgig（SuperTuner 当前环境，本机文档 + C3 实战）

来源：本地 `.drafts/Fizgig/docs/MINIMAX_H3.md`（已验证全文，230 行）+ [Reddit 1xbobrr](https://www.reddit.com/r/StableDiffusion/comments/1xbobrr/)（C3）。

- 档位（VRAM Auto）：~30GB int8 无 swap / ~22GB int8 约 14 块 swap / ~15GB int8 约 36 块 / ≤12GB 4-bit；**单向 block swap 比往返快 ~6.4 倍**。
- 24GB（4090）clip 预算：≤56 帧 up to 0.5MP；73–90 帧 ≤0.25MP；107–124 帧 ≤0.25MP；clip 每步成本 22 帧 ≈ 7× 静帧、124 帧 ≈ 37× 静帧；24GB 卡训练预览钳制 22 帧。
- 预设：Fast（LoRA rank 8、50 epoch、0.25MP、Automagic v3 起点 1e-6）/ rank16 60 epoch / Style；训练适配器默认接 Circlestone（rank 64）或 Ostris（rank 32）de-distill 适配器。
- 数据契约（H3）：.mp4 严格 24fps，帧数 17n+5，宽高 32 的倍数，短边 768p（开源权重档），音频 32kHz。
- C3 完整实战（Fizgig headless，4090 用户群可复制的参数组合）：rank 16 + Automagic v3 + Circlestone 适配器 + EMA 0.98，40 epoch（3,520 步），pruned int8 FL2VA；数据 = 8 张 Z-Image Turbo 静帧 + 脸部裁剪 + 14 段说话 clip（Seedance 生成）+ 45 段语音 clip；训练租 H200 41 分钟；渲染 3090：864×480、8 步、DMAD 4-step LoRA + 3D latent upscale 2MP + 2 步 refine 0.4 + DLSS5，8 秒 clip 约 4.5 分钟。经验：LoRA 强度 0.8 是甜点；训练器内置预览不可信（蒸馏基座的中间态预览会"过曝"）；RefMod 会继承参考照片的布光；二 pass 会丢克隆语音。

### 2.5 Runbook 四：lcdrzxlcdrzx 20GB 冒烟配置（musubi-tuner，最小可跑验证）

来源：[musubi-tuner discussion #1061](https://github.com/kohya-ss/musubi-tuner/discussions/1061)。20GB 卡（RTX 3080，Win10）验证"管线能不能跑通"的 1 步配置：

```bash
accelerate launch --num_cpu_threads_per_process 1 --mixed_precision bf16 \
  minimax_h3_train_network.py \
  --int8_convrot_base \
  --h3_training_mode ref2va_omni \
  --network_module networks.lora_minimax_h3 \
  --network_dim 16 --network_alpha 16 \
  --sdpa --mixed_precision bf16 --gradient_checkpointing \
  --blocks_to_swap 50 --block_swap_h2d_only \
  --block_swap_ring_size 1 --block_swap_granularity layer \
  --optimizer_type AdamW8bit --learning_rate 1e-4 \
  --save_state --max_train_steps 1        # 73 帧数据
```

配套：48GB（RTX 3090）768×1344 73 帧从 `--blocks_to_swap 24` 起步，OOM 则 32 → 40；40 层换出稳定但 ~123 s/步（PCIe 往返，单配置实测）。该 runbook 明确警告 [issue #1060](https://github.com/kohya-ss/musubi-tuner/discussions/1060)：训练/验证共享 cache 目录会互相泄漏样本，必须分 `cache/train` 与 `cache/val`。仓库 [lcdrzxlcdrzx/minimax-h3-lora-runbook](https://github.com/lcdrzxlcdrzx/minimax-h3-lora-runbook) 提供 verify_environment.py / verify_safetensors.py / dataset-train.example.toml / train.example.sh。

---

## 3. 蒸馏/少步推理 与 普通 flow-matching LoRA 的区别（问题 3）

### 3.1 官方立场（musubi-tuner 文档，已抓全文）

> "The released H3 checkpoints are CFG-distilled … a LoRA trained on the plain flow-matching target pulls the model out of it. Video training then washes out and loses prompt adherence; image training breaks structurally within about 50 steps. **Plain flow training is therefore not offered as a recipe.**"
> —— [musubi-tuner docs/minimax_h3.md](https://github.com/kohya-ss/musubi-tuner/blob/main/docs/minimax_h3.md)

即：H3 发布检查点内置了 CFG 蒸馏（推理时不需要双分支引导）。如果你用普通 flow-matching 目标（纯噪声回归、无引导项）训 LoRA，LoRA 会把模型拖出蒸馏状态：视频任务上表现为生成内容"洗白"、丢失提示词遵循；图像任务上约 50 步内就结构性崩坏。Ostris AI 的教程视频（[YouTube 8Ug0dA4jXyY](https://www.youtube.com/watch?v=8Ug0dA4jXyY)）台词与之呼应：「这些模型不是 turbo 但做了 guidance 蒸馏」。

注意区分两个概念，社区经常混用：
- **Turbo/少步推理 LoRA**（如 larryvrh 的 `minimax_h3_turbo_v4_step600_ema`，~780MB；Kijai 的 Lightx2v 4 步 Turbo LoRA，[知乎 p/2069902435284415811](https://zhuanlan.zhihu.com/p/2069902435284415811)）：这是**推理加速**权重，把 20–50 步压到 4–8 步，由 MiniMax 官方/社区蒸馏发布，**不是训练方法**。
- **训练侧的蒸馏问题**：训 LoRA 时目标函数是否保留内置 guidance。这才是消费卡训练真正要处理的。

### 3.2 musubi-tuner 提供的三种解法（Table A）

| 方法 | 机制 | 成本 | 约束 |
|---|---|---|---|
| ① Training adapter（de-distill LoRA） | 加载第三方 de-distill 适配器为额外基座权重（`--base_weights`），它补偿"蒸馏状态 → 普通训练目标"的偏移 | 最便宜（一个 ~310MB 文件） | 需要 BF16 底座源（INT8 预量化件不能合并适配器）；依赖第三方产物 |
| ② Guidance loss | 训练时按 `--h3_guidance_loss_scale 4.0` 叠加条件/无条件差异项，用 `--h3_guidance_loss_uncond_cache` 缓存无条件 latent | ~1.5× 步成本（约 85% 的步多一次 no-grad forward） | 任意底座可用（含 INT8 预量化件），不需要第三方文件 |
| ③ Teacher matching | student（恒为 `--task t2va`）匹配 teacher 的条件输出：`--h3_teacher_conditions first,last`（首尾帧）/ `ref`（参考帧，会复制视频真实音频）/ `subject_ref`（身份，图像 target 配 lr 3e-4、warmup 50、~500 步配方） | 每步多一次 no-grad forward | 适合"外观不能写进 caption"的身份类目标 |

de-distill 适配器（Diffusers 格式，文件名里的 rank 即网络 rank、无 alpha）：
- [circlestone-labs/MiniMax-H3-Image-Training-Adapter](https://huggingface.co/circlestone-labs/MiniMax-H3-Image-Training-Adapter)：FL2VA，rank 64，README 明确反对再叠 guidance loss（二选一）；
- [ostris/minimax_h3_training_adapter](https://huggingface.co/ostris) v2：FL2VA，rank 32（ai-toolkit 0.13.4 生成）；
- [ostris minimax_h3_ref2va_training_adapter](https://huggingface.co/ostris) v1：Ref2VA，rank 16（ai-toolkit 0.12.23）。

Fizgig 把 ① 做成了开关（本地文档：training adapter 默认提供 Circlestone/Ostris 二选一）；C3 实战用的就是 Circlestone 适配器，40 epoch 3,520 步没有 wash out 迹象（其 18 条角色 clip reel 提示词遵循正常，[1xdy95o](https://www.reddit.com/r/StableDiffusion/comments/1xdy95o/)）。

### 3.3 社区怎么看待与实测

- HuggingFace [MiniMax-H3 discussion #88](https://huggingface.co/MiniMaxAI/MiniMax-H3/discussions/88)（AndroYD 2026-08-18 提问 + muchov 8/24 长评）：「发布权重是蒸馏的，fine-tune/LoRA notoriously not good，产生弱/坏结果」；muchov 列出 8 个未公开的关键量（teacher CFG 尺度、guidance 调度、无分支构造等），并明说**社区现有的 contrastive guidance objectives / base-preservation losses / de-distillation adapters / frozen-base drift losses 都只是近似**——即没有官方"完美解法"，de-distill 适配器是当前最实用的近似。[#97](https://huggingface.co/MiniMaxAI/MiniMax-H3/discussions/97)（muchov，2026-08-30）直接请求官方发布 pre-distillation 基座权重。
- [#27](https://huggingface.co/MiniMaxAI/MiniMax-H3/discussions/27)（ka1029，2026-08-03，IAmIronMan42/MiniMax-H3-FineTuning 150 行 SFT trainer，latent caching + 官方 Diffusers 集成）给出独立验证与操作细节：蒸馏模型可以微调（heads-only 与 LoRA 均验证通过，~30 秒 clip 的 LoRA run 含真实音频 loss 正常）；**符号约定 timestep=1−σ、target=x₀−ε，写错 loss 会升且模型快速损坏**；别过训——长跑会缓慢洗掉内置 guidance，故 lr ≤ 1e-5（全参微调档）、限步数、按视觉 A/B 选 checkpoint；未见过模糊（除非过训或喂低清/放大目标帧）。
- [Fizgig issue #116](https://github.com/shootthesound/Fizgig/issues/116) / [#142](https://github.com/shootthesound/Fizgig/issues/142)：Ostris vs Circlestone 适配器对比讨论（无决定性结论，C3 选 Circlestone 效果好）。
- 冲突说明（必须让项目知道）：**Inline-Studio 文档声称 H3 FL2VA「未蒸馏 → 无需 training adapter、无 turbo drift」**（`R:\temp\h3-research\inline-train.md` FAQ 节），与 musubi 官方文档的"CFG-distilled，必须带 adapter/GL"直接矛盾。两者不可能同时对。按 HF #88 的社区实测（裸训 LoRA 结果差）与 musubi/ai-toolkit/Fizgig 三家一致立场，**执行建议：在 24GB 上无论走哪条训练路线都带上 de-distill 适配器或开启 guidance loss**；如果将来 Inline-Studio 路线实测裸训确实不 wash out，再回查其量化/缓存流水线是否隐式改变了训练动态。
- 实测对比的公开证据很少：能找到的"适配器 vs 无适配器"直接 A/B 只有 #27 的间接结论（裸 LoRA/heads-only 能跑但长跑洗 guidance）和 #88 的定性抱怨；Fizgig #142 是选型讨论不是 A/B 数据。这是本报告查不到硬对比数据的部分（见第 6 节"查透与否"）。

---

## 4. "预训练一个 H3 架构的小模型"有没有人做（问题 4）

**结论：没有人把 H3 架构缩到 1–3B 从零预训练。社区做过的是两件"缩小 + 蒸馏"的事，都不是从零：**

| 项目 | 做什么 | 性质 | 来源 |
|---|---|---|---|
| fuyi25/H3-Tiny（2026-11-19/20） | 33B → 17B → 14B 结构化剪枝：AdaLN 低秩化（rank-8，13B AdaLN 分支 → 44M，无需数据）+ 删 8/50 块（保护音频依赖块）+ FFN 14336 → 9792 通道。17B 纯剪枝零训练可用（~50 步对齐）；14B 需要 OKD（以 33B 为 teacher 的蒸馏）才能恢复质量；另有 6 步 few-step 蒸馏版。权重仍归 H3 Community License | **剪枝 + 蒸馏**，依赖 33B teacher，非从零；且 14B 对消费卡仍偏大 | [github.com/fuyi25/H3-Tiny](https://github.com/fuyi25/H3-Tiny)（有 arXiv 页与 ComfyUI 单文件） |
| woodfireind/MiniMax-H3-GGUF-MiniStack | 消费卡（Intel Arc A770 16GB）GGUF 推理栈：AdaLN-pruned DiT（≈18.7B）Q4_K_M + **把 32B Qwen3-VL 蒸馏成 Qwen3-VL-4B 学生 + MLP 2560→4096→5120 投影头**（2,500 条 teacher dump 训练，val_cos 0.9310）+ 丢弃 audio VAE（输出无声） | 社区里唯一"训练出 H3 架构小部件"的案例，但训的是**文本编码器学生**，且是蒸馏不是预训练 | [HuggingFace MiniMax-H3 仓库关联文件（woodfireind/MiniMax-H3-GGUF-MiniStack）](https://huggingface.co/MiniMaxAI/MiniMax-H3) |
| 对照：[loractl issue #204](https://github.com/laurigates/loractl/issues/204) | Rust 训练器作者提出"4B trunk + 2560→5120 投影"替代 32B 编码器的设想 | 仅设想，无人验证训练侧效果 | 同左 |

**为什么没人从零训 1–3B 的 H3 架构小模型（四个原因，按重要性排序）：**

1. **架构信息不完整**：官方 README（[MiniMax-AI/MiniMax-H3 GitHub](https://github.com/MiniMax-AI/MiniMax-H3) / [HF](https://huggingface.co/MiniMaxAI/MiniMax-H3)）给出的是 33B dense 单流 Omni-Transformer、~13B 参数在 AdaLN 分支、H3-VisualVAE f16t4d24（空间 16×/时间 4×/24 通道，patchify 后有效空间 32×）、H3-AudioVAE 32kHz→40Hz latent、编码器 = Qwen3-VL-32B 第 50 层 hidden、MM-RoPE(t,h,w)；但**稀疏注意力在训练里用过、开源版只给全注意力推理**，H3-Context-IR（推理时的上下文系统）完全没开源（只给 API），完整 tech report 截至 2026-10 仍未发布（官方页面仍写"即将"；[charles2530.github.io 2026-10-13 解析文](https://charles2530.github.io) 确认没有任何参数量细节/数据规模/loss/硬件披露）。架构照不全，从零训出来的东西不是 H3。
2. **数据与 caption 管线不开放**：官方披露的预训练范式是"任务统一 + 真实自然数据 + 自然语言表达参考关系"，caption 管线是把 100K token 推理蒸馏到均值 ~4K token 的内部流程，数据集、规模、配比全部未公开。视频模型的预训练瓶颈就是数据，没有数据就没有"从零"。
3. **许可**：H3 社区许可排除 EU/UK/美国/韩国，年收入超 2000 万美元需书面授权，且**禁止用 H3 产出/权重训练非 H3 系模型**。一个从零训的"H3 架构 1–3B"如果想接入 H3 生态（复用 H3 的 VAE/编码器接口），实际上会用到 H3 组件，落在许可灰区；如果完全不用 H3 组件，那它就不是 H3 架构，只是"长得像"。这个许可结构对"复刻"不友好。
4. **算力现实**：即便是 1–3B 的视频 DiT，有意义的预训练也需要百万级 clip 小时量级的数据与多机训练。H3-Tiny 的路径（剪枝 + 33B teacher 蒸馏）恰恰是"在拿不到数据和完整配方的情况下，消费者唯一能复制的缩小路径"——它依赖 teacher，所以本质仍是蒸馏。

**对 SuperTuner 阶段 3 的含义**：「预训练一个 H3 架构的小模型」在社区里没有先例且四个原因短期都不会消失；可行的小模型路线只有两条——(a) 跟随 H3-Tiny 式"剪枝 + 蒸馏"缩小（产物仍归 H3 许可、依赖 33B teacher）；(b) 放弃 H3 架构，预训练一个全新的小视频模型（AGENTS.md 阶段 3 的原始表述"预训练一个全新的视频模型"才是社区有先例的方向，参见 `docs/research/11-lowvram-dit-pretraining.md`）。

---

## 5. 4090 24GB 上的显存预算分解与上限组合（问题 5）

### 5.1 组件分解（musubi-tuner int8 路线，24GB 配置）

| 组件 | 大小 | 24GB 卡上的处置 |
|---|---|---|
| DiT 底座（pruned INT8 ConvRot） | ~21GB（BF16 pruned ~40GB → INT8 ~21GB；ConvRot 版 66→34GB 但 block-swap 步时间约减半） | **换出 48/50 个 block 到内存**，显存只常驻 ~2–10 个 block + 激活（`--blocks_to_swap 48` + `--block_swap_h2d_only`）；32GB 卡可不 swap（实测 ~32.1/32.6GiB 恰好装下，[issue #1123](https://github.com/kohya-ss/musubi-tuner/issues/1123)） |
| 文本编码器 Qwen3-VL-32B | BF16 ~48–50GB / INT8 ~25GB / NVFP4 ~15.7GB | 仅缓存阶段驻留，`--text_encoder_blocks_to_swap 50` 后只剩 embedding/vision tower/norms/两层缓冲常驻；缓存完成即释放 |
| 视频 VAE（int8_convrot） | ~2.8GB（fp16 版 4.9GB；解码速度 ~60%、显存减半） | latent 缓存阶段驻留后卸载（musubi #1135 优化为缓存期只载 VAE encoder） |
| 音频 VAE | ~605MB | 推理/缓存期 |
| 激活（bf16，grad ckpt，0.25MP） | 每步数百 MB–数 GB（随帧数×分辨率线性涨） | 梯度检查点压住；TREAD（Fizgig）让 45/50 块只处理一半视频 token，直接砍 clip 步的激活 |
| 优化器/梯度 | 只针对 LoRA 参数（rank16 约几十 M 参数），adamw8bit 后 ~0.5GB | 常驻 |
| 主机内存 | swap 缓存 + 文本编码器换出页 | **需 64GB+**（musubi README 官方建议；Fizgig #732 显示 24.2GB 空闲显存下 32B 编码器仍要"逐层 H2D 流式"） |

三条路线的 24GB 峰值对照（实测）：

| 路线 | 底座驻留 | 24GB 卡实测峰值 | 瓶颈关 |
|---|---|---|---|
| Inline-Studio 4-bit | 11.7GB | **20.55GB**（512px 静帧，L4）/ 20.4GB（512px clips 0.92–4.5s） | caption 缓存的 32B 4-bit 编码器 20.5GB（与训练峰不重叠） |
| musubi int8（24GB 需 48 块 swap） | ~2–10 个 block + 激活 | 无公开 24GB 视频实测；静帧 19–20GB（C2，15 块 swap，1024×1024 图像）；32GB 卡不 swap 装下 ~32.1GB | swap 带宽 + 激活 |
| Fizgig int8（22GB 档 14 块 swap） | ~14 块换出 | 4090 预算：107–124 帧 ≤0.25MP 可跑（本地文档表）；4-bit 档（≤12GB 卡）24GB 下富余 | swap 带宽 |

### 5.2 24GB 能跑的最大"分辨率 × 帧数"组合

| 路线 | 组合上限（24GB，0.25MP ≈ 768×448） | 依据 |
|---|---|---|
| Inline-Studio 4-bit | 512px（任意 MP 档）× 4.5 秒 clip（73 帧）实测 20.4GB；768px 静帧实测 20.55GB；768px 长 clip 未测（显存随分辨率变化小，预计 768px × 73 帧可行，124 帧未测） | C1 + TRAINING.md 基准表 |
| Fizgig int8 | ≤56 帧 × 0.5MP；73–90 帧 × 0.25MP；**107–124 帧 × 0.25MP**（24GB 档官方预算） | 本地 `MINIMAX_H3.md` 预算表 |
| musubi int8 | 124 帧 × 768×448（0.25MP）+ 48 块 swap 理论上可跑（B200 上该规格 2.8 s/step；24GB 无公开实测）；1344×768 档仅限 107 帧内（SDPA int32 溢出边界，~100k 行） | musubi docs + issue 存档 |

**给本项目（3–5 段 5 秒 124 帧 24fps 数据）的建议档位**：短边 768p × 124 帧在 0.25MP 下是 24GB 的天花板组合（Fizgig 档内）；若 OOM，按顺序降：① 开 TREAD/块窗口（Default 20–49）；② 124 帧 → 90 帧（5.25 秒）；③ 分辨率 768×448 → 640×384。Inline-Studio 路线则是 512px × 124 帧最稳（其 4.5s/73 帧已实测，124 帧未测）。

### 5.3 速度预期（24GB，视频训练）

| 锚点（实测） | 规格 | 来源 |
|---|---|---|
| 1.81 s/step | 24GB 卡，512px 静帧，4-bit 底座 | C1（L4） |
| 3.01–3.26 s/step | 32GB/Blackwell 卡，1 秒 clip 512px | C1 |
| ~1.1 s/step | 12GB 卡（RTX 5070），int8 + 40 块 H2D 环形换出 | [Fizgig issue #101](https://github.com/shootthesound/Fizgig/issues/101) 附正文 |
| 2.8 / 13.2 s/step | B200，124 帧 768×448 / 1376×768（RoPE 修复后） | [musubi #1029](https://github.com/kohya-ss/musubi-tuner/issues/1029) |
| 11.7 s/step | 5090 32GB 推理，544×960×124（同 int8 权重） | [musubi #1123](https://github.com/kohya-ss/musubi-tuner/issues/1123) |
| 123 s/step | 48GB 3090，768×1344×73f，40 层 PCIe 换出（最差案例） | [musubi #1061](https://github.com/kohya-ss/musubi-tuner/discussions/1061) |
| 43.4 s/step | 96GB 卡 CPU offload 模式（反面参照） | [Reddit 1vgb0em](https://www.reddit.com/r/StableDiffusion/comments/1vgb0em/) |

24GB 训练 124 帧 0.25MP 的合理预期区间是 **~10–40 s/step**（由 12GB 卡 1.1 s/step 的静帧锚点 × 37 倍 clip 成本系数外推上限，由 B200 大卡锚点与 5090 推理锚点外推下限）；500 步 ≈ 1.5–6 小时。**这个数字是外推，24GB 上没有公开直接实测**——建议在本项目阶段 1 首跑时直接计时回写本节。

---

## 6. 查透与否的自评

**已查透（有硬证据 + 来源）**：
- Q1 社区 24GB 视频 LoRA 案例：Inline-Studio 24GB clip 训练实测（C1）、Fizgig 4090 完整非 pruned 视频+图像训练用户（C5）、lcdrzxlcdrzx 20/48GB runbook（C4）均已定位到原文；最低显存档位表、帧数/分辨率预算表、各卡速度锚点齐全。
- Q2 典型配置：musubi/Fizgig/Inline-Studio 三套完整 runbook 全部拿到原文并贴出（2.2–2.5 节）。
- Q5 显存预算：三条路线的组件分解与 24GB 上限组合都有实测或官方文档支撑（5.1/5.2 节）。
- Q4 预训练：检索面覆盖中英文（GitHub/HF/Reddit/知乎/B站/日文站），确认"无 1–3B 从零预训案例"，最近邻 H3-Tiny/MiniStack 已核实原文；官方 README 的架构披露边界也核实（tech report 截至 2026-10 未发布）。

**查不透/留白（如实声明）**：
1. **24GB 卡上 musubi/Fizgig int8 路线的视频训练 s/step 没有公开直接数字**，5.3 节的 10–40 s/step 是外推区间，需要本项目首跑实测校准。
2. **de-distill 适配器 vs guidance loss vs 裸 flow-matching 的严格 A/B 实测对比不存在**（公开材料只有定性抱怨 #88、#27 的操作经验和 Fizgig #142 的选型讨论）；Inline-Studio 与 musubi 对"FL2VA 是否蒸馏"的文档冲突未获官方裁决，本报告按 musubi 立场给出执行建议。
3. LCDR 的 note.com 日文原帖未能定位（两轮 site:note.com 直搜全部假命中），但已通过 exa 定位其 GitHub 身份 lcdrzxlcdrzx 并抓到其完整 runbook（discussion #1061 + 仓库），note.com 原文只是同一内容的镜像，不影响结论。
4. musubi-tuner 的 GitHub Discussions 列表页 API 不可用，30 条可见讨论里没有 H3 视频训练专帖，更旧的讨论页未穷尽翻页；Reddit 侧只做了标题+正文级核实，未逐条核对 71 条评论（C1 帖）里的补充实测。
5. 知乎/B站无 24GB 视频 LoRA 完整 runbook（内容全是推理部署与 GUI 宣传），中文侧证据链弱于英文侧，这本身也是一个结论（中文社区在 H3 训练侧没有形成深度内容）。

---

## 附：来源清单（按出现顺序）

- [musubi-tuner docs/minimax_h3.md](https://github.com/kohya-ss/musubi-tuner/blob/main/docs/minimax_h3.md)（官方 H3 训练文档，已抓全文）
- [musubi-tuner README](https://github.com/kohya-ss/musubi-tuner)（24GB+ 视频训练硬件要求）
- [musubi-tuner issue #1029（H3 Support Roadmap）](https://github.com/kohya-ss/musubi-tuner/issues/1029)
- [musubi-tuner discussion #1061（LCDR/lcdrzxlcdrzx 20GB/48GB runbook）](https://github.com/kohya-ss/musubi-tuner/discussions/1061)
- [lcdrzxlcdrzx/minimax-h3-lora-runbook](https://github.com/lcdrzxlcdrzx/minimax-h3-lora-runbook)
- [musubi-tuner issue #1123 / #1059 / #1161 / #1135 / #1039](https://github.com/kohya-ss/musubi-tuner/issues)
- [Reddit r/StableDiffusion 1vhy5vl（Inline-Studio 24GB clip 训练实测）](https://www.reddit.com/r/StableDiffusion/comments/1vhy5vl/)
- [inlineresearch/Inline-Studio TRAINING.md](https://github.com/inlineresearch/Inline-Studio/blob/main/TRAINING.md)
- [inlinestudio.art/lora-training/minimax-h3 指南](https://inlinestudio.art/lora-training/minimax-h3)
- [omnichar discussion #31（v1.2.64 发布）/ #43 / #27](https://github.com/orgs/omnichar/discussions/31)
- [Fizgig issue #391 / #732 / #372 / #92 / #101 / #116 / #142 / #264](https://github.com/shootthesound/Fizgig/issues)
- [Fizgig docs/MINIMAX_H3.md（本地已验证副本 .drafts/Fizgig/docs/MINIMAX_H3.md）](https://github.com/shootthesound/Fizgig)
- [Reddit 1vfa048（4090 24GB 图像 LoRA）/ 1xbobrr + 1xdy95o（Fizgig 视频 LoRA 实战）/ 1vxiw4d（ai-toolkit 4090 崩溃）/ 1vgb0em（96GB OOM）/ 1xk6dh8（4090 24GB 推理）](https://www.reddit.com/r/StableDiffusion/)
- [HuggingFace MiniMax-H3 discussions #27 / #88 / #97](https://huggingface.co/MiniMaxAI/MiniMax-H3/discussions/27)
- [circlestone-labs/MiniMax-H3-Image-Training-Adapter](https://huggingface.co/circlestone-labs/MiniMax-H3-Image-Training-Adapter)
- [DiffSynth-Studio issue #1624](https://github.com/modelscope/DiffSynth-Studio/issues/1624)
- [loractl issue #204](https://github.com/laurigates/loractl/issues/204)
- [MiniMax-AI/MiniMax-H3（GitHub / HF 官方 README）](https://github.com/MiniMax-AI/MiniMax-H3)
- [fuyi25/H3-Tiny](https://github.com/fuyi25/H3-Tiny)
- [YouTube 8Ug0dA4jXyY（Ostris AI Ref2VA LoRA 教程）](https://www.youtube.com/watch?v=8Ug0dA4jXyY)
- [issoh.co.jp（musubi 24GB 推荐转述 + SGLang 4090 推理实测）](https://www.issoh.co.jp/tech/details/16096/) / [vfx-desk.com（4090 推理速度）](https://vfx-desk.com/articles/minimax-h3-speed-lora-4090-numbers) / [sokugame.com（1 图 LoRA）](https://sokugame.com/blog/h3lora-musubi-oneframe/)
- 中文：[知乎部署教程](https://zhuanlan.zhihu.com/p/2070799408728367658) / [知乎解析](https://zhuanlan.zhihu.com/p/2067559506637217893) / [知乎 Kijai Turbo LoRA](https://zhuanlan.zhihu.com/p/2069902435284415811) / [B站 H3 角色 LoRA 教程](https://www.bilibili.com/video/BV1B5sF6FERT) / [CSDN LoRA 训练大师](https://blog.csdn.net/2601_95544990/article/details/164146346)
