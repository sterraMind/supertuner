# 调研 11：低显存消费卡上 DiT 视频模型预训练可行性

- 日期：2026-11-27
- 调研代理：dit-lowvram-pretrain（SuperTuner 智能体团队，受 lead 委派）
- 任务：回答「在单张 12–24GB 消费级显卡（如 RTX 3090/4090）上从零预训练 DiT 架构 AIGC 视频模型，有没有可行方案」
- 读者：SuperTuner 阶段 3 规划者。本文只做调研与估算，不构成动手指令；阶段 1（H3 LoRA 出真视频）与阶段 2（评测闭环）的优先级不受本文影响。
- 标注约定：直接来自来源的数字附来源编号（见第 10 节）；由本文推算的数字标「推算」并给出推导；本轮没有核实到一手资料的标「未查实」。
- 资料质量说明：research 工具多轮只返回摘要级结果（抓取被代理拦截），一手细节主要来自 GitHub issue 原文、arXiv 论文与 exa 全文检索。证据等级整体为中等偏弱，结论按数量级理解，不要当作精确数字使用。

## 1 结论（先看这里）

1. **从零预训练一个通用质量的视频 DiT，在单张 24GB 消费卡上没有公开先例，数量级上不可行。**最小公开可复现项目 Open-Sora 1.2（1.1B 参数）官方报告消耗约 35,000 H100 GPU 小时（来源 14、16），按 H100 与 4090 有效算力约 4.6–6 倍的差距换算，单张 4090 需要约 18–22 年。商用量级的 Open-Sora 2.0（11B）预算 20 万美元、4,160 个 H200 显卡日（来源 15），换算单 4090 约 52–68 年。
2. **玩具级从零预训练可行，且有开源先例。**minisora 在 64×64 的 DeepMind Lab 与 128×128 的 Minecraft 数据上从零训练小型视频 DiT，单机 torchrun 即可启动（来源 17）。图像域已有单卡从零训练文生图 DiT 的研究框架 Asuka-FM（来源 23），视频域还没有对应的成熟方案。消费卡从零训练的现实上限是「窄域、低分辨率、0.1–0.3B 参数」的玩具模型，用来跑通流程，产不出通用质量视频。
3. **全量微调（更新全部参数）在 24GB 上只对 2B 以下模型临界可行。**按 AdamW 全量训练每参数约 16 字节、8-bit Adam 约 6 字节的经验公式（来源 29、30）推算：1.3B 模型配合 8-bit Adam、梯度检查点、VAE latent 预编码后约 11–16GB，临界可行；5B 约 30GB 起步，不可行；13B/14B 权重本身（bf16 26–28GB）就装不下。社区在 24GB 上的一手训练案例几乎全是 LoRA（来源 1、4、5、6），1.3B 级全量训练的一手案例没有查实到。
4. **LoRA 微调是 24GB 上成熟且文档充分的路。**Wan2.1 1.3B LoRA 约 12–16GB（来源 1、4、5），HunyuanVideo 13B LoRA 标注最低 24GB（来源 6），LTX 2.3 LoRA 最低 24GB（rank 32 以下，来源 8），Wan 2.x 全系被 musubi-tuner 支持（来源 7）。
5. **续训（从开源权重继续训练）是消费卡上最接近「预训练」的现实路线。**Self-Forcing 在单张 RTX 4090 上从 Wan 系权重训练自回归视频扩散并实现流式生成（来源 27）。想要「自己的小视频模型」，应当从开源小模型权重（Wan2.1-1.3B、LTX-2B 量级）做全量续训或域内续训；认真规模的预训练走租卡。
6. **对 MiniMax-H3：33B/剪枝 20B 在 24GB 上只能做 LoRA 后训练（阶段 1 已跑通）；从零预训练「小 H3」单卡不可行**（推算：1.5B 简化版按实际视频训练数据量需 10^21–10^22 FLOPs，即单 4090 约 4–22 年）；可行选项是玩具级流水线验证、租用 8×H100 数周到数月预训练 0.5–1.5B 小模型，或继续用 H3 权重做许可允许范围内的后训练。

## 2 四种训练方式的定义与 24GB 可行性总表

本文严格区分四种说法，避免混用：

| 方式 | 定义 | 24GB 单卡可行性 | 代表证据 |
|---|---|---|---|
| LoRA 微调 | 冻结主干参数，只训练低秩增量 | 可行，成熟 | Wan 1.3B 约 12–16GB（来源 1/4/5）；HunyuanVideo 13B 最低 24GB（来源 6） |
| 全量微调 | 从已有权重出发，更新全部参数 | 2B 以下临界可行（推算）；5B 以上不可行 | diffusion-pipe 文档写明 SDXL 全量微调需要 48GB、用 2×24GB 流水并行（来源 3）；视频 DiT 的 1.3B 级全量一手案例未查实 |
| 续训（continual pretraining） | 从开源权重出发，用较大规模数据继续训练 | 1.3B 级临界可行，先例罕见但存在 | Self-Forcing 单 4090（来源 27） |
| 从零预训练 | 随机初始化开始预训练 | 仅玩具级（≤0.3B、窄域）；通用质量不可行 | minisora（来源 17）；Open-Sora 集群数据（来源 14/15/16） |

## 3 消费卡公开案例盘点（调研要点 1）

| 模型 | 参数量 | 24GB 单卡上做过什么 | 显存数字 | 方式 | 来源 |
|---|---|---|---|---|---|
| Wan2.1-T2V-1.3B | 1.3B | 社区标准 LoRA 训练对象；起步约 16GB，24GB 内存泄漏后溢出 | 约 16GB 起 | LoRA | 1、2 |
| Wan2.1-T2V-1.3B | 1.3B | SimpleTuner rank16、batch 4、832×480 | 12GB 出头 | LoRA | 5 |
| Wan2.1-T2V-1.3B | 1.3B | Civitai 教程推荐 24GB 单卡训 1.3B 而不是 14B | 未列具体值 | LoRA | 4 |
| Wan2.1 14B | 14B | musubi/vramready 标注可用 | fp8 基座 + 块交换后 24GB 级 | LoRA | 6、7 |
| HunyuanVideo | 13B | musubi-tuner 官方最低标注 | 24GB（bf16 DiT、不开 fp8 时） | LoRA | 6 |
| HunyuanVideo 1.5 | 8.3B | 2025-11 发布；推理带 offload 约 14GB；面向消费卡 | 推理数字 | 推理已可行，训练未查实 | 18、19、20 |
| LTX-Video | 2B / 13B | 官方 LTX-Video-Trainer 支持两个规模微调 | LoRA 最低 24GB（rank≤32） | LoRA/微调 | 8、9 |
| LTX 2.5 | 大型 | 推理官方最低 32GB；bf16 权重约 42GB | 推理已超 24GB | 均不可行 | 10 |
| Open-Sora | 11B | 维护者答复：4090 训练与推理都不满足，只能靠量化 | 256×256 推理约 52.5GB | 均不可行 | 11 |
| Wan2.2 TI2V-5B | 5B | 社区表列 24GB bf16 可推理；musubi 支持 Wan 2.x | 推理 24GB | 训练数字未查实 | 21、7 |
| CogVideoX | 2B / 5B | 社区常用低显存微调对象 | 未查实 | 未查实 | — |
| Mochi | 10B | 未找到 24GB 训练案例 | — | — | — |

要点：

- 最小且证据充分的视频 DiT 训练对象是 Wan2.1-1.3B（LoRA 一手证据密集）。
- 全量训练的门槛参考：diffusion-pipe 文档写明 SDXL 全量微调需要 48GB、用 2×24GB 做流水并行（来源 3）。按此对照，24GB 单卡的全量训练只可能发生在 2B 以下模型上。
- 直接回答「哪些模型最小、多少 GB 能全量训」：最小的是 Wan2.1-1.3B、LTX-Video-2B、CogVideoX-2B 这一档；全量训练显存按每参数 6–8 字节（8-bit Adam 组合）推算，1.3B 约 8–11GB 参数态加激活，总计 12–20GB 临界可行；但公开一手案例没有查实到，社区实际做的都是 LoRA。

## 4 省显存技术逐项评估（调研要点 2）

| 技术 | 单卡 24GB 是否有用 | Windows 是否可用 | 说明与来源 |
|---|---|---|---|
| gradient checkpointing（梯度检查点） | 必开 | 可用 | 用算力换显存，视频训练必备 |
| 8-bit Adam（bitsandbytes） | 有用 | 未查实（社区有支持报告） | 优化器状态从每参数 8 字节降到约 2 字节，全量训练总占用从约 16 字节/参数降到约 6 字节/参数（来源 29/30，本文推算） |
| VAE latent 预编码（先离线把视频编码存盘） | 强烈推荐 | 可用 | 训练时不再装载 VAE，省显存也省时间；各训练框架的通行做法 |
| Tiled VAE | 推理为主 | 可用 | 训练侧被 latent 预编码替代 |
| block swap / 逐层换出（musubi `--blocks_to_swap`、LoHan、Ratel） | LoRA 场景成熟 | musubi 社区常在 Windows 运行（未查实） | 把部分 transformer 层换到内存；LoHan 与 Ratel 面向视频 LoRA 训练（细节未查实） |
| bf16 混合精度 | 必开 | 可用 | 4090 原生支持 |
| FP8 | 硬件支持，训练生态未查实 | 未查实 | musubi 有 `--fp8_base` 选项（来源 6/7）；Ada 消费卡的训练端 FP8 生态不完整 |
| FlashAttention 2 | 有用 | 官方轮子长期缺，社区轮子可用性未查实 | PyTorch 自带的 SDPA 是通用替代 |
| torch.compile | 有用但收益不定 | 受限（依赖 Triton 的 Windows 社区版，未查实） | Open-Sora 2.0 在集群上用它提效（来源 15） |
| FSDP | 单卡无意义 | 不可用（无 NCCL） | FSDP 本质是多卡切分；本项目训练机是 Ubuntu，不受 Windows 影响 |
| DeepSpeed ZeRO-Offload | 单卡收益有限、速度代价大 | 未查实 | 单卡时等价于 CPU offload |
| sequence parallelism（序列并行） | 不适用单卡 | 不可用 | 多卡技术；Open-Sora 768px 阶段默认并行度 4（来源 12） |
| activation offloading（激活换出） | 应急可用 | 可用 | 速度慢，仅在梯度检查点不够时用 |
| 稀疏注意力（VSA 等） | 可省算力，但有训练风险 | 可用（Linux） | FastVideo issue 报告 Wan2.1-1.3B 开 VSA 后 loss 停在约 0.4、验证视频模糊（来源 22） |

结论：单卡 24GB 的训练组合 = bf16 + 梯度检查点 + 8-bit Adam + VAE latent 预编码，可选块交换；FSDP 与序列并行在单卡场景既不需要也不可用。Windows 不是关键变量，因为实际训练机 `kpai-cui-api-1` 是 Ubuntu。

## 5 从零预训练的开源项目（调研要点 3）

| 项目 | 规模与数据 | 算力 | 消费卡可用性 | 来源 |
|---|---|---|---|---|
| Open-Sora（hpcaitech） | 1.1B STDiT；约 3,000 万视频片段、8 万小时 | 约 35,000 H100 GPU 小时 | 维护者答复 4090 训练与推理都不行 | 11、13、14 |
| Open-Sora 2.0 | 11B；从 7,000 万样本分三阶段训练 | 4,160 H200 显卡日，约 20 万美元 | 集群项目 | 15 |
| Open-Sora-Plan | 同类开源复现 | 集群 | 训练显存未查实（README 抓取 404） | — |
| minisora（YN35） | 教学级 DiT；DeepMind Lab 64×64、Minecraft 128×128 | 单机 torchrun | 推算 0.1–0.3B 可单卡（仓库未标显存） | 17 |
| SkyReels-V1 | HunyuanVideo 微调系 | — | 训练显存未查实 | — |
| TinySora | 未找到同名仓库 | — | — | 未查实 |
| Asuka-FM（论文） | 文生图 DiT 的单卡从零训练共设计框架 | 单张消费卡 | 图像域有方案，视频域没有对应 | 23 |

要点：

- 「消费卡从零预训练视频模型」没有通用质量的公开先例；玩具级先例是 minisora。
- Lambda Labs 教程强调：复现 1.1B 的 Open-Sora 1.2 需要约 28,000 H100 GPU 小时，比同规模文生图训练贵 2–3 个数量级（来源 16）。
- 学术缩放实验（VSA 论文从 60M 到 1.4B 的视频 DiT 从零预训练扫描）全部在多卡集群完成（来源 24）。
- 面向消费卡的模型设计存在（Waypoint-1.5 视频世界模型、SANA-Video 小型线性 DiT），但它们的训练侧都在数据中心（来源 25、26）。

## 6 算力与数据的量化估算（调研要点 4）

推算前提：

- 4090 的 bf16 峰值约 165 TFLOPS；训练有效算力按 35–50% 的利用率取 60–80 TFLOPS，即单卡一天约 5–7×10^18 FLOPs。
- 训练算力 ≈ 6 × 参数量 × 消耗 token 数（6ND 经验公式）。
- 480p、81 帧视频经 Wan 式 VAE（时空 4×8×8 压缩）加 1×2×2 patch 化后，每条约 3.3 万 token（推算）。

| 情形 | 参数量 | 数据（token） | FLOPs | 单 4090 时间 | 判定 |
|---|---|---|---|---|---|
| 玩具级（窄域：DMLab/Minecraft/单风格，低分辨率） | 0.1–0.3B | 1–10B | 10^18–10^19 | 数小时到数天（理想），实际连调试约 1–4 周 | 可行，minisora 先例 |
| 小通用模型，Chinchilla 下限（约 30 token/参数） | 0.6B | 20B | 约 7×10^19 | 约 2 周（理想下限） | 理论可行，实际质量不够 |
| 小通用模型，实践 token 消耗（下限的 10–100 倍） | 0.6B | 0.1–1 万亿 | 10^21–10^22 | 约 2 个月到 2 年 | 不现实 |
| Open-Sora 1.2 实测换算 | 1.1B | 官方 35,000 H100 小时 | 约 4×10^22（推算） | 约 18–22 年 | 不可行 |
| Open-Sora 2.0 实测换算 | 11B | 4,160 H200 日 | 约 10^23 量级 | 约 52–68 年 | 不可行 |

说明：Chinchilla 下限与开源项目实测相差约两个数量级，原因是视频模型实际消耗的 token 远超语言模型经验值（视频 token 成本高、分阶段提升分辨率、多轮重复数据），换算中还包括低利用率与实验开销。保守估算应取实测一侧。

数据量要求：

- 通用质量视频模型的开源起点是约 8 万小时、3,000 万片段（Open-Sora 1.x，来源 13、14）；商用模型建议亿级样本（Open-Sora 2.0 论文表述，来源 15）。
- 消费卡场景只能负担数千条、数十小时量级的域内数据（与阶段 1 用的 3–5 段短片同量级放大），只够 LoRA、域内续训或玩具级从零训练。

**结论：单张 24GB 从零预训练的现实上限是玩具级。**要得到能看的通用小视频模型，参数量与数据量都超出单卡 2–4 个数量级，工程技巧弥补不了这个差距。

## 7 续训路线（调研要点 5）

- Self-Forcing：从 Wan 系权重出发，在单张 RTX 4090 上训练自回归视频扩散，实现流式生成（来源 27）。这是 24GB 上「从开源权重继续训练视频模型」最直接的公开先例。
- 全量续训 1.3B 级（Wan2.1-1.3B、LTX-2B）：按第 4 节组合推算约 11–16GB，临界可行；没有找到公开完整的一手案例（未查实）。
- 可复用的训练框架：LTX-Video-Trainer 支持 2B/13B（来源 9）；musubi-tuner 支持 HunyuanVideo、Wan 2.x、FramePack 的 LoRA（来源 7）；diffusion-pipe 支持多卡全量训练（来源 3）。
- 路线建议：24GB 上做「全量续训 2B 以下开源权重加域内数据」或 LoRA；更大规模的预训练走租卡。

## 8 对 MiniMax-H3 的启示（调研要点 6）

- H3 33B（剪枝后 20B）在 24GB 上：全量后训练不可行（20B×16 字节 ≈ 320GB，推算）；LoRA 后训练已在阶段 1 于 4090 上跑通（项目 AGENTS.md 资产表）。推理侧 DiT int8 约 21GB 加文本编码器 NVFP4 15.7GB（项目 AGENTS.md），说明 24GB 连推理都紧张。
- 「架构简化版小 H3」从零预训练估算（推算）：缩到 1.5B；按 Chinchilla 下限 30B token 需约 2.7×10^20 FLOPs，单 4090 理想下限约 6–8 周；但视频模型实践 token 消耗按下限的 10–100 倍计，即 10^21–10^22 FLOPs，单 4090 约 4–22 年，不可行。租用 8×H100 约 6 周（1 万亿 token 情形）到 7 个月（5 万亿 token、对标 Open-Sora 1.2 消耗），按每卡时 2 美元计约 1.7 万–10 万美元（Open-Sora 2.0 的 20 万美元对应 4,160 个 H200 卡日，定价方式一致）。
- 许可边界（项目 AGENTS.md）：禁止用 H3 产出或权重训练非 H3 系模型。因此「小 H3 替身」若从零训练或从 Wan 系初始化，训练数据与初始权重都不能混入 H3 权重或 H3 生成内容；架构层面对齐不受此限。
- 数据契约：自训小模型没有义务遵守 17n+5 帧网格（那是 H3 权重的数据契约），但若想让 SuperTuner 的数据流程与评测器直接复用，建议从设计起就采用 24fps、17n+5 帧网格、短边 768p 的同款契约。
- 阶段 3 落地选项（按优先级）：
  1. **玩具级从零训练**（0.1–0.3B、窄域、64×64 到 256px、沿用 24fps/17n+5 契约）：单 4090 数天到数周，验证 SuperTuner 训练执行层与评测闭环，产物是真视频；
  2. **全量续训 2B 以下开源权重**（Wan2.1-1.3B 或 LTX-2B）：24GB 临界可行，需要 8-bit Adam、梯度检查点、latent 预编码的组合，先小规模验证再放大；
  3. **认真的小模型预训练**（0.5–1.5B）：租 8×H100 数周到数月，预算 1.7 万–10 万美元量级，参照 Open-Sora 2.0 的三阶段低分辨率优先方案缩规模。

## 9 没有查透的问题

1. Wan2.1-1.3B、LTX-2B 在单张 24GB 上全量微调或全量续训的一手公开案例（本轮只找到 LoRA 一手案例与全量的推算可行性）。
2. CogVideoX-2B/5B 官方微调显存数字（仓库与 diffusers 页面本轮未抓到原文）。
3. Unsloth 对 Wan 与视频 DiT 训练支持的现状及显存数字。
4. LoHan、Ratel、bitsandbytes、FlashAttention 2、torch.compile 在 Windows 上的当前可用性（训练在 Ubuntu 远端进行，此项影响有限）。
5. MiniMax-H3 官方技术报告中的预训练算力与数据量数字（公开渠道未核实到，第 8 节的小 H3 估算全部为推算）。
6. TinySora 是否存在（GitHub 路径 404）。
7. 8-bit Adam 加梯度检查点组合下，1.3B 视频模型在 480p×81 帧的实际激活显存（需要实测，无公开数字）。

## 10 来源

1. kohya-ss/musubi-tuner issue #114「Memory Leak with Wan 1.3B」，2025-03-07 — https://github.com/kohya-ss/musubi-tuner/issues/114
2. kohya-ss/musubi-tuner issue #122「Another Memory Leak (System) with Wan 1.3B」，2025-03-08 — https://github.com/kohya-ss/musubi-tuner/issues/122
3. tdrussell/diffusion-pipe `docs/supported_models.md`，页面日期 2026-11-22 — https://github.com/tdrussell/diffusion-pipe/blob/main/docs/supported_models.md
4. Civitai「WAN2.1 LoRA Training Note」，2025-03-28 — https://civitai.com/articles/12980/wan21-lora-training-note
5. bghira/SimpleTuner `documentation/quickstart/WAN.md`，2026-09-29 — https://github.com/bghira/SimpleTuner/blob/main/documentation/quickstart/WAN.md
6. VRAM Ready「LoRA training VRAM for FLUX, SDXL, Wan, Qwen-Image」，2026-09-25 — https://vramready.com/lora-training
7. AiLoft「Musubi Tuner: Install Guide, Requirements & Alternatives」，2026-10-30 — https://ailoft.net/software/musubi-tuner
8. VirtuaVixen「How to Train an LTX 2.3 LoRA — Musubi Tuner & AI Toolkit Guide」 — https://virtuavixen.com/blog/how-to-train-ltx-2-3-lora
9. Lightricks/LTX-Video 官方仓库 — https://github.com/Lightricks/LTX-Video
10. vdf.ai「LTX 2.5 ComfyUI: VRAM, GGUF, Workflow and Licence」 — https://vdf.ai/blog/ltx-2-5-local-comfyui
11. hpcaitech/Open-Sora issue #833「Can an NVIDIA RTX 4090 (24GB VRAM) run Open-Sora for training or inference?」，2025-03-20 — https://github.com/hpcaitech/Open-Sora/issues/833
12. hpcaitech/Open-Sora `docs/train.md` — https://github.com/hpcaitech/Open-Sora/blob/main/docs/train.md
13. hpcaitech/Open-Sora `docs/report_01.md` — https://github.com/hpcaitech/Open-Sora/blob/main/docs/report_01.md
14. arXiv 2412.20404「Open-Sora: Democratizing Efficient Video Production for All」，2024-12-29 — https://arxiv.org/html/2412.20404
15. arXiv 2503.09642「Open-Sora 2.0: Training a Commercial-Level Video Generation Model in $200k」，2025-03 — https://arxiv.org/html/2503.09642v3
16. Lambda Labs「Open-Sora Tutorial: Introduction」，2024-10-16 — https://lambdalabsml.github.io/Open-Sora/introduction/
17. YN35/minisora 仓库 — https://github.com/YN35/minisora
18. arXiv 2511.18870「HunyuanVideo 1.5 Technical Report」，2025-11 — https://arxiv.org/pdf/2511.18870
19. Turing Post「Open-Source Video Generation Models 2026: 9 Compared」 — https://www.turingpost.com/p/6-opensource-video-generation-models
20. LTX Blog「VRAM Requirements for Open Source Video Models (2026)」 — https://ltx.io/blog/open-video-model-vram-requirements
21. Thundercompute「Best Open-Source AI Video Generation Models (2026)」 — https://www.thundercompute.com/blog/best-open-source-ai-video-generation-models
22. hao-ai-lab/FastVideo issue #1092「Loss plateau (~0.4) and blurry validation with VSA on Wan2.1-1.3B」，2026-02-10 — https://github.com/hao-ai-lab/FastVideo/issues/1092
23. arXiv 2611.26437「Asuka-FM: A System-Architectural Co-Design Framework for Efficient Text-to-Image Pretraining on Consumer Hardware」，2026-11-25 — https://arxiv.org/html/2611.26437
24. arXiv 2505.13389「VSA: Faster Video Diffusion with Trainable Sparse Attention」，2025-05 — https://arxiv.org/pdf/2505.13389v4
25. arXiv 2509.24695「SANA-Video: Efficient Video Generation with Block Linear Diffusion Transformer」，2025-09 — https://arxiv.org/pdf/2509.24695v1
26. arXiv 2609.37107「Waypoint-1.5: A Real-Time Video World Model for Consumer Hardware」，2026-11（v2） — https://arxiv.org/html/2609.37107v2
27. Hugging Face Space「Self-Forcing」README（单张 RTX 4090 训练自回归视频扩散），2026-11-05 快照 — https://huggingface.co/spaces/multimodalart/self-forcing/raw/b720739983b2fed7fcd56bb2d02893b0d5ff865d/README.md
28. Modal「How much VRAM do I need for LLM model fine-tuning?」 — https://modal.com/blog/how-much-vram-need-fine-tuning
29. Ashish Srivastav「Full Fine-Tuning vs PEFT: The Memory Math」 — https://ashishsrivastav.com/blog/full-fine-tuning-vs-peft-memory-math
30. GIGAGPU「RTX 3090 for AI Training: Is 24GB Enough?」 — https://gigagpu.com/rtx-3090-for-ai-training
31. Spheron「GPU VRAM Requirements to Fine-Tune LLMs in 2026」 — https://www.spheron.network/blog/gpu-vram-requirements-fine-tune-llm-2026
32. WillItRunAI「Wan Video 2.1 1.3B VRAM Requirements」 — https://willitrunai.com/video-models/wan-video-2-1-1-3b
33. cloudgpu.app「Which GPU should you use for Wan video generation?」 — https://cloudgpu.app/guides/which-gpu-for-wan-video-generation
