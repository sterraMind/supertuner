# 调研 19：阶段 3 A 路线可行性复核（24GB 全量微调边界、一手案例与模型许可）

- 日期：2026-12-04
- 版本：v1.0
- 调研代理：stage3-probe-v2（SuperTuner 智能体团队，受 lead 委派）
- 任务：复核 docs/research/11-lowvram-dit-pretraining.md 第 9 节的 7 项未查透事项；检索单张 4090 上 2B 以下视频 DiT 全量微调的一手公开案例；核对 Wan2.1-1.3B 与 LTX-2B 的模型许可；在文末给出阶段 3 A 路线 72 小时最小验收标准草案。
- 范围与限制：只读调研。本轮没有执行训练，没有改动 engine/packages，没有下载权重。
- 标注约定：「已查实」表示本轮找到可复核的一手来源；「未查实」表示本轮没有找到公开一手来源，结论依赖推算或需要实测。全部来源见第 4 节。

## 1 第 9 节 7 项未查透事项逐条结论

| 编号 | 事项 | 结论 | 依据 |
|---|---|---|---|
| 1 | Wan2.1-1.3B、LTX-2B 在单张 24GB 上全量微调或全量续训的一手公开案例 | **未查实** | DiffSynth-Studio 官方提供 Wan2.1-Fun-1.3B-InP 的全量训练脚本（480×832、2 epoch、trainable_models=dit）[1]，脚本与文档都没有给出单张 24GB 的显存数字；LTX-2 Trainer 官方支持 training_mode: full，文档把 FSDP 留给更大规模，同样没有单张 24GB 的显存记录[2][3]。社区可检索到的 24GB 显存数字全部来自 LoRA。 |
| 2 | CogVideoX-2B/5B 官方微调显存数字 | **已查实** | 官方 finetune 表格：2B LoRA rank128 用 16GB（4080）；2B SFT 单卡 zero-2 + 优化器 offload 用 17GB（4090）；5B SFT 单卡 42GB（A100），8 卡 zero-2/zero-3 为 42–43GB；CogVideoX1.5-5B SFT 单卡 56GB（A100）[4]。 |
| 3 | Unsloth 对 Wan 与视频 DiT 训练支持的现状及显存数字 | **已查实（边界明确）** | Unsloth 官方视频文档只提供 LoRA：Wan2.1 1.3B/14B 进入 Studio（PR #13376 已合并）[5]；LTX-2.5 图像与视频 LoRA 需要约 24GB（bf16、Ampere 及以上）；MiniMax-H3 视频 LoRA 建议 80GB 以上（官方实测峰值 49.7GB）[6]。文档标题与正文都限定在 LoRA，不提供视频 DiT 的全量微调。 |
| 4 | LoHan、Ratel、bitsandbytes、FlashAttention 2、torch.compile 在 Windows 上的当前可用性 | **部分查实** | bitsandbytes 提供 Windows x86-64 构建（CUDA 11.8–13.2，MSVC 19.43+/VS2022 或 19.51+/VS2026）[7]；triton-windows 提供 Windows 版 Triton，triton.jit 与 torch.compile 可用，Ada、Ampere、消费级 Blackwell 都在支持列表[8]；FlashAttention 2 没有官方 Windows wheel，xformers 的 FlashAttention 后端（memory_efficient_attention）在 0.0.21 之后的 Windows 构建中不可用，社区提供 flash_attn 2.9.2 预编译包[9][10]；LoHan 与 Ratel 经查是面向 100B 级大语言模型的显存换出（offload）训练框架（LoHan 仓库、Ratel 是 ICDE 2025 论文），不是视频 LoRA 工具，仓库与论文都没有说明 Windows 支持[11][12]。 |
| 5 | MiniMax-H3 官方技术报告中的预训练算力与数据量数字 | **未查实** | H3 的公开材料是 2026-07-31 的官方博客与 GitHub README[13][14]。README 只说明架构（33B 稠密单流 Transformer，其中约 13B 在 AdaLN 分支，文本编码器复用 Qwen3-VL-32B 全量权重）与「末段训练引入原生稀疏注意力」，没有 GPU 小时、卡数、数据量与 token 数。本轮没有找到官方 arXiv 技术报告编号。 |
| 6 | TinySora 是否存在 | **已查实：不存在** | GitHub 没有同名官方仓库。TinySora 只出现在 Open-Sora 计划的社区报道里，被用作「社区希望复现的小规模 Sora」的代称，没有代码仓库或权重发布[15]。 |
| 7 | 8-bit Adam 加梯度检查点组合下，1.3B 视频模型在 480p×81 帧的实际激活显存 | **未查实** | 没有公开测量数据。按每参数 6 字节（8-bit Adam 加梯度检查点组合）推算约为 12–20GB（见 11 号文档第 3–4 节），该数字只能作为设计预算，必须实测。 |

补充修订建议（供 lead 更新 11 号文档时参考）：第 61 行把 LoHan 与 Ratel 描述为面向视频 LoRA 训练，本轮核实两者是面向 100B 级大语言模型的显存换出（offload）训练框架；第 143 行关于 TinySora 只有 404 的判断成立，可以补一句「该名称只作为社区对小型 Sora 的代称出现」。

## 2 单张 4090 上 2B 以下视频 DiT 全量微调的一手案例检索

检索词按原子词组拆开，分别尝试：24GB full fine-tune video DiT；Wan2.1 full fine-tuning 24GB；LTX-2 full fine-tuning VRAM；CogVideoX SFT 24GB；full fine-tuning video DiT single 4090。

检索结果分三种情况：

- **CogVideoX-2B（2B）找到一手案例。** 官方表格写明 2B SFT 可以用单张 4090 加 1-GPU zero-2 加优化器 offload 运行，fp16、49×480×720、显存 17GB[4]。这说明 2B 级视频 DiT 在 24GB 上做全量微调在工程上可行，前提是 DeepSpeed ZeRO-2 与优化器 offload 组合。
- **Wan2.1-1.3B 只找到官方脚本，没有单卡 24GB 的显存数字。** DiffSynth-Studio 的 Wan2.1-Fun-1.3B-InP 全量脚本使用 480×832、2 epoch、学习率 1e-5，但没有报告单卡显存；社区在 24GB 上的公开报告都是 LoRA（例如 SimpleTuner 的 Wan 快速上手与 musubi-tuner 的文档）[1][16][17]。
- **LTX-2（2B 级）官方支持全量微调，但没有单卡 24GB 的显存记录。** 官方 Trainer 文档提供 training_mode: full，并把 FSDP 用于更大规模的适配；训练工具链要求 Linux（依赖 triton）[2][3]。
- 对照数据：VideoTuna 在 14B 上做全量微调，t2v 峰值 43.59GB、i2v 峰值 48.41GB[18]，说明 14B 全量超出 24GB；这不是 2B 以下的案例，只作为上限参照。

**结论**：存在 2B 级视频 DiT 在单张 4090 上全量微调的公开一手案例，即 CogVideoX-2B 的 17GB 方案。A 路线点名要续训的 Wan2.1-1.3B 与 LTX-2B，本轮没有检索到单张 24GB 全量微调的一手案例。因此正确的表述是「Wan2.1-1.3B 与 LTX-2B 的单卡 24GB 全量微调未找到公开一手案例，同类规模的可行性只在 CogVideoX-2B 上有官方数字」，不能写成「24GB 全量微调 2B 以下视频 DiT 不存在」。

## 3 Wan2.1-1.3B 与 LTX-2B 的模型许可核对

### 3.1 Wan2.1-1.3B

| 项目 | 结论 | 依据 |
|---|---|---|
| 许可类型 | Apache License 2.0 | 官方仓库 LICENSE.txt 开头即 Apache License Version 2.0[19]；HuggingFace 模型卡标注 License: apache-2.0，并写明 models in this repository are licensed under the Apache 2.0 License，We claim no rights over your generated contents[20] |
| 商用 | 允许 | Apache 2.0 授予复制、修改、再分发与商业使用的权利 |
| 后续非 H3 产物 | 可以继承，衍生模型继续按 Apache 2.0 分发（保留版权声明与 NOTICE） | Apache 2.0 第 4 节 |
| 官方许可页面 | https://github.com/Wan-Video/Wan2.1/blob/main/LICENSE.txt | https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B |

### 3.2 LTX-2（含 LTX-2.3 与 LTX-2.5 所在的 2.x 线）

| 项目 | 结论 | 依据 |
|---|---|---|
| 许可类型 | LTX-2 Community License Agreement。LICENSE-2 的许可日期为 2026-01-05；LTX-2.x 版为 LICENSE-2_x，许可日期 2026-08-11，2026-11-11 修订 | 官方 LICENSE-2 与 LICENSE-2_x[21][22]；HuggingFace 模型卡 License: ltx-2-community-license-agreement[23] |
| 商用 | 年收入低于 1000 万美元的实体可以免费商用；达到或超过 1000 万美元的实体必须取得付费商业许可 | LICENSE-2_x 第 2 条：Entities with annual revenues of at least $10,000,000 (the Commercial Entities) are required to obtain a paid commercial use license；违约时按应付费用的两倍支付违约金 |
| 衍生与继承 | 微调权重、修改后的训练代码、用输出训练的模型都属于 Derivatives of LTX-2.x；再分发必须以本协议为准，附完整协议文本，并把同样的使用限制传给下游 | LICENSE-2_x 第 1.5 条（衍生定义）与第 3 条（分发与再分发，含 3(a)、3(b)） |
| 禁止用途 | 第 18 条：禁止把 LTX-2.x 用于训练、改进或微调其他机器学习模型，明确允许的 LTX-2 衍生除外；第 20 条：禁止用于直接竞争的产品 | LICENSE-2_x Attachment A |
| 对 SuperTuner 的含义 | 可以用 LTX-2B 训练非 H3 产物，但产物继续受 LTX-2 Community License 约束，1000 万美元收入门槛与禁止条款随衍生继承；不能用它的权重或输出训练 H3 系模型或其他非 LTX 模型 | 同上 |
| 官方许可页面 | https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x | https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2 |

与 H3 许可的关系：H3 社区许可禁止用 H3 的产出或权重训练非 H3 系模型；LTX-2 线不涉及 H3 权重，所以 H3 条款不构成额外障碍，但 LTX-2 自己的协议构成约束。Wan2.1 用 Apache 2.0，继承到 SuperTuner 的非 H3 产物没有额外限制。

## 4 来源

1. DiffSynth-Studio 全量训练脚本 Wan2.1-Fun-1.3B-InP.sh — https://github.com/modelscope/DiffSynth-Studio/blob/main/examples/wanvideo/model_training/full/Wan2.1-Fun-1.3B-InP.sh
2. LTX Trainer Training Modes（full fine-tuning 与 FSDP 说明）— https://docs.ltx.io/open-source-model/ltx-trainer/training-modes.md
3. LTX-2 Trainer README（Linux 与 triton 要求）— https://github.com/Lightricks/LTX-2/blob/main/packages/ltx-trainer/README.md
4. CogVideoX Diffusers 微调指南（显存表格）— https://github.com/zai-org/cogvideo/blob/main/finetune/README.md
5. Unsloth PR #13376「Studio: Wan2.1 T2V 1.3B and 14B video families」— https://github.com/unslothai/unsloth/pull/13376
6. Unsloth 文档「Fine-tuning Video Models with LoRA locally」— https://unsloth.ai/docs/basics/fine-tune-video-models-with-lora
7. bitsandbytes 安装文档 — https://huggingface.co/docs/bitsandbytes/installation
8. triton-windows README — https://github.com/triton-lang/triton-windows/blob/readme/README.md
9. xformers issue #863「Flash attention unavailable after 0.0.21 on Windows system」— https://github.com/facebookresearch/xformers/issues/863
10. Flash-Attention-2 for Windows 预编译包 — https://huggingface.co/ussoewwin/Flash-Attention-2_for_Windows
11. RC4ML/LoHan 仓库 — https://github.com/RC4ML/LoHan
12. Ratel 论文「Ratel: Optimizing Holistic Data Movement to Fine-tune 100B Model on a Consumer GPU」— https://wangzeke.github.io/doc/Ratel-ICDE25.pdf
13. MiniMax H3 官方博客「MiniMax H3: An Open Model Breaking the Boundaries Between Tasks and Modalities」（2026-07-31）— https://www.minimax.io/blog/minimax-h3
14. MiniMax-AI/MiniMax-H3 仓库 README — https://github.com/MiniMax-AI/MiniMax-H3
15. Open-Sora 计划的小规模复现报道（TinySora 作为社区代称）— https://www.aigcdaily.cn/news/a24rlaob2lj9iij/
16. musubi-tuner Wan 文档 — https://github.com/kohya-ss/musubi-tuner/blob/main/docs/wan.md
17. SimpleTuner Wan 快速上手 — https://github.com/bghira/SimpleTuner/blob/main/documentation/quickstart/WAN.md
18. VideoTuna Wan 微调文档 — https://github.com/VideoVerses/VideoTuna/blob/main/docs/finetune_wan.md
19. Wan2.1 官方 LICENSE.txt（Apache 2.0）— https://github.com/Wan-Video/Wan2.1/blob/main/LICENSE.txt
20. Wan2.1-T2V-1.3B 模型卡（License Agreement 一节）— https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B
21. LTX-2 LICENSE-2 — https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2
22. LTX-2.x LICENSE-2_x — https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x
23. LTX-2 模型卡 — https://huggingface.co/Lightricks/LTX-2

## 5 阶段 3 A 路线 72 小时最小验收标准（草案）

目标：在 product 的 RTX 4090 24GB 上，用 72 小时回答「A 路线能否在消费卡上完成一次可评测的全量微调或深度 LoRA 微调」。本草案只覆盖最小验收，不覆盖质量调优。

### 5.1 训练配置

| 项目 | 取值 | 说明 |
|---|---|---|
| 底座权重 | Wan2.1-T2V-1.3B（Apache 2.0） | 若全量在第 0–8 小时试跑时 OOM，降级为同一底座的 LoRA rank 64 |
| 数据 | 阶段 1 的 Pexels sunset 9 段，73 帧、24fps、480p 短边；时间允许时扩到 30 段 | 与阶段 1 数据同源，便于对照 |
| 预处理 | 离线 VAE latent 编码加文本嵌入缓存 | 训练时不加载 VAE 与文本编码器，降低显存占用 |
| 训练方式 | 全量：bf16、梯度检查点、8-bit Adam、batch 1、梯度累积 4；学习率 1e-5 量级，warmup 50 步 | LoRA 降级时 rank 64，其余参数不变 |
| 分辨率与帧数 | 832×480，73 帧（24fps，17n+5 网格） | 与 H3 数据契约对齐，便于复用评测器 |

### 5.2 时间表与最低步数

| 阶段 | 时长 | 内容 | 通过条件 |
|---|---|---|---|
| H+0–8 | 8 小时 | 环境核对、数据与 latent 缓存、20 步试跑 | 峰值显存不超过 23GB，单步时间可接受；否则降级 LoRA |
| H+8–56 | 48 小时 | 正式训练：全量 500 步，或 LoRA 1000 步；每 100 步存 checkpoint | loss 平滑下降、无 NaN、无 OOM 重启；末段 loss 比前 50 步均值低至少 10% |
| H+56–68 | 12 小时 | 用 13 条冻结提示词各生成 1 条 73 帧、24fps、480p 视频 | 13 条全部可播放，帧率与帧数符合契约 |
| H+68–72 | 4 小时 | 评测与留档 | CLIPScore 与 3 人盲评完成，报告写入 docs/experiments |

### 5.3 评测与验收标准

1. 训练侧：全量 500 步或 LoRA 1000 步完整跑完，无 OOM，峰值显存不超过 23GB，loss 末段比前 50 步均值低至少 10%。
2. 产物侧：13 条冻结提示词（docs/development/eval/prompts/video_eval_h3_v1.json）全部产出可播放 mp4，24fps、73 帧、480p。
3. 评测侧：CLIPScore（self_cosine 与 best_is_self）相对底座权重同提示词结果下降不超过 0.01；3 人盲评的 3 条对比里至少 2 条不差于底座权重。
4. 记录侧：docs/experiments 新增一份报告，写明底座权重、机器、训练配置、峰值显存、单步时间、loss 曲线与产物路径。

### 5.4 否决条件

出现下列任一情况即停止本轮并把原因写入报告：主机磁盘余量低于 10GB；降级 LoRA 后仍然 OOM；训练出现 NaN 且两次重启后仍然复现。
