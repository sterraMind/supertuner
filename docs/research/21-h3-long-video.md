# MiniMax-H3 长视频方案调研：24GB 单卡上的生成与训练边界

> 文档版本：v1.0 | 日期：2026-12-04 | 作者：agent-2（Librarian） | 状态：调研完成，未执行训练
> 资料范围：公开网页、项目源码文档与发布说明，以及项目内的 docs/research/10、12、13、14 和 docs/experiments/stage2-matrix-results.md。
> 本次只写入本文件。调研过程没有启动训练任务，也没有终止任何进程。

## 1. 结论摘要

1. API 宣传的 15 秒是云端服务的单次输出上限，不是开源权重单次生成或训练已经验证的时长。MiniMax 官方开放公告与 API 文档都把输出写成 4–15 秒、24FPS、768P 或 2K。[W1][W3] 在 24FPS 下，15 秒对应 362 帧（17×21+5）。
2. 开源权重单次采样的已声明范围是 124–345 帧，也就是 5–15 秒，帧数必须落在 17n+5 网格上。musubi-tuner 文档写明发布区间为 124 到 345 帧、步长 17；ComfyUI 原生教程把 362 帧写成 ComfyUI 接受的网格上限，并注明超过 362 帧没有测试。[W6][W7][W13]
3. 24GB 单卡上已经实测的训练边界仍是 124 帧×0.25MP。阶段 2 矩阵在 124 帧、30 段、210 步的配置下记录到峰值 16.3GB、每步 23.12–23.29 秒，显存还余约 8GB。[L5] 本轮没有找到 24GB 单卡成功训练超过 124 帧片段的一手记录。
4. 生成端已有两条现成的长片路径。Fizgig 9.7.9 的 In pieces 把长片切成默认 5.2 秒的小片，每片沿用上一片最后 39 帧，接缝做混合与光照处理，显存占用保持一片的量。[W9][W11][W12] ComfyUI 官方的 MiniMaxH3ContextWindows 用重叠窗口采样长片，官方示例在 362/39 配置下完成 1654 帧（约 69 秒）。[W6][P1]
5. 首尾帧续写可以在同一次工作流里完成。ComfyUI 的 MiniMaxH3AddGuide 能把上一段末尾帧锚到 frame_idx 0，Fizgig 的 Continue 与 Loop back 按钮也在已有片段后面接续。[W6][W9] 两次独立调用不会共享场景，也不会自动接成一条时间线。[W6]
6. latent 分块有官方节点支持。ComfyUI 的潜噪声掩码节点用 denoise_mask 控制哪些区域保留、哪些区域重新生成，视频掩码会吸附到 2×2 的 latent 块，不需要额外权重。[W6][P3]
7. 需要额外权重的路径只有几类。参考视频驱动的角色与声音一致性需要 Ref2VA 的参考 DiT，约 21GB。[L1][L3] 稀疏注意力里的 sla 模式需要专门蒸馏的模型，vsa 模式需要 FastH3-VSA 检查点，sol-attn 不需要新权重。[W6][P4] Turbo LoRA 约 2GB，只用来提速，属于可选项。[W13]

## 2. 三种“15 秒”各自代表什么

下表把云端宣传、开源权重单次采样和训练器接受范围分开写。三者使用同一个帧网格，却不是同一个显存承诺。

| 场景 | 公开限制 | 换算到帧数 | 证据 |
|---|---|---|---|
| MiniMax 云端 API | 输出 4–15 秒，整数秒，768P 或 2K；参考视频最多 3 段，每段 2–15 秒且总长不超过 15 秒 | 15 秒约为 362 帧，API 文档不直接给帧数 | [W1][W3][W4][W5] |
| 开源权重单次采样 | 帧数为 17n+5；musubi 写明 124–345 帧；ComfyUI 把 362 帧作为网格上限 | 345 帧为 14.375 秒，362 帧为 15.08 秒 | [W6][W7][W13] |
| 本地训练读取片段 | Fizgig 训练清单列到 124 帧；musubi 的时长门禁覆盖 124–345 帧，实验开关只跳过检查 | 124 帧为 5.17 秒，阶段 2 实测以 73 帧和 124 帧为边界 | [L2][L4][L5][W7][W9] |
| 多窗口生成 | ComfyUI 官方示例给出 1654 帧；Fizgig 的 In pieces 文档写“任意长度” | 1654 帧约 69 秒；更长的公开实测没有找到 | [W6][W9] |

API 的 2K 输出来自单独的 H3-Regenerate-2K 流程，该流程没有随开源权重发布。[L1][W1][W3] 因此 15 秒加 2K 的宣传不能当成 24GB 本地生成的证据。

## 3. 三个工具对长帧数的支持情况

| 工具 | 已查实的帧数范围 | 超过 124 帧的办法 | 显存策略 | 证据 |
|---|---|---|---|---|
| Fizgig 训练 | 训练片段接受 5、22、39、56、73、90、107、124 帧 | 训练文档没有列 141 帧及更长片段；本轮未找到成功案例 | Auto 规划按空闲显存选择精度与单向换块；24GB 配置下 73–124 帧需要把分辨率控制在 0.25MP；TREAD 默认开启 | [L2][L4][L5][W9][W10] |
| Fizgig Studio 生成 | 单片默认 124 帧（5.2 秒），长度菜单可选 Other… | In pieces 支持任意长度；Continue 与 Loop back 续写 | 显存保持一片的量；每片沿用上一片最后 39 帧；接缝混合并做光照处理；长片耗时约为一次生成同长度的 1.5 倍 | [W9][W11][W12] |
| musubi-tuner | 发布区间 124–345 帧；one_frame 是单帧实验模式 | `--allow_experimental_duration` 只跳过时长检查，文档没有给出 24GB 长片段的成功配置 | latent 缓存只载入 VAE 编码器，省去约 9GB 的 fp32 ViT 解码器；`--text_encoder_blocks_to_swap 50`；长参考视频可切到 flash_attention_2 | [W7][W8] |
| ComfyUI 原生节点 | 单次采样网格上限 362 帧；ContextWindows 官方示例 1654 帧 | ContextWindows 用重叠窗口；AddGuide 锚定任意时间帧；噪声掩码支持局部扩展 | 每个采样步只跑一个窗口，所以窗口长度主导采样显存；完整 latent、噪声、融合缓冲和 VAE 解码仍随总长增长；官方建议先低分辨率长窗口定动作，再高分辨率短窗口补细节 | [W6][P1][P2][P3] |

musubi-tuner 的 one_frame 模式值得单独说明。该模式用 `--video_length 1` 生成一个 latent 帧并输出 PNG，同时支持在 24FPS 时间轴上放置多个条件图片和时间锚点。[W8] 它解决的是单帧编辑与插值探查，不能替代分段生成。

## 4. 24GB 单卡上的可行方案

### 4.1 首选方案：Fizgig In pieces 分段生成

这个方案直接利用项目已有的 Fizgig 环境，不需要再安装一套新流程。Fizgig 9.7.9 的发布说明把长片分段、Continue 和 Loop back 列为正式功能。[W11][W12] 官方文档给出的做法如下。[W9]

1. 在 Clip 行勾选 In pieces。该选项默认关闭，作用于 Studio 与 RefMod Toolkit 面板。
2. 每片默认 5.2 秒，对应 124 帧。操作者可以在选项旁输入更长的单片时长，代价是单片的显存需求随之上升。
3. 每片会把上一片最后 39 帧作为前文送入，接缝做混合，并调整接缝附近的光照。39 帧这个重叠量与 ComfyUI 窗口节点的默认重叠量一致。[W6][W9]
4. 提示词可以带时间前缀。例如以 `8s: she stops and laughs at the camera` 开头的一行会从该时刻起接管提示词，切换点会落在最近的分片起点。
5. 长片要关闭 Speed Boost 与 Show early，渲染耗时约为一次生成同长度视频的 1.5 倍。
6. 显存占用停留在单片所需水平，这正适合 24GB 卡沿用已经实测过的 124 帧×0.25MP 配置。[L5]

限制有两点。第一，官方文档没有写明这 39 帧前文通过哪条条件通道送入模型，也没有说明该模式是否强制使用 Ref2VA 权重。保守做法是同时准备 FL2VA 和 Ref2VA 权重，再按实际报错决定。第二，CLI 文档里找到了 `--family_option preview_frames=N` 等预览参数，却没有找到 In pieces 的命令行开关。[W10] 当前证据支持把 In pieces 当作图形界面功能来使用。

### 4.2 备选方案：ComfyUI ContextWindows 滑动窗口

官方教程要求 ComfyUI 0.44.0 或更高版本，并把节点插在模型加载器与采样器之间，在 turbo switch 之后、BasicGuider 之前。[W6][P1] 主要参数如下。

- `context_length` 是窗口长度，默认 124 帧，最小 22 帧，必须满足 17n+5。
- `context_overlap` 是相邻窗口重复帧数，默认 39 帧，上限比窗口少 17 帧，从而保证窗口每次都向前推进。
- `fuse_method` 可选 pyramid、relative、flat、overlap-linear，`freenoise` 默认开启。
- 官方示例把 1654 帧的视频放在 362/39 配置下采样，共五个窗口。作者同时注明模型训练范围约为 124–362 帧，更长的单次窗口没有测试。
- 音频按窗口边界一起切分，这能保持声音与画面在接缝处同步。

显存方面需要分两层看。采样步每次只处理一个窗口，所以注意力与激活的峰值由窗口长度决定。完整 latent、noise、融合缓冲和最终 VAE 解码仍按整段视频增长。[W6] 对 24GB 卡，减小窗口比缩短总片长更有效，降低总分辨率则能同时减小 latent 与 VAE 解码开销。官方建议先用低分辨率长窗口确定动作和声音，再用高分辨率短窗口补细节。[W6]

内容一致性方面，首尾帧引导只覆盖有重叠的窗口，中段容易出现漂移。角色与声音的一致性建议改用 R2V 参考路径，并让 references 到达所有窗口。[W6] 这条路径需要 Ref2VA 参考 DiT，约 21GB。[L1][L3]

### 4.3 首尾帧续写

ComfyUI 的 MiniMaxH3AddGuide 可以把图像或音频引导放到任意 `frame_idx`，负数表示从末尾倒数，并且可以把多个锚点串在同一次生成里。[W6][P2] 续写时要把上一段末尾帧锚到新片段的 `frame_idx 0`，而且两个片段必须处在同一个 workflow。分开两次调用不会共享场景，也不会自动接成时间线。[W6] 引导属于条件输入，并非视频到视频转换，denoise 参数不会缩放引导强度。[W6]

Fizgig 提供两个按钮完成同类操作。Continue 会从当前片段的最后一帧开始新片段并把新片段接在后面，Loop back 还会让新片段回到当前片段的第一帧。[W9][W12] 这两个按钮与 In pieces 一样出现在 Studio 与 RefMod Toolkit 面板的 Clip 行附近。

### 4.4 latent 分块与局部扩展

ComfyUI 的潜噪声掩码节点用 `denoise_mask` 区分保留区域与重生成区域，数值 0 表示保留，1 表示重生成。[W6][P3] 视频掩码会吸附到 2×2 的 latent patch，音频掩码按整个 latent 帧生效。这个节点适合把已经生成的片段固定住，只重做接缝附近或某一段动作。它与滑动窗口互补，也不要求新权重。

### 4.5 训练端的现实边界

本轮没有找到 24GB 单卡训练 141 帧或更长片段的一手证据。Fizgig 的训练片段清单止于 124 帧。[W9] musubi-tuner 的实验开关只跳过时长检查，文档没有承诺跳过之后的显存或质量。[W7] 社区关于 124 帧训练显存的讨论给出的是 78GB 不量化、53GB 剪枝量化这类大卡数字，不能迁移到 24GB。[L2]

项目当前可执行的做法是用 73 帧或 124 帧的合规片段训练 LoRA，再在生成阶段使用 4.1 或 4.2 的分段方案。Fizgig 的 Gizmo Auto-chop 可以把长素材按场景切成合规训练片段，这个功能是数据准备，不能当成长视频训练。[W9] 如果将来要验证更长的训练片段，需要先确认训练器是否允许 141 帧，再在 24GB 机器上从低分辨率和单向换块配置逐级增加长度。

### 4.6 额外权重清单

| 方案或模式 | 是否要额外权重 | 说明 |
|---|---|---|
| Fizgig In pieces、Continue、Loop back | 文档未写需要；39 帧条件通道未查实 | 官方文档没有说明该模式是否调用 Ref2VA。若走参考视频通道，就要准备约 21GB 的 ref DiT。[W9][L1] |
| ComfyUI ContextWindows 与 AddGuide | 不需要 | 这两个节点只改变采样流程和条件输入。[W6] |
| 潜噪声掩码 | 不需要 | 节点直接作用于 latent 与噪声。[W6][P3] |
| sol-attn 稀疏注意力 | 不需要 | ComfyUI 0.35.0 以上配合 CUDA 内核即可。[W6][P4] |
| sla 稀疏注意力 | 需要 | 官方教程写明 sla 需要专门蒸馏的模型。[W6][P4] |
| vsa 稀疏注意力 | 需要 | 官方教程写明 vsa 需要 FastH3-VSA 检查点。[W6][P4] |
| 8 步 Turbo LoRA | 需要，但可选 | 文件约 2GB，用于把采样步数从 20 步降到 8 步，只影响速度。[W6][W13] |
| Ref2VA 一致性参考 | 需要 | 参考 DiT 约 21GB，用于角色与声音的长片一致性。[L1][L3] |
| int8 convrot 剪枝权重与 nvfp4 文本编码器 | 需要，且已在本地具备 | ComfyUI 官方下载清单列出这两套量化权重，产品机上的 Fizgig 权重与文本编码器属于同类配置。[W6][L2] |

## 5. 已查实与未查实

### 已查实

- MiniMax 官方公告与 API 文档都把云端输出写成 4–15 秒，24FPS，768P 或 2K，且 2K 依赖单独的再生流程。[W1][W3][L1]
- Fizgig 的训练片段清单止于 124 帧，24GB 配置下 73–124 帧需要限制在 0.25MP，单向换块比往返换块快约 6.4 倍。[W9][L2]
- 阶段 2 在 124 帧配置下实测峰值 16.3GB，每步 23.12–23.29 秒，说明 24GB 显卡还能承载更长的配置，本轮没有找到验证记录。[L5]
- musubi-tuner 文档明确给出 124–345 帧的发布区间与 `--allow_experimental_duration` 的作用，并说明 latent 缓存只载入 VAE 编码器。[W7]
- ComfyUI 官方教程给出 ContextWindows 的参数、1654 帧示例、显存边界、一致性限制和两遍生成建议。[W6][P1]
- Fizgig 9.7.9 发布说明与官方文档给出 In pieces、Continue 和 Loop back 的功能描述，包括 39 帧重叠、混合接缝和显存保持一片。[W9][W11][W12]
- 官方教程列出稀疏注意力的三个实现所需的权重条件。[W6][P4]

### 未查实

- 24GB 单卡训练 141 帧或更长片段的成功案例。现有证据只到 124 帧。[L5][W9]
- Fizgig In pieces 把 39 帧前文送入模型时使用的条件通道，以及该模式是否强制要求 Ref2VA 权重。[W9]
- Fizgig In pieces 的命令行开关。CLI 文档中只找到预览帧数参数。[W10]
- 超过 362 帧的单次采样质量。ComfyUI 官方明确说更长窗口没有测试。[W6]
- 分段长片在接缝处的定量质量评测。公开资料只给出混合接缝的描述，没有给出可复现的打分结果。[W6][W9]
- 第三方节点 MiniMax H3 Segment Planner 的实现细节与可信度。本轮只看到搜索摘要，没有抓取正文。[S4]

## 6. 证据清单

本轮共列出 26 条证据。18 条已经核对正文，包括 5 份本地文档与 13 个网页；4 条是官方教程引用的 PR；4 条只有搜索摘要，标为未核对正文。

### 本地文档（已核对正文，5 条）

- [L1] `docs/research/10-h3-model-and-dataset.md`：官方规格、FL2VA 与 Ref2VA 输入限制、许可条款、模型结构。
- [L2] `docs/research/12-h3-consumer-training-community.md`：24GB 训练配置、clip 成本、社区显存数字、SDPA 溢出记录。
- [L3] `docs/research/13-h3-video-datasets.md`：数据契约、Ref2VA 额外 21GB、24GB 下 124 帧与 0.25MP 的建议。
- [L4] `docs/research/14-h3-video-lora-first-run.md`：73 帧到 22 latent 帧的时钟、首跑峰值 11.7GB、换块规划与 OOM 记录。
- [L5] `docs/experiments/stage2-matrix-results.md`：124 帧峰值 16.3GB、每步耗时、latent 42 帧、遵循度结果。

### 网络页面与源码文档（已核对正文，13 条）

- [W1] [MiniMax H3 开源公告](https://www.minimax.io/news/minimax-h3-open-source)
- [W2] [MiniMax-H3 模型卡](https://huggingface.co/MiniMaxAI/MiniMax-H3)
- [W3] [MiniMax 视频生成指南](https://platform.minimax.io/docs/guides/video-generation)
- [W4] [ComfyUI 的 MiniMax H3 API 节点教程](https://docs.comfy.org/tutorials/partner-nodes/minimax/minimax-h3)
- [W5] [ComfyUI 首尾帧 API 节点文档](https://docs.comfy.org/built-in-nodes/MinimaxHailuo03FirstLastFrameNode)
- [W6] [ComfyUI 原生 MiniMax H3 教程](https://docs.comfy.org/tutorials/video/minimax/minimax-h3-native)
- [W7] [musubi-tuner 的 MiniMax H3 文档](https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/docs/minimax_h3.md)
- [W8] [musubi-tuner 的 one_frame 文档](https://raw.githubusercontent.com/kohya-ss/musubi-tuner/main/docs/minimax_h3_1f.md)
- [W9] [Fizgig 的 MiniMax H3 文档](https://raw.githubusercontent.com/shootthesound/Fizgig/master/docs/MINIMAX_H3.md)
- [W10] [Fizgig 的 CLI 文档](https://raw.githubusercontent.com/shootthesound/Fizgig/master/docs/CLI.md)
- [W11] [Fizgig 9.7.9 发布页](https://github.com/shootthesound/Fizgig/releases/tag/v9.7.9)
- [W12] [Fizgig 的 README 与发布记录索引](https://raw.githubusercontent.com/shootthesound/Fizgig/master/README.md)
- [W13] [Iron Mind 的 H200 速度与显存实测](https://iron-mind.ai/blog/minimax-h3-comfyui-bf16-pruned-turbo-vram-benchmark)

### 官方教程引用的 PR（链接已核对，PR 正文未单独抓取，4 条）

- [P1] [ContextWindows PR #17425](https://github.com/Comfy-Org/ComfyUI/pull/17425)
- [P2] [AddGuide PR #15439](https://github.com/Comfy-Org/ComfyUI/pull/15439)
- [P3] [潜噪声掩码 PR #15375](https://github.com/Comfy-Org/ComfyUI/pull/15375)
- [P4] [Model Sparse Attention PR #16072](https://github.com/Comfy-Org/ComfyUI/pull/16072)

### 仅搜索摘要（正文未核对，4 条）

- [S1] [loractl issue #204](https://github.com/laurigates/loractl/issues/204)：提到 17n+5 帧网格与 5 秒 120 帧向下取整。
- [S2] [fal 的 MiniMax H3 LoRA 训练教程](https://fal.ai/learn/devs/how-to-train-a-lora-for-minimax-h3)：只看到标题与摘要。
- [S3] [musubi-tuner issue #1029](https://github.com/kohya-ss/musubi-tuner/issues/1029)：只看到支持路线图的标题与摘要。
- [S4] [第三方 Segment Planner 节点](https://comfy.icu/node/MiniMaxH3LongVideoPlannerT8)：只看到分段规划的描述摘要。

## 7. 建议下一步（本次没有执行）

1. 在 product 上先确认 Fizgig 版本不低于 9.7.9，ComfyUI 版本不低于 0.44.0。如果版本不足，按项目既定流程升级后再做实测。
2. 用已经验证过的 124 帧×0.25MP 配置做一次 In pieces 生成，观察接缝、显存峰值和每片耗时。这一步只做生成，不启动训练。
3. 用同一段素材跑一次 ComfyUI ContextWindows，比较 124/39 与 362/39 两种窗口的接缝质量和显存占用。
4. 在拿到本机的接缝质量结果之前，不启动超过 124 帧的训练实验。阶段 2 的 124 帧配置仍然是 24GB 上已经验证过的上限。
5. 如果长片需要固定人物身份和声音，先核算额外 21GB 的 Ref2VA 参考 DiT 能否与现有权重同时装载，再决定是否走 R2V 路径。