# H3 模型机理与训练数据集选型

调查日期 2026-11-24。来源：MiniMax 官方博客、设计站 FAQ、Fizgig 第一方源码、HuggingFace 镜像 API 实测。所有数据集元数据为 API 实测抓取，非记忆。

## 1. H3 是什么模型

官方定义（https://www.minimax.io/blog/minimax-h3 ，2026-07-31）：H3 是通用全模态生成模型，在 text/image/video/audio 的统一上下文里理解输入，一次生成视频与同步立体声，最长 15 秒，API 侧 2K、开源权重原生 768p 短边。官方点名的强项是指令遵循、文字与品牌渲染、V2V 动作迁移；目标行业是广告、品牌、电商、产品设计、UI/UX、游戏。

两个权重变体（https://design.minimaxi.com/h3 FAQ）：
- FL2VA：文生视频 + 可选首/尾帧控制。这是可训练的默认底座。
- Ref2VA：全参照，最多 9 图 + 3 视频 + 3 音频，用于角色一致性、视频编辑、动作参照、镜头续写。需额外 21GB 的 ref DiT。

架构要点（Fizgig 第一方源码 `.drafts/fizgig/src/fizgig/minimax/model.py`、`families/minimax.py`）：
- H3 DiT 是 50 blocks 的 Transformer，hidden 5376、56 头、ffn 14336、latent 24 通道、patch (1,2,2)、文本维度 5120。Fizgig 版本是 ComfyUI 实现的纯 PyTorch 移植（该文件 GPL-3.0，不属 Fizgig 的 Apache-2.0）。
- pruned int8 权重保留了推理用的曲线表 AdaLN（adaln_t_table），LoRA 训在能被部署权重用的结构上；bf16 全量文件加载时量化到 NF4。
- LoRA 默认只训 blocks 20-49（likeness 最优，反向在窗口边界停下，步更快）；More Blocks 模式训 6-49（运动概念），blocks 0-5 不训——这两段会改变解剖结构和颜色。
- 训练 adapter 常开（Ostris 的 fl2va/ref2va adapter），作用是 de-distill：把被 CFG 蒸馏过的底座还原，让 LoRA 学得到身份。Fizgig 默认还开了 TREAD token routing（clip 步骤里一半视频 token 跳过中间 blocks）和 0.05 caption dropout、EMA 0.98。
- 关键坑：H3 检查点经过 CFG 蒸馏，普通 flow-matching LoRA 会 wash out（视频随步数变差、纯图像约 50 步崩坏）。补偿只有三条路：de-distill adapter、guidance loss、teacher matching。Fizgig 走的是第一条，作为固定 adapter 自动加上。
- int8 反向不可用：梯度行舍入让 LoRA 梯度与精确值余弦只有 0.2-0.6，因此反向走 bf16、正向走 W8A16。

许可（官方 FAQ）：社区许可免版税商用，年营收超 2000 万美元需书面授权，须标注 MiniMax H3，限制地区 EU/UK/美国/韩国。产物与训练出的衍生模型归使用者所有，但产出与权重不得用于训练或改进其它非 H3 系模型。这直接排除 H3 上的 DMD/DMAD 蒸馏路线。

## 2. H3 LoRA 吃什么数据（第一方数据契约）

来源：`.drafts/fizgig/src/fizgig/minimax/clip.py`、`families/minimax.py`、`dataset/config.py`。

- 静帧：图片文件夹 + 同名 `.txt` caption。不需要统一尺寸，enable_bucket 自动分宽高比桶。这是 likeness 与风格训练的主力，静帧按单帧视频处理（T=1），仍带 4 行静音 audio latent 以匹配底座布局。
- 片段：`.mp4`，严格 24fps，帧数落在 17n+5 网格（5/22/39/56/73/90/107/124），尺寸为 32 的倍数，音频 32kHz 立体声或无音轨。`_mute` 后缀表示只训视频不训音频。
- 默认数据规模 0.25MP；caption 用 trigger word 开头；风格类 caption 只描述内容、不描述风格。
- 官方下载 CLI：`python -m fizgig.scripts.fetch_dataset LINK DEST_FOLDER`，支持 HF 数据集、Google Drive 分享、直接 zip/tar。

## 3. HF 公开数据集候选（API 实测）

通过 `hf-mirror.com/api/datasets` 走本机代理抓取，元数据真实。

| 数据集 | 下载量 | 结构 | 与 H3 训练的匹配 |
|---|---|---|---|
| `google/dreambooth` | 4840 / 57 likes | 193 文件，每个主体一个文件夹、5 张 jpg（dog 目录实测 00-04.jpg），无 caption txt | 经典小样本主体 LoRA 集，_folder-per-subject_ 契约与 Fizgig 一致。可直接跑通；需补 caption sidecar（如 `a photo of sks dog`）。许可需进一步核实，README 头部未见 license 字段 |
| `yzwang/X2I-subject-driven` | 9567 / 15 likes | 547 文件，含 human / character / single / double / triple 分类 | 主体驱动生成，接近角色一致性场景；规模偏大（1M-10M），需取子集 |
| `ashraq/fashion-product-images-small` | 3392 / 47 likes | 2 个 parquet 共约 271MB，10K-100K 行 | 电商产品图，带属性 caption，匹配"产品/品牌一致性"痛点；需转图片文件夹 |
| `ImagenHub/Subject_Driven_Image_Generation` | 52 / 16 likes | 小样本 | 主体驱动基准，适合对照实验 |

## 4. 判断：先跑通，再打痛点

先跑通（验证执行层）：`google/dreambooth` 的单个主体（colorful_sneaker 或 backpack，5 张图）。理由：样本极小、缓存与训练都在分钟级、目录契约天然匹配、是业界公认的 LoRA 正确性基准。目标不是产出好模型，是验证"缓存 text/latents → 训练 → 预览"整条链在 4090 上真能走完，并量出显存与时间。

打行业痛点（有商业价值的方向）：H3 官方自己点名的痛点是角色一致性和品牌/文字渲染，对应三类数据：
- 角色一致性：同一角色的多角度照片集，走 Ref2VA 底座更对口，但需要额外 21GB ref DiT。
- 产品/品牌一致性：电商产品图，`ashraq/fashion-product-images-small` 现成，但需子集化。
- 小样本身份：dreambooth 范式，可迁移到用户自己的角色或产品素材。

顺序必须是先跑通再谈痛点。当前还没有任何视频 LoRA 产物，评测（VBench）只是准备好了尺子，没有可量的对象。

## 5. 当前阻塞（诚实记录）

1. GPU：4090 被 Windows 侧 `D:\ninfer-all\ninfer-serve.exe` 占 21612/23028 MiB，用户明确要求不干预、等其自动释放。
2. 权重：Fizgig 官方 CLI `fetch_models --family minimax` 正在下载 46.7GB，代理限速，DiT 从 74MB 推进到 532MB，远未完成。
3. 数据集未定：本文件给出候选，但尚未下载、未验证 caption 生成、未开始缓存。
4. 网络：bing 中文区把英文检索词当词典查，exa 代理超时，huggingface.co 主域不通；仅 hf-mirror.com 镜像和 minimax 官网可达。数据集元数据来自镜像 API。
