# H3 视频 LoRA 训练数据集调研（HF 开源视频数据集选型）

> 文档版本：v1.0 | 日期：2026-11-27 | 作者：video-data-sources（lead 委托的子代理） | 状态：初稿
>
> 调研方法：全部元数据走本机代理（127.0.0.1:7897）经 `hf-mirror.com/api/datasets` 实测抓取，非记忆；README 与 LICENSE 文件逐个抓回本地。原始抓取件在本机 `R:\Temp\.tmp-run\video-data-sources\`（`search_summary.jsonl` 第一批 21 个关键词、`search_summary2.jsonl` 第二批 14 个关键词、`detail.json` + `detail\<owner>__<name>\{meta.json,tree.json}` 27 个仓库的元数据与文件树、`readme\<owner>__<name>\` 17 个仓库的 README、`community\` 社区文档）。未查实的地方一律标注「未查实」，不替作者背书。

## 1. H3 的数据契约（对照基准）

来源：Fizgig 第一方源码 `src/fizgig/minimax/clip.py`、`families/minimax.py`（已抓至 `community\fizgig_minimax_h3.md`）与 musubi-tuner 官方文档 `docs/minimax_h3.md`（已抓至 `community\musubi_minimax_h3.md`），两个工具对同一份契约的描述一致：

- 容器：`.mp4`（其它格式要先转成 mp4）。
- 帧率：**严格 24fps**。Fizgig 见到不是 24fps 的片段直接拒绝加载；musubi 侧按帧时间戳归一到 24fps，但源 fps 偏离越大越容易在音频对齐检查上失败。
- 帧数：必须在 **17n+5 网格**上（5 / 22 / 39 / 56 / 73 / 90 / 107 / 124 …）。发布模型的时长覆盖 5–15 秒，对应 124–345 帧（步长 17）。第一轮 LoRA 建议取 **124 帧**（= 5.17 秒，正好落在发布分布起点）。
- 宽高：**32 的倍数**；开源权重分辨率以**短边 768p** 为准（musubi 默认 `resolution=[768,1344]`、`enable_bucket=true`）。
- 音频：**32kHz 立体声，或者干脆无音轨**（无音轨时自动补静音占位）。音频时间戳偏移超过 25ms 记日志，缺口大于 200ms 会报 `Audio stream is discontinuous` 并放弃该片段。最省事的做法是训练时直接丢掉音轨（`-an`），合同允许。
- H3 是 fl2va（文生视频 + 首尾帧）模型，ref2va 需要额外 21GB 的 ref DiT，本轮不涉及。
- 许可：H3 本身不限制训练数据来源，但本项目目标是商用产出，训练数据要能合法商用。H3 社区许可的硬条款（年营收 2000 万美元以上需书面授权、排除 EU/UK/美国/韩国、产出与权重不得用于训练非 H3 系模型）见 `docs/research/10-h3-model-and-dataset.md` 第 1 节。

## 2. 候选数据集对比表（HF 镜像 API 实测，2026-11-27）

### 2.1 通用大规模语料（LoRA 场景用不上全量，只当取片段的水库）

| 仓库 | 规模 | 分辨率 / 帧率 | 许可（实测标签） | 对 H3 的判断 |
|---|---|---|---|---|
| [nkp37/OpenVid-1M](https://hf-mirror.com/datasets/nkp37/OpenVid-1M) | 100 万条，约 3.5TB（100 多个 30GB 左右的 zip 分片）；93k 下载 / 301 likes | 全部 ≥512×512，其中 43.3 万条 1080p（整理成 OpenVidHD） | **CC-BY-4.0**（署名即可商用） | 论文级高质量语料（ICLR 2025，arXiv 2407.02371）。全量太大；可按 caption 关键词挑 20–50 段。视频源是 YouTube 抓取，需要重采样到 24fps |
| [finetrainers/OpenVid-60k-split](https://hf-mirror.com/datasets/finetrainers/OpenVid-60k-split) | 6 万条精选子集（按美学分与运动分过滤，只保留 80–240 帧的片段），约 360GB webdataset（34 个约 10GB 的 tar） | 继承 OpenVid-1M（≥512×512） | **CC-BY-4.0** | 比全量省事的 OpenVid 入口。自带 aesthetic_score / motion_score / temporal_consistency_score / camera_motion / fps / seconds 字段，可以直接按分数筛片段，省去自己做质量过滤 |
| [mvp-lab/OpenVidHD-0.4M-720p-48fps](https://hf-mirror.com/datasets/mvp-lab/OpenVidHD-0.4M-720p-48fps) | 40 万条，720p | **48fps**（需要折半到 24fps，恰好无损降采样） | 仓库无 license 标签（**未查实**，沿用 OpenVid 系 CC-BY-4.0 需自行确认） | 48fps 是双速率，转 24fps 成本最低的一种（抽帧即得，不需插帧）。许可没标清，商用前要核实 |
| [fal/cosmos-openvid-1m](https://hf-mirror.com/datasets/fal/cosmos-openvid-1m) | 100 万条 parquet | 已是 Cosmos 标记化 latent（列：serialized_latent / caption / fps / video） | Apache-2.0 | **不能喂 H3**：这是给 Cosmos 系 VAE 用的潜在表示，不是原始 mp4。记录为排除项 |
| [LanguageBind/Open-Sora-Plan-v1.1.0](https://hf-mirror.com/datasets/LanguageBind/Open-Sora-Plan-v1.1.0) | 10 万–100 万条 webdataset；13.4 万下载 / 56 likes | 混采（Pexels、WebVid 等） | **MIT**（实测标签） | Open-Sora 计划的全量训练集，是下面 Pexels 子集的源头。全量太大，直接取它的 Pexels 子集更合适 |
| [TempoFunk/webvid-10M](https://hf-mirror.com/datasets/TempoFunk/webvid-10M) | 1000 万条（标签） | 仅 YouTube 链接 + 文本的元数据 | 标 **AGPL-3.0**（**未查实**，原 WebVid 无统一许可） | 只有链接没有视频，要自己从 YouTube 下载。YouTube 条款对训练用途有争议，AGPL 标签若属实还有传染性风险。**排除** |
| [TempoFunk/hdvila-100M](https://hf-mirror.com/datasets/TempoFunk/hdvila-100M) | 1 亿条（标签） | 21.5GB 的纯元数据 jsonl | 标 AGPL-3.0（**未查实**） | 同上，只有元数据。HD-VILA-100M 的真实数据不在 HF，记录为「太大只记录」项 |
| [multimodalart/panda-70m](https://hf-mirror.com/datasets/multimodalart/panda-70m) | 7000 万条（标签） | 只有 CSV 元数据，真实文件在 Snap 的 S3（github.com/snap-research/Panda-70M） | 仓库无 license 标签（**未查实**） | 同上，HF 上是元数据镜像。Panda-70M 的 8 个子集各自许可不一，子集化成本高，LoRA 场景不划算 |
| [CinematicT2vData/cinepile-t2v-comb](https://hf-mirror.com/datasets/CinematicT2vData/cinepile-t2v-comb) | 10 万–100 万条 parquet；`raw_videos_batched` 10 个约 50GB 的 zip | 电影级素材（未逐一实测分辨率） | 无 license 标签（**未查实**） | CinePile 衍生。许可不明，先不碰 |

### 2.2 Pexels 系（商用库存视频，本轮首选来源）

| 仓库 | 规模 | 分辨率 / 帧率 | 许可（实测标签） | 对 H3 的判断 |
|---|---|---|---|---|
| [zengxianyu/open-sora-pexels-subset](https://hf-mirror.com/datasets/zengxianyu/open-sora-pexels-subset) | **9750 段视频，31910 条 caption**（513f 源 4452 条、65f 源 27458 条），约 120GB（约 120 个 1GB 的 tar）；8.5k 下载 | 继承 Pexels 库存视频（多为 1080p，24–30fps 混采，未逐段实测） | 仓库标 **Apache-2.0**；底层素材是 Pexels 库存视频，Pexels 许可本身允许商用且不需要署名 | **本轮首选**。每段都带 caption（来自 Open-Sora-Plan-v1.1.0 的两份标注文件），`manifest.parquet`（sample_id / video_id / shard / video_size_bytes）+ `annotations/captions.parquet`（caption / frame_idx / source）支持按关键词筛片段再按 shard 名只下 1–2 个 tar |
| [OpenVideo/pexel-0808-complete-final-test](https://hf-mirror.com/datasets/OpenVideo/pexel-0808-complete-final-test) | 10 万–100 万条 Pexels 视频，356 个约 2GB 的 parquet（约 700GB） | 同上 | **CC-BY-4.0** | 更全的 Pexels 镜像但没有现成 caption（parquet 里是视频字节）。如果 open-sora-pexels-subset 的 9750 段选不够，来这里补 |
| [minh132/pexels-videos](https://hf-mirror.com/datasets/minh132/pexels-videos) | 523 段裸 `.mp4`（单文件 3–43MB，SD2HD 规格），无 README | 约 1080p（未逐段实测帧率） | 无 license 标签（**未查实**） | 开箱即用的裸文件、下载最简单（不用解 tar），适合「只想快速拿 20 段能动的 mp4 验证流水线」的场景。许可要靠 Pexels 源许可兜底，仓库自身没声明 |

### 2.3 垂直场景（对应 H3 的目标行业：广告 / 品牌 / 电商 / 产品设计）

| 仓库 | 规模 | 内容 | 许可（实测标签） | 对 H3 的判断 |
|---|---|---|---|---|
| [FashionVideo/xhs_video_data](https://hf-mirror.com/datasets/FashionVideo/xhs_video_data) | 35052 行 ≈ 1 万个**合成**时尚视频 + 3 万张图（data.jsonl 字段 id / prompt / video_url / ref1 / group_type） | 参考图引导的时尚视频生成研究集；源图是授权的小红书图片，**目标视频是从图合成的，不是实拍** | **CC-BY-NC-4.0（非商用）** | **商用排除**。内容形态（虚拟试穿）倒是贴电商，但 NC 条款直接砍掉，且合成视频喂给 H3 学「假动效」方向也不对 |
| [svjack/MAUVIKAT_Product_Posters_Qwen_Image_layered_videos](https://hf-mirror.com/datasets/svjack/MAUVIKAT_Product_Posters_Qwen_Image_layered_videos) | 40 段 mp4（单文件 0.6–1MB） | 「喵维卡特」品牌的产品海报广告视频（Qwen-Image 分层合成） | 无 license 标签（**未查实**） | 形态最贴「品牌广告视频」目标，但规模只有 40 段、且是合成素材、许可不明。可作风格参考或联系作者授权后并入方案 C |
| [netflix/Vera-Layered-Video-Dataset](https://hf-mirror.com/datasets/netflix/Vera-Layered-Video-Dataset) | 1 万–10 万条（train-set / test-set）；2.4 万下载 | Netflix 论文「内容保持型视频编辑」的配套集（arXiv 2606.23610）：原视频 + 编辑层 + 合成结果 | **Apache-2.0** | 许可干净、量大，但它是「编辑层」三元组结构，拿来当纯 t2v 语料要拆。备选水库 |
| [visionsupply/cinematic-video-dataset](https://hf-mirror.com/datasets/visionsupply/cinematic-video-dataset) | 14 个预览片段（完整集 gated） | 商业授权的电影感素材，最高 8K | gated + license:other（**付费授权**，按邮件谈价） | 想要真正「广告级」画质时唯一正规渠道，但要花钱、要逐案签。记录为远期选项 |
| [Zovda/dm0015-4k-video-samples](https://hf-mirror.com/datasets/Zovda/dm0015-4k-video-samples) | 4 段 3840×2160 @ 50–60fps，共 219MB | 4K 样片 | gated（manual）+ license:other（**未查实**，按邮箱联系授权） | 4K 对我们没有意义（短边 768p 就够），跳过 |
| [NetherlandsForensicInstitute/synthetic-portrait-videos](https://hf-mirror.com/datasets/NetherlandsForensicInstitute/synthetic-portrait-videos) | 不到 1000 条 | AI 生成的人像视频（deepfake 检测研究用） | CC-BY-SA-4.0（SA 要求同协议传播，商用本身可以） | 内容是生成式人像，不适合学真实商品运动，跳过 |
| [Tinghong-Ye66/dance_1723_video_10s](https://hf-mirror.com/datasets/Tinghong-Ye66/dance_1723_video_10s) / [Biubiu95/dance-videos](https://hf-mirror.com/datasets/Biubiu95/dance-videos) | 907 个 / 1000–10000 个裸 mp4（单文件 0.5–6MB，约 10 秒） | 舞蹈片段，带 metadata.jsonl 侧车 | 无 license 标签（**未查实**） | 时长（10 秒）正好能裁出 124 帧 + 剩一半。若将来做「人物动效」风格 LoRA 可用；许可不明，先用要核实 |
| [svjack/Xiang_Warm_Daily_Life_Short_Videos](https://hf-mirror.com/datasets/svjack/Xiang_Warm_Daily_Life_Short_Videos) / [harpreetsahota/random_short_videos](https://hf-mirror.com/datasets/harpreetsahota/random_short_videos) | 约 10 段 / 412 段（fiftyone 导出） | 温馨日常中文短片 / 随机短视频 | 无 license 标签（**未查实**） | 太小太杂，只能当流水线测试素材 |

### 2.4 社区「H3 训练数据」现成分享（小样本 LoRA 的实物参照）

来源：Civitai 文章 [civitai.com/articles/36097](https://civitai.com/articles/36097)（CitronLegacy，2026-10-03，正文已抓至 `community\civitai_small_datasets.html`）+ 各 HF 仓库 README 实测（`readme\` 目录）。

| 仓库 | 构成 | 规格（README 原文） | 许可 | 判断 |
|---|---|---|---|---|
| [CitronLegacy/NagaDance_H3](https://hf-mirror.com/datasets/CitronLegacy/NagaDance_H3) | 单个 zip，6 文件约 6MB：3 段 mp4 + 3 条 caption | 768×1152（竖屏 2:3），**30fps**，每段约 5.13 秒，H.264+AAC；触发词 `n4g4d4ns3` | license:other（**未查实**，作者自产动漫角色素材） | 动漫角色向。证明「3 段视频就能训一个 H3 LoRA」；但 30fps 要重采样，角色内容与我们（电商/广告）无关，只当规格参照 |
| [CitronLegacy/StarfireTT_H3](https://hf-mirror.com/datasets/CitronLegacy/StarfireTT_H3) | 36 文件约 5MB：10 图 + 8 段 mp4 + 18 caption | 视频 1.6–6.2 秒 @ **25fps**（其中一段 1920×1060）；图 416×934 到 1920×1080 混尺寸 | license:other（未查实） | 同上，图视频混合集；25fps 同样要重采样 |
| [CitronLegacy/Supergirl_H3](https://hf-mirror.com/datasets/CitronLegacy/Supergirl_H3) | 24 文件约 24MB：8 png + 4 段 mp4 + 12 caption | 视频 1920×1080 @ 约 30fps，0.7–7.7 秒；图统一 832×1216；触发词 `sprgrl` | license:other（未查实） | 同上 |
| [CitronLegacy/FlonneCollegeCutie_H3](https://hf-mirror.com/datasets/CitronLegacy/FlonneCollegeCutie_H3) | 76 文件约 2.6MB：13 jpg + 25 mp3 + caption | 纯图 + 纯音频 | license:other（未查实） | 图音混合，无视频，只说明 H3 训练支持图+音频组合 |
| [lcdrzxlcdrzx/minimax-h3-lora-runbook](https://hf-mirror.com/spaces/lcdrzxlcdrzx/minimax-h3-lora-runbook)（LCR 的 runbook，README 已抓至 `community\lcr_runbook.md`） | 训练操作手册 | 覆盖环境搭建、显存配置、1 步测试、训练监控；**没有推荐具体数据集** | — | 数据层面无可借鉴，留作操作流程参考 |
| [fei567/open-video-prompts](https://hf-mirror.com/datasets/fei567/open-video-prompts) | 提示词集（Apache-2.0，标签含 minimax-h3） | 只有 prompt 没有视频 | Apache-2.0 | 写 caption 时的措辞参照 |
| [jbilcke-hf/video-lora-training-\*](https://hf-mirror.com/datasets/jbilcke-hf/video-lora-training-rickroll) 等 3 个 | 几十到几百下载的演示集（rickroll、silly symphony 等） | 极小 | 各异（**未查实**） | 演示性质，无实际价值 |

**社区少样本实践的结论（两个训练器的文档 + Civitai 文章交叉印证）：**

1. 数量：社区公开的 H3 视频 LoRA 训练集就是 **3–8 段视频**（Civitai 文章里 4 个实例：3 / 8 / 4 段 + 若干静帧）。Civitai 托管训练用默认配方且步数 ≥3000；本地跑默认配方再调 Dim/Alpha 到 32、Resolution 1024、手动调 epochs。
2. 分辨率与帧率：社区分享的片段都是 **25/30fps、768×1152 或 1920×1080**——没有一个天然符合 H3 的「严格 24fps + 17n+5 帧数」契约，喂进 Fizgig 之前**全部要重采样**。这反过来证明：重采样流水线是 H3 数据工作的固定成本，选哪个数据集都不省这一步。
3. 步数与配方：Fizgig 两个官方预设「H3 Fast」（LoRA rank 8、50 epochs）与「H3」（rank 16、60 epochs，面向大数据集长训）；musubi 的 minimax_h3 文档示例 `--max_train_epochs 16`，默认 `target_frames=[124]`、`frame_extraction="head"`（从头部取帧）、`resolution=[768,1344]`。Reddit r/StableDiffusion 帖子 [1vzq3zd](https://www.reddit.com/r/StableDiffusion/comments/1vzq3zd/)（snippet，直连被 403 挡）提到纯视频的 AIO NSFW LoRA 在 H200 上跑了约 40 小时——对我们 4090 的参照是「纯视频比图+视频混合慢一个量级」。
4. 成本感知：Fizgig 文档给出 clip 步数成本 = 22 帧约为静帧 7 倍、124 帧约 37 倍；24GB 卡在 107–124 帧档位要求 ≤0.25MP。所以第一轮用 124 帧 + 0.25MP（768 短边）是显存安全的上限。

## 3. 数据预处理流水线

### 3.1 下载与解包（远端 kpai-cui-api-1 执行，它直连更快、不走代理）

Pexels 子集是 webdataset 分片，按 manifest 选定片段后**只下需要的 shard**，不要整库拉 120GB：

```bash
# 远端 Ubuntu，huggingface_hub 已随 Fizgig venv 就位
# 1) 先下两个小 parquet，本地筛 caption 关键词（product / food / tech / lifestyle ...）
hf download zengxianyu/open-sora-pexels-subset \
  --include "manifest.parquet" --include "annotations/captions.parquet" \
  --local-dir /mnt/vdb/data/pexels-subset

# 2) 用 python 读 captions.parquet，按关键词命中 sample_id → 查 manifest.parquet 得到 shard 名
#    （例如命中 20 段，分布在 3 个 shard）
# 3) 只下命中的 shard（每个约 1GB）
hf download zengxianyu/open-sora-pexels-subset \
  --include "videos/5000_0_shard_0007.tar" --include "videos/5000_0_shard_0012.tar" \
  --local-dir /mnt/vdb/data/pexels-subset

# 4) 解包：tar 内是 <sample_id>.mp4 之类裸文件
mkdir -p /mnt/vdb/data/pexels-subset/raw && tar -xf <shard>.tar -C /mnt/vdb/data/pexels-subset/raw
```

裸 mp4 仓库（如 minh132/pexels-videos）直接 `hf download` 整个 repo 即可，无需解包。

### 3.2 批量重采样命令模板（核心交付）

目标：任意来源 mp4 → H3 契约片段（24fps、124 帧、短边 768 且两边都是 32 的倍数、无音轨）。一条 ffmpeg 命令同时完成缩放 + 转帧率 + 裁帧数：

```bash
# 单条转换（Linux 远端或 WSL 均可）
# 参数说明：
#   scale 表达式：横屏（宽>高）时高取 768、宽按比例算后向下取到 32 的倍数；
#                 竖屏反之。短边恒为 768，长边是 32 的倍数。
#   fps=24：先缩放再抽帧（scale 在 fps 前），避免抽帧后再缩放的顺序误差
#   trim：从头部数 124 帧（17*7+5，5.17 秒），丢弃余帧
#   -an：丢音轨（H3 合同允许无音轨，省去 32kHz 对齐检查的全部麻烦）
ffmpeg -hide_banner -loglevel error -i in.mp4 \
  -vf "scale=w='if(gte(iw,ih),trunc(iw*768/ih/32)*32,768)':h='if(gte(iw,ih),768,trunc(ih*768/iw/32)*32)',fps=24,trim=start_frame=0:end_frame=124,setpts=PTS-STARTPTS" \
  -an -c:v libx264 -preset slow -crf 18 -pix_fmt yuv420p -r 24 \
  out_124f.mp4
```

批量脚本（在 4090 上对 20 段跑，约几分钟）：

```bash
#!/usr/bin/env bash
# prepare_h3_clips.sh SRC_DIR OUT_DIR [FRAMES=124]
set -euo pipefail
SRC_DIR=$1; OUT_DIR=$2; FRAMES=${3:-124}
mkdir -p "$OUT_DIR"
for f in "$SRC_DIR"/*.mp4; do
  base=$(basename "$f" .mp4)
  # 源片必须够长：FRAMES 帧 @24fps 至少需要 FRAMES/24 秒，否则跳过
  dur=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$f")
  need=$(awk -v n="$FRAMES" 'BEGIN{printf "%.2f", n/24}')
  ok=$(awk -v d="$dur" -v n="$need" 'BEGIN{print (d>=n)?1:0}')
  if [ "$ok" != "1" ]; then echo "SKIP $f (duration ${dur}s < ${need}s)"; continue; fi
  ffmpeg -hide_banner -loglevel error -i "$f" \
    -vf "scale=w='if(gte(iw,ih),trunc(iw*768/ih/32)*32,768)':h='if(gte(iw,ih),768,trunc(ih*768/iw/32)*32)',fps=24,trim=start_frame=0:end_frame=$FRAMES,setpts=PTS-STARTPTS" \
    -an -c:v libx264 -preset slow -crf 18 -pix_fmt yuv420p -r 24 \
    "$OUT_DIR/${base}_${FRAMES}f.mp4"
done
```

验收断言（每段转换完跑一遍，全过才进训练目录）：

```bash
# 输出 JSON 里逐项核对：r_frame_rate=="24/1"、nb_frames==124（或任意 17n+5）、
# width%32==0、height%32==0、短边==768
ffprobe -v error -select_streams v:0 \
  -show_entries stream=width,height,r_frame_rate,nb_frames -of json out_124f.mp4
```

帧数想换档位时，FRAMES 只能取 17n+5 网格内的值（22/39/56/73/90/107/124…）；源片不够 5.2 秒就降档到 90 帧（3.75 秒）而不是硬凑。

### 3.3 质量过滤

20 段这个规模，人眼过一遍就够；自动化手段按成本从低到高：

1. **黑帧 / 静止帧**：`ffmpeg -i in.mp4 -vf "blackdetect=d=0.5:pix_th=0.1" -f null -`，输出里出现 `black_start` 段即弃；场景切换用 `select='gt(scene,0.05)'` 抽帧预览。
2. **模糊**：抽 5 帧算拉普拉斯方差（OpenCV：`cv2.Laplacian(gray, cv2.CV_64F).var()`），均值低于约 100 判为糊片（阈值是经验值，首轮可放宽，靠人眼复核）。
3. **现成打分**：如果改用 `finetrainers/OpenVid-60k-split`，aesthetic_score / motion_score / temporal_consistency_score 三个字段直接排序取头部，不用自己算。
4. **caption 质量**：open-sora-pexels-subset 的 caption 是机器标注，训练前要按 Fizgig 的 caption 惯例重写为「触发词开头 + 平实内容描述」（Civitai 文章的做法，见 `community\civitai_small_datasets.html`），风格类描述不进 caption。

### 3.4 HF `datasets` 库的视频支持说明

`datasets` 的 `features.Video()` 能解码 parquet 内嵌的视频字节（`load_dataset(..., streaming=True)`），适合直接拿 caption + 缩略帧做筛选；但把视频落盘成 mp4 文件这一步，走 `huggingface_hub`（`hf download` 指定 include）+ tar 解包更直接，绕开 datasets 的视频解码依赖（torchcodec / PyAV）。musubi/Fizgig 的训练目录契约都是「mp4 + 同名 .txt」，落盘是必经之路。

## 4. 三个推荐数据方案

共同前提：无论选哪个方案，所有片段都要过一遍 3.2 节的 ffmpeg 流水线（24fps + 124 帧 + 短边 768 + 丢音轨），这是 H3 的硬性入口。

### 方案 A：公开商用库存视频 20 段（推荐第一轮用这个）

- 来源：`zengxianyu/open-sora-pexels-subset`（Apache-2.0 + Pexels 源许可允许商用、不需署名）。
- 做法：读 captions.parquet 按关键词（product / lifestyle / food / tech / city 之类贴 H3 目标行业的词）筛出 20 段 → 查 manifest 定位 shard → 下 1–3 个 1GB 的 tar → 解包 → ffmpeg 批量转。
- 成本：下载量 1–3GB（不是 120GB），转换 20 段几分钟，caption 用现成的改写成触发词格式。
- 风险：库存视频偏生活场景而非产品特写；20 段的多样性由 caption 筛选保证。

### 方案 B：自拍 5 段（零许可风险，完全可控）

- 来源：自己拍。手机 / 相机拍 5 段 5.2 秒以上的产品或场景短片（固定机位优先，保证首尾帧可用——正好喂 fl2va 的首尾帧条件）。
- 做法：相机直接设 24fps 拍，分辨率 ≥1080p；过一遍 ffmpeg 流水线（主要做缩放与裁帧）。
- 成本：拍摄半天；许可零风险（自己拍的）；内容 100% 贴目标品牌。
- 风险：拍摄水平不稳定；5 段偏少，身份记忆可能不够稳（社区 3–8 段可训，但那是角色一致性场景，产品 LoRA 建议更多）。

### 方案 C：混用（公开 10–20 段 + 自拍 5 段）

- 来源：方案 A 的公开片段一半 + 方案 B 的自拍全量。
- 做法：公开片段提供多样性（镜头语言、场景），自拍片段锚定目标产品身份；caption 统一用同一触发词。
- 成本：A + B 的并集；多一次拍摄协调。
- 风险：混用时两批素材的风格差异可能让 LoRA 学出「分裂风格」，需要 caption 描述对齐；第二轮实验再验证。

**排除清单**（及原因）：FashionVideo/xhs_video_data（CC-BY-NC 非商用，商用目标直接排除）；fal/cosmos-openvid-1m（latent 格式，不是原始视频）；TempoFunk 两个（只有元数据 + AGPL 标签未查实）；visionsupply / Zovda（gated 付费/邮件授权，本轮不花预算）；MineralVid 未在 HF 镜像检索到同名仓库（未查实，官方渠道是 GitHub）。

## 5. 结论与下一步

1. **第一轮数据就用方案 A**：`zengxianyu/open-sora-pexels-subset` 挑 20 段。
2. 落地顺序：远端下两个 parquet → 关键词筛 20 段 → 下对应 shard → ffmpeg 批量转换 → ffprobe 断言全过 → 配触发词 caption → 交给 Fizgig「H3 Fast」预设（rank 8、50 epochs）开训。
3. 方案 B/C 作为第二轮变量：AGENTS.md 阶段 2 的单变量矩阵里「数据量」这一维正好用 A（20 段）对 C（10+5）对 B（5 段）来跑。
4. 待办核实项：mvp-lab/OpenVidHD、minh132/pexels-videos、svjack 各仓库、CinematicT2vData 的许可均为「未查实」，只在方案 A 不够用时才需要去补证。

## 6. 来源清单

- Fizgig H3 文档与发布说明：`R:\Temp\.tmp-run\video-data-sources\community\{fizgig_minimax_h3.md, fizgig_release_v4.md, fizgig_cli.md}`（LSDJesus/fizgig 仓库 docs/MINIMAX_H3.md 等）
- musubi-tuner H3 文档：`community\musubi_minimax_h3.md`、`community\musubi_minimax_h3_1f.md`（github.com/kohya-ss/musubi-tuner docs/）
- Civitai 小数据集文章：https://civitai.com/articles/36097 （`community\civitai_small_datasets.html`）
- LCR runbook：`community\lcr_runbook.md`（hf-mirror.com/spaces/lcdrzxlcdrzx/minimax-h3-lora-runbook）
- Reddit 讨论 snippet：https://www.reddit.com/r/StableDiffusion/comments/1vzq3zd/ （直连 403，仅 research 工具 snippet）
- 数据集元数据（hf-mirror.com/api/datasets 实测）：https://hf-mirror.com/datasets/nkp37/OpenVid-1M 、https://hf-mirror.com/datasets/finetrainers/OpenVid-60k-split 、https://hf-mirror.com/datasets/mvp-lab/OpenVidHD-0.4M-720p-48fps 、https://hf-mirror.com/datasets/fal/cosmos-openvid-1m 、https://hf-mirror.com/datasets/LanguageBind/Open-Sora-Plan-v1.1.0 、https://hf-mirror.com/datasets/zengxianyu/open-sora-pexels-subset 、https://hf-mirror.com/datasets/OpenVideo/pexel-0808-complete-final-test 、https://hf-mirror.com/datasets/minh132/pexels-videos 、https://hf-mirror.com/datasets/netflix/Vera-Layered-Video-Dataset 、https://hf-mirror.com/datasets/FashionVideo/xhs_video_data 、https://hf-mirror.com/datasets/svjack/MAUVIKAT_Product_Posters_Qwen_Image_layered_videos 、https://hf-mirror.com/datasets/svjack/Xiang_Warm_Daily_Life_Short_Videos 、https://hf-mirror.com/datasets/Tinghong-Ye66/dance_1723_video_10s 、https://hf-mirror.com/datasets/Biubiu95/dance-videos 、https://hf-mirror.com/datasets/visionsupply/cinematic-video-dataset 、https://hf-mirror.com/datasets/Zovda/dm0015-4k-video-samples 、https://hf-mirror.com/datasets/TempoFunk/webvid-10M 、https://hf-mirror.com/datasets/TempoFunk/hdvila-100M 、https://hf-mirror.com/datasets/multimodalart/panda-70m 、https://hf-mirror.com/datasets/CinematicT2vData/cinepile-t2v-comb 、https://hf-mirror.com/datasets/NetherlandsForensicInstitute/synthetic-portrait-videos 、https://hf-mirror.com/datasets/CitronLegacy/NagaDance_H3 、https://hf-mirror.com/datasets/CitronLegacy/StarfireTT_H3 、https://hf-mirror.com/datasets/CitronLegacy/Supergirl_H3 、https://hf-mirror.com/datasets/CitronLegacy/FlonneCollegeCutie_H3 、https://hf-mirror.com/datasets/fei567/open-video-prompts 、https://hf-mirror.com/datasets/jbilcke-hf/video-lora-training-rickroll 、https://hf-mirror.com/datasets/harpreetsahota/random_short_videos 、https://hf-mirror.com/datasets/AbigailDavised/short-video-prompt-motion-taxonomy
- OpenVid-1M 论文：https://arxiv.org/abs/2407.02371 ；Vera 论文：https://arxiv.org/abs/2606.23610 ；Panda-70M 官方：https://github.com/snap-research/Panda-70M
- Pexels 许可（允许商用、无需署名）：https://www.pexels.com/license/ （网页可达性未在本轮实测，属公开常识性条款）
- 项目内对照文档：`docs/research/10-h3-model-and-dataset.md`（H3 机理与许可）、`docs/research/08-trainer-code-analysis.md`（musubi/Fizgig 代码深读）
