# H3 视频 LoRA full 单变量矩阵 —— 三档数据集与缓存

> 状态：**数据集已建成并通过验收；text/latent 缓存于 2026-11-29 14:56 启动，本文的缓存小节在跑完后回填。**
> 底座：MiniMax H3（开源权重，int8 基座）。训练机：`ssh product`（RTX 4090 24GB，`/mnt/vdb`）。
> 上游环境：`/mnt/vdb/fizgig/repo/`（venv 在 `repo/venv/`，torch 2.15.0+cu134）。
> 素材许可：Pexels（经 `zengxianyu/open-sora-pexels-subset` 分发，Apache-2.0 / Pexels 双许可）。
> 本档只做数据准备与缓存，**不启动训练**（GPU 训练由 lead 后续执行）。

## 0. 一句话结论

在 `product` 上建好 **3 / 9 / 30 段** 三档、**73 / 124 帧** 两档帧数、共 **6 个数据集**（`sunset_3/9/30` + `sunset_3/9/30_f124`）。三档为嵌套集合（3 ⊂ 9 ⊂ 30），保证数据量维度是干净的单变量。六档合计 **84 段 mp4**（3+9+30 × 2）全部通过 H3 契约验收（24fps、帧数 73/124、宽高 32 倍数、短边 768）。**六档 text / latent 缓存已全部完成（12 次运行均 RC=0）**，每档 `cache/` 内 safetensors 文件齐全，可直接供 6 格训练（帧数 73/124 × 数据量 3/9/30）复用。

**关键硬件限制（务必知会 lead）**：4090 上 H3 视频 VAE 编码一个完整 17 帧组的显存约 `0.9 + 52 × 百万像素` GiB。768p（1.05 MP）需要约 53 GiB，远超 24GB，因此 **Fizgig 会自动把每段 clip 的 latent 缓存降到 800×448（0.36 MP，卡片上限约 0.38 MP）**——这与首跑 `sunset-v1` 的行为一致（首跑 9 段中 6 段被降到 800×448）。后果：
- 6 格矩阵实际在 **800×448** 分辨率训练，而非 768p；
- 源 mp4 仍是 768p（通过验收的文件断言），只是 VAE latent 落在 800×448；
- 73 帧与 124 帧两档都落在同一个 800×448 桶（VAE 上限只跟宽高有关、跟帧数几乎无关，124 帧只比 22 帧多 0.3 GiB），**帧数维度不会被分辨率混淆**，单变量矩阵依然成立。

## 1. 素材来源与筛选

- 数据集：`zengxianyu/open-sora-pexels-subset`（9750 视频 / 31910 caption / 约 120 个 1GB tar）。
- 先用已下载的 `captions.parquet` + `manifest.parquet`（本地 `/mnt/vdb/fizgig/pexels/`）按词边界正则筛 sunset/sunrise/golden hour/dusk/twilight/afterglow，全库命中 **523 段**，分布在 120 个 shard。
- 本地已有 shard `5000_0_shard_0039`（首跑的 11 段，其中 9 段入 `datasets/sunset`）。
- 为扩到 30 段，新下 4 个命中最多的 5000_0 系 shard（各约 1GB，共 **4.1GB**，在 5GB 预算内）：
  `5000_0_shard_0002.tar`、`5000_0_shard_0037.tar`、`5000_0_shard_0022.tar`、`5000_0_shard_0015.tar`，存于 `/mnt/vdb/fizgig/pexels/tars/`（未删除，保留备查）。
- 从这 4 个 shard 的候选里，人工按“首条 caption 明确含 sunset/sunrise/golden hour/dusk 且主体是天空/水面/田野/城市而非人物动物车辆”挑出 **21 段新素材**，避开聚合 caption 的假阳性（如鸵鸟、室内市场、运河等）。

### 数据一致性风险（如实说明）
- 全部 30 段的 caption 都命中暖色主题词，但个别段主体偏杂（如 `5000_0_19384449` 是城市夜景暖天空、`5000_0_17901821` 含施工机械背景、`5000_0_20606175` 是沙漠暖光），与“纯日落天空”相比概念纯度略降。30 档是数据量上限档，用于观察数据量效应，概念一致性略宽是有意接受的取舍；若 lead 要求更纯，可只用 9 档。
- 全部素材来自同一 HuggingFace 子集、同一 Pexels 许可，无跨源风格漂移。

## 2. 三档定义（嵌套）

| 档 | 目录（73 帧） | 目录（124 帧） | 段数 | 组成 |
|---|---|---|---|---|
| 3  | `datasets/sunset_3`   | `datasets/sunset_3_f124`   | 3  | 9 段里最短/最好的 3 段：`5000_0_4938756`（日落云）、`5000_0_12629110`（森林日落）、`5000_0_5123097`（海滩日落） |
| 9  | `datasets/sunset_9`   | `datasets/sunset_9_f124`   | 9  | 直接复用首跑 `datasets/sunset` 的 9 段 |
| 30 | `datasets/sunset_30`  | `datasets/sunset_30_f124`  | 30 | 上述 9 段 + 新扩 21 段 |

每档目录含：`<id>.mp4` + 同名 `<id>.txt`（首条 caption）+ `dataset.toml` + `cache/`。

`dataset.toml`（六档同构，仅路径/帧数注释不同）：
```toml
[general]
resolution = [768, 1376]      # 源分辨率参考；VAE 实际会把 clip 缓存到 800x448
caption_extension = ".txt"
batch_size = 1
num_repeats = 1
enable_bucket = true
bucket_no_upscale = true

[[datasets]]
image_directory = "<档目录>"
cache_directory = "<档目录>/cache"
```

## 3. 重采样（踩坑规避）

- 单一 `-vf "fps=24,scale=W:H:flags=bicubic"`（**不能两个 `-vf`**，否则后者覆盖前者导致 30fps 被训练器拒绝）。
- 短素材用 `-stream_loop -1 -i src -frames:v N -t N/24` 循环补足到 73 / 124 帧。
- 去音轨 `-an`（H3 契约要 32kHz 立体声或无音轨）。
- 编码：`libx264 -preset veryfast -crf 18 -pix_fmt yuv420p -movflags +faststart`。
- 目标尺寸：短边 768，长边按源宽高比取 32 的倍数（多为 1376×768 或 768×1376，个别 768×1152）。
- `product` 无系统 ffprobe：转码用 venv 的 `imageio_ffmpeg`（`ffmpeg-linux-x86_64-v9.0.2`），探测用 OpenCV 4.10.0。

构建脚本（本地 `C:\Users\jaggar\AppData\Local\Temp\.tmp-run\h3-matrix-data\build_matrix.py`，远端副本 `/mnt/vdb/fizgig/build_matrix.py`）：从 4 个 tar 抽出 21 段原始 mp4 到 `/mnt/vdb/fizgig/pexels/videos/`，校验字节数与 manifest 一致，再重采样进各档并 cv2 复检。

## 4. 缓存（命令与状态）

命令模板（对齐首跑 `cache-h3.sh`）：
```bash
PY=/mnt/vdb/fizgig/repo/venv/bin/python
M=/mnt/vdb/fizgig/repo/user_data/models
DS=/mnt/vdb/fizgig/datasets
# text（Qwen3-VL-32B NVFP4 文本编码器，15GB）
$PY -m fizgig.families.cache --family minimax --stage text \
  --dataset_config "$DS/<档>/dataset.toml" \
  --model "$M/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
# latents（Video VAE int8，2.7GB）
$PY -m fizgig.families.cache --family minimax --stage latents \
  --dataset_config "$DS/<档>/dataset.toml" \
  --model "$M/vae/minimax_h3_video_vae_int8_convrot.safetensors"
```
六档按 `sunset_3 → sunset_9 → sunset_30 → _f124 三档` 顺序，每档先 text 后 latents，共 12 次运行。
- 日志：`/mnt/vdb/fizgig/cache_matrix.log`（tee）与 `/mnt/vdb/fizgig/cache_matrix.nohup.log`。
- 脚本：`/mnt/vdb/fizgig/cache_matrix.sh`（本地副本见 TEMP 目录 `cache_matrix.sh`）。
- **状态：2026-11-29 全部完成，12 次运行全部 RC=0。** 14:56 首次运行因脚本漏 `cd /mnt/vdb/fizgig/repo` 报 `No module named 'fizgig'`（venv 未把 `fizgig` 装进 site-packages，包在 `repo/src/fizgig`，靠 cwd=repo 解析）而中止；修正脚本头加 `cd /mnt/vdb/fizgig/repo` 后 15:00 干净重跑，15:19 全部完成。

缓存结果（text 文件数 = 段数 + 1 个 `uncond_*_te.safetensors`；latent 文件数 = 段数）：

| 数据集 | text 文件 | latent 文件 | text 耗时(s) | latent 耗时(s) | latent shape |
|---|---|---|---|---|---|
| sunset_3      | 4  | 3  | 54  | 34  | (24,22,28,50) |
| sunset_9      | 10 | 9  | 48  | 86  | (24,22,28,50) |
| sunset_30     | 31 | 30 | 45  | 207 | (24,22,28,50) |
| sunset_3_f124  | 4  | 3  | 41  | 42  | (24,37,28,50) |
| sunset_9_f124  | 10 | 9  | 38  | 138 | (24,37,28,50) |
| sunset_30_f124 | 31 | 30 | 42  | 378 | (24,37,28,50) |

latent 空间尺寸均 800×448 桶（28×50）：24GB 卡 VAE 显存只够约 0.36MP，768p（1376×768≈1.05MP）会 OOM，Fizgig 的 `vae.py::plan_clip_bucket` 自动把每段 clip latent 降到 800×448（与首跑 sunset-v1 的 6/9 段降桶一致）。源 mp4 仍是 768p（验收针对 mp4 文件），训练实际在 800×448 空间进行；73/124 两帧档落同一 800×448 桶，帧数变量不被分辨率混淆。73 帧档 latent 帧数 22、124 帧档 37。远端汇总文档：`/mnt/vdb/fizgig/datasets/DATASETS.md`。

## 5. 验收结果（数据集，已全部通过）

`build_matrix.py` 用 cv2 逐段断言，`matrix_build_report.json`（远端 `/mnt/vdb/fizgig/pexels/matrix_build_report.json`）：

| 数据集 | 帧 | 段数 | mp4 | txt | 验收通过 | 耗时(s) |
|---|---|---|---|---|---|---|
| sunset_3   | 73  | 3  | 3  | 3  | 3/3  | 0.1 |
| sunset_9   | 73  | 9  | 9  | 9  | 9/9  | 0.4 |
| sunset_30  | 73  | 30 | 30 | 30 | 30/30 | 33.6 |
| sunset_3_f124  | 124 | 3  | 3  | 3  | 3/3  | 5.1 |
| sunset_9_f124  | 124 | 9  | 9  | 9  | 9/9  | 19.3 |
| sunset_30_f124 | 124 | 30 | 30 | 30 | 30/30 | 64.0 |

断言项：`fps==24（±1e-3）、帧数==目标、宽高 %32==0、短边==768`。0 个坏段。

## 6. 磁盘余量

`/mnt/vdb` 196G 总。时间线：开工前 55G 余 → 下载 4 个 shard（4.1GB）后约 51G 余 → 缓存跑完后（含 4 个 tar 与六档 mp4/txt/cache 产物）**137G 用 / 50G 余**（`df -h /mnt/vdb`，2026-11-29 15:21）。缓存产物本身很小（六档合计 text 91 个 safetensors + latent 91 个，共约 0.5GB），占盘大头是 4 个原始 shard tar（4.1GB）与六档 84 段 mp4。
