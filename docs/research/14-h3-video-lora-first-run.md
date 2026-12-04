# MiniMax H3 视频 LoRA 首跑实测（2026-11-27）

机器：`product`（RTX 4090 24 GB，94 GiB RAM，Ubuntu 24.04）。训练器：Fizgig 第一方实现（纯 PyTorch H3 DiT，非 musubi）。
本次是 SuperTuner 主线第一次真正跑完「视频数据 → 视频 LoRA → 视频产物」的完整链路。

## 1. 数据侧（可复现）

数据集：`zengxianyu/open-sora-pexels-subset` 的一个 shard（5000_0_shard_0039），词边界筛出 11 段含 sunset caption 的 clip，其中 9 段 caption 确实描述日落；其余两段 caption 不含 sunset，已剔除。

每段都过同一条 ffmpeg 重采样流水线，命中 H3 数据契约：

- 容器 `.mp4`、**严格 24 fps**
- **73 帧**（17×4+5，在 H3 的 17n+5 网格上）
- 宽高都是 32 的倍数，短边 768（横屏 1376×768，竖屏 768×1376）
- `-an` 丢音轨（本数据集无音频，H3 的音频行保持静音、不带 loss）

踩坑记录（重要）：第一版脚本写了两个 `-vf`（先 `fps=24` 后 `scale=...`），后者把前者覆盖掉，输出仍是 30 fps，被 Fizgig 的 clip 校验直接拒绝（`ClipRejected: 30 fps, but MiniMax H3 runs at 24`）。修正：**一个 `-vf` 里串 `fps=24,scale=W:H`**，用 cv2 而不是 ffprobe 验证（product 没有系统 ffmpeg/ffprobe，用 venv 里 imageio_ffmpeg 的 ffmpeg 做转码、OpenCV 做探测）。

重采样出来 73 帧有可能不满（短素材在 24fps 下不足 73 帧）时，用 `-stream_loop -1` 循环输入再 `-frames:v 73` 截断，11/11 全部精确落在 24fps/73 帧。

## 2. 缓存侧

- `--stage text`：Qwen3-VL-32B NVFP4 文本编码器，9 段 + uncond，落 `*_minimaxh3_te.safetensors`，共 6.9 MB。**text cache 不含权重，只编译码后的隐状态。**
- `--stage latents`：Video VAE int8，每段输出 `(24, 22, 28, 50)` 或 `(24, 22, 50, 28)`。22 个 latent 帧 = 73 个像素帧 / 4×因果下采样（ceil(73/4)=19? 不是——见下），共 33 MB。

**关于 22 个 latent 帧**：H3 的 latent 时钟是 (1,4,4,4,4) 重复，17 个像素帧对应 5 个 latent 帧。73 = 17×4 + 5，所以是 4 组 17 帧（各 5 个 latent）加最后 5 个像素帧（2 个 latent），合计 22。VAE 的 `encode_clip` 按这个分组分别编码再拼接，一次喂全 73 帧会得到错误的 19 个 latent 帧且不报错。这是 Fizgig 源码里写明的、实测过的机制（`fizgig/minimax/vae.py:212-240`）。

**一个已知损耗**：缓存期有 6 段 clip 因为「1376×768 需要比当时空闲的 23.6 GB 更多的显存才能编码」被降到 800×448 缓存，训练时就按缓存尺寸训。这会让首批训练的有效分辨率低于 0.25MP。想要全尺寸，需要在没有其它进程占显存时重跑 latent 缓存（`--skip_existing` 不能跳过，要删掉 cache 目录重下）。

## 3. 首跑训练（实测数字）

命令要点：`--family minimax --precision auto --blocks_to_swap -1 --network_dim 32 --network_alpha 32 --learning_rate 1e-4 --max_train_epochs 2 --training_adapter minimax_h3_training_adapter_v3.safetensors --family_option H3_TREAD=1`。

- **第一次失败（有记录价值）**：手写 `--blocks_to_swap 0`（想关掉换块测干净峰值），自动规划直接按「int8 常驻 21 GB + 适配器 1.8 GB + 激活」加载，23.52 GB 卡在第 0 步就 OOM（`Tried to allocate 440.00 MiB`，已用 22.10 GiB）。日志明确提示：Blocks Swap 显式设成 0 时规划器不参与，精度只按 checkpoint 自身选。
- **改成 `-1`（Auto）后成功**：规划器选 **nf4 + 40 块单向 H2D 流式换块**，理由串写明「int8 在这个余量下也不够」。int8 流式路径要求 ≥13.5 GB 空闲且系统内存能容纳 staged 块，本次规划器判定不满足，退回 4-bit。
- 结果：2 epochs × 9 步 = **18 步，11.85 s/step，峰值显存 11.7 GB**，avr_loss 从 0.2555 降到 epoch 均 0.1863。
- LoRA：rank 32 / alpha 32，**1.491 亿可训练参数**，output `sunset-v1.safetensors` 298 MB（未含冻结的 training adapter，符合设计）。
- de-distill 适配器确认生效：`[adapter] training adapter ON (208 Linears, strength 1) - frozen, off in previews, not saved into the LoRA`。这是 wash out 的默认缓解，不需要额外操作。

**速度校准**：调研文档 12 号推测「73–124 帧 × 0.25MP 约 10–40 s/step」，实测 **11.85 s/step**，落在推断区间低端。按外推，124 帧约 15–19 s/step，500 步约 2–3 小时。这条把之前的外推从「估计」变成「实测基准」。为 AGENTS.md 的开工检查单第 1 条提供了数字。

## 4. 视频产物（不是静帧冒充）

- 22 帧 clip 预览，768×1376，int8 + 11 块换块，渲染 149.8 s。
- Fizgig 的 clip 预览只在带音频时才写 mp4；无音频只写每 2 帧的 `.clip/fNNN.jpg` 序列和中帧 PNG。所以 mp4 由我们自己把同样的帧按 24 fps 打包（每张保存帧占 2 个输出帧），结果 **24 fps / 24 帧 / 768×1376 / 620 KB**，`out/preview/h3-sunset/sunset-v1-clip_24fps.mp4`。
- 静帧预览 2 张（epoch 1、2）+ clip 中帧 PNG + LoRA 本体，全部已同步到 `out/preview/h3-sunset/` 与 `out/h3-sunset/`。

## 5. 结论

1. **消费卡 24GB 训 H3 视频 LoRA 现在是实测事实，不是调研推测。** 峰值 11.7 GB、11.85 s/step，全部用 Fizgig 第一方实现跑通， checkpoint 是真训出来的（loss 从 0.26 降到 0.19，有梯度）。
2. **数据契约是流水线问题，不是模型问题。** 第一次失败在 fps（脚本写错），第二次潜在失败在 latent 分组（源码已处理）。任何来源的素材都必须过同一条 24fps / 17n+5 校验。
3. **显存规划的「Auto」比手写更可靠。** 手写 swap=0 直接 OOM；Auto 自己选了 4-bit + 40 块流式并给出了可读理由。SuperTuner 的规划器应该复刻这个「理由串」而不是只给数字。
4. **离最终目标差什么**：本次只有 9 段、18 步，是链路验证不是效果交付。下一步按阶段 2 做单变量矩阵（适配器 ON/OFF、73 vs 124 帧、数据量 3/9/30 段），每格 200 步，再用 VBench 打分。
5. **SuperTuner 的立论没有被推翻**：差异仍在「跑前可校验（数据契约、显存预算）+ 跑后校准（memory_report）+ 许可门禁」。本次实测给跑前校验补上了最重要的一条：**clips 的 fps / 帧数 / 宽高契约必须先过，否则训练器在第一步就拒绝**——这正是控制平面该自动化的东西。

## 6. 复现命令

```bash
# 1) 重采样（product 无系统 ffprobe，用 venv 内工具）
python pexels-resample2.py            # cv2 验证 24fps/73 帧
# 2) 缓存
python -m fizgig.families.cache --family minimax --stage text \
  --dataset_config /mnt/vdb/fizgig/datasets/sunset/dataset.toml --model <TE nvfp4>
python -m fizgig.families.cache --family minimax --stage latents \
  --dataset_config /mnt/vdb/fizgig/datasets/sunset/dataset.toml --model <Video VAE int8>
# 3) 训练
python -m fizgig.families.train --family minimax --dit <int8 pruned DiT> --vae ... --text_encoder ... \
  --dataset_config ... --output_dir ... --output_name sunset-v1 --precision auto \
  --blocks_to_swap -1 --network_dim 32 --network_alpha 32 --learning_rate 1e-4 \
  --max_train_epochs 2 --training_adapter <training_adapter_v3> --family_option H3_TREAD=1
```

产物：`out/h3-sunset/sunset-v1.safetensors`、`out/preview/h3-sunset/`（静帧 2 张 + clip 12 帧 + `sunset-v1-clip_24fps.mp4`）。