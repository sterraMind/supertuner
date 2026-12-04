# 阶段 3 速度对照（stage3-speed-compare）

**状态**：musubi 124 帧 200 步对照格已于 2026-12-04 11:53 开跑，结果待回填。
**方案**：docs/research/18 方案 B（musubi-tuner 严格同条件对照）。
**最近更新**：2026-12-04 12:05。

## 开跑记录（2026-12-04）

GPU 在 11:48 空闲（498 MiB / 24564 MiB，利用率 0%），ninfer 推理服务已释放。磁盘 /mnt/vdb 余 14G，低于原定 20G 门槛，但本次缓存与输出合计约 1G（复用已存在的 sunset_30_f124 latent 缓存与 uncond_f124），因此放行并持续观察。

| 项 | 值 |
|---|---|
| 训练机 | ssh product，RTX 4090 24GB，Ubuntu |
| 数据集 | /mnt/vdb/fizgig/datasets/sunset_30_f124（30 段 × 124 帧 × 24fps × 1376×768） |
| 缓存 | /mnt/vdb/musubi_cache/sunset_30_f124（2026-12-01 生成） |
| 训练脚本 | /mnt/vdb/musubi_train_f124.sh |
| 日志 | /mnt/vdb/musubi_train_f124.log |
| 步数 | 200 |
| 量化与换块 | ConvRot INT8 基座 + blocks_to_swap 48 + block_swap_h2d_only |
| 优化器 | adamw8bit，lr 1e-4 |
| 去蒸馏方式 | guidance loss scale 4.0，sigma_min 0.15 |
| 显存分配策略 | PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True |

73 帧格未跑：musubi 拒绝 73 帧（3.042 秒，落在 H3 已发布 5–15 秒时长范围之外，报 `ValueError: MiniMax-H3 target duration 3.042s is outside the released 5-15s range; pass --allow_experimental_duration to proceed`）。124 帧为 5.17 秒，符合范围，故对照格改到 124 帧，与 M4–M6 同格。

## 对照表

| 格 | 帧 | 数据段 | 步数 | SuperTuner（Fizgig） | musubi-tuner |
|---|---|---|---|---|---|
| S2 | 124 | 30（sunset_30_f124） | 200 | M6：23.29 秒每步，峰值 16.3GB，末次 avr_loss 0.2215 | 运行中（2026-12-04 11:53 起） |

## 不可完全对齐项

- 去蒸馏：Fizgig 内置 v3 训练适配器强制 ON（kind=fixed，CLI 无开关）；musubi 用 guidance loss（scale 4.0 / sigma_min 0.15）。两者语义不等价，guidance loss 会额外增加每步计算量。
- 量化：Fizgig 由自动规划选 nf4 + 换出 40 块；musubi 用 ConvRot INT8 + CPU 块交换 48 块 + h2d_only。
- 分辨率：Fizgig 在 4090 上编码 1376×768 时显存不足，自动降为 800×448 缓存；musubi 用原生 1376×768。因此单步耗时数字只作同卡同权重族下的训练器对照，不能直接判定谁更快。
- 权重加载：musubi 载入 ConvRot INT8 基座需要约 12 分钟 CPU 反量化，该时间不计入单步耗时，单独记录为预热时间。

## 待回填

- 单步耗时（取第 6–30 步中位数）、预热时间、峰值显存（nvidia-smi 5 秒采样与 torch.cuda.max_memory_allocated 互证）。
- 开跑与结束时间戳。

## 开跑前置（已满足或已处理）

1. GPU 空闲 ≥22GB：2026-12-04 11:48 满足（498 MiB 占用）。
2. /mnt/vdb 余量 ≥20GB：未满足（14GB），按实际需求放行，见上。
3. 124 帧缓存已就位，无需重跑。
4. 监控脚本 /mnt/vdb/musubi_speed_runner.sh 每 5 秒采样显存，训练结束自动把单步耗时与峰值写入 /mnt/vdb/musubi_speed_result.txt。


## 第一次尝试失败：124 帧 1376×768 第 0 步显存不足（2026-12-04 12:00）

musubi 载入 ConvRot INT8 基座耗时 11 分 24 秒（932 个权重键，CPU 反量化），随后在**第 0 步**报显存不足：

```
File "/mnt/vdb/musubi-tuner/src/musubi_tuner/networks/lora.py", line 193, in forward
    return self._match_org_dtype(org_forwarded + lx * self.multiplier * scale, org_forwarded)
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.07 GiB.
GPU 0 has a total capacity of 23.52 GiB of which 1.98 GiB is free.
Including non-PyTorch memory, this process has 21.04 GiB memory in use.
```

定位到三条同时成立的原因：

1. **分辨率**：1376×768、124 帧经 patch(1,2,2) 切分后得到 22,704 个 token，MLP 的 fc1 输出（gate 与 values 各 14336 维）单层就要 2.07 GiB。
2. **LoRA 与基座精度不同**：musubi 的 H3 训练器把 LoRA 权重放在 fp32、基座放在 bf16，前向里 `org_forwarded + lx * ...` 相加时按 fp32 提升（lora.py:145-154 的 `_match_org_dtype` 注释明确写着「fp32 LoRA on a bf16 base」）。这一提升让激活显存翻倍，而这是设计行为，不是配置错误。
3. **musubi 不会自动降分辨率**：Fizgig 在 4090 上编码 1376×768 时显存不够，会自动把缓存降到 800×448；musubi 直接报错退出。

换块数已经到 48（50 层的上限，至少要留 2 层常驻），没有继续增加的空间；帧数降到 73 会被 H3 已发布时长范围拒绝（3.04 秒 < 5 秒）。

## 处理：把 musubi 也降到 800×448（2026-12-04 12:20）

Fizgig 的 M4–M6 三格实际训练分辨率就是 800×448（缓存期显存不足自动降档），所以把 musubi 也降到同一分辨率既能解决显存不足，也让两边的像素量真正对齐。

- 新建 /mnt/vdb/h3_sunset_800x448.toml（resolution = [800, 448]，其余与 1376×768 版一致）。
- 新建缓存目录 /mnt/vdb/musubi_cache/sunset_30_f124_800x448，30 个文本缓存文件 `*_mmh3_te.safetensors` 与分辨率无关，直接复用，只重跑 latent 缓存。
- 预估 token 数从 22,704 降到 7,700（约 1/2.95），fc1 单层激活从 2.07 GiB 降到约 0.7 GiB。


## 第二次尝试：800×448 重跑（2026-12-04 12:26 起）

缓存重建完成：29 个 latent（源目录 30 段，musubi 枚举时跳过 1 段）耗时 6 分 42 秒、约 13.3 秒每段，CACHE_RC=0。文本缓存 30 个文件直接复用（与分辨率无关）。

训练命令与第一次相同，只换了数据集配置指向 800×448 缓存，并加 `--video_only`（缓存里没有真实音轨，音频损失恒为 0，musubi 建议显式声明以免混淆）。

已知条件差异（最终写结论时必须列出）：
- 数据段数：musubi 枚举到 29 段，Fizgig M6 是 30 段。
- 去蒸馏：musubi 用 guidance loss（每步多一次前向），Fizgig 用内置训练适配器。
- 量化：musubi 用 ConvRot INT8 基座 + 48 块换出，Fizgig 用 nf4 + 40 块。
- 分辨率：本次已对齐到 800×448。


## 800×448 训练已进入步进（2026-12-04 12:36 观测，未完成）

- 权重加载完成，LoRA 网络建立（rank 32 / alpha 32），无显存不足。
- 显存占用稳定在 19,243 MiB（峰值同值），GPU 利用率 75–100%。
- 单步耗时：第 1 步 51.88 秒（含预热），第 4 步 42.99 秒，第 5 步 40.69 秒，第 6 步 40.25 秒，已趋于稳定，约 40 秒每步。
- 200 步预计约 2 小时 13 分（进度条剩余时间估计 2:10:08）。

与 Fizgig 同分辨率同帧数对比（Fizgig M6：124 帧、30 段、210 步、800×448、23.29 秒每步、峰值 16.3 GB）：

| 项 | SuperTuner（Fizgig 后端） | musubi-tuner |
|---|---|---|
| 单步耗时 | 23.29 秒 | 约 40.3 秒 |
| 峰值显存 | 16.3 GB | 19.2 GB |
| 比值 | 1.00 | 1.73 倍慢、1.18 倍显存 |

差距的主要来源是去蒸馏方式不同：musubi 用 guidance loss，每个训练步要多做一次前向计算；Fizgig 用内置的 v3 训练适配器，不增加前向次数。量化路径也不同（musubi 是 ConvRot INT8 基座 + 48 块换出，Fizgig 是 nf4 + 40 块换出），这部分对速度与显存都有影响，本次无法单独分离。

上述数字在训练结束后需用第 6–30 步的中位数复核，并以 /mnt/vdb/musubi_speed_result2.txt 的自动汇总为准。


### 用第 6–30 步中位数复核（训练进行中，step 24/200 时取样，n=19）

musubi 单步耗时中位数 38.34 秒每步（均值 38.58，最小 37.13，最大 40.25，第 1 步 51.88 已排除）。
Fizgig M6 单步耗时 23.29 秒每步，比值 = 38.34 / 23.29 = 1.65。
之前临时写的约 40.3 秒与 1.73 倍是取第 6 步的瞬时值，以本次中位数为准。
训练结束后再用脚本从完整日志重算一次，并以 /mnt/vdb/musubi_speed_result2.txt 的自动汇总为最终数字。
