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

