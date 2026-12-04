# 阶段 3 快照 — GPU 被占，未开跑（2026-12-04）

**执行**：speed-bench-runner 子代理，2026-12-04 11:00-11:15
**任务**：docs/research/18 方案 B（musubi-tuner 同条件速度对照）的 73 帧 200 步一格。
**结论**：两项开跑前提均不满足，本轮只落快照报告，未启动任何训练。

## 快照结果（ssh product，2026-12-04 11:03）

| 项 | 实测 | 门槛 | 判定 |
|---|---|---|---|
| GPU 显存占用 | 22598/24564 MiB（空闲 1.87GB） | 空闲 >= 22GB | **不满足** |
| GPU 利用率 | 100%（间隔 6 秒两次采样均 100%） | — | 被占 |
| 占用进程 | PID 1916528 `/opt/ninfer/multi/ninfer-serve`（qwen3.8-27b，--model-suspend，占 22568 MiB，etime 仅 59 秒，是滚动重启的新实例） | 无其他训练进程 | **不满足** |
| /mnt/vdb 余量 | 14G（173G/196G，93%） | >= 20GB | **不满足** |
| / 余量 | 17G | — | 参考 |
| 内存 | 94Gi 总量，77Gi 可用 | — | 充足 |

## 为什么不开跑

1. **显存**：infere 服务占 22.5GB，只剩 1.87GB 空闲；musubi 训练（INT8 基座 21GB 级 + LoRA + 优化器）需要 16-20GB，必 OOM。AGENTS.md 明确 ninfer 是"等它自然释放"的指示对象，禁止杀掉。
2. **磁盘**：/mnt/vdb 余 14GB < 20GB 门槛；musubi_output 与日志写入会吃掉一部分余量，虽然 musubi 训练本身权重与缓存已就位（无需新下载 50GB 权重），仍低于任务书约定门槛。
3. **infere 实例刚启动 59 秒**：这是该服务周期性重启的新进程（model-suspend 模式），不是稳定长驻；快照只能记"当前被占"，不能据此推断何时释放。

## 环境状态（可复用，不重复安装）

| 资产 | 位置 | 状态 |
|---|---|---|
| musubi-tuner 0.3.6 + Python 3.12 + torch 2.6.0+cu124 | product:/mnt/vdb/musubi_env/、/mnt/vdb/musubi-tuner/ | 就绪（2026-12-01 安装，AGENTS.md 已登记） |
| H3 pruned INT8 ConvRot 基座（41.5GB） | product:/mnt/vdb/fizgig/repo/user_data/models/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors | 已就位，复用 Fizgig 权重 |
| latent + uncond 缓存（124 帧，452M） | product:/mnt/vdb/musubi_cache/sunset_30_f124/、uncond_f124.safetensors | 已生成（MUSUBI_CACHE_DONE） |
| 训练脚本 | product:/mnt/vdb/musubi_train.sh | 含 OOM 修复：PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True + blocks_to_swap 48 + block_swap_h2d_only + guidance loss（scale 4.0 / sigma_min 0.15，用户批准的方案） |

## 2026-12-01 试跑记录（历史，本次未产生新数据）

- 12-01 首跑（musubi_train.sh.bak-oom）：第 0 步 OOM，进程持 21.65GiB/23.52GiB，缺 2.07GiB，失败。
- 12-01 二跑（现脚本）：第 0 步 OOM 复现（1:04 后失败），缺 2.07GiB；当时显存被 infere 占 22.5GB 的同款条件，**该 OOM 很可能部分归因于 infere 同时占 22.5GB 而非纯 musubi 自身**（23.52GB 总量 − infere 22.568GB = 只剩 ~1GB 可用空间给 musubi，必死）。
- 因此 12-01 没有产生任何 s/step 数据，对照表仍是空。

## 待开跑时要做的事（下次快照满足后）

1. **数据口径对齐**：musubi 现有 toml 是 124 帧（sunset_30_f124），对照 SuperTuner 侧需要 73 帧（M1-M3，12.2 s/step 锚点）。需要新建 73 帧 toml：
   - 复制 /mnt/vdb/h3_sunset.toml → /mnt/vdb/h3_sunset_f73.toml，video_directory 改 /mnt/vdb/fizgig/datasets/sunset_9（9 段×73 帧，对应 M2），target_frames 改 [73]，cache_directory 改 /mnt/vdb/musubi_cache/sunset_9_f73，frame_extraction 保持 head。
   - 跑 latent 缓存 + 文本编码器缓存（复用 musubi_cache.sh 模式，VAE 用 minimax_h3_video_vae_int8_convrot.safetensors，uncond 存 uncond_f73.safetensors）。
   - 训练脚本把 --h3_guidance_loss_uncond_cache 指到 uncond_f73。
   - 200 步（与 M2 的 207 步接近，取 200 即可，s/step 取第 6-30 步中位数）。
2. **显存**：GPU 全空闲时 infere 占 0，musubi 自身 124 帧实测 21.49GiB；73 帧 latent 序列长度 22（对 42），单步激活约为 124 帧的 0.53 倍，估算 73 帧档峰值 15-17GB，24GB 卡全空闲时可行。
3. **记录**：s/step（第 6-30 步中位数）、预热时间（缓存完成后到第 1 步完成）、峰值显存（nvidia-smi 5 秒采样峰值 + torch.cuda.max_memory_allocated）。
4. **对照表**：与 M1-M3（12.21-12.29 s/step，11.7-11.8GB）和 M4-M6（23.12-23.29 s/step，16.3GB）同口径写入 docs/experiments/stage3-speed-compare.md。

## 诚实结论

- 本轮**未产生** musubi 侧任何 s/step 数据。
- 对照表（docs/experiments/stage3-speed-compare.md）**未落**，留待 GPU 空闲 + 磁盘 >= 20GB 时再开跑。
- 项目文档与对外表述维持 docs/research/18 的口径："H3 视频 LoRA 在单张 4090 上可训，速度处于公开社区数字的同一量级"，不能声称速度超过市面训练器。
