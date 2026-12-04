# 阶段 3 速度对照（stage3-speed-compare）

**状态**：等待 GPU 空闲窗口开跑。本文件为占位骨架，数据栏留空待回填。
**方案**：docs/research/18 方案 B（musubi-tuner 严格同条件对照）。
**最近更新**：2026-12-04（快照未开跑，见 docs/experiments/stage3-snapshot-2026-12-04.md）。

## 对照格计划

| 格 | 帧 | 数据段 | 步数 | SuperTuner（Fizgig）锚点 | musubi-tuner 实测 |
|---|---|---|---|---|---|
| S1 | 73 | 9（sunset_9） | 200 | M2：12.21 s/step，峰值 11.7GB | 待开跑 |
| S2（可选） | 124 | 30（sunset_30_f124） | 200 | M6：23.12 s/step，峰值 16.3GB | 待开跑（12-01 两次均第 0 步 OOM，需先查显存余量） |

## 不可完全对齐项（须写进对照表注脚）

- de-distill：Fizgig 内置 v3 适配器强制 ON（kind=fixed，CLI 无开关）；musubi 改用 guidance loss（scale 4.0 / sigma_min 0.15，用户批准），步时约 1.5 倍，语义不等价。
- 量化：Fizgig nf4+swap40 自动规划；musubi ConvRot INT8 + CPU 块交换（blocks_to_swap 48 + h2d_only）。
- 显存路径不同，单步耗时数字不可直接比胜负，只作同卡同数据同模型权重族下的训练器对照。

## 待回填

- 73 帧格：s/step（第 6-30 步中位数）、预热时间、峰值显存。
- 124 帧格：同上。
- 开跑时间戳、musubi 版本、torch 版本、PYTORCH_CUDA_ALLOC_CONF 配置。

## 开跑前置（清单）

1. nvidia-smi 空闲大于等于 22GB 且无训练进程（infere 占用需自然释放，AGENTS.md 禁止杀）。
2. df -h /mnt/vdb 余量大于等于 20GB（2026-12-04 快照为 14GB，需先清盘或等新权重写入前释放）。
3. 73 帧 toml（/mnt/vdb/h3_sunset_f73.toml）与缓存（musubi_cache/sunset_9_f73/ 加 uncond_f73.safetensors）尚未建，需先跑缓存脚本。
4. 训练命令沿用 /mnt/vdb/musubi_train.sh（含 OOM 修复与 guidance loss），改 dataset_config 与 uncond_cache 路径。
5. 记录 nvidia-smi 5 秒采样峰值与 torch.cuda.max_memory_allocated 双互证。
