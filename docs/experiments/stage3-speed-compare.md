# 阶段 3 速度对照（stage3-speed-compare）

**状态**：musubi 124 帧 200 步对照格已于 2026-12-04 14:24 结束，完整结果已回填。
**方案**：docs/research/18 方案 B（musubi-tuner 严格同条件对照）。
**最近更新**：2026-12-04 14:25。

## 最终结论（2026-12-04 14:25，完整日志实测）

musubi-tuner 与 Fizgig 均在同一台 product RTX 4090 24GB、同为 124 帧、800×448、约 200 步、 ConvRot INT8 或 nf4 量化加块交换的条件下训练。最终数据集 musubi 为 29 段，Fizgig M6 为 30 段。
训练脚本记录的起点是 2026-12-04 12:24:39+08:00，结束点是 14:24:42+08:00。musubi 基座权重加载耗时约 12 分钟，不计入训练单步耗时。

| 项 | SuperTuner（Fizgig，M6） | musubi-tuner |
|---|---|---|
| 训练步数 | 210 | 200 |
| 第 6–30 步单步耗时中位数 | 23.29 秒 | 39.56 秒（n=8） |
| 全程稳定段单步耗时中位数 | 23.29 秒 | 33.96 秒（第 31–200 步，n=85） |
| 峰值显存（nvidia-smi 采样） | 16.3 GB | 19,733 MiB（19.27 GB） |
| 末次 avr_loss | 0.2215 | 2.46（日志显示口径不同，不用于横向比较） |
| 训练产物 | /mnt/vdb/fizgig/outputs/M6-sunset.safetensors | /mnt/vdb/musubi_output/h3-sunset-speed-800x448.safetensors |

按第 6–30 步中位数计算，musubi 比 Fizgig 慢 39.56/23.29 = 1.70 倍。按第 31–200 步稳定段中位数计算，musubi 比 Fizgig 慢 33.96/23.29 = 1.46 倍。前段耗时偏高的原因是训练初期的缓存读取与速率波动，后段更接近稳定训练状态。
第 6–30 步中位数比训练中途取样时的 38.34 秒高，原因是完整日志里每个进度步在同一秒率出现两条重复记录，去重后这一窗口只有 8 个独立样本。取全部唯一进度记录的稳定段中位数更稳。

## 不可完全对齐项

- 去蒸馏方式：Fizgig 用内置 v3 训练适配器（默认开启，不增加每步前向次数）；musubi 用 guidance loss（scale 4.0 / sigma_min 0.15），每步多做一次前向计算。
- 量化与换块：Fizgig 由自动规划选 nf4 + 换出 40 块；musubi 用 ConvRot INT8 基座 + 换出 48 块 + h2d_only。
- 数据段数：Fizgig M6 是 30 段，musubi 枚举到 29 段。
- avr_loss 数值来自两套训练器的不同日志口径，只记录不用于质量比较。
- 采样与质量对照尚未完成：下一步用冻结 prompt 集对两个 LoRA 产物渲染视频，再跑 video_quality_proxy.py，同分辨率同帧数比较。

## 复现命令与证据文件

- 监控脚本：/mnt/vdb/musubi_speed_runner2.sh
- 汇总结果：/mnt/vdb/musubi_speed_result2.txt
- 训练日志：/mnt/vdb/musubi_train_800.log
- 数据集配置：/mnt/vdb/h3_sunset_800x448.toml
- 本地统计脚本：.drafts/dev4090/musubi_step_stats.py
- 本地日志副本：.drafts/dev4090/musubi_train_800.log

统计口径：从完整日志中提取 `N/200 ... X.XXs/it` 的进度记录，按训练步号去重，分别取第 6–30 步、第 31–200 步和全程的中位数与均值。
