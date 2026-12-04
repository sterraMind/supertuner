# 阶段 2 质量对照：musubi-tuner 与 Fizgig M4–M6

**状态**：2026-12-04 完成冻结 prompt 渲染与 CPU-only 质量代理计算。
**机器**：ssh product，RTX 4090 24GB，Ubuntu，`/mnt/vdb`。
**用途**：比较 musubi-tuner 渲染产物与 Fizgig M4–M6 已有渲染产物的画面统计指标。本实验只衡量相对差异，不能替代 CLIPScore 或人工盲评。
**第一方依据**：musubi-tuner 官方 [MiniMax-H3 用户文档](https://github.com/kohya-ss/musubi-tuner/blob/main/docs/minimax_h3.md) 列出的视频 VAE 为 `vae/minimax_h3_video_vae_fp16.safetensors`，不是 ConvRot INT8 视频 VAE。

## 最终结论

13 条冻结 prompt 已全部生成 mp4，逐条为 24 fps、22 帧、768×1376，文件都非空。musubi-tuner 可以完成这批视频渲染，渲染流程可以交付。

质量代理结果显示，musubi 格在 flicker 和 motion 上明显低于 M4–M6，sharpness 也明显低于三格 Fizgig 产物。低 flicker 不能直接解释成时间稳定性更好，因为 motion 同时很低；低 sharpness 说明画面更软。saturation 介于 M4 与 M5/M6 之间。现阶段数据支持的说法是：musubi 产物可出片，但画面统计特征与 M4–M6 有明显差别，尚不能证明质量达到 Fizgig 同水平。

两项差异限制了严格比较。第一，Fizgig M4–M6 的 mp4 实测为 12 帧，musubi 产物为 22 帧，flicker 和 motion 都在相邻帧上求平均，帧数不同会影响绝对值。第二，musubi 运行中 turbo LoRA 因键名无法匹配而未能附加，最终只用训练 LoRA 加 6 步采样；Fizgig M4–M6 使用训练 LoRA 加 turbo LoRA 0.75 加 6 步采样。两条采样路径不完全相同。

## 渲染配置

- 冻结 prompt 集：`docs/development/eval/prompts/video_eval_h3_v1.json`，13 条，seed 42。
- prompt 行参数：`--w 768 --h 1376 --f 22 --d 42 --s 6 --o eval_<id>.mp4`。musubi 的 `--video_size` 按 `HEIGHT WIDTH` 顺序，因此命令里写 `--video_size 1376 768`。
- DiT：`/mnt/vdb/fizgig/repo/user_data/models/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors`。
- 视频 VAE：`/mnt/vdb/fizgig/eval/musubi-quality/weights/minimax_h3_video_vae_fp16.safetensors`，从 hf-mirror 下载，5,207,808,496 字节。
- 音频 VAE：`/mnt/vdb/fizgig/repo/user_data/models/vae/minimax_h3_audio_vae_fp32.safetensors`。
- 文本编码器：`/mnt/vdb/fizgig/repo/user_data/models/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors`。
- LoRA：最终只用 `/mnt/vdb/musubi_output/h3-sunset-speed-800x448.safetensors`，multiplier 1.0。
- 采样：`--task t2va --video_length 22 --infer_steps 6 --seed 42 --blocks_to_swap 48 --text_encoder_blocks_to_swap 50 --allow_experimental_duration`。
- 输出目录：`/mnt/vdb/fizgig/eval/musubi-quality/clips/MUSUBI/`。

### 两次失败记录

1. 同时附加训练 LoRA 与 `/mnt/vdb/fizgig/repo/user_data/models/minimax_h3_turbo_v4_step600.safetensors` 时，musubi 报 `LoRA ... contains no modules that match the model`。训练 LoRA 有 600 个 `lora_unet_blocks_0_attn_out_proj.*` 键，turbo LoRA 有 518 个 `blocks.0.adaln_proj.linear.lora_A.weight` 键。musubi 的运行时附加逻辑接受这两种命名格式，但当前模型结构没有匹配 turbo LoRA 的模块，因此按任务约定改用训练 LoRA 加 6 步，并把采样差异写入结论。日志：`out/h3-matrix/quality_musubi/logs/render_SMOKE_dual_lora_failed.log`。
2. 使用 Fizgig 的 `minimax_h3_video_vae_int8_convrot.safetensors` 时，musubi 采样阶段完成，解码阶段报 `Error(s) in loading state_dict for MiniMaxH3VideoVAE`，原因包括 `.weight_scale` 与 `.comfy_quant` 等意外键。musubi 的 VAE 加载使用 `strict=True`，官方用户文档只列出 FP16 视频 VAE。下载官方 FP16 VAE 后解码成功。日志：`out/h3-matrix/quality_musubi/logs/render_SMOKE_int8_vae_failed.log`。

## 13 条 mp4 验收

验收脚本读取每条 mp4 的实际解码元数据。13 条全部通过，期望数 13，找到数 13，`all_pass=true`。逐条结果见 `out/h3-matrix/quality_musubi/reports/musubi_manifest.json`。

| 文件 | fps | 帧数 | 分辨率 |
|---|---:|---:|---|
| eval_in_domain_sunset_01.mp4 | 24 | 22 | 768×1376 |
| eval_in_domain_sunset_02.mp4 | 24 | 22 | 768×1376 |
| eval_subject_identity_01.mp4 | 24 | 22 | 768×1376 |
| eval_subject_identity_02.mp4 | 24 | 22 | 768×1376 |
| eval_background_scene_01.mp4 | 24 | 22 | 768×1376 |
| eval_background_scene_02.mp4 | 24 | 22 | 768×1376 |
| eval_motion_camera_01.mp4 | 24 | 22 | 768×1376 |
| eval_motion_camera_02.mp4 | 24 | 22 | 768×1376 |
| eval_action_dynamic_01.mp4 | 24 | 22 | 768×1376 |
| eval_action_dynamic_02.mp4 | 24 | 22 | 768×1376 |
| eval_style_aesthetic_01.mp4 | 24 | 22 | 768×1376 |
| eval_style_aesthetic_02.mp4 | 24 | 22 | 768×1376 |
| eval_product_static_04.mp4 | 24 | 22 | 768×1376 |

## 质量代理结果

脚本为 `docs/development/eval/video_quality_proxy.py`，`--sample 8`，产物为 `out/h3-matrix/quality_musubi/reports/quality_proxy_m4_m6_musubi.json`。表中数值为每格 13 条 mp4 的逐条 median。

| 格 | 实际帧数 | flicker | sharpness | saturation | motion |
|---|---:|---:|---:|---:|---:|
| M4 | 12 | 0.1163 | 97.7 | 105.7 | 6.65 |
| M5 | 12 | 0.1195 | 196.1 | 122.8 | 8.33 |
| M6 | 12 | 0.0983 | 64.6 | 128.7 | 8.53 |
| MUSUBI | 22 | 0.0163 | 22.7 | 112.7 | 1.53 |

相对 M4、M5、M6，musubi 的 flicker 分别为 0.14、0.14、0.17 倍，sharpness 分别为 0.23、0.12、0.35 倍，saturation 分别为 1.07、0.92、0.88 倍，motion 分别为 0.23、0.18、0.18 倍。由于帧数和采样路径不同，这些倍数只用于描述方向，不能当作同等条件下的质量增益。

## 复现命令

```bash
ssh product "mkdir -p /mnt/vdb/fizgig/eval/musubi-quality/{clips,logs,reports,weights}"

# 下载 musubi 支持的 FP16 视频 VAE
ssh product "curl -L --fail --retry 2 -o /mnt/vdb/fizgig/eval/musubi-quality/weights/minimax_h3_video_vae_fp16.safetensors https://hf-mirror.com/Comfy-Org/MiniMax-H3/resolve/main/vae/minimax_h3_video_vae_fp16.safetensors"

# 全量渲染
ssh product "cd /mnt/vdb/fizgig/eval/musubi-quality && bash render_musubi_quality.sh"

# 元数据验收
ssh product "/mnt/vdb/musubi_env/bin/python /mnt/vdb/fizgig/eval/musubi-quality/verify_outputs.py /mnt/vdb/fizgig/eval/musubi-quality/clips/MUSUBI /mnt/vdb/fizgig/eval/musubi-quality/prompts_h3_musubi.txt /mnt/vdb/fizgig/eval/musubi-quality/reports/musubi_manifest.json"

# 质量代理
ssh product "bash /mnt/vdb/fizgig/eval/musubi-quality/run_quality_proxy.sh"
```

## 证据文件

- 13 条 mp4 元数据清单：`out/h3-matrix/quality_musubi/reports/musubi_manifest.json`
- 四格质量代理报告：`out/h3-matrix/quality_musubi/reports/quality_proxy_m4_m6_musubi.json`
- M4–M6 单独报告：`out/h3-matrix/quality_musubi/reports/quality_proxy_m4_m6_baseline.json`
- 全量渲染日志：`out/h3-matrix/quality_musubi/logs/render_MUSUBI.log`
- 质量代理日志：`out/h3-matrix/quality_musubi/logs/quality_proxy.log`
- 本机 mp4 目录：`out/h3-matrix/quality_musubi/clips/MUSUBI/`
- 远端目录：`/mnt/vdb/fizgig/eval/musubi-quality/`
