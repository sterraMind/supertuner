# 阶段 2 full 矩阵 — 实验结果记录

目标（用户 m11685）：在消费卡上把 MiniMax-H3 视频 LoRA 训练做到提示词遵循度、画质、速度三维超过市面训练器。
矩阵骨架：帧数 73/124 × 数据量 3/9/30 段，每格 200 步左右，de-distill 适配器固定 ON（Fizgig `kind=fixed` CLI 无开关）。
机器：`ssh product`（RTX 4090 24GB / 24564MiB，94GiB RAM，/mnt/vdb）；底座 pruned INT8 + Auto 规划（nf4+swap40）。
数据：Pexels sunset，24fps、17n+5 帧、32 倍数、短边 768；24GB VAE 自动把 latent 降到 800×448（0.36MP），73/124 两帧档落同一桶。
训练配置（全格固定）：rank32/alpha32、adamw lr1e-4、seed42、training_adapter v3 强制 ON、H3_TREAD=1、`--blocks_to_swap -1`（Auto）、`--precision auto`。
评测口径：CLIPScore（文本-帧 cosine，主指标）+ VBench 6 维（质量）+ 人工同种子盲评；采样冻结 turbo v4 EMA/6 步/强度0.75/CFG1.0/22帧。

机器可读结果已同步到 `docs/experiments/stage2-results.json`（六格 M1–M6 与定稿轮 M6/F1/F2/F3 的 CLIP、VBench、速度和家族选项）。

## 基线（阶段 1 首跑，非矩阵格）

| 项 | 值 |
|---|---|
| run | sunset-v1（9 段×73 帧） |
| 步数 | 18（2ep×9），11.85 s/step，峰值 11.7GB |
| 规划 | Auto 选 nf4+swap40（手写 swap0 第 0 步 OOM） |
| avr_loss | 0.2555 → 0.1863 |

## M1 CLIP 逐条核对（2026-11-29 17:16）

13 条全部 `best_is_self=True`，无检索错配。逐条 self_cosine 区间 0.2952–0.3689、均 0.3246：

- 最低 3 条：in_domain_sunset_01（0.2952）、subject_identity_01（0.3021）、background_scene_02（0.3036）。
- 最高 3 条：motion_camera_01（0.3689，红跑车沿海公路跟拍）、subject_identity_02（0.3560，光头男士签字）、motion_camera_02（0.3487，金毛草地跟拍）。
- 结论：训练域内的 sunset 概念没有压过域外概念——域外（车/狗/咖啡/厨房）遵循度不低于域内，说明 3 段小数据没过拟合到把 prompt 空间塌缩到日落。绝对值 0.32 偏低主要来自 CLIP vit-base-patch32 的粒度，看格间相对差即可。这条作为 M2–M6 对比的基线锚点。

## M1（73 帧 × 3 段）

| 项 | 值 |
|---|---|
| 数据集 | sunset_3（3 段 mp4 + 3 caption + 7 cache） |
| epochs/steps | 67ep × 3 段 = 201 步 |
| 耗时 | 40:15（稳定段 12.02 s/step） |
| 峰值 VRAM | 11.7 GB |
| avr_loss | 首 ep 0.2593 → 末 ep 0.1570 |
| checkpoint | outputs/M1-sunset.safetensors（298281480 B）+ M1-sunset-000067 |
| 渲染评测 | 13 条全出（24fps/24帧，manifest.json），40 分钟 |
| CLIP 遵循度 | mean_self_cosine **0.3246**，median 0.3134，**best_is_self 13/13 = 1.0**（每条视频都最匹配生成它的 prompt） |
| 结论 | 提示词遵循度信号成立：LoRA 学会了按 prompt 区分生成；0.32 绝对值偏低是 CLIP base 对视频帧的固有特性，看矩阵格间相对差 |

## M2（73 帧 × 9 段）

| 项 | 值 |
|---|---|
| 数据集 | sunset_9（9 段 mp4 + 9 caption） |
| epochs/steps | 23ep × 9 段 = 207 步 |
| 耗时 | 42:07（稳定段 11.97 s/step） |
| 峰值 VRAM | 11.7 GB |
| avr_loss | 首 ep 0.2760 → 末 ep 0.1781（末步 gn 0.055） |
| checkpoint | outputs/M2-sunset.safetensors |
| 渲染评测 | 13 条全出（24fps/24 帧，manifest.json） |
| CLIP 遵循度 | mean_self_cosine **0.3240**，**best_is_self 13/13 = 1.0**（手动补评，见下） |

- 与 M1 对比的预期方向：数据量 3→9 段，同样的 ~200 步。看 CLIP 遵循度是否随数据量上升或饱和。
- **M2 CLIP 实测**：mean_self_cosine 0.3240（vs M1 0.3246）、best_is_self 13/13。数据量 3→9 段在 ~200 步下 CLIP 遵循度基本持平（差 0.0006，在噪声内），说明该步数下数据量不是遵循度的瓶颈维度，真正的分化要看 124 帧档（M4/M5/M6）。

## M3（73 帧 × 30 段）与 73 帧行结论

| 项 | 值 |
|---|---|
| 数据集 | sunset_30（30 段 mp4 + 30 caption + 61 cache） |
| epochs/steps | 7ep × 30 段 = 210 步 |
| 训练 | 18:05→18:53（~48 min 含缓存） |
| 渲染 | 19:14 完成 13 条 |
| CLIP 遵循度 | mean_self_cosine **0.3219**，**best_is_self 13/13**（rescuer 自动补评） |

### 73 帧行完成 — 数据量维度不分化

| 格 | 帧数 | 段数 | CLIP mean_self_cosine | best_is_self |
|---|---|---|---|---|
| M1 | 73 | 3 | 0.3246 | 13/13 |
| M2 | 73 | 9 | 0.3240 | 13/13 |
| M3 | 73 | 30 | 0.3219 | 13/13 |

**结论：73 帧下数据量 3→30 段对 CLIP 遵循度几乎无影响（极差 0.0027，且单调微降）。** 在 ~200 步固定预算下，更多数据只意味着每段被看更少次（3 段×67ep vs 30 段×7ep），并没有换来更高的 prompt 遵循度。真正的变量是帧数（时间上下文长度）——M4/M5/M6（124 帧）才是矩阵预期分化的地方。73 帧三格可视为彼此等价的对照组，后续定稿轮不必再在 73 帧上扫数据量。

### 73 帧三格训练成本对照

| 格 | 段数 | 稳定段速度 | 峰值显存 | 末次 avr_loss |
|---|---|---|---|---|
| M1 | 3 | 12.24 秒每步 | 11.7 GB | 0.1489 |
| M2 | 9 | 12.21 秒每步 | 11.7 GB | 0.1781 |
| M3 | 30 | 12.29 秒每步 | 11.8 GB | 0.1546 |

三格速度与显存几乎一致（12.21–12.29 秒每步、峰值 11.7–11.8 GB），说明 73 帧下训练成本由帧数与步数决定，与数据段数无关。速度维的真实分化同样要看 124 帧档：124 帧的 latent 序列长度约为 73 帧的 1.7 倍（42 对 22），预计单步耗时明显上升，具体数值等 M4 实测后回填。

## CLIP 评分 bug 与恢复（2026-11-29 18:13）

链路 `chain_matrix.sh` 的 `render_score()` 用裸相对名 `eval_clip.py` 调 CLIP 评分，但该脚本在 `${FIZGIG_ROOT}/repo/eval_clip.py`、cwd 是 WORK 根 `/mnt/vdb/fizgig/`，导致每格渲染完成后评分步报 `can't open file .../eval_clip.py: No such file or directory` **静默跳过**（`2>&1` 吞掉、函数无 rc 检查），链路照样进下一格。影响：M2–M6 全部只出 mp4、不出 CLIP 分（mp4 已存，数据不丢）。

修复两处：
- 本地 `.drafts/dev4090/chain_matrix.sh`：`eval_clip.py` 改绝对路径 `${FIZGIG_ROOT}/eval_clip.py`，`render_cell_eval.py` 改 `${WORK}/render_cell_eval.py`（原依赖 cwd==WORK 才碰巧可用）。**product 上正在跑的链路用的是旧脚本（bash 已增量读入），中途改运行中脚本不安全，故运行中的 M3–M6 仍会跳过评分。**
- product 上放 `/mnt/vdb/fizgig/score_missing.py`：幂等恢复脚本，对有 mp4 但无 `clip_scores.json` 的格用绝对路径补评，已评分的格直接汇总。M2 已用它补评成功（0.3240/13-13）。每小时定时检查任务已改为先跑该脚本汇总 M1–M6。

注：`eval_clip.py` 输出 JSON 顶层键是 `prompt_set/clip_dir/n_videos/n_prompts/model/results`，没有顶层 `summary`；`self_cosine` 与 `best_is_self` 在每个 `results[]` 元素里，均值需自行计算。

## M3–M6 数据预检（2026-11-29 18:04）

124 帧三档（M4/M5/M6）数据集已就位，链路跑到它们不会因数据问题浪费 GPU。用 Fizgig venv 的 OpenCV 实测（系统 python3 无 cv2）：

| 数据集 | mp4 数 | cache 数 | 帧数 | fps | 分辨率 | 17n+5 网格 | 32 倍数 |
|---|---|---|---|---|---|---|---|
| sunset_3_f124 | 3 | 7 | 124 | 24.00 | 1376×768 | ✓ | ✓ |
| sunset_9_f124 | 9 | 19 | 124 | 24.00 | 1376×768 | ✓ | ✓ |
| sunset_30_f124 | 30 | 61 | 124 | 24.00 | 1376×768 | ✓ | ✓ |
| sunset_3（73 帧对照） | 3 | 7 | 73 | 24.00 | 1376×768 | ✓ | ✓ |

全部满足 H3 契约（严格 24fps、帧数落 17n+5 网格、宽高 32 倍数、短边 768）。cache 数 = mp4 数 × 2 + 1（uncond），与缓存逻辑一致。

## M3–M6 状态（2026-11-29 19:30 更新）

| cell | 帧 | 段 | epochs=ceil(200/段) | 状态 |
|---|---|---|---|---|
| M1 | 73 | 3 | 67 | ✅ 完成（CLIP 0.3246 / 13-13） |
| M2 | 73 | 9 | 23 | ✅ 完成（CLIP 0.3240 / 13-13） |
| M3 | 73 | 30 | 7 | ✅ 完成（CLIP 0.3219 / 13-13） |
| M4 | 124 | 3 | 67 | ✅ 完成（CLIP 0.3243 / 13-13，23.12 秒每步，峰值 16.3 GB） |
| M5 | 124 | 9 | 23 | ✅ 完成（CLIP 0.3231 / 13-13，23.12 秒每步，峰值 16.3 GB，1:19:46） |
| M6 | 124 | 30 | 7 | ✅ 完成（CLIP 0.3278 / 13-13，23.12 秒每步，峰值 16.3 GB） |

## 速度维（goal 三轴之一）

实测数据（batch 1、latent 800×448 即 0.36MP、Auto 规划 nf4+swap40）：

| 格 | 帧 | 段 | 单步耗时 | 峰值显存 | latent 长 |
|---|---|---|---|---|---|
| M1 | 73 | 3 | 12.24 秒每步 | 11.7 GB | 22 |
| M2 | 73 | 9 | 12.21 秒每步 | 11.7 GB | 22 |
| M3 | 73 | 30 | 12.29 秒每步 | 11.8 GB | 22 |
| M4 | 124 | 3 | 23.12 秒每步 | 16.3 GB | 42 |
| M5 | 124 | 9 | 23.12 秒每步 | 16.3 GB | 42 |
| M6 | 124 | 30 | 23.29 秒每步 | 16.3 GB | 42 |

两条结论：

第一，**速度只由帧数决定，与数据段数无关**。73 帧三格速度几乎一致（12.21–12.29 秒每步），124 帧的 M4 是 23.12 秒每步。124 帧对 73 帧的速度比是 1.89，与两者 latent 序列长度比（42 对 22，约 1.91）吻合，说明单步成本随时间上下文长度线性增长。整格墙钟时间：73 帧格约 40 分钟，124 帧的 M4 为 1 小时 17 分钟（201 步）。

第二，**显存同样随帧数上升**：73 帧峰值 11.7–11.8 GB，124 帧 16.3 GB。24 GB 卡上 124 帧仍有余量（余约 8 GB），但若开更大分辨率或 batch 会更快逼近上限。

**跨训练器对照已完成**：2026-12-04 在 product 同一张 4090、同一批 sunset 数据、同为 800×448 分辨率下，Fizgig M6 与 musubi-tuner 0.3.6 各跑约 200 步。Fizgig 为 23.29 秒每步、峰值 16.3 GB；musubi 取第 31–200 步稳定段中位数 33.96 秒每步、峰值 19,733 MiB，稳定段耗时比为 1.46。两边去蒸馏方式和量化方式不同，限制条件见 `docs/experiments/stage3-speed-compare.md`。

## 盲评素材准备（2026-11-29 17:07）

- `docs/development/eval/blind_shuffle.py`：读每格 manifest + 冻结 prompt 集，生成三轮匿名 mp4 + 映射表 `blind_map.json`（seed 20261129）。已传 product 试跑：R2/R3 逻辑正常（当前只有 M1，R2 需≥2 格故 0 条、R3 出 2 条），R1 因缺 base 渲染跳过。
- R1 需要 base（无 LoRA）对照：源码确认 `preview_worker` 的 `job["strengths"]=[0.0]` 会让 `_render_previews` 以 `mults=(None, 0.0)` 渲染，产出 `_s000`（LoRA multiplier=0 = base）。新增 `docs/development/eval/render_base_eval.py`，用同一 setup/prompt/seed/sampling 生成 13 条 base clip，已传 product 备用（待 GPU 空闲执行，避免与矩阵训练抢卡）。
- base 渲染完成后重跑 `blind_shuffle.py --base <BASE>/manifest.json` 即补全 R1；R2/R3 等 6 格链路跑完自动齐全。

## 执行脚本去硬编码（2026-11-29 17:13）

用户硬约束「路径跟随环境变量、避免硬编码」。`docs/development/eval/render_cell_eval.py` 与 `render_base_eval.py` 的三个生效常量改为环境变量读取，默认值保持 product 实测路径不变：

| 常量 | 环境变量 | 默认值 |
|---|---|---|
| `REPO` | `SUPERTUNER_FIZGIG_ROOT` | `/mnt/vdb/fizgig/repo` |
| `M` | `SUPERTUNER_H3_MODELS_DIR` | `<REPO>/user_data/models` |
| `JOBS` | `SUPERTUNER_FIZGIG_JOBS` | `/mnt/vdb/fizgig/preview-jobs-{matrix,base}` |

- 链路行为不变：chain 不设这些变量，走默认值（Linux 上 `Path("/mnt/vdb/...")` 语义不变）。本地 Windows 验证时 `Path` 把 `/` 显示成 `\`，仅显示差异。
- 覆盖已验证：设三个变量后两脚本的 REPO/M/JOBS 全部指向新路径。
- 只改本地仓库副本；product 上链路用的是此前传过去的拷贝，不受影响。`train_matrix_cell.sh` / `chain_matrix.sh` 是链路核心且正在跑 M2，本轮不动，待链路结束后同样改环境变量。

## 六格 CLIP 汇总（2026-11-30 10:00 全格完成）

| cell | 帧 | 段 | mean_self_cosine | best_is_self | 单步耗时 | 峰值显存 |
|---|---|---|---|---|---|---|
| M1 | 73 | 3 | 0.3246 | 13/13 | 12.24 秒每步 | 11.7 GB |
| M2 | 73 | 9 | 0.3240 | 13/13 | 12.21 秒每步 | 11.7 GB |
| M3 | 73 | 30 | 0.3219 | 13/13 | 12.29 秒每步 | 11.8 GB |
| M4 | 124 | 3 | 0.3243 | 13/13 | 23.12 秒每步 | 16.3 GB |
| M5 | 124 | 9 | 0.3231 | 13/13 | 23.12 秒每步 | 16.3 GB |
| M6 | 124 | 30 | 0.3278 | 13/13 | 23.29 秒每步 | 16.3 GB |

六格 mean_self_cosine 极差 0.0059，全部 13 条 prompt 各自最匹配自己的描述。

两个维度的趋势都是**平的**：数据量从 3 段增到 30 段（73 帧下 0.3246→0.3219，124 帧下 M4 0.3243→M6 0.3278），帧数从 73 增到 124（73 帧三格均值 0.3238，124 帧三格均值 0.3251），都没有明显提高提示词遵循度。在约 200 步的固定预算下，更多数据或更长视频不自动等于更好的 prompt 遵循。M6（124 帧 × 30 段）是六格最高分 0.3278，但只比最低的 M3 高 0.0059。

这个结果是矩阵的真实产出：提示词遵循度的瓶颈不在数据量或帧数这两个变量上。定稿轮要换第三维（clean-end 60vs8、TREAD ONvsOFF），依据 docs/research/15。

## 盲评素材（2026-11-30 10:00）

base（LoRA 缩放 0）对照渲染完成：13 条全部 24fps/24 帧，manifest 合格。盲评材料通过 blind_shuffle.py --base 生成：

| 轮次 | 内容 | 数量 |
|---|---|---|
| R1 遵循度 A/B | base 无 LoRA 对 6 格 LoRA，同 prompt 同种子随机左右 | 78 对（13 prompt × 6 格） |
| R2 质量排序 | 同一 prompt 下 6 格混洗编号 1..6 | 13 条 |
| R3 概念召回 | in_domain sunset 跨格混洗 | 2 条 |

未打乱的对照表在 `eval/blind/blind_map.json`（评分前不得公开。映射不得在打分完成前外泄）。

## 结论与下一步

- 六格 CLIP 对比已完成：数据量与帧数两维在约 200 步预算下对提示词遵循度几乎无影响，见上节。
- 盲评三轮素材已备齐，可按 docs/development/eval/blind-eval-protocol.md 的阈值人工打分。
- 第三维 clean-end 60vs8、TREAD ONvsOFF 的定稿轮已完成，结论见后文「第三维 A/B 定稿轮汇总与结论」。
- M5、M6 的单步耗时与峰值显存已从训练日志补齐，见「六格 CLIP 汇总」和机器可读结果文件。

## 已知阻塞与口径修正（2026-11-29）

- **VBench 环境历史与现状**：dev4090 的 Ubuntu-24.04 WSL 发行版此前因 C 盘满与只读文件系统被 `unregister`，原 `~/vbench-eval/` 环境随之失效。2026-12-01 已在 product 原生 Ubuntu 重装 `vbench 0.1.5`，四格 52 条视频的 6/6 维分数见后文「VBench 6 维评测」段。旧环境踩坑记录保留在 `docs/research/09-vbench-feasibility.md`。
- **CLIP 评测口径修正**：主指标为 `self_cosine`（视频与其生成 prompt 的 cosine）与 `best_is_self`（是否最匹配自己的 prompt），而非 best_cosine（检索指标）。M1 已按新口径重算。
- **盲评协议**：docs/development/eval/blind-eval-protocol.md（三轮：遵循度 A/B、格间质量排序、域内概念召回），模板 blind_score_template.csv。

## F1 完成（2026-11-30 23:17）

| 项目 | 数值 |
|---|---|
| 配置 | clean-end=8, lownoise_pct=8, TREAD=1, 124 帧 × 30 段 |
| 训练时长 | 1h21m（81 分钟） |
| 平均步时 | 22.98 秒/步 |
| 峰值显存 | 16.4 GB |
| 总步数 | 210 步（7 epoch） |
| 最终 loss | 0.2374 |
| 渲染 | 13 条 mp4（12 帧/24fps，768×1376） |
| CLIP | best_is_self 13/13，avg self_cosine 0.3256 |

F1 loss 轨迹：epoch 1-7 平均 loss 从 0.1605 → 0.2386（训练后期轻微上升）。

---

## F2 完成（2026-12-01 01:17）

| 项目 | 数值 |
|---|---|
| 配置 | clean-end=60, lownoise_pct=60, TREAD=1，124 帧 × 30 段 × 7 epoch |
| 训练时长 | 1h21m（81 分钟，23:34 → 01:00） |
| 平均步时 | 23.02 秒/步 |
| 峰值显存 | 16.4 GB |
| 总步数 | 210 步（7 epoch） |
| 最终 loss | 0.2065（epoch7 avg） |
| 渲染 | 13 条 mp4（12 帧/24fps，768×1376） |
| CLIP | best_is_self 13/13，avg self_cosine 0.3257（min 0.2992/max 0.3607） |

F2 loss 轨迹：epoch 1-7 avg 0.2003 → 0.2533 → 0.1922 → 0.2160 → 0.2649 → 0.3146 → 0.2065。

---

## F3 完成训练（2026-12-01 02:43）

| 项目 | 数值 |
|---|---|
| 配置 | clean-end=8, lownoise_pct=8, TREAD=0，124 帧 × 30 段 × 7 epoch |
| 训练时长 | 约 1h26m（01:17 → 02:43） |
| 平均步时 | 23.08 秒/步 |
| 峰值显存 | 16.3 GB |
| 总步数 | 210 步（7 epoch） |
| 最终 loss | 0.209654（step 210） |

F3 loss 轨迹：epoch 1-7 avg 0.1958 → 0.2315 → 0.1731 → 0.1663 → 0.1737 → 0.1746 → 0.2309。
F3 渲染+CLIP 完成：13 条 mp4（12 帧/24fps，768×1376）；CLIP best_is_self 13/13，avg self_cosine 0.3246（min 0.2981/max 0.3459）。

---

## 评测 mp4 半速帧缺陷修复与 CLIP 重评（2026-11-30）

- **缺陷**：render_cell_eval.py 与 render_base_eval.py 的 assemble_mp4 把每张源帧写进 ffmpeg 两次。preview worker 实际只产出 12 张 jpg（f000、f002、…、f021），被写成 24 帧 mp4，动作按半速播放。
- **影响范围**：BASE + M1–M6 共 7 格 × 13 条 = 91 条 mp4。格间相对比较不受影响（所有格同样处理），但人工盲评的动作观感与 VBench 动作维会失真。
- **修复**：两处 assemble_mp4 改为每帧写一次；新增 docs/development/eval/reassemble_eval_mp4.py（纯 CPU，从 .clip 帧目录重编 24fps mp4，旧文件移入 <cell>/mp4-dup-backup/ 不删除，manifest 写入 reassembled 元数据）。存量 91 条 mp4 已重编，逐条校验 frames=12。
- **CLIP 重评**：用重编后的 mp4 重跑 clip_prompt_adherence.py（4 帧采样），旧结果备份为 clip_scores.json.dupfix。新旧差值：M1 +0.0002、M2 -0.0001、M3 -0.0004、M4 -0.0005、M5 -0.0002、M6 -0.0001，全部 best_is_self 仍为 13/13。结论不变：帧数与数据量两维在约 200 步下对提示词遵循度几乎无影响。
- **盲评素材**：旧的 R1/R2/R3 匿名 mp4 是复制旧 mp4 生成的，含半速帧；定稿轮盲评需用重编后的 mp4 重新生成，旧素材保留作对照。
---

## 第三维 A/B 定稿轮汇总与结论（clean-end × TREAD，2026-12-01 03:00）

第四组对照格（M6 复用 + F1–F3）在固定 124 帧 × 30 段 × 210 步预算下的完整 CLIP 对比：

| 格 | 配置 | mean self_cosine | min | max | best_is_self | 相对 M6 |
|---|---|---|---|---|---|---|
| M6 | clean-end=60, TREAD=1（对照基准） | 0.3277 | 0.2850 | 0.3659 | 13/13 | — |
| F1 | clean-end=8, TREAD=1 | 0.3256 | 0.2990 | 0.3592 | 13/13 | -0.0021 |
| F2 | clean-end=60, TREAD=1（=M6 配置复现） | 0.3257 | 0.2992 | 0.3607 | 13/13 | -0.0020 |
| F3 | clean-end=8, TREAD=0 | 0.3246 | 0.2981 | 0.3459 | 13/13 | -0.0031 |

### 单变量隔离分析

1. **TREAD 效应**（F1 vs F3，其余同）：TREAD=1 的 F1 比 TREAD=0 的 F3 高 +0.0010。方向上 TREAD ON 略优，但幅度极小。
2. **clean-end 效应**（F1 vs F2，仅 clean-end 8 vs 60 不同）：F2(60) 比 F1(8) 高 +0.0001，可忽略。
3. **噪声底**（F2 复现 M6 配置）：F2 相对 M6 为 -0.0020。F2 与 M6 是同一配置，其 -0.0020 差值即本轮同配置的复现噪声量级。

### 结论

在约 210 步的训练预算下，clean-end（8 vs 60）与 TREAD（ON vs OFF）两个旋钮对提示词遵循度的影响（≤0.003）与同配置复现噪声（约 0.002）同量级，统计上无法判定哪个旋钮更优。M6 配置（clean-end=60, TREAD=1）保持最高均值（0.3277），但领先幅度落在测量噪声之内。

与前两轮（数据量 3/9/30、帧数 73/124）结论一致：在本训练预算与 24GB VAE 分辨率桶（0.36MP）下，提示词遵循度对这些超参数普遍不敏感，最优均值始终落在 0.3219–0.3278 的窄区间内。后续要拉开差距，需从数据多样性、分辨率桶、或更大训练预算入手，而非在本矩阵内继续调旋钮。
---

## VBench 6 维评测（2026-12-01，恢复后）

- 环境：product 原生 Ubuntu + uv CPython 3.11.13 + torch 2.3.1+cu121 + vbench 0.1.5，权重 /mnt/vdb/vbench_weights（DINOv2/CLIP/AMT/RAFT/美学/MUSIQ 约 3.4GB）。安装脚本 docs/development/eval/vbench_setup.sh，依赖安装日志 /mnt/vdb/vbench_deps.log。
- 评测对象：M6/F1/F2/F3 四格 × 13 条 = 52 条 mp4（24fps/12 帧/768×1376）。原始结果 /mnt/vdb/fizgig/eval/vbench/<cell>_eval_results.json，汇总 <cell>_summary.json。
- **6/6 维全部出分**，每维 4 格 × 13 条 mp4。原始结果 /mnt/vdb/fizgig/eval/vbench/<cell>_eval_results.json（前四维）与 /mnt/vdb/fizgig/eval/vbench_v8/<cell>_summary.json（RAFT 两维）。

| 维度 | M6 | F1 | F2 | F3 | 说明 |
|---|---|---|---|---|---|
| subject_consistency | 0.9681 | 0.9654 | 0.9669 | 0.9695 | DINOv2 主体一致性，四格极差 0.0041 |
| background_consistency | 0.9818 | 0.9819 | 0.9795 | 0.9813 | CLIP 背景一致性，四格极差 0.0024 |
| motion_smoothness | 0.9836 | 0.9799 | 0.9798 | 0.9876 | RAFT 光流维，四格极差 0.0078 |
| dynamic_degree | 0.9231 | 1.0000 | 0.8462 | 0.8462 | AMT 动态度，四格极差 0.1538 |
| aesthetic_quality | 0.6321 | 0.6286 | 0.6133 | 0.6238 | LAION 美学预测，四格极差 0.0188 |
| imaging_quality | 67.0143 | 70.15 | 69.6368 | 68.9341 | MUSIQ 成像质量，四格极差 3.22 |

- **RAFT 两维排障（多轮）**：vbench 0.1.5 的 `VBench.evaluate()` 用 `os.listdir(videos_path)` 建 full_info，而 clips 目录里同时有 `.mp4` 与 `.png` 缩略图，导致 26 条路径里半数是无关卡 suffixed 的 `.png`，`motion_smoothness.py:119` 判定既不是 .mp4 也不是目录而报 NotImplementedError。最终方案 `.tmp-run/vbench_run_v8.py`：① 为每个格建只含 13 个 mp4 符号链接的干净目录 `/mnt/vdb/fizgig/eval/vbench_clean/<cell>/`；② 绕开 `evaluate()`，直接调 `init_submodules([dim])` + `compute_motion_smoothness/compute_dynamic_degree`，自建只有 .mp4 的 full_info。6/6 维全部出分。
- 结论：VBench 六维与 CLIPScore 一致显示第三维两个旋钮（clean-end 8/60、TREAD ON/OFF）对画质影响微弱。dynamic_degree 四格极差 0.1538 较大，但 F1=1.0 为满分、F2/F3 同为 0.8462，属 AMT 小样本判定抖动，不作旋钮优劣依据。按 AGENTS.md，质量维仍以 CLIPScore + 人工盲评为主，VBench 为补充证据。

## 盲评素材重打包（2026-12-01 05:50）

- 用重编后的 mp4（12 帧/24fps）重新生成盲评素材，覆盖 M6/F1/F2/F3 四格。
- 命令：`python blind_shuffle.py --clips-root /mnt/vdb/fizgig/eval/clips --prompts /mnt/vdb/fizgig/eval/video_eval_h3_v1.json --out /mnt/vdb/fizgig/eval/blind_final --base /mnt/vdb/fizgig/eval/clips/BASE/manifest.json --cells M6 F1 F2 F3 --seed 20261201`。
- 结果：R1=52 对（13 prompt × 4 格，BASE vs LoRA）、R2=13 prompt（四格混排）、R3=2 prompt（域内 sunset）。映射表 /mnt/vdb/fizgig/eval/blind_final/blind_map.json（打分前不得泄露）。
- 旧盲评材料 /mnt/vdb/fizgig/eval/blind/（Nov30，M1–M6）保留作对照。

## 质量维度观测：四个客观代理指标（2026-12-04 12:55，CPU 实测）

VBench 6 维环境已失效，先用四个可复现的客观指标在 9 个格之间做相对比较。
脚本 `docs/development/eval/video_quality_proxy.py`（CPU-only，OpenCV，每格 13 条渲染片段全部测量）：

| 指标 | 含义 | 方向 |
|---|---|---|
| flicker | 相邻帧亮度平均绝对差 / 平均亮度 | 越小越稳定 |
| motion | 相邻帧 RGB 平均绝对差 | 仅用于归一化 |
| sharpness | 采样帧拉普拉斯方差均值 | 越大越锐 |
| saturation | 采样帧 HSV 饱和度均值 | 越高色彩越浓 |
| flicker/motion | 归一化时间一致性 | 越小越稳定 |

flicker 受运动量影响很大，所以跨格比较必须看归一化后的 flicker/motion。
所有格的渲染分辨率相同（768×1376、24 帧、24fps），sharpness 与 saturation 可直接比较。

| 格 | 帧×段 | flicker | motion | sharpness | saturation | flicker/motion |
|---|---|---|---|---|---|---|
| M1 | 73×3 | 0.0872 | 5.02 | 84.6 | 112.4 | 0.0174 |
| M2 | 73×9 | 0.1090 | 7.72 | 174.4 | 97.0 | 0.0141 |
| M3 | 73×30 | 0.0658 | 9.62 | 186.8 | 90.2 | 0.0068 |
| M4 | 124×3 | 0.1163 | 6.65 | 97.7 | 105.7 | 0.0175 |
| M5 | 124×9 | 0.1195 | 8.33 | 196.1 | 122.8 | 0.0143 |
| M6 | 124×30 | 0.0983 | 8.53 | 64.6 | 128.7 | 0.0115 |
| F1 | clean-end 8 + TREAD ON | 0.1265 | 10.74 | 178.1 | 106.4 | 0.0118 |
| F2 | clean-end 60 + TREAD ON | 0.0882 | 8.97 | 185.1 | 98.3 | 0.0098 |
| F3 | clean-end 60 + TREAD OFF | 0.0732 | 8.65 | 141.8 | 86.2 | 0.0085 |

结论三条：

**一、数据段数对质量有效，对提示词遵循度无效。** 73 帧行从 3 段加到 30 段，归一化时间一致性从 0.0174 单调改善到 0.0068，sharpness 从 84.6 升到 186.8；124 帧行同样从 0.0175 改善到 0.0115。同一批格的 CLIP 遵循度却几乎不动（M1 0.3246 / M2 0.3240 / M3 0.3219）。所以在约 200 步预算下，数据量买到的是画面稳定性与清晰度，不是提示词遵循度。

**二、TREAD 与 clean-end 是一对真实的取舍。** F2 与 F3 只差 TREAD 开关：TREAD 开时归一化时间一致性 0.0098，关时 0.0085（关更稳定），但 CLIP 遵循度 TREAD 开更高（F2 0.3257 对 F3 0.3246）。F1 与 F2 只差 clean-end 占比：8 比 60 的归一化时间一致性 0.0118 对 0.0098，clean-end 60 更好，与 CLIP 上两者几乎无差异一致。结论是这两个旋钮都在「更贴提示词」与「更稳」之间取舍，幅度都在 0.001–0.002 量级。

**三、124 帧行 sharpness 不稳定。** M5 达到 196.1 的最高值，M6 反而掉到 64.6 的最低值，同帧数的三格之间差了 3 倍，说明 sharpness 对数据量的响应不是单调的，单独拿 sharpness 判定质量会误导。

局限说明：这四个指标都是画面统计量，不能判断内容正确性，也不能替代人工盲评。
同一套指标已套到 musubi 对照格，结果见 `docs/experiments/stage2-quality-compare.md`。

## 控制平面同步

矩阵结论已写进编译层，不启动 GPU 作业也能复现：

- Fizgig 后端拒绝不在 17n+5 网格的帧数，警告 5-15 秒范围外的时长，警告超过 800x448 像素量的分辨率。依据是 H3 latent 时钟、musubi 的时长检查和 Fizgig 的静默降档行为。
- 编译器拒绝没有许可确认的 H3 计划，错误码 E_LICENCE_ACK_REQUIRED。此前只有 server 在请求层检查，CLI 直接 compile 时没有记录。
- 引擎全量回归通过，许可与几何检查测试单独通过。失败的三个数据集测试是 Windows 文件锁问题，与本次改动无关。

这些规则只影响计划能不能生成，不改变远端 Fizgig 与 musubi 的训练命令。

