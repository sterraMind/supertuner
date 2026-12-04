# SuperTuner — 项目准则

本文是项目准则文件。所有会话、所有智能体开工前先读这里，与历史 MEMORY.md 冲突时以本文为准（更新时间：2026-12-04）。

## 主题（不许偏移）

**SuperTuner 的主题：围绕 MiniMax H3 做视频模型的微调（后训练）或预训练一个全新的视频模型。**

- 目标产物是**视频**：给定 prompt / 首尾帧，产出真正的 .mp4（严格 24fps、帧数 17n+5 网格、时长约 5–15 秒）。
- **不是图像模型**。禁止再用 SD1.5 / SDXL / Flux 等纯图像模型做实验来冒充进度；静帧预览只能作为 H3 训练过程中的健康检查（T=1 单帧），不能当最终交付。
- 判断一个实验有没有价值，先问：它离"消费卡上能训视频、能出视频"更近了吗？不近就不做。

## 硬约束

1. **算力现状**：本机 RTX 3070 Ti Laptop 8GB（跑不动 H3，DiT int8 21GB + 文本编码器 NVFP4 15.7GB）。当前主力训练机是 `ssh product`（另一张 RTX 4090 24GB，Ubuntu，`/mnt/vdb` 196G，Fizgig 环境 + 41.5GB H3 权重就位，GPU 空闲、直连 hf-mirror）；`kpai-cui-api-1`（4090 24GB）GPU 被 ninfer 占 21.7GB，暂作备胎。product `/mnt/vdb` 磁盘余量随实验变化，2026-12-01 约 32G（musubi/VBench 环境安装后），开工前按资源快照约定重新查。
2. **H3 数据契约**：.mp4 严格 24fps，帧数必须在 17n+5 网格（5/22/39/56/73/90/107/124/141…），宽高 32 的倍数，分辨率以短边 768p 为准（开源权重），audio 32kHz。
3. **许可**：MiniMax H3 社区许可——商用免费；年收入超 2000 万美元需书面授权；排除 EU/UK/美国/韩国；**禁止用 H3 产出或权重训练非 H3 系模型**（所以 DMD/DMAD 蒸馏不能在 H3 上做，只能走 Wan 线）。
4. **数据**：优先 HuggingFace 公开数据集（`google/dreambooth` 已用过、`ashraq/fashion-product-images-small`、`yzwang/X2I-subject-driven` 待评估）。网络抓取一律走 `hf-mirror.com`（`HF_ENDPOINT=https://hf-mirror.com`），代理 127.0.0.1:7897。
5. **顺序不能倒**：先能训（执行层）→ 再训得对（数据与训法）→ 最后能证明（评测）。评测优先 CLIPScore + 人工盲评；VBench 6 维已在 product 恢复（2026-12-01），且**先有视频产物再谈评测**。
6. **实验留痕**：每个实验写清"底座模型是什么、在哪个机器上跑、产物在哪"。落盘到 `docs/experiments/` 一份 markdown，防止再出现 SD1.5 冒充 H3 的情况。

## 现有资产（不要重复造）

| 资产 | 位置 | 状态 |
|---|---|---|
| H3 训练环境 + 41.5GB 权重（**主力**） | `product:/mnt/vdb/fizgig/`（venv 在 `repo/venv/`，torch 2.15.0+cu134） | 已实测跑通视频 LoRA；de-distill 训练适配器 v3 ×2 就位且 Fizgig 默认强制 ON（`kind=fixed`，CLI 无开关）；直连 hf-mirror。资源以开工前快照为准，2026-12-04 16:19 记录见 `docs/experiments/resource-snapshots.md`：GPU 空闲 498 MiB，/mnt/vdb 仅剩 7.0G，暂不能启动新训练 |
| H3 视频 LoRA 产物 | `product:/mnt/vdb/fizgig/outputs/sunset-v1*.safetensors`，本机 `out/h3-sunset/` | **首跑已交付**：Pexels sunset 9 段×73 帧、18 步 11.85s/step、峰值 11.7GB、nf4+swap40 自动规划、rank32；独立渲染 24fps/24 帧 mp4 已出；结论 docs/research/14；sneaker-v1/v2 是 T=1 图像 LoRA 仅健康检查 |
| VBench 评测环境（**已在 product 恢复，2026-12-01**） | `product:/mnt/vdb/vbench_env/`（Python 3.11.13 + torch 2.3.1+cu121 + vbench 0.1.5），权重 `/mnt/vdb/vbench_weights/` | 原 dev4090 WSL 环境随 Ubuntu-24.04 发行版 unregister 失效。2026-12-01 按用户批准在 product 原生 Ubuntu 重装，6/6 维已对 M6/F1/F2/F3 四格各 13 条出分；结果在 docs/experiments/stage2-matrix-results.md。踩坑与 API 用法见 docs/research/17，脚本 .tmp-run/vbench_run_v8.py（product 副本 /mnt/vdb/vbench_run_v8.py） |
| SuperTuner v0.2 控制面 | 本仓库 engine/packages | engine 230 / server 52 / web 68 全绿；LLM 线可用，视频线只有编译预览。阶段2 结果待同步（timeline engine-sync） |
| 速度对照工具 musubi-tuner（**安装完成，2026-12-01**） | `product:/mnt/vdb/musubi_env/`（Python 3.12 + torch 2.6.0+cu124 + musubi-tuner 0.3.6）+ `/mnt/vdb/musubi-tuner/` | 用于跑同卡同数据 124 帧 200 步速度对照，用户已批准 guidance loss 方案。H3 权重直接复用 Fizgig 的 41.5GB，无需重新下载。安装脚本 .tmp-run/musubi_install.sh，日志 /mnt/vdb/musubi_install.log |
| 盲评定稿轮素材 | `product:/mnt/vdb/fizgig/eval/blind_final/`，本机 `out/h3-matrix/blind_final/` | M6/F1/F2/F3 四格，R1=52 对 / R2=13 / R3=2；pair 目录已匿名化，映射表打分前不公开。本机 index.html 评分页（localStorage 存分、导出 CSV）。协议 docs/development/eval/blind-eval-protocol.md |
| SD1.5 pod LoRA | `experiments/pod_lora/` | **已废弃**，不作为主线 |
| 备胎训练机 | `ssh kpai-cui-api-1`（4090 24GB，环境已部署但 GPU 被 ninfer 占 21.7GB） | 用户指示不杀 ninfer、等自然释放；product 若出问题再启用 |

## 资源快照约定

AGENTS.md 里"可用"两个字会过期。每次进入需要 GPU/磁盘的阶段，开工前先跑一次快照并更新本表：
`nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu`、`df -h /mnt/vdb /`、`free -h`。

## 当前路线（v0.3：消费卡视频训练）

**阶段 1：H3 LoRA 出真视频（✅ 已完成 2026-11-27）**
- 已在 `product` 的 4090 上用 Fizgig CLI 训出视频 LoRA（不是 T=1 静帧）：Pexels sunset 9 段×73 帧、18 步实测 11.85s/step、峰值 11.7GB、nf4+swap40 自动规划。独立渲染器出 24fps/24 帧 mp4（product 无系统 ffmpeg，用 imageio_ffmpeg 编码 + OpenCV 探测）。产物 `out/h3-sunset/`，全过程与踩坑见 docs/research/14。首跑两个关键事实：① 手写 `--blocks_to_swap 0` 第 0 步 OOM，必须 `--blocks_to_swap -1` 让规划器选（nf4+swap40）；② 73 帧→22 latent 帧是 H3 时钟 (1,4,4,4,4) 的正确值，VAE 要分组编码。

**阶段 2：full 单变量矩阵 + 评测闭环（当前，2026-11-29 起）**
- 目标（用户 m11685）：H3 训练在提示词遵循度、画质、速度三维超过市面所有训练器。
- 矩阵骨架：帧数 73/124 × 数据量 3/9/30 段，每格 200 步；适配器固定 ON（Fizgig `kind=fixed`，ON/OFF 维度做不了）。数据子集与缓存见 docs/development/h3-matrix-datasets.md。
- 评测口径：CLIPScore（self_cosine + best_is_self，product transformers + 本地 CLIP 权重）为主；人工三轮盲评（docs/development/eval/blind-eval-protocol.md）；VBench 6 维已在 product 恢复并出分（2026-12-01）。冻结 prompt 集 docs/development/eval/prompts/video_eval_h3_v1.json（13 条：2 域内 sunset + 11 域外，24fps/73 帧/768×1376）。
- 第三维定稿轮（2026-12-01 完成）：F1=lownoise 8/TREAD ON，F2=lownoise 60/TREAD ON，F3=lownoise 60/TREAD OFF（均 124 帧×30 段×210 步）。CLIP avg self_cosine：M6 0.3277 / F1 0.3256 / F2 0.3257 / F3 0.3246，全部 best_is_self 13/13。单变量隔离：TREAD ON 比 OFF +0.0010，clean-end 8 vs 60 +0.0001，都和噪声底同量级。结论：第三维两个旋钮对遵循度影响很小。详见 docs/experiments/stage2-matrix-results.md。
- 优化方案来源：docs/research/15（质量与遵循度）、docs/research/16（速度），交给调研代理产出后落到矩阵的第三个变量维度。

**阶段 3：训练一个消费卡级全新小视频模型（远期，三选一，立项时定）**
- 前提：阶段 1/2 跑通后才立项。
- 三选一（仲裁偏好：A 首选、B 次选、C 远期不立项）：
  - A. **续训开源 2B 以下权重**（Wan2.1-1.3B / LTX-2B，24GB 临界；产物非 H3 系，完全绕开 H3 许可）。前提：补查 24GB 单卡全量微调一手案例（docs/research/11 第 9 节），若只能 LoRA 则降级为"深度 LoRA（rank≥64）深度适配"。
  - B. **玩具级从零**（0.1–0.3B 新架构、窄域 64×64–256px、单 4090 数天–数周，minisora 先例；对外必须带"玩具级/窄域"限定词）。
  - C. **租 8×H100 集群认真预训练 0.5–1.5B**（$1.7 万–10 万，仅在 A/B 验收通过 + 用户书面批准预算时立项）。
- **负面清单（写死）：不做 H3 架构的缩放宽蒸馏**（H3-Tiny/MiniStack 式剪枝蒸馏的产物归 H3 许可、依赖 33B 教师，且触碰"禁止用 H3 权重训非 H3 系模型"条款）。
- 参考：docs/research/11（低显存预训练可行性）、docs/research/12 §4（H3 缩放四否定理由）。

## 禁止事项

- 禁止用图像模型（SD1.5/SDXL/Flux）的产物冒充视频模型进度。
- 禁止在 H3 上做蒸馏类实验（DMD/DMAD）——许可不允许。
- 禁止杀 `kpai-cui-api-1` 上的 ninfer 进程（用户指示：等它自然释放）。
- 禁止把实验产物直接堆在仓库根目录；产物进 `out/`（gitignore），结论进 `docs/experiments/`（提交）。

## 协作规范（智能体团队）

- 每个子代理领取**一个原子任务**，交付物写明：改了哪些文件、跑了哪些命令、结果是什么、证据在哪。
- lead 汇总时必须核对证据（文件存在、命令退出码、测试通过数），不接受"应该好了"。
- 用户反馈"不对"时，先自查是否把不同实验/模型混讲了，再回答。

## 环境

- 本机：Windows + PowerShell，`uv`、`pnpm`、`hf-mirror` 可用；代理 `http://127.0.0.1:7897`。
- 主力训练机 `ssh product`：SSH root，RTX 4090 24GB，`/mnt/vdb` 196G（2026-12-01 余 32G），Python 3.12 + `uv`，venv 在 `/mnt/vdb/fizgig/repo/venv/`，HF 走 `hf-mirror` 直连（不要配代理）；无系统 ffmpeg，用 venv 的 imageio_ffmpeg 转码 + OpenCV 探测。VBench 独立 venv 在 `/mnt/vdb/vbench_env/`（Python 3.11），musubi 独立 venv 在 `/mnt/vdb/musubi_env/`（Python 3.12）。
- 远端 `kpai-cui-api-1`：SSH root，`/mnt/vdb` 196G，Python 3.12 + `uv`，HF 走 `hf-mirror`，**不要给它配代理**（它直连更快）；GPU 被 ninfer 占，暂作备胎。
- 远端 `dev4090`：SSH Administrator，Windows 宿主 + WSL Ubuntu，用于 VBench 评测。
