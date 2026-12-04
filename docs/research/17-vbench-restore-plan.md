# VBench 6 维评测环境恢复方案

> 文档版本 v1.0　作者 vbench-research　日期 2026-11-30
> 适用目标：在单卡 RTX 4090 24GB 上重装 VBench 0.1.5，恢复 6 维技术质量评测

---

## 一、问题描述

项目 SuperTuner 要在单卡 RTX 4090 24GB 上评测 H3 视频 LoRA。评测手段三选一：CLIPScore（已用）、人工盲评（已用）、VBench 6 维（质量维，目前失效）。

原 VBench 0.1.5 环境装在 dev4090 的 WSL Ubuntu-24.04 发行版（路径 ~/vbench-eval/），因 C 盘磁盘满 / ext4 只读，该发行版被 wsl --unregister 删除，环境连同删除。当前 dev4090 只剩 ninfer 和 podman 两个发行版，旧 VBench 环境不复存在。

恢复目标：在 **product（原生 Ubuntu，ssh root，RTX 4090 24GB，/mnt/vdb 196G 余 46G，无系统 ffmpeg，有 uv/Python 3.12，HF 走 hf-mirror 直连）** 或一个全新 WSL/发行版上重装 VBench，使其能跑通 6 维评测（subject_consistency、background_consistency、motion_smoothness、dynamic_degree、aesthetic_quality、imaging_quality）。

约束：本次仅产出调研文档。只读，不安装任何东西，不连 SSH。

---

## 二、检索来源（实际打开并读过的页面）

下表为本文依据的真实来源。逐条给出标题、链接与一句结论。无法验证的条目均标注为「未检索到可靠来源」。

| # | 标题 | 链接 | 一句结论 |
|---|------|------|----------|
| 1 | Vchitect/VBench GitHub 仓库（README） | https://github.com/Vchitect/VBench | 安装方式（pip 装 vbench / git clone 装源）与依赖；README 明确 detectron2 仅 CUDA 12.1 或 11.X 可用。 |
| 2 | VBench 0.1.5 PyPI 页 | https://pypi.org/project/vbench/0.1.5/ | 官方入口是 pip install vbench；自定义输入用 --mode=custom_input；自定义维度即上述 6 个技术维。 |
| 3 | VBench 项目页（Vchitect） | https://vchitect.github.io/VBench-project/ | 项目定位、16 维维度、引用信息；与仓库一致。 |
| 4 | VBench 官方仓库源文件：setup.py | https://raw.githubusercontent.com/Vchitect/VBench/master/setup.py | 关键发现：setup.py 的 check_torch_version() 只允许 11.6/11.7/11.8/12.1 四个 CUDA 版本，其他版本直接抛错。这是恢复环境最关键的坑。 |
| 5 | VBench 官方仓库源文件：requirements.txt | https://raw.githubusercontent.com/Vchitect/VBench/master/requirements.txt | 依赖列表；transformers==4.33.2 精确锁定；numpy<2.0；detectron2 被注释/过滤，默认不装。 |
| 6 | VBench 官方仓库源文件：vbench/utils.py | https://raw.githubusercontent.com/Vchitect/VBench/master/vbench/utils.py | 6 维各自的模型下载逻辑与缓存目录；确认 6 维依赖 DINOv2、CLIP、AMT、RAFT、美学、MUSIQ，均与 detectron2 无关。 |
| 7 | HuggingFace OpenGVLab/VBench_Used_Models | https://huggingface.co/OpenGVLab/VBench_Used_Models | 实际文件与大小：ViClip-10M-FLT 1.71GB、grit 417MB、l16(UMT) 607MB、ViCLIP 4.14GB（后两者仅语义维用，6 维不用）。 |
| 8 | hysenlabs.com vbench 安装笔记 | https://hysenlabs.com/projects/vchitect-vbench.md | 第三方独立分析：确认 setup.py 的 CUDA 门、版本 0.1.5 高于已发布 tag（v0.1.4）、requirements.txt 过滤规则。 |
| 9 | arXiv 2311.17982（VBench 论文） | https://arxiv.org/abs/2311.17982 | 论文确认 VBench 为 16 维评测集，16 维分 4 层。 |
| 10 | 本地 docs/research/09-vbench-feasibility.md | 本地 | 2026-11-23 dev4090 旧环境实测：6 维在 Python 3.11 + torch cu132 + Tuna 镜像下全部跑通；记录了 unzip 包装器、pkg_resources、aesthetic 4KB 错误页、MUSIQ 下载中断等 7 个踩坑。 |
| 11 | 本地 docs/experiments/stage2-matrix-results.md | 本地 | 已知阻塞：VBench 环境失效，质量维暂用 CLIPScore+人工盲评；矩阵产物可用作验收输入。 |

**注：以下点未检索到可靠来源，文中已标「未检索到可靠来源」：**

- VBench 6 维各自峰值显存数字：网络无权威公开数字，但 09 文档实测 dev4090 4090 上 6 维全跑通（3 个测试视频 / 6 维），可推断单卡 24GB 足够。具体峰值显存数字待实测回填。
- WSL2 跑 VBench 的具体 GPU 透传细节：未检索到官方 WSL 文档确认 GPU 透传对 decord 的支持；旧 dev4090 环境跑过故推断可行，但无第三方官方来源。

---

## 三、VBench 0.1.5 关键事实（从仓库源码读出）

### 3.1 安装方式

- PyPI：pip install vbench==0.1.5（sdist 会执行 setup.py 的 CUDA 校验）
- git clone：git clone https://github.com/Vchitect/VBench.git && pip install -e .
- 源码安装同样会触发 setup.py 的 CUDA 门。
- 关键点：setup.py 的 check_torch_version() 只允许 11.6/11.7/11.8/12.1 四个 CUDA 版本。product 现有 Fizgig 环境是 cu134，直接 pip install 会失败。必须用 cu12.1 构建的 PyTorch，或绕开该检查。

### 3.2 6 个技术维依赖的模型（0.1.5 源码确认）

| 维度 | 模型 | 来源 | 大小（约） | 是否需要 detectron2 |
|------|------|------|-----------|---------------------|
| subject_consistency | DINOv2 dino_vitb16_pretrain.pth | dl.fbaipublicfiles.com（需 git clone facebookresearch/dino） | ~1GB | 否 |
| background_consistency | CLIP ViT-B/32 | openai-clip 权重桶（HuggingFace 镜像） | ~0.6GB | 否 |
| motion_smoothness | AMT-S（amt-s.pth） | huggingface.co/lalala125/AMT | ~0.1GB | 否 |
| dynamic_degree | RAFT（raft-things，zip） | dl.dropboxusercontent.com（zip，需 unzip） | ~0.8GB | 否 |
| aesthetic_quality | LAION 美学 + CLIP ViT-L/14 | huggingface.co（ViClip-InternVid-10M-FLT 1.71GB 未用；美学部分约 0.4GB） | ~0.4GB | 否 |
| imaging_quality | MUSIQ | github.com/chaofengc/IQA-PyTorch (release) | ~0.1GB | 否 |

6 个技术维全部不依赖 detectron2。detectron2 只用于语义维（object_class、multiple_objects、color、spatial_relationship、scene 等），本项目不用。

6 个维权重要求合计约 3~4GB，加上 cu12.1 PyTorch 环境约 6GB，总占盘约 9~10GB，远小于 /mnt/vdb 的 46GB。

### 3.3 视频输入格式（源码 load_video 确认）

- 支持 .mp4、.gif、.png（单帧）。MP4 用 decord 读取。
- 无强制 fps / 强制分辨率：读取后按各维自身要求 resize/center-crop（CLIP 224 等）。任意 H.264/H.265 的 mp4 都能读，不要求特定 fps。
- 帧数会按 num_frames 参数抽帧。本项目视频为 24fps、24 帧、17n+5 网格、32 倍数，完全兼容。
- decord 自带 ffmpeg，不强制系统 ffmpeg；但 product 无系统 ffmpeg，部分脚本路径可能引用，需装 imageio_ffmpeg 兜底；解压 RAFT 的 models.zip 需要 unzip。

### 3.4 输入视频与命令行

```bash
python vbench/evaluate.py \
    --dimension <维名> \
    --videos_path <视频目录或文件> \
    --mode=custom_input
```

6 维可逐维或一次跑（--dimension 支持逗号分隔）。

---

## 四、推荐安装路径

**推荐：product 原生 Ubuntu。** 理由：

1. 原生 Ubuntu 无 WSL ext4 只读 / 磁盘满的死亡模式（dev4090 旧环境正是死于 WSL 的 ext4 只读）。
2. 已有 uv、HF 直连、/mnt/vdb 46GB 可用、4090 干净。
3. 无 WSL2 GPU 透传不确定性，无 ssh 长连接保持问题。

### 安装命令（product，推荐）

```bash
# 1. 建 Python 3.11 环境（3.12 会让 vbench 依赖的 tokenizers 0.13.3 走 Rust 编译，3.11 已验证可行）
cd /mnt/vdb
uv venv --python 3.11 vbench_env
source vbench_env/bin/activate

# 2. 装 cu12.1 PyTorch（满足 setup.py 的 CUDA 门）
pip install torch==2.3.1+cu121 torchvision==0.18.1+cu121 --index-url https://download.pytorch.org/whl/cu121

# 3. 装 vbench（无需 detectron2）
pip install vbench==0.1.5

# 4. 装 6 维需要的系统依赖（unzip 是 RAFT 下载必须；libgl1 是 OpenCV 读图必须；ffmpeg 兜底）
sudo apt-get install -y unzip libgl1-mesa-glx
pip install imageio imageio-ffmpeg

# 5. 预下载 6 维权重（可选，提前拉完可避免评测时下载中断）
export VBENCH_CACHE_DIR=/mnt/vdb/vbench_weights
# vbench 会在首跑时自动下载；也可手动 wget 各维到该目录。
```

关键选择（product 原生 vs 新 WSL）：

- product 原生（推荐）：无 WSL 风险，GPU 直连，uv/HF 已就位。
- 新 WSL：需要新建发行版 + WSL2 配置 + ext4 权限管理，风险更大。仅当 product 环境不可用或用户坚持 WSL 时采用。WSL 下用 Python 3.11 + Tuna 镜像 + 相同 PyTorch 组合，参考 09 文档。

重要回退（若 setup.py 的 CUDA 门无法绕、用 cu12.1 装 torch 失败时）：

- 方案 A：手动把 setup.py 的 check_torch_version() 注释掉或放宽，改用现有 cu134 环境。09 文档证明 cu132 下 6 维可跑。
- 方案 B：质量维退回到 CLIPScore + 人工盲评（AGENTS.md 当前状态），不阻塞定稿轮。

---

## 五、6 维权重与磁盘汇总

| 模型 | 来源 | 大小 |
|------|------|------|
| DINOv2 vitb16 | dl.fbaipublicfiles.com | ~1GB |
| CLIP ViT-B/32 | openai-clip 权重桶 | ~0.6GB |
| AMT-S | huggingface.co/lalala125/AMT | ~0.1GB |
| RAFT (raft-things) | dl.dropboxusercontent.com | ~0.8GB |
| LAION 美学 + ViT-L/14 | huggingface.co | ~0.4GB |
| MUSIQ | github.com/chaofengc/IQA-PyTorch | ~0.1GB |
| 6 维权重合计 | | 约 3.4GB |
| cu12.1 PyTorch + vbench venv | | 约 6GB |
| 总计 | | 约 9~10GB |

6 维权重总计约 3.4GB，加上 PyTorch 环境合计约 9~10GB，远小于 /mnt/vdb 的 46GB，无需担心磁盘。

注：6 个技术维都不需要 detectron2、grit、ViClip、UMT 等语义维权重（那些是 9 维语义评测用，占用更大）。若未来要 9 维语义，需再装 detectron2（约 3GB）加 GRIT/ViClip 权重（约 4GB），合计再加约 8GB。

---

## 六、验收步骤（用已知视频验证 6 维）

用阶段 2 矩阵产物中的一个 24fps / 24 帧 mp4（如 out/h3-sunset/ 或 render_cell_eval.py 产出）做验收：

```bash
# 进 venv 后
python vbench/evaluate.py \
  --dimension subject_consistency,background_consistency,motion_smoothness,dynamic_degree,aesthetic_quality,imaging_quality \
  --videos_path /path/to/one/known/mp4 \
  --mode=custom_input
```

验收判据：

- 6 维均返回数值分数（不为 None、不报错）。
- 结果落到 vbench-cache/ 或自定义 json。
- 各维分数合理：静态视频的 dynamic_degree 低、aesthetic 0~1 区间、imaging_quality 0~100。
- 用 stage2-matrix-results 里 6 格任一格（如 M6）的某个 mp4 做验证。
- 记录运行时间、峰值显存（nvidia-smi），回填本文 3.2 与第五节。

---

## 七、风险与回退

| 风险 | 概率 | 应对 |
|------|------|------|
| setup.py CUDA 门（只认 11.6/11.7/11.8/12.1） | 中 | 用 cu12.1 装 torch；或注释 setup.py 的 check（09 证明 cu132 可行） |
| Python 3.12 触发 tokenizers Rust 编译 | 中 | 用 Python 3.11 建 env |
| decord 读 mp4 失败 | 低 | 换 ffmpeg/opencv 后端；或 imageio_ffmpeg |
| RAFT 下载 zip 无 unzip | 低 | 装 unzip；或 7z 替代 |
| 6 维单卡显存超 24GB | 很低 | 逐维跑；或减小帧数 |
| 磁盘 / 下载中断 | 低 | 46GB 足够；分步下载可续 |

回退策略：若 VBench 装不上，质量维退回 CLIPScore + 人工盲评（AGENTS.md 已允许），不阻塞定稿轮。

---

## 八、结论

- VBench 0.1.5 的 6 维评测**不需要 detectron2**，只需 DINOv2、CLIP、AMT、RAFT、LAION 美学、MUSIQ 六个模型，合计约 3.4GB 权重。

- 最大坑是 setup.py 的 **CUDA 版本门**（只认 11.6/11.7/11.8/12.1）。用 cu12.1 建 venv 可正面满足；cu134 环境需放宽该检查，09 文档已证明 cu132 下 6 维可跑通。

- 第二个坑是 Python 3.12 会让 vbench 依赖的 tokenizers 0.13.3 走 Rust 编译；用 **Python 3.11** 避开，这也是 dev4090 当年跑通的选择。

- product 原生 Ubuntu 是新装 VBench 的最佳目标：无 WSL ext4 死亡模式、GPU 干净、uv/HF 已就位、46GB 磁盘足够。单卡 4090 24GB 跑 6 维可行（dev4090 已实测）。

- 若安装受阻，质量维退回 CLIPScore + 人工盲评即可，不阻塞阶段 2 定稿轮。

---

## 九、待用户决策

1. 装哪个目标：推荐 product 原生 Ubuntu。是否同意在 product 的 /mnt/vdb 建 VBench 环境（约占 10GB）？
2. Python 版本：推荐 3.11。同意用 uv venv --python 3.11 建新环境吗？
3. torch 版本：建议 cu12.1（满足 CUDA 门），或用现有 cu134 并放宽 setup.py 的 CUDA 检查？
4. 是否要 9 维语义评测：若只需 6 维技术维，无需 detectron2/grit/vi-clip；若以后要 9 维，需额外约 8GB 磁盘。
5. 是否批准下载约 10GB（6 维权重 + PyTorch 环境）？

---

## 附：本地证据引用

- docs/research/09-vbench-feasibility.md：dev4090 6 维 2026-11-23 实测跑通，含 7 个踩坑与解法（unzip 包装器、pkg_resources、aesthetic 4KB 错误页、MUSIQ 下载中断、后台进程被杀等）。
- docs/experiments/stage2-matrix-results.md：6 格 CLIP 全出，可作为 VBench 验收输入视频来源。
