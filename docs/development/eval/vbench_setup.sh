#!/usr/bin/env bash
# VBench 6 维技术维评测环境安装脚本（product 原生 Ubuntu，推荐方案）
# 依据 docs/research/17-vbench-restore-plan.md（v1.0，2026-11-30）
# 在 product 机器上执行：bash vbench_setup.sh
# 说明：6 维技术维不需要 detectron2/grit/ViClip（那是 9 维语义用）。
# 总下载约 9-10GB（cu12.1 PyTorch 环境约 6GB + 6 维权重约 3.4GB）。
set -euo pipefail

VDB=/mnt/vdb
CACHE_DIR="${VBENCH_CACHE_DIR:-$VDB/vbench_weights}"

echo "[1/5] 建 Python 3.11 venv（3.12 会让 tokenizers 0.13.3 走 Rust 编译，3.11 已验证可行）"
cd "$VDB"
if [ ! -d vbench_env ]; then
  uv venv --python 3.11 vbench_env
fi
source vbench_env/bin/activate

echo "[2/5] 装 cu12.1 PyTorch（满足 setup.py 的 CUDA 门：11.6/11.7/11.8/12.1）"
pip install torch==2.3.1+cu121 torchvision==0.18.1+cu121 --index-url https://download.pytorch.org/whl/cu121

echo "[3/5] 装 vbench 0.1.5"
pip install vbench==0.1.5

echo "[4/5] 装 6 维系统依赖（unzip=RAFT 下载必须，libgl1=OpenCV 读图必须）+ ffmpeg 兜底"
command -v unzip >/dev/null 2>&1 || sudo apt-get install -y unzip libgl1-mesa-glx
pip install imageio imageio-ffmpeg

echo "[5/5] 设置权重缓存目录（vbench 首跑自动下载到该目录）"
export VBENCH_CACHE_DIR="$CACHE_DIR"
mkdir -p "$CACHE_DIR"
echo "VBENCH_CACHE_DIR=$CACHE_DIR"

echo "验证 torch CUDA："
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'avail', torch.cuda.is_available())"

echo "验证 vbench："
python -c "import vbench; print('vbench', vbench.__version__ if hasattr(vbench,'__version__') else 'installed')"

echo "完成。6 维评测命令（用已知视频验收）："
echo "  VBENCH_CACHE_DIR=$CACHE_DIR python -m vbench.evaluate \
echo "    --dimension subject_consistency,background_consistency,motion_smoothness,dynamic_degree,aesthetic_quality,imaging_quality \
echo "    --videos_path <mp4路径> --mode=custom_input"