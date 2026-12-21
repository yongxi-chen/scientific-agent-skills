#!/usr/bin/env bash
# =============================================================================
# A100 GPU 服务器：一键环境 + 上游 MCR² 仓库 + CIFAR-10/CIFAR-100 数据 + ImageNet 权重准备脚本
#
# 本脚本绝不修改上游仓库里的任何源码文件（只在用户指定目录 clone + checkout 固定 commit）。
# 所有路径都可以用环境变量覆盖；若服务器无法访问外网下载站，可先在自己电脑下载好文件放到指定目录。
#
# 用法（默认全装）：
#   bash setup_a100_env_data.sh
# 若你已经有一个装好 torch(cu121/cu124/cu126 均可) 的 conda/venv 环境并只想下载数据：
#   SKIP_ENV_SETUP=1 WORK_DIR=$HOME/mcr2_work bash setup_a100_env_data.sh
# =============================================================================
set -euo pipefail

SKILL_REPO_DIR="${SKILL_REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
WORK_DIR="${WORK_DIR:-$HOME/mcr2_a100_work}"
VENV_DIR="${VENV_DIR:-$WORK_DIR/venv}"
UPSTREAM_DIR="${UPSTREAM_DIR:-$WORK_DIR/MCR2}"              # 官方 Ma-Lab-Berkeley/MCR2 本地目录
UPSTREAM_DATA_DIR="${UPSTREAM_DATA_DIR:-$WORK_DIR/data_upstream}"  # 上游 load_trainset 使用的目录
SKILL_DATA_DIR="${SKILL_DATA_DIR:-$WORK_DIR/data_skill}"           # skill load_dataset 使用的目录(软链接)
TAR_DIR="${TAR_DIR:-$WORK_DIR/tarballs}"                    # 存放官方 .tar.gz（便于手动 scp 上传）

CUDA_WHEEL_TAG="${CUDA_WHEEL_TAG:-cu124}"   # A100(sm_80) 可用 cu121 / cu124；torch>=2.4 均可
TORCH_VERSION="${TORCH_VERSION:-2.5.1}"
TORCHVISION_VERSION="${TORCHVISION_VERSION:-0.20.1}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
MCR2_COMMIT="78d3c45ed8e985c516d3c20c14cdd7f95e8a1126"
SKIP_ENV_SETUP="${SKIP_ENV_SETUP:-0}"

mkdir -p "$WORK_DIR" "$TAR_DIR" "$UPSTREAM_DATA_DIR/cifar10" "$UPSTREAM_DATA_DIR/cifar100" "$SKILL_DATA_DIR"

echo "============================================================"
echo "[0/6] 路径规划"
echo "  SKILL_REPO_DIR     = $SKILL_REPO_DIR"
echo "  WORK_DIR           = $WORK_DIR"
echo "  UPSTREAM_DIR       = $UPSTREAM_DIR"
echo "  UPSTREAM_DATA_DIR  = $UPSTREAM_DATA_DIR  (供上游 load_trainset(--data_dir) 使用)"
echo "  SKILL_DATA_DIR     = $SKILL_DATA_DIR     (供本 skill 的 load_dataset(root=...) 使用)"
echo "============================================================"

if [ "$SKIP_ENV_SETUP" != "1" ]; then
  echo "[1/6] 创建独立 Python 虚拟环境（Python 建议 3.10~3.12）"
  "$PYTHON_BIN" -m venv "$VENV_DIR"
  PY="$VENV_DIR/bin/python"
  "$PY" -m pip install --upgrade pip wheel

  echo "[2/6] 安装适配 A100(sm_80) 的现代 PyTorch (${TORCH_VERSION}+${CUDA_WHEEL_TAG})"
  # 千万不要 pip install -r 上游 requirements.txt（它把 torch==1.5.0 写死，没有 A100 sm_80 内核）
  "$PY" -m pip install \
    "torch==${TORCH_VERSION}" "torchvision==${TORCHVISION_VERSION}" \
    --index-url "https://download.pytorch.org/whl/${CUDA_WHEEL_TAG}"

  echo "[2b/6] 安装辅助依赖"
  # 注意：
  # - 装 progressbar2（提供可调用的 progressbar.progressbar），不要装 progressbar==2.5（会报 'module' object is not callable）
  # - 上游 train_func.py 导入 tqdm、cv2(opencv-python-headless)，cluster.py 在 sklearn 1.9 仍有 sparse_encode/check_symmetric，
  #   因此训练脚本 train_sup.py / train_selfsup.py 无需改动 sklearn 就能 import；我们不用上游已损坏的 evaluate.py/cluster.py 评估函数。
  "$PY" -m pip install numpy scipy "scikit-learn>=1.3" opencv-python-headless tqdm progressbar2 pillow matplotlib pytest
else
  # 优先使用显式传入的 PY，否则用当前激活环境的 python / python3
  PY="${PY:-$(command -v python || command -v python3)}"
  if [ ! -x "$PY" ]; then PY="$(command -v python3)"; fi
  echo "[1-2/6] 跳过环境安装，使用解释器：$PY"
  "$PY" -c "import torch, torchvision, sklearn, cv2, tqdm; print('torch=', torch.__version__, 'torchvision=', torchvision.__version__, 'sklearn=', sklearn.__version__)"
fi

echo "[3/6] 克隆官方 Ma-Lab-Berkeley/MCR2（固定 commit，源码保持原样不改）"
if [ ! -d "$UPSTREAM_DIR/.git" ]; then
  git clone https://github.com/Ma-Lab-Berkeley/MCR2.git "$UPSTREAM_DIR"
fi
git -C "$UPSTREAM_DIR" fetch --quiet origin || true
git -C "$UPSTREAM_DIR" checkout --quiet "$MCR2_COMMIT"
git -C "$UPSTREAM_DIR" status --short

echo "[4/6] 下载并校验官方 CIFAR-10 / CIFAR-100 压缩包（MD5 校验，若已存在且 MD5 正确则直接复用）"
C10_TGZ="$TAR_DIR/cifar-10-python.tar.gz"
C100_TGZ="$TAR_DIR/cifar-100-python.tar.gz"
C10_MD5="c58f30108f718f92721af3b95e74349a"
C100_MD5="eb9058c3a382ffc7106e4002c42a8d85"

fetch_verified () {
  local url="$1" out="$2" md5="$3"
  if [ -f "$out" ] && echo "$md5  $out" | md5sum -c --status; then
    echo "  已存在且 MD5 正确：$out"
    return 0
  fi
  echo "  下载 $url -> $out"
  curl -fL --retry 3 -o "$out" "$url"
  echo "$md5  $out" | md5sum -c -
}

fetch_verified "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz" "$C10_TGZ" "$C10_MD5"
fetch_verified "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz" "$C100_TGZ" "$C100_MD5"

# 解压到上游 train_func.load_trainset 期望的位置：
#   <UPSTREAM_DATA_DIR>/cifar10/cifar-10-batches-py/{data_batch_1..5,test_batch}
#   <UPSTREAM_DATA_DIR>/cifar100/cifar-100-python/{train,test}
if [ ! -f "$UPSTREAM_DATA_DIR/cifar10/cifar-10-batches-py/test_batch" ]; then
  tar -xzf "$C10_TGZ" -C "$UPSTREAM_DATA_DIR/cifar10"
fi
if [ ! -f "$UPSTREAM_DATA_DIR/cifar100/cifar-100-python/train" ]; then
  tar -xzf "$C100_TGZ" -C "$UPSTREAM_DATA_DIR/cifar100"
fi

# 给 skill load_dataset(root) 建立软链接（它查找 root/cifar-10-batches-py 和 root/cifar-100-python）
ln -sfn "$UPSTREAM_DATA_DIR/cifar10/cifar-10-batches-py" "$SKILL_DATA_DIR/cifar-10-batches-py"
ln -sfn "$UPSTREAM_DATA_DIR/cifar100/cifar-100-python" "$SKILL_DATA_DIR/cifar-100-python"

echo "[5/6] 预下载 Step 1 使用的 torchvision ResNet-18 ImageNet-1K 权重 (IMAGENET1K_V1, sha256=f37072fd...)"
# 权重文件地址：https://download.pytorch.org/models/resnet18-f37072fd.pth
# 保存位置由 TORCH_HOME 决定（默认 ~/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth）。
# 离线服务器可先手动下载该 URL，放到 $TORCH_HOME/hub/checkpoints/resnet18-f37072fd.pth 后再运行本步。
"$PY" - <<'PYCODE'
import hashlib, torch
from torchvision.models import ResNet18_Weights, resnet18
w = ResNet18_Weights.IMAGENET1K_V1
m = resnet18(weights=w)
expected = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
p = str(__import__("pathlib").Path(torch.hub.get_dir()) / "checkpoints" / "resnet18-f37072fd.pth")
h = hashlib.sha256(open(p, "rb").read()).hexdigest()
print("weights path:", p)
print("sha256 match torchvision ResNet18_Weights.IMAGENET1K_V1 (f37072fd...)?", h == expected)
assert h == expected, f"unexpected sha256 {h}"
PYCODE

echo "[6/6] 离线完整性 + A100 GPU + 两套数据接口 + 上游模块导入 自检"
UPSTREAM_DATA_DIR="$UPSTREAM_DATA_DIR" SKILL_DATA_DIR="$SKILL_DATA_DIR" UPSTREAM_DIR="$UPSTREAM_DIR" SKILL_REPO_DIR="$SKILL_REPO_DIR" "$PY" - <<'PYCODE'
import os, sys
import torch
from torchvision.datasets import CIFAR10, CIFAR100

up = os.environ["UPSTREAM_DATA_DIR"]
sk = os.environ["SKILL_DATA_DIR"]
mcr = os.environ["UPSTREAM_DIR"]
srepo = os.environ["SKILL_REPO_DIR"]

print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"GPU {i}: {p.name}, compute capability {p.major}.{p.minor}, VRAM {p.total_memory/1024**3:.1f} GB")

# torchvision download=True 在本地 _check_integrity() 通过时直接 return，不联网！
ds10_tr = CIFAR10(root=os.path.join(up, "cifar10"), train=True, download=True)
ds10_te = CIFAR10(root=os.path.join(up, "cifar10"), train=False, download=True)
ds100_tr = CIFAR100(root=os.path.join(up, "cifar100"), train=True, download=True)
ds100_te = CIFAR100(root=os.path.join(up, "cifar100"), train=False, download=True)
assert len(ds10_tr) == 50000 and len(ds10_te) == 10000
assert len(ds100_tr) == 50000 and len(ds100_te) == 10000
assert len(set(ds100_te.targets)) == 100  # CIFAR-100 测试集是 100 个细类！

# 上游模块导入（无需改 sklearn；不要调用 cluster.py/evaluate.py 里损坏的聚类评估函数）
sys.path.insert(0, mcr)
import train_func as tf
import loss as upstream_loss
import corrupt as upstream_corrupt
from architectures.resnet_cifar import ResNet18, ResNet18Control
print("Imported unmodified upstream train_func / loss / corrupt OK from:", mcr)

# skill 离线加载器检查
sys.path.insert(0, os.path.join(srepo, "skills", "zentropy-mcr2", "scripts"))
from train_model import load_dataset, CIFAR100_FINE_TO_COARSE
x10, yf10, yc10 = load_dataset("cifar10", sk, train=True, download=False)
x100, yf100, yc100 = load_dataset("cifar100", sk, train=False, download=False)
print("skill C10 train tensors:", tuple(x10.shape), "C100 test tensors:", tuple(x100.shape),
      "num unique C100 fine:", len(set(yf100.tolist())), "num unique C100 coarse:", len(set(yc100.tolist())))
assert tuple(x10.shape) == (50000, 3, 32, 32) and tuple(x100.shape) == (10000, 3, 32, 32)
assert len(set(yf100.tolist())) == 100 and len(set(yc100.tolist())) == 20

print("SELF-CHECK PASSED")
PYCODE

cat <<EOF

============================================================
准备完成！请将以下变量记好，供后续命令使用：
  export PY="$PY"
  export UPSTREAM_DIR="$UPSTREAM_DIR"
  export UPSTREAM_DATA_DIR="$UPSTREAM_DATA_DIR"
  export SKILL_DATA_DIR="$SKILL_DATA_DIR"
  export SKILL_REPO_DIR="$SKILL_REPO_DIR"
============================================================
EOF
