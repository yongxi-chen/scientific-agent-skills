#!/usr/bin/env bash
# =============================================================================
# A100 实验室离线服务器专用：一键整理代码 + 上游 MCR² + CIFAR-10/100 + ImageNet 权重 + Python 环境 + 自检
#
# 面向实验室规定设计（务必遵守）：
#   1) 绝不需要 sudo，绝不修改系统配置，所有重要数据都保存在 /home/用户名（$HOME）下；
#   2) 绝不在 A100 服务器上访问 GitHub、绝不要求服务器配置翻墙代理；
#      脚本开头会主动清除本进程里残留的 http_proxy/https_proxy/all_proxy 变量，防止 pip 去连不存在的代理；
#   3) 代码（skills/zentropy-mcr2 + a100_experiments）和上游 MCR²（commit 78d3c45...）以及 CIFAR-10
#      都在 GitHub 分支包内（本脚本可自动解压上传来的 .zip，也能直接识别已解压的文件夹）；
#      CIFAR-100 压缩包与 resnet18 权重只需在【你自己的电脑、未连校园 VPN、正常上网】时用浏览器下载，
#      随 scp 一起传到服务器 $HOME/a100_upload/ 目录下即可；
#   4) 所有关键文件都做官方 MD5 / SHA256 校验，并在自检里【禁止一切网络 socket 连接】，
#      确保上游 train_sup.py（它内部写死了 download=True）离线运行时也绝不会触发下载而卡死！
#
# 最简单用法（在 A100 服务器上执行，文件已传到 ~/a100_upload/）：
#   bash ~/a100_upload/setup_offline_a100.sh
#   或在代码目录里：
#   bash a100_experiments/setup_offline_a100.sh
#
# 三种装 Python 包的方式（通过环境变量 ENV_MODE 指定，默认 auto）：
#   - ENV_MODE=auto（默认）：先自动测试服务器能否直连国内镜像（清华/阿里）或 PyPI（不用代理）；
#       能连就在 $WORK_DIR/venv 建独立环境并从镜像安装（PyPI/镜像上的 torch==2.5.1 本身就是 cu124 CUDA 版！）；
#       如果连不上外网镜像，会给出中文提示让你改用下面两种纯离线方式之一。
#   - ENV_MODE=existing（或 SKIP_ENV_SETUP=1 PY=/你的/python路径）：
#       服务器已有 conda 或现成的 CUDA torch 环境时，直接用你指定的解释器，只检查/补齐本地已有的包。
#   - ENV_MODE=offline（纯断网兜底）：在你自己电脑（正常上网，不连校园 VPN）运行我们提供的
#       download_wheels_for_a100.py 下载好 Linux 版 wheel 目录（默认叫 wheelhouse）并上传到服务器，
#       然后执行：
#       ENV_MODE=offline WHEELHOUSE_DIR=$HOME/a100_upload/wheelhouse bash setup_offline_a100.sh
# =============================================================================
set -euo pipefail

# 清除可能残留的代理变量：实验室服务器不能用代理，带着错误的代理变量反而会导致 pip/git 超时或报错
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY || true

HERE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SKILL_REPO_DIR="${SKILL_REPO_DIR:-$HOME/zentropy_mcr2_ws}"
WORK_DIR="${WORK_DIR:-$HOME/mcr2_a100_work}"
UPSTREAM_DIR="${UPSTREAM_DIR:-$WORK_DIR/MCR2}"
UPSTREAM_DATA_DIR="${UPSTREAM_DATA_DIR:-$WORK_DIR/data_upstream}"
SKILL_DATA_DIR="${SKILL_DATA_DIR:-$WORK_DIR/data_skill}"
WEIGHTS_DIR="${WEIGHTS_DIR:-$WORK_DIR/weights}"
UNPACK_DIR="$WORK_DIR/offline_unpack"

ENV_MODE="${ENV_MODE:-auto}"
SKIP_ENV_SETUP="${SKIP_ENV_SETUP:-0}"
SKIP_PKG_INSTALL=0
if [ "$SKIP_ENV_SETUP" = "1" ]; then ENV_MODE="existing"; SKIP_PKG_INSTALL=1; fi

PYTHON_BIN="${PYTHON_BIN:-python3}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then PYTHON_BIN="python"; fi

ALLOW_NO_CUDA="${ALLOW_NO_CUDA:-0}"
MCR2_COMMIT="78d3c45ed8e985c516d3c20c14cdd7f95e8a1126"

echo "============================================================"
echo "A100 离线部署开始（不使用 sudo、不修改系统、不连 GitHub）"
echo "  SKILL_REPO_DIR     = $SKILL_REPO_DIR"
echo "  WORK_DIR           = $WORK_DIR"
echo "  UPSTREAM_DIR       = $UPSTREAM_DIR"
echo "  UPSTREAM_DATA_DIR  = $UPSTREAM_DATA_DIR"
echo "  SKILL_DATA_DIR     = $SKILL_DATA_DIR"
echo "  ENV_MODE           = $ENV_MODE"
echo "============================================================"

mkdir -p "$WORK_DIR" "$UPSTREAM_DATA_DIR/cifar10" "$UPSTREAM_DATA_DIR/cifar100" \
         "$SKILL_DATA_DIR" "$WEIGHTS_DIR" "$UNPACK_DIR"

# ---------------------------------------------------------------------------
# [0/6] 定位你上传的文件（支持：直接上传 .zip/.tar.gz/.pth，或上传在本地解压好的文件夹）
# ---------------------------------------------------------------------------
echo "[0/6] 寻找上传目录（默认 \$HOME/a100_upload，也可用 INCOMING_DIR 指定）"
DEFAULT_INCOME="$HOME/a100_upload"
INCOME_ARGS=()
if [ -n "${INCOMING_DIR:-}" ]; then INCOME_ARGS+=("$INCOMING_DIR"); fi
if [ -d "$DEFAULT_INCOME" ]; then INCOME_ARGS+=("$DEFAULT_INCOME"); fi
# 如果脚本本身是从解压好的代码树里运行的（HERE_DIR 是 a100_experiments），也只搜索这一层合理的目录，绝不往上搜到 / 根目录
if [ -f "$HERE_DIR/setup_offline_a100.sh" ] && [ "$HERE_DIR" != "/" ] && [ "$HERE_DIR" != "$HOME" ]; then
  INCOME_ARGS+=("$HERE_DIR")
fi
if [ -d "$WORK_DIR/offline_upload" ]; then INCOME_ARGS+=("$WORK_DIR/offline_upload"); fi

# 用 Python 跨平台查找文件（比 find 更适合处理中文名/括号名，同时避免重复路径）
DISCOVER_OUT="$("$PYTHON_BIN" - "$WORK_DIR/offline_sources.env" "$UNPACK_DIR" "${INCOME_ARGS[@]}" <<'PYEOF'
import glob, os, sys, zipfile
from pathlib import Path

env_path = Path(sys.argv[1])
unpack_root = Path(sys.argv[2])
raw_dirs = [Path(p).expanduser().resolve() for p in sys.argv[3:] if p and Path(p).expanduser().exists()]
# 去重同时保持顺序
search_dirs = list(dict.fromkeys(raw_dirs))

print("  搜索目录列表:")
for d in search_dirs:
    print("   -", d)

def safe_extract_zip(zpath: Path, target: Path):
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zpath) as z:
        base = target.resolve()
        for member in z.infolist():
            dest = (target / member.filename).resolve()
            if not str(dest).startswith(str(base) + os.sep) and dest != base:
                raise RuntimeError(f"压缩包含不安全路径: {member.filename}")
        z.extractall(target)

SKIP_DIRS = {".git", "__pycache__", "node_modules", ".cache", ".venv", "venv", "offline_data", "site-packages"}

def list_files_bounded(root: Path, max_depth: int = 3):
    """安全遍历，忽略无权限目录/隐藏目录，不抛异常。"""
    if not root.is_dir():
        return []
    out_files = []
    root_depth = len(root.parts)
    stack = [(root, 0)]
    while stack:
        cur, dep = stack.pop()
        try:
            entries = sorted(cur.iterdir(), key=lambda p: p.name)
        except OSError:
            continue
        for p in entries:
            if p.name.startswith("."):
                continue
            try:
                is_d = p.is_dir()
                is_f = p.is_file()
            except OSError:
                continue
            if is_d:
                if dep + 1 <= max_depth and p.name not in SKIP_DIRS:
                    stack.append((p, dep + 1))
            elif is_f:
                out_files.append(p)
    return out_files

# 1) 先解压名字里带 scientific-agent-skills 或 a100-offline 的 zip 到统一解包目录
extracted_markers = []
zip_candidates = []
for d in search_dirs:
    for zp in list_files_bounded(d, max_depth=2):
        if zp.suffix.lower() == ".zip":
            zip_candidates.append(zp)
zip_candidates = list(dict.fromkeys(zip_candidates))

for zp in zip_candidates:
    name = zp.name.lower()
    if ("scientific-agent-skills" in name) or ("a100" in name and "wheel" not in name and "cifar" not in name):
        # 避免解压 wheelhouse.zip（那个直接让用户指定目录）
        sub_target = unpack_root / (zp.stem[:80])
        marker = sub_target / ".extract_done"
        if not marker.exists():
            print(f"  正在用 Python 自带 zipfile 解压代码包: {zp.name} -> {sub_target}", flush=True)
            safe_extract_zip(zp, sub_target)
            marker.write_text("ok", encoding="utf-8")
        extracted_markers.append(sub_target)

# 2) 在所有搜索目录 + 解压目录（浅层 2 层即可）里找包含 skills/zentropy-mcr2 和 a100_experiments 的代码根目录
scan_roots = list(dict.fromkeys(search_dirs + extracted_markers))
code_roots = []

def looks_like_code_root(r: Path) -> bool:
    return (r / "skills" / "zentropy-mcr2" / "scripts" / "hierarchy.py").is_file() and (r / "a100_experiments").is_dir()

for sr in scan_roots:
    if not sr.is_dir():
        continue
    cands = [sr]
    # 收集所有最多 2 层的子目录作为候选根（浅层遍历，快且安全）
    subdirs = []
    try:
        l1 = [p for p in sr.iterdir() if p.is_dir() and not p.name.startswith(".")]
    except OSError:
        l1 = []
    subdirs.extend(l1)
    for d1 in l1:
        try:
            for p in d1.iterdir():
                if p.is_dir() and not p.name.startswith("."):
                    subdirs.append(p)
        except OSError:
            pass
    cands.extend(subdirs)
    for r in cands:
        if looks_like_code_root(r):
            code_roots.append(r)
code_roots = list(dict.fromkeys(code_roots))

# 统一收集一次全部搜索目录下（最多 4 层）的文件路径，下面按类型挑，避免反复遍历
ALL_SEEN_FILES = []
for sr in search_dirs:
    ALL_SEEN_FILES.extend(list_files_bounded(sr, max_depth=4))

# 3) 找 CIFAR-100 tarball 或已经解压好的目录/文件
c100_tgz = None
c100_dir = None
for p in ALL_SEEN_FILES:
    nm = p.name
    if (nm.startswith("cifar-100-python") and nm.endswith(".tar.gz")) or (nm.startswith("cifar-100") and nm.endswith(".tgz")):
        c100_tgz = p
        break
if c100_tgz is None:
    seen_d100 = []
    for p in ALL_SEEN_FILES:
        if p.name == "train" and (p.parent / "test").is_file():
            d = p.parent
            if d.name == "cifar-100-python":
                seen_d100.append(d)
    c100_dir = seen_d100[0] if seen_d100 else None

# 4) 找 resnet18-f37072fd.pth（允许浏览器自动加 "(1)" 后缀）
pth_file = None
for p in ALL_SEEN_FILES:
    if p.suffix == ".pth" and ("f37072fd" in p.name or p.name.startswith("resnet18")):
        pth_file = p
        break

# 5) 找用户若手动下载的 cifar-10 tarball（一般内置已有，用不上也可）
c10_tarball = None
for p in ALL_SEEN_FILES:
    if p.name.startswith("cifar-10-python") and p.name.endswith(".tar.gz"):
        c10_tarball = p
        break

# 6) 找离线 wheelhouse（如果用户上传了文件夹）
wh_dir = None
for sr in search_dirs:
    for cand in [sr / "wheelhouse"] + [sr / n for n in ("offline_wheels",) if (sr / n).is_dir()]:
        if cand.is_dir() and any(cand.glob("*.whl")):
            wh_dir = cand
            break
    if wh_dir is not None:
        break

out = {
    "FOUND_CODE_ROOT": str(code_roots[0]) if code_roots else "",
    "FOUND_C100_TGZ": str(c100_tgz) if c100_tgz else "",
    "FOUND_C100_DIR": str(c100_dir) if c100_dir else "",
    "FOUND_PTH": str(pth_file) if pth_file else "",
    "FOUND_C10_TGZ": str(c10_tarball) if c10_tarball else "",
    "FOUND_WHEELHOUSE": str(wh_dir) if wh_dir else "",
}
with open(env_path, "w", encoding="utf-8") as f:
    for k, v in out.items():
        f.write(f"{k}='{v}'\n")
for k, v in out.items():
    print(f"  发现 {k} = {v or '(未在默认位置找到)'}")
PYEOF
)" || { echo "查找上传文件时出错，请把上面信息发给助手。"; exit 1; }
echo "$DISCOVER_OUT" | tail -n 18
source "$WORK_DIR/offline_sources.env"

# ---------------------------------------------------------------------------
# [1/6] 摆放代码（skill 与 a100_experiments 保持兄弟目录关系）
# ---------------------------------------------------------------------------
echo "[1/6] 摆放 skill + a100_experiments 代码到 $SKILL_REPO_DIR"
CODE_SRC="${CODE_ROOT_OVERRIDE:-${FOUND_CODE_ROOT}}"
if [ -z "$CODE_SRC" ] && [ -f "$HERE_DIR/../skills/zentropy-mcr2/scripts/hierarchy.py" ] && [ -d "$HERE_DIR/../a100_experiments" ]; then
  # 脚本本身就在完整代码目录树里运行
  CAND="$(cd "$HERE_DIR/.." && pwd)"
  if [ "$CAND" != "$SKILL_REPO_DIR" ]; then CODE_SRC="$CAND"; fi
fi

if [ -n "$CODE_SRC" ] && [ -d "$CODE_SRC/skills/zentropy-mcr2" ]; then
  mkdir -p "$SKILL_REPO_DIR/skills" "$SKILL_REPO_DIR/a100_experiments"
  # 复制代码（保持完整目录树含 offline_data 与 offline_assets，排除缓存目录）
  tar --exclude='__pycache__' --exclude='*.pyc' -cf - -C "$CODE_SRC/skills" . \
    | tar -xf - -C "$SKILL_REPO_DIR/skills"
  tar --exclude='__pycache__' --exclude='*.pyc' -cf - -C "$CODE_SRC/a100_experiments" . \
    | tar -xf - -C "$SKILL_REPO_DIR/a100_experiments"
elif [ "$HERE_DIR" != "$SKILL_REPO_DIR/a100_experiments" ] && [ -d "$HERE_DIR" ] && [ -d "$(cd "$HERE_DIR/../skills/zentropy-mcr2" 2>/dev/null || echo /nonexistent)" ]; then
  SK_PARENT="$(cd "$HERE_DIR/.." && pwd)"
  mkdir -p "$SKILL_REPO_DIR/skills" "$SKILL_REPO_DIR/a100_experiments"
  tar --exclude='__pycache__' --exclude='*.pyc' -cf - -C "$SK_PARENT/skills" . | tar -xf - -C "$SKILL_REPO_DIR/skills"
  tar --exclude='__pycache__' --exclude='*.pyc' -cf - -C "$HERE_DIR" . | tar -xf - -C "$SKILL_REPO_DIR/a100_experiments"
fi

if [ ! -f "$SKILL_REPO_DIR/skills/zentropy-mcr2/scripts/hierarchy.py" ] || [ ! -d "$SKILL_REPO_DIR/a100_experiments" ]; then
  echo "[错误] 还没找到完整的 skill 代码目录（$SKILL_REPO_DIR/skills/zentropy-mcr2/scripts/hierarchy.py 不存在）。"
  echo "请确认你已经把从 GitHub 下载的仓库 zip（scientific-agent-skills-...zip）上传到服务器的 ~/a100_upload/，"
  echo "或者用 INCOMING_DIR=... 指定上传所在目录，或用 CODE_ROOT_OVERRIDE=代码根目录 指定。"
  exit 1
fi
echo "  OK: 代码已就位：$SKILL_REPO_DIR"

# ---------------------------------------------------------------------------
# [2/6] 离线准备未修改的上游 MCR²（commit 78d3c45...）到 $UPSTREAM_DIR
# ---------------------------------------------------------------------------
echo "[2/6] 准备官方上游 Ma-Lab-Berkeley/MCR2（固定 commit $MCR2_COMMIT）到 $UPSTREAM_DIR"
OFF_ASSETS_DIR="$SKILL_REPO_DIR/a100_experiments/offline_assets"
BUNDLE_FILE="$OFF_ASSETS_DIR/mcr2_78d3c45.bundle"
SRC_TGZ="$OFF_ASSETS_DIR/MCR2_src_78d3c45.tar.gz"

if [ -f "$UPSTREAM_DIR/train_sup.py" ] && { [ -d "$UPSTREAM_DIR/.git" ] || [ -f "$UPSTREAM_DIR/loss.py" ]; }; then
  echo "  $UPSTREAM_DIR 已经存在源码，直接复用（不访问 GitHub）。"
else
  mkdir -p "$(dirname "$UPSTREAM_DIR")"
  if command -v git >/dev/null 2>&1 && [ -f "$BUNDLE_FILE" ]; then
    TMP_MCR="$WORK_DIR/.mcr2_clone_tmp_$$"
    rm -rf "$TMP_MCR"
    echo "  从本地 git bundle 离线克隆（不访问任何网络）：$BUNDLE_FILE"
    git clone --quiet "$BUNDLE_FILE" "$TMP_MCR"
    git -C "$TMP_MCR" checkout --quiet "$MCR2_COMMIT"
    if [ -e "$UPSTREAM_DIR" ]; then mv "$UPSTREAM_DIR" "$UPSTREAM_DIR.backup.$$"; fi
    mv "$TMP_MCR" "$UPSTREAM_DIR"
  elif [ -f "$SRC_TGZ" ]; then
    echo "  本机没有 git 命令或 bundle 不在默认位置，改用离线源码包解压：$SRC_TGZ"
    TMP_MCR="$WORK_DIR/.mcr2_src_tmp_$$"
    rm -rf "$TMP_MCR"
    mkdir -p "$TMP_MCR"
    tar -xzf "$SRC_TGZ" -C "$TMP_MCR"
    if [ -e "$UPSTREAM_DIR" ]; then mv "$UPSTREAM_DIR" "$UPSTREAM_DIR.backup.$$"; fi
    mv "$TMP_MCR" "$UPSTREAM_DIR"
  else
    # 如果用户代码在别处，直接找 UPSTREAM_INFO / bundle
    FOUND_B="$(ls "$HERE_DIR/offline_assets/mcr2_78d3c45.bundle" 2>/dev/null || true)"
    if [ -n "$FOUND_B" ] && command -v git >/dev/null 2>&1; then
      rm -rf "$UPSTREAM_DIR"
      git clone --quiet "$FOUND_B" "$UPSTREAM_DIR"
      git -C "$UPSTREAM_DIR" checkout --quiet "$MCR2_COMMIT"
    else
      echo "[错误] 没找到 offline_assets/mcr2_78d3c45.bundle，请确认代码包解压完整。"
      exit 1
    fi
  fi
fi

if [ -d "$UPSTREAM_DIR/.git" ] && command -v git >/dev/null 2>&1; then
  HEAD_NOW="$(git -C "$UPSTREAM_DIR" rev-parse HEAD)"
  echo "  git rev-parse HEAD = $HEAD_NOW"
  if [ "$HEAD_NOW" != "$MCR2_COMMIT" ]; then
    echo "  [警告] 上游 HEAD 与固定 commit 不同，切回固定 commit（本地切换，不 fetch）..."
    git -C "$UPSTREAM_DIR" checkout --quiet "$MCR2_COMMIT"
  fi
  DIRTY_UP="$(git -C "$UPSTREAM_DIR" status --short)"
  if [ -n "$DIRTY_UP" ]; then
    echo "  [错误] 上游源码目录有本地改动（严禁改上游源码）："
    echo "$DIRTY_UP"
    exit 1
  fi
else
  [ -f "$UPSTREAM_DIR/train_sup.py" ] || { echo "[错误] $UPSTREAM_DIR 下没有 train_sup.py"; exit 1; }
  echo "  提示：本环境未启用 git 目录信息，但 train_sup.py 等源码文件已就位且脚本绝不修改它们。"
fi

# ---------------------------------------------------------------------------
# [3/6] 离线准备 CIFAR-10 和 CIFAR-100（严格按官方 MD5 校验）
# ---------------------------------------------------------------------------
echo "[3/6] 准备 CIFAR-10 / CIFAR-100 到上游目录 $UPSTREAM_DATA_DIR（建立 skill 软链接到 $SKILL_DATA_DIR）"

# CIFAR-10：优先用离线包自带的已验明 MD5 的官方批次文件，省掉用户额外下载
BUNDLED_C10="$SKILL_REPO_DIR/a100_experiments/offline_data/cifar10/cifar-10-batches-py"
if [ -f "$HERE_DIR/offline_data/cifar10/cifar-10-batches-py/test_batch" ]; then
  BUNDLED_C10="$HERE_DIR/offline_data/cifar10/cifar-10-batches-py"
fi

mkdir -p "$UPSTREAM_DATA_DIR/cifar10/cifar-10-batches-py"
if [ -f "$BUNDLED_C10/data_batch_1" ] && [ -f "$BUNDLED_C10/test_batch" ]; then
  for f in data_batch_1 data_batch_2 data_batch_3 data_batch_4 data_batch_5 test_batch batches.meta; do
    cp -f "$BUNDLED_C10/$f" "$UPSTREAM_DATA_DIR/cifar10/cifar-10-batches-py/$f"
  done
  echo "  已从离线代码包复制 CIFAR-10 官方批次文件（无需网络）。"
elif [ -n "${FOUND_C10_TGZ:-}" ] && [ -f "$FOUND_C10_TGZ" ]; then
  TGZ_MD5="$(md5sum "$FOUND_C10_TGZ" 2>/dev/null | awk '{print $1}' || true)"
  "$PYTHON_BIN" - "$FOUND_C10_TGZ" "$UPSTREAM_DATA_DIR/cifar10" <<'PYEOF'
import hashlib, sys, tarfile
tgz, dest = sys.argv[1], sys.argv[2]
md5 = hashlib.md5(open(tgz, "rb").read()).hexdigest()
assert md5 == "c58f30108f718f92721af3b95e74349a", f"CIFAR-10 tar.gz MD5 不对: {md5}"
with tarfile.open(tgz, "r:gz") as tf:
    tf.extractall(dest)
print("  已从上传的 cifar-10-python.tar.gz 解压（MD5 校验通过）。")
PYEOF
else
  echo "  [检查] 未在离线代码包内找到 CIFAR-10，稍后做 MD5 自检确认已有文件是否可用。"
fi

# CIFAR-100：优先从上传的 cifar-100-python.tar.gz 解压并校验 MD5
C100_DST="$UPSTREAM_DATA_DIR/cifar100/cifar-100-python"
mkdir -p "$C100_DST"
C100_SRC_TO_COPY=""
# 如果目标位置已经放好且全部 MD5 通过，则不重复解压（方便失败后重跑）
if [ -f "$C100_DST/train" ] && [ -f "$C100_DST/test" ] && [ -f "$C100_DST/meta" ]; then
  if "$PYTHON_BIN" - "$C100_DST" <<'PYEOF'
import hashlib, sys
from pathlib import Path
d = Path(sys.argv[1])
exp = {"train": "16019d7e3df5f24257cddd939b257f8d", "test": "f0ef6b0ae62326f3e7ffdfab6717acfc", "meta": "7973b15100ade9c7d40fb424638fde48"}
ok = all((d / k).is_file() and hashlib.md5((d / k).read_bytes()).hexdigest() == v for k, v in exp.items())
sys.exit(0 if ok else 1)
PYEOF
  then
    echo "  $C100_DST 中 train/test/meta 官方 MD5 已全部正确，直接复用（跳过解压）。"
    FOUND_C100_TGZ=""
    FOUND_C100_DIR=""
  fi
fi
if [ -n "${FOUND_C100_TGZ:-}" ] && [ -f "$FOUND_C100_TGZ" ]; then
  echo "  正在校验 CIFAR-100 压缩包官方 MD5（文件约 169MB，请稍等几秒）: $FOUND_C100_TGZ"
  "$PYTHON_BIN" - "$FOUND_C100_TGZ" "$WORK_DIR/offline_unpack/c100_from_tgz" <<'PYEOF'
import hashlib, sys, tarfile
from pathlib import Path

tgz = Path(sys.argv[1])
out = Path(sys.argv[2])
h = hashlib.md5()
with open(tgz, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
md5 = h.hexdigest()
expected = "eb9058c3a382ffc7106e4002c42a8d85"
if md5 != expected:
    print(f"\n[错误] 你上传的 cifar-100-python.tar.gz MD5 不对！\n  实测: {md5}\n  正确: {expected}")
    print("原因通常是浏览器还没下载完或中途断了。请回到能上网的电脑重新完整下载该 169MB 文件后再上传！\n")
    sys.exit(2)

out.mkdir(parents=True, exist_ok=True)
with tarfile.open(tgz, "r:gz") as tf:
    # 安全检查路径
    base = out.resolve()
    for m in tf.getmembers():
        p = (out / m.name).resolve()
        if not str(p).startswith(str(base)):
            raise RuntimeError("压缩包包含不安全路径: " + m.name)
    tf.extractall(out)
print("  CIFAR-100 tar.gz MD5 校验通过！解压完成。")
PYEOF
  C100_SRC_TO_COPY="$WORK_DIR/offline_unpack/c100_from_tgz/cifar-100-python"
elif [ -n "${FOUND_C100_DIR:-}" ] && [ -d "$FOUND_C100_DIR" ]; then
  echo "  使用你上传目录里已解压的 CIFAR-100 文件夹（将逐个核对 train/test/meta 官方 MD5）: $FOUND_C100_DIR"
  C100_SRC_TO_COPY="$FOUND_C100_DIR"
fi

if [ -n "$C100_SRC_TO_COPY" ] && [ -d "$C100_SRC_TO_COPY" ]; then
  cp -f "$C100_SRC_TO_COPY/train" "$C100_SRC_TO_COPY/test" "$C100_DST/"
  [ -f "$C100_SRC_TO_COPY/meta" ] && cp -f "$C100_SRC_TO_COPY/meta" "$C100_DST/"
  [ -f "$C100_SRC_TO_COPY/file.txt~" ] && cp -f "$C100_SRC_TO_COPY/file.txt~" "$C100_DST/" || true
fi

# 建立 skill 数据软链接（指向真实数据，不复制第二份）
ln -sfn "$UPSTREAM_DATA_DIR/cifar10/cifar-10-batches-py" "$SKILL_DATA_DIR/cifar-10-batches-py"
ln -sfn "$UPSTREAM_DATA_DIR/cifar100/cifar-100-python" "$SKILL_DATA_DIR/cifar-100-python"

echo "  正在核对 CIFAR-10 / CIFAR-100 内部数据文件的官方 MD5..."
"$PYTHON_BIN" - "$UPSTREAM_DATA_DIR" <<'PYEOF'
import hashlib, sys
from pathlib import Path

up = Path(sys.argv[1])
checks = [
    ("cifar10/cifar-10-batches-py/data_batch_1", "c99cafc152244af753f735de768cd75f"),
    ("cifar10/cifar-10-batches-py/data_batch_2", "d4bba439e000b95fd0a9bffe97cbabec"),
    ("cifar10/cifar-10-batches-py/data_batch_3", "54ebc095f3ab1f0389bbae665268c751"),
    ("cifar10/cifar-10-batches-py/data_batch_4", "634d18415352ddfa80567beed471001a"),
    ("cifar10/cifar-10-batches-py/data_batch_5", "482c414d41f54cd18b22e5b47cb7c3cb"),
    ("cifar10/cifar-10-batches-py/test_batch",   "40351d587109b95175f43aff81a1287e"),
    ("cifar10/cifar-10-batches-py/batches.meta", "5ff9c542aee3614f3951f8cda6e48888"),
    ("cifar100/cifar-100-python/train", "16019d7e3df5f24257cddd939b257f8d"),
    ("cifar100/cifar-100-python/test",  "f0ef6b0ae62326f3e7ffdfab6717acfc"),
    ("cifar100/cifar-100-python/meta",  "7973b15100ade9c7d40fb424638fde48"),
]
bad = []
for rel, exp in checks:
    p = up / rel
    if not p.is_file():
        bad.append((rel, "文件不存在！"))
        print(f"  [缺失] {rel}")
        continue
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    m = h.hexdigest()
    if m != exp:
        bad.append((rel, m))
        print(f"  [MD5不符] {rel}: 实测 {m} != 官方 {exp}")
    else:
        print(f"  [OK] {rel}")
if bad:
    print("\n[错误] 上面列出的 CIFAR 文件缺失或 MD5 不匹配！")
    if any("cifar100" in x[0] for x in bad):
        print("CIFAR-100 缺失或损坏：请在【你自己电脑（未连校园 VPN、开代理/正常上网）】用浏览器下载：")
        print("  1) 上海交通大学数据镜像（国内快）：https://scidata.sjtu.edu.cn/api/records/xk2s3-v1e12/files/cifar-100-python.tar.gz/content")
        print("  2) 官方地址：https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz")
        print("  保存为文件名 cifar-100-python.tar.gz（169,001,437 字节），放进 a100_upload 文件夹重新上传即可。")
    sys.exit(2)
print("  CIFAR-10 与 CIFAR-100 全部官方 MD5 校验通过！")
PYEOF

# ---------------------------------------------------------------------------
# [4/6] 摆放 ResNet-18 ImageNet 权重（校验官方 sha256）并放好 torch 缓存位置
# ---------------------------------------------------------------------------
echo "[4/6] 准备 ImageNet-1K ResNet-18 权重 (resnet18-f37072fd.pth)"
PTH_SRC="${PTH_PATH_OVERRIDE:-${FOUND_PTH}}"
if [ -z "$PTH_SRC" ] && [ -f "$WORK_DIR/weights/resnet18-f37072fd.pth" ]; then
  PTH_SRC="$WORK_DIR/weights/resnet18-f37072fd.pth"
fi
if [ -z "$PTH_SRC" ] || [ ! -f "$PTH_SRC" ]; then
  echo "[错误] 没找到 resnet18-f37072fd.pth（在搜索目录中找 *.pth 没找到）。"
  echo "请在你自己的电脑浏览器（正常上网/开代理、未连校园 VPN）下载下面任意一个链接："
  echo "  1) https://download.pytorch.org/models/resnet18-f37072fd.pth"
  echo "  2) https://github.com/yirenyinjiuzui/cs5495-Xai/releases/download/research-assets-v1/resnet18-f37072fd.pth"
  echo "下载后文件大小应是 46,830,571 字节（约 44.7 MiB / 46.8 MB），上传到服务器的 ~/a100_upload/ 目录。"
  exit 1
fi

WEIGHTS_FINAL="$WEIGHTS_DIR/resnet18-f37072fd.pth"
cp -f "$PTH_SRC" "$WEIGHTS_FINAL"
"$PYTHON_BIN" - "$WEIGHTS_FINAL" <<'PYEOF'
import hashlib, sys
p = sys.argv[1]
h = hashlib.sha256()
with open(p, "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
got = h.hexdigest()
exp = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
if got != exp:
    print(f"\n[错误] ResNet-18 权重文件 sha256 不对！\n  实测: {got}\n  正确: {exp}")
    print("说明权重文件下载不完整或被损坏，请在能上网的电脑重新下载（46,830,571 字节）再上传。\n")
    sys.exit(2)
print("  resnet18-f37072fd.pth SHA256 校验通过！路径:", p)
PYEOF

# 同时放到 torch 默认缓存目录（~/.cache 在 /home/用户名 内，不违反规定）和自定义 TORCH_HOME，双保险
export TORCH_HOME="${TORCH_HOME:-$WORK_DIR/torch_cache}"
mkdir -p "$TORCH_HOME/hub/checkpoints" "$HOME/.cache/torch/hub/checkpoints"
ln -sfn "$WEIGHTS_FINAL" "$TORCH_HOME/hub/checkpoints/resnet18-f37072fd.pth"
ln -sfn "$WEIGHTS_FINAL" "$HOME/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth"

# ---------------------------------------------------------------------------
# [5/6] 准备 Python 环境（不碰 sudo、不碰 GitHub、不装上游 torch==1.5）
# ---------------------------------------------------------------------------
PURE_WHL_DIR="$SKILL_REPO_DIR/a100_experiments/offline_wheels_pure"
if [ ! -d "$PURE_WHL_DIR" ] && [ -d "$HERE_DIR/offline_wheels_pure" ]; then
  PURE_WHL_DIR="$HERE_DIR/offline_wheels_pure"
fi
VENV_DIR="${VENV_DIR:-$WORK_DIR/venv}"

# 找服务器上不依赖代理能直连的 PyPI 镜像（清华 -> 阿里 -> PyPI 官方）
probe_mirrors_py () {
"$PYTHON_BIN" - <<'PYEOF'
import urllib.request
cands = [
    "https://pypi.tuna.tsinghua.edu.cn/simple",
    "https://mirrors.aliyun.com/pypi/simple",
    "https://pypi.org/simple",
]
for m in cands:
    u = m.rstrip("/") + "/torch/"
    try:
        req = urllib.request.Request(u, headers={"User-Agent": "pip/24.0"})
        with urllib.request.urlopen(req, timeout=7) as r:
            if r.status == 200:
                print("MIRROR_OK=" + m)
                raise SystemExit(0)
    except SystemExit:
        raise
    except Exception as e:
        print(f"  [探测] 直连 {m} 不可达（{type(e).__name__}），继续测下一个...", file=__import__("sys").stderr, flush=True)
print("MIRROR_OK=")
PYEOF
}

# 自动决定 torch 版本：优先用用户显式变量；否则看 nvidia-smi 右上角 CUDA Version
choose_torch_versions_py () {
"${1:-$PYTHON_BIN}" - <<'PYEOF'
import os, subprocess
tv = os.environ.get("TORCH_VERSION", "")
vv = os.environ.get("TORCHVISION_VERSION", "")
if tv and vv:
    print(f"{tv}|{vv}")
    raise SystemExit(0)
cuda_mm = None
try:
    s = subprocess.check_output(["nvidia-smi"], stderr=subprocess.DEVNULL, text=True, timeout=10)
    import re
    m = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", s)
    if m:
        cuda_mm = (int(m.group(1)), int(m.group(2)))
except Exception:
    pass
import sys
py_minor = sys.version_info[1]
if sys.version_info >= (3, 13):
    # torch 2.5.1 / torchvision 0.20.1 和 torch 2.4.1 都没有 cp313 wheel；torch 2.6.0 + torchvision 0.21.0 在 PyPI/镜像是 cu124 版
    print("2.6.0|0.21.0")
elif py_minor == 8 or (cuda_mm is not None and cuda_mm[0] == 12 and cuda_mm[1] < 4):
    print("2.4.1|0.19.1")
else:
    print("2.5.1|0.20.1")
PYEOF
}

# 给虚拟环境（或刚用 --without-pip 建出的半残环境）离线确保 pip 可用且为新版 24.3.1（不需要 sudo）
ensure_pip_in_venv_py () {
  local PYV="$1"
  if ! "$PYV" -m pip --version >/dev/null 2>&1; then
    echo "  虚拟环境中还没有 pip，使用本地内置 pip-24.3.1 离线轮子引导安装..."
    local PIP_WHL
    PIP_WHL="$(ls "$PURE_WHL_DIR"/pip-*.whl | head -n 1)"
    PYTHONPATH="$PIP_WHL" "$PYV" -m pip install --no-index --find-links "$PURE_WHL_DIR" pip
  fi
  "$PYV" -m pip install --no-index --find-links "$PURE_WHL_DIR" --upgrade pip || true
}

# 当系统 python3 过新（如 3.14）时，自动找本机已有的 Python 3.13~3.10 来建虚拟环境，避免没有对应 torch wheel
find_compatible_venv_base_py () {
  local cur_minor
  cur_minor="$("$PYTHON_BIN" -c 'import sys; print(sys.version_info[1] if sys.version_info[0]==3 else 99)' 2>/dev/null || echo 99)"
  if [ "$cur_minor" -lt 14 ] 2>/dev/null; then
    echo "$PYTHON_BIN"; return 0
  fi
  local c
  for c in python3.13 python3.12 python3.11 python3.10; do
    if command -v "$c" >/dev/null 2>&1; then command -v "$c"; return 0; fi
    if [ -x "/usr/bin/$c" ]; then echo "/usr/bin/$c"; return 0; fi
  done
  echo "$PYTHON_BIN"
}

install_pkgs_online () {
  local PYEXE="$1" MIRROR="$2"
  local TVV VVV TV
  TV="$(choose_torch_versions_py "$PYEXE")"
  TVV="${TV%%|*}"; VVV="${TV##*|}"
  echo "  使用镜像 $MIRROR 安装 torch==${TVV} torchvision==${VVV}（A100 sm_80 支持）及辅助包..."
  # 尝试升级 pip（失败不致命，使用 || 兜底）
  "$PYEXE" -m pip install -i "$MIRROR" --timeout 25 --retries 2 --upgrade pip wheel || echo "  [提示] pip 自升级跳过，继续装包"
  "$PYEXE" -m pip install -i "$MIRROR" --timeout 30 --retries 2 \
    "torch==${TVV}" "torchvision==${VVV}" \
    numpy scipy "scikit-learn>=1.3" opencv-python-headless tqdm progressbar2 pillow
}

if [ "$ENV_MODE" = "existing" ]; then
  PY="${PY:-$(command -v python || command -v python3)}"
  echo "[5/6] 使用现有 Python 环境（PY=$PY）..."
  # 只检查“缺什么模块”，已经装好的 numpy/torch 等一律不强制升级，绝不破坏你 conda 环境里已有的版本搭配！
  find_missing_pkgs_py () {
    "$1" - <<'PYEOF'
import importlib
mapping = [
    ("numpy", "numpy"),
    ("scipy", "scipy"),
    ("sklearn", "scikit-learn"),
    ("cv2", "opencv-python-headless"),
    ("tqdm", "tqdm"),
    ("PIL", "pillow"),
]
need = []
for mod, pkg in mapping:
    try:
        importlib.import_module(mod)
    except Exception:
        need.append(pkg)
try:
    import progressbar
    if not hasattr(progressbar, "progressbar"):
        need.append("progressbar2")
except Exception:
    need.append("progressbar2")
print(" ".join(dict.fromkeys(need)))
PYEOF
  }
  MISS_PKGS="$(find_missing_pkgs_py "$PY")"
  HAS_TORCH=1
  "$PY" -c "import torch, torchvision" 2>/dev/null || HAS_TORCH=0

  if [ "$SKIP_PKG_INSTALL" = "1" ]; then
    echo "  SKIP_ENV_SETUP=1：按你的要求跳过所有 pip 安装步骤（仅直接做自检）。"
  else
    # 1) 缺的 progressbar2 / tqdm 优先从本地 offline_wheels_pure 离线补装（完全不联网！）
    if [ -n "$MISS_PKGS" ]; then
      echo "  当前环境缺少的小工具包：$MISS_PKGS（将只安装缺失项，不动已有包版本）"
      if ! ( cd "$PURE_WHL_DIR" && "$PY" -m pip install --no-index --find-links "$PURE_WHL_DIR" progressbar2 python-utils tqdm ); then
        "$PY" -m pip install --no-index --find-links "$PURE_WHL_DIR" progressbar2 python-utils tqdm 2>/dev/null \
          || "$PY" -m pip install --user --no-index --find-links "$PURE_WHL_DIR" progressbar2 python-utils tqdm 2>/dev/null || true
      fi
      MISS_PKGS="$(find_missing_pkgs_py "$PY")"
    fi
    # 2) 如果还缺 numpy/scipy/sklearn/cv2/pillow 等，或者连 torch/torchvision 都缺：先试离线 wheelhouse，再试国内镜像直连
    if [ -n "$MISS_PKGS" ] || [ "$HAS_TORCH" = "0" ]; then
      # 先试试用户有没有传离线 wheelhouse 目录
      WH_TRY="${WHEELHOUSE_DIR:-${FOUND_WHEELHOUSE:-}}"
      if [ -n "$WH_TRY" ] && [ -d "$WH_TRY" ]; then
        echo "  先从离线 wheelhouse ($WH_TRY) 离线尝试补齐缺失包..."
        if [ -n "$MISS_PKGS" ]; then
          "$PY" -m pip install --no-index --find-links "$WH_TRY" $MISS_PKGS \
            || "$PY" -m pip install --user --no-index --find-links "$WH_TRY" $MISS_PKGS || true
        fi
        if [ "$HAS_TORCH" = "0" ]; then
          TV_OFF="$("$PY" - "$WH_TRY" <<'PYEOF'
import sys
from pathlib import Path
wh = Path(sys.argv[1])
py_m, py_n = sys.version_info[0], sys.version_info[1]
allowed = {f"cp{py_m}{py_n}", f"cp{py_m}{py_n}t", f"py{py_m}", f"py{py_m}{py_n}", f"py{py_m}{py_n}t"}
def vers(prefix):
    out = []
    for w in wh.glob(f"{prefix}-*.whl"):
        parts = w.name[:-4].split("-")
        if len(parts) < 3 or parts[0] != prefix:
            continue
        py_tags = set(parts[2].split("."))
        if py_tags & allowed:
            out.append(parts[1])
    return sorted(set(out))
print(" ".join(vers("torch")) + "|" + " ".join(vers("torchvision")))
PYEOF
)"
          T_FROM_OFF="${TV_OFF%%|*}"
          TVI_FROM_OFF="${TV_OFF##*|}"
          if [ -n "$T_FROM_OFF" ] && [ -n "$TVI_FROM_OFF" ]; then
            set -- $T_FROM_OFF
            t_one="$1"; set -- $TVI_FROM_OFF; tv_one="$1"
            "$PY" -m pip install --no-index --find-links "$WH_TRY" "torch==$t_one" "torchvision==$tv_one" \
              || "$PY" -m pip install --user --no-index --find-links "$WH_TRY" "torch==$t_one" "torchvision==$tv_one" || true
          fi
          "$PY" -c "import torch, torchvision" 2>/dev/null && HAS_TORCH=1
        fi
        MISS_PKGS="$(find_missing_pkgs_py "$PY")"
      fi
    fi
    if [ -n "$MISS_PKGS" ] || [ "$HAS_TORCH" = "0" ]; then
      echo "  仍有缺失项，尝试检测服务器能否直连国内 PyPI 镜像补齐..."
      M_OUT="$(probe_mirrors_py 2>/dev/null || true)"
      M_VAL="$(echo "$M_OUT" | sed -n 's/^MIRROR_OK=//p' | head -n 1)"
      if [ -n "$M_VAL" ]; then
        if [ -n "$MISS_PKGS" ]; then
          "$PY" -m pip install -i "$M_VAL" --timeout 25 --retries 2 $MISS_PKGS \
            || "$PY" -m pip install --user -i "$M_VAL" --timeout 25 --retries 2 $MISS_PKGS
        fi
        if [ "$HAS_TORCH" = "0" ]; then
          install_pkgs_online "$PY" "$M_VAL"
        fi
      else
        echo "[错误] 当前环境 ($PY) 缺少依赖，且服务器无法直连国内 PyPI 镜像。"
        echo "缺失模块对应的 pip 包：${MISS_PKGS:-（torch/torchvision 缺失）}"
        echo "三个零 sudo 解决办法（任选其一）："
        echo "  1) 若服务器有装好的 conda 环境：source conda.sh 后 conda activate 你的环境名，再设 ENV_MODE=existing PY=\"\$(command -v python)\" 重跑；"
        echo "  2) 若已上传离线 wheel 目录/压缩包：加上 WHEELHOUSE_DIR=/路径/wheelhouse 重跑（或改用 ENV_MODE=offline 自动新建离线 venv）；"
        echo "  3) 若确认当前环境其实依赖已齐、只是想完全不动它：加 SKIP_ENV_SETUP=1（只直接自检）。"
        exit 3
      fi
    fi
  fi
elif [ "$ENV_MODE" = "offline" ]; then
  WH_DIR="${WHEELHOUSE_DIR:-$FOUND_WHEELHOUSE}"
  # 如果用户上传的是 download_wheels_for_a100.py 打包出的 *wheelhouse*.zip，自动用 Python 解压并找到 wheelhouse 目录
  if [ -z "$WH_DIR" ] || [ ! -d "$WH_DIR" ]; then
    WH_ZIP="$("$PYTHON_BIN" - "${INCOMING_DIR:-$HOME/a100_upload}" "$HOME" <<'PYEOF'
import sys, zipfile
from pathlib import Path
cands = []
for root in [Path(p).expanduser() for p in sys.argv[1:] if Path(p).expanduser().exists()]:
    for z in root.glob("*wheelhouse*.zip"):
        cands.append(z)
    for z in root.glob("*/*.zip"):
        if "wheelhouse" in z.name.lower():
            cands.append(z)
if cands:
    z = sorted(set(cands))[0]
    target = Path.home() / "mcr2_a100_work" / "offline_unpack" / "wheelhouse_unpacked"
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(z) as zf:
        zf.extractall(target)
    for d in [target / "wheelhouse"] + [p for p in target.rglob("wheelhouse") if p.is_dir()]:
        if any(d.glob("*.whl")):
            print(str(d)); break
    else:
        for p in target.rglob("*.whl"):
            print(str(p.parent)); break
PYEOF
)"
    if [ -n "$WH_ZIP" ] && [ -d "$WH_ZIP" ]; then WH_DIR="$WH_ZIP"; fi
  fi
  if [ -z "$WH_DIR" ] || [ ! -d "$WH_DIR" ]; then
    echo "[错误] ENV_MODE=offline 需要 WHEELHOUSE_DIR=/路径/wheelhouse 指向你上传的离线 wheel 文件夹（或上传 *wheelhouse*.zip 到 ~/a100_upload/）。"
    exit 3
  fi
  echo "[5/6] 纯离线安装（--no-index，绝不联网），wheel 目录: $WH_DIR"
  # 挑选和 wheelhouse 中 torch wheel 标签（如 cp310 -> Python 3.10）匹配的 Python 解释器来建 venv
  VENV_BASE_PY="$(find_compatible_venv_base_py)"
  if [ ! -x "$VENV_DIR/bin/python" ]; then
    WH_WANT_CPY="$("$PYTHON_BIN" - "$WH_DIR" <<'PYEOF'
import sys
from pathlib import Path
tags = sorted({t for w in Path(sys.argv[1]).glob("torch-*.whl") for t in w.name[:-4].split("-")[2].split(".")
               if t.startswith("cp") and t[2:].isdigit() and len(t[2:]) in (2, 3) and t[2] == "3"})
print(tags[0] if tags else "")
PYEOF
)"
    if [ -n "$WH_WANT_CPY" ]; then
      WH_XY="3.${WH_WANT_CPY#cp3}"
      CUR_XY="$("$PYTHON_BIN" -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")')"
      if [ "$WH_XY" != "$CUR_XY" ]; then
        FOUND_PYX=""
        if command -v "python${WH_XY}" >/dev/null 2>&1; then FOUND_PYX="$(command -v "python${WH_XY}")";
        elif [ -x "/usr/bin/python${WH_XY}" ]; then FOUND_PYX="/usr/bin/python${WH_XY}"; fi
        if [ -n "$FOUND_PYX" ]; then
          echo "  [智能匹配] wheelhouse 是 Python ${WH_XY} 的包，检测到本机解释器 $FOUND_PYX，优先用它建离线虚拟环境！"
          VENV_BASE_PY="$FOUND_PYX"
        else
          echo "  [提醒] wheelhouse 是为 Python ${WH_XY} 准备的，但本机默认 python3 是 ${CUR_XY} 且没找到 python${WH_XY}。若下面装包报错请按提示在电脑上换 --server-python ${CUR_XY} 重新下载。"
        fi
      fi
    fi
    if ! "$VENV_BASE_PY" -m venv "$VENV_DIR" 2>/dev/null; then
      echo "  [提示] $VENV_BASE_PY -m venv 直接建失败（常因缺 python3-venv/ensurepip）。改用 --without-pip 离线引导..."
      "$VENV_BASE_PY" -m venv --without-pip "$VENV_DIR" || { echo "[错误] 无法创建虚拟环境 $VENV_DIR（$VENV_BASE_PY）"; exit 3; }
    fi
  fi
  PY="$VENV_DIR/bin/python"
  ensure_pip_in_venv_py "$PY"
  # 关键：torch / torchvision 版本必须与 wheelhouse 目录里实际有的、且匹配当前 Python X.Y 的 wheel 一致！
  OFF_TV="$("$PY" - "$WH_DIR" <<'PYEOF'
import os, sys
from pathlib import Path
wh = Path(sys.argv[1])
py_m, py_n = sys.version_info[0], sys.version_info[1]
allowed = {f"cp{py_m}{py_n}", f"cp{py_m}{py_n}t", f"py{py_m}", f"py{py_m}{py_n}"}
def vers(prefix):
    out = []
    for w in wh.glob(f"{prefix}-*.whl"):
        parts = w.name[:-4].split("-")
        if len(parts) < 3 or parts[0] != prefix:
            continue
        if set(parts[2].split(".")) & allowed:
            out.append(parts[1])
    return sorted(set(out))
tv_list = vers("torch")
vi_list = vers("torchvision")
all_tags = sorted({tag for w in wh.glob("torch-*.whl") for tag in w.name[:-4].split("-")[2].split(".")})
print(f"python_tag=cp{py_m}{py_n} available_tags={','.join(all_tags)} torch_versions={','.join(tv_list)} tv_versions={','.join(vi_list)}", file=sys.stderr)
want_t = os.environ.get("TORCH_VERSION", "")
want_v = os.environ.get("TORCHVISION_VERSION", "")
pref_t = ""
pref_v = ""
if not want_t and tv_list:
    # 默认优先用 wheelhouse 里自带的 torch（若用户只下了一种就直接选中它）
    pref_t = tv_list[0] if len(tv_list) == 1 else tv_list[-1]
if not want_v and vi_list:
    pref_v = vi_list[0] if len(vi_list) == 1 else vi_list[-1]
print(f"{want_t or pref_t}|{want_v or pref_v}")
PYEOF
)" || OFF_TV="|"
  TVV="${OFF_TV%%|*}"; VVV="${OFF_TV##*|}"
  if [ -z "$TVV" ] || [ -z "$VVV" ]; then
    echo ""
    echo "[错误] 离线 wheel 包目录 $WH_DIR 里找不到匹配当前服务器 Python ($("$PY" --version 2>&1)) 的 torch / torchvision 安装包！"
    echo "最常见原因：你在自己电脑下载 wheel 时没写 --server-python，默认下了 Python 3.10 的，但服务器默认 python3 是别的版本（如 3.8 或 3.11/3.12）。"
    echo "上面一行 stderr 已列出 wheel 包对应的 cp 标签（例如 cp310 对应 Python 3.10）与检测到的 torch 版本。"
    echo "请断开 VPN 回自己电脑，运行："
    echo "  python3 download_wheels_for_a100.py --server-python 你服务器的Python版本前两位"
    echo "然后把新生成的 wheelhouse_py*.zip 传到 ~/a100_upload/ 重跑本命令。"
    exit 3
  fi
  echo "  离线包中匹配当前 Python 的版本：torch==${TVV} torchvision==${VVV}"
  # 优先用 wheelhouse 里的包离线装依赖（其中包含 download_wheels_for_a100.py 下好的全部依赖），
  # 最后再用本地 offline_wheels_pure 兜底补齐 progressbar2 等纯 Python 包。
  "$PY" -m pip install --no-index --find-links "$WH_DIR" --find-links "$PURE_WHL_DIR" \
    "torch==${TVV}" "torchvision==${VVV}" \
    numpy scipy "scikit-learn>=1.3" opencv-python-headless tqdm progressbar2 pillow
  "$PY" -m pip install --no-index --find-links "$PURE_WHL_DIR" progressbar2 python-utils tqdm || true
else
  # ENV_MODE=auto
  echo "[5/6] 自动检测服务器能否直连 PyPI 镜像（测试时不走代理，最多几秒）..."
  M_OUT="$(probe_mirrors_py)" || M_OUT=""
  echo "$M_OUT" | grep -v '^MIRROR_OK=' || true
  M_VAL="$(echo "$M_OUT" | sed -n 's/^MIRROR_OK=//p' | head -n 1)"
  if [ -n "$M_VAL" ]; then
    echo "  好消息：服务器可以不用代理直连 $M_VAL ！（无需 GitHub、无需翻墙）"
    VENV_BASE_PY="$(find_compatible_venv_base_py)"
    if [ ! -x "$VENV_DIR/bin/python" ]; then
      if "$VENV_BASE_PY" -m venv "$VENV_DIR"; then
        echo "  已创建独立虚拟环境：$VENV_DIR（基础解释器：$VENV_BASE_PY）"
      else
        echo "  [提示] $VENV_BASE_PY -m venv 报错（常见于最小化系统缺 python3-venv/ensurepip，实验室不能 sudo）。"
        echo "  改用 --without-pip 建虚拟环境，并用包里自带的离线 pip 轮子引导（全程无需 sudo）..."
        "$VENV_BASE_PY" -m venv --without-pip "$VENV_DIR"
      fi
    fi
    PY="$VENV_DIR/bin/python"
    ensure_pip_in_venv_py "$PY"
    install_pkgs_online "$PY" "$M_VAL"
  else
    echo "============================================================"
    echo "[注意] 代码、上游 MCR²、CIFAR 数据和权重都已经离线放好了（全部官方 MD5/SHA256 校验通过），"
    echo "       但 Python 包这步：服务器直连不了清华/阿里镜像或 PyPI，当前也没有指定现成 Python 环境。"
    echo "你有两个零 sudo、零外网的选择（具体命令见随包手册《A100_OFFLINE_BEGINNER_GUIDE.md》）："
    echo "  A. 若服务器已有 conda 或某个现成的 CUDA torch 环境："
    echo "     conda activate 你的环境名"
    echo "     SKIP_ENV_SETUP=1 PY=\"\$(command -v python)\" bash \"$SKILL_REPO_DIR/a100_experiments/setup_offline_a100.sh\""
    echo "  B. 若服务器完全没有任何现成的 torch 环境（纯断网）："
    echo "     断开 VPN、回到你自己电脑（开代理/正常上网），运行包里的 download_wheels_for_a100.py 下载 Linux 离线 wheel 包，"
    echo "     上传到 ~/a100_upload/wheelhouse/ 后执行："
    echo "     ENV_MODE=offline WHEELHOUSE_DIR=\$HOME/a100_upload/wheelhouse bash \"$SKILL_REPO_DIR/a100_experiments/setup_offline_a100.sh\""
    echo "============================================================"
    # 代码数据已就位，退出码 0 不吓人，但末尾明确标注 PY 未配好
    PY="${PY:-}"
    cat > "$WORK_DIR/use_env.sh" <<EOF
export SKILL_REPO_DIR="$SKILL_REPO_DIR"
export WORK_DIR="$WORK_DIR"
export UPSTREAM_DIR="$UPSTREAM_DIR"
export UPSTREAM_DATA_DIR="$UPSTREAM_DATA_DIR"
export SKILL_DATA_DIR="$SKILL_DATA_DIR"
export TORCH_HOME="$TORCH_HOME"
export FROZEN_WEIGHTS_PATH="$WEIGHTS_FINAL"
EOF
    exit 0
  fi
fi

# 确保 PY 可用
if [ ! -x "$PY" ]; then PY="$(command -v "$PY")"; fi
export TORCH_HOME="${TORCH_HOME:-$WORK_DIR/torch_cache}"

# ---------------------------------------------------------------------------
# [6/6] 严格离线自检（进程内禁止一切 socket 连接，证明绝不偷跑网络下载！）
# ---------------------------------------------------------------------------
echo "[6/6] 开始自检（禁止网络 socket + 验证 CUDA/数据/上游模块/权重/skill 接口）"
SKILL_REPO_DIR="$SKILL_REPO_DIR" WORK_DIR="$WORK_DIR" UPSTREAM_DIR="$UPSTREAM_DIR" \
UPSTREAM_DATA_DIR="$UPSTREAM_DATA_DIR" SKILL_DATA_DIR="$SKILL_DATA_DIR" \
WEIGHTS_FINAL="$WEIGHTS_FINAL" ALLOW_NO_CUDA="$ALLOW_NO_CUDA" TORCH_HOME="$TORCH_HOME" \
"$PY" - <<'PYCODE'
import os, sys, socket

# 禁止一切 socket 连接，任何代码只要想联网立刻报错，绝不会卡在超时上！
def _forbid_network(*args, **kwargs):
    raise RuntimeError("禁止联网：离线自检中检测到了网络连接尝试！")
socket.create_connection = _forbid_network
socket.socket.connect = _forbid_network
socket.socket.connect_ex = _forbid_network

import torch, torchvision
import progressbar
assert hasattr(progressbar, "progressbar"), "装成了旧版 progressbar 而不是 progressbar2！"
print("torch:", torch.__version__, "torchvision:", torchvision.__version__, "cuda runtime:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
allow_no_cuda = os.environ.get("ALLOW_NO_CUDA", "0") == "1"
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"  GPU {i}: {p.name}, compute capability {p.major}.{p.minor}, VRAM {p.total_memory/1024**3:.1f} GB")
    x = torch.randn(512, 512, device="cuda")
    y = (x @ x).sum().item()
    print("  CUDA 矩阵乘法试算 OK，结果数值:", float(y))
elif not allow_no_cuda:
    raise SystemExit(
        "\n[自检未通过] torch.cuda.is_available() 是 False（A100 上不能用 CPU 版 torch）！\n"
        "排查：1) 先运行 nvidia-smi 看卡与驱动是否正常；2) 你用的解释器可能装了 CPU 版 torch；\n"
        "3) 推荐在虚拟环境里用 ENV_MODE=auto 重新运行本脚本（PyPI 镜像上的 torch 2.5.1 Linux wheel 自带 cu124 CUDA 支持），\n"
        "4) 若驱动较老（nvidia-smi 右上角 CUDA Version 12.1~12.3），请加上 TORCH_VERSION=2.4.1 TORCHVISION_VERSION=0.19.1 重跑。\n"
    )

up = os.environ["UPSTREAM_DATA_DIR"]
sk = os.environ["SKILL_DATA_DIR"]
mcr = os.environ["UPSTREAM_DIR"]
srepo = os.environ["SKILL_REPO_DIR"]

# 上游 tf.load_trainset 内部写死了 download=True；在禁网环境下构造 torchvision 数据集必须直接命中本地 MD5！
from torchvision.datasets import CIFAR10, CIFAR100
ds10_tr = CIFAR10(root=os.path.join(up, "cifar10"), train=True, download=True)
ds10_te = CIFAR10(root=os.path.join(up, "cifar10"), train=False, download=True)
ds100_tr = CIFAR100(root=os.path.join(up, "cifar100"), train=True, download=True)
ds100_te = CIFAR100(root=os.path.join(up, "cifar100"), train=False, download=True)
assert len(ds10_tr) == 50000 and len(ds10_te) == 10000, (len(ds10_tr), len(ds10_te))
assert len(ds100_tr) == 50000 and len(ds100_te) == 10000, (len(ds100_tr), len(ds100_te))
assert len(set(ds100_te.targets)) == 100, "CIFAR-100 测试集应有 100 个细类标签！"
print("OK: torchvision CIFAR10 / CIFAR100 (download=True) 全部命中本地缓存、未联网，数量与标签正确！")

# 未修改上游模块导入（同时检验了 cv2 / sklearn / tqdm / progressbar2）
sys.path.insert(0, mcr)
import train_func as tf
import loss as upstream_loss
import corrupt as upstream_corrupt
from architectures.resnet_cifar import ResNet18, ResNet18Control
print("OK: 未修改上游 train_func / loss / corrupt / ResNet18 / ResNet18Control 全部导入成功！来源:", tf.__file__)

# skill 离线数据接口检查
sys.path.insert(0, os.path.join(srepo, "skills", "zentropy-mcr2", "scripts"))
from train_model import load_dataset
x10, yf10, yc10 = load_dataset("cifar10", sk, train=True, download=False)
x100, yf100, yc100 = load_dataset("cifar100", sk, train=False, download=False)
print("OK: skill load_dataset C10 train:", tuple(x10.shape), "C100 test:", tuple(x100.shape),
      "C100 fine 类别数:", len(set(yf100.tolist())), "coarse 类别数:", len(set(yc100.tolist())))
assert tuple(x10.shape) == (50000, 3, 32, 32) and tuple(x100.shape) == (10000, 3, 32, 32)
assert len(set(yf100.tolist())) == 100 and len(set(yc100.tolist())) == 20

# 权重加载自检（先验 sha256，再 strict=True 装进 torchvision resnet18，也测默认 TORCH_HOME 缓存路径）
from torchvision.models import resnet18, ResNet18_Weights
model = resnet18(weights=None)
sd = torch.load(os.environ["WEIGHTS_FINAL"], map_location="cpu", weights_only=True)
if isinstance(sd, dict) and "state_dict" in sd and isinstance(sd["state_dict"], dict):
    sd = sd["state_dict"]
model.load_state_dict(sd, strict=True)
# 再验证 torchvision 默认 IMAGENET1K_V1 接口直接命中缓存（断网下应直接成功）
m_cache = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
m_cache.eval()
print("OK: resnet18(weights=ResNet18_Weights.IMAGENET1K_V1) 在断网环境下成功加载本地权重！")

print("\n================= OFFLINE SELF-CHECK PASSED =================")
PYCODE

# 生成一键环境变量脚本（方便重开终端后 source 一下）
cat > "$WORK_DIR/use_env.sh" <<EOF
# 在新终端登录服务器后，运行：source $WORK_DIR/use_env.sh
export SKILL_REPO_DIR="$SKILL_REPO_DIR"
export WORK_DIR="$WORK_DIR"
export UPSTREAM_DIR="$UPSTREAM_DIR"
export UPSTREAM_DATA_DIR="$UPSTREAM_DATA_DIR"
export SKILL_DATA_DIR="$SKILL_DATA_DIR"
export PY="$PY"
export TORCH_HOME="$TORCH_HOME"
export FROZEN_WEIGHTS_PATH="$WEIGHTS_FINAL"
export PATH="\$(dirname "$PY"):\$PATH"
EOF
chmod +x "$WORK_DIR/use_env.sh" 2>/dev/null || true

echo ""
echo "============================================================"
echo "全部就绪！已生成环境变量文件："
echo "  $WORK_DIR/use_env.sh"
echo "以后每次新开 SSH 终端准备跑实验时，先执行这一句恢复路径："
echo "  source $WORK_DIR/use_env.sh"
echo "接下来先跑一次几分钟的真实 GPU 冒烟测试（见随包指南《A100_OFFLINE_BEGINNER_GUIDE.md》）："
echo "  SMOKE=1 SUP_LCR_LIST=0.3 MM_LCR_LIST=0.3 bash \"\$SKILL_REPO_DIR/a100_experiments/run_a100_pipeline.sh\""
echo "============================================================"
