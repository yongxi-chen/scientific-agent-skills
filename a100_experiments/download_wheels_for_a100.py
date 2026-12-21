#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
在你【自己的电脑】（macOS / Windows / Linux，正常上网、未连校园 VPN）运行的离线 wheel 下载小工具。

它下载的是【Linux x86_64 服务器版】wheel（不是 Mac/Windows 本机版，这点最关键！），
全程不需要 GitHub，默认优先使用国内清华 / 阿里 PyPI 镜像（在国内通常不连代理也很快）。

用法示例：
  # 如果服务器 python3 --version 显示 Python 3.10.x（Ubuntu 22.04 常见）：
  python3 download_wheels_for_a100.py --server-python 3.10
  # Windows PowerShell 如果本机只有 python 命令（没有 python3 命令）：
  python download_wheels_for_a100.py --server-python 3.10

  # 如果服务器 nvidia-smi 右上角 CUDA Version 是 12.1 / 12.2 / 12.3（希望装 cu121 版 torch 2.4.1）：
  python3 download_wheels_for_a100.py --server-python 3.10 --cuda cu121

下载完成后，脚本会在当前目录生成：
  - wheelhouse_py<版本>/wheelhouse/（一堆 .whl 文件）
  - wheelhouse_py<版本>.zip（一个打包好的压缩文件，方便一次 scp 上传！）
上传到服务器 ~/a100_upload/ 后，按指南执行 ENV_MODE=offline ... 即可纯离线安装。
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

INDEX_MIRRORS = [
    "https://pypi.tuna.tsinghua.edu.cn/simple",
    "https://mirrors.aliyun.com/pypi/simple/",
    "https://pypi.org/simple",
]


def main() -> None:
    p = argparse.ArgumentParser(description="为自己 A100 服务器下载 Linux x86_64 离线 Python wheel 包")
    p.add_argument("--server-python", default="3.10",
                   help="服务器上 python3 --version 的主次版本号，例如 3.10 或 3.11 或 3.12（默认 3.10）")
    p.add_argument("--cuda", choices=["auto", "cu124", "cu121"], default="auto",
                   help="cu124 对应 torch 2.5.1 + torchvision 0.20.1（py>=3.13 时自动用 torch 2.6.0 + torchvision 0.21.0）；cu121 对应 torch 2.4.1 + torchvision 0.19.1")
    p.add_argument("--out", default="", help="输出目录（默认当前目录下的 wheelhouse_py<版本>）")
    p.add_argument("--index-url", default="", help="自定义 PyPI 镜像地址（默认自动依次尝试 清华 -> 阿里 -> PyPI）")
    args = p.parse_args()

    py_s = args.server_python.strip()
    parts = py_s.split(".")
    if len(parts) != 2 or not all(x.isdigit() for x in parts):
        raise SystemExit(f"--server-python 格式应该是 主版本.次版本（如 3.10），你输入的是: {py_s}")
    py_tag = f"{parts[0]}{parts[1]}"

    major_v, minor_v = int(parts[0]), int(parts[1])
    if major_v != 3 or minor_v >= 14 or minor_v < 8:
        raise SystemExit(
            f"暂不建议为 Python {py_s} 自动下载本手册组合的 torch：本手册与离线脚本已核对 Python 3.8~3.13 的 torch 组合。\n"
            "如果你的服务器默认 python3 是 3.14 或更高，通常服务器上还装有 python3.10 / python3.11 / python3.12 或 conda；\n"
            "请在服务器上运行 ls /usr/bin/python3* 看有没有 python3.12 / python3.11 / python3.10，用它执行建环境，或直接用 conda 环境（指南 3.2 方法二）。"
        )

    cuda = args.cuda
    if cuda == "auto":
        cuda = "cu121" if minor_v == 8 else "cu124"
    if cuda == "cu121":
        torch_ver, tv_ver = "2.4.1", "0.19.1"
    else:
        torch_ver, tv_ver = "2.5.1", "0.20.1"
    if minor_v == 8 and cuda == "cu124":
        print("[提示] Python 3.8 没有 torch 2.5.1 的 wheel，自动改用支持 3.8 的 torch 2.4.1 / torchvision 0.19.1（cu121）。")
        cuda, torch_ver, tv_ver = "cu121", "2.4.1", "0.19.1"
    if minor_v >= 13 and torch_ver == "2.4.1":
        print("[提示] Python 3.13 没有 torch 2.4.1 的 wheel，自动改用支持 3.13 的 torch 2.6.0 / torchvision 0.21.0（cu124）。")
        cuda, torch_ver, tv_ver = "cu124", "2.6.0", "0.21.0"
    elif minor_v == 13 and torch_ver == "2.5.1":
        print("[提示] torchvision 0.20.1 没有 cp313 wheel，Python 3.13 自动改用 torch 2.6.0 / torchvision 0.21.0（PyPI/镜像 cu124 版）。")
        torch_ver, tv_ver = "2.6.0", "0.21.0"

    out_root = Path(args.out).expanduser().resolve() if args.out else Path.cwd() / f"wheelhouse_py{py_s}"
    wh_dir = out_root / "wheelhouse"
    wh_dir.mkdir(parents=True, exist_ok=True)

    mirrors = [args.index_url] if args.index_url else INDEX_MIRRORS
    cmd_base = [
        sys.executable, "-m", "pip", "download",
        "-d", str(wh_dir),
        "--only-binary=:all:",
        "--python-version", py_tag,
        "--platform", "manylinux1_x86_64",
        "--platform", "manylinux2014_x86_64",
        "--platform", "manylinux_2_17_x86_64",
        "--platform", "manylinux_2_27_x86_64",
        "--platform", "manylinux_2_28_x86_64",
        "--timeout", "30",
        "--retries", "3",
        f"torch=={torch_ver}",
        f"torchvision=={tv_ver}",
        "numpy",
        "scipy",
        "scikit-learn>=1.3",
        "opencv-python-headless",
        "tqdm",
        "progressbar2",
        "pillow",
        "setuptools",
        "pip==24.3.1",  # 纯 Python，支持 Python 3.8~3.13，用于 venv 缺 ensurepip 时离线引导 pip
    ]

    print(f"准备为【Linux x86_64 + Python {py_s}】下载 torch=={torch_ver} / torchvision=={tv_ver} ({cuda} wheel) ...")
    print(f"保存目录：{wh_dir}")
    print("预计下载约 2.5~3.2 GB（包含 PyTorch 自带的 CUDA 12 运行库 nvidia-*-cu12 等），请保持网络稳定。\n")

    ok = False
    for m in mirrors:
        print(f"=== 尝试镜像：{m} ===", flush=True)
        rc = subprocess.run(cmd_base + ["-i", m]).returncode
        if rc == 0:
            print(f"=== 镜像 {m} 下载成功！ ===")
            ok = True
            break
        print(f"[警告] 镜像 {m} 下载未完成（返回码 {rc}），自动尝试下一个镜像...\n", flush=True)

    if not ok:
        raise SystemExit(
            "\n所有镜像都未下载成功。常见原因：\n"
            "1) 你的终端开着失效的 http_proxy/https_proxy 环境变量 -> 清掉后再试；\n"
            "2) 你电脑的 Python 没装 pip -> 运行 `python3 -m pip --version` 检查；\n"
            "3) 网络中途断开 -> 重新运行本命令即可，已下载好的 wheel 不会重复下载。\n"
        )

    whls = sorted(wh_dir.glob("*.whl"))
    manifest = out_root / "WHEELS_MANIFEST.txt"
    manifest.write_text("\n".join(f"{w.name}\t{w.stat().st_size} bytes" for w in whls) + "\n", encoding="utf-8")
    print(f"\n共准备好 {len(whls)} 个 Linux wheel 文件（已核对清单写入 {manifest.name}）。")

    # 注意不要用 out_root.with_suffix(".zip")，因为目录名含 py3.10 会被误当成后缀 .10！
    zip_path = Path(str(out_root) + ".zip")
    print(f"正在打包成单个压缩文件（已压缩的 wheel 直接存储，几秒就打包好）：{zip_path}")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as z:
        for w in whls:
            z.write(w, arcname=f"wheelhouse/{w.name}")
        z.write(manifest, arcname="wheelhouse/WHEELS_MANIFEST.txt")

    print("\n================= 下载完成 =================")
    print(f"本地文件夹：{wh_dir}")
    print(f"单文件压缩包：{zip_path}（约 {zip_path.stat().st_size/1024**3:.2f} GiB）")
    print("本次下载的 torch 栈：torch==" + torch_ver + " torchvision==" + tv_ver + f"（{cuda}，目标 Python {py_s}）")
    print("\n接下来连上校园 aTrust VPN 后，在你电脑上执行（把『你的用户名』换掉）：")
    print(f"  scp -P 7899 \"{zip_path}\" 你的用户名@10.10.22.26:~/")
    print("SSH 登录服务器后执行（脚本会自动找到 wheelhouse zip，自动匹配其中的 torch 版本，纯离线安装）：")
    print("  mkdir -p ~/a100_upload && mv ~/wheelhouse_py*.zip ~/a100_upload/ 2>/dev/null || true")
    print("  ENV_MODE=offline INCOMING_DIR=\"$HOME/a100_upload\" \\")
    print("    CODE_ROOT_OVERRIDE=\"$HOME/a100_repo_link\" \\")
    print("    bash \"$HOME/a100_repo_link/a100_experiments/setup_offline_a100.sh\"")
    print("（如果还没解压过代码包，先按指南《A100_OFFLINE_BEGINNER_GUIDE.md》3.1 节解压建好 ~/a100_repo_link。）")


if __name__ == "__main__":
    main()
