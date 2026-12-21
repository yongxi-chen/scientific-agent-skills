# A100 离线实验包 —— 请先读这里！

本文件位于 GitHub 分支 `arena/dac35467-scientific-agent-skills` 的仓库根目录。
如果你在实验室服务器 `10.10.22.26`（SSH 端口 `7899`，需要 aTrust 校园 VPN，无 sudo、服务器不能连 GitHub/不能开代理）上做 MCR² / zentropy skill 实验：

## 1. 零基础小白完整手册

请在 `a100_experiments/A100_OFFLINE_BEGINNER_GUIDE.md` 查看完整中文图文式步骤（未连 VPN 下载文件 → 连 aTrust VPN 后 `scp` 上传和 `ssh` 登录 → 离线安装自检 → GPU 冒烟 → 正式实验 → 拷回结果与断开 VPN 找我排错）：

- 仓库内文件：`a100_experiments/A100_OFFLINE_BEGINNER_GUIDE.md`
- 建议你在连 VPN 之前就用浏览器打开本分支上的这份文件并保存为 PDF 到桌面（连上 VPN 后你电脑会断外网！）。

## 2. 这一个 GitHub zip 包里已经有什么（不用再下）

- `skills/zentropy-mcr2/`：完整 zentropy-mcr2 skill。
- `a100_experiments/`：全部实验脚本、离线安装自检脚本 `setup_offline_a100.sh`、电脑端离线 wheel 下载工具 `download_wheels_for_a100.py`、详细手册 `A100_RUNBOOK.md`。
- `a100_experiments/offline_assets/`：官方上游 `Ma-Lab-Berkeley/MCR2` 固定 commit `78d3c45ed8e985c516d3c20c14cdd7f95e8a1126` 的本地 `git bundle` 和源码包（服务器离线恢复未修改的上游代码）。
- `a100_experiments/offline_data/cifar10/`：完整官方 **CIFAR-10**（全部 7 个文件已按官方 MD5 核对通过）。
- `a100_experiments/offline_wheels_pure/`：离线 pip 24.3.1（用于无 sudo 无 ensurepip 环境引导）以及 `progressbar2`、`python_utils`、`tqdm`。

## 3. 还需要你在【自己电脑浏览器】额外下载的 2 个文件（放进同一个 `a100_upload` 文件夹一起 `scp` 上传）

1. **CIFAR-100 官方包** `cifar-100-python.tar.gz`（169 MB，精确 169,001,437 字节；官方 MD5 `eb9058c3a382ffc7106e4002c42a8d85`）：
   - `https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz`
   - 国内上海交大镜像：`https://scidata.sjtu.edu.cn/api/records/xk2s3-v1e12/files/cifar-100-python.tar.gz/content`（下载后确认文件名是 `cifar-100-python.tar.gz`）
   - Google TF 镜像：`https://storage.googleapis.com/tensorflow/tf-keras-datasets/cifar-100-python.tar.gz`
   - 原因：它超过 GitHub 普通 git 文件 100 MiB 上限，而打包沙箱连不上多伦多大学下载站；服务器脚本会严格核对官方 MD5。
2. **torchvision 官方预训练权重** `resnet18-f37072fd.pth`（约 45 MB，精确 46,830,571 字节；官方 SHA256 `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`）：
   - `https://download.pytorch.org/models/resnet18-f37072fd.pth`
   - GitHub 上内容一致的备份（纯 GitHub 链接）：`https://github.com/yirenyinjiuzui/cs5495-Xai/releases/download/research-assets-v1/resnet18-f37072fd.pth`
   - 原因：官方下载域名与 GitHub release 存储域名在我打包沙箱里不可达，但你的浏览器可以下载；传到服务器后脚本会严格校验 SHA256。

> 如果后续我把 CIFAR-100 / `.pth` 也直接放进了本分支，本文件顶部或指南内会另加说明。一切上传与安装以 **`a100_experiments/A100_OFFLINE_BEGINNER_GUIDE.md`** 为最新标准。

## 4. 服务器上的核心入口（细节看小白手册，别跳步）

1. 服务器 `~/a100_upload/` 里放好上面 3 个文件（GitHub zip、`cifar-100-python.tar.gz`、`resnet18-f37072fd.pth`）。
2. 先按手册 `3.1` 节解压代码建好 `~/a100_repo_link`，再运行：
   ```bash
   INCOMING_DIR="$HOME/a100_upload" \
   CODE_ROOT_OVERRIDE="$HOME/a100_repo_link" \
   bash "$HOME/a100_repo_link/a100_experiments/setup_offline_a100.sh"
   ```
3. 看到 `================= OFFLINE SELF-CHECK PASSED =================` 即为成功，然后按手册跑 `SMOKE=1` 冒烟与正式实验。
