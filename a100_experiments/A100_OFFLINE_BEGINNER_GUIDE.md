# 实验室 A100 服务器零基础（小白）离线部署与跑通实验指南

> 适用场景：管理员**已经**给你开好账号、配好 SSH 公钥。服务器地址 `10.10.22.26`，SSH 端口 `7899`，**只能用密钥登录（不用密码）**，**没有 sudo 权限**，必须先连学校 **aTrust VPN** 才能登录。
> 特殊要求：**服务器不能用代理、连不上 GitHub**；而且你**一连上校园 aTrust VPN，自己电脑就会断掉外网/代理**，那时 GitHub 打不开、也没法和我（AI）对话。
>
> **所以本指南专门把顺序排好了：**
> - **第一阶段（不连 VPN，正常上网/开代理）**：把你需要的所有文件全部下载到自己电脑上、核对完整。
> - **第二阶段（打开 aTrust VPN）**：只做两件事 —— `scp` 上传文件、`ssh` 登录服务器。
> - **第三～五阶段（在服务器上，全程断网也能做）**：解压、离线安装环境、自检、GPU 冒烟测试、正式跑实验、把结果拷回自己电脑。
> - **第六阶段（遇到报错时）**：怎么安全退出服务器、断开 VPN、打开代理回来找我，并把报错准确发给我。
>
> **重要提醒（现在就做）：** 本文件在服务器离线包里也会自带一份。强烈建议你在还没连 VPN 的时候，把本页面在浏览器里按 **`Ctrl+P`**（Mac 是 `Command(⌘)+P`）→ 选择“另存为 PDF”，保存到电脑桌面一份；连上 VPN 断网时直接打开桌面这份 PDF 对照操作，一字不差！

---

## 〇、先花 1 分钟看懂 4 件最重要的事（避免 90% 的新手坑）

### 1. 分清【在自己电脑上敲】还是【在服务器上敲】

本文每一段命令上方都会用大字写清楚是在哪边运行：

- **【在自己电脑】**（Mac 的「终端」Terminal，或 Windows 的「PowerShell」，**还没 `ssh` 登录进去**）：
  - Mac 打开终端的方法：同时按 `Command(⌘) + 空格`，输入 `终端` 或 `Terminal`，按回车。
  - Windows 打开 PowerShell 的方法：按键盘 `Win` 键，输入 `PowerShell` 或 `Windows PowerShell`，点击打开（不需要选“以管理员身份运行”！）。
- **【在 A100 服务器】**：你已经运行了 `ssh -p 7899 ...` 登录进实验室服务器后的那个黑色/白色命令窗口。命令提示符通常会变成类似 `你的用户名@服务器名:~$` 的样子。
- **怎么从服务器退回自己电脑？** 在服务器窗口输入：
  ```bash
  exit
  ```
  按回车后，看到提示符变回你自己电脑的名字/用户名，才算回到【自己电脑】了。（如果你开了 `tmux`，`exit` 退出 SSH 窗口也不会让正在 `tmux` 里跑的训练中断！）

### 2. 命令里的 `你的用户名` 是什么？（看这一个例子就懂）

- 管理员给你分配的服务器登录用户名，假设叫 `zhangsan`（**请换成你自己真实的那个名字**）。
- 那本文命令里只要写着 `你的用户名`（中文那四个字）的地方，就换成 `zhangsan`。
  - 例子：文中写的是 `ssh -p 7899 你的用户名@10.10.22.26`
  - 你实际要输入的是：`ssh -p 7899 zhangsan@10.10.22.26`
- 在服务器上，`$HOME`（或者 `~`）指的是你自己的家目录 `/home/你的用户名`。本文所有重要代码、数据和结果**只放在 `/home/你的用户名` 下面**，**绝不往 `/tmp` 或 `/root` 放重要数据**（`/tmp` 可能被系统定时清空，`/root` 你没有权限写）。

### 3. 牢记实验室规矩（也关系到你自己的安全）

- **绝不使用 `sudo`**（你本来也没权限），绝不修改系统配置、不挖矿。
- **绝不**在服务器上安装 Clash 等翻墙工具，**绝不**装内网穿透工具，**绝不**随便监听 `0.0.0.0` 对外广播端口。
  - 我们给你准备的所有实验脚本都是**单机训练/评测脚本**，只在本机计算，不对外监听网络端口。
- **保护你的私钥 `id_ed25519`**：
  - 你电脑上的私钥一般在 `~/.ssh/id_ed25519`（Windows 在 `C:\Users\你的电脑用户名\.ssh\id_ed25519`）。
  - **千万不要**把 `id_ed25519` 文件上传到服务器、放进上传文件夹、传到 GitHub，或者把它的内容发给我/任何人！交给管理员的只有 `.pub` 结尾的**公钥**。也不要删除 `~/.ssh` 目录！
- 密码/密钥提示：本实验室是**密钥登录**，正常登录不会要你输入密码。如果屏幕提示 `Are you sure you want to continue connecting (yes/no/[fingerprint])?`，用键盘输入 `yes` 然后按回车即可。

### 4. 两个最容易敲错的大小写

| 命令 | 指定端口的写法 | 记忆口诀 |
|---|---|---|
| 登录服务器 `ssh` | `ssh -p 7899`（**小写 `p`**） | **s**sh 用**小写**（s、p 都小小细细的） |
| 传文件 `scp` | `scp -P 7899`（**大写 `P`**） | **s**cp 传文件多（copy），用大写 `-P` |

---

## 第一阶段：在你自己的电脑下载全部文件
> **【在哪里做】：【在自己电脑】上操作（用浏览器下载）！**
> **网络要求：现在【不要连 aTrust VPN】！如果你正连着校园 VPN，先把它断开。** 用你平时正常上网的方式（浏览器能打开 GitHub；平时上外网习惯开代理的，把平时用的代理照常开着就行）。
> 本阶段做的事：**不用敲任何代码命令**，只需要用鼠标点链接下载 **3 样东西**，放进同一个新建文件夹里！

### 1.1 先建一个干净文件夹 `a100_upload`

打开你电脑的 **「下载」（Downloads）** 文件夹，在里面新建一个文件夹，名字叫：
```
a100_upload
```
- Mac 的「下载」文件夹路径就是 `~/Downloads`（即 `/Users/你的电脑用户名/Downloads`）。
- Windows 的「下载」文件夹路径一般是 `C:\Users\你的电脑用户名\Downloads`。

**下载时浏览器问“保存到哪里”时，请都保存到这个 `a100_upload` 文件夹里。**（如果直接下到了“下载”根目录，下完之后用鼠标把它们拖进 `a100_upload` 文件夹也可以！）

### 1.2 下载【第 1 样】：代码 + skill + 上游源码离线包 + CIFAR-10 全套数据（我已传到 GitHub）

我已经把下面这些**不容易下到、或者体积刚好卡在限制边的文件**都整理好了，放在 GitHub 仓库 `yongxi-chen/scientific-agent-skills` 的 **`arena/dac35467-scientific-agent-skills`** 分支里：

- `skills/zentropy-mcr2/`（完整 skill）
- `a100_experiments/`（所有实验脚本、离线安装脚本 `setup_offline_a100.sh`、离线引导轮子、`run_a100_pipeline.sh`、详细手册 `A100_RUNBOOK.md`、本指南等）
- 上游官方 MCR² 代码的离线包（固定 commit `78d3c45ed8e985c516d3c20c14cdd7f95e8a1126`，一行代码都没改过，服务器上不用 `git clone` GitHub 就能恢复出干净的仓库）
- **CIFAR-10 完整官方数据**（`data_batch_1`～`data_batch_5`、`test_batch`、`batches.meta`，全部 7 个文件我都已经按 torchvision 官方 MD5 逐一核对无误！放在包里的 `a100_experiments/offline_data/cifar10/` 下）。**所以你的 A100 服务器完全不用去访问多伦多大学下载站下 CIFAR-10！**

**下载方法（二选一，推荐方法 A 最简单）：**

- **方法 A（复制链接下载）**：把下面这一整行链接复制到浏览器地址栏，按回车开始下载：
  ```
  https://github.com/yongxi-chen/scientific-agent-skills/archive/refs/heads/arena/dac35467-scientific-agent-skills.zip
  ```
- **方法 B（点网页按钮）**：在浏览器打开这个网页：
  ```
  https://github.com/yongxi-chen/scientific-agent-skills/tree/arena/dac35467-scientific-agent-skills
  ```
  网页右上角（文件列表上方）找一个绿色的 **`<> Code`** 按钮，点它一下，在弹出的菜单里点 **`Download ZIP`**。

**下载完你会得到什么、放在哪里：**
- 通常浏览器会下载一个叫类似 `scientific-agent-skills-arena-dac35467-scientific-agent-skills-xxxxxxxx.zip` 的文件。
  - 这一长串名字**不用记、也不用改**，只要放进 `a100_upload` 文件夹就行。
- 文件大小大约 **400 MB 左右**（正常在 **380～430 MB** 之间，即约 370～410 MiB；里面除了我们的代码、CIFAR-10，还包含原仓库自带的 `docs/` 图片素材，解压后在服务器约占用 **0.6～1 GB** 家目录空间，多出来的部分不影响使用，**别去里面删东西**）。如果下载下来的文件只有几 MB，那多半是 GitHub 的报错网页而不是 zip，删掉重新下载。
- **Mac Safari 用户注意**：Safari 默认会在下载完 `.zip` 后**自动帮你解压**成一个同名开头的文件夹，有的还会把原 zip 收进废纸篓！
  - **没关系！** 如果你看到的是解压出来的文件夹（文件夹里有 `a100_experiments`、`skills` 这些），直接把这个**文件夹本身放进 `a100_upload`** 里一起上传，后面的脚本两种都认！
  - 如果你用的是 Windows，**请不要在电脑上解压它**，直接上传 `.zip` 最省事（服务器里用 Python 自带的 zipfile 解压，绝不会有中文乱码和权限丢失）。

### 1.3 下载【第 2 样】：CIFAR-100 官方数据集压缩包 `cifar-100-python.tar.gz`（169 MB）

**为什么这一个文件需要你点一下？**
CIFAR-100 官方压缩包是 `169 MB`（精确 `169,001,437` 字节），里面解压出来的训练文件 `train` 约 `148 MiB`（`155,249,918` 字节），**超过了 GitHub 普通 git 文件最大 100 MiB 的上限**，不能直接作为普通文件放进 GitHub 分支里。而我当前的打包机网络有严格白名单（只放行 GitHub 和 PyPI），连不上多伦多大学的 CIFAR 下载站。所以请你在自己电脑的浏览器（现在能正常上网）里点一下下载它。到了服务器上，我的脚本会严格核对官方 MD5，**只有和官方逐字节一模一样才会通过**！

下面 3 个链接是**同一个文件**，**任选其中一个能下载的**（第一个下不动就换第二个，第二个慢就换第三个）：

1. **上海交通大学数据镜像**（国内高校服务器，在中国下载通常很快，有时不开代理也快）：
   ```
   https://scidata.sjtu.edu.cn/api/records/xk2s3-v1e12/files/cifar-100-python.tar.gz/content
   ```
   > 小提示：如果从这个链接下载后，浏览器保存的文件名不是 `cifar-100-python.tar.gz`（比如叫 `content`），请把它**重命名**为 `cifar-100-python.tar.gz`（注意不要多出一个 `.txt` 后缀，Windows 可在文件管理器“查看”里勾选“文件扩展名”来检查）。
2. **CIFAR 官方网站（多伦多大学，开着代理下载很顺）**：
   ```
   https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz
   ```
3. **Google TensorFlow 官方数据集镜像（开着代理下载）**：
   ```
   https://storage.googleapis.com/tensorflow/tf-keras-datasets/cifar-100-python.tar.gz
   ```

**把它也放进 `a100_upload` 文件夹！**
确认大小：
- 精确字节数是 **`169,001,437` 字节**（约 **169.0 MB**，或在电脑上显示为 **161.2 MB / 161M MiB**）。如果你看到只有几十 MB 或者只有 1KB，说明还没下载完成或者下载成了一个报错网页，删掉重下！

### 1.4 下载【第 3 样】：ImageNet 预训练 ResNet-18 权重 `resnet18-f37072fd.pth`（约 45MB）

Step 1（冻结特征）会用到这个 torchvision 官方预训练权重。以下两个链接**内容完全一样**，**任选一个**放进 `a100_upload`：

1. **PyTorch 官方下载地址**（开着代理几秒就能下完）：
   ```
   https://download.pytorch.org/models/resnet18-f37072fd.pth
   ```
2. **GitHub 上的备份链接**（纯 GitHub 地址，我已核实过它的大小与 SHA256 和官方完全一致）：
   ```
   https://github.com/yirenyinjiuzui/cs5495-Xai/releases/download/research-assets-v1/resnet18-f37072fd.pth
   ```
   （如果点链接 2 跳到网页或者打开了一个写着 `.pth` 的 Release 页面，点页面上的文件链接下载即可。）

**文件名保持 `resnet18-f37072fd.pth`**（如果浏览器给你下载成了 `resnet18-f37072fd (1).pth` 也没关系，服务器脚本认名字开头的 `resnet18`，会自动找到并核对哈希）。
精确字节数是 **`46,830,571` 字节**（在电脑上显示约 **44.7 MiB / 45M**，十进制约 **46.8 MB**）。

### 1.5 可选但推荐（30 秒）：在【自己电脑】核对一下这 3 个文件有没有下坏

在打开 VPN 之前核对一遍，能避免连上 VPN 断网后才发现文件没下完、又要退出来重下的麻烦！

> 注意：如果你用的是 Windows PowerShell，本地路径分隔符用 `\`；Mac 终端用 `/`。如果下载到了别的地方，把引号里的路径换成你实际的文件路径（技巧：Mac 可以直接把文件图标拖进终端窗口，它会自动填入完整路径！）。

- **Mac 用户在【自己电脑】的「终端」里运行**（注意把 `cifar-100-python.tar.gz` 前面的文件夹路径确认是 Downloads/a100_upload）：
  ```bash
  md5 -q "$HOME/Downloads/a100_upload/cifar-100-python.tar.gz"
  shasum -a 256 "$HOME/Downloads/a100_upload/resnet18-f37072fd.pth"
  ```
  **正确输出应该是这两串（大小写无所谓）：**
  ```
  eb9058c3a382ffc7106e4002c42a8d85
  f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec
  ```
- **Windows 用户在【自己电脑】的「PowerShell」里运行**：
  ```powershell
  (Get-FileHash -Algorithm MD5 "$HOME\Downloads\a100_upload\cifar-100-python.tar.gz").Hash
  (Get-FileHash -Algorithm SHA256 "$HOME\Downloads\a100_upload\resnet18-f37072fd.pth").Hash.ToLower()
  ```
  **正确输出应该是这两串（第一串全大写是 Windows 的正常风格）：**
  ```
  EB9058C3A382FFC7106E4002C42A8D85
  f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec
  ```
- 如果显示路径找不到（比如用了 Safari 自动解压成了文件夹，或者放桌面了）：只要核对**字节数**对不对（`169,001,437` 和 `46,830,571`），文件本身传上服务器后我们的脚本**还会再算一遍 MD5/SHA256**，不对会直接给你中文提示，绝不会带病运行！

### 1.6 连 VPN 前打勾清单（全部打勾了再往下走！）

- `[ ]` `a100_upload` 文件夹里放好了从 GitHub 下载的 `scientific-agent-skills...zip`（或者它在本地自动解压出来的那个含 `a100_experiments` 和 `skills` 的文件夹）。
- `[ ]` `a100_upload` 里放好了 `cifar-100-python.tar.gz`（约 169 MB / 精确 169,001,437 字节，或已确认 MD5 为 `eb9058...`）。
- `[ ]` `a100_upload` 里放好了 `resnet18-f37072fd.pth`（约 45 MB / 精确 46,830,571 字节，或已确认 SHA256 为 `f37072fd...`）。
- `[ ]` `a100_upload` 文件夹里**没有** `id_ed25519`（私钥）等不该传的文件。
- `[ ]` 电脑桌面上已经存了一份本指南（PDF 或网页保存），或者你把本文看熟记在心。

---

## 第二阶段：连接 aTrust 校园 VPN、上传文件、登录服务器

> **从这里开始，你的电脑会连上学校内网，并且无法再使用代理、无法和我对话、浏览器可能打不开外网网页。这完全正常，按本指南做下去就行，不要慌。**

### 2.1 打开 aTrust 并登录学校 VPN

- 打开你电脑上已经装好的 **aTrust** 客户端（如果还没装，刚才没连 VPN 时可以打开学校官方客户端说明页按系统下载安装：`https://vpn.shu.edu.cn/index/lxrVPNsysm/khd.htm`）。
- 登录学校账号，确认 aTrust 显示已连接校园内网。

### 2.2 【在自己电脑的终端 / PowerShell 里！】上传 `a100_upload` 到服务器

下面命令在【自己电脑】运行（**不是在服务器里运行**！刚打开终端还没 `ssh` 进去时的窗口就是这里）：

**先确认你电脑找得到私钥 `id_ed25519`**（管理员已经给你的公钥配好服务器，你本地要有对应的私钥才能登录）：

- **Mac【自己电脑】终端**先运行这一句检查私钥存在：
  ```bash
  ls -l "$HOME/.ssh/id_ed25519"
  ```
  - 如果显示 `-rw------- ... id_ed25519` 一行，说明私钥在默认位置！
  - 如果提示 `No such file or directory`（不存在）：说明你的私钥放在别的路径（或者管理员让你用指定的私钥文件）。找到那个私钥文件的真实路径，记牢（等下上传和登录命令里加一个参数 `-i 私钥完整路径` 就能用它，例如 `-i "$HOME/Desktop/id_ed25519"`；记得权限要是 `chmod 600`，不要给私钥放到上传文件夹里！）。
- **Windows【自己电脑】PowerShell**运行：
  ```powershell
  dir "$HOME\.ssh\id_ed25519"
  ```
  - 能看到文件列表即可。若提示找不到路径，同样请确认你的私钥存放位置（下面命令末尾可加 `-i "$HOME\Desktop\你的私钥文件名"` 指定）。

**现在执行上传命令（先想好你的服务器用户名，把下面命令中的 `你的用户名` 四个汉字整体替换掉！）**：

- **Mac【自己电脑】终端**：
  ```bash
  scp -P 7899 -r "$HOME/Downloads/a100_upload" 你的用户名@10.10.22.26:~/
  ```
- **Windows【自己电脑】PowerShell**：
  ```powershell
  scp -P 7899 -r "$HOME\Downloads\a100_upload" 你的用户名@10.10.22.26:~/
  ```
  如果你的 `a100_upload` 不在“下载”（Downloads）里（例如放在桌面了），把引号里的路径改成 `$HOME\Desktop\a100_upload`（Mac 对应 `"$HOME/Desktop/a100_upload"`）。

**执行后你会遇到什么（正常情况）：**
1. **第一次连接某台服务器**时，可能会看到一大段英文指纹并问：
   `Are you sure you want to continue connecting (yes/no/[fingerprint])?`
   用键盘输入 `yes`（小写就行）然后按回车。
2. 然后开始滚动文件上传进度（`100%` 代表那个文件传完了）。总共约 700 MB 左右的数据量（GitHub zip + C100 tar.gz + pth），根据校园网到服务器的网速可能需要 **1～15 分钟**。上传期间**别关窗口、别让电脑休眠**。
3. 看到命令行提示符回来（光标闪在下一行，没有红字报错）就是上传完了！

**如果 `scp` 报错怎么办（快速自查表）：**

| 屏幕提示 | 原因与处理办法（都在【自己电脑】做） |
|---|---|
| `ssh: connect to host 10.10.22.26 port 7899: Connection timed out` | aTrust VPN 没连上或者连的是错误的线路。重新连好 aTrust VPN 再试。 |
| `Permission denied (publickey).` | 用户名写错（不是管理员给你的账号名），或者你电脑上的私钥不是当初交给管理员公钥对应的那把，或者私钥不在 `~/.ssh/` 默认位置。若私钥在别处，命令末尾加上 `-i 你的私钥完整路径` 再试。 |
| `-bash: scp: command not found` / `无法将“scp”项识别为 cmdlet...` | Mac 不会缺 scp。Windows 若提示找不到 `scp`：点 `Win` → 设置 → 应用 → 可选功能（管理可选功能/查看功能）→ 点“添加可选功能”/“添加功能” → 在列表里找到 **`OpenSSH 客户端`** → 安装。装完**关掉 PowerShell 重新开一个新的**再敲 `scp`。（这是 Windows 本机图形界面点按钮，不需要服务器 sudo。） |
| `lost connection` 或中途断开 | 重新执行一遍同一条 `scp` 命令即可，已传完/未传完的文件会重新传。 |

### 2.3 【在自己电脑的终端 / PowerShell 里！】SSH 登录进 A100 服务器

上传完后，接着在【自己电脑】的终端/PowerShell 输入（把 `你的用户名` 换成你的账号名；**注意 `-p` 是小写！**）：

- Mac / Windows 命令一样：
  ```bash
  ssh -p 7899 你的用户名@10.10.22.26
  ```
- 若你的私钥不在默认位置，就加上 `-i`，例如：
  `ssh -p 7899 -i "$HOME/.ssh/id_ed25519" 你的用户名@10.10.22.26`

登录成功后：
- 提示符变了（比如 `zhangsan@node1:~$`），恭喜你已经进入【A100 服务器】了！
- **接下来的第三阶段～第五阶段，除特别标注外，全部在【A100 服务器】这个窗口里运行！**
- 如果你中途想验证一下自己是不是还在服务器上，输入 `whoami && pwd` 回车：输出你的服务器用户名和 `/home/你的用户名` 就是对的。

---

## 第三阶段：在服务器上离线安装与自检（不开代理、不用 sudo）

> 以下命令全部在 **【A100 服务器】** 上执行。
> 小技巧：下面代码框里是一片多行的内容时，你可以把整片内容复制下来，在 SSH 窗口里一次粘贴（Mac 终端用 `Command+V`，Windows PowerShell 里鼠标右键一下或 `Ctrl+V` 即可粘贴多行，最后一行结尾有回车就会自动执行）。

### 3.0 先做 5 个一分钟检查（看一眼环境基本情况）

把下面这一整块复制粘贴到【A100 服务器】窗口回车：

```bash
echo "登录用户: $(whoami) | 家目录: $HOME"
echo "----- 上传上来的文件 -----"
ls -lh "$HOME/a100_upload/" || echo "没有找到 ~/a100_upload 目录！请检查第二阶段 scp 是否传成功"
echo "----- 显卡与驱动 -----"
nvidia-smi || echo "nvidia-smi 命令执行失败（请联系管理员确认本节点是否为 GPU 节点）"
echo "----- 家目录剩余空间 -----"
df -h "$HOME"
echo "----- Python 版本 -----"
python3 --version
```

**怎么看这些输出（正常标准）：**
1. `ls -lh ~/a100_upload/` 里能看到：
   - `scientific-agent-skills...zip`（或者它解压出来的文件夹 `scientific-agent-skills.../`）
   - `cifar-100-python.tar.gz`（约 `161M`，`ls -lh` 在 Linux 上按 MiB 显示，`169,001,437` 字节显示 `161M` 是**完全正确**的！）
   - `resnet18-f37072fd.pth`（`46,830,571` 字节在 `ls -lh` 下显示 `45M` 是**完全正确**的！）
2. `nvidia-smi`：能看到 NVIDIA A100 显卡表格。
   - 看一眼右上角 `CUDA Version:` 后面的数字（例如 `12.1` 或 `12.4` 或 `12.8`），我们的脚本会参考它来选适配的 PyTorch 版本。
   - 顺便看哪张卡现在没人用：`Memory-Usage` 接近 `0MiB` 或者很小的那个 GPU 编号（如 `0`、`1`、`2`），记下来，等下可以只指定用这张空闲卡。
   - **不要**去 `kill` 别人的进程！实验室公用服务器，只用空闲的卡。
3. `df -h "$HOME"`：看 `Avail`（可用）那一列。
   - 建议至少有 **50 GB** 空闲空间用来放环境和第一批实验（如果你跑全套 6 个噪声率的 500 轮监督训练，上游默认每个 epoch 存权重，可能要 ~135 GB，第五阶段有省磁盘的分批跑法！）。
4. `python3 --version`：记下显示的版本号（比如 `Python 3.10.12`）。后面万一要走附录 D 的离线 wheel 兜底，会用到它。

### 3.1 解压代码包到一个固定好找的位置（在【A100 服务器】执行）

把下面整块复制粘贴执行（不用自己打字，Python 会自动找到 GitHub zip 并解开，并在你家里建一个好记的快捷入口 `~/a100_repo_link`）：

```bash
python3 - <<'PY'
import glob, os, zipfile
from pathlib import Path

home = Path.home()
up = home / "a100_upload"
dest = home / "a100_code_unpacked"
dest.mkdir(exist_ok=True)

zips = sorted(glob.glob(str(up / "**" / "*scientific-agent-skills*.zip"), recursive=True))
for z in zips:
    print("正在解压:", z)
    with zipfile.ZipFile(z) as f:
        f.extractall(dest)
if not zips:
    print("提示：~/a100_upload 里没找到 zip（如果你上传的是本地解压后的文件夹，下面会自动找到它）。")

def is_root(d: Path) -> bool:
    return (d / "skills" / "zentropy-mcr2" / "scripts" / "hierarchy.py").is_file() and (d / "a100_experiments" / "setup_offline_a100.sh").is_file()

found = None
for base in [dest, up]:
    if base.is_dir():
        for cand in [base] + sorted(p for p in base.rglob("*") if p.is_dir()):
            # 只在解压目录和上传目录里、最多 4 层浅层范围内找，不会翻你的私人目录
            if len(cand.relative_to(base).parts) <= 4 and is_root(cand):
                found = cand
                break
    if found:
        break
# 兜底：如果用户直接把代码文件夹放在了 ~/ 第一层（例如 ~/scientific-agent-skills-xxx）
if found is None:
    for cand in sorted(p for p in home.iterdir() if p.is_dir()):
        if cand.name.startswith("scientific-agent-skills") and is_root(cand):
            found = cand
            break

assert found is not None, "没找到解压出的代码目录！请检查 ~/a100_upload 里是否有 GitHub 下载的代码 zip。"
link = home / "a100_repo_link"
if link.is_symlink() or link.is_file():
    link.unlink()
if not link.exists():
    os.symlink(str(found), str(link))
print("代码根目录在：", found)
print("已建好固定入口：~/a100_repo_link ->", found)
PY
```

**正常看到最后两行类似：**
```
代码根目录在： /home/你的用户名/a100_code_unpacked/scientific-agent-skills-...
已建好固定入口：~/a100_repo_link -> /home/你的用户名/a100_code_unpacked/scientific-agent-skills-...
```
> 万一 `found` 那行报错说没找到：用 `ls -la ~/a100_upload` 看看是不是 `scp` 时把 `scientific-agent-skills...zip` 传到了 `~/` 而不是 `~/a100_upload/`。如果它放在了 `~/`，在【服务器】执行一句 `mv ~/scientific-agent-skills*.zip ~/a100_upload/`，然后重新执行一遍上面 3.1 这整块即可！

### 3.2 一键离线摆放代码、数据、权重，并安装/检查 Python 环境

#### 第一步先试这个（方法 A：自动尝试直连国内 PyPI 镜像，不用代理！）

**为什么它能解决“服务器不能连代理”？**
你说“服务器不能连代理、所以连不上 GitHub”，通常是因为学校内网服务器直连不了 `github.com`、Google、PyTorch 官方下载站（`download.pytorch.org`），但**很多高校服务器在不走代理的情况下，是可以直接访问国内的清华/阿里软件镜像站的**（`pypi.tuna.tsinghua.edu.cn`）！
- 我已确认 PyPI 官方源（也就是清华/阿里 PyPI 镜像同步的源）上的 `torch==2.5.1` Linux x86_64 安装包（约 900MB 的那个）**本身就是 CUDA 12.4 GPU 版本**（附带 `nvidia-cudnn-cu12` 等 GPU 运行库，支持 A100 sm_80）！
- 我的离线脚本会自动探测：服务器不连代理能不能打开清华镜像？能就直接从镜像装（**全程不访问 GitHub、不访问 `download.pytorch.org`、不用代理**）；如果连不上，它会停下来告诉你，不会瞎试。

在【A100 服务器】运行这一句（复制整块）：

```bash
INCOMING_DIR="$HOME/a100_upload" \
CODE_ROOT_OVERRIDE="$HOME/a100_repo_link" \
bash "$HOME/a100_repo_link/a100_experiments/setup_offline_a100.sh"
```

**脚本会自动做这些（你可以看着屏幕一步步过）：**
1. `[1/6]` 把 `skills/zentropy-mcr2` 和 `a100_experiments` 放到 `$HOME/zentropy_mcr2_ws/` 下（保持两者在同一个父目录，这样脚本能自动找到 skill）。
2. `[2/6]` 从包里的本地 git bundle 恢复出**未修改的官方上游 MCR²** 到 `$HOME/mcr2_a100_work/MCR2`，并且 `git rev-parse HEAD` 是 `78d3c45ed8e985c516d3c20c14cdd7f95e8a1126`、`git status` 干净。
3. `[3/6]` 把包里的 CIFAR-10 放好，把你传的 `cifar-100-python.tar.gz` 解压好，**逐个核对官方 MD5**，并建好 skill 目录的软链接。
   - 如果这步报“MD5 不对”或“文件缺失”，会直接用中文告诉你是哪个文件有问题、让你重新下哪一个，**绝不会带病往下跑**。
4. `[4/6]` 把你的 `resnet18-f37072fd.pth` 放到 `$HOME/mcr2_a100_work/weights/`，核对官方 SHA256，并顺便在 `~/.cache/torch/hub/checkpoints/`（也在你自己的家目录 `/home` 下，合规）放好软链接。
5. `[5/6]` 尝试建独立虚拟环境 `$HOME/mcr2_a100_work/venv`（就算系统缺 `python3-venv` 不能 `python3 -m venv` 直接建，它会自动用 `--without-pip` + 包内自带的离线 pip wheel 建环境，**完全不需要 sudo**！）。
   - 判断 `nvidia-smi` 版本与 Python 版本自动装 PyTorch：
     - Python 是 `3.9`～`3.12` 且 `nvidia-smi` 显示 CUDA Version >= `12.4`（或驱动支持更新）-> 装 `torch==2.5.1` + `torchvision==0.20.1`（PyPI/镜像的 cu124 版）。
     - `nvidia-smi` 显示 CUDA Version 是 `12.1`～`12.3`，或者服务器 Python 是 `3.8`（且 Python < 3.13）-> 装 `torch==2.4.1` + `torchvision==0.19.1`（PyPI/镜像的 cu121 版）。
     - 如果服务器 Python 是 `3.13` -> 自动选 `torch==2.6.0` + `torchvision==0.21.0`（PyPI/镜像 cu124 版，因为 2.5.1 和 2.4.1 没有适配 Python 3.13 的 wheel）；如果 Python 是 `3.14` 或更高，脚本会自动找本机已有的 `python3.13`～`python3.10` 来建虚拟环境。
     - 如果你机器驱动特殊想手动指定版本，可在最前面加变量（例如 `TORCH_VERSION=2.4.1 TORCHVISION_VERSION=0.19.1`）。
6. `[6/6]` 严格离线自检：**在自检 Python 进程里直接禁止一切网络 socket 连接**！
   - 包括测试了上游 `train_func.load_trainset` 底层用到的 `CIFAR10(..., download=True)`、`CIFAR100(..., download=True)` —— 因为上游训练脚本里写死了 `download=True`，本步在**禁网状态**下通过，**就等于 100% 保证你以后跑训练时它只会读本地数据，绝不会卡在联网下载上！**
   - 测试 CUDA 是否可用、GPU 算力（A100 应为 `8.0`）、上游未修改模块导入（含 `cv2`/`sklearn`/`progressbar2`/`tqdm`）、skill 离线加载器、ImageNet 权重加载。

**成功标准：屏幕最后出现这一行大字！**
```
================= OFFLINE SELF-CHECK PASSED =================
```
同时脚本会生成环境变量文件 `~/mcr2_a100_work/use_env.sh`。

**如果方法 A 在 `[5/6]` 提示“服务器直连不了清华/阿里镜像或 PyPI”（而且你没有已有环境）怎么办？**
别担心，代码、数据和权重在前面的 `[1/6]~[4/6]` **都已经离线放好了**，不会丢！你有下面两个办法二选一：
- **先看有没有现成环境 -> 接着看 3.2 方法二（`ENV_MODE=existing`）**
- **如果机器里也没有任何装好的 CUDA torch 环境（纯断网机器） -> 翻到本文【附录 D：100% 纯断网离线 wheel 包安装法】**（需要在下一回合暂时断开 VPN 回自己电脑下载 wheel，全程不用代理连 GitHub）。

#### 方法二：服务器上已经有 conda / 装好了 CUDA torch 的环境时（直接用现成的，最快）

在【A100 服务器】先查一查机器上有什么现成的 conda 或 Python 环境：

```bash
command -v conda || true
ls -d /opt/conda /opt/miniconda* /opt/anaconda* "$HOME/miniconda3" "$HOME/anaconda3" 2>/dev/null || true
```

- **情况 1：上面有输出 conda 的路径（例如 `conda` 命令可用，或显示 `/opt/conda`）**
  先激活 conda，看有哪些环境：

  把下面整块复制到【A100 服务器】运行（它会自动找到 `conda.sh` 并列出已有环境列表）：
  ```bash
  if command -v conda >/dev/null 2>&1; then CONDA_SH="$(conda info --base)/etc/profile.d/conda.sh";
  elif [ -f /opt/conda/etc/profile.d/conda.sh ]; then CONDA_SH=/opt/conda/etc/profile.d/conda.sh;
  elif [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then CONDA_SH="$HOME/miniconda3/etc/profile.d/conda.sh";
  fi
  source "$CONDA_SH"
  conda env list
  ```
  `conda env list` 会列出所有环境的名字和路径，比如 `base`、`pytorch`、`mcr2`、`torch_env` 等。
  **选一个你认为装了 PyTorch 的环境**（先试名字里带 `torch` 或 `pytorch` 的，或者直接试 `base`），**先测试它有没有 CUDA 版 torch**。例如你想用 `base`（想试别的名字就把 `base` 换掉）：

  ```bash
  conda activate base
  python -c "import torch, torchvision; print('torch=', torch.__version__, 'torchvision=', torchvision.__version__, 'CUDA可用=', torch.cuda.is_available())"
  ```
  - 如果输出末尾显示 **`CUDA可用= True`**（大小写是 `True`），太好了！直接运行下面这条用现成环境完成整理和自检（数据那步如果已经放好了会直接秒过复用）：

    ```bash
    INCOMING_DIR="$HOME/a100_upload" \
    CODE_ROOT_OVERRIDE="$HOME/a100_repo_link" \
    ENV_MODE=existing PY="$(command -v python)" \
    bash "$HOME/zentropy_mcr2_ws/a100_experiments/setup_offline_a100.sh"
    ```
    这里 `ENV_MODE=existing` 只会补齐缺失的小工具包（如缺 `cv2` 或 `progressbar2` 才装），不会升级你环境里已经有的 `torch`/`numpy`。如果你确定环境所有依赖都已配齐、连这些检查安装也不想让它碰，可以把 `ENV_MODE=existing` 改成 `SKIP_ENV_SETUP=1`（它会跳过所有 pip 安装步骤，直接做离线自检）。

    同样看到 **`OFFLINE SELF-CHECK PASSED`** 就成功了！
  - 如果输出 `CUDA可用= False`，说明这个环境里的 torch 是 CPU 版，**请换 `conda env list` 里另一个环境试试**（把 `conda activate base` 里的 `base` 换成别的环境名再执行 `python -c "import torch; ..."` 测试）。所有现有环境都不行的话，回去做 **方法一**（新建干净 venv 装镜像版 torch），或者去【附录 D】。

---

## 第四阶段：GPU 冒烟测试（验证链路通了，再跑正式实验）

> **严肃提醒：**
> 我在制作脚本的工作机上**没有 A100、没有你的 SSH 通道**，所以我没有在你的 A100 上实测过运行耗时和精度。以下给出的预估时间仅供你心里有数，以你机器实测为准。
> `SMOKE=1` 冒烟模式跑的是**真实 CIFAR 图片**，但只跑极短的轮数（1～2 个 epoch），目的**只是验证 GPU、CUDA、数据加载、checkpoint 保存和评测代码能一路跑通**，**它打印出来的精度/聚类分数没有任何科学意义，绝对不能写进论文或当成方法效果！**

### 4.1 恢复环境变量（在【A100 服务器】执行）

每次新登录服务器（或新开一个终端窗口）准备做实验时，都先执行这一句恢复路径：

```bash
source "$HOME/mcr2_a100_work/use_env.sh"
echo "解释器 PY = $PY"
"$PY" -c "import torch; print('CUDA:', torch.cuda.is_available(), '可见卡数:', torch.cuda.device_count())"
```
正常应该看到 `CUDA: True`。如果新开窗口没 `source` 这一句，或者环境是 conda 的（`use_env.sh` 里写的是你最后成功的 `PY` 路径），如果 conda 环境重开窗口找不到包，请先 `conda activate 你的环境名` 再 `export PY="$(command -v python)"`。

### 4.2 选一张空闲 GPU 来跑（避免和别人抢卡）

运行 `nvidia-smi` 看一下哪块卡 `Memory-Usage` 基本为 0 且 `GPU-Util` 为 0%。
假设你想用 **GPU 编号 1**（请换成你亲眼看到空闲的真实编号！如果 0 号空就用 0），设置：

```bash
export CUDA_VISIBLE_DEVICES=1
```
> 解释：这行的意思是告诉你的程序“只能用物理编号 1 的这块卡”。设了这个之后，程序内部看到的卡就是 `cuda`（第 0 号），所以后面的实验脚本保持 `--device cuda`（`run_a100_pipeline.sh` 默认就是 `--device cuda`）就可以，不用再改脚本。

### 4.3 推荐用 `tmux` 跑，防止 SSH 掉线把实验打断（若有 `tmux`）

SSH 连内网服务器时，万一你电脑休眠、校园 VPN 抖动断开，没放 `tmux` 里的训练就会跟着被杀掉。

先在【A100 服务器】检查有没有 `tmux`：
```bash
command -v tmux
```
- **如果有输出路径（比如 `/usr/bin/tmux`）**：
  - 开启一个名叫 `a100test` 的新会话（复制执行）：
    ```bash
    tmux new -s a100test
    ```
    回车后看起来像是进了一个全新的终端窗口，**在接下来这个 tmux 窗口里运行冒烟命令**（继续用 `4.1` 的 `source` 和 `export CUDA_VISIBLE_DEVICES` 恢复一下环境）：
    ```bash
    source "$HOME/mcr2_a100_work/use_env.sh"
    export CUDA_VISIBLE_DEVICES=1   # 改成你想用的空闲卡号！
    OUT_ROOT="$WORK_DIR/smoke_test" SMOKE=1 SUP_LCR_LIST=0.3 MM_LCR_LIST=0.3 \
      bash "$SKILL_REPO_DIR/a100_experiments/run_a100_pipeline.sh"
    ```
    （这里设了固定的 `OUT_ROOT="$WORK_DIR/smoke_test"`，方便下面对照找结果；如果你之前跑过一次 `smoke_test`，换个新名字比如 `"$WORK_DIR/smoke_test2"` 或直接不设 `OUT_ROOT` 让它自动按时间建目录都可以。）
  - **怎么从 tmux 窗口里出来但不让训练停止？**
    按键盘：先按住 `Ctrl` 按一下 `b`（两个键一起按），松开，然后再单独按一下字母 `d`。
    屏幕会提示类似 `[detached (from session a100test)]`，表示训练在服务器后台继续跑，你可以安全 `exit` 退出 SSH 甚至断开 VPN！
  - **下次连上服务器后怎么回到这个训练画面看进度？**
    1. `ssh -p 7899 你的用户名@10.10.22.26` 登录服务器
    2. 在服务器上运行 `tmux attach -t a100test` 就回到那个窗口了！
- **如果服务器没有 `tmux`（没有输出路径）**：不要 `sudo` 安装，用 `nohup` 后台运行法（把下面两行一起复制到【A100 服务器】）：

  ```bash
  source "$HOME/mcr2_a100_work/use_env.sh"
  export CUDA_VISIBLE_DEVICES=1   # 改成你想用的空闲卡号！
  OUT_ROOT="$WORK_DIR/smoke_test" SMOKE=1 SUP_LCR_LIST=0.3 MM_LCR_LIST=0.3 \
    nohup bash "$SKILL_REPO_DIR/a100_experiments/run_a100_pipeline.sh" > "$WORK_DIR/smoke_test.log" 2>&1 &
  echo "已在后台启动，日志文件在：$WORK_DIR/smoke_test.log"
  ```
  - 想看实时日志（看最新进展）：`tail -n 50 "$WORK_DIR/smoke_test.log"`；想看它是不是还在跑：`jobs -l`（或者 `ps -ef | grep run_a100_pipeline`）。

**冒烟跑成功的标志**：日志最后出现：
```
全部所选模块执行完毕。产物根目录: ...
```
如果中途报 `CUDA out of memory`（显存不够），通常不是 A100 太小，而是**你选的这张卡上有别人正在跑的程序占了很多显存**。再用 `nvidia-smi` 看一眼哪张卡空，把 `CUDA_VISIBLE_DEVICES` 改成另一张空闲的卡号重跑即可。

---

## 第五阶段：正式跑实验、看结果、把结果拷回自己电脑

更完整的原理说明、参数含义、论文参考设定和超参数表都在服务器上的 **`$HOME/zentropy_mcr2_ws/a100_experiments/A100_RUNBOOK.md`** 里（它在服务器上可以直接阅读）：

```bash
# 在【A100 服务器】运行，查看手册（按空格往下翻页，看够了按 q 键退出查看器！）
less "$SKILL_REPO_DIR/a100_experiments/A100_RUNBOOK.md"
```
> 新手常忘：按 `q` 是退出 `less` 阅读器！（如果卡住乱敲了别的，按 `Ctrl+C` 再按 `q` 就能出来。）

### 5.1 正式长跑前的两件事（重要！）

1. **每次新开 SSH 终端先恢复环境变量**（跑正式实验前都执行一次）：
   ```bash
   source "$HOME/mcr2_a100_work/use_env.sh"
   # 选择你通过 nvidia-smi 确认空闲的显卡编号，假设是 1：
   export CUDA_VISIBLE_DEVICES=1
   ```
2. **注意磁盘配额！（上游 `train_sup.py` 会存很多 checkpoint）**
   - 上游未修改的 `train_sup.py` 每训完 1 个 epoch 就会存一个约 **45MB** 的权重文件。它官方设定是 `epo=500`（500 轮）！
   - 算一笔账：1 组噪声率（`lcr`）500 轮 ≈ **22 GB** 权重；`run_a100_pipeline.sh` 默认 `SUP_LCR_LIST="0.0,0.1,0.2,0.3,0.4,0.5"` 一共 **6 组**，不算 CE 基线（CE 脚本每隔 20 轮存一次，省很多）就需要大约 **130GB+** 空间。
   - 很多实验室 `/home` 个人配额有限！**不要一上来就闭眼跑默认 6 组！** 建议按你实际需要挑选噪声率（例如先跑 `0.0` 干净基线和 `0.3` 两组）：
     ```bash
     # 在【A100 服务器】（已 source use_env.sh）—— 示例：先跑噪声率 0.0 和 0.3
     SUP_LCR_LIST="0.0,0.3" MM_LCR_LIST="0.0,0.3" \
       bash "$SKILL_REPO_DIR/a100_experiments/run_a100_pipeline.sh"
     ```
   - `run_a100_pipeline.sh` 每次运行会自动在 `$WORK_DIR`（即 `~/mcr2_a100_work`）下建一个 `results_年_月_日_时_分_秒` 的新文件夹存放结果，不会覆盖上一次的结果。
   - **默认开启哪些模块（不在长后台死跑几十万步）**：
     - `A`：冻结 ImageNet 特征（Step 1）+ 层级编码长度 MM（Step 2），默认开启，算得快，最快出结果；
     - `B`：未修改的上游 `train_sup.py`（监督 MCR² 目标，在训练标签上加噪声 `lcr`）+ 我们的干净离线评测器，默认开启；
     - `C`：交叉熵（CE）基线（用我们自己的 `train_ce_gpu.py`，因为上游仓库那个版本本身没有 CE 训练脚本），默认开启，对齐论文参数表 preset；
     - 非常耗时的自监督 `train_selfsup.py`（100 epoch、约 25 万步）**默认是关闭的**（`RUN_UPSTREAM_SELF_SUP=0`），等你确认前面跑通、磁盘够、时间够，再按 `A100_RUNBOOK.md` 第 7 节打开。

### 5.2 想看点小规模快速出结果的其他实验

`A100_RUNBOOK.md` 里第 4～8 节写了每个模块单独怎么跑。最常用的单独跑法（先 `source "$HOME/mcr2_a100_work/use_env.sh"`）：

```bash
# 只跑 A 模块（冻结 ImageNet 特征 + 层级 MM，不跑监督 500 轮大训练，最快出正式数据结果！）
RUN_FROZEN=1 RUN_UPSTREAM_SUP_NOISE=0 RUN_CE_BASELINE=0 \
  bash "$SKILL_REPO_DIR/a100_experiments/run_a100_pipeline.sh"
```
这是全实验室最短路径拿到真实 CIFAR-10/CIFAR-100 特征上编码长度层级优化指标的方法，适合第一天先跑一组看结果。

### 5.3 把结果拷回你自己电脑（两端各敲一条，别搞反方向）

结果都在服务器 `~/mcr2_a100_work/` 下。只拷结果小文件（JSON 指标表）而不拷几十个 GB 的模型 `.pt` 权重，只需要几秒！

**第 1 步：在【A100 服务器】打包所有实验 JSON 结果：**
```bash
python3 - <<'PY'
from pathlib import Path
import tarfile

work = Path.home() / "mcr2_a100_work"
out = Path.home() / "all_results_json.tar.gz"
with tarfile.open(out, "w:gz") as tf:
    for p in work.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(work)
        # 跳过 venv 环境、离线解包缓存目录、上游 MCR2 代码目录
        if any(part in ("venv", "offline_unpack", "MCR2") for part in rel.parts):
            continue
        if p.suffix in (".json", ".jsonl") or p.name == "params.json":
            tf.add(p, arcname=str(rel))
print("打包完成 ->", out, "大小 MB =", round(out.stat().st_size / 1048576, 2))
PY
```

**第 2 步：在【自己电脑】（Mac 终端 / Windows PowerShell，已连 aTrust VPN）把压缩包拉回电脑的“下载”文件夹：**
- 记住现在是打开【自己电脑】的终端/PowerShell 运行！（如果你当前窗口还在服务器里，先敲 `exit` 回车退回自己电脑再敲下面的 `scp`！）
- Mac【自己电脑】：
  ```bash
  scp -P 7899 你的用户名@10.10.22.26:~/all_results_json.tar.gz "$HOME/Downloads/"
  ```
- Windows【自己电脑】PowerShell：
  ```powershell
  scp -P 7899 你的用户名@10.10.22.26:~/all_results_json.tar.gz "$HOME\Downloads\"
  ```
拉回来后：
- 在 Mac 上双击 `~/Downloads/all_results_json.tar.gz` 就会解压出文件夹；
- 在 Windows 上右键该文件 → “全部解压缩...”（Windows 11 资源管理器右键菜单或 PowerShell 里 `tar -xzf "$HOME\Downloads\all_results_json.tar.gz" -C "$HOME\Downloads\results_json"`）。
里面 `clean_offline_eval/*/clean_eval_*.json`（`eval_upstream_ckpt.py` 产出的汇总 JSON）记录了聚类 `clustering_vs_clean_test_labels` 和有监督分类准确率 `supervised_classification_accuracies_not_clustering`（里面各键名带 `*_class_acc`）；`frozen_hier_mm/*/` 下的 `*.json` 记录了冻结特征的层级编码长度 MM 结果。**注意：`*_class_acc` 是分类准确率，不是聚类 ACC；纯 `flat` 星树上的 `m2_soft`/`m2_hard` 是 `None`（N/A）不是 `0`；`balanced` 树的 20 个分支不是官方超类！** 细节见 `A100_RUNBOOK.md` 开头的红线说明。

---

## 第六阶段：连上 VPN 遇到报错、想找我（AI）帮忙时怎么做

因为你一连校园 VPN 我就失联了，按下面 4 步走就能安全回来找我：

1. **先确认你正在跑的正式训练不会丢**：
   - 如果你是用我教的 `tmux` 或 `nohup` 跑的训练，它们在后台自己跑，退出 SSH 不受影响。
2. **【在服务器窗口】敲 `exit` 回车退出 SSH**（多敲一次 `exit` 直到看到本地电脑提示符，退回【自己电脑】）。
3. **在【自己电脑】断开 aTrust VPN**（打开 aTrust 客户端点“断开”或退出）。
4. **打开你平时用来上 GitHub / 和我聊天的代理**，然后回来找我。
   - 发给我的内容：
     1. 你卡在哪一步（例如：“方法 A `setup_offline_a100.sh` 跑到 `[6/6]` 报错”或“`train_sup.py` 跑第 5 个 epoch 报错”）；
     2. **屏幕上最后 30～50 行报错文字（红色或 `Traceback` 开头那一大段）**，用鼠标选中复制直接粘贴给我。
   - 也可以在【服务器】上（在 `exit` 断开前顺手执行这句收集一下环境信息再 `exit`）：
     ```bash
     nvidia-smi; df -h "$HOME"; source "$HOME/mcr2_a100_work/use_env.sh" 2>/dev/null || true; "$PY" -c "import torch, torchvision; print('torch', torch.__version__, 'tv', torchvision.__version__, 'cuda?', torch.cuda.is_available(), 'cudaVer', torch.version.cuda)" 2>&1 || true
     ```
   - **安全底线：发报错时不要包含 `id_ed25519` 文件内容，不要上传私钥文件！**

---

## 附录 D：服务器 100% 断外网、也没有现成 torch 时 —— 纯离线 wheel 包安装法

> 只有同时满足下面两条时才需要走这一步（否则正文 3.2 的方法一/二更快更简单）：
> 1. 在服务器上运行 `setup_offline_a100.sh` 时提示服务器连不上清华/阿里镜像（或你自己实测 `curl -I https://pypi.tuna.tsinghua.edu.cn/simple` 超时）；
> 2. 服务器上现有的任何 conda / python 环境也没有 `torch.cuda.is_available() == True`（没有能用的 CUDA torch）。

### D.1 第一次连 VPN 时在【服务器】记下两个信息（记在纸上或手机备忘录）

登录服务器后运行：
```bash
python3 --version
nvidia-smi | head -n 10
```
- 把 `Python 3.x.y` 中的 `3.x` 记下来（例如 `Python 3.10.12` → 记 **`3.10`**；`Python 3.11.7` → 记 **`3.11`**；`Python 3.12.x` → 记 **`3.12`**）。
- 看一眼 `nvidia-smi` 右上角 `CUDA Version:`（例如 `12.4` 或 `12.1`）。
- 然后在【自己电脑】的【本机终端】敲 `exit` 退出 SSH，**断开 aTrust VPN**，**打开你平时的代理**恢复外网。

### D.2 在【自己电脑】（未连校园 VPN、正常上网）下载 Linux 版离线 wheel 包

包里的 `a100_experiments/download_wheels_for_a100.py` 我已经写好了（就在你第一阶段下载的 GitHub zip 解压目录里的 `a100_experiments/` 文件夹内；如果你现在手上没解压它，也可以用浏览器直接下载这个小脚本）：

小脚本直链（浏览器右键“链接另存为”保存为 `download_wheels_for_a100.py`）：
```
https://raw.githubusercontent.com/yongxi-chen/scientific-agent-skills/arena/dac35467-scientific-agent-skills/a100_experiments/download_wheels_for_a100.py
```
> 如果浏览器打开是一堆文字代码而不是下载文件：按 `Ctrl+S`（Mac `Command+S`）把它保存为 **`download_wheels_for_a100.py`**（保存类型选“所有文件”，不要存成 `.txt`！）。

在【自己电脑】终端/PowerShell 中，先 `cd` 到这个 `.py` 文件所在的文件夹（小技巧：`cd ` 后面空格，把放脚本的文件夹拖进终端窗口再按回车）。

然后运行（`3.10` 换成你在 D.1 记下的服务器 Python 版本号前两位！）：

- 如果服务器 `CUDA Version` 是 **`12.4` 或更高**（或者 `12.8` 之类的新驱动），默认跑：
  ```bash
  python3 download_wheels_for_a100.py --server-python 3.10
  ```
  （Windows 本机如果提示没有 `python3` 这个命令，就把开头的 `python3` 换成 `python` 再运行。）
- 如果服务器 `CUDA Version` 是 **`12.1`～`12.3`**，加上 `--cuda cu121`：
  ```bash
  python3 download_wheels_for_a100.py --server-python 3.10 --cuda cu121
  ```
  （如果服务器 Python 是 `3.8`，脚本会自动帮你换成兼容 3.8 的 `torch 2.4.1` 版本。）

**这个脚本干了什么（你不用操心细节）：**
- 它自动用 `--platform manylinux...` 告诉 pip：“**不要下 Mac/Windows 版的包，必须下 Linux x86_64 服务器的版本**”（新手自己在 Mac 上用普通 `pip download` 最常犯的错就是下了 Mac 安装包到 Linux 服务器装不上！）；
- 它默认自动依次尝试 **清华 PyPI 镜像 → 阿里镜像 → PyPI 官方源**下载 `torch`（含自带 CUDA 运行库）、`torchvision`、`scikit-learn`、`opencv-python-headless`、`tqdm`、`progressbar2`、`numpy`、`scipy`、`pillow` 以及离线引导用的 `pip==24.3.1`；
- 总共会下载约 **2.5～3.2 GB** 文件（保存到你当前目录下的 `wheelhouse_py3.10/wheelhouse/` 文件夹，已下载过的会自动跳过），最后会在**当前目录**生成一个打包好的单个压缩文件：
  **`wheelhouse_py3.10.zip`**（如果是 `3.11` 就叫 `wheelhouse_py3.11.zip`，以此类推）。
- 看到屏幕最后打印 `================= 下载完成 =================` 就是好了。

### D.3 重新连 aTrust VPN，把离线 wheel 压缩包传上服务器（在【自己电脑】执行）

1. 打开 **aTrust VPN** 连上学校内网。
2. 在【自己电脑】终端/PowerShell 运行（把文件名里的 `3.10` 换成你实际的版本号，路径假设下在了当前下载目录 `$HOME/Downloads/` 或你放脚本的当前目录）：
   - Mac【自己电脑】（以下假设 zip 在你当前终端所在目录，若不在可改成实际路径）：
     ```bash
     ls -lh wheelhouse_py*.zip
     scp -P 7899 wheelhouse_py3.10.zip 你的用户名@10.10.22.26:~/
     ```
   - Windows【自己电脑】PowerShell：
     ```powershell
     dir wheelhouse_py*.zip
     scp -P 7899 wheelhouse_py3.10.zip 你的用户名@10.10.22.26:~/
     ```
   （如果 zip 在你的“下载”里，把 `wheelhouse_py3.10.zip` 写成 `"$HOME/Downloads/wheelhouse_py3.10.zip"`（Win 用 `$HOME\Downloads\...`））

### D.4 在【A100 服务器】用纯离线模式装环境（`--no-index`，绝不碰网络）

先 `ssh -p 7899 你的用户名@10.10.22.26` 登录进服务器（若已在里面跳过）。

然后执行（**把 `wheelhouse_py3.10.zip` 的名字改成你实际上传的版本名**，脚本会自动解压它并从里面离线装包）：

```bash
# 先把上传到家目录的离线 wheel 压缩包挪进 ~/a100_upload（脚本会在那里自动找 *wheelhouse*.zip）
mkdir -p "$HOME/a100_upload"
if ls "$HOME"/wheelhouse_py*.zip >/dev/null 2>&1; then
  mv "$HOME"/wheelhouse_py*.zip "$HOME/a100_upload/"
fi

# 如果 ~/a100_repo_link 还没建，请先回到 3.1 复制那一段 Python 代码执行一下；建好后运行下面这句：
CODE_ROOT_OVERRIDE="$HOME/a100_repo_link" \
ENV_MODE=offline \
INCOMING_DIR="$HOME/a100_upload" \
bash "$HOME/a100_repo_link/a100_experiments/setup_offline_a100.sh"
```
（`CODE_ROOT_OVERRIDE` 是指定源码位置；运行后代码也会自动同步一份到 `$HOME/zentropy_mcr2_ws` 下。）

同样地，看到 **`OFFLINE SELF-CHECK PASSED`** 就代表纯离线安装 100% 成功！接着回正文【第四阶段】继续跑 GPU 冒烟测试。

---

## 附：常用排错速查表（在【A100 服务器】遇到时的第一反应）

| 现象 / 报错关键词 | 最常见原因 | 怎么解决（不违反实验室规定） |
|---|---|---|
| `permission denied` 运行 `.sh` 提示没有执行权限 | 你 `bash xxx.sh` 还是直接 `./xxx.sh` 了？ | 一律用 `bash 脚本路径.sh` 来运行，不需要 `chmod` 权限。 |
| `bash .../setup_offline_a100.sh` 报 `No such file or directory` | 没先跑 3.1 的解压块，或者路径抄漏了 | 复制本文 3.1 那段 `python3 - <<'PY' ... PY` 先跑一遍解压并建好 `~/a100_repo_link` 固定入口。 |
| 提示缺 `python3-venv` / `ensurepip` | 最小化 Linux 镜像 | 别用 `sudo`！`setup_offline_a100.sh` 在 `ENV_MODE=auto` 或 `offline` 里已经写好了 `--without-pip` + 内置 `pip` wheel 引导，会自动处理。 |
| `torch.cuda.is_available()` 返回 `False` | 装成了 CPU 版 torch，或驱动与 wheel CUDA 版本不匹配，或当前环境不是你激活的 conda 环境 | 先运行 `nvidia-smi` 确认 GPU 和驱动在；如果是在 venv 里（`source use_env.sh` 后的 `$PY`），看 `python -c "import torch; print(torch.__version__, torch.version.cuda)"` 是否带 `+cu121` 或 `+cu124`；若是 `+cpu`，删掉那个 `$HOME/mcr2_a100_work/venv` 里装坏的 torch 换国内镜像重装（镜像 `pypi.tuna...` 上的 `torch==2.5.1` 是 `+cu124` 版，不是 CPU 版！或者选 3.2 方法二用现成 conda 环境）。 |
| 训练时报 `nvidia-cudnn...` 或 `no kernel image` | 装到了非常老的 `torch==1.5`（上游 requirements.txt 里写的是 1.5） | **千万别在 A100 上跑 `pip install -r requirements.txt`！** 上游那个 `requirements.txt` 是给 2020 年显卡写的，不支持 A100（sm_80）。我们的离线脚本只装 torch 2.4/2.5，保持上游代码原样不动就能跑。 |
| 训练时卡住不动、报错 `cs.toronto.edu` 或 `download` | 没跑我们的离线 setup 自检，或者数据路径传错，或者上游默认路径 `./data/` 和 `--data_dir` 不一致 | 用 `run_a100_pipeline.sh` 跑（它已经自动传了正确的 `--data_dir "$UPSTREAM_DATA_DIR"` 给上游）。并且只要 `setup_offline_a100.sh` 自检 `OFFLINE SELF-CHECK PASSED` 过了，就证明数据 MD5 完全正确，上游 `download=True` 不会联网。 |
| `train_func.py` 或 `cluster.py` 报 `'module' object is not callable` 关于 `progressbar` | 装成了 `progressbar==2.5` 而不是 `progressbar2` | 我的脚本装的都是 `progressbar2`，并且提供了 `offline_wheels_pure/` 离线包。如果你自己手动装错过，用 `$PY -m pip uninstall -y progressbar` 后重装 `progressbar2`（可用 `--no-index --find-links "$HOME/zentropy_mcr2_ws/a100_experiments/offline_wheels_pure" progressbar2` 离线装）。 |
| `df -h ~` 显示磁盘快满了 / `No space left on device` | 上游 `train_sup.py` 500 轮存了 500 个约 45MB 的 checkpoint | 不要强删正在写的模型。先暂停当前训练（或 Ctrl+C 在 tmux 里停），`du -sh ~/mcr2_a100_work/results_*` 看看哪几个旧结果文件夹最大；确认那些旧实验的 `clean_offline_eval` 结果已经生成/备份好后，可以把不再需要的中间 `checkpoints/model-epoch*.pt` 清掉腾空间。以后用 `SUP_LCR_LIST="..."` 少选几个噪声率分批跑。 |
| 有人建议你用 `less`/`vim` 看文件你退不出来 | 卡在查看器里 | 按 `Esc`，然后输入 `:q!` 再按回车（能退出 `vim`）；或者直接连按 `q` 键 + `Ctrl+C` 退出 `less`。**别随便在 `vim` 里改上游代码！** |

> 最后再次提醒：`A100_RUNBOOK.md` 里的论文 Table 1、Table 7 参考数字以及冻结特征参考锚点（PCA64 EVR 等）都是**原论文/参考基准数值**，不是我在这台无 A100 的机器上测出来的，请以你在真实 CIFAR 数据上跑出来的干净离线评测结果为准。
