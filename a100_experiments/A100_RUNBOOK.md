# Zentropy × MCR²（MCR² + zentropy skill）A100 GPU 服务器实验手册

> **【实验室 `10.10.22.26`（SSH 端口 `7899`）用户请先读这里！】**
> 如果你的实验室服务器**不能开代理、不能连 GitHub**、需要连 **aTrust 校园 VPN** 才能 SSH 登录，且**没有 sudo 权限**：
> 请直接使用同目录下的 **零基础离线专用手册 [`A100_OFFLINE_BEGINNER_GUIDE.md`](./A100_OFFLINE_BEGINNER_GUIDE.md)** 和离线脚本 **`setup_offline_a100.sh`**！
> 代码、`skills/zentropy-mcr2/`、本 `a100_experiments/` 和 CIFAR-10 已打包在 GitHub 分支 **`arena/dac35467-scientific-agent-skills`** 中供你浏览器直接下载，服务器全程不需要访问 GitHub。
>
> 适用对象：NVIDIA A100（sm_80，40GB 或 80GB 显存）Linux 服务器，支持 bash。
> 本文配套脚本目录：`a100_experiments/`，配套 skill 目录：`skills/zentropy-mcr2/`。

---

## 0. 先读：范围、诚实声明与四条红线

### 0.1 范围与未实测声明（务必知悉）

- **本工作区当前机器没有 A100、没有 CUDA、也没有到你服务器的 SSH 通道。** 因此本手册作者**没有在 A100 上实测任何耗时、显存占用或最终精度**。下文给出的所有 `cuda` 命令、超参、论文参考数与 CPU 冒烟验证结论都已清楚区分。
- 本地已验证过的内容仅限：
  1. 脚本语法、CLI 参数拼写、目录结构与文件命名；
  2. 在 **CPU** 上用合成张量、玩具假 pickle（小样本假 CIFAR）或随机初始化权重做的**代码通路冒烟**；
  3. 关键不变量验证：干净标签从未被修改；`ce_weight=0`（无监督 CE 锚点）时 `lcr=0` 与 `lcr=0.9` 在相同种子下产出的模型权重逐位一致；`mcr2_fast_loss` 与上游 `loss.py` 公式一致（绝对误差 `0 ~ 9.54e-7` 量级）。
- **玩具冒烟/假数据的 ACC/NMI 数字没有任何科学意义**，本手册不会把它们当成实验结果。你的正式结论必须来自服务器上真实 CIFAR-10 / CIFAR-100 数据的完整训练。
- 本 skill（`skills/zentropy-mcr2/`）**不 import ZENN 的代码仓库**。本实验研究的是 **MCR² 编码率目标 + 本 skill 的 zentropy / 层次编码长度最小化（MM/BA）目标桥接**。不要声称用本手册复现了 ZENN（PNAS 2026）论文的数值。

### 0.2 四条实验红线（本套脚本全程遵守）

1. **干净标签永不修改、训练与初始化分工明确**
   - 上游 `train_sup.py` 与我们的 `train_ce_gpu.py` 只会污染 **TRAIN** 标签 `y_train -> yn`（通过上游 `train_func.corrupt_labels(corrupt)`）；**测试集标签永远是干净的 `y_test_clean`**。
   - 在评测器 `eval_upstream_ckpt.py` 中，干净训练标签 `y_train` 和干净测试标签 `y_test` 只用于离线打分；为了报告“用受污染标签 `yn` 拟合子空间/分类器”的结果，它是在**一次性丢弃的 dummy 对象**上调用上游 `corrupt_labels` 重建 `yn` 的，绝不碰真实的 `trainset`。
   - Skill 离线数据加载器 `train_model.load_dataset(name, root, train=..., download=False)` 默认 `download=False`（离线优先），缺文件直接抛 `FileNotFoundError`，不会偷偷联网下载或改动本地文件。
2. **`eps` 两种约定千万不要混用（最容易错的参数！）**
   - **上游 `train_sup.py` / `train_selfsup.py` / `loss.py` 的 `--eps` 是 `eps²`（eps 的平方）**！看上游 `loss.py` 源码：`scalar = p / (m * self.eps)`，分母里是 `m * eps_mcr2_arg`（即 `m * eps²`），没有开根号。
   - **本 skill 与 `a100_experiments/` 脚本里的 `--eps` 是半径 `eps` 本身**！编码率计算用 `d / (m * eps_skill²)`。
   - **换算公式：`eps_skill = sqrt(eps_upstream_arg)`**。
     - 上游论文/README 监督命令 `--eps 0.5`（表示 `eps² = 0.5`）↔ skill 脚本对应半径 `--eps 0.70710678`（`sqrt(0.5)`）。
     - 注意：`extract_frozen_features.py` 的 PCA-64 空间 `Zmm` 的 Step 1 默认约定是 **skill 半径 `eps = 0.5`**（`run_frozen_hier_mm.py` 的 `--eps` 默认 `0.5` 也是半径！所以 `0.5` 和上游的 `--eps 0.5` **数值相同但物理含义不同**，差一个 `sqrt` 关系）。如果你刻意要和上游 `--eps 0.5` 对齐 `eps²`，在 skill 脚本里显式写 `--eps 0.70710678`。
   - 补充：上游 `gam1` 在判别项 `R_disc` 里以 `gam1 * d/(m*eps²)` 进入（自监督 MCR2-CTRL 设 `--gam1 20` 就是对应组数 `k=20`）。
3. **指标绝不混名、标签层级绝不错配**
   - **聚类指标**（`leaf_cluster_acc / leaf_cluster_nmi / leaf_cluster_ari / purity`，以及 `eval_upstream_ckpt.py` 里的 `kmeans_*`）：只和**干净的测试标签**比，用 Hungarian（匈牙利匹配，支持预测簇数与真类数不相等 `k_true × k_pred` 矩阵）计算 ACC/NMI/ARI。
     - `KMeans` 拟合时**从不看标签**：但要区分 `kmeans_test_fit`（在干净测试特征上无监督拟合，直推式评测）和 `kmeans_train_fit_predict_test`（在训练特征上无监督拟合、再去预测测试样本）。
     - `run_frozen_hier_mm.py` 与 `train_skill_hier_gpu.py` 的 `leaf_cluster_*` 对比的是**干净测试集的细类标签 fine**（C10 是 `0..9` 共 10 类，C100 是 `0..99` 共 100 类！）。
   - **有监督读出分类准确率**：名字一律带 `*_class_acc`（LinearSVC `C=1`、cosine kNN-`k`、Nearest-Subspace `r_j` 维均值中心 PCA 残差 `||(I - U_j U_j^T)(x - μ_j)||`）。**它们是分类准确率，永远不是聚类 ACC，更不是 NMI！**
   - **`branch_coarse_*`（`branch_coarse_acc/nmi/ari`）**：根节点下非叶子分支的 `argmax(pi_branch)` 和干净 coarse 标签比。
     - `flat`（纯星树，根下面直接挂叶子）**没有非叶子分支子节点** -> `branch_coarse_acc/nmi/ari` 全部是 **`None`（N/A）**，**绝不是 0**！`m2_soft`、`m2_hard` 在纯 flat 星树上也都是 **`None`（N/A）**，不是 0！
     - `m2_soft` / `m2_hard` 衡量的是**分支内部的细类结构对齐程度（NMI 家族量）**，不是粗类准确率。
   - **Coarse 的真实含义（必须牢记）**：
     - **CIFAR-10 没有官方 2 超类基准！** 本 skill 在 C10 上的 coarse 是本地约定：`0 = animals {2,3,4,5,6,7}`、`1 = vehicles {0,1,8,9}`（`fine_to_coarse = (1,1,0,0,0,0,0,0,1,1)`，`coarse_is_official = False`）。只有 2 组，拿去和 fine-10 比或当成官方超类论文设定都是错的。
     - **CIFAR-100 有官方 20 个超类**（`CIFAR100_FINE_TO_COARSE` 与上游 `train_func.sparse2coarse` 完全一致，`coarse_is_official = True`）。论文 Yu et al. 2020 App B.2 自监督 CIFAR-100 聚类设定是在 **20 个官方超类、`K=20`** 上评估（见论文 Table 7 语境）。
   - **`tree_type=balanced` / `--trees` 中拓扑树的 special 说明**：
     - `train_skill_hier_gpu.py --tree-type balanced` 用 `make_balanced_tree(branching)`（如 C100 `20,5` -> `20×5=100` 个叶子，`branching` 只决定树的分叉形状），**20 个根分支不是按官方 20 超类分组的**！虽然评测时 `branch_coarse_*` 也会拿 root 分支去比 `yc_clean`（C100 官方 coarse-20 标签），但**这些分支并不是官方超类**。看 `summary.json` 里的 `tree_branch_grouping_matches_official_superclasses`（只有 `tree_type=superclass_scaffold` 且 `dataset=cifar100` 时为 `True`）。
     - 只有 `--tree-type superclass_scaffold` 在 C100 上是用 `build_label_tree(spec["coarse_groups"])` 构建的，其根下 20 个非叶分支才正好对应官方 20 超类。
     - `run_frozen_hier_mm.py --trees hier` 用的正是 `build_label_tree(spec["coarse_groups"])`：在 C100 上是 20 个官方超类分支 + 100 个细类叶子（`branch_coarse_is_official=True`）；在 C10 上是 2 个本地 coarse 组分支 + 10 个叶子（`branch_coarse_is_official=False`）。
4. **不修改上游仓库源码、固定拓扑不从标签里学结构、离线优先**
   - 全程只读调用 `$UPSTREAM_DIR`（固定 commit `78d3c45ed8e985c516d3c20c14cdd7f95e8a1126`），我们的基线/评测脚本都放在 `a100_experiments/` 中独立运行。随时可用 `git -C "$UPSTREAM_DIR" status --short` 确认上游仓库零改动（输出为空即干净）。
   - 树拓扑 `root` 固定后不从样本标签里优化节点父子结构；`partition_opt` 的局部 MM 优化的是隶属度软分配 `cond`（固定树）；显式的 `split` / `merge` 结构动作实验是无标签（label-free）驱动的贪心分裂/合并实验，且**只作用在当次运行的 fresh tree 副本上**，不会污染其它对照组的结果。

---

## 1. 目录与路径约定（整个流程最重要的是把三种根目录分清）

后文统一使用以下环境变量（推荐值与脚本默认值完全一致，改的话在每一步都 export）：

```bash
# 1) 本仓库（含 skill 与 a100_experiments 的那个目录）——稍后第 2 步拷到服务器后设置
export SKILL_REPO_DIR="$HOME/zentropy_mcr2_ws"

# 2) 工作目录（上游 MCR2 代码、数据、虚拟环境、结果都放在这里面）
export WORK_DIR="$HOME/mcr2_a100_work"

# 3) 上游官方 MCR2 源码目录（setup 脚本自动 clone 到这里，固定 commit）
export UPSTREAM_DIR="$WORK_DIR/MCR2"

# 4) 上游 train_func.load_trainset(..., path=...) 用的数据根目录
#    内部布局必须是：<UPSTREAM_DATA_DIR>/cifar10/cifar-10-batches-py/...
#                  <UPSTREAM_DATA_DIR>/cifar100/cifar-100-python/...
export UPSTREAM_DATA_DIR="$WORK_DIR/data_upstream"

# 5) 本 skill train_model.load_dataset(..., root=...) 用的数据根目录
#    内部布局必须是：<SKILL_DATA_DIR>/cifar-10-batches-py/...
#                  <SKILL_DATA_DIR>/cifar-100-python/...
#    setup 脚本会自动创建软链接指向 UPSTREAM_DATA_DIR 里解压出的那两个文件夹（一份数据两处共用！）
export SKILL_DATA_DIR="$WORK_DIR/data_skill"

# 6) Python 解释器（setup 脚本默认在 $WORK_DIR/venv 建 venv）
export PY="$WORK_DIR/venv/bin/python"

# 7) 实验输出统一根目录（建议放到剩余空间大的 SSD 盘上）
export OUT_ROOT="$WORK_DIR/results_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT_ROOT"
```

> **关键对应关系（别传错目录！）**
> - 传给上游 `train_sup.py --data_dir` 、`train_selfsup.py --data_dir` 、 `train_ce_gpu.py --data-dir` 、`eval_upstream_ckpt.py --data-dir` 的是 **`$UPSTREAM_DATA_DIR`**（里面有一层 `cifar10/`、`cifar100/` 子文件夹，因为上游 `train_func.py` 写的是 `root=os.path.join(path, "cifar10")`）。
> - 传给 `extract_frozen_features.py --data-root` 、`train_skill_hier_gpu.py --data-root` 的是 **`$SKILL_DATA_DIR`**（skill 的 `load_dataset` 直接找 `<root>/cifar-10-batches-py` 或 `<root>/cifar-100-python`）。
> - `a100_experiments/` 下所有 Python 脚本会自动查找 skill 脚本目录：默认检查 `$SKILL_REPO_DIR/skills/zentropy-mcr2/scripts`（`mcr2_utils.py` 同级兄弟目录结构）。只要有这层关系，不需要手动设 `PYTHONPATH`；如果你把目录拆开放了，可给这些脚本显式传 `--skill-dir /path/to/skills/zentropy-mcr2`。

---

## 2. 第 0 步（在你当前的电脑 / 本地终端上执行）：把代码打包传到 A100

### 2.1 为什么 `git clone` 不够？

**非常重要：** 默认的 `main` 分支里**不包含** `skills/zentropy-mcr2/` 和 `a100_experiments/`！它们已被放到 GitHub 分支 **`arena/dac35467-scientific-agent-skills`** 中（仓库打包 zip 下载链接见随包的 `A100_OFFLINE_BEGINNER_GUIDE.md`）。如果你的实验室服务器访问不了 GitHub（如 `10.10.22.26` 内网服务器），请在本地电脑下载好 zip 后用 `scp` 传上去（照 `A100_OFFLINE_BEGINNER_GUIDE.md` 一步步做即可），不要在服务器上 `git clone` GitHub。

> 旁注：`tests/skill-requirements.toml` 里本 skill 条目写的是仓库技能测试框架用的 `torch==2.14.1` pin，**千万别拿它去 pip 安装到 A100**（`tests/skill-requirements.toml` 只是给 skill CI 测试用的元数据，装环境请用我们下面的 `setup_a100_env_data.sh`，它专门给 A100 装了适配 sm_80 的现代 `torch==2.5.1+cu124`）。`tests/zentropy-mcr2/` 是仓库单元测试目录，跑实验不需要它，拷过去也无妨。

### 2.2 方式 A（最推荐、最不容易丢文件）：直接 `tar` 打包工作区两个核心目录再 `scp`

如果你的操作电脑能访问 `/home/user/scientific-agent-skills`（若是在本地复现该工作区，就在包含这两个目录的仓库根目录下执行）：

```bash
# 在包含 skills/zentropy-mcr2 和 a100_experiments 的仓库根目录执行：
cd /path/to/scientific-agent-skills

# 打包（排除 __pycache__；总共约几百 KB，非常小）
tar --exclude='__pycache__' --exclude='*.pyc' -czf /tmp/zentropy_mcr2_bundle.tar.gz \
  skills/zentropy-mcr2 \
  a100_experiments

# 传到 A100 服务器（把 user、server_ip、目标路径换成你的实际值）
scp /tmp/zentropy_mcr2_bundle.tar.gz user@server_ip:~/
```

然后在 **A100 服务器** 上解包并保持“兄弟目录结构”（`skills/zentropy-mcr2` 和 `a100_experiments` 在同一个父目录下）：

```bash
# 在 A100 服务器上执行：
mkdir -p "$HOME/zentropy_mcr2_ws"
tar -xzf "$HOME/zentropy_mcr2_bundle.tar.gz" -C "$HOME/zentropy_mcr2_ws"

export SKILL_REPO_DIR="$HOME/zentropy_mcr2_ws"
# 结构自检（两条都必须无报错通过）
test -f "$SKILL_REPO_DIR/skills/zentropy-mcr2/scripts/hierarchy.py" && echo "OK: skill scripts found"
test -f "$SKILL_REPO_DIR/a100_experiments/setup_a100_env_data.sh" && echo "OK: a100_experiments found"
```

### 2.3 方式 B（服务器不通外网时把上游 MCR2 代码也一起带过去）

如果 A100 服务器**完全访问不了 GitHub**，而你的本地电脑能访问 GitHub，先在本地克隆并切到固定 commit，再打包：

```bash
# 在本地联网电脑执行：
git clone https://github.com/Ma-Lab-Berkeley/MCR2.git /tmp/MCR2_upstream_bundle
git -C /tmp/MCR2_upstream_bundle checkout 78d3c45ed8e985c516d3c20c14cdd7f95e8a1126
tar -czf /tmp/MCR2_git_bundle.tar.gz -C /tmp MCR2_upstream_bundle
scp /tmp/MCR2_git_bundle.tar.gz user@server_ip:~/

# 在服务器上解开到计划中的 UPSTREAM_DIR：
mkdir -p "$HOME/mcr2_a100_work"
tar -xzf "$HOME/MCR2_git_bundle.tar.gz" -C "$HOME/mcr2_a100_work"
mv "$HOME/mcr2_a100_work/MCR2_upstream_bundle" "$HOME/mcr2_a100_work/MCR2"
# 之后运行 setup_a100_env_data.sh 时若它看到 $UPSTREAM_DIR/.git 已存在，会 checkout 固定 commit，不会重新 clone。
```

---

## 3. 第 1 步（在 A100 服务器上执行）：环境 + 数据 + 权重准备

### 3.1 先确认 GPU 与驱动正常

```bash
nvidia-smi
# 看看驱动最高支持的 CUDA 版本（右上角 CUDA Version），A100 建议 CUDA >= 12.1
df -h "$HOME"    # 检查磁盘空间（后文会算：6 组监督 500ep 全 checkpoint 约需 ~135GB）
```

### 3.2 一键运行 `setup_a100_env_data.sh`

确认第 2 步已经设好 `SKILL_REPO_DIR`、`WORK_DIR` 等环境变量后，运行：

```bash
# 若重新开了终端，先恢复变量：
export SKILL_REPO_DIR="$HOME/zentropy_mcr2_ws"
export WORK_DIR="$HOME/mcr2_a100_work"
export UPSTREAM_DIR="$WORK_DIR/MCR2"
export UPSTREAM_DATA_DIR="$WORK_DIR/data_upstream"
export SKILL_DATA_DIR="$WORK_DIR/data_skill"
export PY="$WORK_DIR/venv/bin/python"

# 在任意目录运行都可以（脚本内部用的是绝对路径变量）：
bash "$SKILL_REPO_DIR/a100_experiments/setup_a100_env_data.sh"
```

可选环境变量覆盖（按需加在命令前面，例如 `CUDA_WHEEL_TAG=cu121 bash ...`）：

| 变量 | 默认值 | 作用说明 |
|---|---|---|
| `WORK_DIR` | `$HOME/mcr2_a100_work` | 工作总目录 |
| `VENV_DIR` | `$WORK_DIR/venv` | 创建的 venv 路径 |
| `UPSTREAM_DIR` | `$WORK_DIR/MCR2` | 上游 MCR2 代码存放位置 |
| `UPSTREAM_DATA_DIR` | `$WORK_DIR/data_upstream` | 上游布局的数据根目录 |
| `SKILL_DATA_DIR` | `$WORK_DIR/data_skill` | skill 布局的数据根目录（用软链接关联上游数据） |
| `TAR_DIR` | `$WORK_DIR/tarballs` | 存放官方 CIFAR `.tar.gz` 的地方（手动下载上传也放这里） |
| `CUDA_WHEEL_TAG` | `cu124` | PyTorch CUDA wheel 标签（老驱动可改 `cu121`） |
| `TORCH_VERSION` / `TORCHVISION_VERSION` | `2.5.1` / `0.20.1` | 配套安装的 torch / torchvision 版本 |
| `PYTHON_BIN` | `python3` | 用来创建 venv 的基础 Python（建议 3.10–3.12） |
| `SKIP_ENV_SETUP` | `0` | 设为 `1` 时跳过建 venv 和 pip 安装，直接用你已有的 conda/venv 环境 |

**这个脚本具体做了什么（为什么这样设计）：**

1. **绝不执行 `pip install -r 上游/requirements.txt`！** 上游 `requirements.txt` 把 `torch==1.5.0` 写死，PyTorch 1.5 连 A100（sm_80，Ampere 架构）的 GPU kernel 都没有，装上在 A100 上跑不了。本脚本改装官方 wheel `torch==2.5.1` + `torchvision==0.20.1`（`cu124` 源）。
2. 装辅助包时用的是 **`progressbar2` 而不是 `progressbar==2.5`**（上游 `train_func.py` 依赖里如果装错 `progressbar` 包，会报 `'module' object is not callable`），以及 `numpy`、`scipy`、`scikit-learn`、`opencv-python-headless`（上游 `train_func.py` import `cv2`）、`tqdm`、`pillow`、`matplotlib`、`pytest`。
3. **克隆上游仓库并保持原样不改一行代码**：
   `git clone https://github.com/Ma-Lab-Berkeley/MCR2.git` 后 `git checkout 78d3c45ed8e985c516d3c20c14cdd7f95e8a1126`。若你在离线方式 B 里已放好带 `.git` 的 `MCR2` 目录，它会直接 checkout 这个 commit。
4. **下载并 MD5 校验官方 CIFAR-10 / CIFAR-100 `.tar.gz`**，并解压到上游 `train_func.load_trainset` 期待的精确路径：
   - `$UPSTREAM_DATA_DIR/cifar10/cifar-10-batches-py/{data_batch_1..5, test_batch}`
   - `$UPSTREAM_DATA_DIR/cifar100/cifar-100-python/{train, test}`
   - 再创建软链接 `$SKILL_DATA_DIR/cifar-10-batches-py` 和 `$SKILL_DATA_DIR/cifar-100-python` 指向上面解压目录。
5. **预下载 torchvision ResNet-18 ImageNet-1K 权重**（`ResNet18_Weights.IMAGENET1K_V1`，文件 `resnet18-f37072fd.pth`），并**校验 sha256** 必须等于：
   `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`。
6. **第 6 步自检 `[6/6]`**：
   - 打印 CUDA 是否可用、每块 GPU 型号 / compute capability（A100 应为 `8.0`）/ 显存大小；
   - 用 `download=True` 构造 torchvision CIFAR10/CIFAR100：因为本地 `_check_integrity()`（MD5）已经通过，`download=True` **会直接复用本地文件而不联网**；断言训练集 50,000 张、测试集 10,000 张、C100 测试集有 100 个不同 fine label（0..99）；
   - 导入**未修改的上游** `train_func`、`loss`、`corrupt`、`ResNet18`、`ResNet18Control`（验证不需要改动上游代码也能 import）；
   - 用 skill 离线加载器 `load_dataset(..., download=False)` 检查 `(50000, 3, 32, 32)` / `(10000, 3, 32, 32)`，并确认 C100 coarse 有 20 个值、fine 有 100 个值。
   - 看到最后一行 **`SELF-CHECK PASSED`** 才算通过。

#### 情况 3.2b：A100 服务器访问不了 `cs.toronto.edu`（CIFAR 官方下载站）或 `download.pytorch.org`

这两种站点经常被海外学术出口或公司防火墙限速/拦截，可用以下办法（脚本天然支持断点复用）：

1. **CIFAR 压缩包手动上传（最稳）**：在你自己的笔记本电脑浏览器下载
   - `https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz`（官方 MD5：`c58f30108f718f92721af3b95e74349a`）
   - `https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz`（官方 MD5：`eb9058c3a382ffc7106e4002c42a8d85`）
   然后上传到服务器的 **`$WORK_DIR/tarballs/`**（即 `$TAR_DIR`，文件名必须就叫 `cifar-10-python.tar.gz` 和 `cifar-100-python.tar.gz`）：
   ```bash
   scp cifar-10-python.tar.gz cifar-100-python.tar.gz user@server_ip:~/mcr2_a100_work/tarballs/
   ```
   之后重新运行 `setup_a100_env_data.sh`，`fetch_verified` 发现本地已有且 MD5 正确时会直接复用，**不再 curl 下载**。
2. **ImageNet 权重手动上传**：下载 `https://download.pytorch.org/models/resnet18-f37072fd.pth`，上传到服务器的：
   - 默认 torch 缓存位置：`~/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth`（目录先 `mkdir -p`），或者
   - 上传到任意位置（如 `$HOME/weights/resnet18-f37072fd.pth`），之后跑 `extract_frozen_features.py` 时**加上 `--weights-path $HOME/weights/resnet18-f37072fd.pth`**（用 `run_a100_pipeline.sh` 一键跑时设环境变量 `FROZEN_WEIGHTS_PATH=$HOME/weights/resnet18-f37072fd.pth`）。
3. **已有 conda 环境（不想用脚本建的 venv）**：
   ```bash
   conda activate 你的环境名   # 里面已装好适配 A100 的 torch、torchvision、sklearn、cv2、tqdm、progressbar2
   export PY="$(command -v python)"
   SKIP_ENV_SETUP=1 PY="$PY" bash "$SKILL_REPO_DIR/a100_experiments/setup_a100_env_data.sh"
   ```
   `setup_a100_env_data.sh` 里 `SKIP_ENV_SETUP=1` 分支会优先使用你显式传入的 `PY`（没传就用当前 PATH 里的 `python` / `python3`）。脚本末尾会打印提示让你 `export PY="..."`，你后续运行时确保 `PY` 始终指向你刚才用的这个解释器即可：
   ```bash
   export PY="$(command -v python)"
   ```
   如果提示找不到 `python3-venv`（Ubuntu 最小化系统缺包）：**实验室服务器严禁 `sudo`、不能 `sudo apt-get install`**！请直接用实验室离线脚本 `setup_offline_a100.sh`（它自带离线 `pip` wheel 并用 `--without-pip` 自动引导虚拟环境，无需 sudo），或改用上面 `conda` + `SKIP_ENV_SETUP=1` 方式。

### 3.3 自检上游仓库没有被改动

```bash
git -C "$UPSTREAM_DIR" rev-parse HEAD
# 应输出：78d3c45ed8e985c516d3c20c14cdd7f95e8a1126
git -C "$UPSTREAM_DIR" status --short
# 应无任何输出（完全干净）
```

---

## 4. 第 2 步（在 A100 服务器上执行）：GPU 上的损失函数数值校验与真实数据冒烟（约几分钟到十几分钟）

> 强烈建议正式长跑前先跑这一步！它用**真实 CIFAR 数据**跑极短 epoch、小批量，目的是验证 **A100 GPU、CUDA kernel、数据加载、label 腐蚀、checkpoint 保存、干净离线评测器**整条链路畅通。
> **SMOKE 模式跑出来的准确率只用于确认链路能工作（比如确实高于/接近随机而不报错），绝不能用来说明方法效果！**

```bash
# 确保环境变量指向刚才 setup 的结果：
export SKILL_REPO_DIR="$HOME/zentropy_mcr2_ws"
export WORK_DIR="$HOME/mcr2_a100_work"
export UPSTREAM_DIR="$WORK_DIR/MCR2"
export UPSTREAM_DATA_DIR="$WORK_DIR/data_upstream"
export SKILL_DATA_DIR="$WORK_DIR/data_skill"
export PY="$WORK_DIR/venv/bin/python"
export OUT_ROOT="$WORK_DIR/results_main"    # 想固定存哪就写哪；也可以在跑 pipeline 时临时指定

# 1) 确认 Python 能调用 A100（注意是 compute capability 8.0）
"$PY" -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0)); assert torch.cuda.is_available()"

# 2) 在 A100 上比对向量化编码率损失与上游 loss.py 是否数值一致
#    注意：上游 loss.py 硬编码了 .cuda()，所以必须在 CUDA 机器上用 --device cuda 跑这一项
"$PY" "$SKILL_REPO_DIR/a100_experiments/mcr2_fast_loss.py" \
  --self-test-loss --mcr2-repo "$UPSTREAM_DIR" --device cuda

# 3) 小演示：看 MCR² 训练损失随迭代下降（玩具数值仅作 sanity check）
"$PY" "$SKILL_REPO_DIR/a100_experiments/mcr2_fast_loss.py" \
  --train-demo --device cuda

# 4) 真实 CIFAR 上的端到端 SMOKE（默认 SMOKE 跑 [A] 冻结特征+层级MM + [B] 上游 train_sup.py 1ep + [C] CE 1ep）
#    不含自监督长跑；若还想冒烟测一下未改动的自监督 train_selfsup.py，把 RUN_UPSTREAM_SELF_SUP=1 加上即可
OUT_ROOT="$OUT_ROOT/smoke_$(date +%m%d_%H%M)" SMOKE=1 bash "$SKILL_REPO_DIR/a100_experiments/run_a100_pipeline.sh"

# 可选：把自监督 SMOKE 也一起过一遍（真实数据 1 epoch, bs=200, aug=10 -> 每组 20 个原图、每个 10 增广）：
# OUT_ROOT="$OUT_ROOT/smoke_selfsup_$(date +%m%d_%H%M)" SMOKE=1 RUN_FROZEN=0 RUN_UPSTREAM_SUP_NOISE=0 RUN_CE_BASELINE=0 RUN_UPSTREAM_SELF_SUP=1 \
#   bash "$SKILL_REPO_DIR/a100_experiments/run_a100_pipeline.sh"
```

`run_a100_pipeline.sh` 支持用环境变量单独开关每个模块，方便按需重跑而不重复跑贵的部分：

| 环境变量开关 | 默认 | 对应模块 |
|---|---|---|
| `RUN_FROZEN` | `1` | [A] 冻结 ImageNet 特征提取（`Zmm`/`z`）+ 层级 MM/BA 网格 |
| `RUN_UPSTREAM_SUP_NOISE` | `1` | [B] 不修改上游 `train_sup.py` 监督标签噪声训练 + 干净评测 |
| `RUN_CE_BASELINE` | `1` | [C] 外部独立 CE 基线 `train_ce_gpu.py` 训练 + 干净评测 |
| `RUN_SKILL_GPU` | `0` | [D] 端到端 `train_skill_hier_gpu.py`（`ConvEncoder`+`HierarchicalRouter`） |
| `RUN_UPSTREAM_SELF_SUP` | `0` | [E] 不修改上游 `train_selfsup.py`（自监督 MCR²-CTRL，**计算量极大**） |
| `RUN_BRIDGE_UPSTREAM_FEAT_MM` | `0` | [B] 附带：把上游 MCR2 checkpoint 特征保存 `.pt` 后跑我们的层级 MM |
| `SMOKE` | `0` | `1` 时缩短所有 epoch 与批量（正式跑务必保持 `0` 或不设） |

常用数据集/网格覆盖参数：`SUP_DATA=cifar10`（或 `cifar100`、`cifar100coarse`）、`SUP_LCR_LIST="0.0,0.1,0.2,0.3,0.4,0.5"`、`MM_LCR_LIST="0.0,0.2,0.4"`、`CORRUPT_MODE="default"`、`MM_NOISE_MODE="mcr2_uniform"`、`OUT_ROOT=/path/to/dir`。

---

## 5. 第 3 步：冻结特征 Step 1 → 层级 MM / BA Step 2（zentropy skill 核心桥接实验）

这是 skill 最核心、最快出正式结果的主线之一：**先用预训练 ImageNet 特征（完全冻住、无标签）**，再跑 **编码率/编码长度驱动的层级划分 MM（Majorization-Minimization）优化**。训练侧目标与流程可以完全不碰标签。

### 5.1 Step 1：提取并固定冻结特征 `extract_frozen_features.py`

**协议固定为 Step 1 约定（为什么不能乱改 backbone）：**
- 用 **`torchvision.models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)`**（标准 ImageNet 预训练 ResNet-18，`fc = nn.Identity()` 后取 `avgpool` 的 **512 维**输出），`model.eval()` 且参数 `requires_grad=False`（纯冻结推理）。
- **不用上游 `architectures/resnet_cifar.py` 做这一步**：上游 ResNet 的池化是写死的 `F.avg_pool2d(out, 4)`（只适配 32×32 输入），而 Step 1 约定把 CIFAR 图像 resize 到 **96×96**，用 torchvision 的 `AdaptiveAvgPool2d` 兼容。
- 预处理：32×32 resize 到 **96×96**（bilinear，`align_corners=False`，`antialias=True`）+ ImageNet mean/std 标准化 `(0.485,0.456,0.406)/(0.229,0.224,0.225)` → 每个向量做 L2 归一化得到 `z512`。
- `Zmm`（推荐默认输入 MM 的特征空间）：**只用 50,000 个训练样本的 `z512`** 做 **label-free PCA(64)**（均值与基向量只用 `z_train` 算，不看标签，也不用测试特征拟合 PCA），投影到 64 维后再逐行 L2 归一化（`d=64`）。

复制粘贴跑完整 CIFAR-10 与 CIFAR-100 特征（在 A100 上都是分钟级，但这里不给实测时间承诺）：

```bash
export FEAT_OUT="$OUT_ROOT/step1_features"
mkdir -p "$FEAT_OUT"

"$PY" -u "$SKILL_REPO_DIR/a100_experiments/extract_frozen_features.py" \
  --dataset cifar100 --data-root "$SKILL_DATA_DIR" --device cuda \
  --img-size 96 --pca-dim 64 --batch-size 256 --kmeans-n-init 10 \
  --out-dir "$FEAT_OUT"
# 如果权重放在非默认位置，加： --weights-path /path/to/resnet18-f37072fd.pth

"$PY" -u "$SKILL_REPO_DIR/a100_experiments/extract_frozen_features.py" \
  --dataset cifar10 --data-root "$SKILL_DATA_DIR" --device cuda \
  --img-size 96 --pca-dim 64 --batch-size 256 --kmeans-n-init 10 \
  --out-dir "$FEAT_OUT"
```

每个数据集生成两个文件（`$FEAT_OUT` 下）：
- `frozen_cifar100.pt`（或 `frozen_cifar10.pt`）—— 给 Step 2 直接喂 `--features-pt` 的文件：
  - `z_train`（`50000×512`）、`z_test`（`10000×512`）：单位范数特征；
  - `Zmm_train`（`50000×64`）、`Zmm_test`（`10000×64`）：训练集 PCA(64) 后 L2 归一化特征；
  - `y_train_clean`、`y_test_clean`：**干净的细类标签**（C100 是 `0..99`，C10 是 `0..9`）；
  - `y_train_coarse`、`y_test_coarse`：粗类标签（C100 是官方 20 超类 `0..19`；C10 是本地 2 组约定，**非官方**）；
  - `coarse_is_official`、`pca_evr_sum`（PCA-64 的 explained variance ratio 之和）等元数据。
- `frozen_cifar100_summary.json`（或 `..._c10_...`）—— 特征自检摘要，已经顺手算好了两组基线：
  - `clustering`：`test_kmeans_on_Zmm`（在**测试集特征**上做 label-free `KMeans(K=k_fine)`，C10 的 `K=10`、C100 的 **`K=100`（不是 20！）**，对**干净测试 fine 标签**算 Hungarian ACC/NMI/ARI）以及 `test_kmeans_on_z512`（在 512 维 `z` 上同样做）；
  - `supervised_reference_not_clustering`：用干净 `y_train_clean` 训练的 kNN-10 / LinearSVC 在干净 `y_test_clean` 上的分类准确率（键名全是 `*_class_acc`，**不是聚类 NMI**）。

**特征自检软参考锚点（说明来源，别当成 A100 实测保证值）：**
脚本 `summary.json` 的 `step1_anchors_for_reference_only` 里记录了本项目前序在 Step 1 约定下提取完整 50k/10k 真实 `z512` 时得到的一组参考值（**来自本工作区前序 Step 1 运行记录，不是这次在 A100 上实测的**）：
- 完整 `z512` 上只做训练集 PCA(64) 的 explained variance ratio 之和参考值：C10 `≈ 0.67125`，C100 `≈ 0.63775`（如果你 `--max-train` 截断了训练集或者改了 `--img-size`，EVR 就会偏离这个参考值，这很正常）。
- `Zmm` 测试特征 label-free KMeans vs 干净测试 **fine** 标签参考：C10 `ACC/NMI/ARI ≈ 0.4906 / 0.4511 / 0.3182`（K=10）；C100 `ACC/NMI/ARI ≈ 0.3012 / 0.4843 / 0.1655`（K=100）；C100 在完整 `z512` 上 KMeans ACC 参考 `≈ 0.3083`。随机种子或 KMeans 初始化次数不同会有波动，仅供 sanity check。
- 如果你想省掉监督读出参考那一点点 CPU 时间，Step 1 可加 `--skip-supervised-ref`；冒烟脚本里可加 `--synthetic` 测无数据流程（**正式结论不要用 `--synthetic`**）。

### 5.2 Step 2：在冻结特征上跑层级 MM/BA（`run_frozen_hier_mm.py`）

**它在算什么（帮你设计消融时抓重点）：**
- 从训练特征 `Zmm`（或 `z`）出发，在一个固定拓扑 `root` 上优化各节点条件隶属度 `cond`（MM 局部优化 `partition_opt.refine_tree_local_mm_ba`）。
- `--trees`（逗号分隔）：
  - `flat`：纯星树，根直接挂 `k_init` 个叶子（`--k-init` 默认 `0` 表示自动取数据集细类数：C10 为 `10`、C100 为 `100`）。**flat 星树没有非叶子分支 -> `branch_coarse_* = None`（N/A），`m2_soft / m2_hard = None`（N/A）！**
  - `hier`：固定脚手架 `build_label_tree(spec["coarse_groups"])`：C100 上是 **20 个根下非叶分支 + 100 个细叶**；C10 上是 **2 个本地非叶分支（animals 组与 vehicles 组，非官方）+ 10 个细叶**。
- `--inits`（初始 `cond` 怎么来，决定**初始化阶段是否看污染标签**）：
  - `label_free`：无监督初始化（特征 KMeans/soft blend），**完全不读任何标签**。由于训练 MM 在 `label_cost` 为 `none|soft` 时也不读标签，因此 **`init_source=label_free` 的整条训练过程对 `--lcr`（训练标签污染）是不敏感的（标签只影响最后的离线打分对照）**！看结果时理解这一点很重要：你在不同 `--lcr` 下看到 `label_free` 行的聚类 ACC 一模一样，是因为特征固定、`label_free` 初始化 + MM 过程都没碰标签，本来就应该完全一样（同样子与超参下）！
  - `noisy_labels`：初始 `cond` 由**受污染的训练标签 `yn`** 提供（平滑混合 `--init-smoothing`），MM 再优化 `cond`；测试样本映射回树时默认用 label-free 的 kNN 条件隶属度转移（`--test-eval knn_cond`，可切换 `mm_test`）。
- `--label-costs`（优化目标里的 `label_cost` 项，和 `--inits` 是正交的！）：
  - `none`：只用编码率/叶子编码长度项（主公式 `mainline_A`：`intermediate_rate_weight=0.0, info_cost_weight=1.0`）；
  - `soft`：加入由 `cond` 自身决定的软标签不确定性成本项（`info_cost_weight=1.0` 控制）。
  - **两者都不传入真实标签 `y`！**（在 summary JSON 里每行明确标了 `label_cost_touches_ground_truth_y` / `label_cost_uses_y_labels = False`）。注意不要误会“`soft` 会拿 ground-truth 标签监督”——它用的是模型自己的条件分布。
- `--noise-mode`（仅用于生成 TRAIN 的 `yn`，供 `noisy_labels` 初始化时读 `yn`）：
  - `mcr2_uniform`（默认）：复刻上游 `default_corrupt` 协议 —— 随机选 `int(N*lcr)` 个训练样本，新标签从 `0..K-1` 中**均匀随机抽取（包括抽回原来正确标签的可能）**，因此期望实际翻转率是 **`lcr * (K-1) / K`**。例如 C10 `lcr=0.5` 时实际改变比例约为 `0.45`，C100 `lcr=0.3` 时约为 `0.297`！脚本开头会打印实测翻转率 `actual TRAIN fine label change`。
    - **RNG 细节（省得你困惑为什么跟上游抽中的不是同一批样本）**：在 skill 自己的脚本（`run_frozen_hier_mm.py`、`train_skill_hier_gpu.py`）里，`mcr2_uniform` 由 `label_noise.py` 用 PyTorch 的 `torch.Generator`（种子参数 `--noise-seed`，默认 10）生成，所以和上游 `np.random` 只是**统计协议相同，即便整数种子都填 10，抽中的具体样本下标也不会逐位相同**（这点 `summary.json` 的 `noise.note_mcr2_uniform` 也写明了）。而下面第 8 节的评测器 `eval_upstream_ckpt.py` 在重建上游 `train_sup.py` 训练时的 `yn` 时，**直接调用上游 `tf.corrupt_labels`（numpy `np.random.seed(lcs)`）**，所以那一份重建的 `yn` 对上游 checkpoint 是逐位一致的。
  - `symmetric`：均匀翻到**其它类**（对角线 `P[i,i] = 1-rate`，非对角 `rate/(K-1)`），期望实际翻转率就是 **`rate`**（`lcr`）。
  - `within_superclass`（只在同一官方超类内翻，适合研究“粗类不变、细类变”的假设）、`cross_superclass`、`pairflip`。所有的这些也只改训练侧 `yn` 副本，`y_train_clean` 和 `y_test_clean` 都有 `torch.equal` 断言保证没被碰。

**正式跑示例（直接复制）：**

```bash
# 1) CIFAR-100 Zmm (PCA-64) 主力网格：flat vs hier，label_free 与 noisy_labels 初始化，label_cost none/soft，lcr=0,0.2,0.4
for lcr in 0.0 0.2 0.4; do
  "$PY" -u "$SKILL_REPO_DIR/a100_experiments/run_frozen_hier_mm.py" \
    --features-pt "$FEAT_OUT/frozen_cifar100.pt" \
    --dataset cifar100 --feat-space Zmm --device cuda \
    --trees flat,hier \
    --inits label_free,noisy_labels \
    --label-costs none,soft \
    --noise-mode mcr2_uniform --lcr "$lcr" \
    --eps 0.5 --n-sweeps 3 --n-iters-per-node 10 \
    --out-dir "$OUT_ROOT/step2_mm_c100/Zmm_lcr${lcr}_mainline"
done

# 2) 同样的 MM 网格跑 CIFAR-10（leaf_cluster_* 自动在 K=10 干净 fine 标签上评；hier 分支 coarse 是本地 2 组 coarse_is_official=False）
for lcr in 0.0 0.2 0.4; do
  "$PY" -u "$SKILL_REPO_DIR/a100_experiments/run_frozen_hier_mm.py" \
    --features-pt "$FEAT_OUT/frozen_cifar10.pt" \
    --dataset cifar10 --feat-space Zmm --device cuda \
    --trees flat,hier \
    --inits label_free,noisy_labels \
    --label-costs none,soft \
    --noise-mode mcr2_uniform --lcr "$lcr" \
    --eps 0.5 --n-sweeps 3 --n-iters-per-node 10 \
    --out-dir "$OUT_ROOT/step2_mm_c10/Zmm_lcr${lcr}_mainline"
done

# 3) 对比直接用 512 维 z（--feat-space z）在 C100 上的效果（维度从 64 变 512，编码率 logdet 在 GPU 上算，显存与耗时更高）
"$PY" -u "$SKILL_REPO_DIR/a100_experiments/run_frozen_hier_mm.py" \
  --features-pt "$FEAT_OUT/frozen_cifar100.pt" \
  --dataset cifar100 --feat-space z --device cuda \
  --trees flat,hier --inits label_free --label-costs none,soft \
  --noise-mode mcr2_uniform --lcr 0.0 --n-sweeps 3 --n-iters-per-node 10 \
  --out-dir "$OUT_ROOT/step2_mm_c100/z512_label_free_compare"

# 4) 显式指定与上游 --eps 0.5 (eps^2=0.5) 等价的 skill 半径 eps = sqrt(0.5) ≈ 0.70710678 做对照：
"$PY" -u "$SKILL_REPO_DIR/a100_experiments/run_frozen_hier_mm.py" \
  --features-pt "$FEAT_OUT/frozen_cifar100.pt" \
  --dataset cifar100 --feat-space Zmm --device cuda \
  --trees hier --inits label_free --label-costs none \
  --eps 0.70710678 --lcr 0.0 --n-sweeps 3 --n-iters-per-node 10 \
  --out-dir "$OUT_ROOT/step2_mm_c100/eps_equiv_check"
```

**读 Step 2 结果 JSON（`hier_mm_summary_*.json`）的避坑指南：**

1. 输出文件名为 `hier_mm_summary_{dataset}_{feat_space}_{noise_mode}_lcr{lcr}_{real或synthetic}.json`，在同一个 `--out-dir` 里重复完全相同的参数会覆盖同名 JSON（换 `--out-dir` 或先保存）；不同 `lcr`/`noise_mode`/`feat_space` 文件名不同，不会互相覆盖。
2. 主要看 `results` 列表（每个元素是一行组合）：
   - `arm_id`、`tree_kind`（`flat`/`hier`）、`init_source`（`label_free`/`noisy_labels`）、`init_uses_train_labels`（布尔值，一眼看出初始化用没用训练标签）、`label_cost`（`none`/`soft`）、`label_cost_touches_ground_truth_y`（恒为 `false`）；
   - `offline_clean_test_label_metrics`（离线用干净测试标签打分，训练过程看不见）：
     - `num_leaves`：叶子数 `L`（`flat` 默认等于 `k_init`；`hier` 等于细类数 `k_fine_true` = C100 100 / C10 10）；
     - `leaf_cluster_acc`、`leaf_cluster_nmi`、`leaf_cluster_ari`、`leaf_cluster_purity`：`pi_leaf` 传播后的 argmax 在 `L` 列上算匈牙利匹配，对比干净测试 fine 标签（C100 为 100 细类、C10 为 10 细类）。**注意叶子顺序是 DFS 遍历顺序，绝不按 `.label` 对齐（所以 `L != K` 或过完备叶子也不会错位）**；
     - `num_nonleaf_branches`、`branch_coarse_acc/nmi/ari`、`branch_coarse_is_official`：非叶分支的聚类对照（`hier` 在 C100 上是 20 分支对官方 20 超类 `True`；`flat` 全为 `None` 或对应标记位）；
     - `m2_soft`、`m2_hard`：**分支内细类结构度量**（不是粗类准确率！纯 flat 星树上是 `None` 即 N/A，绝不是 0）；
   - `train_feature_side_metrics_no_labels`：纯无标签的训练特征侧量（`train_code_length`、`train_r_root`、`train_gain`、`train_label_free_cosine_silhouette_of_leaf_argmax` 等）——这些**完全不用测试标签，可用于挑选超参/分析训练侧性质**！
3. 文件末尾断言了 `y_train_clean` 与 `y_test_clean` 跟刚加载时逐元素相等（`assert torch.equal(...)` 通过才打印 `干净标签未被修改`）。

### 5.3 进阶实验 A：Flat 初始聚类数 `--flat-k-sweep`（为什么不能只看 `code_length` 选 `K`）

星树的叶子编码长度 `L_leaf` 在固定 MM 预算下会随初始叶子数 `K_init` 增大机械性下降（即使把同一个大类随便切得更碎，细粒度求和也会把局部编码长度压低）——**所以绝不能单独用 `train_code_length_label_free` 最小来选 `K`！** 脚本内置了 `--flat-k-sweep` 用来演示这一点（每次 `K_init` 用独立的 `make_flat_tree` fresh 副本，不会污染主循环）：

```bash
"$PY" -u "$SKILL_REPO_DIR/a100_experiments/run_frozen_hier_mm.py" \
  --features-pt "$FEAT_OUT/frozen_cifar100.pt" \
  --dataset cifar100 --feat-space Zmm --device cuda \
  --trees flat --inits label_free --label-costs none \
  --noise-mode mcr2_uniform --lcr 0.0 --eps 0.5 \
  --flat-k-sweep 5,10,20,40,50,100,200 \
  --n-sweeps 3 --n-iters-per-node 10 \
  --out-dir "$OUT_ROOT/step2_mm_c100/flat_ksweep_demo"
```

看 JSON 里的 `flat_k_sweep_demo` 列表：你会看到 `train_code_length_label_free` 总体随 `K_init` 增大而呈下降趋势（注意因为每个 `K` 的初始化与优化各自独立，相邻两点不保证数学上严格单调，但总趋势是 K 越大编码长度越小；终端也会直接打印提醒：`raw code_length 随 K 增大而下降，不能单独用来选 K!`），可以配合 `train_silhouette_label_free`（无标签的余弦相似度轮廓系数 `train_silhouette_label_free`）等观察；`offline_test_leaf_cluster_acc_NOT_FOR_SELECTION` 明确标了 `NOT_FOR_SELECTION`，**只能在论文分析里事后展示，不能用来按测试集标签挑 K**（挑超参要用无标签指标或单独验证协议）。K-sweep 的星树行 `m2_soft` 依然是 `None`。

### 5.4 进阶实验 B：无标签结构分裂/合并（`split` / `merge`，`--structure-moves`）

如果你想研究：在纯星树 `flat` 上先跑局部 MM，然后允许**从编码增益/无监督分裂准则驱动的贪心分裂（`split`）把星树长出非叶子分支**，此时树有了非叶分支，就有非 `None` 的 `m2_*` 指标了：

```bash
# greedy split：在独立的 fresh tree 副本上做，主实验的 flat 基准仍然保持扁平星树不被改
"$PY" -u "$SKILL_REPO_DIR/a100_experiments/run_frozen_hier_mm.py" \
  --features-pt "$FEAT_OUT/frozen_cifar100.pt" \
  --dataset cifar100 --feat-space Zmm --device cuda \
  --trees flat --inits label_free --label-costs none \
  --noise-mode mcr2_uniform --lcr 0.0 --eps 0.5 \
  --structure-moves split --max-moves 10 --split-max-depth 3 \
  --n-sweeps 3 --n-iters-per-node 10 \
  --out-dir "$OUT_ROOT/step2_mm_c100/structure_split_c100"

# greedy merge：把树中的细叶子/分支做合并尝试（--structure-moves merge）
"$PY" -u "$SKILL_REPO_DIR/a100_experiments/run_frozen_hier_mm.py" \
  --features-pt "$FEAT_OUT/frozen_cifar100.pt" \
  --dataset cifar100 --feat-space Zmm --device cuda \
  --trees hier --inits label_free --label-costs none \
  --noise-mode mcr2_uniform --lcr 0.0 --eps 0.5 \
  --structure-moves merge --max-moves 10 \
  --n-sweeps 3 --n-iters-per-node 10 \
  --out-dir "$OUT_ROOT/step2_mm_c100/structure_merge_c100"
```

读结构动作结果时，查看 JSON 中对应的 `structure_moves_label_free` 字段（记录了 `attempted_moves`、`accepted_moves` 等，树动作本身是在无标签准则下尝试的，标签只用于 `offline_clean_test_label_metrics` 事后打分）。

### 5.5 A100 上跑大规模 MM 的提速与数值稳定参数

- 默认 `--mm-samples 0` 表示在全部 50,000 个训练样本上跑局部 MM。因为 MM 内部有协方差/Gram 矩阵统计与条件分布更新，50k 样本、C100 下叶子有 100 个、维度 `Zmm=64` 时，在 A100 上是 `cuda` 矩阵运算，通常可以接受；但如果一次实验跑几十个 `(init, label_cost, sweep)` 组合觉得慢，可以加 **`--mm-samples 10000`**（从训练集随机均匀抽 10,000 个样本跑 MM —— 抽样是**无标签随机抽样**（固定种子 `seed+1234`），不看标签！测试 `cond` 仍通过无标签 kNN 转移到全部测试特征上打分）。
- 默认 `--dtype float32`（速度快且显存省）；如果你想检查极端 `--eps` 下 Cholesky/logdet 数值精度或复现更精确结果，可传 `--dtype float64`（`d=64` 时 A100 双精度吞吐也够用；`d=512` 的 `z` 用 fp64 建议配合 `--mm-samples`）。
- 别忘了 `--device cuda`（或 `cuda:1` 指定第二块卡）。

---

## 6. 第 4 步：端到端 GPU Skill 训练（`train_skill_hier_gpu.py`：`ConvEncoder` + `HierarchicalRouter`）

上面 Step 3 是**冻结外部特征 + 显式 MM 优化**。如果你要从头训练神经网络编码器本身，用 `train_skill_hier_gpu.py`：它在 GPU 上用 `ConvEncoder(in_channels=3)` 把 CIFAR 32×32 图像映射成 `d_out` 维、列向量 L2 归一化的特征 `z`（形状 `(fd, B)`，列是样本），再用 `HierarchicalRouter` 输出树中各内部节点的 logits，最小化 `hierarchical_loss_from_logits`（主配置 `mainline_A`：`intermediate_rate_weight=0.0, info_cost_weight=1.0`）。

### 6.1 它的标签使用铁律（已在本地 CPU 冒烟验证）

- `ConvEncoder` 和 `HierarchicalRouter` 的参数都是**随机初始化后从零训练的**（不是从 noisy_labels 初始化 `cond`，从标签初始化隶属度矩阵 `--inits noisy_labels` 是上一节 `run_frozen_hier_mm.py` 的概念）。
- `--label-cost none` 和 `--label-cost soft` **都不把标签 `y` 放进损失函数**（`summary.json` 里 `label_cost_uses_y_labels` 固定为 `False`）。
- 默认 **`--ce-weight 0`**：训练损失就是纯层次编码率损失，**完全不读任何标签**（`labels_used_in_training_loss = false`）。我们已验证过：固定随机种子时，把 `--lcr` 从 `0` 改成 `0.9`，只要 `--ce-weight 0`，训练出的最终 `encoder_state` / `router_state` **逐位（bitwise）完全相同**，因为标签根本不在计算图里！
- 只有当**显式加 `--ce-weight > 0`**（例如 `1` 或 `0.5`）时，才会额外加上对**受污染的训练标签 `yn`** 的交叉熵锚点（CE anchor）：
  - 源码里通过 `leaf_probs_from_membership(membership_st, root, num_classes=spec["num_fine"])` 算得到形状 `(B, num_fine)` 的细类概率（列索引直接就是 fine label ID `0..K-1`，`gather(1, yb)` 类别对齐是正确的），再和 `yn`（不是干净 `y_train`！）做 `log(p[y])` 负均值；
  - 注意 `--tree-type balanced` 不支持加 CE 锚点（脚本会明确报错退出，因为它的树分支不是真实类别分组；CE 请配 `flat` 或 `superclass_scaffold`）。
- `--tree-type` 三选一：
  - `flat`：星树（`--k` 用数据集细类数叶子：`K=10` 或 `K=100`）。输出 `branch_coarse_*` 和 `m2_*` 全是 `None`（N/A）；
  - `balanced`：纯拓扑 `make_balanced_tree(branching)`（`--branching` 逗号分隔，C100 默认 `"20,5"` -> 20×5=100 叶子，C10 默认 `"5,2"` -> 5×2=10 叶子）。`scaffold_topology_from_class_groups=False`，`tree_branch_grouping_matches_official_superclasses=False`。注意虽然它会算 `branch_coarse_*` 和 `m2_*`（因为树有非叶分支），但它的 20 个分支是按叶子序号顺序硬凑的拓扑，不是官方超类分组！
  - `superclass_scaffold`：`build_label_tree(spec["coarse_groups"])`（C100 是官方 20 超类分组 20×...=100 叶，C10 是本地 animals/vehicles 2 组共 10 叶）。此时树**骨架拓扑来源于类分组结构**（`scaffold_topology_from_class_groups=True`；C100 上 `tree_branch_grouping_matches_official_superclasses=True`），但只要 `--ce-weight 0`，训练损失本身仍然不读具体样本的标签值！
- `--eps` 是 **skill 半径**（默认 `0.5`），和上游 `--eps`（平方）的换算见第 0.2 节。
- 检查点策略：**固定保存最后一个 epoch 的 `model_last.pt`**，`--eval-every N` 只是每隔 N 个 epoch 在干净测试集上打一次日志分，**绝不拿测试集标签挑 best checkpoint（`checkpoint_selection_policy` 字段也写明了）**。

### 6.2 复制粘贴命令（C100 和 C10 都给出）

```bash
SKILL_OUT="$OUT_ROOT/skill_e2e_gpu"
mkdir -p "$SKILL_OUT"

# CIFAR-100：3 种树 × 2 种 label_cost（全部 ce_weight=0 -> 损失完全无监督/无标签）
for ttype in flat balanced superclass_scaffold; do
  for lcost in none soft; do
    "$PY" -u "$SKILL_REPO_DIR/a100_experiments/train_skill_hier_gpu.py" \
      --dataset cifar100 --data-root "$SKILL_DATA_DIR" --device cuda \
      --tree-type "$ttype" --label-cost "$lcost" --ce-weight 0 \
      --eps 0.5 --fd 64 --width 32 --epochs 100 --bs 256 --lr 0.002 \
      --num-workers 4 --eval-every 10 \
      --out-dir "$SKILL_OUT" \
      --run-name "c100_${ttype}_${lcost}_ce0_lcr0_s0"
  done
done

# 噪声标签 CE 锚点对比（这里 loss 显式读 yn，lcr 才会真正改变训练）：
# 在 C100 superclass_scaffold 上比较 lcr=0.0 与 lcr=0.3（建议先跑 --ce-weight 0 对照确认 label-free 不变）
for lcr in 0.0 0.3; do
  "$PY" -u "$SKILL_REPO_DIR/a100_experiments/train_skill_hier_gpu.py" \
    --dataset cifar100 --data-root "$SKILL_DATA_DIR" --device cuda \
    --tree-type superclass_scaffold --label-cost none --ce-weight 1.0 \
    --lcr "$lcr" --noise-mode mcr2_uniform --noise-seed 10 \
    --eps 0.5 --fd 64 --width 32 --epochs 100 --bs 256 --lr 0.002 \
    --num-workers 4 --eval-every 10 \
    --out-dir "$SKILL_OUT" \
    --run-name "c100_superscaffold_lcnone_ce1_lcr${lcr}_s0"
done

# CIFAR-10 也跑一套（C10 flat K=10，balanced 5x2=10 叶，superclass_scaffold 2 个本地粗分支 -> coarse_is_official=False）
for ttype in flat balanced superclass_scaffold; do
  "$PY" -u "$SKILL_REPO_DIR/a100_experiments/train_skill_hier_gpu.py" \
    --dataset cifar10 --data-root "$SKILL_DATA_DIR" --device cuda \
    --tree-type "$ttype" --label-cost none --ce-weight 0 \
    --eps 0.5 --fd 64 --width 32 --epochs 100 --bs 256 --lr 0.002 \
    --num-workers 4 --eval-every 10 \
    --out-dir "$SKILL_OUT" \
    --run-name "c10_${ttype}_none_ce0"
done
```

每次运行产物在 `<--out-dir>/<run-name>/`（不传 `--run-name` 会自动按参数命名；目录 `exist_ok=True` 重跑同名会覆盖同名日志）：
- `summary.json`：含 `labels_used_in_training_loss`、`ce_weight`、`noise.actual_train_label_change_rate`、`coarse_is_official`、`tree_branch_grouping_matches_official_superclasses`、`note_on_branch_coarse_metrics`、`last_clean_test_metrics` 等；
- `train_log.jsonl`：每 epoch 训练损失（及 `code_length`、`r_root` 等）+ 定期离线测试聚类指标；
- `model_last.pt`：最后一个 epoch 的 `encoder_state`、`router_state` 与 `args`。

**看这里的测试指标怎么看：**
- `last_clean_test_metrics.leaf_cluster_*`：对干净测试细类标签的聚类（C100 是 100 细类 `K_true=100`，C10 是 10 细类 `K_true=10`）；
- `last_clean_test_metrics.branch_coarse_*`：只在树有非叶分支时有数（flat 全是 `None`！），且**核对根分支与官方超类是否对齐时务必结合 `tree_branch_grouping_matches_official_superclasses` 字段**；
- `last_clean_test_metrics.m2_soft` / `m2_hard`：细类结构对齐度量，flat 为 `None`。
- **诚实提醒（避免踩我们测试时遇到的坑）**：从零训练的小 `ConvEncoder` + `width=32, fd=64` 网络在编码率损失上有时会出现“塌缩”（loss 接近 0，所有样本被分到少数类，测试叶聚类 ACC 接近随机 `0.01`），特别是纯 `flat` 且无标签锚点时。本脚本没有承诺从零训练 CIFAR 一定远超 KMeans 冻结特征；**如果出现塌缩，这正是真实的 zentropy/MCR² 训练动力学现象**，可以通过调大 `--fd`、调整 `--eps`（半径大小影响 `d/eps²` 的尺度）、减小 `--lr` 或加一个对比组 `--ce-weight > 0` 做受控对比。千万不要从测试中挑一个偶然好的 epoch 冒充最终结果。

---

## 7. 第 5 步：不修改的上游 `train_sup.py`（监督 MCR²）训练 + 干净离线评估

这部分用于把 **MCR² 编码率目标**（Yu et al., NeurIPS 2020）在标签噪声下的行为跑标准，方便跟 CE 基线对比，以及把学出的 MCR² 表征拿来跑你的层级 MM。

### 7.1 上游源码机制（基于固定 commit `78d3c45` 源码核实，不是道听途说）

- 脚本：`$UPSTREAM_DIR/train_sup.py`。**它要求 CUDA GPU**（源码里 `net = torch.nn.DataParallel(net).cuda()`、`batch_imgs.cuda()`、`loss.py` 里 `torch.eye(p).cuda()`、`Y.numpy()` 等），所以在 A100 上直接跑最自然，不要指望它在 CPU 上免改代码运行（我们自己离线评测器 `eval_upstream_ckpt.py` 才支持 CPU/CUDA 双端且不硬编码 `.cuda()`）。
- 架构 `--arch resnet18`：上游 `architectures/resnet_cifar.py` 的 `ResNet18(feature_dim)`（conv `64..512` 四个 stage，`F.avg_pool2d(out, 4)`，再 `reshape = Linear(512,512,bias=False) + BN1d(512) + ReLU + Linear(512, fd)`，输出 `F.normalize(out)`）。所以 `train_sup.py --arch resnet18 --fd 128` 的特征维度就是 `fd=128`（不是 CE 的 512 维！论文监督实验就是这个 `d=128`）。
  - 注意区分：`--arch resnet18ctrl` 对应上游 `ResNet18Control`（layer4 宽度直接变成 `feature_dim`，无额外 `reshape` MLP，专供自监督 `train_selfsup.py` 的 CTRL 设定）。监督训练用 `--arch resnet18`。
- 数据参数名 `--data` 决定训练标签层级和类数：
  - `--data cifar10`：fine-10，`num_classes=10`；
  - `--data cifar100`：fine-100，`num_classes=100`；
  - `--data cifar100coarse`：上游把 `trainset.targets` 替换为官方 coarse `sparse2coarse(targets)`（`0..19`），`num_classes=20`（**在这种模式训练时污染的是 20 个粗类标签，不是 100 个细类标签！**）。
- 标签腐蚀调用链：`trainset = tf.load_trainset(args.data, transforms, path=args.data_dir)`（干净训练标签）→ `trainset = tf.corrupt_labels(args.corrupt)(trainset, args.lcr, args.lcs)`。只改 `trainset.targets`，测试集从不参与训练 loss。
  - `--corrupt` 可选值（上游 `train_func.corrupt_labels` 只接受下面 4 个字符串）：
    - `default`（对应 `default_corrupt`，**论文 Table 1 用的就是它**）：`np.random.seed(lcs)`，无放回挑 `int(N*lcr)` 个训练下标，每个下标的新标签从 `0..max(train_labels)` 中**均匀随机抽取（允许抽中原标签）** -> 期望实际改变率 = `lcr*(K-1)/K`。
    - `noisify_multiclass_symmetric`：对称转移矩阵（对角 `1-lcr`，非对角 `lcr/(K-1)`）-> 期望实际改变率 = `lcr` 本身。
    - `asymmetric_noise`：预定义的非对称类间翻转矩阵（比如 truck→automobile、bird→airplane 等，注意代码注释里写的映射：仅对部分类 `i` 翻转到固定 `j`）。
    - `noisify_pairflip`：成对标签互换。
- 训练超参（上游固定写死的部分 vs 命令行可传的）：
  - 命令行可传：`--arch`, `--fd`, `--data`, `--epo`（epoch 数），`--bs`（batch size），`--lr`，`--mom`（默认 `0.9`），`--wd`（默认 `5e-4`），`--eps`（**是 `eps²`**），`--gam1`, `--gam2`, `--corrupt`, `--lcr`, `--lcs`（腐蚀随机种子，默认 `10`），`--transform`（论文监督用 `default`：`RandomCrop(32, padding=8) + RandomHorizontalFlip + ToTensor()`，**没有 ImageNet Normalize**），`--save_dir`（注意下划线！），`--data_dir`（下划线！），`--tail`（直接拼在目录名末尾的字符串！）, `--pretrain_dir`。
  - **源码写死**：SGD（`lr=args.lr, mom=args.mom, wd=args.wd`），学习率调度 `MultiStepLR(optimizer, [200, 400, 600], gamma=0.1)`（在 epoch 200、400 各乘 `0.1`），`DataLoader(..., batch_size=args.bs, drop_last=True, num_workers=4)`（50,000 训练样本、`bs=1000` 时每个 epoch 恰好 **50** 个迭代步），loss 为上游 `loss.MaximalCodingRateReduction(gam1, gam2, eps=args.eps)`。
  - 模型 checkpoint：每个 epoch 保存一次 `model_dir/checkpoints/model-epoch{e}.pt`，`e` 从 **`0`** 到 **`epo-1`**（500 epoch 就有 `model-epoch0.pt` 到 `model-epoch499.pt`，最后一个 epoch 权重是 `model-epoch499.pt`）。

### 7.2 论文 Table 1 监督噪声实验（CIFAR-10，MCR²）直接复制命令

README 官方监督命令（第 150–155 行）就是：
`python3 train_sup.py --arch resnet18 --data cifar10 --fd 128 --epo 500 --bs 1000 --eps 0.5 --gam1 1 --gam2 1 --lr 0.01 --lcr <0.0..0.5>`

跑下面循环把 `lcr` `0.0..0.5` 全部训练出来（注意 `cd "$UPSTREAM_DIR"` 更省事，虽然直接用绝对脚本路径也能自动找到同级 `train_func` 模块）：

```bash
export SUP_SAVE="$OUT_ROOT/upstream_train_sup_c10"
mkdir -p "$SUP_SAVE"
cd "$UPSTREAM_DIR"

# 注意：上游 utils.init_pipeline(model_dir) 用的是 os.makedirs(model_dir)（没有 exist_ok=True）！
# 如果同一个目录已存在（例如同一个 --save_dir + 同参数重跑），会直接报 FileExistsError！
# 解决办法：每次重跑换一个新的 --save_dir，或者换不同的 --tail 后缀（见下例 TAG 带日期戳）。

for lcr in 0.0 0.1 0.2 0.3 0.4 0.5; do
  echo "=== Training unmodified upstream train_sup.py: CIFAR-10 fine, lcr=$lcr (corrupt=default) ==="
  "$PY" -u "$UPSTREAM_DIR/train_sup.py" \
    --arch resnet18 --data cifar10 --fd 128 \
    --epo 500 --bs 1000 --lr 0.01 --mom 0.9 --wd 0.0005 \
    --eps 0.5 --gam1 1 --gam2 1 \
    --lcr "$lcr" --lcs 10 --corrupt default \
    --transform default \
    --save_dir "$SUP_SAVE" --data_dir "$UPSTREAM_DATA_DIR" \
    --tail "_run1"
done
```

产出的模型目录名形如（`{lcr}` 会插入 Python float 默认格式字符串）：
`$SUP_SAVE/sup_resnet18+128_cifar10_epo500_bs1000_lr0.01_mom0.9_wd0.0005_gam11.0_gam21.0_eps0.5_lcr0.3_run1/`
目录里有：
- `params.json`（完整记录 `arch, fd, data, epo, bs, lr, lcr, lcs, corrupt, eps` 等）；
- `checkpoints/model-epoch0.pt` ... `model-epoch499.pt`；
- `losses.csv`（`epoch, step, loss, discrimn_loss_e, compress_loss_e, discrimn_loss_t, compress_loss_t`）。

> **磁盘空间提醒（重要，来自源码计算不是随口估计）**：
> `ResNet18(fd=128)` 的 `layer4` 宽度仍是 512，上面接一个 `Linear(512,512)` + `Linear(512,fd)`，参数量约 **11.2M**，一个 checkpoint `.pt` 文件约 **45 MB**。
> 上游 `train_sup.py` **每个 epoch 存一次且不覆盖旧 epoch** -> 单跑一次 500 epoch 存满就有 **`500 × 45MB ≈ 22 GB`**；上面 6 个 `lcr` 跑满约 **`~135 GB`**！
> 跑之前用 `df -h` 确认目标盘有充足空间。如果磁盘不够，有两种不修改上游源码的办法：
> 1. 先用 `--epo 100` 做阶段性验证（先确认趋势，不用于和 500ep Table 1 比精度）；
> 2. 或者后台起一个定时清理脚本只保留最近的 checkpoint（例如只保留最新 20 个和里程碑 epoch 200/400），你只管正常训练（用 shell 定期 `find ... -name 'model-epoch*.pt'` 排序删除旧文件即可，注意不要删正在写入的那个文件）。另外配合第 8 节，你可以每隔一段时间只对刚存完的 checkpoint 跑一次 `eval_upstream_ckpt.py` 记录曲线。

### 7.3 在 CIFAR-100 上跑 `train_sup.py` 并分清 `cifar100` 与 `cifar100coarse`

- 如果你想训 **100 个细类上的监督 MCR²**（`lcr` 污染的是细类标签 `0..99`，实际翻转率 `lcr*0.99`），用 `--data cifar100`；
- 如果你想训 **官方 20 个超类上的监督 MCR²**（`trainset.targets` 已被上游转成 `0..19` 官方超类，`lcr` 污染的是粗类标签 `0..19`），用 `--data cifar100coarse`（上游原生支持，见 `train_func.py` 第 90–95 行 `sparse2coarse`）。这种情况下的评测标签层级要与训练标签层级对齐（见第 8 节 `--train-label-level` 与 `--eval-labels`）。

```bash
# 示例：CIFAR-100 细类训练 (fine=100)
"$PY" -u "$UPSTREAM_DIR/train_sup.py" \
  --arch resnet18 --data cifar100 --fd 128 \
  --epo 500 --bs 1000 --lr 0.01 --mom 0.9 --wd 0.0005 \
  --eps 0.5 --gam1 1 --gam2 1 \
  --lcr 0.3 --lcs 10 --corrupt default \
  --transform default \
  --save_dir "$OUT_ROOT/upstream_train_sup_c100" --data_dir "$UPSTREAM_DATA_DIR" \
  --tail "_c100fine_run1"
```

---

## 8. 第 6 步：CE 基线训练（`train_ce_gpu.py`）与干净统一离线评测（`eval_upstream_ckpt.py`）

### 8.1 为什么必须自己准备一个 CE 脚本？（重要事实，别去上游找不存在的 `--loss ce`）

我们核实了上游 commit `78d3c45` 的全部训练脚本：**上游仓库只有 `train_sup.py`（只支持 MCR² 损失 `MaximalCodingRateReduction`）和 `train_selfsup.py`（只支持自监督 MCR² / CTRL 损失），根本没有 `train_ce.py`，`train_sup.py` 也没有 `--loss ce` 参数！**

但论文 Yu et al. 2020 正文 §3.1 声称“CE 和 MCR² 用了相同的训练参数”，而附录 App B.2 又写了一段 CE 的具体描述（标准 ResNet-18、宽度 `[64,128,256,512]`、最后一层线性分类器、用交叉熵训练、表征取倒数第二层的 512 维 penultimate avgpool 特征；训练时长 400 epoch、bs=1000、lr=0.1、在 150 和 300 epoch 衰减，wd=5e-4, mom=0.9）。因为论文正文和附录对 CE 的学习率/日程描述并不完全一致，上游又没给 CE 脚本，所以**精确逐位复现论文 Table 1 的 CE 列本来就有日程选择的不确定性**。

为此我们写了**外部独立的 CE 训练脚本 `a100_experiments/train_ce_gpu.py`**（**绝不改动上游一行源码**，通过 `import` 复用上游的 `BasicBlock`、`load_trainset`、`load_transforms`、`corrupt_labels`，保证数据增强、标签污染协议（含 `corrupt`/`lcr`/`lcs`）和上游完全一致）：
- 模型结构：`U.build_ce_penultimate_resnet18`（标准 32×32 ResNet-18 trunk，四个 stage 宽度 `[64,128,256,512]`，`layer4` 后 `avg_pool2d(..., 4)` 取 4×4 池化前未压扁的池化向量 -> **512 维 penultimate 特征，不做 L2 normalize**），外加 `nn.Linear(512, K_train)` 分类头用 cross-entropy 训练（对**受污染的训练标签 `yn`** 算 CE）。
- 训练保存格式和上游 `train_sup.py` 兼容（`params.json` + `checkpoints/model-epoch{e}.pt`），所以可以直接喂给我们的 `eval_upstream_ckpt.py` 做完全同一套干净离线评测！
- 三种 `--schedule-preset`（SGD 全部 `mom=0.9, wd=5e-4`）：

| `--schedule-preset` | `bs` | `epo` | `lr` | 学习率衰减 `milestones`（gamma=0.1） | 出处 |
|---|---|---|---|---|---|
| `paper_ce`（默认） | 1000 | 400 | 0.1 | `150,300` | 按论文 App B.2 CE 段落的字面参数 |
| `same_as_mcr2` | 1000 | 500 | 0.01 | `200,400` | 按正文 §3.1 “和 MCR² 相同训练参数”对齐 `train_sup.py` |
| `custom` | 256（或 `--bs` 覆盖） | 50（或 `--epo` 覆盖） | 0.01（或 `--lr` 覆盖） | 默认 `30`（由 `--milestones` 覆盖） | 自由消融 |

`--bs`（>0）、`--epo`（>0）、`--lr`（>0）非默认值时覆盖 preset 对应项；`--milestones` 留空 `""` 用 preset 自带列表，传 `"150,300"` 自定义，传 **`"none"`** 才是不衰减。日常自定义实验建议把 `--bs --epo --lr --milestones` 写齐最稳妥。

**关于论文 Table 1 参考数值（只列在文档里供你核对量级，绝不是我们测出来的）：**
论文 Yu et al. (NeurIPS 2020) Table 1 报告在 **CIFAR-10 干净测试标签、Nearest Subspace（`r_j = 30` 主成分）分类准确率**下，训练标签腐蚀率参数 `lcr` 为 `0.1 / 0.2 / 0.3 / 0.4 / 0.5` 时：
- **CE**：`90.91% / 86.12% / 79.15% / 72.45% / 60.37%`（作为对照，`lcr=0` 干净基线表中约 `92.20%` 量级；Table 4 基线报 `92.20%`）；
- **MCR²**：`91.16% / 89.70% / 88.18% / 86.66% / 84.30%`。
  - 论文 Table 6 报告 `eps²=0.75` 时 `lcr=0.1..0.5` 对应 `92.37 / 90.82 / 89.91 / 87.67 / 83.69%`；`eps²=1.0` 时对应 `91.93 / 91.11 / 89.60 / 87.09 / 84.53%`。
  - 论文 Table 5 说明 `r_j` 取 `10..50` 时对结果影响不大（`lcr=0` 时在 `92.17%–92.68%` 窄幅变化，默认推荐 `r_j=30`）。
- 看到这些数字时记住两点：
  1. 它们是**分类准确率（Nearest Subspace）**，不是聚类 NMI！要和我们的 `supervised_classification_accuracies_not_clustering` 里的 **`nearsub_rj30_..._class_acc`** 对比，**绝不能**和 `kmeans` 的 NMI 或 `leaf_cluster_nmi` 比！
  2. 子空间是在哪套标签上拟合的会显著影响结果！论文仓库的 `evaluate.py` 在拟合 SVM/nearsub 子空间之前会**用 `params['lcr']` 重新污染训练标签**（`train_labels = trainset.targets` 用的是 `yn`），而我们的 `eval_upstream_ckpt.py` **把“用干净训练标签拟合子空间”和“用受污染标签 `yn` 拟合子空间”分开成两组明确命名的指标同时报告**，彻底消除歧义。`--corrupt default` 下我们重建的 `yn` 与训练时的 `yn` 是**逐位一致**的（因为上游 `default_corrupt` 第一步就是 `np.random.seed(lcs)` 重置 RNG，且未改训练集样本顺序）。
  3. 此外上游 `evaluate.py --nearsub` 会同时算 `acc_pca`（减均值 `μ_j` 的 PCA 残差）和 `acc_svd`（**不减均值**的 TruncatedSVD 残差），但最后 `return` 返回的是 `acc_svd`（`--nearsub` 打印两行 `PCA: ...` 和 `SVD: ...`，**要看终端打印的 `PCA:` 那一行**才对应论文公式 `||(I - U_j U_j^T)(f(x') - μ_j)||`！）。我们的 `nearsub_rj30_...` 用的正是减 `μ_j` 的均值中心 PCA 残差公式。

### 8.2 跑 CE 基线（复制粘贴）

```bash
# A) 对齐正文“same training parameters as MCR²”的设定：bs=1000, epo=500, lr=0.01, milestones=200,400
#    在 CIFAR-10 fine 上跑 lcr=0.0, 0.1, 0.2, 0.3, 0.4, 0.5，直接和上面 train_sup.py 比
for lcr in 0.0 0.1 0.2 0.3 0.4 0.5; do
  "$PY" -u "$SKILL_REPO_DIR/a100_experiments/train_ce_gpu.py" \
    --mcr2-repo "$UPSTREAM_DIR" --data-dir "$UPSTREAM_DATA_DIR" \
    --device cuda --data cifar10 --transform default \
    --lcr "$lcr" --corrupt default --lcs 10 \
    --schedule-preset same_as_mcr2 \
    --out-root "$OUT_ROOT/ce_baseline_c10_sameasMCR2" \
    --run-name "ce_cifar10_lcr${lcr}_sameasMCR2_lcs10" \
    --save-every 25 \
    --skip-post-eval
done

# B) 或者跑论文 App B.2 字面的 CE 训练参数：bs=1000, epo=400, lr=0.1, milestones=150,300
#    把上面 --schedule-preset same_as_mcr2 换成 --schedule-preset paper_ce，--out-root 换个名字区分即可
for lcr in 0.0 0.1 0.2 0.3 0.4 0.5; do
  "$PY" -u "$SKILL_REPO_DIR/a100_experiments/train_ce_gpu.py" \
    --mcr2-repo "$UPSTREAM_DIR" --data-dir "$UPSTREAM_DATA_DIR" \
    --device cuda --data cifar10 --transform default \
    --lcr "$lcr" --corrupt default --lcs 10 \
    --schedule-preset paper_ce \
    --out-root "$OUT_ROOT/ce_baseline_c10_paperCE" \
    --run-name "ce_cifar10_lcr${lcr}_paperCE_lcs10" \
    --save-every 25 \
    --skip-post-eval
done
```

- `--run-name` 对应保存目录就是 `--out-root` 下的 `<run-name>`（`params.json` 与 `checkpoints/model-epoch{e}.pt`）。这里写 `--run-name` 明确给定了唯一名字，因此不会像上游那样因为参数撞名就报 `FileExistsError`，但注意**同一个 `out-root` 下同名 `--run-name` 重跑会覆盖该目录里的同名 epoch 权重**。
- 存档频率参数是 `--save-every N`（默认 10）：在第 `N, 2N, ...` 个 epoch 结束时保存，**且始终保存最后一个 epoch**；文件名是 `model-epoch{e}.pt` 而 `e` 是 **0-based**（所以第 25 个 epoch 结束时文件名叫 `model-epoch24.pt`，最后一个 epoch 是 `model-epoch{epo-1}.pt`）。传 **`--save-every 0`** 表示**只存最后一个 epoch**，最省磁盘！
  - 我们脚本里 `eval_upstream_ckpt.py` 默认取目录下最大的 `e`（`find_latest_epoch`），因为最后一个 epoch 一定被保存了，所以哪怕设 `--save-every 0`，评测器也能正确找到最后一个 checkpoint。
- 这里加了 `--skip-post-eval` 是因为我们想统一在下面用自己的批量评测循环调 `eval_upstream_ckpt.py`（这样 MCR² 和 CE 每次调用的所有参数一字不差）。如果你想训练完自动跑一次内置后处理评测，去掉 `--skip-post-eval` 即可（它会把 JSON 存到该模型的 `<model_dir>/clean_offline_eval/` 里，不会互相覆盖；加 `--eval-fine-and-coarse` 会同时跑 fine 和 coarse 两组）。

### 8.3 干净统一离线评测：`eval_upstream_ckpt.py`（为什么不用上游 `evaluate.py`？）

**我们不推荐直接用上游 `evaluate.py` 报结果，有 4 个源码层面的具体原因（你可以自己 `cat` 检查）：**
1. 上游 `evaluate.py` 第 128–129 行：`trainset = tf.load_trainset(...)` 后立刻 `trainset = tf.corrupt_labels(params['corrupt'])(trainset, params['lcr'], params['lcs'])`，把**受污染的 `yn`** 传给 `svm` / `nearsub` 拟合子空间与分类器——你无法区分“模型学出的子空间本身好不好”和“子空间是用污染标签切的”这两个效应；
2. 上游 `evaluate.py` 第 138 行写测试集是 `testset = tf.load_trainset(params['data'], test_transforms, train=False)`，**漏传了 `path=args.data_dir`**！它默认去当前工作目录 `./data/` 找测试数据 —— 如果你 `cd` 到了 `$OUT_ROOT` 去跑，它会去 `$OUT_ROOT/data/` 里以 `download=True` **重新联网下载一份 CIFAR**，或者下载失败/路径不一致！
3. 它的 `--kmeans` 调用 `cluster.py` 里的函数，且 `--n` 默认是 **10**：如果你在 CIFAR-100 上忘了写 `--n 100`（或者在论文 coarse-20 设定忘了 `--n 20`），就会把 100 个细类（或 20 个超类）硬聚成 10 类！此外上游 `cluster.py` 和 `utils.py` 里有较老的 sklearn API 用法（如 `utils.clustering_accuracy` 里 `from sklearn.metrics.cluster import supervised`，新版 sklearn 已移除，不能直接用！）。
4. 如上面所说，`evaluate.py --nearsub` 的函数最后 `return` 的是未减均值的 `acc_svd`，且 `num_classes = train_labels.numpy().max() + 1`（注释自己写了 `should be correct most of the time`——某个类恰好不在子集里就会漏算一类）。

我们交付的 **`eval_upstream_ckpt.py`** 正是为了修掉上述问题、做到干净公平对比（它也不修改上游任何文件，只 import 上游网络定义、`load_transforms`、`corrupt_labels` 在 dummy 上算 `yn`）：
- 网络定义不经过上游硬编码 `.cuda()` 的 `tf.load_architectures`，按 `params.json` 里的 `arch` 直接实例化干净的 `ResNet18(fd)` / `ResNet18Control(fd)`（支持 `resnet18`、`resnet18ctrl`、`resnet18stl`、`vgg11`、`resnet10mnist`、`resnext29_*` 和我们 CE 的 `arch="ce_resnet18_penultimate512"`），去掉 `module.` 前缀后 `load_state_dict(..., strict=True)` 严格加载权重；
- 支持 `--device cuda`（A100 上抽特征很快）和 `--device cpu`；
- 测试特征始终只在 `transform="test"`（纯 `ToTensor()`，无随机 crop）下抽取；给上游 loader 传 `train=True` 和 `train=False` 都**显式传了 `path=args.data_dir`**；断言加载出的 `ds_tr.targets` 与 `ds_te.targets` 从头到尾没被改动；
- `yn` 是在完整 50,000 条干净训练标签上重建后再按抽样索引切开的（所以即使你加了 `--max-train 5000` 做快速检查，`yn` 的随机抽样位置也与完整训练时的前若干样本对齐——注意 `--max-train` 只是抽一部分做线性读出评测以省时间，正式报告建议 `--max-train 0 --max-test 0` 全量！）。

**`eval_upstream_ckpt.py` 参数层级关系（看一遍就不会配错）：**
- `--data-name`（默认 `auto` = 读 `params.json` 里的 `data`）：控制底层数据集是 `cifar10` 还是 `cifar100`（包括当 `params['data'] == 'cifar100coarse'` 时底层图像与 clean fine/coarse 都从 `cifar100` 加载）。
- `--train-label-level`（`auto` / `fine` / `coarse`）：**训练时哪个层级的标签被污染了**（`auto` = `data_name=='cifar100coarse'` 时为 `coarse`，其它都是 `fine`）。重建 `yn` 时严格在 `train_label_level` 对应的干净标签上做！
- `--readout-label-level`（`auto` / `fine` / `coarse`）：LinearSVC / kNN / Nearest-Subspace 分类读出时用什么标签空间（`auto` = 跟 `train_label_level` 一致；若设为 `coarse` 且训练在 fine 上污染，也会算用 `coarse_from_fine(yn_fine)` 映射得到的粗类标签去拟合的准确率，并在 `labels_used_to_fit_subspaces...` 里写明这样细类翻对/翻错到同组超类的 nuance）。
- `--eval-labels`（`auto` / `fine` / `coarse`）：**仅控制“聚类 KMeans 对比哪个层级的干净测试标签”**！
  - `fine`：KMeans 的 `n_clusters` 为 `K=10`（C10）或 **`K=100`（C100）**，和干净测试 fine 标签算聚类 ACC/NMI/ARI；
  - `coarse`：KMeans 的 `n_clusters` 为 **`K=20`**（C100 官方 20 超类，`coarse_is_official=True`），和干净测试 coarse 标签算聚类 ACC/NMI/ARI（C10 若设为 `coarse` 则 `K=2` 本地 2 组，`coarse_is_official=False`）。
  - **两者完全独立运行、独立算指标，绝不在同一个 KMeans 里混 K！** 例如一个 C100 fine 训练的 MCR² checkpoint，你可以对它分别跑一次 `--eval-labels fine`（得到 K=100 细类聚类表现）和一次 `--eval-labels coarse`（得到 K=20 官方超类聚类表现，对应论文 App B.2 C100 聚类基准的 K=20 超类语境）。

**复制粘贴批量干净评测上面训好的 MCR² 与 CE：**

> **关于 `--epoch` 参数**：默认不传 `--epoch` 时，`eval_upstream_ckpt.py` 会自动调用 `find_latest_epoch` 找该模型目录里编号最大的 `model-epoch{e}.pt`（例如 500 epoch 的 `train_sup.py` 训练完就是 `model-epoch499.pt`）。如果你想评测特定 epoch（例如学习率第一次衰减后的第 200 epoch 对应文件 `model-epoch200.pt`），再显式传 `--epoch 200` 这样的**非负整数**（文件名是 `epoch0` 到 `epoch{epo-1}`）。

### 8.3 批量干净评测命令（直接复制下面这版）

```bash
run_clean_eval () {
  local MD="$1"      # 模型目录（含 params.json 和 checkpoints/model-epoch*.pt）
  local EVAL_LV="$2" # 聚类标签层级：fine 或 coarse
  local TAG="$3"     # 输出子目录名（每个 run 给唯一 TAG，互不覆盖）
  local RO_LV="$4"   # 监督读出标签层级：fine 或 coarse（默认与训练标签层级一致即可）
  "$PY" -u "$SKILL_REPO_DIR/a100_experiments/eval_upstream_ckpt.py" \
    --model-dir "$MD" \
    --mcr2-repo "$UPSTREAM_DIR" \
    --data-dir "$UPSTREAM_DATA_DIR" \
    --device cuda \
    --eval-labels "$EVAL_LV" \
    --readout-label-level "$RO_LV" \
    --kmeans-n-init 10 \
    --ns-n-comp 30 \
    --knn-k 5 \
    --max-train 0 --max-test 0 \
    --out-dir "$OUT_ROOT/clean_eval_all/${TAG}" \
    --save-features-pt "$OUT_ROOT/saved_clean_features/${TAG}.pt"
}

# 1) 评测 第 7 节 训好的上游 CIFAR-10 MCR² (supervised, data=cifar10, train-label-level=fine)
for lcr in 0.0 0.1 0.2 0.3 0.4 0.5; do
  # 用 Python 稳健查找匹配 lcr 目录（避免 shell 手工拼浮点数如 0.1 vs 0.10 出错）
  MD="$("$PY" - "$OUT_ROOT/upstream_train_sup_c10" "$lcr" <<'PYEOF'
import json, sys
from pathlib import Path
root, want_lcr = Path(sys.argv[1]), float(sys.argv[2])
cands = [p.parent for p in root.rglob("params.json") if p.parent.name.startswith("sup_resnet18+128_cifar10_")]
cands = [p for p in cands if abs(float(json.loads((p / "params.json").read_text()).get("lcr", -1)) - want_lcr) < 1e-9]
assert cands, f"no model_dir found for lcr={want_lcr} under {root}"
print(str(sorted(cands, key=lambda p: p.stat().st_mtime)[-1]))
PYEOF
)"
  echo "Found MCR2 model_dir for lcr=$lcr: $MD"
  run_clean_eval "$MD" "fine" "mcr2_c10_lcr${lcr}_fineEval" "fine"
done

# 2) 评测 CE 基线（以 paperCE 目录为例；same_as_mcr2 改路径即可）
for lcr in 0.0 0.1 0.2 0.3 0.4 0.5; do
  run_clean_eval "$OUT_ROOT/ce_baseline_c10_paperCE/ce_cifar10_lcr${lcr}_paperCE_lcs10" \
    "fine" "ce_paperCE_c10_lcr${lcr}_fineEval" "fine"
done

# 3) 如果你训了 CIFAR-100 (data=cifar100, fine 训练) 的 checkpoint：
#    分别做  K=100 fine 聚类评测  和  K=20 官方 coarse 聚类评测（对应论文 App B.2 的 K=20 超类语境）
# 示例（把下面的 MD_C100 换成你实际的模型目录，或按上面的 rglob 方式查找）：
# MD_C100="$OUT_ROOT/upstream_train_sup_c100/sup_resnet18+128_cifar100_epo500_bs1000_lr0.01_mom0.9_wd0.0005_gam11.0_gam21.0_eps0.5_lcr0.3_c100fine_run1"
# run_clean_eval "$MD_C100" "fine"   "mcr2_c100fine_lcr0.3_fineK100_eval"   "fine"
# run_clean_eval "$MD_C100" "coarse" "mcr2_c100fine_lcr0.3_coarseK20_eval" "fine"
#   说明上面两句：--eval-labels coarse 会让 KMeans(K=20) 对比干净的官方 20 超类测试标签 (coarse_is_official=True)，
#   而第四个参数 "fine" 表示监督读出 LinearSVC/Subspace 仍在训练所用的 fine-100 标签层级上评（互不污染）。

# 4) 如果你是用 --data cifar100coarse 训练的（训练时污染的就是 20 粗类标签）：
#    run_clean_eval "$MD_C100_COARSE" "coarse" "mcr2_c100coarse_trCoarse_evalCoarse" "coarse"
#    此时 --train-label-level auto 会自动识别为 coarse（因为 params['data'] == 'cifar100coarse'），在 K=20 标签上重建 yn！
```

**看 `eval_upstream_ckpt.py` 输出的 JSON 结构（`clean_eval_{arch}_{data_name}_{eval_level}_epoch{ep}.json`）：**

- `clustering_vs_clean_test_labels`（全部是**聚类指标**，对比干净测试标签）：
  - `task_description`（用人话写明 K 是多少、fine 还是 coarse、`coarse_is_official` 是 True 还是 False）、`k_target_classes`（`10`/`100` 或 `20`）、`coarse_is_official`、`test_label_corrupted: False`；
  - `kmeans_test_fit`：KMeans **只在测试特征上拟合**（`fit_data` 字段写明 label-free fit on clean TEST features），然后直接对比干净测试标签 -> `acc / nmi / ari`（具体子字段见 `m1`，含 `acc`, `nmi`, `ari`, `purity` —— 若查具体键名可以 `python -c "import json; ..."` 或直接看终端打印的 `[聚类·干净测试标签] KMeans(测试特征拟合,无标签) -> ACC/NMI/ARI = ...`）；
  - `kmeans_train_fit_predict_test`：KMeans **只在训练特征上无标签拟合**（`z_train`），再对测试特征 `.predict` -> 对干净测试标签的聚类 ACC/NMI/ARI。
- `supervised_classification_accuracies_not_clustering`（全部是**分类准确率，键名带 `class_acc`，绝不是聚类指标！**）：
  - `label_space`：写明了读出标签空间是 `fine-10`、`fine-100` 还是 `coarse-20 (official CIFAR-100 superclasses)`；
  - `subspaces_and_classifiers_fit_on_CLEAN_train_labels`：
    - `svm_C1_clean_labels_class_acc`（LinearSVC，`C=1`）；
    - `cos_knn_k5_clean_labels_class_acc`（cosine 相似度 kNN-5）；
    - `nearsub_rj30_clean_labels_class_acc`（Nearest-Subspace，`r_j=30` 均值中心 PCA 残差 `||(I-UU^T)(x-μ_j)||`，子空间用**干净训练标签**分组拟合 —— 这是“理想干净子空间”参照）；
  - `subspaces_and_classifiers_fit_on_NOISY_train_labels_yn`（**仅当模型 `lcr > 0`** 时出现！`lcr=0` 时训练本来就没污染，不需要重复这组）：
    - 上面同名的三个 `*_noisy_yn_class_acc` 指标，但子空间和分类器是用**受污染的训练标签 `yn`** 拟合的 —— 这对应“真实有监督噪声训练下你手里实际拿到的标签 `yn` 去建子空间”的效果；
    - `noisy_label_yn_summary`：里面有 `lcr`、`corrupt_mode`、`lcs` 以及 `actual_train_label_change_fraction`（实测 `yn` 相对干净 `y_train` 的真正翻转比例！一眼看出 `lcr=0.3` 在 `default` 模式下实际改变了约 `0.27`（C10 K=10）而非 0.3）。
- 同时也注意 `--save-features-pt` 保存的文件：
  `eval_upstream_ckpt.py` 抽取好的特征（`z_train`, `z_test`：上游 `fd` 维特征，比如 128 维；`Zmm_train`, `Zmm_test`：训练特征上做 label-free PCA(64) + L2 得到的 64 维特征）、`y_train_clean` 与 `y_test_clean`（**干净 FINE 细类标签 `0..9` 或 `0..99`**）、coarse 标签、`dataset`（统一为 `"cifar10"` 或 `"cifar100"`）。
  **这意味着你可以直接把 MCR² 模型（或 CE 模型，或用 `--override-lcr` 离线分析不同污染程度）抽出的干净特征 `.pt` 喂给第 5 节的 `run_frozen_hier_mm.py`！**

### 8.4 桥接实验：把上游 MCR² 学出的表征拿来跑你的层级 MM（`run_frozen_hier_mm.py`）

你可以把“MCR² 预训练好的特征”和“ImageNet 冻结特征”放在同一张表里比 `Zmm` 上的层级 MM（注意：这些是上游 MCR² 模型输出的归一化 `fd=128` 特征，默认存在 `.pt` 的 `z_train`/`z_test`；`--feat-space z` 直接用这 128 维，`--feat-space Zmm` 用脚本保存时对它算好的 PCA64）：

```bash
# 假设上面已经跑过 run_clean_eval，得到了 saved_clean_features/mcr2_c10_lcr0.3_fineEval.pt
# 用 label-free 初始化 + label_cost none/soft，层级 MM（hier 在 C10 上是 2 个本地粗类分支，coarse_is_official=False）
"$PY" -u "$SKILL_REPO_DIR/a100_experiments/run_frozen_hier_mm.py" \
  --features-pt "$OUT_ROOT/saved_clean_features/mcr2_c10_lcr0.3_fineEval.pt" \
  --dataset auto --feat-space z --device cuda \
  --trees flat,hier --inits label_free,noisy_labels --label-costs none,soft \
  --noise-mode mcr2_uniform --lcr 0.3 \
  --eps 0.70710678 \
  --n-sweeps 3 --n-iters-per-node 10 \
  --out-dir "$OUT_ROOT/bridge_mm_from_mcr2_feat/c10_mcr2sup_feat_lcr0.3"
```

> 上面这条特意演示了：
> - `--dataset auto`（自动读 `.pt` 里的 `dataset` 字段，防止人为把 C100 `.pt` 错写成 `--dataset cifar10`）；
> - 特征本身来自 `lcr=0.3` 训练出来的上游 MCR² 模型（**训练上游编码器时已经受了标签噪声影响，所以它的特征表征效果本身可能随训练 `lcr` 变化**）；而在下面的层级 MM 阶段，`--inits label_free` 的行依然不读标签，`--inits noisy_labels` 的行才额外看当前 `--lcr` 产生的 `yn`；
> - `--eps 0.70710678`（`sqrt(0.5)`）显式演示了把 skill 半径设成对应上游 `eps²=0.5` 的值（当然你也可以按自己的实验设计用 `--eps 0.5` 半径，只要写清楚约定即可）。

如果你想看**同一个冻结特征 `z` 在不同评测污染率 `lcr` 下的表现**而不重新训网络，也可以在 `eval_upstream_ckpt.py` 上加 `--override-lcr 0.4 --override-corrupt default --override-lcs 10`（它只改变在 dummy 上重建 `yn` 用的污染率，不会重新跑训练，也不会改模型权重；`params.json` 里的原始 `lcr` 会保留在记录里，标签层级注明 `override-lcr` 的说明）。

---

## 9. 第 7 步（可选，算力充足时）：不修改的上游 `train_selfsup.py` 自监督 MCR² / MCR2-CTRL 复现方向

如果你的实验想对齐论文的**自监督无标签表征学习 + KMeans 聚类**方向（论文 Table 7 语境），用上游自带的 `$UPSTREAM_DIR/train_selfsup.py`。它同样要求 CUDA GPU（源码硬编码 `.cuda()`），源码我们一行不改。

### 9.1 先搞懂上游自监督机制的源码细节（理解后就不会配错 `bs`、`aug`、`gam1`）

我们仔细读了上游 `train_selfsup.py` 与 `augmentloader.py`，以下都是代码里的确切行为：

1. **`AugmentLoader` 里的 `--bs` 是一整批包含所有增广后的图片总数**，不是原图数：
   - 每个 step 从训练集采样 `num_img = args.bs // args.aug` 张原图；
   - 对每张原图生成 `num_aug = args.aug` 个版本：代码 `apply_augments` 里**第 1 个版本是 `transforms.ToTensor()`（恒等原图，不做随机增广！）**，剩下 `num_aug - 1` 个版本才用 `self.transforms`（`--transform cifar` 对应 `RandomResizedCrop(32)`、`RandomHorizontalFlip(p=0.5)`、`ColorJitter(0.4,0.4,0.4,0.1)` 以 p=0.8 应用、`RandomGrayscale(p=0.2)`、`ToTensor()`，同样没有 ImageNet 均值方差归一化）。
   - 所以 `--bs 1000 --aug 50` 得到的是：`num_img = 1000 // 50 = 20` 张不同的原图（**`k = 20` 个分组，这就是 CTRL 里 `k=20` 的来源！**），每张 50 个视图，一共 `20 × 50 = 1000` 张图送进网络。
   - `batch_idx`（喂给损失当“伪类别”分组索引的张量）是 `np.repeat(i, num_aug)`，取值范围是 `0 .. num_img-1`（即 `0..19`，**共 20 个组**，**不是真实语义标签！训练完全不碰 `trainset.targets` 语义标签**）。`criterion(batch_features, batch_idx)` 没传 `num_classes`，于是内部 `num_classes = Y.max() + 1 = num_img`（组数 = 20）。
2. **自监督默认从不做标签污染**：`train_selfsup.py` 连 `--lcr` 参数都没有！研究“标签噪声鲁棒性”要用监督 `train_sup.py`（或我们的 CE / skill 实验）；自监督 `train_selfsup.py` 的分组标签是数据增广分组索引 `0..19`。
3. **每个 epoch 的实际迭代步数很大（源码算给你看）**：
   `AugmentLoader` 中 `size = len(trainset.targets) // args.bs * args.bs`（50,000 张训练集、`bs=1000` 时 `size = 50000`）；`_Iter` 每产出一个 batch 调用 `increment_step(num_img)`，`num_img = bs/aug = 20`（增加的是**原图计数**，不是 1000！），直到 `num_sampled >= size` 才停。
   **因此每个 epoch 的 step 数是 `50000 // (bs/aug) = 50000 / 20 = 2500` 步，而不是 50 步！**
   - 如果跑 `--epo 100`：**`100 × 2500 = 250,000` 个优化器迭代步**，每步前向+反向要算 **1,000 张 32×32 图**（整个训练总共 **2.5 亿次图像前向推理量级**的计算量！）。
   - 这就是 README 那条官方示例命令计算量很大的真正原因，**不要在不了解步数的情况下随手开 10 个任务把 GPU 全排满跑半个月**。我们一键脚本 `run_a100_pipeline.sh` 里把自监督开关 `RUN_UPSTREAM_SELF_SUP` 默认设为 `0`，就是防止误触长跑！
4. **学习率调度器里程碑和 `train_sup.py` 不同**：`train_selfsup.py` 里**写死** `MultiStepLR(optimizer, [30, 60], gamma=0.1)`（在第 30 和第 60 epoch 衰减 ×0.1），优化器是 `SGD(lr=args.lr, momentum=args.mom, weight_decay=args.wd)`，没有单独改 milestones 的命令行参数。
5. **checkpoint 保存机制（和 `train_sup.py` 一样看 `utils.save_ckpt`）**：`train_selfsup.py` 每 `step % 20 == 0` 调用一次 `utils.save_ckpt(model_dir, net, epoch)`，epoch 结束也调用一次，而 `save_ckpt` 写入的文件名是 **`model-epoch{epoch}.pt`**！所以：
   - 它**不会每 20 步多建一个文件**，而是不断**覆盖当前这个 epoch 的 `model-epoch{epoch}.pt`**；训练结束后最后一个 epoch 文件 `model-epoch{epo-1}.pt` 存的是**最后一个 epoch 最后一次写入的状态**（epoch 结束那一下 `save_ckpt` 会最后覆盖成 end-of-epoch 状态）。
   - 因此 `train_selfsup.py` 的 checkpoint 目录磁盘占用很小（只有 `epo` 个文件，每个约几十 MB），这对你评估磁盘预算非常有利！
   - 另一个来自源码的细节：`train_sup.py` 的 `model_dir` 名字模板是 `sup_{arch}+{fd}_{data}_epo{epo}_bs{bs}_lr{lr}_mom{mom}_wd{wd}_gam1{gam1}_gam2{gam2}_eps{eps}_lcr{lcr}{tail}`；而 `train_selfsup.py` 的名字模板**不带 `lcr`**（带 `aug`）：
     `selfsup_{arch}+{fd}_{data}_epo{epo}_bs{bs}_aug{aug}+{transform}_lr{lr}_mom{mom}_wd{wd}_gam1{gam1}_gam2{gam2}_eps{eps}{tail}`。
6. **`gam1` 对应组数 `k`**：CTRL（MCR2-CTRL）把原 MCR² 的 `gam1` 设成 batch 内分组组数（`k = bs // aug`），把 `gam2`（压缩项权重）设得很小（`0.05`）。README 与论文给的官方例子固定为：
   - `--bs 1000 --aug 50` -> `k = 1000/50 = 20` 组 -> 对应 `--gam1 20 --gam2 0.05`；
   - 如果你自己调整 `--bs` 或 `--aug`（比如服务器单卡跑 `--bs 1000` OOM 了改成 `--bs 500 --aug 50`），此时 `k = 500//50 = 10` 组，对应的 CTRL `gam1` 也应相应改成 `10`（而 `a100_experiments/run_a100_pipeline.sh` 的 E 模块默认 `SELF_SUP_GAM1 = SELF_SUP_BS / SELF_SUP_AUG` 自动帮你按这个比例算好了！）。如果只是普通平铺 MCR² 基线（论文里的 “MCR² plain”），则设 `gam1=1, gam2=1`。

### 9.2 论文自监督参考数值（Yu et al. 2020，仅供对照量级，非本机实测）

根据论文与 README：
- **CIFAR-10 自监督表征**（ResNet-18 `fd=128`，聚类时 `K=10` 对 C10 fine 标签）：论文报告普通 MCR²（`gam1=gam2=1` 类基线）的 NMI/ACC 约 **`0.544 / 0.570`**；而 **MCR2-CTRL**（`--arch resnet18ctrl --fd 128 --bs 1000 --aug 50 --eps 0.5 --gam1 20 --gam2 0.05 --lr 0.1 --transform cifar`）报告的 NMI / ACC / ARI 约为 **`0.630 / 0.684 / 0.508`**（指标依赖聚类拟合方式、KMeans 随机种子与 epoch 数，复现误差属正常范围）。
- **CIFAR-100 自监督表征**（论文 App B.2 明确 CIFAR-100 自监督聚类评估在 **20 个官方超类** 上进行）：MCR2-CTRL 在 **`K=20`（对 20 个官方 coarse 标签，而不是对 100 个 fine 标签！）** 下的 NMI / ACC / ARI 约为 **`0.362 / 0.347 / 0.167`**。
  - **重点提醒**：如果你在 CIFAR-100 自监督模型上用 `K=20` 去聚类，拿预测簇去对比 `K=20` 的官方 coarse 标签（我们的 `--eval-labels coarse`），那算的是“20 超类上的聚类 ACC/NMI/ARI”，可以和论文 `0.362/0.347/0.167` 的语境对照；如果你拿 `K=20` 的簇去对比 `K=100` 的 fine 标签算 NMI/ACC（或反过来 `K=100` 的簇去比 `K=20` 标签），那是另外一个完全不同的问题，不能混说。我们的 `eval_upstream_ckpt.py` 保证了 `--eval-labels coarse` 时 KMeans 的 `n_clusters` 就是 `20`，`--eval-labels fine` 时就是 `100`，**簇数和比较的干净标签类数永远相等**。
  - 如果你想方便阅读，我们跑完 C100 自监督后可以把 `coarse`（K=20 官方超类）和 `fine`（K=100 细类）**分开各跑一次** `eval_upstream_ckpt.py`，两个 JSON 放不同子目录，各自有清晰的说明，永远不会把 `coarse-20` 和 `fine-100` 写串。

### 9.3 自监督训练命令（复制粘贴，正式版）

建议用 `tmux` 或 `nohup` 跑后台（因为步数很多），并且每次用不同 `--tail` 防止 `FileExistsError`：

```bash
export SS_SAVE="$OUT_ROOT/upstream_train_selfsup_ctrl"
mkdir -p "$SS_SAVE"
cd "$UPSTREAM_DIR"

# (1) CIFAR-10 MCR2-CTRL (README 官方示例: 100 epoch, bs=1000, aug=50, gam1=20, gam2=0.05, lr=0.1)
"$PY" -u "$UPSTREAM_DIR/train_selfsup.py" \
  --arch resnet18ctrl --data cifar10 --fd 128 \
  --epo 100 --bs 1000 --eps 0.5 --gam1 20 --gam2 0.05 --lr 0.1 \
  --aug 50 --transform cifar \
  --save_dir "$SS_SAVE" --data_dir "$UPSTREAM_DATA_DIR" \
  --tail "_ctrl_run1"

# (2) CIFAR-100 MCR2-CTRL (README 官方示例超参同样为 100ep, bs=1000, aug=50；聚类对齐 K=20 官方超类)
"$PY" -u "$UPSTREAM_DIR/train_selfsup.py" \
  --arch resnet18ctrl --data cifar100 --fd 128 \
  --epo 100 --bs 1000 --eps 0.5 --gam1 20 --gam2 0.05 --lr 0.1 \
  --aug 50 --transform cifar \
  --save_dir "$SS_SAVE" --data_dir "$UPSTREAM_DATA_DIR" \
  --tail "_ctrl_run1"
```

（如果想跑普通 `gam1=gam2=1` 的 plain MCR² 自监督对照，可用 `--arch resnet18` 或保持 `resnet18ctrl` 并改 `--gam1 1 --gam2 1`；注意保持同一对照表里其它参数一致，并且 **plain MCR² 对照若改 `--arch` 就会同时改变 backbone 结构，论文对照时要区分“改变 backbone”与“改变目标函数 gam1/gam2”两件事**，建议在同一个 backbone 上固定 `--arch` 只改 `--gam1 --gam2` 做干净消融！）

### 9.4 自监督 checkpoint 干净评测命令（复制粘贴）

自监督的 `params.json` 里 `lcr` 字段不存在，`eval_upstream_ckpt.py` 读取时默认 `params.get("lcr", 0.0) = 0.0`，所以它**不会去重建标签污染 `yn`**（因为自监督训练本来就没有标签腐蚀），只干净地抽取特征、跑 KMeans 聚类（并顺便给出“用干净训练标签拟合子空间”的线性/分类参考）：

```bash
# 找到刚才存的 selfsup 目录（用 rglob 找最新带 params.json 的目录最稳妥）
find_ss_md () {
  local data_name="$1"
  "$PY" - "$SS_SAVE" "$data_name" <<'PYEOF'
import sys
from pathlib import Path
root, dn = Path(sys.argv[1]), sys.argv[2]
dirs = [p.parent for p in root.rglob("params.json") if p.parent.name.startswith(f"selfsup_resnet18ctrl+128_{dn}_")]
assert dirs, f"no selfsup model_dir found for {dn} under {root}"
print(str(sorted(dirs, key=lambda p: p.stat().st_mtime)[-1]))
PYEOF
}

SS_C10_MD="$(find_ss_md cifar10)"
echo "Evaluating selfsup C10 model_dir: $SS_C10_MD"
"$PY" -u "$SKILL_REPO_DIR/a100_experiments/eval_upstream_ckpt.py" \
  --model-dir "$SS_C10_MD" \
  --mcr2-repo "$UPSTREAM_DIR" --data-dir "$UPSTREAM_DATA_DIR" \
  --device cuda --eval-labels fine --readout-label-level fine \
  --kmeans-n-init 10 --ns-n-comp 30 \
  --out-dir "$OUT_ROOT/clean_eval_selfsup/c10_K10fine" \
  --save-features-pt "$OUT_ROOT/saved_clean_features/selfsup_c10_z.pt"
# 看 clustering_vs_clean_test_labels 里的 NMI / ACC / ARI（KMeans K=10 vs 干净 fine-10 标签）！

SS_C100_MD="$(find_ss_md cifar100)"
echo "Evaluating selfsup C100 model_dir: $SS_C100_MD"
# (a) 官方论文 C100 自监督聚类语境：K=20 vs 干净官方 20 超类测试标签 (coarse_is_official=True)
"$PY" -u "$SKILL_REPO_DIR/a100_experiments/eval_upstream_ckpt.py" \
  --model-dir "$SS_C100_MD" \
  --mcr2-repo "$UPSTREAM_DIR" --data-dir "$UPSTREAM_DATA_DIR" \
  --device cuda --eval-labels coarse --readout-label-level fine \
  --kmeans-n-init 10 --ns-n-comp 30 \
  --out-dir "$OUT_ROOT/clean_eval_selfsup/c100_K20coarse" \
  --save-features-pt "$OUT_ROOT/saved_clean_features/selfsup_c100_coarse_eval.pt"
# (b) 另一个独立任务：K=100 vs 干净 fine-100 测试标签（明确是 100 细类聚类，跟上面 K=20 不是一回事）
"$PY" -u "$SKILL_REPO_DIR/a100_experiments/eval_upstream_ckpt.py" \
  --model-dir "$SS_C100_MD" \
  --mcr2-repo "$UPSTREAM_DIR" --data-dir "$UPSTREAM_DATA_DIR" \
  --device cuda --eval-labels fine --readout-label-level fine \
  --kmeans-n-init 10 --ns-n-comp 30 \
  --out-dir "$OUT_ROOT/clean_eval_selfsup/c100_K100fine" \
  --save-features-pt "$OUT_ROOT/saved_clean_features/selfsup_c100_fine_eval.pt"
```

---

## 10. 结果汇总与快速读 JSON 的小工具

训练多了之后目录很多，建议用一个简短的 Python 汇总脚本把所有干净指标汇成表格（只从离线 JSON 读，绝不改任何训练文件）。下面这段命令你可以直接保存成 `$OUT_ROOT/collect_results.py` 运行：

```bash
cat > "$OUT_ROOT/collect_results.py" <<'PYEOF'
import json
from pathlib import Path

root = Path("OUT_ROOT_PLACEHOLDER")

print("==================== 1) 冻结/桥接特征上的层级 MM (对比干净测试 fine 标签 leaf_cluster_*) ====================")
print(f"{'summary_path (short)':<60} | {'arm_id':<42} | {'L':>3} | {'ACC':>6} | {'NMI':>6} | {'brCoAcc':>7} | {'M2s':>6}")
print("-" * 165)
for p in sorted(root.rglob("hier_mm_summary_*.json")):
    d = json.loads(p.read_text())
    if "synthetic" in p.name or str(d.get("data_origin", "")).startswith("synthetic"):
        continue  # 跳过 --synthetic 合成玩具数据（只统计 real 数据）
    for r in d.get("results", []):
        m = r["offline_clean_test_label_metrics"]
        bacc = "N/A" if m["branch_coarse_acc"] is None else f"{m['branch_coarse_acc']:.4f}"
        m2s = "N/A" if m["m2_soft"] is None else f"{m['m2_soft']:.4f}"
        rel = str(p.relative_to(root))
        if len(rel) > 60:
            rel = "..." + rel[-57:]
        print(f"{rel:<60} | {r['arm_id']:<42} | {m['num_leaves']:>3} | {m['leaf_cluster_acc']:>6.4f} | {m['leaf_cluster_nmi']:>6.4f} | {bacc:>7} | {m2s:>6}")

print("\n==================== 2) 模型 checkpoint 干净离线评测 (MCR2 / CE / selfsup) ====================")
for p in sorted(root.rglob("clean_eval_*.json")):
    d = json.loads(p.read_text())
    if "clustering_vs_clean_test_labels" not in d:
        continue
    cl = d["clustering_vs_clean_test_labels"]
    sup = d["supervised_classification_accuracies_not_clustering"]
    clean_ro = sup.get("subspaces_and_classifiers_fit_on_CLEAN_train_labels", {})
    noisy_ro = sup.get("subspaces_and_classifiers_fit_on_NOISY_train_labels_yn", {})
    km1 = cl["kmeans_test_fit"]
    km2 = cl["kmeans_train_fit_predict_test"]
    print(f"\n文件: {p.relative_to(root)}")
    print(f"  arch={d['arch']}, fd={d['fd_features_dim']}, data={d.get('params_json_or_source_info',{}).get('data')}, epoch={d['epoch']}, 训练lcr={sup['model_trained_with_lcr_from_params']}")
    print(f"  [聚类·干净测试标签] KMeans(在测试特征上拟合, 不看标签) ACC/NMI/ARI = {km1['acc']:.4f}/{km1['nmi']:.4f}/{km1['ari']:.4f}  (k_target={cl['k_target_classes']}, coarse_is_official={cl['coarse_is_official']})")
    print(f"  [聚类·干净测试标签] KMeans(在训练特征上拟合->预测测试, 不看标签) ACC/NMI/ARI = {km2['acc']:.4f}/{km2['nmi']:.4f}/{km2['ari']:.4f}")
    ns_clean = clean_ro.get("nearsub_rj30_clean_labels_class_acc")
    print(f"  [分类准确率·非聚类NMI] 读出空间={sup['label_space']}: NearestSubspace(rj=30) (干净标签拟合) class_acc = {ns_clean}")
    if "nearsub_rj30_noisy_yn_class_acc" in noisy_ro:
        print(f"  [分类准确率·非聚类NMI] 用受污染训练标签 yn 拟合 NearestSubspace(rj=30) class_acc = {noisy_ro['nearsub_rj30_noisy_yn_class_acc']:.4f} (yn 实测变化率={sup['noisy_label_yn_summary']['actual_train_label_change_fraction']:.4f})")
PYEOF

# 用 sed 把占位符换成你的 $OUT_ROOT 再运行（注意 sed 分隔符不要用 / 以免冲突，用 |）：
sed -i "s|OUT_ROOT_PLACEHOLDER|$OUT_ROOT|g" "$OUT_ROOT/collect_results.py"
"$PY" "$OUT_ROOT/collect_results.py" | tee "$OUT_ROOT/summary_tables.txt"
```

> 备注：上面 `collect_results.py` 里读取 `km1['acc']` / `km1['nmi']` / `km1['ari']` 的依据是 `U.cluster_metrics` 返回的键名（前面源码 `mleaf = cluster_metrics(...)` 后取的就是 `mleaf["acc"], mleaf["nmi"], mleaf["ari"], mleaf["purity"]`，完全一致！），以及 `clean_ro.get("nearsub_rj30_clean_labels_class_acc")`（和源码第 487 行 `d[f"nearsub_rj{args.ns_n_comp}_{tag_suffix}_class_acc"]` 中 `tag_suffix="clean_labels"` 拼接出来的键名一字不差）。如果你跑了不带 `--eval-labels` 默认值的其它配置，看 JSON 里面中文字符串 `task_description` 也能立刻知道每个数是在 `K=多少` 上算的。

---

## 11. 常见报错与排错（A100 服务器版）

| 现象 / 报错 | 真实原因 | 解决办法（不改上游源码） |
|---|---|---|
| `FileExistsError: [Errno 17] File exists: '.../sup_resnet18...'`（或 `selfsup_...`） | 上游 `utils.init_pipeline` 调用 `os.makedirs(model_dir)`，**`exist_ok=False`**。相同的 `--save_dir` + 参数 + `--tail` 重跑就炸。 | 换一个新的 `--save_dir`（例如加时间戳目录），或者每次给 `--tail` 加唯一后缀如 `--tail "_run2_$(date +%s)"`。 |
| `torch.cuda.is_available()` 为 `False` 或训练报 `no kernel image is available for execution on the device` | 装成了 CPU 版 torch，或者不小心装了 `torch==1.5.0`（上游 requirements.txt 的旧版本，不支持 A100 sm_80）。 | 用第 3 步的 `setup_a100_env_data.sh` 创建专用 venv（torch 2.5.1 + cu124）；若驱动太老，指定 `CUDA_WHEEL_TAG=cu121`。用 `nvidia-smi` 和 `torch.cuda.get_device_capability(0)`（应返回 `(8, 0)`）确认。 |
| `loss.py` 报 `'module' object is not callable` | 装成了 PyPI 上的 `progressbar` 包（或者和 `progressbar2` 混装冲突）。 | 在环境中 `pip uninstall -y progressbar progressbar33` 后 `pip install --force-reinstall progressbar2`。 |
| 跑 `evaluate.py`（上游原版）测试报错找不到数据 / 它去下载数据到当前目录 `./data/` | 上游 `evaluate.py` 第 138 行 `tf.load_trainset(..., train=False)` 漏写了 `path=args.data_dir`！ | **不要直接用上游 `evaluate.py`**。请用本手册的 `eval_upstream_ckpt.py`（它给 train=True 和 train=False 都显式传 `path=args.data_dir`）。如果你硬要用原版，只能 `cd` 到一个 `./data` 指向数据父目录的地方跑，而且它还是拿 `yn` 拟合子空间、返回 `acc_svd`。 |
| `AttributeError: module 'sklearn.metrics.cluster' has no attribute 'supervised'` 或调用 `cluster.py` 出错 | 上游 `utils.py` / `cluster.py` 用了 sklearn 很老的接口（写这仓库时是 sklearn ~0.22 年代）。 | 训练 `train_sup.py` / `train_selfsup.py` 本身不调用这些老函数（我们已验证在 `scikit-learn>=1.3` 下正常训练）；**只做训练用上游，聚类/子空间/分类评测全部用我们的 `eval_upstream_ckpt.py`**。千万不要为了跑原版 `evaluate.py` 去降级 sklearn 或修改上游代码。 |
| 训练 `train_sup.py` 时 DataLoader `num_workers=4` 卡死或报 shared memory / `/dev/shm` 错误（常见于 Docker/Slurm 容器） | 上游 `train_sup.py` 源码写死了 `DataLoader(..., num_workers=4)`，默认 `/dev/shm` 只有 64MB 不够分 worker 数据。 | 容器启动时加 `--ipc=host` 或 `--shm-size=8g`；Slurm 作业确认 `/dev/shm` 配额足够；或者把 `trainset` 放在本地 SSD 而非慢速网络盘上。不要改上游 `train_sup.py`。 |
| `train_skill_hier_gpu.py --tree-type balanced --ce-weight 1` 报错退出 | 设计上不允许：CE 锚点要求细类概率和标签对齐，而 `balanced` 只是按固定分叉数生成的纯拓扑树（`branching`），分支不对应真实类。 | 要加 CE 锚点（`--ce-weight > 0`）请用 `--tree-type flat` 或 `--tree-type superclass_scaffold`。在 `balanced` 上做无标签目标时请保持 `--ce-weight 0`。 |
| `extract_frozen_features.py` 报 ResNet 权重下载失败/连接超时 | A100 服务器连不上 `download.pytorch.org`。 | 在本地电脑下载 `https://download.pytorch.org/models/resnet18-f37072fd.pth`（sha256 `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`），`scp` 到服务器后，跑脚本时加 `--weights-path /path/to/resnet18-f37072fd.pth`（跑 `run_a100_pipeline.sh` 时设 `FROZEN_WEIGHTS_PATH=/path/to/...`）。 |
| `skill` 的 `load_dataset` 报 `FileNotFoundError: CIFAR-... local files not found` | 把 `$UPSTREAM_DATA_DIR`（里面多一层 `cifar10/`、`cifar100/` 子目录）传给了 skill 脚本的 `--data-root`！skill 找的是 `<data-root>/cifar-10-batches-py`。 | skill 脚本传 `--data-root "$SKILL_DATA_DIR"`（setup 脚本已经建好了里面指向解压目录的软链接 `cifar-10-batches-py`、`cifar-100-python`）。或者直接把 `$UPSTREAM_DATA_DIR/cifar10`（里面包含 `cifar-10-batches-py` 的那个目录）当 `--data-root`（C10 时）。 |
| 上游训练脚本传 `--data-root` 报 `unrecognized arguments` | 上游参数名是**下划线** `--data_dir` 和 `--save_dir`，没有 `--data-root`！ | 上游 `train_sup.py` / `train_selfsup.py` 用 `--data_dir` 和 `--save_dir`；我们 `a100_experiments/` 里的脚本用连字符 `--data-dir`（`train_ce_gpu.py`、`eval_upstream_ckpt.py`）、`--data-root`（`extract_frozen_features.py`、`train_skill_hier_gpu.py`，指 skill 格式目录）。仔细看对应小节的命令复制就不会错。 |
| 为什么我的 `flat` 行 `branch_coarse_acc` 和 `m2_soft` 在表里是 `None` / `NaN`？ | **这是设计本意，不是 bug！** 纯 flat 星树只有根和直接挂在根上的叶子，没有任何非叶分支。没有分支就谈不上“分支间粗类聚类”和“分支内细类 M2 指标”。 | 报告中写成 **N/A**（或留空），**绝不要写成 0**（写 0 会严重误导读者以为模型在这些指标上拿到了 0 分）！想看粗类分支指标请看 `hier`（C100 20 官方超类分支 / C10 2 本地组）或 `superclass_scaffold` 或运行了 `split` 长出非叶分支后的结果。 |
| 自监督跑了很久才 1 个 epoch，怀疑卡住了 | 看第 9.1 节：`bs=1000, aug=50` 时每个 step 只抽 `20` 张原图但生成 `20×50=1000` 张增广图，`size` 按 `50,000` 原图名额计数 -> **一个 epoch 有 2500 步，每步 1000 张图前向反向**！ | 正常现象，看 `$model_dir/losses.csv` 的行数和文件更新时间确认它在推进。先用 SMOKE 或小参数感受吞吐，正式跑放到 `tmux`/`nohup` 后台。 |
| `train_sup.py --data cifar100` 比 `cifar10` 显存占用高很多、跑得慢很多 | 上游原版 `loss.py` 给每个类维护 `m×m` 的矩阵 `Pi[j]`（`label_to_membership` 直接构造 `(K, m, m)` 张量：`K=100, m=bs=1000` 时这一个张量就有 **`100 × 1000² × 4B ≈ 400 MB`**，再加反向计算图），并在 `for j in range(k):` 里对 `W` (`d×m`) 做 `W @ Pi[j] @ W.T`（每类约 `d·m²` 量级浮点运算）！`K` 从 10 变 100 这部分计算量就是 **10 倍**。 | 这是上游原版实现结构决定的，没改代码就会如此。正常在 A100 上用 `--data cifar100` 训练即可，显存紧张时可适当减小 `--bs`（注意论文 `m` 就是 `bs`，改 `--bs` 也是改超参，需在结果里注明）；如果用我们自己的训练循环自定义损失，可以用 `a100_experiments/mcr2_fast_loss.py`（底层是 `mcr2_utils.mcr2_loss_fast`）里已验证与上游数值等价的向量化损失（它不分配任何 `m×m` 或 `(K, m, m)` 的 `Pi` 矩阵，而是只对每组特征 `W_j` 算 `d×d` 的 `W_j W_j^T`（形状 `(非空组数, d, d)`，`d=128` 很小）再批量 Cholesky/logdet，省掉大 `m²` 内存与矩阵乘法；注意它要求输入 `z` 已按行 L2 归一化，`eps_sq` 传上游 `eps²` 参数）。 |

---

## 12. 一页速查表（约定与常用对照）

| 项目 | 上游 MCR² (`train_sup.py` / `train_selfsup.py` / `loss.py`) | 本 skill (`skills/zentropy-mcr2`) 与 `a100_experiments/` |
|---|---|---|
| 编码率 `--eps` 的含义 | **`eps²`（平方后的值）**，分母 `m * eps`（即 `m * eps²`） | **半径 `eps`**，分母 `m * eps_skill²`（内部 `d / eps_skill²`） |
| 对齐上游 `--eps 0.5` 的值 | `--eps 0.5` | `--eps 0.70710678`（`sqrt(0.5)`） |
| Step 1 `Zmm` 默认使用半径 | — | `run_frozen_hier_mm.py` 默认 `--eps 0.5`（半径 0.5！） |
| 数据根目录参数 | `--data_dir`（指向含 `cifar10/`、`cifar100/` 的目录） | `extract_frozen_features.py` / `train_skill_hier_gpu.py` 用 `--data-root`（指向含 `cifar-10-batches-py` 的 skill 目录 `$SKILL_DATA_DIR`）；`train_ce_gpu.py` / `eval_upstream_ckpt.py` 用 `--data-dir`（指向上游布局的 `$UPSTREAM_DATA_DIR`） |
| `--save_dir` vs `--out-dir` | 上游用 `--save_dir`（下划线）；保存的模型文件夹自己起名 `sup_...` / `selfsup_...` | 我们脚本用 `--out-dir`（连字符；`train_ce_gpu.py` 用 `--out-root`） |
| 标签噪声的 `lcr`（`default` / `mcr2_uniform` 模式） | 训练时从干净 `trainset.targets` 造 `yn`；只污染 `N*lcr` 个选中下标，新标签从 `0..K-1` 重抽（可抽回原标签） -> **期望改变 `lcr*(K-1)/K`** | 同理 `noise_mode=mcr2_uniform`；`noise_mode=symmetric` 则是**翻向其它类** -> 期望改变 **`lcr`** |
| 标签用在哪 | `train_sup.py` 的监督 MCR² loss 看 `yn`（通过 `Pi` 计算 compressive loss，**不跑交叉熵**！MCR² 监督训练也是直接最小化编码率差，只是分组 Pi 来自 `yn`）；`train_selfsup.py` 用 `batch_idx` 增广分组号，不看语义标签 | `--label-cost none\|soft` **都不读标签**；`--ce-weight 0` 完全无标签 loss；`--ce-weight>0` 用 `yn` 做 CE 锚点；`--inits label_free` 初始化不读标签，`--inits noisy_labels` 初始化读 `yn`；所有干净标签只用于离线测试评测 |

**最后一个小提醒（监督 MCR² 也理解一下 loss 长什么样）：**
上游监督 `train_sup.py` 并没有用 softmax 分类器算交叉熵——它是把网络输出的 `fd=128` 维 L2 归一化特征 `z`，按当前的训练标签（若 `lcr>0` 就是 `yn`）分组成类子空间，最小化 MCR² 目标（经验压缩损失 `- gam2 * 判别编码率 + 类内编码率`），所以 **`train_sup.py` 没有最后 softmax 分类头 `Linear(128, K)`**！它的特征判类能力靠后面的最近子空间（Nearest Subspace）或 SVM/kNN 来读。这也是为什么评测它时应该用最近子空间（`nearsub_rj30_*_class_acc`）和聚类（KMeans NMI/ACC），而不能像普通分类网络那样直接拿一个线性层对 `y_test` 的 `logits` 当标准输出。我们外部 CE 基线 `train_ce_gpu.py` 则用传统的线性分类头 + CE loss 训练，取它 512 维倒数第二层特征做同样的下游公平评测。
