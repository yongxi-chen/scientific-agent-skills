# 自有软路由 + 编码率模型：有无 ZENN 多温度对齐的三组配对验证

> **一句话**：这是在**我们自己的模型**（编码器特征 `z` + 软叶路由 `pi_leaf` + 软编码率目标 `Rc − gam2*R_root`，平树 `K=C` 个叶）上做的三组配对实验，用 **ZENN 官方的多温度加权交叉熵机制** 改造我们自己的标签对齐项，**不是**复现 ZENN 原论文的 `E_net/S_net` 能量-熵网络。
>
> 沙盒本地只在合成原型小图（`--synthetic`）上跑通了代码冒烟与单元自检，**没有沙盒 CIFAR-10 结果**。真实结论必须由你在 A100 上跑完三组多 seed 后按下面的口径读取。

---

## 1. 三组到底怎么定义的

三组共用**完全相同的编码器与线性头**：

- `trunk`：CIFAR ResNet-18（`3×3` stride 1 卷积开头，通道 `[64,128,256,512]`，全局平均池化出 512 维，约 11.17M 参数）。
- `proj`：`Linear(512, fd)`，`fd=128`，之后做 L2 归一化得到单位球面上的特征 `z`（`‖z‖₂=1`，MCR² 约定）。
- `head`：`Linear(fd, C)`，CIFAR-10 平树时 `K = C = 10` 片叶子，`u = head(z)` 为叶子 logits，`pi_leaf = softmax(u)` 为软叶归属概率。
  - 在组 1 里 `head` 就是普通分类头；在组 2/3 里 `head` 就是我们的软叶路由器。
- 模型构建顺序固定为 `trunk → proj → head → tset`（温度模块 `tset` 在最后创建，且三组都建同样 `K=4` 的结构）。因此**同一 `seed` 下三组 `trunk/proj/head` 初始权重逐位相等（`torch.equal` 已实测通过）**，甚至初始化后全局 torch RNG 状态也一致，所以同一 seed 下三组连每个训练 batch 的样本顺序、随机裁剪/翻转增强结果都一样（已实测）。

三组训练损失（`yn` 表示实际喂给训练的标签：`lcr=0` 时 `yn = y_clean_train`，`lcr>0` 时为污染后的训练标签）：

| 组 | `--arm` | 损失函数 | 测试集固定预测规则（不吃任何测试标签） |
|---|---|---|---|
| 组 1 基准 | `CE_base` | `1.0 * CE(u, yn)`（纯交叉熵） | `argmax(softmax(u))` |
| 组 2 我们的模型 | `Ours_base` | `0.1 * (Rc − gam2*R_root) + 1.0 * CE(u, yn)` | `argmax(pi_leaf)`（数学上等于 `argmax(softmax(u))`） |
| 组 3 我们的模型 + ZENN 温度改造 | `Ours_zennT` | `0.1 * (Rc − gam2*R_root) + 1.0 * L_zennT`（只把标签 CE 换成 ZENN 式多温度加权 CE） | `mean_m softmax(u / T_m)` 再 `argmax` |

注意几个干净的对照性质：

1. **组 2 相对组 1**：只多加了我们的 `0.1*(Rc − gam2*R_root)` 编码率目标；两者的标签项都是权重 `1.0` 的普通 CE。
2. **组 3 相对组 2**：编码率项、权重、`pi_leaf` 公式、参数初始化**完全一样**，唯一改动是标签对齐项从普通 CE 换成 ZENN 的多温度 `qT` 加权 CE。所以 `组3 − 组2` 干净地回答“**ZENN 温度机制加到我们的模型上有没有用**”。
3. **已经彻底去掉互信息惩罚**：旧代码 `label_cost="soft"` 里 `Λ = H(p) − 平均行熵` 方向容易推错，这里组 2/3 编码率部分固定为 **`label_cost="none"`（纯软 MCR² `Rc − gam2*R_root`，`Lambda = 0`）**。

---

## 2. 具体公式与参数来源（含我们核对过的原始代码位置）

### 2.1 我们的软编码率项（与上游监督 MCR² 数值对齐）

对 batch 内 `B` 个单位向量 `z_i` 和软叶概率 `pi_leaf[i,l]`（`softmax(u)` 不归一化为硬 one-hot）：

```text
t_l     = sum_i pi_leaf[i, l],      P_l = t_l / B
S_l     = (sum_i pi_leaf[i, l] * z_i z_i^T) / max(t_l, 1e-4)
R_l     = 0.5 * logdet(I_fd + (fd / eps_skill^2) * S_l)
Rc      = sum_l P_l * R_l
R_root  = 0.5 * logdet(I_fd + (fd / eps_skill^2) * S_root),   S_root = z^T z / B
loss_code = Rc − gam2 * R_root
```

参数对应上游 `Ma-Lab-Berkeley/MCR2`（已只读核对 `loss.py` / `train_sup.py` 的说明记录）：

- 上游最小化 `Rc − gam2 * R_disc`（负的编码率增益 `G = R_root − Rc`）。上游 `train_sup.py` 默认 `--gam1 1.0 --gam2 1.0 --eps 0.5`，且官方 help 写明 `--eps` 指的是 **`eps²`**。
- 本脚本 `--eps-skill` 是**分辨率半径**（skill 约定），默认 `sqrt(0.5) ≈ 0.70710678`，即 `eps_skill^2 = 0.5`，与上游 `--eps 0.5` 完全等价；`--gam2` 默认 `1.0`。
- 上游 `train_sup.py` 本身不用 CE 分类头（把标签做成硬 `Pi` 放进 `Rc`），所以含噪标签下它的 `Pi` 也会被污染标签带着走。我们这里用的是**我们自己的软路由形式**：`pi_leaf` 由特征 `z` 经 `head` 算出，编码率对**软 `pi_leaf`** 求期望（`pi_leaf` 不强制等于 `yn`），另用标签项对齐叶子编号与类别编号。

### 2.2 为什么默认 `code_weight=0.1, label_weight=1.0`（在跑真实 CIFAR 之前定死）

这是用户特别强调的一点：**优化函数不只要可解释，还要看函数形式的坡度/梯度和尺度。**

我们在纯合成张量上测了 `fd=128, eps_skill²=0.5` 时的实际数值（**没有碰任何 CIFAR 测试集**）：

- 因为 `alpha = fd/eps_skill² = 256`，`R_root` 在随机特征下就有 **约 63 nat**，训练起来后 `loss_code = Rc − R_root` 绝对值可达 **7 ~ 26 nat**；而普通标签 CE 是 **2.30 (`ln 10`) → 0.1** 量级。
- 若用天真的 `code_weight=1.0`（1:1），传到路由器 logits `u` 上的梯度 RMS，编码率项是 CE 的 **约 2 ~ 14 倍**，标签对齐项会被压得很弱，叶编号对不准 `C` 个类，也埋没了 ZENN 温度机制的作用。
- 取 `code_weight=0.1, label_weight=1.0` 后实测：
  - 编码率对 `u` 的梯度 RMS 约为 CE 的 **0.5 倍**，对特征 `z` 的梯度 RMS 约为 CE 的 **0.8 倍**（同一量级，几何压缩/扩张有效塑形特征，但不压死标签对齐）。
  - 且组 2/3 的 `0.1*(Rc − R_root)` 完全共享，组 1 的 `1.0*CE` 与组 2 的标签项权重同为 `1.0`。
- 如果你想换比例，直接用 `--code-weight` / `--label-weight` 显式指定即可（会写进 `tag` 指纹，防混目录），但正式结论请保持三组间约定一致，不要为了追测试指标反复改。

### 2.3 组 3 借用的 ZENN 机制（只读核对官方 `WilliamMoriaty/ZENN`，commit `e09cf45`）

- `LearnableTSet`（与官方第 452–463 行一致）：
  - `raw_lambdas ~ N(0, I_K)`（`K = --zenn-k` 默认 `4`）；
  - `Ts = T_min + (T_max − T_min) * sigmoid(raw_lambdas)`，`T_min = 0.1, T_max = 10.0`（CLI `--zenn-t-min / --zenn-t-max`）；
  - 最前面拼一个**固定不学习**的 `1.0`，共 `M = K+1 = 5` 个温度。
- `p_{i,m,l} = softmax(u_i,l / T_m)`，`ce_bm[i, m] = −log p_{i,m, yn[i]}`（`u` 是我们的叶路由 logits）。
  - 官方 `_normalize_T` 已核对：只是把 `[M]` reshape 成 `[1,M,1]` 做广播，**不改温度数值**，所以这里直接除以 `Ts` 是同一形式。
- 官方 M 步两行原样照搬（**`qT` 不 detach**，官方 `em_train_step_optimized_T`）：
  ```python
  qT = torch.softmax(-lambda_sharp * ce_bm, dim=1)  # lambda_sharp = 5.0
  loss_label = (qT * ce_bm).sum() / N               # N = batch size
  ```
  梯度**同时**流过 `qT`（会反传更新 `tset.raw_lambdas`）和 `ce_bm`（更新编码器与路由头 `head`），已通过单测验证只有组 3 的 `raw_lambdas` 有非零梯度，组 1/2 的 `raw_lambdas` 不在优化器里。
- 优化器：三组主干/头都是 SGD `lr=0.1, momentum=0.9, weight_decay=5e-4`，Cosine 退火到 0，`grad_clip=1.0`（`grad_clip=1.0` 也是 ZENN 官方默认裁剪值）。组 3 的温度参数 `tset` 单独一组：`weight_decay=0`，学习率默认同 `--lr`（可用 `--lr-t` 单独指定）。组 1/2 的 `tset` 参数不进优化器。

> **禁用官方测试泄漏**：ZENN 官方自带的 `evaluate_accuracy_posterior_labeled` 在测试时拿 `y_test` 算 `ce` 和 `qT` 再挑温度（用测试标签选预测分布），**本实验绝不使用**。

---

## 3. 标签污染口径与指标纪律（请如实对外陈述）

### 3.1 污染方式（与上游 `default_corrupt` 逐元素一致）

- 只污染**训练集标签**，测试集标签和输入永远干净。
- 完全复刻上游 `Ma-Lab-Berkeley/MCR2` 的 `corrupt.py: default_corrupt`：
  - 在 `N` 个训练样本下标里**无放回**随机抽 `int(N * lcr)` 个位置；
  - 把这些位置的标签从 `0..C−1` 里**有放回、均匀随机**重抽（**允许抽回原来的标签**！）。
- 所以在 CIFAR-10（10 类）上，`lcr=0.3` 的**期望**实际翻转率是 `0.3 * (1 − 1/10) = 27%`（不是 30%）；本脚本在 `lcs=10`、50,000 张 CIFAR-10 标签规模下的模拟实现率约 **26.85%**，每次运行的**精确实际翻转率**记录在 `data_info.actual_train_label_change_fraction` 和 `result.json` 里。
- 用局部 `np.random.RandomState(lcs)` 生成污染，**不改全局 numpy 随机状态**；干净训练标签提前做副本快照、绝不原地修改（已断言验证）。三组在同一 `(lcr, seed)` 下共享**完全相同的一份 `y_tr_used`（保存在每格目录的 `train_labels_used.npy`）**。
- **诚实声明**：组 1/2/3 训练时都读取了训练标签（`lcr=0` 是干净 `y`，`lcr>0` 是含噪 `yn`）来对齐叶子/类别编号。因此主指标是**含噪标签训练下的干净测试集分类准确率（ACC）**，**不是**无监督聚类发现、也不是纯无监督方法。

### 3.2 主指标与参考指标（预先固定，绝不事后换）

1. **主指标 `test_label_acc_percent`**：干净测试集上固定规则预测的类别编号与干净 `y_test` 相等的比例（百分制）。
   - 组 1/2：`argmax(softmax(u))`；组 3：`argmax( mean_m softmax(u / T_m) )`（预注册固定规则，零标签参与）。
   - **固定训满 `--epochs`（默认 100）+ Cosine 退火，只用最后一轮权重**保存 `checkpoint_final.pt`、重新 `load_state_dict` 加载到全新实例后，**测试集只评一次**（`result.json` 里记录 `test_evaluated_count: 1`）。没有 early stop、没有挑最优 epoch。
2. **附带参考值（写进 `result.json` 和 summary 参考列，不与主指标混称）**：
   - `supplementary_at_T1_softmax_argmax_acc_percent`：组 3 也顺便算一下仅 `T=1` 的 `softmax(u)` argmax 干净测试 ACC，供你诊断“提升来自温度集成还是训练目标本身”。**它是参考值，不能拿来替换主指标让组 3 显得更高**（要换也必须在跑之前统一改协议）。
   - `clustering_consistency_of_hard_leaves_vs_clean_test_labels`：基础叶路由 `argmax(pi_leaf)` 对照干净 `y_test` 的置换不变 `NMI`（算术平均熵归一化）和 `ARI`（纯 numpy 实现，无需 sklearn/scipy）。因为叶编号在训练中被 `yn` 对齐过，它只是“学到的硬叶划分与类别结构的一致性参考”，不能吹成纯无监督聚类指标。
   - `train_fit_diagnostics_after_training_only`：训练结束后，在训练集（不做数据增强的 eval transform）上比较模型预测的叶编号与**干净 `y`** 的一致率、与**含噪 `yn`** 的一致率。它只用来诊断模型到底在多大程度上背了 `yn` 的噪声，不参与任何训练或选模。

---

## 4. 在 A100 服务器上怎么跑

依赖只需你服务器上已有的环境：`torch + torchvision + numpy`（画图额外用 `matplotlib`）。按你之前的 `A100_RUNBOOK.md`：
- Python 解释器：`$HOME/mcr2_a100_work/venv/bin/python`（torch 2.5.1+cu124）。
- 数据根目录传 **`--data-root "$HOME/mcr2_a100_work/data_skill"`**：因为本脚本用的是 `torchvision.datasets.CIFAR10(root=--data-root)`，它会在 `<data_root>/cifar-10-batches-py/` 下找文件（`$SKILL_DATA_DIR` 正好是这一层布局；不要传上层多套了 `cifar10/` 的 `data_upstream`）。默认离线 `download=False`，如果路径不对会立刻报错提示。
- 脚本**自包含**：把 `zenn_reverify.py` 这一个 `.py` 文件拷到 A100 任意位置就能跑，不依赖 skill 目录结构、不依赖上游仓库 import。

### 4.1 推荐顺序：先跑含噪主战场 `lcr=0.3`（9 次训练），再补 `lcr=0.0`（另 9 次）

```bash
PY="$HOME/mcr2_a100_work/venv/bin/python"
DATA_DIR="$HOME/mcr2_a100_work/data_skill"      # 内含 cifar-10-batches-py/
OUT_DIR="$HOME/mcr2_a100_work/results_ours_zennT_c10"

# 第一步：先跑含噪设定 lcr=0.3，3 组 × 3 seeds = 9 次训练（结果写进 $OUT_DIR）
CUDA_VISIBLE_DEVICES=0 "$PY" zenn_reverify.py grid \
  --data-root "$DATA_DIR" --out-root "$OUT_DIR" \
  --lcr 0.3 --seeds 0,1,2 --epochs 100 --batch-size 256 --device cuda

# 第二步：紧接着往同一个 --out-root 补跑干净设定 lcr=0.0（自动 SKIP 上面跑过的 9 格）
CUDA_VISIBLE_DEVICES=0 "$PY" zenn_reverify.py grid \
  --data-root "$DATA_DIR" --out-root "$OUT_DIR" \
  --lcr 0.0 --seeds 0,1,2 --epochs 100 --batch-size 256 --device cuda

# 或者一条命令直接跑满全部默认网格（默认就是 3 组 × lcr{0.0,0.3} × seeds{0,1,2} = 18 格）：
CUDA_VISIBLE_DEVICES=0 "$PY" zenn_reverify.py grid \
  --data-root "$DATA_DIR" --out-root "$OUT_DIR" \
  --epochs 100 --batch-size 256 --device cuda

# 随时汇总（不会重训，只读已完成的 result.json）：
"$PY" zenn_reverify.py summarize --out-root "$OUT_DIR"
```

- 断点续跑：每个格子跑在独立子进程里；已完成的格子（`result.json` 状态 `complete` 且配置指纹 `tag` 与本次参数完全一致）会被 `SKIP`。中途断电/中断后**原命令重跑即可**，只会接着跑没完成的格子（被中断重训的格子会先清掉半截的 `history.csv` / `qt_history.jsonl` 再从头训满，不会拼接脏日志）。改了超参却没加 `--overwrite` 会直接报错提醒，防止新旧配置混进同一张表。确认要重训某格就加 `--overwrite` 或换一个全新 `--out-root`。
- 预计耗时：在单张 A100 上，fp32 CIFAR ResNet-18、`batch_size=256` 训 100 epoch，粗略估计每次训练约 **8 ~ 15 分钟**，18 格共约 **2.5 ~ 4.5 小时**（取决于具体 A100 功耗墙/PCIe 数据加载）。第 1 个 epoch 跑完 `history.csv` 和终端就会打印实际的 `epoch_seconds`，你能立刻看到真实速度。如果赶时间，先只跑 `--lcr 0.3` 那 9 格（约 1.2 ~ 2 小时）。
- 切 CIFAR-100 也可以（加 `--dataset cifar100` 即可，`C=10→100`、`lcs` 与 `eps` 超参仍预先固定好再跑，不要用 CIFAR-100 测试集调参）。

### 4.2 产物目录与字段

每个格子存到 `<out-root>/cifar10_arm<arm>_lcr<lcr>_lcs10_s<seed>/`：

- `params.json`：配置指纹 `tag`、`data_info`（含实际翻转率）、参数量。
- `history.csv`：每轮 `train_loss_total`、组 2/3 的 `Rc`、`R_root`、`train_code_loss_Rc_minus_gam2R`、学习率、本轮耗时（组 1 的编码率列为空值 `N/A` 语义，不会伪造为 0）。
- `qt_history.jsonl`（仅组 3）：每轮平均温度权重 `qT`（`M=5` 个值），方便看模型是否过度集中在某个温度上。
- `train_labels_used.npy`：该次训练实际使用的 `yn` 数组。
- `checkpoint_final.pt`：第 `epochs` 轮结束时的模型权重（唯一用于测试的权重）。
- `result.json`：完整结果（主指标 `test_label_acc_percent`、参考值、NMI/ARI、训练集对干净/含噪标签拟合度、最终学到的温度列表 `final_temperatures_with_fixed_1_included`、实际翻转率、`wall_seconds`、`test_evaluated_count`）。

汇总产物写在 `<out-root>/` 下：
- `summary.json`：`groups`（每个 `lcr × arm` 的 `mean±std`、`seeds`、每个 seed 的数值 `individual_test_label_acc`）+ `paired_differences`（按相同 seed 配对的差值 `mean±std`、`left_wins` 计数、配对 seed 列表）。
- `summary.csv`、`summary_figure.png`：表格与主结果柱状图（黑点是单个 seed 实测值，误差棒是样本标准差 `ddof=1`），由 `summarize` 自动生成。
- `std` 约定：样本标准差 `ddof=1`（`n=1` 时记为 `null`/`None`，**绝不伪造 0 方差**）。

**训练过程动力学曲线图 `training_dynamics.png`**：用同目录下的辅助脚本 `plot_curves.py`（只需 `numpy + matplotlib`，不需要 torch，训练中也能随时跑来看前若干轮的进度）生成：

```bash
python3 plot_curves.py "$HOME/mcr2_a100_work/results_ours_zennT_c10"
```

它会读取各格目录的 `history.csv` 和 `qt_history.jsonl`，画 4 行（每个 `lcr` 一列）共享同口径的曲线：
1. 编码率目标 `Rc - gam2*R_root`（只画组 2、组 3；组 1 纯 CE 没有这一项，标为 N/A、**绝不画成 0**）；
2. 全局编码率 `R_root`；3. 叶内编码率 `Rc`（两者都是组 2/3 同一公式，可直接对照）；
4. 组 3 的温度权重 `qT` 平均值曲线（并在角落标注训练完 `result.json` 里的末轮平均温度 `Ts`，未跑完时该项自动省略）。

---

## 5. 结果出来以后怎么读（先把判读规则定好）

只把**同 `lcr`、同 `seeds`、同 epoch 预算**下的**配对差值**当结论依据（脚本会自动算这三对）：

1. **`Ours_zennT − Ours_base`**（最核心的一对）：
   - 含义：在**我们自己的模型骨架和编码率项完全不变**的前提下，把标签对齐从普通 CE 换成 ZENN 的多温度 `qT` 加权目标，到底有没有帮助。
   - 怎么看：看 3 个种子的 `mean±std` 以及每个 seed 是不是都往同方向走（`left_wins` 如 `3/3` 比单次平均更可靠）。如果 3 个 seed 波动很大、均值提升只有 1~2 个点而标准差有 2~3 个点，就老实写“在 3 个种子下未观察到稳定优势”，可以**预先声明后再补跑到 5 个 seed（`--seeds 3,4` 续跑）**，但不要因为数字不好看去临时换测试规则或挑 epoch。
2. **`Ours_base − CE_base`**：
   - 含义：在同一编码器/头上，加入我们的软路由 + 软编码率项（`Rc − gam2*R_root`）相对纯 CE 如何，干净（`lcr=0`）和含噪（`lcr=0.3`）分开陈述。
3. **`Ours_zennT − CE_base`**：
   - 含义：“我们的模型 + ZENN 温度改造”整套组合相对纯 CE 基准的总效果。
4. **合理的故事边界**：
   - 这组实验是**监督/含噪监督分类**框架（训练用了 `y` 或 `yn` 对齐叶编号），它能检验的是“编码率压缩目标能否替代/增强分类训练的几何正则、提高干净测试泛化”，以及“ZENN 的温度机制能否增强我们模型的标签对齐项”。
   - 它**不能**用来证明“我们的模型在完全无标签下自己发现了类别”（那要跑 `label_weight=0` 且训练完全不用 `y` 的另一套协议，而那样 `argmax(pi_leaf)` 就必须改用匈牙利匹配 ACC 而不是标签分类 ACC，两者别混）。
   - 若组 3 没赢组 2、或组 2 没赢组 1，**如实报数字与方差**。这组实验本身就是检验假设用的，负面结果同样是有价值的结论。

---

## 6. 代码已做过的本地自检（沙盒 CPU，合成小图，不代表真实 CIFAR 效果）

沙盒里已完成并通过：
1. **同 seed 初始权重逐位一致**：三组 `trunk/proj/head` 全部 `torch.equal`；三组可训练参数主体一致，组 3 仅多 4 个温度标量参数（`K=4`），`head` 与 `trunk/proj` 参数量三组完全相同。
2. **损失公式数值正确**：组 1/2/3 前向损失与手写的循环版 `Rc`、`R_root` 和 `qT` 参考公式在 `1e-4` 误差内一致；三组 `loss` 均有限且反传时 `trunk/proj/head` 所有参数都有有限梯度，只有组 3 的温度 `raw_lambdas` 有梯度。
3. **测试无标签泄漏**：`test_probs_fixed(arm, x, cfg)` 函数签名不接收标签，输出形状 `(B, C)`、非负、行和为 1。
4. **污染等价上游且不污染全局 RNG**：`corrupt_labels_upstream_default` 与上游 `np.random.seed(lcs)` + `default_corrupt` 逐元素完全相同，全局 `np.random` 状态保持不变，干净标签副本未被改动；同一 `(lcr, seed)` 三组加载的 `train_labels_used.npy` 逐元素一致。
5. **训练批次配对一致**：同 seed 下三组前若干批送入模型的增强后图像张量与标签字节完全一致（`num_workers=0` 和 `num_workers=2` 均验证）。
6. **端到端合成冒烟**：`3 组 × lcr{0, 0.3} × seeds{0, 1} = 12` 格合成小图训练、`summarize` 汇总（JSON/CSV/PNG）、重跑 `12/12` SKIP（约 0 秒跳过训练）全部通过；另测了 `n=1` 时 `std=None` 分支正常。
7. **NMI/ARI 自检**：标签随机置换后 NMI 和 ARI 均为 `1.0`，独立随机标签的 ARI 约为 `0`。

你也可以在 A100 上正式跑之前先花半分钟在服务器上自测一次合成冒烟（结果自动隔离到 `<out-root>/synthetic_smoke/`，汇总文件名前缀为 `synthetic_summary.*` 并在图标题标明 `SYNTHETIC SMOKE ONLY`，`summarize` 默认也优先只汇总真实结果）：

```bash
"$PY" zenn_reverify.py grid \
  --synthetic --synthetic-classes 10 --smoke-n-train 600 --smoke-n-test 300 \
  --epochs 2 --batch-size 128 --num-workers 2 \
  --out-root "$HOME/mcr2_a100_work/smoke_ours_zennT"
```
