# 连续叠熵（Continuous Sheaf Entropy）：三条研究方案的代码实现与验证

本目录实现论文草稿中的三条研究路线，并用合成数据验证其中的公式与结论。

| 研究方案 | 模块 | 内容 |
|---|---|---|
| A 理论 | `coding_rate.py`, `sheaf.py` | 连续叠熵递归 $\mathcal Z_v=\Lambda_v+\sum_c p_{c\mid v}\mathcal Z_c$，编码率链式法则，净收益 $\mathcal G$ |
| B 算法 | `sheaf.py` | 软划分的 MM + Blahut–Arimoto（BA）求解，自顶向下构建，自底向上剪枝 |
| C 诊断 | `diagnostics.py` | 用 $\mathcal G$、节点分解、$\eta$、临界分辨率 $\epsilon^\star$、几何夹角评价划分 |

运行方式（仓库根目录）：

```
python -m pip install numpy matplotlib pytest   # 或使用 venv
python -m pytest continuous_sheaf_entropy/tests -q
python -m continuous_sheaf_entropy.run_experiments
```

输出保存在 `results/summary.json` 与 `results/diagnostics.png`。

## 符号

- $Z\in\mathbb R^{d\times m}$：特征矩阵，列 $z_i$ 为单位范数样本（MCR² 约定）；$m$ 为样本数，$d$ 为维数。
- $w\in\mathbb R^m_{\ge0}$：节点的成员权重，即 $\Pi_v=\mathrm{diag}(w)$ 的对角元；$t_v=\sum_i w_i$ 为有效样本数。
- $\epsilon$：编码精度（分辨率）；$a=d/\epsilon^2$。
- $\Sigma_v=Z\,\Pi_v Z^\top/t_v$：加权二阶矩；$R_v=\tfrac12\log\det(\mathbf I+a\Sigma_v)$：编码率（nat）。
- $p_{c\mid v}=t_c/t_v$：条件概率；$\pi_{c\mid v}(i)=w_c(i)/w_v(i)$：条件隶属度，$\sum_c\pi_{c\mid v}(i)=1$。
- $\Lambda_v=H(p_{\cdot\mid v})-\frac1{t_v}\sum_i w_v(i)H(\pi_{\cdot\mid v}(i))$：标签信息（即互信息 $I(X;C)$）。
- $\Delta R_v=R_v-\sum_c p_{c\mid v}R_c$：Jensen 间隙，即划分带来的几何收益。
- $\mathcal G=R_{\rm root}-\mathcal Z_{\rm root}=\sum_{v\ \rm int}P_v(\Delta R_v-\Lambda_v)$：净收益，$P_v=t_v/m$。

## 已验证的结论

以下结论均由代码中的测试或实验直接验证（14 个测试全部通过）。

1. **编码率的 Gram 形式与直接行列式一致**（$d\le m$ 与 $d>m$ 两种情形）。
2. **边际能量是 $\partial(t_cR_c)/\partial w_i$ 的正确梯度**。推导：$tR=\tfrac t2\log\det M$，$M=\mathbf I+a\Sigma$，利用 $S=t(M-\mathbf I)/a$ 化简得
   $$e_c(i)=\tfrac12\big[\log\det M_c+a\,z_i^\top M_c^{-1}z_i+\mathrm{tr}M_c^{-1}-d\big],$$
   与有限差分在三个样本点上吻合。
3. **BA 更新是 MM 步**：线性化凹函数 $\sum_c t_cR_c$ 给出上界，BA 步精确最小化该上界，因此目标函数单调不增（测试通过）。固定点为 $\pi_{c\mid v}(i)\propto p_{c\mid v}\exp(-e_c(i)/\gamma)$，温度为 $\gamma$，无需额外的 $t_v$ 因子。
4. **闭式基准精确成立**：$d=100,K=4$ 的正交等大块，数值 $\Delta R$ 与 $\frac d2\ln(1+\epsilon^{-2})-\frac d{2K}\ln(1+K\epsilon^{-2})$ 在 $\epsilon=0.3,0.5,1$ 处逐位相同（$\epsilon=0.5$ 时为 45.0567 nat，$\Lambda=\ln4=1.3863$ nat）。
5. **链式法则与净收益恒等式**：单一分辨率下 $R_{\rm root}=\sum_{\rm int}P\Delta R+\sum_{\rm leaf}PR$，且 $\mathcal G=R_{\rm root}-\mathcal Z_{\rm root}$（测试与 A2 实验均给出相同数值 6.8028）。
6. **有效维数**：$d_{\rm eff}=\sum_j\frac{a\lambda_j}{1+a\lambda_j}=\partial R/\partial\ln(1/\epsilon)$，有限差分验证。
7. **$\Lambda$ 即互信息**：$\Lambda=\mathbb E_i\,\mathrm{KL}(\pi(i)\Vert p)\ge0$，测试通过。

## 实验结果（`run_experiments.py`）

**A 层级。**

- A2：真实层级（2 个超类、4 个叶）上，单一分辨率 $\epsilon=0.5$ 时 $\mathcal G=6.8028$，与 $R_{\rm root}-\mathcal Z_{\rm root}$ 一致；采用分辨率序列 $(1.0,0.5,0.5)$ 时分层求和得 $\mathcal G=1.3930$。两者不同，说明逐层分辨率确实改变了目标（见下方"修正"第 2 条）。
- A3：自顶向下构建在超类层上准确率为 1.000；叶层的类内划分被正确拒绝（边际 $\Delta R-\text{null}-\Lambda<0$）。

**B 划分。**

- B1：软 BA 在 $d=32,K=4$、噪声 0.05 下准确率 1.000，平均成员熵 0（硬划分）。
- B2：普通 $\mathcal G$ 随 $K$ 单调上升，argmax 在 $K=7$，**不能作为选择 $K$ 的准则**。去掉随机划分零模型后的 $\mathcal G_{\rm null}$ 在 $K=4$ 处取最大值 11.46，与真实 $K$ 一致。
- B3：从 8 个过分割簇出发，自底向上剪枝得到 4 个簇，准确率 1.000。

**C 诊断。**

- C1：标签噪声从 0 增至 0.5 时，$\mathcal G$ 从 12.76 单调降至 3.20，$\Lambda$ 基本不变（约 1.39），$\Delta R$ 下降。这说明噪声主要通过几何收益 $\Delta R$ 体现，而 $\Lambda$ 对噪声不敏感。
- C2：临界分辨率 $\epsilon^\star$：干净标签为 1.59，30% 噪声为 1.26。噪声使划分在更细的分辨率下即失效。

## 对草稿的检查与修正

1. **§3.2 M1 的 $\mathcal G$ 不能直接用于选 $K$。** 普通 $\mathcal G$ 对细分单调不减（与 P2 一致），需要减去随机划分的零模型均值（§2.4 的做法）。草稿在 §3.2 中漏掉了这一步，应补上：$\mathcal G_{\rm null}=\Delta R-\overline{\Delta R}_{\rm null}-\Lambda$。
2. **多尺度层级的分解要明确。** 只有单一分辨率时 $\sum_{v}P_v\Delta R_v$ 才会望远镜相消。使用分辨率序列时，$\mathcal G_{\rm layered}=\sum_\ell\sum_{v\in V_\ell}P_v[\Delta R_v(\epsilon_\ell)-\gamma_\ell\Lambda_v]$ 不再等于 $R-\mathcal Z$，它是一个新的目标而非恒等式。草稿 §2.1 的表述可以保留，但应注明两者的区别。
3. **$\gamma$ 的量级。** 在 $d=100$ 时 $\Delta R^\star\approx45$ nat，而 $\Lambda\approx1.4$ nat，两者相差一个数量级，因此 $\gamma$ 必须按维数或有效维数缩放。本实验在 $d=32$ 时 $\gamma=1$ 即可工作。
4. **合成层级的局限。** 构造"超类正交、叶在超类内部各向异性"的数据时发现，若叶正交于同一超类子空间，超类划分会与其他配对方式几何上等价，层级结构在几何上不可见。最终采用的各向异性叶使叶间差异为二阶效应，叶层的 Jensen 间隙仅略低于 $\Lambda$，因此叶层分裂被拒绝。这是诚实的结果，说明惩罚项起作用，但也意味着叶层的可分辨性需要更强的合成数据或真实数据来验证。

## 文件

- `coding_rate.py`：编码率、边际能量、有效维数、闭式基准。
- `sheaf.py`：树结构、$\Lambda$ 与 $\Delta R$、净收益、软划分（MM + BA）、自顶向下与自底向上构建。
- `diagnostics.py`：M1–M7 中的平坦划分诊断与临界分辨率。
- `data.py`：合成数据（子空间混合、正交框架基准、两级混合、标签污染）。
- `run_experiments.py`：全部实验与图表。
- `tests/test_identities.py`：恒等式与数值核的测试。
- `results/`：实验输出（JSON 与图）。


## CIFAR-10 实验（真实数据）

运行方式：

```
git clone --depth 1 https://github.com/YoongiKim/CIFAR-10-images.git /tmp/cifar/cifar_png
python -m continuous_sheaf_entropy.cifar_experiments supervised
python -m continuous_sheaf_entropy.cifar_experiments cluster
python -m continuous_sheaf_entropy.cifar_experiments select
python -m continuous_sheaf_entropy.cifar_experiments noise
```

**数据来源。** 官方 Toronto 源在沙箱中不可达，因此使用 GitHub 上的 JPEG 导出版本（50k 训练、10k 测试，每类 5000/1000，已核对计数）。它未与官方 pickle 逐字节比对，数据未入库。

**特征。** 像素展平后做 PCA（只在训练集拟合），再做 L2 归一化，符号约定与 MCR² 一致。没有可用的预训练网络权重，因此绝对精度远低于论文级结果，应理解为"像素特征上的相对比较"。

**协议。** 训练集中分层留出 5000 张作为验证集，超参数只在验证集上选择，测试集只用一次。

### 1. 有监督：类子空间分类器（`supervised.json`）

- 分类器：每类取 $\Sigma_k$ 的主子空间，只保留 $\lambda>\epsilon^2/d$ 的方向（即每方向编码率超过 $\tfrac12\ln2$），按最小残差分类。
- 网格：$d\in\{32,\dots,1024\}$，$\epsilon\in\{0.3,\dots,1.1\}$，共 30 组。
- 验证集选中：$d=1024$，$\epsilon=0.9$，验证准确率 0.3542。
- **测试准确率：子空间分类器 0.3525；最近质心 0.2575；逻辑回归 0.3878。**
- 选中的 $d$ 处于网格上界附近，更高维可能继续提升。

### 2. 无监督：软 BA 与 k-means（`cluster.json`）

- 调参网格：$d\in\{32,64,128\}$，$\epsilon\in\{0.5,0.9,1.3,1.8\}$，温度终点 $\gamma_{\rm end}\in\{1.0,0.3,0.1\}$，共 36 组。使用了标签（验证集 ACC）。
- 验证集 k-means（$d=128$）：ACC 0.2385，NMI 0.0961。
- 验证集选中：$d=64$，$\epsilon=0.9$，$\gamma_{\rm end}=0.1$，验证 ACC 0.2330。
- **测试（3000 张）：软 BA ACC 0.1913，k-means ACC 0.2323。软 BA 低于 k-means。**
- 验证到测试的下降（0.233 到 0.191）大于子采样的抽样误差，说明调参对验证集有一定过拟合。

### 3. 不用标签选择 $K$（`select.json`）

- 固定 $d=64,\epsilon=0.7$，$K=2,\dots,16$，在 2000 张验证样本上比较。
- $\arg\max_K\mathcal G_{\rm null}=7$（真实类数 10）；$\arg\max_K\mathcal G=16$（单调上升，不可用）。
- 结论：零模型修正后的准则能避免普通 $\mathcal G$ 的失效，但在像素特征上选出的 $K$ 仍偏小（7 而非 10）。

### 4. 标签噪声与临界分辨率（`noise.json`）

- 真实标签在 $d=64,\epsilon=0.7$ 下 $\mathcal G=-0.525<0$，即像素特征上真实类划分在此分辨率下不划算。这是一个实质结论，说明像素空间中的类结构不足以支撑 $\Lambda=\ln10$ 的标签代价。
- 临界分辨率 $\epsilon^\star=0.543$：只有在更细的分辨率下真实划分才有正的净收益。
- 标签污染 0 到 0.5 时，$\mathcal G$ 从 -0.525 单调降至 -1.127，与合成数据的方向一致。

## 三种方案与 MCR² 的完整对比（CIFAR-10）

运行方式。三个方案各有独立脚本，输出写入 `results/cifar/<FEATURES>/`：

```
python -m continuous_sheaf_entropy.cifar_plan_b grid prune kmeans test report   # 方案 B 与 MCR²-flat
python -m continuous_sheaf_entropy.cifar_plan_a grid test report               # 方案 A 层级
python -m continuous_sheaf_entropy.cifar_plan_c corr select test report        # 方案 C 诊断（需先运行方案 B）
```

`FEATURES` 取 `pixel`（默认）、`dino` 或 `cnn`；非像素特征需要设置 `FEATURE_FILE`。一次运行全部方案可用 `bash continuous_sheaf_entropy/run_cifar_plans.sh`。

**旧结果。** 早先的合并脚本 `cifar_compare.py` 已删除，其输出移至 `results/cifar/legacy_combined/`，不再引用。

**设置。** 同一套像素 PCA 特征；验证集 2000 张，测试集 3000 张。超参数只在验证集上选择。每个方法给出两种选择准则：**oracle**（用标签选验证 ACC 最高，作为上界）和 **label-free**（方案 B 用 $\mathcal G_{\rm null}$，方案 A 用分层 $\mathcal G$，MCR² 用 $\Delta R$，都不用标签）。

**MCR² 的处理。** 官方实现需要 GPU 训练 ResNet，沙箱做不到。这里的 MCR²-flat 是同一求解器取 $\gamma\to0.01$，即只最大化 $\Delta R$，没有标签代价也没有层级，因此是在相同特征上的公平对照。

**测试集结果（3000 张）**

| 方法 | 选择准则 | d | ε | ACC | NMI |
|---|---|---|---|---|---|
| 方案 B：软 BA | oracle（验证 ACC） | 64 | 0.9 | 0.191 | 0.081 |
| 方案 B：软 BA | label-free（$\mathcal G_{\rm null}$） | 128 | 0.9 | 0.215 | 0.090 |
| 方案 B：软 BA + 剪枝 | 验证调 $\gamma$ | 64 | 0.9 | 0.188 | 0.090 |
| MCR²-flat | oracle | 128 | 1.3 | 0.191 | 0.073 |
| MCR²-flat | label-free（最大 $\Delta R$） | 128 | 0.9 | 0.215 | 0.090 |
| 方案 A：层级 | oracle / label-free（分层 $\mathcal G$） | 64 | (0.5, 0.5) | 叶 ACC 0.224，超类 0.576 | 0.091 |
| k-means | 验证调 $d$ | 128 | - | **0.232** | 0.097 |

参考（全部 10000 张测试集，同一像素特征）：子空间分类器 0.353，最近质心 0.258，逻辑回归 0.388。

**文献参考（不可直接比较）。** Yu et al. (2020) 在 CIFAR-10 上用 ResNet-18 自监督特征得到 MCR²-Ctrl 的 ACC 0.684、NMI 0.630，k-means 为 0.229 / 0.087。我们的特征是像素，因此差距主要来自特征，不能归因于方法。

**方案 C：诊断量能否跟踪 ACC（验证集，27 组）**

| 诊断量 | Spearman ρ（与 ACC） | p |
|---|---|---|
| $\Delta R$ | +0.625 | 0.0005 |
| $\eta=\Delta R/\Lambda$ | +0.597 | 0.001 |
| $\mathcal G$ | +0.502 | 0.008 |
| $\mathcal G_{\rm null}$ | +0.358 | 0.067 |
| 成员熵 | −0.405 | 0.036 |
| $\Lambda$ | −0.196 | 0.33 |

在 K 选择上，$\arg\max\mathcal G_{\rm null}$ 选出 $K=2$，$\arg\max\mathcal G$ 选出 $K=15$，标签 oracle 为 $K=10$（真实值）。label-free 的 K 选择在这组数据上失败。

**结论与注意事项**

1. **三种方案在像素特征上都没有超过 k-means。** 测试 ACC 在 0.19–0.23 之间，k-means 0.232 最高。
2. **方案 A 的超类层没有信号。** 超类准确率 0.576 低于"全部预测为动物"的基线 0.6，因此层级只在叶层上有意义（叶 ACC 0.224），而叶层与方案 B 持平。
3. **MCR²-flat 与软 BA 基本相同。** 在该数据上，加入 $\Lambda$ 的惩罚并没有带来明显差别，这与方案 B 的理论预期一致（当 $K=10$ 时 $\Lambda$ 近似为常数）。
4. **诊断量中 $\Delta R$ 与 ACC 的相关最强。** $\mathcal G_{\rm null}$ 的相关性较弱，且 p 值不显著（0.067）。这与"$\mathcal G_{\rm null}$ 是更好的诊断"的假设不一致，需要如实写入论文。
5. **差距多数在噪声范围内。** 测试集 3000 张的 ACC 标准误约 0.75%，验证集 2000 张约 0.9%。0.19 与 0.22 的差异接近两个标准误，选择偏差也很明显：验证 ACC 0.233 到测试 0.191 的下降说明 27 组网格的 oracle 选择有过拟合。
6. **需要更强的特征。** 论文层面的比较必须使用深度特征（例如 ResNet 或自监督编码器的特征），这需要 GPU 与可访问的预训练权重，目前的沙箱不具备。

## 深度特征：权重获取尝试与冒烟测试

**结论：本环境拿不到任何预训练 CIFAR-10 或 ImageNet 权重，因此本仓库目前的全部结果仍是像素特征。**

按优先级检查的结果：

1. **方式 1（预训练 CIFAR 编码器，如 MCR²-CTRL 或 ResNet）。** 没有本地缓存（`~/.cache` 中只有 matplotlib 与 pip）。MCR² 官方仓库不含权重文件，其 release 页面没有资产。GitHub 的 release 资产会 302 跳转到 `objects.githubusercontent.com`，该域名不可达。`download.pytorch.org`、HuggingFace、Google 存储均不可达。
2. **方式 3（ImageNet 轻量骨干，离线缓存）。** 同样没有缓存。PyPI 上的 `robustbench`（0.2 MB）和 `timm`（2.8 MB）wheel 不含权重，权重仍要从外部下载。
3. **方式 2（CPU 从头训练，仅冒烟）。** 已完成。PyTorch 2.16（CPU 运行，无 CUDA）通过 PyPI 安装。编码器为 4 层 CNN，只用旋转预测（4 类旋转角）训练 1 个 epoch，不使用类别标签，因此特征对无监督聚类是合法的。

**冒烟测试结果。** 特征保存在 `/tmp/cifar/cnn_feats.npz`（不入库）。同一套流水线以 `FEATURES=cnn` 运行，结果写入 `results/cifar/smoke_cnn/`。这次运行的目的只是验证管线能跑通，不用于结论。

| 方法 | 测试 ACC（3000 张） |
|---|---|
| 软 BA（标签 oracle） | 0.187 |
| MCR²-flat（最大 $\Delta R$） | 0.192 |
| k-means | 0.222 |
| 方案 A 叶层 | 0.185 |

- 方案 A 的超类准确率为 0.533，仍低于"全部预测为动物"的基线 0.6。
- $\mathcal G$ 与 $\mathcal G_{\rm null}$ 的 Spearman 相关（与 ACC）都是 +0.07（p=0.72）。$\Delta R$ 的相关为 +0.77，比 $\mathcal G$ 强得多，说明在这组特征上，标签代价 $\Lambda$ 的惩罚反而削弱了诊断能力。
- 标签 $K$ 选择依然失败：$\arg\max\mathcal G_{\rm null}$ 与 $\arg\max\mathcal G$ 都选出 $K=2$。
- 注意：smoke 报告的"Reference"行引用的是像素特征下的有监督基线，与 CNN 特征不对应，请勿在 CNN 结果中引用。

**下一步。** 要做真正的深度特征实验，需要有人提供权重文件（放在仓库外，或者在本地提取好特征后上传到 `/tmp/cifar/`）。拿到后，`FEATURES` 机制（见 `cifar_common.py`）可以直接接入：只需把特征保存为与 `cnn_feats.npz` 相同格式即可。

## ZENN 式优化：用梯度训练同一目标（冻结特征）

ZENN（<https://github.com/WilliamMoriaty/ZENN>，CIFAR-10 的 ViT-B/32 脚本）用两个耦合网络 $E(x)$、$S(x)$ 输出每类、每个温度的分数，对温度网格做软最小（soft-min），再用 AdamW 端到端训练。本节保留这一优化结构，但把每个温度上的损失换成我们的净收益。

**构造。** 设 $\{T_m\}_{m=0}^{M-1}$ 为温度网格，$T_0=1$，其余 $T_m\in[0.1,10]$ 可学习。

$$
s_c(x,T)=-\frac{E_c(x)-T\,S_c(x)}{T+\epsilon_0}-\Big(\frac{S_c(x)}{100}\Big)^2,\qquad S=\mathrm{softplus}(\cdot),\qquad P_m(c\mid x)=\mathrm{softmax}_c\,s_c(x,T_m).
$$

这里 $\epsilon_0=10^{-9}$ 是数值保护。每个 $m$ 给出一个软划分 $Q_m=P_m^\top\in\mathbb R^{K\times n}$，$K=10$，$n$ 为批量大小。对批量计算

$$
p_c=\frac1n\sum_i Q_{ci},\quad \Lambda_m=H(p)-\frac1n\sum_i H(Q_{\cdot i}),\quad \Delta R_m=R(\mathbf 1)-\sum_c p_c R(Q_{c\cdot}),\quad L_m=-(\Delta R_m-\gamma\Lambda_m).
$$

$\Lambda_m$ 是标签信息 $I(X;C)$，$\Delta R_m$ 是 Jensen 间隙，$R(w)=\tfrac12\log\det(I+\tfrac{d}{\epsilon^2}\Sigma_w)$ 为编码率。$L_m=-G_m$，其中 $G_m$ 是单层净收益，它恰好等于 $R_{\rm root}-\mathcal Z_{\rm root}$（测试 `test_net_gain_equals_root_minus_sheaf_entropy` 验证）。温度混合与 ZENN 相同：

$$
q_m=\mathrm{softmax}_m(-5L_m),\qquad \mathcal L_{\rm sheaf}=\sum_m q_m L_m .
$$

ZENN 的监督目标为 $\mathcal L_{\rm CE}=\frac1n\sum_i\sum_m q_m(x_i)\,\mathrm{CE}_m(x_i)$，其中 $q_m(x_i)=\mathrm{softmax}_m(-5\,\mathrm{CE}_m(x_i))$。两者使用相同的头、温度网格、AdamW（学习率 $10^{-3}$，权重衰减 $10^{-4}$，余弦衰减，批量 512，20 轮，梯度裁剪 1）。

**与 ZENN 的差别。** ZENN 训练 ViT-B/32（8 卡 GPU），这里只能在冻结的像素 PCA 特征（$d=64$）上训练两个 MLP 头。因此只复现了损失结构与优化器，不复现其绝对精度。

**评估的两个注意点（重要）。**

1. ZENN 的测试评估使用标签：$q(T\mid x,y)\propto\exp(-\mathrm{CE}_m(x,y))$，再取 $\arg\max_c\sum_m q_m P_m(c\mid x)$。这把真实标签泄露进了预测，因此它不是有效的分类准确率。下表把它单独列出。
2. 我们的净收益目标不使用标签，因此其预测是无标签的。ZENN 的 CE 需要标签训练，其无标签预测只能取 $T=1$ 头，或用每个样本的预测熵做软最小（$q_m(x)=\mathrm{softmax}_m(-5H_m(x))$）。

**温度坍缩的修正。** 第一次运行中三个可学习温度落到同一个值，因为完全相同的初值使损失对 $T_1,T_2,T_3$ 对称，梯度永远相同。已改为初始化在 $[-2,2]$ 上等间距展开，并加入测试 `test_learned_temperatures_start_distinct`。

**运行方式**（仓库根目录；需要 `jax` 与 `optax`，已写入 `server_run.sh` 的依赖中）：

```
FEATURES=pixel python -m continuous_sheaf_entropy.cifar_zenn
FEATURES=dino FEATURE_FILE=/path/cifar_feats.npz python -m continuous_sheaf_entropy.cifar_zenn
```

**协议。** 与其他方案相同的像素 PCA 特征，验证集 2000、测试集 2000。`(eps, gamma)` 在验证集上按 Hungarian 准确率选择（使用标签，为 oracle 选择）：网格 $\epsilon\in\{0.9,1.3\}$，$\gamma\in\{0.5,1.0\}$，选中 $\epsilon=0.9$，$\gamma=0.5$。测试使用种子 0、1、2，报告均值 ± 标准误。

**结果（测试，pixel，d=64）**

| 方法 | 测试 |
|---|---|
| ZENN 目标，监督 CE，$T=1$ 头（无标签预测） | 0.339 ± 0.017 |
| ZENN 目标，监督 CE，熵加权温度混合（无标签） | 0.431 ± 0.011 |
| ZENN 目标，标签后验协议（**使用测试标签，不是有效准确率**） | 0.826 ± 0.003 |
| 我们的净收益目标，ZENN 优化器（无标签，Hungarian ACC） | 0.241 ± 0.008 |
| 我们的净收益目标，ZENN 优化器（无标签，NMI） | 0.117 ± 0.002 |
| 我们的目标，标签后验协议（诊断，使用测试标签） | 0.112 ± 0.025 |
| k-means（无标签，Hungarian ACC） | 0.230 ± 0.008 |
| k-means（无标签，NMI） | 0.104 ± 0.002 |
| 逻辑回归（有监督，确定性单次拟合，无种子方差） | 0.403 |

**结论。**

- ZENN 报告的高准确率主要来自评估中的标签泄露：同一模型在无标签预测下只有 0.34–0.43。
- 净收益目标经梯度训练后，聚类精度与 NMI 与 k-means 基本持平（0.241 对 0.230；0.117 对 0.104），但没有超过它。因此梯度优化在这组特征上没有带来额外收益。
- 学到的 $G_m$ 在四个温度上只差约 0.01 nat（见 `zenn_gd.json`），即温度混合几乎是均匀的，$\gamma=1$ 时聚类退化（验证 ACC 0.16）。
- 结果保存在 `results/cifar/<FEATURES>/zenn_gd.json` 与 `zenn_gd.md`。
