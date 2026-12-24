# ZENN 式目标函数 vs 交叉熵（CE）抗标签噪声配对重验（A100 运行说明）

## 1. 这次实验到底验证什么、不验证什么

- **验证的问题**：在**相同骨干网络、相同训练标签、相同无标签测试规则**下，ZENN 官方分类代码里的“能量 `E` + 内在熵 `S` + 多温度加权交叉熵（cross-zentropy）”是否比普通交叉熵（CE）**更抗训练标签噪声**？
- **不混用的概念**：
  - ZENN 官方在图像上做的是**有监督分类**（训练时要用标签算交叉熵，主指标是**测试集分类准确率 test accuracy**），**不是无监督 KMeans 聚类**。所以本实验的主指标是测试集分类准确率，不是聚类 ACC。
  - 这个实验参考了 ZENN 的**损失公式和温度学习过程**，但骨干用的是 **CIFAR 32×32 的 ResNet-18（从头训练）**，不是 ZENN 论文 CIFAR-10 官方脚本里的 ImageNet 预训练 ViT-B/32（224×224）。因此：**不要拿这里的绝对数值去对 ZENN 论文原图数值；结论只看我们自己这三组在同一规则下的公平对比。**

## 2. 三个组（重点看 C 能不能赢过 B，而不是只赢 A）

| 组 | 训练的网络 | 训练损失 | 测试时预测规则（全程不看测试标签） | 主干参数量（C10 实测） |
|---|---|---|---|---|
| `A_ce1` | 1 个 ResNet-18 | 普通交叉熵 CE（训练用 `yn`；`lcr=0` 时 `yn` 就等于干净 `y`） | 单个网络 `softmax` 后 argmax | 11,173,962（约 11.17M） |
| `B_ce2` | **2 个独立的 ResNet-18** | 两个各自算普通交叉熵取平均 `0.5*(CE1+CE2)`（同样吃 `yn`） | 两个网络 `softmax` 概率相加平均后 argmax | 22,347,924（约 22.35M） |
| `C_zenn` | **2 个独立的 ResNet-18**（一个当 `E_net`、一个当 `S_net`） | ZENN 官方 cross-zentropy + 多温度加权（公式一字照官方） | **5 个温度各自算 `softmax` 概率做均匀平均**（`probs.mean(dim=1)`）后 argmax，**不读任何标签** | 22,347,924（约 22.35M）+ 4 个温度参数 |

> 为什么必须有 B？因为 ZENN 原文用两个大网络，如果只跟 1 个网络的 A 比，别人会问“你的提升是不是只因为多堆了一个网络”。**B 和 C 主干个数、主干参数量、初始权重（同 seed 下逐位相同）全都对齐**，唯一差别是损失函数和打分方式。赢了 B 才算 ZENN 机制本身的功劳。

### ZENN 公式细节（已与官方源码核对）
- `S_pos = F.softplus(S_mat)`（保证熵非负）。
- 温度网格：`[1.0] + 4 个可学习温度`，可学习温度限制在 `0.1 ~ 10.0`（`sigmoid` 映射），共 **5 个温度**。`k_B = 1.0`（官方 `CoupledModel` 默认 `kb=1.0`）。
- 每个温度 `m` 下的分数：
  `score_{i,m,c} = -(E_c - T_m*S_c)/(k_B*(T_m + 1e-9)) - (S_c/(100*k_B))^2`
- 每个样本在每个温度下的交叉熵 `ce_{i,m}`；温度权重 `qT = softmax(-5.0 * ce)`（**按官方写法不加 detach**，梯度同时流经 `qT` 和 `ce`）；损失 = `sum_n sum_m qT[n,m]*ce[n,m] / batch_size`。
- **训练时温度权重确实用到了训练标签 `yn`（属于训练监督信号），测试时绝对不用温度权重挑标签，而是直接对温度均匀平均概率。**

### 测试纪律（红线）
1. **不用 ZENN 官方 `evaluate_accuracy_posterior_labeled`**：官方那个函数（源码第 555 行）是用**测试集真实标签**去算 `ce_mat` 再加权温度的（所以函数名里带 `labeled`）。本脚本**绝不**用它，只用上面的无标签规则。
2. **固定训练到第 `epochs` 轮，取最后一轮权重，测试集全程只评一次**。不挑测试集最高的 epoch、不早停、不碰测试标签做任何选择。测试标签只用来算最后那个分数。
3. **超参数事先固定，所有组共用一套**：默认 `SGD lr=0.1, momentum=0.9, weight_decay=5e-4, grad_clip=1.0`，学习率 `CosineAnnealingLR` 在设定 epoch 数内余弦退火到 0；batch size 默认 128；训练增强固定 `RandomCrop(32, padding=4) + RandomHorizontalFlip + Normalize`（测试无增强只 Normalize）。**本脚本不做任何超参数搜索。**
4. **标签污染方式跟之前服务器那次完全一样**：照抄上游 `default_corrupt`（`lcs=10`，无放回选 `int(N*lcr)` 个下标，再均匀随机抽新标签、允许抽回原标签）。所以 `lcr=0.3` 在 CIFAR-10 上实际改掉的标签比例是 **约 26.89%**（脚本会自动实测并写入 JSON）。三个组在同一个 `lcr` 下拿到的 `yn` **一字不差**，而且测试集标签永不修改。

## 3. 在 A100 服务器上怎么跑

只需要 Python 环境里有 **`torch`、`torchvision`、`numpy`**（训练汇总画图需要 `matplotlib`，不装也不影响训练结果 JSON/CSV 生成，只是少一张 PNG）。不需要上游 MCR² 代码，也不需要 ZENN 官方代码。

### 第一步（推荐先跑这个，最省钱）：只跑 `lcr=0.3` 含噪档的 9 次训练
3 个组 × 3 个种子（`0, 1, 2`）= **9 次训练**。单张 A100 串行大约 **3～4 小时**；如果有 3 张空闲 GPU，按 `--arms` 拆成 3 个终端跑只要 **约 1 个多小时**。

```bash
cd /你的存放目录

# 单卡跑（--data-root 填你服务器上存 CIFAR-10 的目录，即里面已经有 cifar-10-batches-py 的那层）
python3 zenn_reverify.py grid \
  --dataset cifar10 --data-root /home/chenyx/data --out-root ./zenn_runs \
  --lcr 0.3 --seeds 0,1,2 \
  --epochs 100 --batch-size 128 --num-workers 4 --device cuda
```
> `--data-root` 的路径请换成你服务器上实际的路径（之前的 Runbook 里你用过 `$SKILL_DATA_DIR` 或上游数据目录）。本脚本**默认离线模式不联网下载**；确认服务器能联网且想自动下载时再额外加 `--download`。

**断点续跑**：中途断了/SSH 掉了，**原封不动重敲同一条命令**即可——已完成的格子会自动 `SKIP`，没跑完的格子会从第 1 轮干净重跑（不会混用半截权重）。要强制重跑某格再加 `--overwrite`。

**多卡提速（零冲突的分工法）**：多台进程必须跑**不同格子**，最简单就是按 `--arms` 拆（因为每个格子目录里带 `arm` 名字，绝不会写到同一个文件夹）：
```bash
CUDA_VISIBLE_DEVICES=0 nohup python3 zenn_reverify.py grid --arms A_ce1   --lcr 0.3 --seeds 0,1,2 --data-root /你的数据目录 --out-root ./zenn_runs --epochs 100 > run_A.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 nohup python3 zenn_reverify.py grid --arms B_ce2   --lcr 0.3 --seeds 0,1,2 --data-root /你的数据目录 --out-root ./zenn_runs --epochs 100 > run_B.log 2>&1 &
CUDA_VISIBLE_DEVICES=2 nohup python3 zenn_reverify.py grid --arms C_zenn  --lcr 0.3 --seeds 0,1,2 --data-root /你的数据目录 --out-root ./zenn_runs --epochs 100 > run_C.log 2>&1 &
```

### 第二步：等 `lcr=0.3` 出结果后，再决定要不要补干净档 `lcr=0`
```bash
python3 zenn_reverify.py grid \
  --dataset cifar10 --data-root /你的数据目录 --out-root ./zenn_runs \
  --lcr 0.0 --seeds 0,1,2 \
  --epochs 100 --batch-size 128 --num-workers 4 --device cuda
```
（同样共享 `--out-root ./zenn_runs`，最后一起汇总。）

### 看结果（随时都能跑，只汇总已经完成的格子）
```bash
python3 zenn_reverify.py summarize --out-root ./zenn_runs
```
会生成：
- 屏幕上直接打印一张表：每组的 `mean ± std`（样本标准差 `ddof=1`；如果只有 1 个种子会明确写 `n=1`，绝不会伪造 `std=0`）、每个种子的具体得分、实际标签翻转率，以及训练后模型在训练集上对干净标签 `y` 和含噪标签 `yn` 的拟合程度（用来直观看模型有没有死背脏标签）。
- 额外打印 **C 减去 B 的同种子配对差值**（`mean(C−B) ± std(C−B)` 以及 C 赢了几场）。
- 文件：`summary.json`、`summary.csv`、`summary_figure.png`（柱状图 + 误差线 + 每个种子的黑点）。

把跑出来的 `summary.json` 发回给我，我帮你按诚实口径解读和画对比图（**只评 `lcr=0.3` 就主要谈 `lcr=0.3` 的结论，不外推没测过的档位**）。

## 4. 怎么判断结果支持不支持我们的故事（预先写死判读标准）

- **若 `C_zenn` 在 `lcr=0.3` 下 `mean` 明显高于 `B_ce2`（差距大于配对标准差，且大多数配对种子都赢）**：
  可以说：“在我们统一的 ResNet-18 骨干、相同含噪训练标签、无标签泄漏的测试协议下，ZENN 的能量-熵交叉熵目标在标签噪声为 `lcr=0.3` 时稳定优于普通交叉熵。”
- **若 `C_zenn` 和 `B_ce2` 差距落在波动里，或 C 更低**：
  就直说“在该规模与训练日程下，ZENN 交叉熵目标相对普通交叉熵未表现出稳定优势”——不要回头换指标或挑 seed 去硬凑。
- **跟已有的监督 MCR²（88.79%）怎么摆**：
  之前跑的上游监督 MCR² 是**纯编码率目标 + 最近子空间分类器**（500 epoch 特殊日程），跟这里的交叉熵分类网络**训练方式和判类方式都不同**。所以如果要放同一张图里展示，只能放在**“历史参考（协议不同，仅供量级参照）”**位置，不能跟 A/B/C 混在一起算差值显著性。
