# 第三方组件许可与致谢说明（Third-Party Notices）

本离线分支打包或引导用户下载了以下第三方资源，遵循各自原始许可，未修改上游源码文件本身。

## 1. 上游官方 MCR² 代码（`offline_assets/` 内的 bundle 与源码 tar）

- 来源：`https://github.com/Ma-Lab-Berkeley/MCR2`（论文：Yu, Chan, ... Ma, *Learning Diverse and Discriminative Representations via the Principle of Maximal Coding Rate Reduction*, NeurIPS 2020）。
- 固定版本：`78d3c45ed8e985c516d3c20c14cdd7f95e8a1126`。
- 许可说明：该上游仓库**未附带 LICENSE 文件**（保留原作者版权）。本包仅将其作为未改动的快照提供给本课程/研究实验离线复现使用；请勿擅自修改后再以原作者名义分发。

## 2. CIFAR-10 / CIFAR-100 数据集

- 原始作者与发布方：Alex Krizhevsky, Vinod Nair, and Geoffrey Hinton（University of Toronto）。
  - 官方下载页与引用说明：`https://www.cs.toronto.edu/~kriz/cifar.html`
  - Zenodo 归档记录（标注 CC BY 4.0）：`https://zenodo.org/records/10089977`（CIFAR-10/100 常用引用格式：Krizhevsky, A., Nair, V., & Hinton, G. *CIFAR-10 and CIFAR-100 datasets*）。
- `offline_data/cifar10/` 中的 7 个 Python 版数据文件均为官方原始字节，未重新打包或修改，全部通过 torchvision 官方 MD5 校验。
- CIFAR-100 请用户按说明从官方或大学公开镜像下载原始 `cifar-100-python.tar.gz`（脚本内严格按官方 MD5 校验）。
- 部分镜像站记录页标注为 CC BY 4.0；使用时请在作业/论文中致谢 Alex Krizhevsky, Vinod Nair, Geoffrey Hinton。

## 3. torchvision 官方预训练 ResNet-18 权重（`resnet18-f37072fd.pth`）

- 来源：`torchvision.models.ResNet18_Weights.IMAGENET1K_V1`（官方地址 `https://download.pytorch.org/models/resnet18-f37072fd.pth`）。
- 模型权重与代码遵循 **BSD 3-Clause License**（全文见同目录 `torchvision_LICENSE.txt`，取自 `pytorch/vision` 仓库 LICENSE）。

## 4. `offline_wheels_pure/` 中的纯 Python 离线引导 wheel

仅包含 PyPI 官方原始 `.whl` 文件（未重新打包）：
- `pip` 24.3.1 — MIT License
- `progressbar2` 4.7.1 — BSD License
- `python_utils` 5.0.0 — BSD License
- `tqdm` 4.70.2 — MIT / MPL-2.0 License
