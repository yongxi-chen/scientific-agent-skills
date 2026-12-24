#!/usr/bin/env python3
"""Paired re-verification of OUR soft-routing + coding-rate model, with/without ZENN-style temperature alignment.

What OUR model is here (and what is borrowed from ZENN)
-------------------------------------------------------
Our model skeleton (from skills/zentropy-mcr2 end-to-end Mode 2 on a FLAT tree of K leaves):
  - Shared encoder: CIFAR ResNet-18 trunk -> linear projection to fd=128 dims -> L2-normalized z (unit sphere).
  - Soft leaf router: linear head h_router(z) -> logits u (B, C) -> soft leaf membership pi_leaf = softmax(u).
    On a flat K-leaf star tree, marginal leaf membership pi_l IS pi_leaf[:, l] (pi_root = 1).
  - Our coding-rate term on soft memberships (label_cost='none', NO mutual-information penalty Lambda):
      t_l = sum_i pi_leaf[i, l],  P_l = t_l / B,  S_l = (sum_i pi_leaf[i,l] z_i z_i^T) / max(t_l, t_min)
      R_l = 0.5 * logdet(I_fd + (fd/eps_skill^2) * S_l)
      Rc = sum_l P_l * R_l,   R_root = 0.5 * logdet(I_fd + (fd/eps_skill^2) * (z^T z / B))
      loss_code = Rc - gam2 * R_root        (minimize Rc - gam2*R_root = maximize gam2*R_root - Rc)
    eps_skill is the resolution RADIUS (skill convention), so eps_skill = sqrt(0.5) corresponds to
    upstream supervised MCR2's `--eps 0.5` (where upstream eps means eps^2!). Default eps_skill^2 = 0.5.

Why default code_weight=0.1, label_weight=1.0 (chosen BEFORE running real CIFAR, from loss/gradient scale only):
  At fd=128, eps_skill^2=0.5, R_root itself is ~60 nats (random init) and (Rc - R_root) spans roughly -1 to -25 nats,
  whereas plain label CE spans ~2.3 (ln 10) down to ~0.1. Measured per-sample gradient RMS:
    - code_weight=1.0: coding term's gradient on router logits u is ~2-14x CE's gradient -> label alignment drowned.
    - code_weight=0.1, label_weight=1.0: coding gradient on u is ~0.5x CE's and on z ~0.8x CE's -> comparable order,
      both terms actively shape training. Group 2 = Group 1's 1.0*CE PLUS our 0.1*(Rc - gam2*R_root);
      Groups 2 and 3 use the IDENTICAL 0.1*(Rc - gam2*R_root) term (and label_loss initial scale ~ln C in both).

Three arms (EXACT same encoder `trunk` + `proj` + `head` layers and parameter count in all three!)
--------------------------------------------------------------------------------------------
1. CE_base (baseline: same shared encoder + linear head + pure CE):
   loss = 1.0 * CE(head(z), y_train_used)   [NOT a pure unsupervised run; labels align class indices].
   Test prediction = argmax(softmax(head(z))).
2. Ours_base (our model: soft leaf routing + soft coding-rate objective, label_cost='none', NO mutual-info penalty):
   loss = 0.1 * (Rc - gam2*R_root) + 1.0 * CE(head(z), y_train_used).
   Test prediction = argmax(pi_leaf) = argmax(softmax(head(z))).
3. Ours_zennT (our model + ZENN temperature adjustment; same coding-rate term & weight as Ours_base,
   ONLY label-alignment CE replaced by ZENN multi-temperature qT weighted CE):
   - Fixed T=1.0 plus K=4 learnable temperatures in [T_min=0.1, T_max=10] (official LearnableTSet sigmoid mapping).
   - Temperature-softmaxed leaf probabilities: p_{i,m,l} = softmax(head(z)_{i,l} / T_m).
   - Cross-entropy against training labels yn: ce[i,m] = -log p_{i,m, yn[i]}.
   - Temperature weights: qT = softmax(-lambda_sharp * ce, dim=1) with lambda_sharp=5.0, NOT detached
     (exact official M-step lines: `qT = torch.softmax(-lambda_sharp * ce_bm, dim=1)`, `loss = (qT*ce_bm).sum()/N`).
     (Note: official `_normalize_T` ONLY broadcasts shape [M]->[1,M,1], it does NOT rescale T values.)
   - Label loss L_label_zenn = mean_i sum_m qT[i,m]*ce[i,m]. Total loss = 0.1*(Rc - gam2*R_root) + 1.0*L_label_zenn.
   - Test prediction (fixed in advance, ZERO labels used at test):
     p_test = mean over m of softmax(head(z)/T_m) -> argmax(p_test).

Important honest notes on labels and metrics
-------------------------------------------
* Training labels used by ALL three arms are `y_train_used`:
    - when lcr = 0: yn == clean training labels y (default_corrupt changes 0 labels);
    - when lcr > 0: yn = upstream default_corrupt(y, lcr, lcs=10) -> ONLY train labels corrupted, redrawn uniformly
      from 0..C-1 WITH replacement, so expected flipped fraction at lcr=0.3 on CIFAR-10 is 30%*(1-1/10)=27.0%
      (exact realized fraction for seed lcs is recorded per run in data_info.actual_train_label_change_fraction).
  Clean training labels y are snapshotted and NEVER modified in place.
* Because all three arms read training labels to align leaf indices to class indices, the main test metric
  `test_label_acc` = fraction of clean test samples where argmax(test leaf/class probabilities) == clean y_test.
  This is supervised/noisy-supervised classification accuracy (NOT unsupervised clustering ACC).
* We ALSO compute two permutation-invariant metrics (pure numpy, no scipy/sklearn needed) comparing the hard
  leaf assignment `argmax` of base pi_leaf = softmax(head(z)) with clean y_test:
  `leaf_assignment_NMI` and `leaf_assignment_ARI` (do not care which leaf number maps to which class label).
  Both are computed ONCE after training on the final checkpoint and never used for training or model choice.
* Fixed epochs + cosine LR schedule + FINAL epoch weights. Test evaluated ONCE. No test-based selection.

Dependencies: Python stdlib + numpy + torch + torchvision (+ optional matplotlib for summary PNG only).
Offline-first: torchvision datasets default download=False unless you pass --download.

Quick start (A100 server, CIFAR-10 flat tree K=10):
  # Full grid: 3 arms x lcr {0.0, 0.3} x seeds {0,1,2} = 18 single-encoder runs.
  # Rough estimate on 1x A100 (fp32 ResNet-18, batch 256, 100 ep): ~8-15 min/run -> ~2.5-4.5 h total
  # (exact epoch_seconds is logged to history.csv after epoch 1 so you see real speed immediately).
  python3 zenn_reverify.py grid --data-root /path/to/cifar --out-root ./zenn_runs --epochs 100 --batch-size 256 --device cuda

  # Or just lcr=0.3 first (9 runs), then add lcr=0.0 later into the same --out-root:
  python3 zenn_reverify.py grid --data-root /path/to/cifar --out-root ./zenn_runs --lcr 0.3 --seeds 0,1,2 --epochs 100 --batch-size 256

  # Summarize anytime:
  python3 zenn_reverify.py summarize --out-root ./zenn_runs

Synthetic smoke tests (`--synthetic`) write under out_root/synthetic_smoke/ and are never mixed with real runs.
"""

import argparse
import csv
import json
import math
import os
import pathlib
import random
import shutil
import sys
import time

import numpy as np


ARM_NAMES_ORDERED = ["CE_base", "Ours_base", "Ours_zennT"]
ARM_DESCRIPTIONS = {
    "CE_base": "Group 1 (baseline): same shared encoder -> linear head -> plain cross-entropy on training labels (y if lcr=0 else yn).",
    "Ours_base": "Group 2 (our model): same shared encoder + soft leaf probabilities pi_leaf, loss = coding-rate term (Rc - gam2*R_root, no mutual-info penalty) + standard CE on training labels.",
    "Ours_zennT": "Group 3 (our model + ZENN temperature adjustment): identical encoder/router/coding-rate term to Ours_base; ONLY standard label CE replaced by ZENN multi-temperature qT=softmax(-5*ce) weighted CE on training labels.",
}


# --------------------------------------------------------------------------------------
# Shared backbone & models
# --------------------------------------------------------------------------------------
def import_torch():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    return torch, nn, F


def make_shared_classes():
    torch, nn, F = import_torch()

    class BasicBlock(nn.Module):
        expansion = 1

        def __init__(self, in_planes, planes, stride=1):
            super().__init__()
            self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(planes)
            self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(planes)
            self.downsample = None
            if stride != 1 or in_planes != planes:
                self.downsample = nn.Sequential(
                    nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride, bias=False),
                    nn.BatchNorm2d(planes),
                )

        def forward(self, x):
            out = F.relu(self.bn1(self.conv1(x)), inplace=True)
            out = self.bn2(self.conv2(out))
            if self.downsample is not None:
                x = self.downsample(x)
            return F.relu(out + x, inplace=True)

    class CifarResNetTrunk(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_planes = 64
            self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(64)
            self.layer1 = self._make_layer(64, 2, 1)
            self.layer2 = self._make_layer(128, 2, 2)
            self.layer3 = self._make_layer(256, 2, 2)
            self.layer4 = self._make_layer(512, 2, 2)
            for m in self.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                elif isinstance(m, nn.BatchNorm2d):
                    nn.init.constant_(m.weight, 1)
                    nn.init.constant_(m.bias, 0)

        def _make_layer(self, planes, n_blocks, stride):
            strides = [stride] + [1] * (n_blocks - 1)
            blocks = []
            for s in strides:
                blocks.append(BasicBlock(self.in_planes, planes, s))
                self.in_planes = planes * BasicBlock.expansion
            return nn.Sequential(*blocks)

        def forward(self, x):
            out = F.relu(self.bn1(self.conv1(x)), inplace=True)
            out = self.layer4(self.layer3(self.layer2(self.layer1(out))))
            return F.adaptive_avg_pool2d(out, 1).flatten(1)  # (B, 512)

    class LearnableTSet(nn.Module):
        # Exact official ZENN LearnableTSet formula (fixed T=1.0 prepended).
        def __init__(self, K=4, T_min=0.1, T_max=10.0):
            super().__init__()
            self.K = int(K)
            self.T_min = float(T_min)
            self.T_max = float(T_max)
            self.raw_lambdas = nn.Parameter(torch.randn(self.K))

        def forward(self):
            lambdas = torch.sigmoid(self.raw_lambdas)
            Ts = self.T_min + (self.T_max - self.T_min) * lambdas
            return torch.cat([torch.ones(1, device=Ts.device, dtype=Ts.dtype), Ts], dim=0)

    class SharedTreeModel(nn.Module):
        """Identical trunk, proj, head layers across ALL THREE arms (so same-seed init weights match bit-for-bit)."""

        def __init__(self, num_classes=10, fd=128, zenn_k=4, zenn_t_min=0.1, zenn_t_max=10.0):
            super().__init__()
            self.num_classes = int(num_classes)
            self.fd = int(fd)
            self.trunk = CifarResNetTrunk()
            self.proj = nn.Linear(512, self.fd)
            self.head = nn.Linear(self.fd, self.num_classes)  # classifier in CE_base; leaf router in Ours_*
            # tset created AFTER head so head/trunk/proj weights are bit-identical across arms for same seed!
            self.tset = LearnableTSet(K=zenn_k, T_min=zenn_t_min, T_max=zenn_t_max)

        def encode_z(self, x):
            h = self.trunk(x)
            z_raw = self.proj(h)
            return F.normalize(z_raw, p=2, dim=1)  # unit-norm features, MCR2 convention

        def forward_logits(self, x):
            z = self.encode_z(x)
            return self.head(z), z  # u: (B, C), z: (B, fd)

        def label_loss(self, arm, u, pi_leaf, yn, z, cfg):
            C = self.num_classes
            lambda_sharp = cfg["lambda_sharp"]
            if arm == "CE_base":
                # Group 1: pure standard CE on head logits (trained on y when lcr=0, yn when lcr>0).
                loss_label = F.cross_entropy(u, yn)
                return loss_label, {}

            # Groups 2 & 3 both have the exact same coding-rate loss on soft pi_leaf.
            loss_code, code_stats = soft_mcr2_loss(z, pi_leaf, cfg["eps_skill"], cfg["gam2"], cfg["t_min"])
            if arm == "Ours_base":
                loss_label = F.cross_entropy(u, yn)
            elif arm == "Ours_zennT":
                Ts = self.tset()  # (M,)
                # Scale leaf routing logits u by temperature T_m: softmax(u / T_m).
                log_p_tm = F.log_softmax(u.unsqueeze(1) / Ts.view(1, -1, 1), dim=2)  # (B, M, C)
                y_onehot = F.one_hot(yn, num_classes=C).float()
                ce_bm = -(y_onehot.unsqueeze(1) * log_p_tm).sum(dim=2)               # (B, M)
                # ZENN official temperature weighting (NOT detached).
                qT = torch.softmax(-lambda_sharp * ce_bm, dim=1)
                loss_label = (qT * ce_bm).sum() / u.size(0)
                info = dict(code_stats)
                info["qT_mean"] = [float(v) for v in qT.detach().mean(dim=0).cpu().tolist()]
                loss = cfg["code_weight"] * loss_code + cfg["label_weight"] * loss_label
                return loss, info
            else:
                raise ValueError(f"Unknown arm {arm}")

            loss = cfg["code_weight"] * loss_code + cfg["label_weight"] * loss_label
            code_stats["loss_label_plain_ce"] = float(loss_label.detach().item())
            return loss, code_stats

        def forward_train_loss(self, arm, x, yn, cfg):
            u, z = self.forward_logits(x)
            pi_leaf = F.softmax(u, dim=1)
            return self.label_loss(arm, u, pi_leaf, yn, z, cfg)

        def test_probs_fixed(self, arm, x, cfg):
            """Fixed in advance. Uses ZERO labels."""
            u, _ = self.forward_logits(x)
            if arm in ("CE_base", "Ours_base"):
                return F.softmax(u, dim=1)
            # Group 3 fixed label-free rule: uniform average of temperature-softmaxed leaf probabilities.
            Ts = self.tset()  # (M,)
            p_tm = F.softmax(u.unsqueeze(1) / Ts.view(1, -1, 1), dim=2)  # (B, M, C)
            return p_tm.mean(dim=1)

        def test_probs_T1(self, arm, x):
            """Extra reference only: base T=1 leaf probabilities softmax(head(z))."""
            u, _ = self.forward_logits(x)
            return F.softmax(u, dim=1)

    return torch, nn, F, SharedTreeModel


def soft_mcr2_loss(z, pi_leaf, eps_skill, gam2, t_min):
    """Vectorized flat-tree soft coding rate on L2-normalized z (rows = samples, ||z||=1).
    Matches bridge.md: R_l = 0.5 logdet(I_fd + (fd/eps_skill^2) S_l), S_l = (sum_i pi_il z_i z_i^T) / t_l,
    R_root = 0.5 logdet(I_fd + (fd/(B*eps_skill^2)) z^T z), Rc = sum_l (t_l/B) R_l, loss_code = Rc - gam2*R_root.
    """
    torch, _, _ = import_torch()
    B, fd = z.shape
    K = pi_leaf.shape[1]
    t = pi_leaf.sum(dim=0)                       # (K,)
    t_safe = torch.clamp(t, min=float(t_min))     # avoid div-by-zero; P_l weight already = t/B
    # Weighted sum of outer products per leaf: (K, fd, fd)
    mats = torch.einsum("bk,bi,bj->kij", pi_leaf, z, z)
    S_l = mats / t_safe.view(K, 1, 1)
    alpha = float(fd) / float(eps_skill) ** 2
    eye = torch.eye(fd, device=z.device, dtype=z.dtype)
    _, logd_l = torch.linalg.slogdet(eye.unsqueeze(0) + alpha * S_l)
    R_l = 0.5 * logd_l
    P_l = t / float(B)
    Rc = torch.sum(P_l * R_l)

    S_root = (z.t() @ z) / float(B)
    _, logd_root = torch.linalg.slogdet(eye + alpha * S_root)
    R_root = 0.5 * logd_root
    loss_code = Rc - float(gam2) * R_root
    stats = {
        "R_root": float(R_root.detach().item()),
        "Rc": float(Rc.detach().item()),
        "DeltaR_R_minus_Rc": float((R_root - Rc).detach().item()),
    }
    return loss_code, stats


# --------------------------------------------------------------------------------------
# Data & upstream-identical label corruption
# --------------------------------------------------------------------------------------
CIFAR10_MEAN, CIFAR10_STD = (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)
CIFAR100_MEAN, CIFAR100_STD = (0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)


def corrupt_labels_upstream_default(y_clean: np.ndarray, n_data: int, lcr: float, lcs: int, num_classes: int):
    """Exact upstream default_corrupt with a LOCAL RandomState(lcs) so global RNG is untouched."""
    if lcr == 0.0:
        return np.array(y_clean, dtype=np.int64, copy=True)
    rs = np.random.RandomState(lcs)
    labels = np.array(y_clean, dtype=np.int64, copy=True)
    n_rand = int(n_data * lcr)
    randomize_indices = rs.choice(range(len(labels)), size=n_rand, replace=False)
    labels[randomize_indices] = rs.choice(np.arange(num_classes), size=n_rand, replace=True)
    return labels


def build_datasets(args, num_classes):
    torch, _, _ = import_torch()
    from torchvision import transforms

    if args.synthetic:
        n_tr = int(args.smoke_n_train)
        n_te = int(args.smoke_n_test)
        gen = np.random.RandomState(20260101)
        protos = gen.randint(20, 235, size=(num_classes, 32, 32, 3)).astype(np.float32)
        y_tr = np.arange(n_tr) % num_classes
        gen.shuffle(y_tr)
        y_te = np.arange(n_te) % num_classes
        gen.shuffle(y_te)
        mean_proto = protos.mean(axis=0)
        x_tr = np.empty((n_tr, 32, 32, 3), dtype=np.uint8)
        x_te = np.empty((n_te, 32, 32, 3), dtype=np.uint8)
        for i in range(n_tr):
            noise = gen.normal(0, 25, size=(32, 32, 3)).astype(np.float32)
            x_tr[i] = np.clip(0.8 * protos[y_tr[i]] + 0.2 * mean_proto + noise, 0, 255).astype(np.uint8)
        for i in range(n_te):
            noise = gen.normal(0, 25, size=(32, 32, 3)).astype(np.float32)
            x_te[i] = np.clip(0.8 * protos[y_te[i]] + 0.2 * mean_proto + noise, 0, 255).astype(np.uint8)
        meta = {
            "data_source": "SYNTHETIC_CLASS_PROTOTYPE_IMAGES (code smoke only, NEVER cite as CIFAR)",
            "n_train": n_tr,
            "n_test": n_te,
        }
    else:
        from torchvision.datasets import CIFAR10, CIFAR100
        DS = CIFAR10 if args.dataset == "cifar10" else CIFAR100
        data_root = os.path.expanduser(args.data_root)
        try:
            tr_base = DS(root=data_root, train=True, download=bool(args.download), transform=None)
            te_base = DS(root=data_root, train=False, download=bool(args.download), transform=None)
        except Exception as e:
            raise RuntimeError(
                f"Cannot load {args.dataset} from --data-root {data_root!r}. "
                f"Point --data-root to the folder that contains cifar-10-batches-py (or cifar-100-python), "
                f"or add --download if the server has internet. Original error: {e}"
            )
        x_tr = np.asarray(tr_base.data, dtype=np.uint8).copy()
        x_te = np.asarray(te_base.data, dtype=np.uint8).copy()
        y_tr = np.array(tr_base.targets, dtype=np.int64, copy=True)
        y_te = np.array(te_base.targets, dtype=np.int64, copy=True)
        meta = {
            "data_source": f"torchvision.datasets.{DS.__name__}",
            "data_root": data_root,
            "n_train": len(x_tr),
            "n_test": len(x_te),
        }

    # Snapshot clean train labels: kept untouched throughout the entire run.
    y_tr_clean_snapshot = y_tr.copy()
    y_tr_used = corrupt_labels_upstream_default(y_tr_clean_snapshot, len(x_tr), float(args.lcr), int(args.lcs), num_classes)
    assert np.all(y_tr == y_tr_clean_snapshot), "Clean training labels were modified!"

    mean, std = (CIFAR10_MEAN, CIFAR10_STD) if num_classes == 10 else (CIFAR100_MEAN, CIFAR100_STD)
    # Augmentations use tensors -> PIL (ToPILImage handles HxWx3 uint8 cleanly).
    tf_train = transforms.Compose([
        transforms.ToPILImage(),
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    tf_eval = transforms.Compose([
        transforms.ToPILImage(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    class ArrDS(torch.utils.data.Dataset):
        def __init__(self, imgs, lbls, tfm):
            self.imgs, self.lbls, self.tfm = imgs, lbls, tfm

        def __len__(self):
            return len(self.imgs)

        def __getitem__(self, i):
            return self.tfm(self.imgs[i]), int(self.lbls[i])

    ds_tr = ArrDS(x_tr, y_tr_used, tf_train)
    ds_tr_clean_diag = ArrDS(x_tr, y_tr_clean_snapshot, tf_eval)
    ds_test = ArrDS(x_te, y_te, tf_eval)
    changed = int(np.sum(y_tr_used != y_tr_clean_snapshot).item())
    info = {
        **meta,
        "num_classes": int(num_classes),
        "lcr_param": float(args.lcr),
        "lcs": int(args.lcs),
        "corrupt_function": "upstream default_corrupt (local RandomState(lcs), choice indices without replacement, redraw labels uniformly WITH replacement)",
        "actual_train_label_change_fraction": float(changed) / float(len(x_tr)),
        "n_train_labels_changed": changed,
        "clean_train_labels_modified_in_place": False,
        "test_labels_modified": False,
    }
    return ds_tr, ds_tr_clean_diag, ds_test, info, y_tr_clean_snapshot, y_tr_used


# --------------------------------------------------------------------------------------
# Clustering-consistency scores on hard leaf assignments (pure numpy, NO scipy/sklearn)
# --------------------------------------------------------------------------------------
def leaf_assignment_nmi_ari(leaf_pred: np.ndarray, y_true: np.ndarray):
    """Permutation-invariant NMI (arithmetic entropy normalization) and ARI vs clean y_test."""
    leaf_pred = np.asarray(leaf_pred, dtype=np.int64)
    y_true = np.asarray(y_true, dtype=np.int64)
    K = int(leaf_pred.max()) + 1
    C_true = int(y_true.max()) + 1
    cont = np.zeros((K, C_true), dtype=np.float64)
    np.add.at(cont, (leaf_pred, y_true), 1.0)
    N = cont.sum()
    if N <= 0:
        return 0.0, 0.0

    # NMI (arithmetic mean normalization H_avg = 0.5*(H(L)+H(Y)))
    P = cont / N
    P_rows = P.sum(axis=1, keepdims=True)
    P_cols = P.sum(axis=0, keepdims=True)
    mask = P > 0
    mi = float(np.sum(P[mask] * np.log(P[mask] / (P_rows @ P_cols)[mask])))
    h_l = -float(np.sum(P_rows * np.log(np.clip(P_rows, 1e-300, None))))
    h_y = -float(np.sum(P_cols * np.log(np.clip(P_cols, 1e-300, None))))
    denom = 0.5 * (h_l + h_y)
    nmi = mi / denom if denom > 1e-15 else 0.0

    # ARI via contingency combinatorics
    nij_c2 = (cont * (cont - 1.0) / 2.0).sum()
    a_c2 = ((cont.sum(axis=1)) * (cont.sum(axis=1) - 1.0) / 2.0).sum()
    b_c2 = ((cont.sum(axis=0)) * (cont.sum(axis=0) - 1.0) / 2.0).sum()
    n_c2 = N * (N - 1.0) / 2.0
    expected = (a_c2 * b_c2) / n_c2 if n_c2 > 0 else 0.0
    max_idx = 0.5 * (a_c2 + b_c2)
    denom_ari = max_idx - expected
    ari = float((nij_c2 - expected) / denom_ari) if abs(denom_ari) > 1e-12 else 0.0
    return float(nmi), float(ari)


# --------------------------------------------------------------------------------------
# Train one cell
# --------------------------------------------------------------------------------------
def set_global_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch, _, _ = import_torch()
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def num_classes_for(args):
    if args.synthetic:
        return int(args.synthetic_classes)
    return 10 if args.dataset == "cifar10" else 100


def expected_tag(args):
    C = num_classes_for(args)
    return {
        "dataset": "synthetic" if args.synthetic else args.dataset,
        "num_classes": C,
        "flat_K_leaves": C,
        "arm": args.arm,
        "lcr": float(args.lcr),
        "lcs": int(args.lcs),
        "seed": int(args.seed),
        "fd": int(args.fd),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "lr": float(args.lr),
        "momentum": float(args.momentum),
        "wd": float(args.wd),
        "eps_skill": float(args.eps_skill),
        "eps_skill_squared_upstream_equiv": float(args.eps_skill) ** 2,
        "gam2": float(args.gam2),
        "code_weight": float(args.code_weight),
        "label_weight": float(args.label_weight),
        "zenn_k": int(args.zenn_k) if args.arm == "Ours_zennT" else None,
        "zenn_t_min": float(args.zenn_t_min) if args.arm == "Ours_zennT" else None,
        "zenn_t_max": float(args.zenn_t_max) if args.arm == "Ours_zennT" else None,
        "lambda_sharp": float(args.lambda_sharp) if args.arm == "Ours_zennT" else None,
        "label_cost": "none (no mutual-info penalty)" if args.arm != "CE_base" else "N/A (plain CE model)",
        "synthetic": bool(args.synthetic),
    }


def run_dir_for(args):
    base = pathlib.Path(args.out_root)
    name = f"{args.dataset}_arm{args.arm}_lcr{args.lcr:g}_lcs{int(args.lcs)}_s{int(args.seed)}"
    if args.synthetic:
        return base / "synthetic_smoke" / name
    return base / name


def eval_test_metrics_once(model, loader_test, arm, cfg, device):
    torch, _, _ = import_torch()
    model.eval()
    preds_main, preds_t1, y_all = [], [], []
    with torch.no_grad():
        for xb, yb in loader_test:
            xb = xb.to(device, non_blocking=True)
            p_main = model.test_probs_fixed(arm, xb, cfg)  # label-free, fixed rule
            p_t1 = model.test_probs_T1(arm, xb)
            preds_main.append(p_main.argmax(dim=1).cpu())
            preds_t1.append(p_t1.argmax(dim=1).cpu())
            y_all.append(yb.cpu())
    pm = torch.cat(preds_main).numpy()
    pt1 = torch.cat(preds_t1).numpy()
    yt = torch.cat(y_all).numpy()
    test_label_acc = float(np.mean(pm == yt))
    acc_t1 = float(np.mean(pt1 == yt))
    # Permutation-invariant clustering consistency of base leaf argmax vs clean test labels:
    nmi_base, ari_base = leaf_assignment_nmi_ari(pt1, yt)
    return test_label_acc, acc_t1, nmi_base, ari_base


def train_one(args):
    torch, _, _ = import_torch()
    torch.backends.cudnn.benchmark = False
    tag = expected_tag(args)
    run_dir = run_dir_for(args)
    run_dir.mkdir(parents=True, exist_ok=True)
    result_path = run_dir / "result.json"

    if result_path.exists() and not args.overwrite:
        old = json.loads(result_path.read_text())
        if old.get("status") == "complete" and old.get("tag") == tag:
            print(f"[SKIP] already complete: {result_path}", flush=True)
            return
        raise RuntimeError(f"{result_path} exists with different config/status. Pass --overwrite to rerun cleanly.")

    if result_path.exists() and args.overwrite:
        shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
    # Starting a fresh training loop from epoch 1 (no complete result.json): clear partial logs from crashed runs.
    for partial_name in ("qt_history.jsonl", "history.csv"):
        partial_p = run_dir / partial_name
        if partial_p.exists():
            partial_p.unlink()

    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    # 1. Set seed, then build network layers in fixed order (trunk, proj, head, then tset).
    #    With fixed default K=4, tset is constructed inside __init__ AFTER head, so trunk/proj/head
    #    initial weights are bit-identical across CE_base / Ours_base / Ours_zennT for the same seed.
    set_global_seed(int(args.seed))
    _, _, _, SharedTreeModel = make_shared_classes()
    num_classes = num_classes_for(args)
    model = SharedTreeModel(
        num_classes=num_classes, fd=int(args.fd),
        zenn_k=(int(args.zenn_k) if args.arm == "Ours_zennT" else 4),
        zenn_t_min=float(args.zenn_t_min), zenn_t_max=float(args.zenn_t_max),
    )
    model = model.to(device)

    # 2. Load datasets & corrupt labels via local RandomState (does NOT advance torch RNG).
    ds_tr, ds_tr_clean_diag, ds_test, dinfo, _, y_tr_used_np = build_datasets(args, num_classes)
    np.save(run_dir / "train_labels_used.npy", y_tr_used_np)
    n_head_params = sum(p.numel() for p in model.head.parameters())
    n_encoder_params = sum(p.numel() for p in model.trunk.parameters()) + sum(p.numel() for p in model.proj.parameters())
    n_tset_params = sum(p.numel() for p in model.tset.parameters()) if args.arm == "Ours_zennT" else 0
    n_total_params = n_encoder_params + n_head_params + n_tset_params

    (run_dir / "params.json").write_text(json.dumps({
        "status": "running", "tag": tag, "data_info": dinfo,
        "n_encoder_parameters": n_encoder_params,
        "n_head_parameters": n_head_params,
        "n_total_parameters": n_total_params,
        "shared_encoder_note": "All 3 arms have identical trunk, proj, head modules and (at init, same seed) identical weights.",
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    loader_gen = torch.Generator().manual_seed(int(args.seed) * 10007 + 11)
    loader_tr = torch.utils.data.DataLoader(
        ds_tr, batch_size=int(args.batch_size), shuffle=True, generator=loader_gen,
        num_workers=int(args.num_workers), pin_memory=(device.type == "cuda"), drop_last=False,
    )
    loader_test = torch.utils.data.DataLoader(ds_test, batch_size=512, shuffle=False, num_workers=int(args.num_workers), generator=torch.Generator().manual_seed(777))
    loader_tr_diag = torch.utils.data.DataLoader(ds_tr_clean_diag, batch_size=512, shuffle=False, num_workers=int(args.num_workers), generator=torch.Generator().manual_seed(778))

    # Optimizer identical backbone lr/momentum/wd for all 3 arms; temperature module params get wd=0, same lr unless specified.
    tset_ids = {id(p) for p in model.tset.parameters()}
    main_params = [p for p in model.parameters() if id(p) not in tset_ids]
    t_params = [p for p in model.parameters() if id(p) in tset_ids]
    lr_t_val = float(args.lr_t) if args.lr_t is not None else float(args.lr)
    groups = [{"params": main_params, "lr": float(args.lr), "weight_decay": float(args.wd)}]
    if args.arm == "Ours_zennT" and t_params:
        groups.append({"params": t_params, "lr": lr_t_val, "weight_decay": 0.0})
    opt = torch.optim.SGD(groups, lr=float(args.lr), momentum=float(args.momentum))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(args.epochs)))

    cfg = {
        "eps_skill": float(args.eps_skill),
        "gam2": float(args.gam2),
        "code_weight": float(args.code_weight),
        "label_weight": float(args.label_weight),
        "t_min": 1e-4,
        "lambda_sharp": float(args.lambda_sharp),
    }

    print(f"[START] {args.arm} dataset={dinfo['data_source']} lcr={args.lcr:g} (actual_flip={dinfo['actual_train_label_change_fraction']:.4f}) "
          f"seed={args.seed} device={device} C={num_classes} fd={args.fd} enc_params={n_encoder_params/1e6:.2f}M", flush=True)
    t0 = time.time()
    hist = []
    for ep in range(int(args.epochs)):
        model.train()
        ep_t0 = time.time()
        loss_sum, code_loss_sum, rroot_sum, rc_sum, n_seen = 0.0, 0.0, 0.0, 0.0, 0
        qT_sum = None
        qT_batches = 0
        for xb, yn_batch in loader_tr:
            xb = xb.to(device, non_blocking=True)
            yn_batch = yn_batch.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss, info_d = model.forward_train_loss(args.arm, xb, yn_batch, cfg)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(args.grad_clip))
            opt.step()
            bs = xb.size(0)
            loss_sum += float(loss.detach().item()) * bs
            n_seen += int(bs)
            if "Rc" in info_d:
                code_loss_sum += (info_d["Rc"] - cfg["gam2"] * info_d["R_root"]) * bs
                rroot_sum += info_d["R_root"] * bs
                rc_sum += info_d["Rc"] * bs
            if "qT_mean" in info_d:
                arr = np.array(info_d["qT_mean"], dtype=np.float64)
                qT_sum = arr if qT_sum is None else (qT_sum + arr)
                qT_batches += 1
        lr_now = float(opt.param_groups[0]["lr"])
        sched.step()
        rec = {
            "epoch": ep + 1, "lr": lr_now, "train_loss_total": loss_sum / max(1, n_seen),
            "train_code_loss_Rc_minus_gam2R": (code_loss_sum / n_seen) if args.arm != "CE_base" else None,
            "train_R_root": (rroot_sum / n_seen) if args.arm != "CE_base" else None,
            "train_Rc": (rc_sum / n_seen) if args.arm != "CE_base" else None,
            "epoch_seconds": round(time.time() - ep_t0, 2),
        }
        hist.append(rec)
        with (run_dir / "history.csv").open("w", newline="") as fh:
            cols = ["epoch", "lr", "train_loss_total", "train_code_loss_Rc_minus_gam2R", "train_R_root", "train_Rc", "epoch_seconds"]
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            for r in hist:
                w.writerow(r)
        # Optional qT log jsonl for Ours_zennT
        if qT_sum is not None and qT_batches > 0:
            q_mean = (qT_sum / qT_batches).tolist()
            with (run_dir / "qt_history.jsonl").open("a") as fh:
                fh.write(json.dumps({"epoch": ep + 1, "qT_mean": q_mean}) + "\n")
            print(f"  ep {ep+1}/{args.epochs} total={rec['train_loss_total']:.3f} code(Rc-gam2R)={rec['train_code_loss_Rc_minus_gam2R']:.2f} "
                  f"R={rec['train_R_root']:.2f} Rc={rec['train_Rc']:.2f} lr={lr_now:.4f} qT={np.round(q_mean,3).tolist()} t={rec['epoch_seconds']}s", flush=True)
        else:
            extra = (f" code={rec['train_code_loss_Rc_minus_gam2R']:.2f} R={rec['train_R_root']:.2f} Rc={rec['train_Rc']:.2f}"
                     if args.arm != "CE_base" else "")
            print(f"  ep {ep+1}/{args.epochs} loss={rec['train_loss_total']:.4f}{extra} lr={lr_now:.4f} t={rec['epoch_seconds']}s", flush=True)

    # Save final checkpoint, reload, evaluate ONCE on test.
    ckpt_path = run_dir / "checkpoint_final.pt"
    torch.save({"tag": tag, "model_state_dict": model.state_dict(), "epochs_trained": int(args.epochs)}, ckpt_path)
    fresh = model.__class__(
        num_classes=num_classes, fd=int(args.fd),
        zenn_k=(int(args.zenn_k) if args.arm == "Ours_zennT" else 4),
        zenn_t_min=float(args.zenn_t_min), zenn_t_max=float(args.zenn_t_max),
    ).to(device)
    fresh.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True)["model_state_dict"])
    model = fresh

    test_label_acc, test_acc_at_T1, nmi_leaf, ari_leaf = eval_test_metrics_once(model, loader_test, args.arm, cfg, device)
    # Train-set diagnostic only (offline after training): does model predict leaves matching clean y or noisy yn?
    model.eval()
    tr_preds_all = []
    with torch.no_grad():
        for xb, _ in loader_tr_diag:
            xb = xb.to(device, non_blocking=True)
            p = model.test_probs_T1(args.arm, xb)  # base leaf probabilities aligned to label indices during training
            tr_preds_all.append(p.argmax(dim=1).cpu().numpy())
    tr_preds = np.concatenate(tr_preds_all)
    clean_y_all = np.asarray(ds_tr_clean_diag.lbls, dtype=np.int64)
    assert len(tr_preds) == len(clean_y_all) == len(y_tr_used_np)
    tr_vs_clean_acc = float(np.mean(tr_preds == clean_y_all))
    tr_vs_noisy_acc = float(np.mean(tr_preds == y_tr_used_np))

    final_Ts = None
    if args.arm == "Ours_zennT":
        with torch.no_grad():
            final_Ts = [round(float(v), 4) for v in model.tset().detach().cpu().tolist()]

    result = {
        "status": "complete",
        "synthetic": bool(args.synthetic),
        "synthetic_warning": ("SYNTHETIC SMOKE ONLY — not real CIFAR, never cite as experiment result." if args.synthetic else None),
        "tag": tag,
        "arm": args.arm,
        "arm_description": ARM_DESCRIPTIONS[args.arm],
        "dataset": tag["dataset"],
        "lcr": float(args.lcr),
        "lcs": int(args.lcs),
        "seed": int(args.seed),
        "epochs_trained": int(args.epochs),
        "n_encoder_parameters": n_encoder_params,
        "n_head_parameters": n_head_params,
        "n_total_parameters": n_total_params,
        "main_metric_name": "test_label_acc_percent (argmax of fixed label-free prediction probs vs clean y_test; trained with training labels)",
        "test_label_acc_percent": round(test_label_acc * 100.0, 4),
        "test_label_correct": int(round(test_label_acc * len(ds_test))),
        "test_total": int(len(ds_test)),
        "supplementary_at_T1_softmax_argmax_acc_percent": round(test_acc_at_T1 * 100.0, 4),
        "clustering_consistency_of_hard_leaves_vs_clean_test_labels": {
            "note": "Permutation-invariant NMI (arithmetic norm) and ARI of argmax pi_leaf vs clean y_test; offline scoring only, never used in training.",
            "nmi": round(nmi_leaf, 5),
            "ari": round(ari_leaf, 5),
        },
        "train_fit_diagnostics_after_training_only": {
            "train_argmax_pi_vs_clean_y_percent": round(tr_vs_clean_acc * 100.0, 4),
            "train_argmax_pi_vs_noisy_yn_percent": round(tr_vs_noisy_acc * 100.0, 4),
        },
        "zenn_tset_for_Ours_zennT": {
            "K_learnable": int(args.zenn_k) if args.arm == "Ours_zennT" else None,
            "T_min": float(args.zenn_t_min) if args.arm == "Ours_zennT" else None,
            "T_max": float(args.zenn_t_max) if args.arm == "Ours_zennT" else None,
            "final_temperatures_with_fixed_1_included": final_Ts,
            "lambda_sharp": float(args.lambda_sharp) if args.arm == "Ours_zennT" else None,
            "test_rule_for_Ours_zennT": "mean over m of softmax(head(z)/T_m), zero labels at test",
        },
        "data_info": dinfo,
        "wall_seconds": round(time.time() - t0, 2),
        "test_evaluated_count": 1,
    }
    tmp = run_dir / "result.json.tmp"
    tmp.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, result_path)
    print(f"[DONE] {args.arm} lcr={args.lcr:g} seed={args.seed} -> test label acc = {result['test_label_acc_percent']:.2f}% "
          f"(NMI={result['clustering_consistency_of_hard_leaves_vs_clean_test_labels']['nmi']:.3f}), saved {result_path}", flush=True)


# --------------------------------------------------------------------------------------
# Grid (subprocess per cell, resume-safe)
# --------------------------------------------------------------------------------------
def run_grid(args):
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    lcrs = [float(x.strip()) for x in args.lcr.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    for a in arms:
        if a not in ARM_NAMES_ORDERED:
            raise ValueError(f"Unknown arm in --arms: {a}. Choices: {ARM_NAMES_ORDERED}")

    jobs = [(arm, lcr, seed) for lcr in lcrs for seed in seeds for arm in arms]
    print(f"[GRID] Planned cells = {len(jobs)} ({len(arms)} arms x {len(lcrs)} lcr x {len(seeds)} seeds)", flush=True)
    t_start = time.time()
    import subprocess

    for idx, (arm, lcr, seed) in enumerate(jobs, 1):
        probe = argparse.Namespace(**vars(args))
        probe.arm, probe.lcr, probe.seed = arm, lcr, seed
        rf = run_dir_for(probe) / "result.json"
        if rf.exists() and not args.overwrite:
            try:
                old = json.loads(rf.read_text())
                if old.get("status") == "complete" and old.get("tag") == expected_tag(probe):
                    print(f"[{idx}/{len(jobs)}] SKIP arm={arm} lcr={lcr:g} seed={seed}", flush=True)
                    continue
            except Exception:
                pass

        cmd = [
            sys.executable, str(pathlib.Path(__file__).resolve()), "train",
            "--arm", arm, "--lcr", repr(lcr), "--seed", str(seed), "--lcs", str(args.lcs),
            "--dataset", args.dataset, "--data-root", args.data_root, "--out-root", args.out_root,
            "--epochs", str(args.epochs), "--batch-size", str(args.batch_size), "--fd", str(args.fd),
            "--lr", repr(args.lr), "--momentum", repr(args.momentum), "--wd", repr(args.wd),
            "--grad-clip", repr(args.grad_clip), "--num-workers", str(args.num_workers), "--device", args.device,
            "--eps-skill", repr(args.eps_skill), "--gam2", repr(args.gam2),
            "--code-weight", repr(args.code_weight), "--label-weight", repr(args.label_weight),
            "--zenn-k", str(args.zenn_k), "--zenn-t-min", repr(args.zenn_t_min), "--zenn-t-max", repr(args.zenn_t_max),
            "--lambda-sharp", repr(args.lambda_sharp),
        ]
        if args.lr_t is not None:
            cmd += ["--lr-t", repr(args.lr_t)]
        if args.download:
            cmd += ["--download"]
        if args.synthetic:
            cmd += ["--synthetic", "--synthetic-classes", str(args.synthetic_classes),
                    "--smoke-n-train", str(args.smoke_n_train), "--smoke-n-test", str(args.smoke_n_test)]
        if args.overwrite:
            cmd += ["--overwrite"]

        print(f"\n[{idx}/{len(jobs)}] arm={arm} lcr={lcr:g} seed={seed} (elapsed {time.time()-t_start:.0f}s)", flush=True)
        p = subprocess.run(cmd)
        if p.returncode != 0:
            print(f"[GRID STOP] cell ({arm}, {lcr}, {seed}) exited with code {p.returncode}. "
                  f"Fix the issue and rerun the same command; completed cells are skipped.", flush=True)
            sys.exit(p.returncode)

    print(f"\n[GRID DONE] elapsed {time.time()-t_start:.0f}s. Summarizing...", flush=True)
    sum_args = argparse.Namespace(out_root=args.out_root, include_synthetic=bool(args.synthetic), only_synthetic=bool(args.synthetic))
    run_summarize(sum_args)


# --------------------------------------------------------------------------------------
# Summarize
# --------------------------------------------------------------------------------------
def run_summarize(args):
    base = pathlib.Path(args.out_root)
    inc_syn = bool(getattr(args, "include_synthetic", False))
    only_syn = bool(getattr(args, "only_synthetic", False))

    found_real, found_syn = [], []
    if base.exists():
        for sub in sorted(base.iterdir()):
            if not sub.is_dir():
                continue
            rp = sub / "result.json"
            if sub.name == "synthetic_smoke":
                for sub2 in sorted(sub.iterdir()):
                    if sub2.is_dir() and (sub2 / "result.json").exists():
                        found_syn.append(sub2 / "result.json")
            elif rp.exists():
                found_real.append(rp)

    if only_syn:
        chosen = found_syn
    elif inc_syn:
        chosen = found_real + found_syn
    else:
        chosen = found_real if found_real else found_syn

    cells = {}
    any_syn = False
    for p in chosen:
        r = json.loads(p.read_text())
        if r.get("status") != "complete":
            continue
        any_syn = any_syn or bool(r.get("synthetic"))
        cells.setdefault((float(r["lcr"]), r["arm"]), []).append(r)

    if not cells:
        print(f"No complete result.json found under {base}.")
        return

    lcrs_sorted = sorted({k[0] for k in cells.keys()})
    arms_sorted = [a for a in ARM_NAMES_ORDERED if any(k[1] == a for k in cells.keys())]

    print("\n================ SUMMARY: Clean test accuracy (%) ================")
    print("Main metric: argmax of fixed label-free test probabilities vs clean y_test (leaf IDs aligned by training on train labels).")
    print("Clustering NMI/ARI: permutation-invariant consistency of base hard leaves vs clean y_test.")
    hdr = f"{'lcr':>5} | {'arm':>10} | {'n':>3} | {'label_acc mean±std':>20} | {'individual seeds':>34} | {'NMI mean':>8} | {'NMI sd':>7}"
    print(hdr)
    print("-" * len(hdr))

    summary = {
        "synthetic": bool(any_syn),
        "warning": ("SYNTHETIC SMOKE SUMMARY — NOT real CIFAR results!" if any_syn else None),
        "std_convention": "sample std ddof=1 for n>=2; None for n=1 (never fake 0 variance)",
        "groups": [],
        "paired_differences": [],
    }
    table_rows = []

    for lcr in lcrs_sorted:
        for arm in arms_sorted:
            runs = sorted(cells.get((lcr, arm), []), key=lambda r: r["seed"])
            n = len(runs)
            accs = [r["test_label_acc_percent"] for r in runs]
            nmis = [r["clustering_consistency_of_hard_leaves_vs_clean_test_labels"]["nmi"] for r in runs]
            m = float(np.mean(accs)) if n else None
            sd = float(np.std(accs, ddof=1)) if n >= 2 else None
            nm, nsd = (float(np.mean(nmis)), float(np.std(nmis, ddof=1)) if n >= 2 else None) if n else (None, None)
            mstr = f"{m:.2f}±{sd:.2f}" if sd is not None else (f"{m:.2f} (n=1)" if m is not None else "-")
            nms = f"{nm:.3f}" if nm is not None else "-"
            nsds = f"{nsd:.3f}" if nsd is not None else "-"
            ind = ", ".join(f"s{r['seed']}:{r['test_label_acc_percent']:.2f}" for r in runs)
            print(f"{lcr:5.2f} | {arm:>10} | {n:3d} | {mstr:>20} | {ind:>34} | {nms:>8} | {nsds:>7}")
            rec = {
                "lcr": lcr, "arm": arm, "n_seeds": n, "seeds": [r["seed"] for r in runs],
                "test_label_acc_mean": m, "test_label_acc_std": sd,
                "individual_test_label_acc": {f"s{r['seed']}": r["test_label_acc_percent"] for r in runs},
                "leaf_nmi_mean": nm, "leaf_nmi_std": nsd,
                "n_total_parameters": runs[0]["n_total_parameters"] if runs else None,
            }
            summary["groups"].append(rec)
            table_rows.append(rec)

    print("\n--- Paired differences by matching seed number ---")
    for lcr in lcrs_sorted:
        maps = {a: {r["seed"]: r["test_label_acc_percent"] for r in cells.get((lcr, a), [])} for a in arms_sorted}
        for left, right in [("Ours_base", "CE_base"), ("Ours_zennT", "Ours_base"), ("Ours_zennT", "CE_base")]:
            if left not in maps or right not in maps:
                continue
            common = sorted(set(maps[left]) & set(maps[right]))
            if not common:
                continue
            diffs = [maps[left][s] - maps[right][s] for s in common]
            dm = float(np.mean(diffs))
            ds = float(np.std(diffs, ddof=1)) if len(diffs) >= 2 else None
            dstr = f"{dm:+.2f}±{ds:.2f}" if ds is not None else f"{dm:+.2f} (n=1)"
            wins = sum(1 for d in diffs if d > 0)
            print(f"  lcr={lcr:g}: {left} − {right} = {dstr} pct pts (left wins {wins}/{len(common)} paired seeds, seeds={common})")
            summary["paired_differences"].append({
                "lcr": lcr, "comparison": f"{left} - {right}", "matched_seeds": common,
                "n_matched": len(common), "mean_diff_pct_points": dm, "std_diff_pct_points": ds, "left_wins": [wins, len(common)],
            })

    name = "synthetic_summary" if any_syn else "summary"
    (base / f"{name}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    with (base / f"{name}.csv").open("w", newline="") as fh:
        cols = ["lcr", "arm", "n_seeds", "test_label_acc_mean", "test_label_acc_std", "leaf_nmi_mean", "leaf_nmi_std", "n_total_parameters"]
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in table_rows:
            w.writerow(r)
    try:
        plot_summary(table_rows, lcrs_sorted, arms_sorted, base / f"{name}_figure.png", bool(any_syn))
        print(f"\nSaved {base / (name + '.json')}, .csv, and {name}_figure.png")
    except Exception as e:
        print(f"\nSaved JSON and CSV (PNG skipped: {e}).")


def plot_summary(rows, lcrs, arms, out_path, is_syn):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"CE_base": "#9e9e9e", "Ours_base": "#5b8ff9", "Ours_zennT": "#2e8b57"}
    labels = {"CE_base": "CE baseline\n(shared encoder)", "Ours_base": "Our model\n(route + coding rate)", "Ours_zennT": "Our model +\nZENN temp alignment"}
    fig, axes = plt.subplots(1, len(lcrs), figsize=(5.2 * len(lcrs), 4.8), dpi=150, squeeze=False)
    for ax, lcr in zip(axes[0], lcrs):
        ms, sds, cs, lbs, pts_all = [], [], [], [], []
        for a in arms:
            rec = next((r for r in rows if r["lcr"] == lcr and r["arm"] == a), None)
            if rec is None:
                continue
            ms.append(rec["test_label_acc_mean"])
            sds.append(rec["test_label_acc_std"] if rec["test_label_acc_std"] is not None else 0.0)
            cs.append(colors[a])
            lbs.append(labels[a])
            pts_all.append(list(rec["individual_test_label_acc"].values()))
        xpos = list(range(len(ms)))
        ax.bar(xpos, ms, yerr=sds, capsize=5, width=0.56, color=cs, edgecolor="#333333", alpha=0.88, zorder=3)
        for x, m, sd, pts in zip(xpos, ms, sds, pts_all):
            ax.scatter([x] * len(pts), pts, color="black", s=20, zorder=5)
            txt = f"{m:.2f}%" + (f"\n±{sd:.2f}" if sd > 0 else "")
            ax.text(x, m + sd + 1.0, txt, ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.set_xticks(xpos)
        ax.set_xticklabels(lbs, fontsize=9)
        ax.set_ylabel("Clean test label accuracy (%)")
        top_v = max([m + sd for m, sd in zip(ms, sds)] or [10])
        ax.set_ylim(0, min(108.0, max(20.0, top_v * 1.25 + 4)))
        ax.set_title(f"Training label corruption parameter lcr = {lcr:g}", fontsize=11)
        ax.grid(axis="y", alpha=0.2, zorder=0)
    ttl = "Our soft-routing + coding-rate model vs CE baseline, +/- ZENN temperature alignment"
    if is_syn:
        ttl = "SYNTHETIC SMOKE ONLY — not real results!"
    fig.suptitle(ttl, fontsize=12, fontweight="bold", y=0.99)
    fig.text(0.5, 0.02,
             "Same shared encoder & head size for all groups. Black dots = individual seeds; error bar = std (ddof=1).\n"
             "Fixed final epoch, evaluated on test ONCE; label-free test inference (temperature-prob mean for Ours_zennT).",
             ha="center", fontsize=8.2, color="#333333")
    fig.tight_layout(rect=[0, 0.09, 1, 0.93])
    fig.savefig(out_path)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def build_parser():
    ap = argparse.ArgumentParser(description="Our soft-routing+coding-rate model vs CE vs our model with ZENN temperature alignment.")
    sub = ap.add_subparsers(dest="mode", required=True)

    def add_shared_flags(p):
        p.add_argument("--dataset", default="cifar10", choices=["cifar10", "cifar100"])
        p.add_argument("--data-root", default="./data")
        p.add_argument("--download", action="store_true")
        p.add_argument("--out-root", default="./zenn_runs")
        p.add_argument("--lcs", type=int, default=10)
        p.add_argument("--epochs", type=int, default=100)
        p.add_argument("--batch-size", type=int, default=256)
        p.add_argument("--fd", type=int, default=128, help="Feature dimension z (default 128 like supervised MCR2).")
        p.add_argument("--lr", type=float, default=0.1)
        p.add_argument("--lr-t", type=float, default=None, help="LR for temperature params only (default = --lr).")
        p.add_argument("--momentum", type=float, default=0.9)
        p.add_argument("--wd", type=float, default=5e-4)
        p.add_argument("--grad-clip", type=float, default=1.0)
        p.add_argument("--num-workers", type=int, default=4)
        p.add_argument("--device", default="auto")
        p.add_argument("--eps-skill", type=float, default=math.sqrt(0.5), help="Skill resolution radius eps (eps_skill^2=0.5 by default, equals upstream MCR2 --eps 0.5).")
        p.add_argument("--gam2", type=float, default=1.0)
        p.add_argument("--code-weight", type=float, default=0.1, help="Weight on Rc - gam2*R_root in Ours_* (0.1 chosen from gradient balance at fd=128, NOT tuned on test).")
        p.add_argument("--label-weight", type=float, default=1.0)
        p.add_argument("--zenn-k", type=int, default=4)
        p.add_argument("--zenn-t-min", type=float, default=0.1)
        p.add_argument("--zenn-t-max", type=float, default=10.0)
        p.add_argument("--lambda-sharp", type=float, default=5.0)
        p.add_argument("--synthetic", action="store_true")
        p.add_argument("--synthetic-classes", type=int, default=10)
        p.add_argument("--smoke-n-train", type=int, default=600)
        p.add_argument("--smoke-n-test", type=int, default=300)

    p_tr = sub.add_parser("train")
    p_tr.add_argument("--arm", required=True, choices=ARM_NAMES_ORDERED)
    p_tr.add_argument("--lcr", type=float, required=True)
    p_tr.add_argument("--seed", type=int, default=0)
    add_shared_flags(p_tr)
    p_tr.add_argument("--overwrite", action="store_true")

    p_gr = sub.add_parser("grid")
    p_gr.add_argument("--arms", default=",".join(ARM_NAMES_ORDERED))
    p_gr.add_argument("--lcr", default="0.0,0.3")
    p_gr.add_argument("--seeds", default="0,1,2")
    add_shared_flags(p_gr)
    p_gr.add_argument("--overwrite", action="store_true")

    p_su = sub.add_parser("summarize")
    p_su.add_argument("--out-root", default="./zenn_runs")
    p_su.add_argument("--include-synthetic", action="store_true")
    return ap


def main():
    args = build_parser().parse_args()
    if args.mode == "train":
        train_one(args)
    elif args.mode == "grid":
        run_grid(args)
    elif args.mode == "summarize":
        run_summarize(args)


if __name__ == "__main__":
    main()
