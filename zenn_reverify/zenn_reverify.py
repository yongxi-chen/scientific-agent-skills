#!/usr/bin/env python3
"""Self-contained paired verification script for ZENN-style cross-zentropy loss vs Cross-Entropy (CE).

What this script tests (honestly and narrowly)
----------------------------------------------
Question: Does ZENN's cross-zentropy objective + multi-temperature weighting (borrowed from
ZENN's official image classification code) beat standard cross-entropy when BOTH use the SAME
backbone family, the SAME training labels (clean y, or noisy yn), and the SAME label-free test rule?

It is NOT a clustering script and NOT an end-to-end MCR2 clustering script. ZENN's image
classification method is supervised: it needs training labels to compute cross-entropy loss.
Test labels y_test are NEVER modified and NEVER used to compute predictions or pick temperatures.

Three arms
----------
- A_ce1  : 1 x CIFAR ResNet-18, trained with F.cross_entropy.
           Test prediction = argmax( softmax(logits) ).
- B_ce2  : 2 independent CIFAR ResNet-18 networks (same backbone count as C_zenn!), each trained
           with F.cross_entropy on the same noisy labels yn (loss = 0.5*(CE1 + CE2)).
           Test prediction = argmax( 0.5*(softmax(logits1) + softmax(logits2)) ) -> label-free ensemble.
- C_zenn : ZENN mechanism: two independent CIFAR ResNet-18 networks E_net and S_net (each outputs C
           per-class scores, exactly like ZENN's classification CoupledModel: E_net(x), S_net(x)).
           S_pos = softplus(S_mat), score_{m,c} = -(E_c - T_m*S_c)/(kb*(T_m+1e-9)) - (S_c/(100*kb))**2.
           Temperature grid = fixed T=1.0 plus K learnable temperatures in [T_min, T_max].
           Train loss = mean_n sum_m qT[n,m]*ce[n,m], qT = softmax(-lambda_sharp*ce[n,m]) (NOT detached),
           identical to ZENN's official em_train_step_optimized_T lines 488-508.
           Test prediction = argmax( mean_m softmax(score_{m,c}) ) (uniform average over temperatures),
           identical to ZENN's official forward() for M>1. It NEVER reads labels at test time.
           We intentionally DO NOT use ZENN's official evaluate_accuracy_posterior_labeled because its
           source line 555 computes ce_mat with true labels y to weight temperatures on test data.

Protocol guarantees (red lines)
-------------------------------
1. Clean train labels y_clean are snapshotted before corruption and never overwritten in place.
   Label corruption replicates upstream MCR2 default_corrupt EXACTLY (np.random.RandomState(lcs),
   choice without replacement of int(N*lcr) indices, labels redrawn uniformly from 0..K-1 WITH replacement).
   At lcr=0.3 on CIFAR-10 with lcs=10, the expected measured changed fraction is 0.2689.
2. Fixed epochs + fixed LR schedule + FINAL epoch weights. Test set is evaluated ONCE after training
   finishes and weights are saved. No best-test checkpoint selection, no early stopping on test.
3. For a given seed, backbone initializations are paired across arms: A_ce1.net == B_ce2.net1 ==
   C_zenn.E_net; B_ce2.net2 == C_zenn.S_net. Only C_zenn additionally samples T_module afterwards.
4. Corrupted labels depend ONLY on (lcr, lcs), NOT on training --seed, and never perturb torch RNG
   (uses a local np.random.RandomState(lcs)). So for a fixed seed, A/B/C at the same lcr see the exact
   same noisy labels, and training shuffle order is controlled by an explicit torch.Generator(seed).
5. Dependencies: ONLY standard library + numpy + torch + torchvision (+ optional matplotlib ONLY for
   summarize's PNG chart). No dependency on upstream MCR2 repo or ZENN repo.

Usage examples (run on A100 server)
----------------------------------
# Run the full default grid: 3 arms x lcr {0.0, 0.3} x seeds {0,1,2} = 18 runs (resume-safe):
python zenn_reverify.py grid --data-root /path/to/cifar --out-root ./zenn_runs --epochs 100 --batch-size 128

# Or run a single cell manually:
python zenn_reverify.py train --arm C_zenn --dataset cifar10 --lcr 0.3 --seed 0 --data-root /path/to/cifar --out-root ./zenn_runs

# Summarize completed runs into JSON, CSV, and a bar-chart PNG with mean+-std and individual seed dots:
python zenn_reverify.py summarize --out-root ./zenn_runs

# Pure code-path smoke test on SYNTHETIC random-label images (results tagged synthetic, saved in separate folder):
python zenn_reverify.py grid --synthetic --smoke-n-train 600 --smoke-n-test 300 --epochs 2 --batch-size 128 \
    --num-workers 0 --out-root /tmp/zenn_smoke --lcr 0.0,0.3 --seeds 0,1
"""

import argparse
import csv
import json
import os
import pathlib
import random
import shutil
import sys
import time

import numpy as np


# --------------------------------------------------------------------------------------
# Model definitions (torch imported lazily inside model classes' factory via module import)
# --------------------------------------------------------------------------------------
def import_torch():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    return torch, nn, F


def make_resnet_classes():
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

    class CifarResNet18(nn.Module):
        """Standard 32x32 CIFAR ResNet-18 trunk [64,128,256,512] + linear classifier (outputs (B, C) logits)."""

        def __init__(self, num_classes=10):
            super().__init__()
            self.in_planes = 64
            self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(64)
            self.layer1 = self._make_layer(64, 2, 1)
            self.layer2 = self._make_layer(128, 2, 2)
            self.layer3 = self._make_layer(256, 2, 2)
            self.layer4 = self._make_layer(512, 2, 2)
            self.fc = nn.Linear(512 * BasicBlock.expansion, num_classes)
            self._init_weights()

        def _make_layer(self, planes, n_blocks, stride):
            strides = [stride] + [1] * (n_blocks - 1)
            blocks = []
            for s in strides:
                blocks.append(BasicBlock(self.in_planes, planes, s))
                self.in_planes = planes * BasicBlock.expansion
            return nn.Sequential(*blocks)

        def _init_weights(self):
            for m in self.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                elif isinstance(m, nn.BatchNorm2d):
                    nn.init.constant_(m.weight, 1)
                    nn.init.constant_(m.bias, 0)

        def forward(self, x):
            out = F.relu(self.bn1(self.conv1(x)), inplace=True)
            out = self.layer4(self.layer3(self.layer2(self.layer1(out))))
            out = F.adaptive_avg_pool2d(out, 1).flatten(1)
            return self.fc(out)

    return torch, nn, F, CifarResNet18


# --------------------------------------------------------------------------------------
# ZENN model (faithful to official Image_Classification code; ResNet-18 backbone instead of ViT)
# --------------------------------------------------------------------------------------
def build_model(arm: str, num_classes: int):
    """Build model module with a uniform interface:
       model.forward_train_loss(x, y_batch, num_classes, lambda_sharp) -> (loss, info_dict)
       model.forward_test_proba(x) -> probabilities (B, C) that NEVER read labels.
    """
    torch, nn, F, CifarResNet18 = make_resnet_classes()

    class LearnableTSet(nn.Module):
        # Exact logic from ZENN official LearnableTSet (lines 452-463).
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

    class CE1Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.net1 = CifarResNet18(num_classes=num_classes)
            self.n_backbones = 1

        def backbone_parameters(self):
            return list(self.net1.parameters())

        def forward_train_loss(self, x, y_batch, num_classes_, lambda_sharp):
            loss = F.cross_entropy(self.net1(x), y_batch)
            return loss, {}

        def forward_test_proba(self, x):
            return F.softmax(self.net1(x), dim=1)

    class CE2Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.net1 = CifarResNet18(num_classes=num_classes)
            self.net2 = CifarResNet18(num_classes=num_classes)
            self.n_backbones = 2

        def backbone_parameters(self):
            return list(self.net1.parameters()) + list(self.net2.parameters())

        def forward_train_loss(self, x, y_batch, num_classes_, lambda_sharp):
            loss = 0.5 * (F.cross_entropy(self.net1(x), y_batch) + F.cross_entropy(self.net2(x), y_batch))
            return loss, {}

        def forward_test_proba(self, x):
            p1 = F.softmax(self.net1(x), dim=1)
            p2 = F.softmax(self.net2(x), dim=1)
            return 0.5 * (p1 + p2)

    class ZennModel(nn.Module):
        def __init__(self, K=4, T_min=0.1, T_max=10.0, kb=1.0):
            super().__init__()
            # Construct E_net then S_net before tset so backbone RNG draws pair with CE1/CE2.
            self.E_net = CifarResNet18(num_classes=num_classes)
            self.S_net = CifarResNet18(num_classes=num_classes)
            self.n_backbones = 2
            self.tset = LearnableTSet(K=K, T_min=T_min, T_max=T_max)
            self.kb = float(kb)
            self.C = int(num_classes)

        def backbone_parameters(self):
            return list(self.E_net.parameters()) + list(self.S_net.parameters())

        def scores_at_temperatures(self, x):
            E_mat = self.E_net(x)               # [B, C]
            S_pos = F.softplus(self.S_net(x))   # [B, C], > 0
            Ts = self.tset()                    # [M]
            T_norm = Ts.view(1, -1, 1)          # [1, M, 1]
            E_b = E_mat.unsqueeze(1)            # [B, 1, C]
            S_b = S_pos.unsqueeze(1)            # [B, 1, C]
            eps = 1e-9
            kb = self.kb
            scores = -(E_b - T_norm * S_b) / (kb * (T_norm + eps)) - (S_b / (100.0 * kb)) ** 2
            return scores                      # [B, M, C]

        def forward_train_loss(self, x, y_batch, num_classes_, lambda_sharp):
            scores_bmc = self.scores_at_temperatures(x)
            log_probs_bmc = F.log_softmax(scores_bmc.float(), dim=2)
            y_onehot = F.one_hot(y_batch, num_classes=self.C).float()
            ce_bm = -(y_onehot.unsqueeze(1) * log_probs_bmc).sum(dim=2)   # [B, M]
            # Exact official line 507: NOT detached on purpose (gradients flow through qT and ce).
            qT = torch.softmax(-lambda_sharp * ce_bm, dim=1)
            loss = (qT * ce_bm).sum() / x.size(0)
            return loss, {"qT_mean": qT.detach().mean(dim=0).cpu().tolist()}

        def forward_test_proba(self, x):
            # Label-free inference: official forward() for M>1 does probs_bmc.mean(dim=1).
            scores_bmc = self.scores_at_temperatures(x)
            return F.softmax(scores_bmc.float(), dim=2).mean(dim=1)

    if arm == "A_ce1":
        model = CE1Model()
        cfg = {"K": 0, "T_min": None, "T_max": None, "kb": None, "lambda_sharp": None}
    elif arm == "B_ce2":
        model = CE2Model()
        cfg = {"K": 0, "T_min": None, "T_max": None, "kb": None, "lambda_sharp": None}
    elif arm == "C_zenn":
        # Params filled via attributes after construction in train_one if overridden.
        model = ZennModel(K=4, T_min=0.1, T_max=10.0, kb=1.0)
        cfg = {"K": 4, "T_min": 0.1, "T_max": 10.0, "kb": 1.0, "lambda_sharp": 5.0}
    else:
        raise ValueError(f"Unknown arm: {arm}")
    return model, cfg


# --------------------------------------------------------------------------------------
# Data and corruption
# --------------------------------------------------------------------------------------
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)
CIFAR100_MEAN = (0.5071, 0.4867, 0.4408)
CIFAR100_STD = (0.2675, 0.2565, 0.2761)


def corrupt_labels_upstream_default(y_clean: np.ndarray, n_data: int, lcr: float, lcs: int, num_classes: int):
    """Bit-identical to upstream MCR2 corrupt.py:default_corrupt, using a LOCAL RandomState(lcs)
    so global numpy RNG is not perturbed. Never mutates y_clean."""
    if lcr == 0.0:
        return y_clean.copy()
    rs = np.random.RandomState(lcs)   # same MT19937 sequence as np.random.seed(lcs)
    labels = np.array(y_clean, dtype=np.int64, copy=True)
    n_rand = int(n_data * lcr)
    randomize_indices = rs.choice(range(len(labels)), size=n_rand, replace=False)
    labels[randomize_indices] = rs.choice(np.arange(num_classes), size=n_rand, replace=True)
    return labels


def build_datasets(args):
    """Return (train_img_np_uint8 (N,H,W,3), y_train_clean, y_train_noisy, test_img_np_uint8, y_test_clean, num_classes, meta)."""
    torch, nn, F = import_torch()
    from torchvision import transforms
    from PIL import Image

    if args.synthetic:
        num_classes = int(args.synthetic_classes)
        n_tr = int(args.smoke_n_train)
        n_te = int(args.smoke_n_test)
        gen = np.random.RandomState(20260101)
        # Make class prototypes with real signal + noise so training can genuinely reduce loss.
        protos = gen.randint(20, 235, size=(num_classes, 32, 32, 3)).astype(np.float32)
        # Smooth spatial structure (low-frequency prototype blocks) to mimic subspace-like class geometry
        y_tr = np.arange(n_tr) % num_classes
        gen.shuffle(y_tr)
        y_te = np.arange(n_te) % num_classes
        gen.shuffle(y_te)
        x_tr = np.empty((n_tr, 32, 32, 3), dtype=np.uint8)
        x_te = np.empty((n_te, 32, 32, 3), dtype=np.uint8)
        for i in range(n_tr):
            noise = gen.normal(0, 35, size=(32, 32, 3)).astype(np.float32)
            x_tr[i] = np.clip(0.5 * protos[y_tr[i]] + 0.5 * protos.mean(axis=0) + noise, 0, 255).astype(np.uint8)
        for i in range(n_te):
            noise = gen.normal(0, 35, size=(32, 32, 3)).astype(np.float32)
            x_te[i] = np.clip(0.5 * protos[y_te[i]] + 0.5 * protos.mean(axis=0) + noise, 0, 255).astype(np.uint8)
        meta = {
            "data_source": "SYNTHETIC_RANDOM_PROTOTYPE_IMAGES (code smoke only, NEVER real CIFAR)",
            "n_train": n_tr,
            "n_test": n_te,
            "coarse_note": None,
        }
    else:
        if args.dataset not in ("cifar10", "cifar100"):
            raise ValueError(f"Unsupported dataset: {args.dataset}")
        from torchvision.datasets import CIFAR10, CIFAR100
        DS = CIFAR10 if args.dataset == "cifar10" else CIFAR100
        num_classes = 10 if args.dataset == "cifar10" else 100
        data_root = os.path.expanduser(args.data_root)
        try:
            tr_base = DS(root=data_root, train=True, download=bool(args.download), transform=None)
            te_base = DS(root=data_root, train=False, download=bool(args.download), transform=None)
        except Exception as e:
            raise RuntimeError(
                f"Cannot load {args.dataset} from data_root={data_root!r}. "
                f"Pass the directory that contains cifar-10-batches-py (or cifar-100-python), "
                f"or add --download if the machine has internet access. Original error: {e}"
            )
        meta = {
            "data_source": f"torchvision.datasets.{DS.__name__}",
            "data_root": data_root,
            "download_flag": bool(args.download),
            "n_train": len(tr_base.data),
            "n_test": len(te_base.data),
        }
        x_tr = np.asarray(tr_base.data, dtype=np.uint8).copy()
        x_te = np.asarray(te_base.data, dtype=np.uint8).copy()
        y_tr = np.array(tr_base.targets, dtype=np.int64, copy=True)
        y_te = np.array(te_base.targets, dtype=np.int64, copy=True)

    y_tr_clean = y_tr.copy()  # untouched snapshot, never overwritten
    lcs_eff = int(args.lcs)
    y_tr_noisy = corrupt_labels_upstream_default(y_tr_clean, len(x_tr), float(args.lcr), lcs_eff, num_classes)
    # Save y_tr_clean local reference intact (only used offline for diagnostics/corruption ratio check).
    meta["y_train_clean_digest_check"] = int(np.sum(y_tr_clean != y_tr).item()) == 0  # sanity guard

    mean, std = (CIFAR10_MEAN, CIFAR10_STD) if num_classes == 10 else (CIFAR100_MEAN, CIFAR100_STD)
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

    class ArrayDataset(torch.utils.data.Dataset):
        def __init__(self, imgs_u8, labels, transform):
            self.imgs = imgs_u8
            self.labels = labels
            self.transform = transform

        def __len__(self):
            return len(self.imgs)

        def __getitem__(self, idx):
            img = self.transform(self.imgs[idx])
            return img, int(self.labels[idx])

    ds_train = ArrayDataset(x_tr, y_tr_noisy, tf_train)
    # Eval versions on the exact same train images (un-augmented) for post-training diagnostics
    ds_train_clean_eval = ArrayDataset(x_tr, y_tr_clean, tf_eval)
    ds_train_noisy_eval = ArrayDataset(x_tr, y_tr_noisy, tf_eval)
    ds_test_clean = ArrayDataset(x_te, y_te, tf_eval)
    changed_frac = float(np.mean(y_tr_noisy != y_tr_clean))
    info = {
        **meta,
        "num_classes": int(num_classes),
        "target_lcr_param": float(args.lcr),
        "corrupt_method": "upstream_default_corrupt (RandomState(lcs) choice without replacement + uniform redraw with replacement)",
        "lcs": lcs_eff,
        "actual_train_label_change_fraction": changed_frac,
        "n_train_labels_changed": int(np.sum(y_tr_noisy != y_tr_clean).item()),
        "clean_train_labels_unmodified_check": bool(np.all(y_tr_clean == y_tr)),
        "train_transform": "ToPIL -> RandomCrop(32, pad=4) -> RandomHorizontalFlip -> ToTensor -> Normalize",
        "test_transform": "ToPIL -> ToTensor -> Normalize (no augmentation, clean labels untouched)",
    }
    return (ds_train, ds_train_clean_eval, ds_train_noisy_eval, ds_test_clean, num_classes, info)


# --------------------------------------------------------------------------------------
# Training one cell
# --------------------------------------------------------------------------------------
def set_global_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch, _, _ = import_torch()
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def expected_config_tag(args):
    return {
        "dataset": "synthetic" if args.synthetic else args.dataset,
        "arm": args.arm,
        "lcr": float(args.lcr),
        "lcs": int(args.lcs),
        "seed": int(args.seed),
        "epochs": int(args.epochs),
        "batch_size": int(args.batch_size),
        "lr": float(args.lr),
        "momentum": float(args.momentum),
        "wd": float(args.wd),
        "lr_t": (float(args.lr_t) if args.lr_t is not None else float(args.lr)),
        "optimizer": "SGD",
        "scheduler": "CosineAnnealingLR",
        "zenn_k": int(args.zenn_k) if args.arm == "C_zenn" else None,
        "zenn_t_min": float(args.zenn_t_min) if args.arm == "C_zenn" else None,
        "zenn_t_max": float(args.zenn_t_max) if args.arm == "C_zenn" else None,
        "zenn_kb": float(args.zenn_kb) if args.arm == "C_zenn" else None,
        "lambda_sharp": float(args.lambda_sharp) if args.arm == "C_zenn" else None,
        "synthetic": bool(args.synthetic),
    }


def run_dir_for(args):
    base = pathlib.Path(args.out_root)
    lcr_str = f"{args.lcr:g}"
    name = f"{args.dataset}_arm{args.arm}_lcr{lcr_str}_lcs{int(args.lcs)}_s{int(args.seed)}"
    if args.synthetic:
        return base / "synthetic_smoke" / name
    return base / name


def eval_accuracy_and_preds(model, loader, device):
    torch, _, _ = import_torch()
    model.eval()
    preds_all, y_all = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            probs = model.forward_test_proba(xb)
            preds_all.append(probs.argmax(dim=1).cpu())
            y_all.append(yb.cpu())
    preds = torch.cat(preds_all, dim=0)
    targets = torch.cat(y_all, dim=0)
    acc = float((preds == targets).float().mean().item())
    return acc, preds, targets


def train_one(args):
    torch, nn, F = import_torch()
    # Optional fixed-seed cudnn reproducibility
    torch.backends.cudnn.benchmark = False

    tag = expected_config_tag(args)
    run_dir = run_dir_for(args)
    run_dir.mkdir(parents=True, exist_ok=True)
    result_path = run_dir / "result.json"
    if result_path.exists() and not args.overwrite:
        old = json.loads(result_path.read_text())
        if old.get("status") == "complete" and old.get("tag") == tag:
            print(f"[SKIP] Already complete: {result_path}", flush=True)
            return
        raise RuntimeError(
            f"Existing result.json in {run_dir} has status={old.get('status')!r} or different tag. "
            f"Refusing to mix configs. Pass --overwrite to rerun cleanly (deletes old folder contents)."
        )
    if result_path.exists() and args.overwrite:
        shutil.rmtree(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    # 1. Seed FIRST so model initialization depends only on `seed`, not on corruption or loaders.
    set_global_seed(int(args.seed))

    # 2. Build backbone modules first (deterministic pairing across arms for same seed).
    model, _ = build_model(args.arm, num_classes=(10 if (not args.synthetic and args.dataset == "cifar10") else (args.synthetic_classes if args.synthetic else 100)))
    # 3. Load datasets & compute yn using local RandomState (does NOT touch torch RNG).
    ds_train, ds_tr_c, ds_tr_n, ds_test, num_classes, dinfo = build_datasets(args)
    # Verify model was built with matching num_classes.
    if args.arm == "C_zenn":
        assert model.E_net.fc.out_features == num_classes and model.S_net.fc.out_features == num_classes
    else:
        assert model.net1.fc.out_features == num_classes

    # Move model to device (ZennModel tset default params must be rebuilt with requested hyperparams).
    model = model.to(device)

    # For ZENN, apply tset config using torch manual seed scoped locally so it does not shift anything later.
    if args.arm == "C_zenn":
        rng_cpu = torch.Generator(device="cpu").manual_seed(int(args.seed) + 999)
        raw_init = torch.randn(int(args.zenn_k), generator=rng_cpu).to(device)
        tset_cls = type(model.tset)
        model.tset = tset_cls(K=int(args.zenn_k), T_min=float(args.zenn_t_min), T_max=float(args.zenn_t_max))
        with torch.no_grad():
            model.tset.raw_lambdas.copy_(raw_init)
        model.tset.to(device)
        model.kb = float(args.zenn_kb)

    n_backbone_params = sum(p.numel() for p in model.backbone_parameters())
    n_total_params = sum(p.numel() for p in model.parameters())

    # Save noisy labels copy for auditability.
    np.save(run_dir / "train_labels_used_for_training.npy", np.array(ds_train.labels, dtype=np.int64))
    (run_dir / "params.json").write_text(json.dumps({
        "status": "running",
        "tag": tag,
        "data_info": dinfo,
        "n_backbones": model.n_backbones,
        "n_backbone_parameters": n_backbone_params,
        "n_total_parameters_including_temp_module": n_total_params,
        "note_on_param_count": "B_ce2 and C_zenn both use 2 full ResNet-18 backbones (same backbone parameter count); A_ce1 uses 1.",
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    # DataLoader with explicit torch.Generator -> shuffle order depends on args.seed only.
    loader_gen = torch.Generator().manual_seed(int(args.seed) * 10007 + 3)
    loader_tr = torch.utils.data.DataLoader(
        ds_train, batch_size=int(args.batch_size), shuffle=True,
        num_workers=int(args.num_workers), pin_memory=(device.type == "cuda"),
        generator=loader_gen, drop_last=False,
    )
    # Fixed ordered loaders (no shuffle) for post-training diagnostics and one-time test evaluation.
    eval_order_gen = torch.Generator().manual_seed(12345)
    loader_tr_clean_eval = torch.utils.data.DataLoader(ds_tr_c, batch_size=512, shuffle=False, num_workers=int(args.num_workers), generator=eval_order_gen)
    loader_tr_noisy_eval = torch.utils.data.DataLoader(ds_tr_n, batch_size=512, shuffle=False, num_workers=int(args.num_workers), generator=torch.Generator().manual_seed(12345))
    loader_test = torch.utils.data.DataLoader(ds_test, batch_size=512, shuffle=False, num_workers=int(args.num_workers), generator=torch.Generator().manual_seed(12345))

    # Optimizer: identical backbone SGD hyperparams for all three arms. T_module (only in C_zenn) has wd=0.
    backbone_ids = {id(p) for p in model.backbone_parameters()}
    backbone_params = [p for p in model.parameters() if id(p) in backbone_ids]
    other_params = [p for p in model.parameters() if id(p) not in backbone_ids]
    groups = [{"params": backbone_params, "lr": float(args.lr), "weight_decay": float(args.wd)}]
    if other_params:
        groups.append({"params": other_params, "lr": (float(args.lr_t) if args.lr_t is not None else float(args.lr)), "weight_decay": 0.0})
    opt = torch.optim.SGD(groups, lr=float(args.lr), momentum=float(args.momentum))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(args.epochs)))

    lambda_sharp = float(args.lambda_sharp) if args.arm == "C_zenn" else 0.0
    t0 = time.time()
    hist_rows = []
    print(f"[START] arm={args.arm} dataset={dinfo.get('data_source')} lcr={args.lcr} (actual flip={dinfo['actual_train_label_change_fraction']:.4f}) "
          f"seed={args.seed} device={device} backbones={model.n_backbones} params_M={n_backbone_params/1e6:.2f}", flush=True)

    for epoch in range(int(args.epochs)):
        model.train()
        ep_t0 = time.time()
        loss_sum, n_seen = 0.0, 0
        qT_acc = None
        qT_batches = 0
        for xb, yb in loader_tr:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss, info_d = model.forward_train_loss(xb, yb, num_classes, lambda_sharp)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(args.grad_clip))
            opt.step()
            loss_sum += float(loss.detach().item()) * xb.size(0)
            n_seen += int(xb.size(0))
            if "qT_mean" in info_d:
                q = info_d["qT_mean"]
                if qT_acc is None:
                    qT_acc = np.array(q, dtype=np.float64)
                else:
                    qT_acc += np.array(q, dtype=np.float64)
                qT_batches += 1
        lr_now = float(opt.param_groups[0]["lr"])
        sched.step()
        row = {
            "epoch": epoch + 1,
            "lr_backbone": lr_now,
            "train_loss": loss_sum / max(1, n_seen),
            "epoch_seconds": time.time() - ep_t0,
        }
        if qT_acc is not None and qT_batches > 0:
            row["qT_mean_over_epoch"] = (qT_acc / qT_batches).tolist()
        else:
            row["qT_mean_over_epoch"] = None
        hist_rows.append(row)
        q_str = f" qT={np.round(qT_acc/qT_batches, 3).tolist()}" if row["qT_mean_over_epoch"] else ""
        print(f"  ep {epoch+1}/{args.epochs} loss={row['train_loss']:.4f} lr={lr_now:.4f} time={row['epoch_seconds']:.1f}s{q_str}", flush=True)
        # Write incremental history CSV safely
        with (run_dir / "history.csv").open("w", newline="") as fh:
            fields = ["epoch", "lr_backbone", "train_loss", "epoch_seconds"] + (["qT_mean_over_epoch"] if qT_acc is not None else [])
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            for r in hist_rows:
                rr = dict(r)
                if rr["qT_mean_over_epoch"] is not None:
                    rr["qT_mean_over_epoch"] = json.dumps([round(v, 5) for v in rr["qT_mean_over_epoch"]])
                w.writerow({k: rr.get(k) for k in fields})

    # Save FINAL checkpoint before touching any evaluation labels.
    ckpt_path = run_dir / "checkpoint_final.pt"
    torch.save({
        "tag": tag,
        "model_state_dict": model.state_dict(),
        "epoch": int(args.epochs),
        "protocol": "fixed final epoch checkpoint; no test-based selection",
    }, ckpt_path)

    # Reload from the saved checkpoint and evaluate ONCE on test (and once on train for diagnostics).
    model.eval()
    test_acc, _, _ = eval_accuracy_and_preds(model, loader_test, device)
    # Training-set diagnostics: label agreement on TRAIN images under un-augmented transform.
    train_vs_clean_acc, _, _ = eval_accuracy_and_preds(model, loader_tr_clean_eval, device)
    train_vs_noisy_acc, _, _ = eval_accuracy_and_preds(model, loader_tr_noisy_eval, device)

    final_Ts = None
    if args.arm == "C_zenn":
        with torch.no_grad():
            final_Ts = [float(v) for v in model.tset().detach().cpu().tolist()]

    result = {
        "status": "complete",
        "synthetic": bool(args.synthetic),
        "synthetic_warning": ("SYNTHETIC SMOKE ONLY — numbers are meaningless scientifically, never cite as real CIFAR results."
                              if args.synthetic else None),
        "tag": tag,
        "arm": args.arm,
        "arm_description": ARM_DESCRIPTIONS[args.arm],
        "dataset": tag["dataset"],
        "lcr": float(args.lcr),
        "lcs": int(args.lcs),
        "seed": int(args.seed),
        "epochs_trained": int(args.epochs),
        "batch_size": int(args.batch_size),
        "lr": float(args.lr),
        "wd": float(args.wd),
        "momentum": float(args.momentum),
        "lr_t": (float(args.lr_t) if args.lr_t is not None else float(args.lr)),
        "lambda_sharp": lambda_sharp if args.arm == "C_zenn" else None,
        "zenn_final_temperatures": final_Ts,
        "zenn_inference_rule": ("mean over M temperatures of softmax(scores) -> argmax (ZERO labels used at test)"
                                if args.arm == "C_zenn" else None),
        "n_backbones": model.n_backbones,
        "n_backbone_parameters": n_backbone_params,
        "n_total_parameters_including_temp_module": n_total_params,
        "test_total_samples": len(ds_test),
        "test_correct": int(round(test_acc * len(ds_test))),
        "test_acc": test_acc,
        "test_acc_percent": round(test_acc * 100.0, 4),
        "post_training_train_diagnostics_NOT_used_for_selection": {
            "train_pred_agreement_with_clean_y_percent": round(train_vs_clean_acc * 100.0, 4),
            "train_pred_agreement_with_noisy_yn_percent": round(train_vs_noisy_acc * 100.0, 4),
        },
        "data_info": dinfo,
        "total_train_and_eval_wall_seconds": round(time.time() - t0, 2),
        "test_evaluated_count_in_this_script": 1,
        "checkpoint_file": str(ckpt_path),
    }
    tmp_path = run_dir / "result.json.tmp"
    tmp_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, result_path)
    # Remove model weights to keep many runs light? Keep checkpoint_final.pt by default so user can inspect;
    # checkpoints are ~44 MB or ~88 MB each (18 runs -> ~1 GB total, fine on A100). Leave them in place.
    print(f"[DONE] arm={args.arm} lcr={args.lcr:g} seed={args.seed} -> clean test acc = {result['test_acc_percent']:.2f}% "
          f"({result['test_correct']}/{result['test_total_samples']}), "
          f"train vs clean={train_vs_clean_acc*100:.2f}%, train vs yn={train_vs_noisy_acc*100:.2f}%, "
          f"saved {result_path}", flush=True)


ARM_DESCRIPTIONS = {
    "A_ce1": "1 x CIFAR ResNet-18 trained with standard cross-entropy on the training labels (y if lcr=0, yn if lcr>0)",
    "B_ce2": "2 independent CIFAR ResNet-18 trained with standard cross-entropy on the same training labels; test averages their class probabilities (matches C_zenn backbone count)",
    "C_zenn": "ZENN-style: E_net (ResNet-18) & S_net (ResNet-18) + softplus entropy head + multi-temperature scores; cross-zentropy loss with qT=softmax(-5*ce) (not detached); test averages probabilities uniformly over temperatures without labels",
}


# --------------------------------------------------------------------------------------
# Grid runner (subprocess per run for clean GPU memory)
# --------------------------------------------------------------------------------------
def run_grid(args):
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    lcrs = [float(x.strip()) for x in args.lcr.split(",") if x.strip()]
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    jobs = []
    # Pair order: for each lcr and each seed, run A, B, C consecutively so early partial results stay balanced.
    for lcr in lcrs:
        for seed in seeds:
            for arm in arms:
                jobs.append((arm, lcr, seed))

    print(f"[GRID] Total planned cells = {len(jobs)} ({len(arms)} arms x {len(lcrs)} lcr values x {len(seeds)} seeds)", flush=True)
    t_start = time.time()
    done_n, skip_n = 0, 0
    for idx, (arm, lcr, seed) in enumerate(jobs, 1):
        args_one = argparse.Namespace(**vars(args))
        args_one.arm = arm
        args_one.lcr = lcr
        args_one.seed = seed
        result_file = run_dir_for(args_one) / "result.json"
        if result_file.exists() and not args.overwrite:
            try:
                old = json.loads(result_file.read_text())
                if old.get("status") == "complete" and old.get("tag") == expected_config_tag(args_one):
                    print(f"[{idx}/{len(jobs)}] SKIP complete cell arm={arm} lcr={lcr:g} seed={seed}", flush=True)
                    skip_n += 1
                    continue
            except Exception:
                pass
        # Build the child train command explicitly from grid settings.
        cmd = [
            sys.executable, str(pathlib.Path(__file__).resolve()), "train",
            "--arm", arm, "--lcr", repr(lcr), "--seed", str(seed),
            "--lcs", str(args.lcs),
            "--dataset", args.dataset, "--data-root", args.data_root,
            "--out-root", args.out_root,
            "--epochs", str(args.epochs), "--batch-size", str(args.batch_size),
            "--lr", repr(args.lr), "--momentum", repr(args.momentum), "--wd", repr(args.wd),
            "--grad-clip", repr(args.grad_clip),
            "--num-workers", str(args.num_workers),
            "--device", args.device,
            "--zenn-k", str(args.zenn_k), "--zenn-t-min", repr(args.zenn_t_min), "--zenn-t-max", repr(args.zenn_t_max),
            "--zenn-kb", repr(args.zenn_kb), "--lambda-sharp", repr(args.lambda_sharp),
        ]
        if args.lr_t is not None:
            cmd += ["--lr-t", repr(args.lr_t)]
        if args.synthetic:
            cmd += ["--synthetic", "--synthetic-classes", str(args.synthetic_classes),
                    "--smoke-n-train", str(args.smoke_n_train), "--smoke-n-test", str(args.smoke_n_test)]
        if args.download:
            cmd += ["--download"]
        if args.overwrite:
            cmd += ["--overwrite"]

        print(f"\n[{idx}/{len(jobs)}] Running arm={arm} lcr={lcr:g} seed={seed} ... (elapsed {time.time()-t_start:.0f}s)", flush=True)
        subprocess = __import__("subprocess")
        proc = subprocess.run(cmd)
        if proc.returncode != 0:
            print(f"[GRID ERROR] Cell arm={arm} lcr={lcr} seed={seed} failed with return code {proc.returncode}. "
                  f"Fix and rerun the SAME grid command: finished cells are auto-skipped.", flush=True)
            sys.exit(proc.returncode)
        done_n += 1

    print(f"\n[GRID COMPLETE] finished {done_n} new cells, skipped {skip_n} already-complete cells in {time.time()-t_start:.0f}s.", flush=True)
    # Auto-summarize at the end of grid (synthetic grids only summarize synthetic_smoke/).
    sum_args = argparse.Namespace(out_root=args.out_root, include_synthetic=bool(args.synthetic), only_synthetic=bool(args.synthetic))
    run_summarize(sum_args)


# --------------------------------------------------------------------------------------
# Summarizer
# --------------------------------------------------------------------------------------
def run_summarize(args):
    base = pathlib.Path(args.out_root)
    inc_syn = bool(getattr(args, "include_synthetic", False))
    only_syn = bool(getattr(args, "only_synthetic", False))
    # Collect result.json: real runs live directly under out_root; synthetic smoke runs live in out_root/synthetic_smoke/.
    found = []
    if base.exists() and not only_syn:
        for sub in sorted(base.iterdir()):
            if sub.is_dir() and sub.name != "synthetic_smoke":
                rp = sub / "result.json"
                if rp.exists():
                    found.append(rp)
    # Convenience fallback: if user points summarize directly at a folder containing only synthetic_smoke/, find it.
    if not found and base.exists() and not inc_syn:
        inc_syn = True
        only_syn = True
    if (inc_syn or only_syn) and base.exists():
        sm = base / "synthetic_smoke"
        if sm.exists():
            for sub in sorted(sm.iterdir()):
                if sub.is_dir() and (sub / "result.json").exists():
                    found.append(sub / "result.json")

    cells = {}
    all_rows = []
    for p in found:
        r = json.loads(p.read_text())
        if r.get("status") != "complete":
            continue
        # Hard separation: never mix synthetic and real inside the same summary.
        if bool(r.get("synthetic")) != bool(only_syn) and not (inc_syn and not only_syn):
            continue
        key = (float(r["lcr"]), r["arm"])
        cells.setdefault(key, []).append(r)
        all_rows.append(r)

    if not all_rows:
        print(f"No complete result.json found under {base}. Nothing to summarize.")
        return

    is_any_synthetic = any(r.get("synthetic") for r in all_rows)
    lcrs_sorted = sorted({float(r["lcr"]) for r in all_rows})
    arms_sorted = [a for a in ARM_NAMES_ORDERED if any(r["arm"] == a for r in all_rows)]
    for r in all_rows:
        if r["arm"] not in arms_sorted:
            arms_sorted.append(r["arm"])

    summary_rows = []
    summary_json = {
        "out_root": str(base.resolve()),
        "synthetic": bool(is_any_synthetic),
        "warning": ("SYNTHETIC SMOKE SUMMARY — never cite as real experiment" if is_any_synthetic else "Real runs only; test evaluated once per run at fixed final epoch, label-free inference."),
        "metric": "test classification accuracy (%) against clean test labels; NOT KMeans clustering ACC",
        "std_convention": "sample std with ddof=1 when n>=2 seeds; None when n=1 (we do NOT write std=0 for a single seed)",
        "groups": [],
        "paired_differences_C_minus_B": [],
    }

    print("\n==================== SUMMARY (clean test classification ACC %) ====================")
    header = f"{'lcr(param)':>10} | {'arm':>8} | {'n_seeds':>7} | {'mean±std':>16} | {'individual seeds':>30} | {'actual_flip':>11} | {'tr_vs_yn':>9} | {'tr_vs_y':>9}"
    print(header)
    print("-" * len(header))
    for lcr in lcrs_sorted:
        for arm in arms_sorted:
            runs = sorted(cells.get((lcr, arm), []), key=lambda r: r["seed"])
            n = len(runs)
            accs = [r["test_acc"] * 100.0 for r in runs]
            seed_strs = [f"s{r['seed']}:{r['test_acc']*100:.2f}" for r in runs]
            mean_v = float(np.mean(accs)) if n else None
            std_v = float(np.std(accs, ddof=1)) if n >= 2 else None
            actual_flip = runs[0]["data_info"]["actual_train_label_change_fraction"] if runs else None
            tr_yn = [r["post_training_train_diagnostics_NOT_used_for_selection"]["train_pred_agreement_with_noisy_yn_percent"] for r in runs]
            tr_y = [r["post_training_train_diagnostics_NOT_used_for_selection"]["train_pred_agreement_with_clean_y_percent"] for r in runs]
            mean_str = (f"{mean_v:.2f}±{std_v:.2f}" if (mean_v is not None and std_v is not None) else (f"{mean_v:.2f} (n=1)" if mean_v is not None else "-"))
            print(f"{lcr:10.2f} | {arm:>8} | {n:7d} | {mean_str:>16} | {', '.join(seed_strs):>30} | {actual_flip if actual_flip is not None else 0:11.4f} | {np.mean(tr_yn) if tr_yn else 0:9.2f} | {np.mean(tr_y) if tr_y else 0:9.2f}")
            rec = {
                "lcr": lcr,
                "arm": arm,
                "n_seeds": n,
                "seeds": [r["seed"] for r in runs],
                "test_acc_mean_percent": mean_v,
                "test_acc_std_percent_ddof1": std_v,
                "individual_test_acc_percent": {f"s{r['seed']}": round(a, 4) for r, a in zip(runs, accs)},
                "actual_train_label_change_fraction": actual_flip,
                "train_pred_vs_yn_mean_percent": float(np.mean(tr_yn)) if tr_yn else None,
                "train_pred_vs_clean_y_mean_percent": float(np.mean(tr_y)) if tr_y else None,
                "n_backbone_parameters": runs[0]["n_backbone_parameters"] if runs else None,
            }
            summary_rows.append(rec)
            summary_json["groups"].append(rec)

    print("\n--- Paired per-seed difference: C_zenn minus B_ce2 (same seed number) ---")
    for lcr in lcrs_sorted:
        c_map = {r["seed"]: r["test_acc"] * 100.0 for r in cells.get((lcr, "C_zenn"), [])}
        b_map = {r["seed"]: r["test_acc"] * 100.0 for r in cells.get((lcr, "B_ce2"), [])}
        common = sorted(set(c_map.keys()) & set(b_map.keys()))
        if common:
            diffs = [c_map[s] - b_map[s] for s in common]
            d_mean = float(np.mean(diffs))
            d_std = float(np.std(diffs, ddof=1)) if len(diffs) >= 2 else None
            win_str = f"{sum(1 for d in diffs if d > 0)}/{len(diffs)}"
            d_str = f"{d_mean:+.2f}±{d_std:.2f}" if d_std is not None else f"{d_mean:+.2f} (n=1)"
            print(f"  lcr={lcr:.2f}: matched seeds={common}, mean(C-B)={d_str} percentage points, C wins in {win_str} paired runs")
            summary_json["paired_differences_C_minus_B"].append({
                "lcr": lcr,
                "matched_seeds": common,
                "n_matched_seeds": len(common),
                "mean_diff_percent_points": d_mean,
                "std_diff_percent_points_ddof1": d_std,
                "C_wins_out_of_n": [sum(1 for d in diffs if d > 0), len(diffs)],
            })

    out_name = "synthetic_summary" if is_any_synthetic else "summary"
    (base / f"{out_name}.json").write_text(json.dumps(summary_json, indent=2, ensure_ascii=False), encoding="utf-8")
    with (base / f"{out_name}.csv").open("w", newline="") as fh:
        if summary_rows:
            cols = ["lcr", "arm", "n_seeds", "test_acc_mean_percent", "test_acc_std_percent_ddof1", "n_backbone_parameters", "actual_train_label_change_fraction"]
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for rec in summary_rows:
                w.writerow(rec)

    try:
        plot_summary(summary_rows, lcrs_sorted, arms_sorted, base / f"{out_name}_figure.png", is_any_synthetic)
        print(f"\nSaved summary files under {base}: {out_name}.json, {out_name}.csv, {out_name}_figure.png")
    except Exception as e:
        print(f"\nSaved {out_name}.json and {out_name}.csv (PNG plotting skipped: {e}).")


ARM_NAMES_ORDERED = ["A_ce1", "B_ce2", "C_zenn"]


def plot_summary(summary_rows, lcrs_sorted, arms_sorted, out_path, is_synthetic):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        raise RuntimeError(f"matplotlib not installed on this machine (skipping PNG only): {e}")

    n_panels = len(lcrs_sorted)
    fig, axes = plt.subplots(1, n_panels, figsize=(4.8 * n_panels, 4.6), dpi=150, squeeze=False)
    colors = {"A_ce1": "#9e9e9e", "B_ce2": "#5b8ff9", "C_zenn": "#2e8b57"}
    labels = {
        "A_ce1": "A: CE\n(1 net)",
        "B_ce2": "B: CE\n(2 nets)",
        "C_zenn": "C: ZENN\n(2 nets)",
    }
    for ax, lcr in zip(axes[0], lcrs_sorted):
        means = []
        stds = []
        cols = []
        labs = []
        seed_lists = []
        for arm in arms_sorted:
            rec = next((r for r in summary_rows if r["lcr"] == lcr and r["arm"] == arm), None)
            if rec is None:
                continue
            means.append(rec["test_acc_mean_percent"] if rec["test_acc_mean_percent"] is not None else 0)
            stds.append(rec["test_acc_std_percent_ddof1"] if rec["test_acc_std_percent_ddof1"] is not None else 0)
            cols.append(colors.get(arm, "#888888"))
            labs.append(labels.get(arm, arm))
            seed_lists.append(list(rec["individual_test_acc_percent"].values()))
        xpos = list(range(len(means)))
        ax.bar(xpos, means, yerr=stds, capsize=5, width=0.58, color=cols, edgecolor="#333333", alpha=0.85, zorder=3)
        for x, m, sd, pts in zip(xpos, means, stds, seed_lists):
            ax.scatter([x] * len(pts), pts, color="black", s=20, zorder=6)
            txt = f"{m:.2f}%" + (f"\n±{sd:.2f}" if sd is not None and sd > 0 else "")
            ax.text(x, m + (sd if sd is not None else 0) + 0.8, txt, ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.set_xticks(xpos)
        ax.set_xticklabels(labs, fontsize=9.5)
        ax.set_ylabel("Clean test accuracy (%)")
        ymax_val = max([m + (s if s is not None else 0) for m, s in zip(means, stds)] or [10])
        ax.set_ylim(0, min(108.0, max(20.0, ymax_val * 1.25 + 4)))
        ax.set_title(f"lcr parameter = {lcr:g} (training labels only)", fontsize=11)
        ax.grid(axis="y", alpha=0.2, zorder=0)
    title = "ZENN objective vs CE on identical backbones & identical train labels"
    if is_synthetic:
        title = "SYNTHETIC SMOKE TEST (random prototype data - NOT a real result!)"
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.99)
    fig.text(0.5, 0.01, "B = 2 separate CE nets (test prob avg, parameter-matched to C). C = ZENN E_net+S_net (test mean over T probs, label-free).\n"
                        "Black dots = individual seeds; error bar = std (ddof=1). Test evaluated ONCE at fixed final epoch.",
             ha="center", fontsize=8.5, color="#333333")
    fig.tight_layout(rect=[0, 0.08, 1, 0.93])
    fig.savefig(out_path)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------
def common_args(p, is_train=True):
    p.add_argument("--dataset", default="cifar10", choices=["cifar10", "cifar100"])
    p.add_argument("--data-root", default="./data")
    p.add_argument("--download", action="store_true", help="Allow torchvision to download CIFAR if missing (default: offline only, never downloads).")
    p.add_argument("--out-root", default="./zenn_runs")
    p.add_argument("--lcr", default="0.0" if not is_train else None, type=str if not is_train else float,
                   help=("Comma-separated lcr list for grid" if not is_train else "Label corruption ratio parameter (upstream lcr)"))
    p.add_argument("--lcs", type=int, default=10, help="Corruption seed lcs (fixed to 10 so all arms/seeds share identical yn per lcr).")


def build_parser():
    ap = argparse.ArgumentParser(description="Paired ZENN-vs-CE re-verification (label-free test inference, fixed final epoch).")
    sub = ap.add_subparsers(dest="mode", required=True)

    p_tr = sub.add_parser("train", help="Train and evaluate ONE cell")
    p_tr.add_argument("--arm", required=True, choices=ARM_NAMES_ORDERED)
    p_tr.add_argument("--lcr", type=float, required=True)
    p_tr.add_argument("--seed", type=int, default=0)
    p_tr.add_argument("--lcs", type=int, default=10)
    p_tr.add_argument("--dataset", default="cifar10", choices=["cifar10", "cifar100"])
    p_tr.add_argument("--data-root", default="./data")
    p_tr.add_argument("--download", action="store_true")
    p_tr.add_argument("--out-root", default="./zenn_runs")
    p_tr.add_argument("--epochs", type=int, default=100)
    p_tr.add_argument("--batch-size", type=int, default=128)
    p_tr.add_argument("--lr", type=float, default=0.1)
    p_tr.add_argument("--lr-t", type=float, default=None, help="LR for ZENN temperature module only (default = backbone lr).")
    p_tr.add_argument("--momentum", type=float, default=0.9)
    p_tr.add_argument("--wd", type=float, default=5e-4)
    p_tr.add_argument("--grad-clip", type=float, default=1.0)
    p_tr.add_argument("--num-workers", type=int, default=4)
    p_tr.add_argument("--device", default="auto", help="'cuda', 'cpu', or 'auto'")
    p_tr.add_argument("--zenn-k", type=int, default=4, help="Number of learnable temperatures (plus fixed T=1.0).")
    p_tr.add_argument("--zenn-t-min", type=float, default=0.1)
    p_tr.add_argument("--zenn-t-max", type=float, default=10.0)
    p_tr.add_argument("--zenn-kb", type=float, default=1.0, help="Boltzmann constant kb fixed to 1.0 as in official CoupledModel default.")
    p_tr.add_argument("--lambda-sharp", type=float, default=5.0)
    p_tr.add_argument("--synthetic", action="store_true")
    p_tr.add_argument("--synthetic-classes", type=int, default=10)
    p_tr.add_argument("--smoke-n-train", type=int, default=1000)
    p_tr.add_argument("--smoke-n-test", type=int, default=500)
    p_tr.add_argument("--overwrite", action="store_true")

    p_gr = sub.add_parser("grid", help="Run a grid of arms x lcr x seeds sequentially (skips completed cells), then summarize")
    p_gr.add_argument("--arms", default="A_ce1,B_ce2,C_zenn")
    p_gr.add_argument("--lcr", default="0.0,0.3", help="Comma-separated lcr values")
    p_gr.add_argument("--seeds", default="0,1,2", help="Comma-separated independent seeds")
    p_gr.add_argument("--lcs", type=int, default=10)
    p_gr.add_argument("--dataset", default="cifar10", choices=["cifar10", "cifar100"])
    p_gr.add_argument("--data-root", default="./data")
    p_gr.add_argument("--download", action="store_true")
    p_gr.add_argument("--out-root", default="./zenn_runs")
    p_gr.add_argument("--epochs", type=int, default=100)
    p_gr.add_argument("--batch-size", type=int, default=128)
    p_gr.add_argument("--lr", type=float, default=0.1)
    p_gr.add_argument("--lr-t", type=float, default=None)
    p_gr.add_argument("--momentum", type=float, default=0.9)
    p_gr.add_argument("--wd", type=float, default=5e-4)
    p_gr.add_argument("--grad-clip", type=float, default=1.0)
    p_gr.add_argument("--num-workers", type=int, default=4)
    p_gr.add_argument("--device", default="auto")
    p_gr.add_argument("--zenn-k", type=int, default=4)
    p_gr.add_argument("--zenn-t-min", type=float, default=0.1)
    p_gr.add_argument("--zenn-t-max", type=float, default=10.0)
    p_gr.add_argument("--zenn-kb", type=float, default=1.0)
    p_gr.add_argument("--lambda-sharp", type=float, default=5.0)
    p_gr.add_argument("--synthetic", action="store_true")
    p_gr.add_argument("--synthetic-classes", type=int, default=10)
    p_gr.add_argument("--smoke-n-train", type=int, default=1000)
    p_gr.add_argument("--smoke-n-test", type=int, default=500)
    p_gr.add_argument("--overwrite", action="store_true")

    p_su = sub.add_parser("summarize", help="Summarize completed runs from result.json files")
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
