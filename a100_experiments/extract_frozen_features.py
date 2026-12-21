#!/usr/bin/env python3
"""Step 1 frozen-feature extraction on A100 GPU (ImageNet-1K ResNet-18 avgpool 512-d -> z512, PCA(64) -> Zmm).

Protocol (Step 1 convention):
- Backbone: ``torchvision.models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)`` (weights sha256
  ``f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`` -- identical to Step 1 luhang-HPU file),
  frozen in eval mode, ``model.fc = nn.Identity()`` so output is ``avgpool`` 512-d feature.
  Why torchvision ResNet-18 and NOT upstream architectures/resnet_cifar.py?
  Upstream pools with hardcoded ``F.avg_pool2d(out, 4)`` (expects 32x32 -> 4x4 map) and ``resnet18`` ends with
  a 512-wide FC projection; Step 1 resized CIFAR to **96x96** which needs ``AdaptiveAvgPool2d(1)`` in torchvision.
- Input transform: resize 32x32 -> 96x96 (bilinear, align_corners=False), ImageNet mean/std normalization
  (0.485, 0.456, 0.406) / (0.229, 0.224, 0.225), then L2-normalize each 512-d vector -> ``z512`` (rows unit norm).
- ``Zmm``: label-free PCA(64) fitted **ONLY on train50k ``z512``** (mean and basis from z_train, NEVER using any
  labels or test features), projected then row-L2-normalized (d=64). Reference explained variance ratio sum
  from Step 1: C100 ``0.63775``, C10 ``0.67125``.

Metrics hygiene:
- Clustering baselines (``test_kmeans_on_Zmm``, ``test_kmeans_on_z512``) run KMeans with K = **fine class count**
  (10 for CIFAR-10 fine-10, **100** for CIFAR-100 fine-100 -- NEVER 20 here!) on test feature vectors and score
  Hungarian ACC/NMI/ARI against **clean test fine labels**.
- Supervised readouts (``supervised_readout_reference_not_clustering``) use kNN / LinearSVC trained on clean
  ``y_train_clean`` and scored on clean ``y_test_clean``: these are CLASSIFICATION accuracies, never clustering NMI.

Smoke-test without dataset/weights download (works on CPU too):
  python extract_frozen_features.py --synthetic --device cpu --max-train 512 --max-test 256 --batch-size 64 --out-dir /tmp/smoke_feat
Real A100 run:
  python extract_frozen_features.py --dataset cifar100 --data-root "$SKILL_DATA_DIR" --device cuda --out-dir /path/out
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import mcr2_utils as U  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=["cifar10", "cifar100"], default="cifar100", help="CIFAR-100 is fine-100 task; coarse-20 is NOT this.")
    p.add_argument("--data-root", default="", help="Skill-format data root (contains cifar-10-batches-py or cifar-100-python).")
    p.add_argument("--out-dir", default="./mcr2_a100_artifacts/features", help="Output directory for .pt features and summary JSON.")
    p.add_argument("--skill-dir", default=None, help="Optional override path to skills/zentropy-mcr2 (or its scripts dir).")
    p.add_argument("--device", default="auto", help="auto / cuda / cuda:0 / cpu (explicit 'cuda' fails loudly if unavailable).")
    p.add_argument("--img-size", type=int, default=96, help="Resize side length for Step 1 frozen protocol (default 96).")
    p.add_argument("--pca-dim", type=int, default=64, help="PCA output dimension d for Zmm (default 64).")
    p.add_argument("--batch-size", type=int, default=256, help="Inference batch size on GPU (default 256).")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--kmeans-n-init", type=int, default=10, help="Explicit n_init for sklearn KMeans (modern sklearn default 'auto' is only 1 run!).")
    p.add_argument("--synthetic", action="store_true", help="Use synthetic class-blob images and untrained ResNet-18 (weights=None), zero downloads.")
    p.add_argument("--max-train", type=int, default=0, help="Truncate train samples (0 = full 50000; for synthetic default cap if >0 else 512).")
    p.add_argument("--max-test", type=int, default=0, help="Truncate test samples (0 = full 10000; for synthetic default cap if >0 else 256).")
    p.add_argument("--weights-path", default="", help="Optional local .pth path to resnet18-f37072fd.pth (else torchvision default cache/download).")
    p.add_argument("--skip-supervised-ref", action="store_true", help="Skip kNN/SVM supervised classification reference (faster).")
    return p.parse_args()


def make_synthetic_images(n: int, k_fine: int, seed: int, fine_to_coarse):
    import torch

    g = torch.Generator(device="cpu").manual_seed(int(seed))
    # Structured class templates in 3x32x32 with varying spatial position/frequency per class.
    coords = torch.linspace(0, 6.28, 32)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    templates = torch.zeros(k_fine, 3, 32, 32)
    for c in range(k_fine):
        ang = 2.0 * 3.14159265 * (c / max(k_fine, 1))
        blob = torch.exp(-((xx - 16.0 - 7.0 * torch.tensor(ang).cos()) ** 2 + (yy - 16.0 - 7.0 * torch.tensor(ang).sin()) ** 2) / (8.0 + (c % 5)))
        for ch in range(3):
            templates[c, ch] = blob * (0.4 + 0.2 * ch + 0.1 * ((c + ch) % 4))
    labels = torch.randint(0, k_fine, (n,), generator=g)
    noise = 0.15 * torch.randn(n, 3, 32, 32, generator=g)
    imgs = (templates[labels] + noise).clamp(0.0, 1.0).float()
    import torch as _t

    lut = _t.tensor(list(fine_to_coarse), dtype=torch.long)
    coarse = lut[labels]
    return imgs, labels, coarse


def extract_dataset_features(args, spec):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision.models import ResNet18_Weights, resnet18

    device = torch.device(U.resolve_device(args.device))
    k_fine = spec["num_fine"]

    if args.synthetic:
        n_tr = args.max_train if args.max_train > 0 else 512
        n_te = args.max_test if args.max_test > 0 else 256
        imgs_tr, ytr, yc_tr = make_synthetic_images(n_tr, k_fine, args.seed + 101, spec["fine_to_coarse"])
        imgs_te, yte, yc_te = make_synthetic_images(n_te, k_fine, args.seed + 202, spec["fine_to_coarse"])
        print(f"[synthetic] train={n_tr}, test={n_te}, fine classes={k_fine} (weights=None, no internet)", flush=True)
        model = resnet18(weights=None)
        model.fc = nn.Identity()
    else:
        if not args.data_root:
            raise SystemExit("--data-root is required unless --synthetic is passed")
        U.ensure_skill_path(args.skill_dir)
        from train_model import load_dataset

        print(f"Loading real CIFAR via skill offline load_dataset(download=False) from {args.data_root} ...", flush=True)
        imgs_tr, ytr, yc_tr = load_dataset(args.dataset, args.data_root, train=True, download=False, normalize=False)
        imgs_te, yte, yc_te = load_dataset(args.dataset, args.data_root, train=False, download=False, normalize=False)
        if args.max_train > 0:
            imgs_tr, ytr, yc_tr = imgs_tr[: args.max_train], ytr[: args.max_train], yc_tr[: args.max_train]
        if args.max_test > 0:
            imgs_te, yte, yc_te = imgs_te[: args.max_test], yte[: args.max_test], yc_te[: args.max_test]
        assert ytr.dtype == torch.long or ytr.dtype == torch.int64, ytr.dtype
        ytr = ytr.long()
        yte = yte.long()
        print(f"Loaded train imgs {tuple(imgs_tr.shape)} range [{float(imgs_tr.min()):.3f},{float(imgs_tr.max()):.3f}], "
              f"test {tuple(imgs_te.shape)}, fine classes in test={len(set(yte.tolist()))}", flush=True)
        if args.weights_path:
            model = resnet18(weights=None)
            sd = torch.load(args.weights_path, map_location="cpu", weights_only=True)
            model.load_state_dict(sd)
        else:
            model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        model.fc = nn.Identity()

    model = model.to(device).eval()
    model.requires_grad_(False)
    mean_t = torch.tensor(U.IMAGENET_MEAN, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(U.IMAGENET_STD, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    # Probe feature dimension once (torchvision ResNet-18 avgpool is 512-d for any spatial size).
    with torch.no_grad():
        probe = torch.zeros(1, 3, args.img_size, args.img_size, device=device)
        feat_dim = int(model(probe).reshape(1, -1).shape[1])
    assert feat_dim == 512, f"expected 512-d avgpool features, got {feat_dim}"

    from torchvision.transforms import InterpolationMode
    from torchvision.transforms import functional as TVF

    def run_pass(imgs):
        feats = []
        with torch.no_grad():
            for s in range(0, imgs.shape[0], args.batch_size):
                xb = imgs[s : s + args.batch_size].to(device=device, dtype=torch.float32)
                xb = TVF.resize(xb, size=[args.img_size, args.img_size], interpolation=InterpolationMode.BILINEAR, antialias=True)
                xb = (xb - mean_t) / std_t
                f = model(xb).reshape(xb.shape[0], -1)
                f = F.normalize(f, p=2, dim=1)
                feats.append(f.detach().cpu())
        z = torch.cat(feats, dim=0)
        assert z.shape[1] == feat_dim
        return z.float()

    t0 = time.time()
    z_train = run_pass(imgs_tr)
    z_test = run_pass(imgs_te)
    extract_sec = time.time() - t0
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"Extracted unit-norm avgpool features z_train {tuple(z_train.shape)}, z_test {tuple(z_test.shape)} in {extract_sec:.2f}s", flush=True)

    # Train-only label-free PCA (projection onto top principal components of TRAIN z512).
    mm_tr, mm_te, pca_info = U.fit_train_pca_zmm(z_train, z_test, pca_dim=args.pca_dim)
    print(f"Train-only PCA(d={pca_info['pca_dim']}) explained variance ratio sum = {pca_info['pca_evr_sum']:.6f}", flush=True)
    return z_train, z_test, mm_tr, mm_te, ytr, yte, yc_tr.long(), yc_te.long(), pca_info, extract_sec, device.type


def run_baselines(args, spec, z_train, z_test, mm_tr, mm_te, ytr, yte):
    from sklearn.cluster import KMeans

    k_fine = spec["num_fine"]  # fine-10 or fine-100! Never CIFAR-100 coarse-20 here.
    results = {}
    for tag, ztr_np, zte_np in [
        ("test_kmeans_on_Zmm", mm_tr.numpy(), mm_te.numpy()),
        ("test_kmeans_on_z512", z_train.numpy(), z_test.numpy()),
    ]:
        km = KMeans(n_clusters=k_fine, n_init=int(args.kmeans_n_init), random_state=int(args.seed))
        km.fit(zte_np)  # label-free fit on test features ONLY (no labels argument to fit!)
        pred = km.labels_
        m = U.cluster_metrics(yte, pred, k_true=k_fine, k_pred=k_fine)
        m.update({"k": k_fine, "fit_data": "test_features_only", "labels_used_for_fit": False, "kmeans_n_init": int(args.kmeans_n_init)})
        results[tag] = m

    results["metric_kind"] = "clustering (Hungarian ACC, arithmetic NMI, ARI) vs clean y_test, fine level K=num_fine"
    sup_ref = {}
    if not args.skip_supervised_ref:
        knn_pred = U.knn_predict_test_labels(z_train, ytr, z_test, k=10)
        knn_acc = float((knn_pred == yte).float().mean().item())
        svm_acc = U.linear_svm_class_acc(z_train, ytr, z_test, yte)
        sup_ref = {
            "metric_kind": "supervised_classification_accuracy (NOT clustering ACC/NMI)",
            "knn10_cos_clean_train_labels_class_acc": knn_acc,
            "linear_svm_clean_train_labels_class_acc": svm_acc,
            "step1_reference_if_full_real_features": (
                "For full 50000 train + 10000 test frozen z512 on CIFAR-10, Step 1 reported kNN-10=0.8133, LinearSVC=0.8348. "
                "Subsampled (--max-train) or synthetic runs are NOT expected to match these."
            ),
        }
    return results, sup_ref


def main():
    args = parse_args()
    U.ensure_skill_path(args.skill_dir)
    spec = U.dataset_spec(args.dataset)
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    res = extract_dataset_features(args, spec)
    z_train, z_test, mm_tr, mm_te, ytr, yte, yc_tr, yc_te, pca_info, extract_sec, dev_type = res
    evr_sum = pca_info["pca_evr_sum"]
    clus_res, sup_ref = run_baselines(args, spec, z_train, z_test, mm_tr, mm_te, ytr, yte)

    prefix = "synthetic_" if args.synthetic else ""
    pt_path = out_dir / f"{prefix}frozen_{args.dataset}.pt"
    import torch

    torch.save(
        {
            "dataset": args.dataset,
            "synthetic": bool(args.synthetic),
            "z_train": z_train,  # (N_train, 512) unit norm
            "z_test": z_test,    # (N_test, 512) unit norm
            "Zmm_train": mm_tr,  # (N_train, d_pca) train-only PCA projection + L2 (rows)
            "Zmm_test": mm_te,
            "pca_dim": int(pca_info["pca_dim"]),
            "pca_mean": pca_info["pca_mean"],
            "pca_components": pca_info["pca_components"],
            "pca_evr_sum": float(pca_info["pca_evr_sum"]),
            "pca_fit_spec": pca_info["pca_fit_spec"],
            "y_train_clean": ytr.long(),
            "y_test_clean": yte.long(),
            "y_train_coarse": yc_tr.long(),
            "y_test_coarse": yc_te.long(),
            "coarse_is_official": bool(spec["coarse_is_official"]),
            "fine_to_coarse": list(spec["fine_to_coarse"]),
            "protocol": {
                "backbone": "synthetic torchvision resnet18(weights=None)" if args.synthetic else "torchvision resnet18 ImageNet-1K IMAGENET1K_V1 avgpool",
                "img_size": int(args.img_size),
                "preprocess": f"torchvision Resize bilinear antialias=True to {args.img_size}x{args.img_size} + ImageNet mean/std + row L2 norm",
                "max_train": int(z_train.shape[0]),
                "max_test": int(z_test.shape[0]),
                "device_used": dev_type,
                "extract_seconds": extract_sec,
            },
        },
        pt_path,
    )

    ref_evr = {"cifar10": 0.67125, "cifar100": 0.63775}[args.dataset]
    step1_anchor = {
        "Zmm_label_free_KMeans_C10_ACC_NMI_ARI": "0.4906/0.4511/0.3182 (Step 1 full real features, not guaranteed for different seed)",
        "Zmm_label_free_KMeans_C100_ACC_NMI_ARI": "0.3012/0.4843/0.1655 (Step 1 full real features)",
        "z512_label_free_KMeans_C100_ACC": 0.3083,
        "reference_evr_sum_full_z512_pca64": ref_evr,
    }
    summary = {
        "synthetic": bool(args.synthetic),
        "dataset": args.dataset,
        "task_level": "fine-10" if args.dataset == "cifar10" else "fine-100 (CIFAR-100 100 fine classes; NOT flat coarse-20 task and NOT official-superclass target)",
        "coarse_is_official": bool(spec["coarse_is_official"]),
        "coarse_note": spec["coarse_note"],
        "evr_sum": evr_sum,
        "pt_path": str(pt_path),
        "clustering": clus_res,
        "supervised_reference_not_clustering": sup_ref,
        "step1_anchors_for_reference_only": step1_anchor,
    }
    js_path = out_dir / f"{prefix}frozen_{args.dataset}_summary.json"
    js_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n==================== 特征提取与自检完成 ====================")
    print(f"保存特征文件: {pt_path}")
    print(f"PCA EVR sum = {evr_sum:.5f} (Step 1 完整真实特征参考值: {ref_evr:.5f}；只有完整 50000 真实 z512 才应贴近该值)")
    print(f"Zmm 测试集 KMeans(K={spec['num_fine']}) vs 干净测试细类标签: {clus_res['test_kmeans_on_Zmm']}")
    if sup_ref:
        print(f"有监督分类参考(非聚类 NMI!): kNN-10 class_acc={sup_ref['knn10_cos_clean_train_labels_class_acc']:.4f}, "
              f"LinearSVC class_acc={sup_ref['linear_svm_clean_train_labels_class_acc']:.4f}")
    print(f"摘要 JSON: {js_path}", flush=True)


if __name__ == "__main__":
    main()
