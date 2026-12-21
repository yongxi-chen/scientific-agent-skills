#!/usr/bin/env python3
"""Clean, label-safe offline evaluation of unmodified upstream MCR² checkpoints (and our CE baseline checkpoints).

Why we NEVER use upstream ``evaluate.py`` or ``cluster.py`` for reported metrics (verified on commit 78d3c45):
1. ``cluster.py`` ``kmeans`` uses ``KMeans`` without importing it (NameError); ``clustering_accuracy`` uses
   ``supervised.*`` and ``linear_sum_assignment`` which are NOT imported in ``cluster.py``; and
   ``sklearn.metrics.cluster.supervised`` no longer exists in modern scikit-learn (1.9.x).
2. ``evaluate.py`` (line ~166–172):
   - reloads train features and, whenever ``'lcr' in params.keys()`` (True even when ``lcr == 0``), calls
     ``tf.corrupt_labels(...)`` so ``train_labels`` are the NOISY train labels ``yn`` (re-drawn on clean targets);
   - clusters ``train_features`` against ``train_labels`` for ``--kmeans`` (train split clustering, not held-out
     test clustering!), and default ``--n 10`` (K=10 even for CIFAR-100 unless manually overridden);
   - loads ``testset = tf.load_trainset(params['data'], test_transforms, train=False)`` WITHOUT ``path=args.data_dir``
     -> silently reads ``./data`` relative to current working directory instead of ``--data_dir``!
3. ``evaluate.py:nearsub`` computes BOTH centered PCA residual distance and uncentered ``TruncatedSVD`` distance,
   PRINTS both (``PCA: ...``, ``SVD: ...``) and ``return acc_svd`` (returns SVD acc, not paper's centered PCA formula).
   Paper Yu et al. 2020 (§3.1 & App B.2) explicitly uses Nearest-Subspace with ``r_j = 30`` principal components
   on clean test classification (classification accuracy ``class_acc``, NOT clustering ACC/NMI).

What this script does (NEVER edits upstream ``.py`` files, NEVER calls ``.cuda()`` hardcoded inside models):
- Loads clean TRAIN and clean TEST images via ``tf.load_trainset(fine_ds, tf.load_transforms("test"), train=..., path=args.data_dir)``
  with ``path=args.data_dir`` passed explicitly to BOTH and ``transform='test'`` (ToTensor only).
  Clean label tensors are ``clone()``d and NEVER passed into ``corrupt``. If ``lcr > 0`` we reconstruct training
  labels ``yn`` on a THROWAWAY dummy container object (copy of clean labels) via unmodified upstream
  ``tf.corrupt_labels(corrupt_mode)`` so the dummy's ``.targets`` becomes ``yn`` while real datasets are untouched.
- Supports upstream arch ``resnet18``, ``resnet18ctrl``, ``resnet18stl``, ``vgg11``, ``resnet10mnist``, ``resnext29_*``
  and our CE baseline trunk ``ce_resnet18_penultimate512`` (512-d avgpool penultimate features, fd=512).
- Reports metrics in two strictly separated dicts:
  (A) ``clustering_vs_clean_test_labels``: Hungarian ACC, arithmetic NMI, ARI of label-free KMeans predictions on
      clean TEST features vs CLEAN test labels, with ``k_target_classes`` matching the chosen label level:
        - fine level: CIFAR-10 -> 10; CIFAR-100 -> **100** (fine-100, NEVER 20 here!);
        - coarse level: CIFAR-100 -> **20** official superclasses (``coarse_is_official=True``; this is also
          the setting of Yu et al. 2020 paper App B.2 Evaluation Details for Table 2 CIFAR-100!);
          CIFAR-10 -> **2** local animal/vehicle groups (``coarse_is_official=False``; local convention only).
      * ``kmeans_test_fit``: KMeans fit on clean test features ONLY (label-free transductive fit).
      * ``kmeans_train_fit_predict_test``: KMeans fit on train features ONLY (label-free fit), ``predict`` on clean test features.
  (B) ``supervised_classification_accuracies_not_clustering``: keys ALL end in ``class_acc`` (LinearSVC, cosine kNN,
      Nearest-Subspace PCA residual ``r_j=30``), where subspaces/classifiers are fit on train features ONLY and
      evaluated on clean test features vs clean test labels. When ``lcr > 0``, noisy-label ``yn`` readouts and
      clean-label oracle readouts are separately named so label usage is explicit.

Examples (A100):
  # CIFAR-100 fine-100 checkpoint evaluated BOTH at fine-100 (K=100 vs clean fine labels) and coarse-20 (K=20 vs official coarse):
  python eval_upstream_ckpt.py --model-dir "$UP_SAVE/sup_..." --mcr2-repo "$UPSTREAM_DIR" \
      --data-dir "$UPSTREAM_DATA_DIR" --device cuda --eval-labels fine --out-dir ./eval_c100_fine
  python eval_upstream_ckpt.py --model-dir "$UP_SAVE/sup_..." --mcr2-repo "$UPSTREAM_DIR" \
      --data-dir "$UPSTREAM_DATA_DIR" --device cuda --eval-labels coarse --out-dir ./eval_c100_coarse

  # From saved features only (reuses features across many readout runs in seconds):
  python eval_upstream_ckpt.py --features-pt ./feats_c100.pt --feat-space z --eval-labels fine --out-dir ./eval_fast

  # CPU smoke with random-init backbone, NO data files / NO internet:
  python eval_upstream_ckpt.py --synthetic --mcr2-repo /path/MCR2 --device cpu --out-dir /tmp/smoke_ev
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
    p.add_argument("--model-dir", default="", help="Run directory containing params.json and checkpoints/model-epochX.pt.")
    p.add_argument("--features-pt", default="", help="Load features directly from .pt (keys z_train/z_test or Zmm_train/Zmm_test + clean fine labels).")
    p.add_argument("--feat-space", choices=["z", "Zmm"], default="z", help="Feature key family for --features-pt ('z' or 'Zmm').")
    p.add_argument("--mcr2-repo", default="", help="Path to unmodified clone of https://github.com/Ma-Lab-Berkeley/MCR2.git (needed for --model-dir and --synthetic).")
    p.add_argument("--data-dir", default="./data/", help="Upstream data root (<dir>/cifar10 and <dir>/cifar100). Passed explicitly to BOTH train and test.")
    p.add_argument("--out-dir", default="./mcr2_a100_artifacts/upstream_eval")
    p.add_argument("--skill-dir", default=None)
    p.add_argument("--device", default="auto", help="'auto'/'cuda'/'cpu' (explicit cuda raises if unavailable).")
    p.add_argument("--epoch", type=int, default=None, help="0-based epoch index (upstream saves model-epoch{e}.pt; default latest epoch).")
    p.add_argument("--data-name", choices=["auto", "cifar10", "cifar100", "cifar100coarse"], default="auto",
                   help="Default auto = params.json 'data' (or .pt dataset). 'cifar100coarse' denotes a flat 20-coarse-class training task.")
    p.add_argument("--train-label-level", choices=["auto", "fine", "coarse"], default="auto",
                   help="Label level used during TRAINING to form supervised/noisy labels. Default auto: coarse for cifar100coarse, fine otherwise.")
    p.add_argument("--readout-label-level", choices=["auto", "fine", "coarse"], default="auto",
                   help="Label level for supervised readout classifiers/subspaces. Default auto = --train-label-level level.")
    p.add_argument("--eval-labels", choices=["auto", "fine", "coarse"], default="auto",
                   help="Clustering label level on clean test: auto -> coarse ONLY for data-name=cifar100coarse, fine (10 on C10 / 100 on C100) otherwise.")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--knn-k", type=int, default=5, help="k for cosine kNN classification (upstream evaluate.py default 5).")
    p.add_argument("--ns-n-comp", type=int, default=30, help="Number of principal components r_j for Nearest-Subspace readout (paper supervised default = 30).")
    p.add_argument("--svm-max-iter", type=int, default=2000)
    p.add_argument("--kmeans-n-init", type=int, default=10, help="Explicit sklearn KMeans n_init (sklearn>=1.4 default 'auto' does only ONE run!).")
    p.add_argument("--km-train-max-samples", type=int, default=0, help="Optional label-free subsample size of train features for KMeans fit (0 = all train features).")
    p.add_argument("--skip-train-fit-kmeans", action="store_true", help="Skip train-features-fit KMeans (only run test-only KMeans + readouts).")
    p.add_argument("--override-lcr", type=float, default=None, help="Optional explicit lcr override for readout labels on --features-pt (default 0 there).")
    p.add_argument("--override-corrupt", default="", help="Optional corrupt mode name ('default', 'noisify_multiclass_symmetric', 'noisify_pairflip', 'asymmetric_noise') for readout.")
    p.add_argument("--override-lcs", type=int, default=None, help="Optional label corruption seed override for readout.")
    p.add_argument("--save-features-pt", default="", help="Save clean extracted features (.pt with fine clean labels + Zmm64) reusable by run_frozen_hier_mm.py.")
    p.add_argument("--synthetic", action="store_true", help="Random-init backbone on random 32x32 tensors (smoke test, needs --mcr2-repo, no downloads).")
    p.add_argument("--max-train", type=int, default=0, help="Cap on train images (0 = all real train images; for --synthetic default 512).")
    p.add_argument("--max-test", type=int, default=0, help="Cap on test images (0 = all real test images; for --synthetic default 256).")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def build_upstream_net_clean(arch: str, fd: int, mcr2_repo: str):
    """Construct backbone WITHOUT upstream ``tf.load_architectures`` hardcoded ``.cuda()``."""
    if mcr2_repo:
        rp = str(Path(mcr2_repo).expanduser().resolve())
        if rp not in sys.path:
            sys.path.insert(0, rp)
    a = arch.lower()
    if a == "resnet18":
        from architectures.resnet_cifar import ResNet18
        return ResNet18(fd)
    if a == "resnet18ctrl":
        from architectures.resnet_cifar import ResNet18Control
        return ResNet18Control(fd)
    if a == "resnet18stl":
        from architectures.resnet_stl import ResNet18STL
        return ResNet18STL(fd)
    if a == "vgg11":
        from architectures.vgg_cifar import VGG11
        return VGG11(fd)
    if a == "resnet10mnist":
        from architectures.resnet_mnist import ResNet10MNIST
        return ResNet10MNIST(fd)
    if a == "ce_resnet18_penultimate512":
        return U.build_ce_penultimate_resnet18(mcr2_repo)
    if a in ("resnext29_2x64d", "resnext29_4x64d", "resnext29_8x64d", "resnext29_32x4d"):
        from architectures import resnext_cifar

        mapping = {
            "resnext29_2x64d": resnext_cifar.ResNeXt29_2x64d,
            "resnext29_4x64d": resnext_cifar.ResNeXt29_4x64d,
            "resnext29_8x64d": resnext_cifar.ResNeXt29_8x64d,
            "resnext29_32x4d": resnext_cifar.ResNeXt29_32x4d,
        }
        return mapping[a](fd)
    raise ValueError(f"Unsupported arch {arch!r} in build_upstream_net_clean")


def load_state_into_net(net, ckpt_path: str):
    import torch

    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    stripped = {k[len("module."):] if k.startswith("module.") else k: v for k, v in sd.items()}
    net.load_state_dict(stripped, strict=True)


def find_latest_epoch(ckpt_dir: Path) -> int:
    eps = []
    for p in ckpt_dir.glob("model-epoch*.pt"):
        tail = p.stem[len("model-epoch"):]
        if tail.isdigit():
            eps.append(int(tail))
    if not eps:
        raise FileNotFoundError(f"No model-epoch*.pt found in {ckpt_dir}")
    return max(eps)


def extract_feats(net, imgs, device, batch_size):
    import torch

    net = net.to(device).eval()
    fs = []
    with torch.no_grad():
        for s in range(0, imgs.shape[0], batch_size):
            xb = imgs[s : s + batch_size].to(device=device, dtype=torch.float32)
            out = net(xb)
            fs.append(out.reshape(out.shape[0], -1).detach().cpu().float())
    return torch.cat(fs, dim=0)


def reconstruct_noisy_train_labels_upsteam(ytr_train_clean, num_classes_label_level: int, lcr: float, corrupt_mode: str, lcs: int, mcr2_repo: str):
    """Return (yn_tensor, method_note): corrupt ONLY clean TRAIN labels on a throwaway copy.

    When ``mcr2_repo`` is given: calls unmodified upstream ``train_func.corrupt_labels(corrupt_mode)`` on a
    THROWAWAY dummy object (so ``yn`` matches the exact numpy protocol of ``train_sup.py``).
    Otherwise (e.g. --features-pt without --mcr2-repo): falls back to skill ``label_noise.corrupt_labels``.
    Clean ``ytr_train_clean`` is never passed into ``corrupt`` and is bitwise asserted unchanged.
    """
    import numpy as np
    import torch

    y_clean_before = torch.as_tensor(ytr_train_clean).clone()
    n_lab = int(y_clean_before.numel())
    if mcr2_repo:
        rp = str(Path(mcr2_repo).expanduser().resolve())
        if rp not in sys.path:
            sys.path.insert(0, rp)
        import train_func as tf

        class _DummyTrainSet:
            def __init__(self, y_clean_list, nc):
                self.targets = list(y_clean_list)  # fresh Python list -> np.asarray copies to a brand-new ndarray
                self.data = np.zeros((len(self.targets), 1), dtype=np.uint8)
                self.num_classes = int(nc)

        dummy = _DummyTrainSet([int(v) for v in y_clean_before.tolist()], num_classes_label_level)
        rng_state = np.random.get_state()
        try:
            corrupted_dummy = tf.corrupt_labels(corrupt_mode)(dummy, float(lcr), int(lcs))
            yn_list = list(corrupted_dummy.targets)
        finally:
            np.random.set_state(rng_state)
        yn = torch.as_tensor(yn_list, dtype=torch.long).clone()
        note = f"unmodified upstream tf.corrupt_labels('{corrupt_mode}')(dummy, lcr={lcr}, seed={lcs}) on throwaway object"
    else:
        U.ensure_skill_path()
        from label_noise import corrupt_labels as skill_corrupt

        skill_mode = {"default": "mcr2_uniform", "noisify_multiclass_symmetric": "symmetric", "noisify_pairflip": "pairflip"}.get(corrupt_mode, "mcr2_uniform")
        yn = skill_corrupt(y_clean_before, mode=skill_mode, rate=float(lcr), num_classes=int(num_classes_label_level), seed=int(lcs)).cpu()
        note = f"skill label_noise.corrupt_labels(mode={skill_mode}, lcr={lcr}, seed={lcs}) (fallback because --mcr2-repo not passed)"

    assert n_lab == int(yn.numel())
    assert torch.equal(torch.as_tensor(ytr_train_clean), y_clean_before), "y_train_clean changed inside reconstruction!"
    return yn, note


def main():
    args = parse_args()
    import numpy as np
    import torch
    from sklearn.cluster import KMeans

    U.ensure_skill_path(args.skill_dir)
    device = torch.device(U.resolve_device(args.device))
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    params = {}
    epoch = -1
    ckpt_path = "<none>"
    tr_sel = None  # indices into FULL train labels aligned with loaded z_train (always set below)

    if args.features_pt:
        blob = torch.load(Path(args.features_pt).expanduser().resolve(), map_location="cpu", weights_only=False)
        ds_key = blob["dataset"]  # 'cifar10' or 'cifar100' (fine labels in y_train_clean / y_test_clean)
        spec_base = U.dataset_spec(ds_key)
        data_name = args.data_name if args.data_name != "auto" else ds_key
        params = {"data": data_name, "source": "pre_saved_features", "feat_space": args.feat_space, "note": blob.get("note_y_fine", "")}
        key_tr, key_te = ("z_train", "z_test") if args.feat_space == "z" else ("Zmm_train", "Zmm_test")
        if key_tr not in blob:
            raise SystemExit(f"Missing feature key {key_tr!r} in {args.features_pt}; keys={sorted(blob.keys())}")
        z_train, z_test = blob[key_tr].float(), blob[key_te].float()
        ytr_f = blob["y_train_clean"].long().clone()  # fine labels
        yte_f = blob["y_test_clean"].long().clone()
        ytr_c = blob.get("y_train_coarse", U.coarse_from_fine(ytr_f, spec_base['fine_to_coarse'])).long().clone()
        yte_c = blob.get("y_test_coarse", U.coarse_from_fine(yte_f, spec_base['fine_to_coarse'])).long().clone()
        fd = int(z_train.shape[1])
        arch = f"pre_saved_features[{args.feat_space}]"
        lcr = float(args.override_lcr) if args.override_lcr is not None else 0.0
        corrupt_mode = args.override_corrupt or "default"
        lcs = int(args.override_lcs) if args.override_lcs is not None else 10
        ckpt_path = args.features_pt
        feat_origin = f"loaded --features-pt {args.features_pt} (feat_space={args.feat_space}); clean labels loaded from .pt"
    elif args.synthetic:
        if not args.mcr2_repo:
            raise SystemExit("--synthetic still needs --mcr2-repo to import upstream architectures (no internet needed).")
        data_name = "cifar10" if args.data_name in ("auto", "cifar10") else "cifar100"
        base_ds_key = "cifar10" if data_name == "cifar10" else "cifar100"
        spec_base = U.dataset_spec(base_ds_key)
        arch = "resnet18"
        fd = 32
        params = {"arch": arch, "fd": fd, "data": data_name, "lcr": 0.2, "corrupt": "default", "lcs": 10, "synthetic": True}
        lcr, corrupt_mode, lcs = 0.2, "default", 10
        ckpt_path = "<synthetic random-init resnet18>"
        net = build_upstream_net_clean(arch, fd, args.mcr2_repo)
        kf = spec_base["num_fine"]
        n_tr = args.max_train if args.max_train > 0 else 512
        n_te = args.max_test if args.max_test > 0 else 256
        g = torch.Generator().manual_seed(args.seed + 77)
        imgs_tr = torch.rand(n_tr, 3, 32, 32, generator=g)
        imgs_te = torch.rand(n_te, 3, 32, 32, generator=g)
        ytr_f = torch.randint(0, kf, (n_tr,), generator=g)
        yte_f = torch.randint(0, kf, (n_te,), generator=g)
        ytr_c = U.coarse_from_fine(ytr_f, spec_base['fine_to_coarse'])
        yte_c = U.coarse_from_fine(yte_f, spec_base['fine_to_coarse'])
        t0 = time.time()
        z_train = extract_feats(net, imgs_tr, device, args.batch_size)
        z_test = extract_feats(net, imgs_te, device, args.batch_size)
        feat_sec = time.time() - t0
        feat_origin = f"synthetic random-init resnet18(fd=32) on random 32x32 images (feat extraction {feat_sec:.2f}s); random labels"
    else:
        if not args.model_dir or not args.mcr2_repo:
            raise SystemExit("Real checkpoint evaluation needs --model-dir and --mcr2-repo (or pass --features-pt / --synthetic).")
        model_dir = Path(args.model_dir).expanduser().resolve()
        params = json.loads((model_dir / "params.json").read_text(encoding="utf-8"))
        arch = params["arch"]
        fd = int(params["fd"])
        data_name = args.data_name if args.data_name != "auto" else params.get("data", "cifar10")
        lcr = float(params.get("lcr", 0.0) or 0.0)
        if args.override_lcr is not None:
            lcr = float(args.override_lcr)
        corrupt_mode = args.override_corrupt or params.get("corrupt", "default")
        lcs = int(args.override_lcs) if args.override_lcs is not None else int(params.get("lcs", 10))
        ckpt_dir = model_dir / "checkpoints"
        epoch = args.epoch if args.epoch is not None else find_latest_epoch(ckpt_dir)
        ckpt_path = str(ckpt_dir / f"model-epoch{epoch}.pt")
        net = build_upstream_net_clean(arch, fd, args.mcr2_repo)
        load_state_into_net(net, ckpt_path)

        rp = str(Path(args.mcr2_repo).expanduser().resolve())
        if rp not in sys.path:
            sys.path.insert(0, rp)
        import train_func as tf

        fine_ds_name = "cifar100" if data_name.startswith("cifar100") else "cifar10"
        base_ds_key = "cifar10" if fine_ds_name == "cifar10" else "cifar100"
        spec_base = U.dataset_spec(base_ds_key)
        t_test = tf.load_transforms("test")
        ds_tr = tf.load_trainset(fine_ds_name, t_test, train=True, path=args.data_dir)
        ds_te = tf.load_trainset(fine_ds_name, t_test, train=False, path=args.data_dir)
        # ds_tr / ds_te are CLEAN here (never passed to corrupt!).
        imgs_tr = torch.from_numpy(np.asarray(ds_tr.data)).permute(0, 3, 1, 2).contiguous().float().div(255.0)
        imgs_te = torch.from_numpy(np.asarray(ds_te.data)).permute(0, 3, 1, 2).contiguous().float().div(255.0)
        ytr_f = torch.as_tensor(np.asarray(ds_tr.targets)).long().clone()
        yte_f = torch.as_tensor(np.asarray(ds_te.targets)).long().clone()
        ytr_list_snapshot = list(ds_tr.targets)
        yte_list_snapshot = list(ds_te.targets)
        # ds_tr.targets for cifar100coarse may be pre-converted to 0..19 if caller loaded cifar100coarse; here we load fine_ds_name explicitly -> 0..99.
        ytr_c = U.coarse_from_fine(ytr_f, spec_base['fine_to_coarse'])
        yte_c = U.coarse_from_fine(yte_f, spec_base['fine_to_coarse'])

        # Save full clean train labels BEFORE any optional subsampling (needed for exact yn reconstruction):
        ytr_f_full_before_sub = ytr_f.clone()
        ytr_c_full_before_sub = ytr_c.clone()
        cap_tr = args.max_train if args.max_train > 0 else 0
        cap_te = args.max_test if args.max_test > 0 else 0
        tr_sel = torch.arange(imgs_tr.shape[0])
        if 0 < cap_tr < imgs_tr.shape[0]:
            g = torch.Generator().manual_seed(args.seed + 555)
            tr_sel = torch.randperm(imgs_tr.shape[0], generator=g)[:cap_tr]
            imgs_tr = imgs_tr[tr_sel]
            ytr_f = ytr_f[tr_sel]
            ytr_c = ytr_c[tr_sel]
        if 0 < cap_te < imgs_te.shape[0]:
            g = torch.Generator().manual_seed(args.seed + 666)
            te_sel = torch.randperm(imgs_te.shape[0], generator=g)[:cap_te]
            imgs_te = imgs_te[te_sel]
            yte_f = yte_f[te_sel]
            yte_c = yte_c[te_sel]
        t0 = time.time()
        z_train = extract_feats(net, imgs_tr, device, args.batch_size)
        z_test = extract_feats(net, imgs_te, device, args.batch_size)
        feat_sec = time.time() - t0
        # Assert clean dataset targets on disk-backed dataset objects were never touched by us:
        assert list(ds_tr.targets) == ytr_list_snapshot, "train dataset targets were modified!"
        assert list(ds_te.targets) == yte_list_snapshot, "test dataset targets were modified!"
        feat_origin = (
            f"checkpoint {ckpt_path} (strict=True load OK); features on clean 32x32 images with transform='test' (ToTensor); "
            f"path={args.data_dir} passed explicitly to BOTH train=True and train=False; feature extraction {feat_sec:.2f}s"
        )

    base_ds_key = "cifar10" if data_name == "cifar10" else "cifar100"
    spec_base = U.dataset_spec(base_ds_key)
    k_fine_classes = spec_base["num_fine"]
    assert ytr_f.shape[0] == z_train.shape[0] and yte_f.shape[0] == z_test.shape[0]
    if tr_sel is None or "ytr_f_full_before_sub" not in locals():
        ytr_f_full_before_sub = ytr_f.clone()
        ytr_c_full_before_sub = ytr_c.clone()
        tr_sel = torch.arange(ytr_f.shape[0])

    # Determine label levels:
    if args.train_label_level != "auto":
        train_level = args.train_label_level
    else:
        train_level = "coarse" if data_name == "cifar100coarse" else "fine"
    if train_level == "coarse" and base_ds_key == "cifar10" and data_name != "cifar100coarse" and args.train_label_level == "auto":
        train_level = "fine"
    ytr_tr_clean = ytr_c if train_level == "coarse" else ytr_f
    k_train_classes = int(spec_base["num_coarse"]) if train_level == "coarse" else int(k_fine_classes)
    train_coarse_is_official = bool(spec_base["coarse_is_official"]) if train_level == "coarse" else None

    if args.readout_label_level != "auto":
        ro_level = args.readout_label_level
    else:
        ro_level = train_level
    ytr_ro_clean = ytr_c if ro_level == "coarse" else ytr_f
    yte_ro_clean = yte_c if ro_level == "coarse" else yte_f
    k_ro_classes = int(spec_base["num_coarse"]) if ro_level == "coarse" else int(k_fine_classes)
    ro_level_desc = (
        f"coarse-{k_ro_classes} ({'official CIFAR-100 superclasses' if base_ds_key == 'cifar100' else 'LOCAL CIFAR-10 animal/vehicle 2 groups -- NOT official! coarse_is_official=False'})"
        if ro_level == "coarse"
        else f"fine-{k_fine_classes} (clean fine labels 0..{k_fine_classes - 1})"
    )

    if args.eval_labels != "auto":
        eval_level = args.eval_labels
    else:
        eval_level = "coarse" if data_name == "cifar100coarse" else "fine"

    if eval_level == "coarse":
        k_eval = int(spec_base["num_coarse"])
        coarse_is_official_clus = bool(spec_base["coarse_is_official"])
        y_test_eval = yte_c
        task_str = (
            f"{base_ds_key} COARSE level: K={k_eval} vs clean {k_eval}-class coarse labels "
            f"(coarse_is_official={coarse_is_official_clus}; NEVER mixed with fine-{k_fine_classes}!"
            + (" Yu et al. 2020 App B.2 CIFAR-100 setting = 20 official superclasses and K=20." if base_ds_key == "cifar100" else " CIFAR-10 has NO official 2-superclass benchmark.") + ")"
        )
    else:
        k_eval = int(k_fine_classes)
        coarse_is_official_clus = None
        y_test_eval = yte_f
        task_str = f"{base_ds_key} FINE level: K={k_eval} vs clean FINE-{k_fine_classes} test labels (0..{k_fine_classes - 1})."

    assert int(y_test_eval.max().item()) < k_eval, f"y_test_eval max {int(y_test_eval.max())} >= k_eval {k_eval}!"

    # (A) Clustering vs clean test labels:
    clus = {
        "task_description": task_str,
        "k_target_classes": k_eval,
        "coarse_is_official": coarse_is_official_clus,
        "coarse_note": spec_base["coarse_note"],
        "metric_kind": "clustering on clean TEST features vs CLEAN test labels: Hungarian ACC (full k_true x k_pred matrix), arithmetic NMI, ARI",
        "test_label_corrupted": False,
    }
    km1 = KMeans(n_clusters=k_eval, n_init=int(args.kmeans_n_init), random_state=int(args.seed))
    pred1 = km1.fit_predict(z_test.numpy())
    m1 = U.cluster_metrics(y_test_eval, pred1, k_true=k_eval, k_pred=k_eval)
    m1.update({"fit_data": f"clean TEST features only (label-free transductive fit, n={z_test.shape[0]})", "labels_used_for_fit": False, "kmeans_n_init": int(args.kmeans_n_init)})
    clus["kmeans_test_fit"] = m1

    if not args.skip_train_fit_kmeans:
        ztr_km = z_train
        if args.km_train_max_samples > 0 and args.km_train_max_samples < z_train.shape[0]:
            gsub = torch.Generator().manual_seed(args.seed + 321)
            ix = torch.randperm(z_train.shape[0], generator=gsub)[: args.km_train_max_samples]
            ztr_km = z_train[ix]
        km2 = KMeans(n_clusters=k_eval, n_init=int(args.kmeans_n_init), random_state=int(args.seed))
        km2.fit(ztr_km.numpy())
        pred2 = km2.predict(z_test.numpy())
        m2 = U.cluster_metrics(y_test_eval, pred2, k_true=k_eval, k_pred=k_eval)
        m2.update({"fit_data": f"train features ONLY (label-free fit, n={ztr_km.shape[0]}), predict on clean test", "labels_used_for_fit": False, "kmeans_n_init": int(args.kmeans_n_init)})
        clus["kmeans_train_fit_predict_test"] = m2

    # (B) Supervised classification accuracies on clean test labels (ALL keys end in class_acc; never NMI!):
    clf_metrics = {
        "warning": "Every number in this section is a CLASSIFIER accuracy on clean test labels (LinearSVC / cosine kNN / Nearest-Subspace PCA), NEVER clustering ACC and NEVER NMI!",
        "label_space": ro_level_desc,
        "k_readout_classes": k_ro_classes,
        "readout_coarse_is_official": bool(spec_base["coarse_is_official"]) if ro_level == "coarse" else None,
        "model_trained_with_lcr_from_params": lcr,
    }

    def compute_readouts(ytr_labels, tag_suffix, label_desc):
        d = {}
        d[f"svm_C1_{tag_suffix}_class_acc"] = U.linear_svm_class_acc(z_train, ytr_labels, z_test, yte_ro_clean, c=1.0, max_iter=args.svm_max_iter, seed=args.seed)
        kp = U.knn_predict_test_labels(z_train, ytr_labels, z_test, k=args.knn_k)
        d[f"cos_knn_k{args.knn_k}_{tag_suffix}_class_acc"] = float((kp == yte_ro_clean).float().mean().item())
        ns_acc, ns_info = U.nearest_subspace_class_acc(z_train, ytr_labels, z_test, yte_ro_clean, num_classes=k_ro_classes, n_comp=args.ns_n_comp)
        d[f"nearsub_rj{args.ns_n_comp}_{tag_suffix}_class_acc"] = ns_acc
        d[f"nearsub_rj{args.ns_n_comp}_subspace_info_{tag_suffix}"] = ns_info
        d[f"labels_used_to_fit_subspaces_and_classifiers_{tag_suffix}"] = label_desc
        return d

    clf_metrics["subspaces_and_classifiers_fit_on_CLEAN_train_labels"] = compute_readouts(
        ytr_ro_clean, "clean_labels", "clean y_train labels at readout label level (clean-label oracle subspace when lcr>0!)"
    )

    if lcr > 0.0:
        # Always reconstruct yn at train_level (the level actually corrupted during training, e.g. 'fine' for
        # --data cifar100), on FULL clean training labels first, THEN slice with tr_sel -> exact alignment.
        ytr_full_for_tr = (ytr_c_full_before_sub if train_level == "coarse" else ytr_f_full_before_sub)
        ytr_tr_clean_sel = (ytr_c if train_level == "coarse" else ytr_f)
        yn_full_tr, yn_method = reconstruct_noisy_train_labels_upsteam(
            ytr_full_for_tr, k_train_classes, lcr, corrupt_mode, lcs, args.mcr2_repo
        )
        yn_tr = yn_full_tr[tr_sel]
        if ro_level == train_level:
            yn_ro = yn_tr
            y_clean_for_ro = ytr_ro_clean
            yn_label_note = (
                f"{yn_method}, on training label level '{train_level}' (== readout label level), "
                f"aligned with z_train rows via tr_sel"
            )
        elif train_level == "fine" and ro_level == "coarse":
            # Coarse readout labels derived from noisy fine labels yn_f: a wrong fine label can still give the
            # right official coarse superclass! Explicitly labelled, never confused with training on coarse yn.
            yn_ro = U.coarse_from_fine(yn_tr, spec_base["fine_to_coarse"])
            y_clean_for_ro = ytr_ro_clean
            yn_label_note = (
                f"mapped coarse_from_fine(yn_{train_level}) from training-noisy fine labels ({yn_method}); "
                f"NOTE: some corrupted fine labels land in the SAME superclass so actual coarse flips are smaller!"
            )
        else:
            yn_ro = None
            y_clean_for_ro = None
            yn_label_note = f"skipped cross-level noisy fit: training noise is on '{train_level}' while readout level is '{ro_level}'"
        if yn_ro is not None:
            assert yn_ro.shape[0] == z_train.shape[0] and y_clean_for_ro.shape[0] == yn_ro.shape[0]
            actual_chg = float((yn_ro != y_clean_for_ro).float().mean().item())
            clf_metrics["subspaces_and_classifiers_fit_on_NOISY_train_labels_yn"] = compute_readouts(
                yn_ro, "noisy_yn", yn_label_note
            )
        else:
            clf_metrics["subspaces_and_classifiers_fit_on_NOISY_train_labels_yn"] = {"skipped_note": yn_label_note}
        clf_metrics["noisy_label_yn_summary"] = {
            "lcr": lcr,
            "corrupt_mode": corrupt_mode,
            "lcs": lcs,
            "actual_train_label_change_fraction": actual_chg,
            "expected_change_note": "When corrupt_mode='default' (=upstream default_corrupt, redraw uniformly 0..K-1 incl original label), expected actual change = lcr*(K-1)/K (e.g. lcr=0.5 -> 0.45 actual flips on K=10; lcr=0.2 -> 0.18 on K=10, 0.196 on K=100). symmetric/noisify_multiclass_symmetric draws off-diagonal from P[i,i]=1-n -> expected change = lcr.",
            "note_table1_reproduction": "Paper Table 1 numbers (CE 90.91..60.37, MCR2 91.16..84.30 at ratios 0.1..0.5) are NEAREST SUBSPACE classification accuracies on clean test labels with r_j=30. Compare them with near_sub class_acc entries here (esp. near-subspace trained via training labels vs clean-label oracle shown separately!), NEVER with clustering NMI.",
        }

    out_obj = {
        "model_dir": args.model_dir or "",
        "checkpoint_or_source": ckpt_path,
        "epoch": int(epoch),
        "arch": arch,
        "fd_features_dim": int(z_train.shape[1]),
        "params_json_or_source_info": params,
        "feature_source": feat_origin,
        "num_train_features": int(z_train.shape[0]),
        "num_test_features": int(z_test.shape[0]),
        "data_dir_passed_to_both_train_and_test": args.data_dir if not (args.features_pt or args.synthetic) else None,
        "train_and_test_labels_never_modified_in_place": True,
        "clustering_vs_clean_test_labels": clus,
        "supervised_classification_accuracies_not_clustering": clf_metrics,
    }
    fname = f"clean_eval_{arch.replace('[','_').replace(']','')}_{data_name}_{eval_level}_epoch{epoch}.json"
    out_path = out_dir / fname
    out_path.write_text(json.dumps(out_obj, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.save_features_pt:
        mm_tr, mm_te, pca_info = U.fit_train_pca_zmm(z_train, z_test, pca_dim=min(64, int(z_train.shape[1]), max(1, int(z_train.shape[0]) - 1)))
        feats_path = Path(args.save_features_pt).expanduser().resolve()
        feats_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "source": "clean_eval_upstream_ckpt.py clean features",
                "dataset": base_ds_key,
                "z_train": z_train,
                "z_test": z_test,
                "Zmm_train": mm_tr,
                "Zmm_test": mm_te,
                "y_train_clean": ytr_f,  # ALWAYS clean FINE labels (0..9 or 0..99), never yn!
                "y_test_clean": yte_f,
                "y_train_coarse": ytr_c,
                "y_test_coarse": yte_c,
                "coarse_is_official": bool(spec_base["coarse_is_official"]),
                "pca_dim": pca_info["pca_dim"],
                "note_y_fine": "y_train_clean/y_test_clean are clean FINE labels (0..9 on cifar10; 0..99 on cifar100), clean even when training used lcr>0.",
            },
            feats_path,
        )
        print(f"已保存干净特征供后续层级 MM 使用: {feats_path}")

    print("\n=================== 干净测试集离线评估结果 ===================")
    print(f"聚类标签层: {task_str} (k_target = {k_eval}, coarse_is_official = {coarse_is_official_clus})")
    print(f"[聚类·干净测试标签] KMeans(测试特征拟合,无标签) -> ACC/NMI/ARI = {m1['acc']:.4f} / {m1['nmi']:.4f} / {m1['ari']:.4f}")
    if not args.skip_train_fit_kmeans and "kmeans_train_fit_predict_test" in clus:
        m2r = clus["kmeans_train_fit_predict_test"]
        print(f"[聚类·干净测试标签] KMeans(训练特征拟合,无标签->预测测试) -> 干净测试 ACC/NMI/ARI = {m2r['acc']:.4f} / {m2r['nmi']:.4f} / {m2r['ari']:.4f}")
    print(f"分类准确率 label space = {ro_level_desc} (以下全是 class_acc,不是聚类 NMI!):")
    cl_clean = clf_metrics["subspaces_and_classifiers_fit_on_CLEAN_train_labels"]
    print(f"  [用干净训练标签拟合] LinearSVC={cl_clean[f'svm_C1_clean_labels_class_acc']:.4f}, cosine kNN-{args.knn_k}={cl_clean[f'cos_knn_k{args.knn_k}_clean_labels_class_acc']:.4f}, NearestSubspace(r_j={args.ns_n_comp})={cl_clean[f'nearsub_rj{args.ns_n_comp}_clean_labels_class_acc']:.4f}")
    if "subspaces_and_classifiers_fit_on_NOISY_train_labels_yn" in clf_metrics:
        cl_noisy = clf_metrics["subspaces_and_classifiers_fit_on_NOISY_train_labels_yn"]
        print(f"  [用受污染训练标签 yn 拟合(实际翻转 {clf_metrics['noisy_label_yn_summary']['actual_train_label_change_fraction']:.4f})] "
              f"LinearSVC={cl_noisy[f'svm_C1_noisy_yn_class_acc']:.4f}, cosine kNN-{args.knn_k}={cl_noisy[f'cos_knn_k{args.knn_k}_noisy_yn_class_acc']:.4f}, "
              f"NearestSubspace(r_j={args.ns_n_comp})={cl_noisy[f'nearsub_rj{args.ns_n_comp}_noisy_yn_class_acc']:.4f}")
    print(f"JSON 已保存: {out_path}", flush=True)


if __name__ == "__main__":
    main()
