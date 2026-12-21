#!/usr/bin/env python3
"""Cross-entropy (CE) baseline trainer for label-corruption comparison (PAPER Table 1 CE row counterpart).

Why this external script exists (and upstream files are NEVER modified):
- Unmodified upstream ``train_sup.py`` at commit 78d3c45 ONLY trains with ``MaximalCodingRateReduction``
  (there is NO ``--loss ce`` switch and no ``train_ce.py`` in that commit!). Yet paper Yu et al. 2020 Table 1
  compares CE training vs MCR2 training on CIFAR-10 with train-label corruption ratios 0.1..0.5
  (CE: 90.91, 86.12, 79.15, 72.45, 60.37% ; MCR2: 91.16, 89.70, 88.18, 86.66, 84.30%).
- Paper App B.2 ("Cross-entropy training details") gives CE model settings:
  ResNet-18 (residual layer widths [64,128,256,512]), last linear layer output dim = 10, learned representation
  taken from the **second last layer (penultimate avgpool features, 512-d)**; SGD lr=0.1, momentum=0.9, wd=5e-4,
  400 epochs, MultiStepLR decay by 10 every 150 epochs; augmentations RandomCrop + RandomHorizontalFlip
  (upstream ``load_transforms("default")`` = RandomCrop(32, padding=8) + RandomHorizontalFlip + ToTensor).
- Because Section 3.1 ALSO says "By applying exact the same training parameters, MCR2 is significantly more
  robust than CE" (MCR2 README commands use --bs 1000 --lr 0.01 --epo 500 -> decay at 200, 400 from MultiStepLR
  [200,400,600]), we provide TWO presets (flag ``--schedule-preset``) and RECORD the exact schedule in params.json:
  * ``paper_ce`` (default, App B.2 literal CE paragraph): bs=1000, lr=0.1, epochs=400, milestones=[150,300], wd=5e-4, mom=0.9.
  * ``same_as_mcr2`` (§3.1 "same training parameters" alignment): bs=1000, lr=0.01, epochs=500, milestones=[200,400], wd=5e-4, mom=0.9.
  Never mix numbers from one preset with the other silently -- state which preset you ran!

Label corruption & evaluation hygiene:
- Corrupts ONLY ``trainset.targets`` (via unmodified upstream ``tf.corrupt_labels(corrupt_mode)`` on train dataset
  object in memory, or on a dummy when ``--synthetic``). ``y_train_clean`` snapshot is kept on CPU untouched.
- ``y_test`` is NEVER loaded into training loop and NEVER corrupted; clean test features + clean test labels
  are evaluated by our clean ``eval_upstream_ckpt.py`` (KMeans clustering on clean test features vs clean test
  labels, and Nearest-Subspace r_j=30 / LinearSVC / kNN classification accuracies explicitly named ``class_acc``).
- Checkpoints saved as ``model_dir/checkpoints/model-epoch{e}.pt`` with ``{"state_dict": trunk_state}`` plus
  ``params.json`` with ``arch="ce_resnet18_penultimate512"`` and ``fd=512``, so the SAME ``eval_upstream_ckpt.py``
  can evaluate both CE checkpoints and unmodified upstream ``train_sup.py`` checkpoints identically!

A100 usage:
  python train_ce_gpu.py --mcr2-repo "$UPSTREAM_DIR" --data-dir "$UPSTREAM_DATA_DIR" \
      --device cuda --data cifar10 --lcr 0.3 --corrupt default --schedule-preset paper_ce \
      --out-root ./ce_runs

Local offline CPU smoke (synthetic data object with same fields as torchvision CIFAR):
  python train_ce_gpu.py --synthetic --mcr2-repo /tmp/MCR2 --data cifar10 --lcr 0.4 --device cpu \
      --epo 1 --bs 32 --milestones "" --eval-batch-size 64 --num-workers 0 --out-root /tmp/smoke_ce --run-name test_ce
"""

from __future__ import annotations

import argparse
import json
import subprocess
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
    p.add_argument("--mcr2-repo", required=True, help="Path to unmodified Ma-Lab-Berkeley/MCR2 clone (needed for architectures/transforms/corrupt).")
    p.add_argument("--data-dir", default="./data/", help="Upstream data dir (<dir>/cifar10 and <dir>/cifar100). Passed explicitly as path=... to load_trainset.")
    p.add_argument("--out-root", default="./mcr2_a100_artifacts/ce_runs", help="Base output folder; model_dir is created inside it.")
    p.add_argument("--run-name", default="", help="Explicit model_dir folder name under --out-root (default descriptive auto name).")
    p.add_argument("--device", default="cuda", help="'cuda' (default: A100 GPU), 'cpu', or 'auto' (auto falls back to CPU if no CUDA).")
    p.add_argument("--skill-dir", default=None)
    p.add_argument("--data", choices=["cifar10", "cifar100", "cifar100coarse"], default="cifar10")
    p.add_argument("--transform", default="default", help="Upstream load_transforms name for train (default 'default' = RandomCrop(32,pad=8)+Flip+ToTensor).")
    p.add_argument("--lcr", type=float, default=0.0, help="Label corruption ratio applied to TRAIN labels ONLY.")
    p.add_argument("--corrupt", default="default", help="Upstream corrupt mode: 'default', 'noisify_multiclass_symmetric', 'noisify_pairflip', 'asymmetric_noise'.")
    p.add_argument("--lcs", type=int, default=10, help="Label corruption seed (upstream default 10).")

    p.add_argument("--schedule-preset", choices=["paper_ce", "same_as_mcr2", "custom"], default="paper_ce")
    p.add_argument("--bs", type=int, default=0, help="Batch size override (0 = use preset value).")
    p.add_argument("--epo", type=int, default=0, help="Epochs override (0 = use preset value).")
    p.add_argument("--lr", type=float, default=0.0, help="Initial learning rate override (0.0 = use preset value).")
    p.add_argument("--wd", type=float, default=5e-4)
    p.add_argument("--mom", type=float, default=0.9)
    p.add_argument("--milestones", default="", help="Comma-separated LR decay epochs override (e.g. '150,300'); '' (default) = preset milestones; 'none' = no LR decay.")
    p.add_argument("--save-every", type=int, default=10, help="Save model-epoch{e}.pt every N epochs PLUS always save last epoch (0 = only last epoch; saves disk!).")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--eval-batch-size", type=int, default=256)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--synthetic", action="store_true", help="Use tiny in-memory PIL-backed CIFAR-like dataset for offline CPU smoke (no downloads).")
    p.add_argument("--smoke-n-train", type=int, default=256)
    p.add_argument("--smoke-n-test", type=int, default=120)
    p.add_argument("--skip-post-eval", action="store_true", help="Do not automatically run clean eval_upstream_ckpt.py after training.")
    p.add_argument("--eval-fine-and-coarse", action="store_true", help="Run clean eval_upstream_ckpt.py twice: --eval-labels fine and --eval-labels coarse.")
    return p.parse_args()


def make_synthetic_dataset_class():
    import numpy as np
    import torch
    from PIL import Image

    class SyntheticCIFARLike(torch.utils.data.Dataset):
        """Same attributes upstream training/eval touches: .data (N,32,32,3 uint8), .targets (list), .num_classes."""

        def __init__(self, n, num_fine, seed, transform=None):
            g = torch.Generator().manual_seed(int(seed))
            self.data = torch.randint(0, 256, (int(n), 32, 32, 3), generator=g, dtype=torch.uint8).numpy()
            self.targets = torch.randint(0, int(num_fine), (int(n),), generator=g).tolist()
            self.num_classes = int(num_fine)
            self.transform = transform

        def __len__(self):
            return int(self.data.shape[0])

        def __getitem__(self, i):
            img = Image.fromarray(self.data[i])
            if self.transform is not None:
                img = self.transform(img)
            return img, self.targets[i]

    return SyntheticCIFARLike


def main():
    args = parse_args()
    import numpy as np
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader

    torch.manual_seed(int(args.seed))
    np.random.seed(int(args.seed))
    device = torch.device(U.resolve_device(args.device))
    spec = U.dataset_spec("cifar10" if args.data == "cifar10" else "cifar100")

    presets = {
        "paper_ce": {"bs": 1000, "epo": 400, "lr": 0.1, "milestones": [150, 300]},
        "same_as_mcr2": {"bs": 1000, "epo": 500, "lr": 0.01, "milestones": [200, 400]},
        "custom": {"bs": 256, "epo": 50, "lr": 0.01, "milestones": [30]},
    }
    pr = presets[args.schedule_preset]
    bs = int(args.bs) if args.bs > 0 else pr["bs"]
    epo = int(args.epo) if args.epo > 0 else pr["epo"]
    lr = float(args.lr) if args.lr > 0 else pr["lr"]
    if args.milestones.strip().lower() == "none":
        milestones = []
    elif args.milestones.strip():
        milestones = [int(s) for s in args.milestones.split(",") if s.strip()]
    else:
        milestones = list(pr["milestones"])

    out_root = Path(args.out_root).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    run_name = args.run_name or (
        f"ce_resnet18_pen512_{args.data}_{args.transform}_"
        f"epo{epo}_bs{bs}_lr{lr}_ms{'-'.join(map(str, milestones))}_cr{args.corrupt}_lcr{args.lcr}_lcs{args.lcs}_s{args.seed}"
    )
    model_dir = out_root / run_name
    ckpt_dir = model_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    rp = str(Path(args.mcr2_repo).expanduser().resolve())
    if not (Path(rp) / "train_func.py").is_file():
        raise SystemExit(f"--mcr2-repo {rp} does not contain train_func.py (point to unmodified MCR2 repo clone).")
    if rp not in sys.path:
        sys.path.insert(0, rp)
    import train_func as tf

    t_train = tf.load_transforms(args.transform)
    if args.synthetic:
        DS = make_synthetic_dataset_class()
        k_synth_classes = 20 if args.data == "cifar100coarse" else spec["num_fine"]
        trainset = DS(args.smoke_n_train, k_synth_classes, args.seed + 101, transform=t_train)
        testset = DS(args.smoke_n_test, k_synth_classes, args.seed + 202, transform=tf.load_transforms("test"))
        data_desc = f"synthetic PIL-backed CIFAR-like dataset (train {len(trainset)}, test {len(testset)}, num_classes={k_synth_classes})"
    else:
        trainset = tf.load_trainset(args.data, t_train, train=True, path=args.data_dir)
        testset = tf.load_trainset(args.data, tf.load_transforms("test"), train=False, path=args.data_dir)
        data_desc = f"real {args.data} via unmodified tf.load_trainset(..., path='{args.data_dir}')"

    # Clean training labels in the label space fed to training (fine 0..K-1 for cifar10/cifar100; coarse 0..19 for cifar100coarse):
    ytr_clean_snapshot = torch.as_tensor(np.asarray(trainset.targets)).long().clone()
    k_train_labels = int(getattr(trainset, "num_classes", int(ytr_clean_snapshot.max().item()) + 1))
    yte_clean_snapshot = torch.as_tensor(np.asarray(testset.targets)).long().clone()

    # Corrupt ONLY training labels via unmodified upstream corrupt_labels on trainset object (train only!).
    trainset = tf.corrupt_labels(args.corrupt)(trainset, float(args.lcr), int(args.lcs))
    yn_train = torch.as_tensor(np.asarray(trainset.targets)).long().clone()
    assert len(trainset.targets) == len(ytr_clean_snapshot)
    actual_chg = float((yn_train != ytr_clean_snapshot).float().mean().item())
    print(f"[CE baseline] Train label noise: corrupt={args.corrupt}, lcr={args.lcr}, lcs={args.lcs} -> measured actual train label change = {actual_chg:.4f}", flush=True)

    trainloader = DataLoader(trainset, batch_size=bs, shuffle=True, drop_last=True, num_workers=args.num_workers, pin_memory=(device.type == "cuda"))

    trunk = U.build_ce_penultimate_resnet18(args.mcr2_repo).to(device)  # 512-d penultimate avgpool features, no .cuda() inside forward
    head = nn.Linear(512, k_train_labels).to(device)
    params_list = list(trunk.parameters()) + list(head.parameters())
    opt = torch.optim.SGD(params_list, lr=lr, momentum=args.mom, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=milestones, gamma=0.1) if milestones else None

    # Write params.json compatible with our clean offline evaluator:
    params_json = {
        "arch": "ce_resnet18_penultimate512",
        "fd": 512,
        "data": args.data,
        "lcr": float(args.lcr),
        "corrupt": args.corrupt,
        "lcs": int(args.lcs),
        "lr": float(lr),
        "bs": int(bs),
        "epo": int(epo),
        "wd": float(args.wd),
        "mom": float(args.mom),
        "milestones": milestones,
        "transform": args.transform,
        "trainer": "external clean CE baseline (a100_experiments/train_ce_gpu.py); NOT an upstream repo script (upstream train_sup.py has only MCR2 loss)",
        "schedule_preset": args.schedule_preset,
        "representation": "second last layer penultimate avgpool 512-d (paper App B.2 CE details); Linear(512, num_train_labels) classifier head trained with CE on noisy train labels yn",
        "data_description": data_desc,
        "actual_train_label_change_rate": actual_chg,
        "test_labels_clean_and_never_used_in_training": True,
    }
    (model_dir / "params.json").write_text(json.dumps(params_json, indent=2, ensure_ascii=False), encoding="utf-8")

    t_all0 = time.time()
    last_ckpt_path = ckpt_dir / f"model-epoch{epo - 1}.pt"
    for epoch in range(epo):
        t0 = time.time()
        trunk.train()
        head.train()
        loss_sum, correct_clean_clf, n_seen = 0.0, 0, 0
        for xb, yb in trainloader:
            # Note: DataLoader returns trainset.targets[i] which ARE yn (already corrupted)! Never re-corrupt per batch.
            xb = xb.to(device=device, dtype=torch.float32, non_blocking=True)
            yb_yn = yb.to(device=device, dtype=torch.long, non_blocking=True)
            feats = trunk(xb)
            logits = head(feats)
            loss = nn.functional.cross_entropy(logits, yb_yn)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += float(loss.item()) * int(yb_yn.numel())
            n_seen += int(yb_yn.numel())
        if sched is not None:
            sched.step()

        is_last = epoch == epo - 1
        should_save = is_last or (args.save_every > 0 and (epoch + 1) % args.save_every == 0)
        if should_save:
            torch.save(
                {"state_dict": {k: v.detach().cpu() for k, v in trunk.state_dict().items()},
                 "head_state_dict": {k: v.detach().cpu() for k, v in head.state_dict().items()}},
                ckpt_dir / f"model-epoch{epoch}.pt",
            )
        print(f"Epoch {epoch + 1:03d}/{epo} | CE loss on yn = {loss_sum / max(1, n_seen):.4f} | time = {time.time() - t0:.2f}s | lr = {opt.param_groups[0]['lr']:.6f}", flush=True)

    print(f"Training done in {(time.time() - t_all0) / 60:.2f} min. Saved model_dir = {model_dir}", flush=True)
    assert torch.equal(torch.as_tensor(np.asarray(testset.targets)).long(), yte_clean_snapshot), "clean test labels were modified during training!"

    if not args.skip_post_eval:
        if args.synthetic:
            # Evaluate checkpoint-free freshly loaded clean TRAIN (test transform) and clean TEST (test transform) IN-PROCESS.
            # Fresh DS objects carry clean labels; corrupted trainset was never passed to corrupt on test / clean clone.
            t_test = tf.load_transforms("test")
            DS = make_synthetic_dataset_class()
            k_synth_classes = 20 if args.data == "cifar100coarse" else spec["num_fine"]
            clean_tr_set = DS(args.smoke_n_train, k_synth_classes, args.seed + 101, transform=t_test)
            clean_te_set = DS(args.smoke_n_test, k_synth_classes, args.seed + 202, transform=t_test)
            assert list(clean_tr_set.targets) == list(ytr_clean_snapshot), "clean synthetic train labels mismatch snapshot!"
            assert torch.equal(torch.as_tensor(clean_te_set.targets).long(), yte_clean_snapshot)

            trunk.eval()
            zs_tr, zs_te = [], []
            with torch.no_grad():
                l_tr = DataLoader(clean_tr_set, batch_size=args.eval_batch_size, shuffle=False, num_workers=0)
                l_te = DataLoader(clean_te_set, batch_size=args.eval_batch_size, shuffle=False, num_workers=0)
                for xb, _ in l_tr:
                    zs_tr.append(trunk(xb.to(device)).cpu())
                for xb, _ in l_te:
                    zs_te.append(trunk(xb.to(device)).cpu())
            ztr, zte = torch.cat(zs_tr, 0), torch.cat(zs_te, 0)
            yte_ro = yte_clean_snapshot  # testset.targets for cifar100coarse is 0..19 coarse; for others fine
            lvl = "coarse" if args.data == "cifar100coarse" else "fine"
            ns_clean, _ = U.nearest_subspace_class_acc(ztr, ytr_clean_snapshot, zte, yte_ro, k_train_labels, n_comp=30)
            ns_noisy, _ = U.nearest_subspace_class_acc(ztr, yn_train, zte, yte_ro, k_train_labels, n_comp=30)
            from sklearn.cluster import KMeans

            pred_km = KMeans(n_clusters=k_train_labels, n_init=5, random_state=args.seed).fit_predict(zte.numpy())
            km_m = U.cluster_metrics(yte_ro, pred_km, k_true=k_train_labels, k_pred=k_train_labels)
            eval_summary = {
                "note": "In-process clean evaluation on synthetic test images (real runs use eval_upstream_ckpt.py in fresh subprocess on real test images).",
                "clustering_kmeans_on_clean_test_zmm_or_z_vs_clean_test_labels": {"k": k_train_labels, "level": lvl, "acc": km_m["acc"], "nmi": km_m["nmi"]},
                "nearsub_rj30_from_clean_train_labels_vs_clean_test_class_acc": ns_clean,
                "nearsub_rj30_from_noisy_yn_vs_clean_test_class_acc": ns_noisy,
            }
            (model_dir / "synthetic_smoke_eval.json").write_text(json.dumps(eval_summary, indent=2), encoding="utf-8")
            print("[synthetic smoke] clean test metrics:", json.dumps(eval_summary), flush=True)
        else:
            levels = ["fine", "coarse"] if args.eval_fine_and_coarse else ["fine"]
            for lv in levels:
                cmd = [
                    sys.executable, "-u", str(_HERE / "eval_upstream_ckpt.py"),
                    "--model-dir", str(model_dir),
                    "--mcr2-repo", args.mcr2_repo,
                    "--data-dir", args.data_dir,
                    "--device", str(device),
                    "--eval-labels", lv,
                    "--out-dir", str(model_dir / "clean_offline_eval"),
                    "--batch-size", str(args.eval_batch_size),
                ]
                print("Running clean offline evaluation subprocess:", " ".join(cmd), flush=True)
                subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
