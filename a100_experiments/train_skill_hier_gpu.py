#!/usr/bin/env python3
"""GPU training of the skill's ConvEncoder + HierarchicalRouter with hierarchical MCR²/zentropy loss.

Uses skill ``train_model.py`` components directly on CUDA tensors:
  - ``ConvEncoder(in_channels=3, feat_dim=fd, width=..., normalize=True)`` maps ``(B,3,32,32)`` -> ``z`` of shape
    ``(fd, B)`` (COLUMNS are samples, columns L2-normalized!). (Default of skill ConvEncoder is in_channels=1;
    here we explicitly pass in_channels=3 for CIFAR.)
  - ``HierarchicalRouter(feat_dim=fd, tree_root=root)`` maps ``z`` -> ``{internal v: logits (B, len(v.children))}``.
  - ``hierarchical_loss_from_logits(z, logits, root, eps=eps, label_cost=..., intermediate_rate_weight=0.0,
    info_cost_weight=1.0)`` returns ``loss = code_length - r_root = -G`` (minimize loss = maximize coding-rate
    gain G). Default mainline A ``intermediate_rate_weight=0.0, info_cost_weight=1.0`` passed explicitly.

Label / noise rules:
- ``--tree-type flat``: star tree ``make_flat_tree(K_fine)`` (K_fine = 10 for cifar10, **100** for cifar100 fine!).
  Star topology contains NO class-group hierarchy.
- ``--tree-type balanced``: topology-only balanced tree ``make_balanced_tree(branching)`` (e.g. ``20,5`` = 20
  internal branches x 5 leaves = 100 leaves on CIFAR-100 fine-100; ``5,2`` = 10 leaves on CIFAR-10 fine-10).
  Topology depends ONLY on ``branching`` (NOT official superclasses, NOT sample labels!). ``.label`` on its
  leaves is never used by ``label_cost='none'`` or Hungarian ``leaf_cluster_*``.
- ``--tree-type superclass_scaffold``: fixed label-group scaffold ``build_label_tree(coarse_groups_for(ds))``
  (CIFAR-100 official 20 superclasses x 5 fine leaves, ``coarse_is_official=True``; CIFAR-10 local 2-group
  convention ``coarse_is_official=False``). Topology encodes class groups as fixed scaffold, but ``cond`` is
  learned from features ONLY when ``ce_weight == 0`` (labels are never read by ``label_cost`` modes!).
- ``label_cost`` in ``{'none', 'soft'}`` (evaluate_tree's ``label_cost`` never takes ``y``!). ``'none'`` is pure
  soft-MCR² leaf coding rate sum ``Rc`` with ``Lambda=0``; ``'soft'`` adds zentropy local label-routing cost
  ``Lambda_v = H(p_{c|v}) - (1/t_v) sum_i pi_v(i) H(cond[v][i,:])`` (computed ONLY from ``cond`` and ``pi_v``,
  not ground-truth labels!). Per skill ``references/bridge.md``: minimizing ``code_length = Rc + sum P_u Lambda_u``
  with ``soft`` trades coding compression against ``info_cost``; never claim ``soft`` uses clean labels.
- Labels ``y_train_noisy = yn`` (corrupted from clean train labels via skill ``label_noise.corrupt_labels``,
  ``--noise-mode`` and ``--lcr``) are used in backprop ONLY when ``--ce-weight > 0`` (optional cross-entropy
  anchor via ``leaf_probs_from_membership`` on ``yn``). Default ``--ce-weight 0`` -> loss is pure coding-rate
  reduction, labels NEVER enter the training graph. ``--ce-weight > 0`` requires tree type ``flat`` or
  ``superclass_scaffold`` whose leaf ``.label`` equal fine class ids (guard enforced in code).
- Test metrics are computed ONCE per ``--eval-every`` epochs on clean test images (``test`` eval mode, no aug)
  -> ``router(z_test)`` -> ``cond_test`` -> Hungarian ``leaf_cluster_*`` (k_pred = L leaves), Hungarian
  ``branch_coarse_*`` vs clean coarse labels with ``coarse_is_official`` flag (N/A on star), and ``m2_soft``/
  ``m2_hard`` (``None`` on flat star trees, NEVER ``0``). Checkpoints are NEVER selected by test labels
  (fixed final epoch checkpoint saved; trajectory saved in jsonl for inspection).

Examples (A100 GPU):
  # 1) Pure label-free encoder + router training on flat star tree (CIFAR-100 fine K=100 leaves):
  python train_skill_hier_gpu.py --dataset cifar100 --data-root "$SKILL_DATA_DIR" --device cuda \
      --tree-type flat --label-cost none --ce-weight 0 --epochs 100 --bs 256 --fd 128 --lr 0.002 --out-dir ./runs/gpu_flat100

  # 2) Pure label-free balanced hierarchy (topology = 20x5 = 100 leaves, NOT official superclass grouping):
  python train_skill_hier_gpu.py --dataset cifar100 --data-root "$SKILL_DATA_DIR" --device cuda \
      --tree-type balanced --branching 20,5 --label-cost none --ce-weight 0 --epochs 100 --out-dir ./runs/gpu_bal205

  # 3) Explicit noisy-label CE anchor comparison on superclass scaffold (uses yn only, scored on clean test):
  python train_skill_hier_gpu.py --dataset cifar100 --data-root "$SKILL_DATA_DIR" --device cuda \
      --tree-type superclass_scaffold --label-cost soft --ce-weight 1.0 --noise-mode symmetric --lcr 0.4 \
      --epochs 100 --out-dir ./runs/gpu_scaf_soft_ce1_lcr04

Local CPU smoke (no downloads, tiny tensors):
  python train_skill_hier_gpu.py --synthetic --device cpu --epochs 1 --bs 32 --fd 16 --width 8 \
      --num-workers 0 --eval-every 1 --out-dir /tmp/smoke_t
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

import torch  # noqa: E402

import mcr2_utils as U  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=["cifar10", "cifar100"], default="cifar100")
    p.add_argument("--data-root", default="", help="Skill-format root containing cifar-10-batches-py or cifar-100-python (download=False).")
    p.add_argument("--out-dir", default="./mcr2_a100_artifacts/skill_gpu_runs")
    p.add_argument("--run-name", default="", help="Subfolder name under --out-dir (created with exist_ok=True).")
    p.add_argument("--skill-dir", default=None)
    p.add_argument("--device", default="auto", help="Explicit 'cuda' fails loudly if CUDA is unavailable.")

    p.add_argument("--tree-type", choices=["flat", "balanced", "superclass_scaffold"], default="flat")
    p.add_argument("--branching", default="", help="For --tree-type balanced: comma-separated branching factors, e.g. '20,5' for C100 fine (20 branches x 5 leaves = 100 leaves), '5,2' for C10 (5 x 2 = 10 leaves). Default: 20,5 on C100 and 5,2 on C10.")
    p.add_argument("--label-cost", choices=["none", "soft"], default="none")
    p.add_argument("--eps", type=float, default=0.5, help="SKILL epsilon eps (coding rate uses d/eps^2). Default 0.5.")

    p.add_argument("--fd", type=int, default=64, help="Encoder output feature dimension d (columns of z are samples; default 64).")
    p.add_argument("--width", type=int, default=32, help="ConvEncoder base width (default 32).")
    p.add_argument("--router-hidden", type=int, default=0, help="Optional hidden width in router heads (0 = direct linear heads).")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--bs", type=int, default=256)
    p.add_argument("--eval-bs", type=int, default=512)
    p.add_argument("--num-workers", type=int, default=4, help="DataLoader num_workers (set 0 for small smoke runs).")
    p.add_argument("--lr", type=float, default=0.002)
    p.add_argument("--wd", type=float, default=5e-4)
    p.add_argument("--lr-scheduler", choices=["cosine", "none"], default="cosine")
    p.add_argument("--grad-clip", type=float, default=5.0)
    p.add_argument("--amp", action="store_true", help="Use AMP autocast for ConvEncoder forward (logdet/evaluate_tree computed in fp32 anyway via evaluate_tree on fp32 z). Default off.")

    p.add_argument("--ce-weight", type=float, default=0.0, help="Optional CE anchor weight on NOISY train labels yn (default 0 = NO labels used in loss!).")
    p.add_argument("--noise-mode", default="mcr2_uniform", help="Train label noise model (corrupts TRAIN labels ONLY; used for CE anchor and label bookkeeping).")
    p.add_argument("--lcr", type=float, default=0.0)
    p.add_argument("--noise-seed", type=int, default=10)
    p.add_argument("--eval-every", type=int, default=5, help="Evaluate clean test clustering metrics every N epochs (NEVER used to select best checkpoint!).")
    p.add_argument("--seed", type=int, default=0)

    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--synthetic-train", type=int, default=320)
    p.add_argument("--synthetic-test", type=int, default=160)
    return p.parse_args()


def make_synthetic_u8(n: int, kf: int, seed: int):
    import torch

    g = torch.Generator().manual_seed(seed)
    # Distinct mean color + spatial color pattern per class (ConvEncoder uses global avg pool, so mean color matters).
    base = torch.zeros(kf, 3, 32, 32)
    for c in range(kf):
        col = torch.tensor([
            ((c * 37) % 100) / 110.0 + 0.05,
            ((c * 61) % 100) / 110.0 + 0.05,
            ((c * 23) % 100) / 110.0 + 0.05,
        ]).clamp(0, 1)
        grad = torch.linspace(-0.25, 0.25, 32).view(1, 32).expand(32, 32)
        base[c, 0] = col[0] + grad * (1.0 if c % 2 == 0 else -1.0)
        base[c, 1] = col[1]
        base[c, 2] = col[2]
    y = torch.randint(0, kf, (n,), generator=g)
    x = (base[y] + 0.08 * torch.randn(n, 3, 32, 32, generator=g)).clamp(0, 1)
    return (x * 255.0).round().to(torch.uint8), y.long()


class CIFARImageDataset:
    """Returns (transformed float32 CHW image in [0,1], train_label_from_yn_or_clean)."""

    def __init__(self, imgs_u8, labels, train: bool):
        self.imgs = imgs_u8
        self.labels = labels
        self.train = train
        from torchvision import transforms

        self.tf = (
            transforms.Compose([
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(p=0.5),
            ])
            if train
            else None
        )

    def __len__(self):
        return self.imgs.shape[0]

    def __getitem__(self, i):
        x = self.imgs[i]  # (3, 32, 32) uint8 tensor
        if self.train and self.tf is not None:
            x = self.tf(x)
        xf = x.float().div(255.0)
        return xf, int(self.labels[i].item())


def make_tree_for_args(args, spec):
    U.ensure_skill_path(args.skill_dir)
    from hierarchy import make_balanced_tree, make_flat_tree

    num_fine = spec["num_fine"]
    if args.tree_type == "flat":
        root = make_flat_tree(num_fine, labels=list(range(num_fine)))
        scaffold_from_labels = False
        desc = f"star root -> {num_fine} fine leaves (K={num_fine} fine classes; branch_coarse & M2 are N/A)"
    elif args.tree_type == "balanced":
        if args.branching.strip():
            branching = [int(v) for v in args.branching.split(",") if v.strip()]
        else:
            branching = [20, 5] if num_fine == 100 else [5, 2]
        import math

        root = make_balanced_tree(branching, leaf_labels=list(range(math.prod(branching))))
        scaffold_from_labels = False
        desc = f"make_balanced_tree(branching={branching}) topology-only scaffold ({'x'.join(map(str, branching))} -> {math.prod(branching)} leaves); NOT official superclass grouping!"
    else:
        from hierarchy import build_label_tree

        root = build_label_tree(spec["coarse_groups"])
        scaffold_from_labels = True
        desc = f"build_label_tree(coarse_groups_for('{spec['name']}')) fixed scaffold ({len(root.children)} branches, {num_fine} leaves, coarse_is_official={spec['coarse_is_official']})"
    return root, scaffold_from_labels, desc


def _iter_nodes(root):
    out = [root]
    for ch in root.children:
        out.extend(_iter_nodes(ch))
    return out


@torch.no_grad()
def extract_test_cond_and_loss(encoder, router, loader_test, root, spec, args, device):
    """Evaluate on clean test images -> cond_test on GPU -> Hungarian metrics vs clean test labels."""
    from train_model import hierarchical_loss_from_logits

    encoder.eval()
    router.eval()
    zs = []
    for xb, _ in loader_test:
        xb = xb.to(device, non_blocking=True)
        z = encoder(xb).float()  # (fd, B) columns are samples, L2 normalized when normalize=True
        zs.append(z)
    z_all = torch.cat(zs, dim=1)  # (fd, m_test) on GPU!
    logits = router(z_all)
    cond_test = {v: torch.softmax(lg.float(), dim=-1) for v, lg in logits.items()}
    ds = loader_test.dataset
    yf_clean = ds.labels.clone()  # clean test fine labels, order matches shuffle=False loader_test
    yc_clean = U.coarse_from_fine(yf_clean, spec["fine_to_coarse"])
    m_metrics = U.tree_metrics_offline(
        root, cond_test, yf_clean,
        y_coarse_clean=yc_clean,
        num_coarse=spec["num_coarse"], coarse_is_official=spec["coarse_is_official"],
    )
    loss_fn, _ = hierarchical_loss_from_logits(
        z_all, logits, root, eps=args.eps, label_cost=args.label_cost,
        intermediate_rate_weight=0.0, info_cost_weight=1.0,
    )
    m_metrics["test_hier_loss_code_len_minus_r_root_label_free"] = float(loss_fn.item())
    m_metrics["test_gain_r_root_minus_code_length_label_free"] = float((-loss_fn).item())
    return m_metrics


def main():
    args = parse_args()
    U.ensure_skill_path(args.skill_dir)

    from torch.utils.data import DataLoader
    from label_noise import corrupt_labels
    from train_model import ConvEncoder, HierarchicalRouter, hierarchical_loss_from_logits
    from hierarchy import leaf_probs_from_membership

    if args.ce_weight > 0.0 and args.tree_type == "balanced":
        raise SystemExit("Refusing --ce-weight > 0 on 'balanced' tree: its leaves are arbitrary topology bins, not fine-class labels. "
                         "Use --tree-type flat or superclass_scaffold for a fine-class CE anchor.")
    spec = U.dataset_spec(args.dataset)
    torch.manual_seed(args.seed)
    device = torch.device(U.resolve_device(args.device))
    out_root = Path(args.out_dir).expanduser().resolve()
    run_name = args.run_name or f"{args.dataset}_{args.tree_type}_{args.label_cost}_ce{args.ce_weight:g}_lcr{args.lcr:g}_{'syn' if args.synthetic else 'real'}_s{args.seed}"
    run_dir = out_root / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Run directory (exist_ok=True, files overwritten cleanly on rerun): {run_dir}", flush=True)

    # Data: uint8 images on CPU, clean fine labels and train labels yn (noisy if lcr>0).
    if args.synthetic:
        imgs_tr, ytr_clean = make_synthetic_u8(args.synthetic_train, spec["num_fine"], args.seed + 11)
        imgs_te, yte_clean = make_synthetic_u8(args.synthetic_test, spec["num_fine"], args.seed + 22)
        data_mode_desc = f"synthetic random blobs (N_train={args.synthetic_train}, N_test={args.synthetic_test})"
    else:
        if not args.data_root:
            raise SystemExit("--data-root is required for real runs (point to $SKILL_DATA_DIR).")
        from train_model import load_dataset

        print(f"Loading {args.dataset} offline via skill load_dataset from {args.data_root} ...", flush=True)
        xtr, ytr_c, ytr_coarse = load_dataset(args.dataset, args.data_root, train=True, download=False, normalize=False)
        xte, yte_c, yte_coarse = load_dataset(args.dataset, args.data_root, train=False, download=False, normalize=False)
        imgs_tr = (xtr * 255.0).round().to(torch.uint8)
        imgs_te = (xte * 255.0).round().to(torch.uint8)
        ytr_clean = ytr_c.long().clone()
        yte_clean = yte_c.long().clone()
        assert int(yte_clean.max().item()) < spec["num_fine"]
        data_mode_desc = f"real {args.dataset} fine labels (train {imgs_tr.shape[0]} imgs, test {imgs_te.shape[0]} imgs; C100 fine count = {spec['num_fine'] if args.dataset == 'cifar100' else 'n/a'})"

    ytr_clean_snapshot = ytr_clean.clone()
    yn_cpu = corrupt_labels(
        ytr_clean, mode=args.noise_mode, rate=args.lcr,
        num_classes=spec["num_fine"], coarse_of_fine=list(spec["fine_to_coarse"]), seed=args.noise_seed,
    ).cpu()
    actual_chg = float((yn_cpu != ytr_clean).float().mean().item())

    ds_tr = CIFARImageDataset(imgs_tr, yn_cpu, train=True)  # labels passed to batch are yn (noisy train labels); only used if ce_weight>0
    ds_te = CIFARImageDataset(imgs_te, yte_clean, train=False)  # clean test labels in dataset never given to model inputs, used offline only
    loader_tr = DataLoader(
        ds_tr, batch_size=args.bs, shuffle=True, num_workers=args.num_workers,
        drop_last=True, pin_memory=(device.type == "cuda"), persistent_workers=False,
    )
    loader_te = DataLoader(
        ds_te, batch_size=args.eval_bs, shuffle=False, num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"), persistent_workers=False,
    )

    root, scaffold_from_labels, topo_desc = make_tree_for_args(args, spec)
    encoder = ConvEncoder(in_channels=3, feat_dim=args.fd, width=args.width, normalize=True).to(device)
    router = HierarchicalRouter(args.fd, root, hidden=(args.router_hidden if args.router_hidden > 0 else None)).to(device)
    opt = torch.optim.AdamW(list(encoder.parameters()) + list(router.parameters()), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs), eta_min=args.lr * 0.01) if args.lr_scheduler == "cosine" else None
    scaler = torch.amp.GradScaler("cuda", enabled=(args.amp and device.type == "cuda"))

    def leaf_prob_ce_loss(membership_st, y_batch_fine):
        # membership_st: st.membership mapping TreeNode -> pi tensor on device
        p_cls = leaf_probs_from_membership(membership_st, root, num_classes=spec["num_fine"])  # (B, C) cols are fine label ids!
        yb = y_batch_fine.to(p_cls.device, dtype=torch.long).reshape(-1)
        logp = torch.log(p_cls.gather(1, yb.unsqueeze(1)).clamp_min(1e-12))
        return -logp.mean()

    labels_used_in_loss = bool(args.ce_weight > 0.0)
    train_log_path = run_dir / "train_log.jsonl"
    train_log_path.write_text("", encoding="utf-8")
    summary_path = run_dir / "summary.json"

    print(f"Start training: dataset={args.dataset}, tree={args.tree_type}, label_cost={args.label_cost}, "
          f"ce_weight={args.ce_weight}, labels_used_in_loss={labels_used_in_loss}, eps_skill={args.eps}, device={device}", flush=True)
    last_eval = None
    for epoch in range(args.epochs):
        t0 = time.time()
        encoder.train()
        router.train()
        run_loss, run_cl, run_rr, run_ce, n_batches = 0.0, 0.0, 0.0, 0.0, 0
        for xb, yb_yn in loader_tr:
            xb = xb.to(device, non_blocking=True)
            yb_yn_dev = yb_yn.to(device, non_blocking=True)  # yn (noisy train labels) -- NEVER clean y_train!
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(args.amp and device.type == "cuda")):
                z = encoder(xb)
            z_f = z.float()  # evaluate_tree runs in fp32 (Cholesky stability); h = h.T already (fd, B) columns on device
            logits = router(z_f)
            loss_h, info = hierarchical_loss_from_logits(
                z_f, logits, root, eps=args.eps, label_cost=args.label_cost,
                intermediate_rate_weight=0.0, info_cost_weight=1.0,
            )
            loss = loss_h
            ce_val = torch.zeros((), device=device)
            if args.ce_weight > 0.0:
                ce_val = leaf_prob_ce_loss(info["stats"].membership, yb_yn_dev)
                loss = loss + args.ce_weight * ce_val
            scaler.scale(loss).backward()
            if args.grad_clip and args.grad_clip > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(router.parameters()), args.grad_clip)
            scaler.step(opt)
            scaler.update()

            run_loss += float(loss.item())
            run_cl += float(info["code_length"].item())
            run_rr += float(info["r_root"].item())
            run_ce += float(ce_val.item())
            n_batches += 1
        if sched is not None:
            sched.step()
        ep_sec = time.time() - t0

        nb = max(1, n_batches)
        rec = {
            "epoch": epoch,
            "train_loss_total_avg": run_loss / nb,
            "train_code_length_avg": run_cl / nb,
            "train_r_root_avg": run_rr / nb,
            "train_ce_anchor_on_noisy_yn_avg": run_ce / nb if args.ce_weight > 0 else None,
            "lr": float(opt.param_groups[0]["lr"]),
            "epoch_seconds": ep_sec,
        }
        do_eval = (epoch == args.epochs - 1) or ((epoch + 1) % max(1, args.eval_every) == 0)
        if do_eval:
            m_eval = extract_test_cond_and_loss(encoder, router, loader_te, root, spec, args, device)
            rec["clean_test_offline_metrics"] = m_eval
            last_eval = m_eval
            print(f"Epoch {epoch:03d} ({ep_sec:.2f}s) loss={rec['train_loss_total_avg']:.4f} | clean test leaf ACC/NMI={m_eval['leaf_cluster_acc']:.4f}/{m_eval['leaf_cluster_nmi']:.4f}"
                  + (f" branch coarse ACC={m_eval['branch_coarse_acc']:.4f}" if m_eval["branch_coarse_acc"] is not None else " branch coarse N/A")
                  + f" | M2_soft={m_eval['m2_soft']}", flush=True)
        else:
            print(f"Epoch {epoch:03d} ({ep_sec:.2f}s) loss={rec['train_loss_total_avg']:.4f} (no clean test eval this epoch)", flush=True)
        with open(train_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        summary_obj = {
            "dataset": args.dataset,
            "data_mode_desc": data_mode_desc,
            "tree_type": args.tree_type,
            "topology_description": topo_desc,
            "scaffold_topology_from_class_groups": scaffold_from_labels,
            "tree_branch_grouping_matches_official_superclasses": bool(args.tree_type == "superclass_scaffold" and args.dataset == "cifar100"),
            "note_on_branch_coarse_metrics": (
                "In last_clean_test_metrics, branch_coarse_* compares predicted root-branch argmax against y_coarse_clean "
                "(official C100 coarse-20 labels on cifar100; local non-official 2 groups on cifar10 -> coarse_is_official=False in outer field). "
                "On tree_type='balanced', the 20 tree branches were formed by topology only, NOT by grouping fine classes into official superclasses "
                "(see tree_branch_grouping_matches_official_superclasses)."
            ),
            "coarse_is_official": bool(spec["coarse_is_official"]),
            "coarse_note": spec["coarse_note"],
            "label_cost": args.label_cost,
            "label_cost_uses_y_labels": False,
            "eps_skill": args.eps,
            "mainline_A_weights": {"intermediate_rate_weight": 0.0, "info_cost_weight": 1.0},
            "ce_weight": args.ce_weight,
            "labels_used_in_training_loss": labels_used_in_loss,
            "training_labels_when_used": "y_train_noisy = yn (TRAIN labels corrupted with noise_mode/lcr; clean train labels never fed to CE anchor)",
            "noise": {"mode": args.noise_mode, "requested_rate": args.lcr, "actual_train_label_change_rate": actual_chg, "applied_to": "TRAIN only"},
            "checkpoint_selection_policy": "fixed final epoch (clean test labels NEVER used to pick checkpoint/hyperparameters)",
            "encoder_feat_shape": "ConvEncoder returns (fd, B) with L2-normalized columns",
            "args": vars(args),
            "latest_epoch_record": rec,
            "last_clean_test_metrics": last_eval,
            "m2_definition": U.M2_DEFINITION_TEXT,
        }
        summary_path.write_text(json.dumps(summary_obj, indent=2, ensure_ascii=False), encoding="utf-8")
        torch.save(
            {"epoch": epoch, "encoder_state": encoder.state_dict(), "router_state": router.state_dict(), "args": vars(args)},
            run_dir / "model_last.pt",
        )

    assert torch.equal(ytr_clean, ytr_clean_snapshot), "y_train_clean was modified (forbidden)!"
    assert torch.equal(yte_clean, ds_te.labels), "y_test_clean was modified (forbidden)!"
    print(f"Training finished cleanly. Last summary JSON: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
