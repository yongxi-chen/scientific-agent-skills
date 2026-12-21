#!/usr/bin/env python3
"""Fast, vectorized, GPU-native MCR² loss module + parity self-test & noisy-label mini-training demo.

The main export is ``mcr2_fast_loss(z_rows, group_ids, num_classes, gam1=..., gam2=..., eps_sq=...)``
(implemented in ``mcr2_utils.mcr2_loss_fast`` and verified to float32 precision against unmodified upstream
``Ma-Lab-Berkeley/MCR2`` ``loss.MaximalCodingRateReduction``).

Why prefer this inside custom GPU training loops?
- Exact same ``loss.py`` formula: ``gam2 * (-disc_empi) + comp_empi`` where ``gam1`` is INSIDE ``disc_empi``
  logdet and ``eps_sq`` is upstream ``--eps`` (which ALREADY equals ``eps^2``!).
- Fixed ``num_classes``: never drops a class absent from the current mini-batch (upstream default ``Y.max()+1``
  can shrink K on noisy labels if the largest label id is absent in a batch!).
- Never allocates a ``(K, m, m)`` ``Pi`` tensor (upstream allocates ``K*m*m*4`` bytes on GPU each step -- e.g.
  K=100, m=1000 -> 400 MB fp32 per batch tensor plus autograd memory, plus CPU numpy construction + .numpy()).
- Keeps labels and features on GPU device (no ``Y.numpy()`` / per-step GPU→CPU sync except one small metadata
  list for group slices). Uses batched Cholesky for the K group logdets.

CRITICAL CONVENTION BRIDGE:
- Upstream ``train_sup.py`` / ``train_selfsup.py`` CLI ``--eps`` is **eps squared** (``loss.py`` computes ``d/(m*self.eps)``).
- Skill ``evaluate_tree(..., eps=...)`` takes **epsilon itself** (``d/eps**2`` in ``coding_rate.py``).
- Therefore ``eps_skill = sqrt(eps_upstream_arg)``:
  upstream ``--eps 0.5``  <->  skill ``eps = sqrt(0.5) ≈ 0.707107``;
  Step 1 skill ``eps = 0.5``  <->  upstream ``--eps = 0.25``.

Run parity self-test on A100 (GPU available -> NO monkeypatch needed at all):
  python mcr2_fast_loss.py --mcr2-repo "$UPSTREAM_DIR" --device cuda --self-test-loss

Run parity self-test on a CPU-only machine (monkeypatches torch.Tensor.cuda in-process only inside self-test,
restores immediately in finally, NEVER edits any file on disk):
  python mcr2_fast_loss.py --mcr2-repo /path/MCR2 --device cpu --self-test-loss

Mini noisy-label training demo (uses noisy train labels yn in loss, scores clean test class_acc via LinearSVC;
prints CLASSIFICATION accuracy only, never NMI):
  python mcr2_fast_loss.py --device cpu --train-demo --epochs 30
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import mcr2_utils as U  # noqa: E402

# Public function handle for users importing mcr2_fast_loss
mcr2_fast_loss = U.mcr2_loss_fast


def self_test_loss(mcr2_repo: str, device_str: str) -> None:
    """Compare mcr2_fast_loss vs unmodified upstream loss.MaximalCodingRateReduction on device."""
    import torch
    import torch.nn.functional as F

    repo = Path(mcr2_repo).expanduser().resolve()
    if not (repo / "loss.py").is_file():
        raise SystemExit(f"--mcr2-repo {repo} does not contain loss.py")
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    device = torch.device(U.resolve_device(device_str))
    cpu_only_patch = device.type != "cuda"
    saved_cuda_method = torch.Tensor.cuda if cpu_only_patch else None

    if cpu_only_patch:
        print("[self-test] CPU device: monkeypatching torch.Tensor.cuda -> identity IN MEMORY ONLY (restored in finally; upstream files untouched).")

    try:
        if cpu_only_patch:
            torch.Tensor.cuda = lambda self, *a, **k: self  # noqa: E731

        import loss as upstream_loss

        configs = [
            # name, m, d, labels_tensor_fn, num_classes, gam1, gam2, eps_sq (upstream --eps)
            ("sup_K10_g1_1_g2_1", 200, 32, lambda g: torch.randint(0, 10, (200,), generator=g), 10, 1.0, 1.0, 0.5),
            ("selfsup_ctrl_like_20img_aug50_bs1000", 1000, 128, lambda g: torch.arange(20).repeat_interleave(50), 20, 20.0, 0.05, 0.5),
            ("imbalanced_missing_groups_fixed_K100", 240, 64, lambda g: torch.cat([torch.full((150,), 0), torch.full((90,), 3)]), 100, 1.0, 1.0, 2.0),
            ("lcr_style_symmetric_noise", 200, 48, lambda g: torch.randint(0, 10, (200,), generator=g), 10, 1.0, 10.0, 0.25),
        ]
        for i, (name, m, d, make_y, K, g1, g2, eps_sq) in enumerate(configs):
            g = torch.Generator().manual_seed(123 + i)
            x0 = F.normalize(torch.randn(m, d, generator=g), dim=1)
            y_cpu = make_y(g).long()

            net_lin = torch.nn.Linear(d, d, bias=False).to(device=device)
            torch.nn.init.eye_(net_lin.weight)
            net_lin2 = torch.nn.Linear(d, d, bias=False).to(device=device)
            net_lin2.load_state_dict(net_lin.state_dict())

            # Upstream reference (loss.py computes in fp32 on cuda; labels must be on CPU for Y.numpy()!)
            f_up = F.normalize(net_lin(x0.to(device)), dim=1)
            crit = upstream_loss.MaximalCodingRateReduction(gam1=g1, gam2=g2, eps=eps_sq)
            loss_up, le_up, _ = crit(f_up, y_cpu.cpu(), num_classes=K)

            f_fast = F.normalize(net_lin2(x0.to(device)), dim=1)
            loss_fast, parts = mcr2_fast_loss(f_fast, y_cpu.to(device), num_classes=K, gam1=g1, gam2=g2, eps_sq=eps_sq)
            loss_fast.backward()
            grad_param_ok = net_lin2.weight.grad is not None and torch.isfinite(net_lin2.weight.grad).all().item()

            l_u = float(loss_up.item())
            l_f = float(loss_fast.item())
            rel = abs(l_u - l_f) / max(1e-8, abs(l_u))
            print(f"[{name}] upstream={l_u:.6f}, fast={l_f:.6f}, abs_diff={abs(l_u-l_f):.2e}, rel_diff={rel:.2e}, "
                  f"disc={float(parts['disc_empi']):.4f}, comp={float(parts['comp_empi']):.4f}, grad_ok={grad_param_ok}, device={device}", flush=True)
            assert rel < 1e-4, f"loss mismatch on {name}: {l_u} vs {l_f}"
            assert grad_param_ok
            del f_up, f_fast, loss_up, loss_fast
        print("SELF-TEST PASSED: mcr2_fast_loss matches unmodified upstream loss.py to fp32 precision and backpropagates cleanly.", flush=True)
    finally:
        if cpu_only_patch and saved_cuda_method is not None:
            torch.Tensor.cuda = saved_cuda_method


def train_demo(device_str: str, epochs: int, lcr: float) -> None:
    """Small noisy-label MLP trained ONLY with mcr2_fast_loss (pure MCR², no CE head) on synthetic clustered points."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from label_noise import corrupt_labels

    U.ensure_skill_path()
    device = torch.device(U.resolve_device(device_str))
    torch.manual_seed(0)
    d_in, d_feat, K, n_tr, n_te = 40, 32, 10, 4000, 1000
    centers = F.normalize(torch.randn(K, d_in), dim=1)
    ytr_clean = torch.randint(0, K, (n_tr,))
    yte_clean = torch.randint(0, K, (n_te,))
    xtr = F.normalize(centers[ytr_clean] + 0.7 * torch.randn(n_tr, d_in), dim=1).to(device)
    xte = F.normalize(centers[yte_clean] + 0.7 * torch.randn(n_te, d_in), dim=1).to(device)

    yn = corrupt_labels(ytr_clean, mode="mcr2_uniform", rate=lcr, num_classes=K, seed=10)  # CPU tensor yn
    actual_chg = float((yn != ytr_clean).float().mean().item())
    net = nn.Sequential(nn.Linear(d_in, 128), nn.GELU(), nn.Linear(128, d_feat)).to(device)
    opt = torch.optim.SGD(net.parameters(), lr=0.02, momentum=0.9, weight_decay=5e-4)
    bs = 500
    eps_upstream_arg = 0.5  # upstream --eps convention (eps^2)
    for ep in range(epochs):
        perm = torch.randperm(n_tr, device=device)
        agg = 0.0
        nb = 0
        for s in range(0, n_tr - bs + 1, bs):
            ix = perm[s : s + bs]
            # Upstream loss.py expects unit-norm features; mcr2_fast_loss does not re-normalize, so normalize here!
            f = F.normalize(net(xtr[ix]), dim=1)
            yb_yn = yn[ix.cpu()].to(device)  # noisy train labels yn on device; NEVER clean y_train!
            loss, _ = mcr2_fast_loss(f, yb_yn, num_classes=K, gam1=1.0, gam2=1.0, eps_sq=eps_upstream_arg)
            opt.zero_grad()
            loss.backward()
            opt.step()
            agg += float(loss.item())
            nb += 1
        if ep % 10 == 0 or ep == epochs - 1:
            print(f"[demo] epoch {ep:02d}: mcr2 loss (to minimize) = {agg/nb:.4f}", flush=True)

    with torch.no_grad():
        ztr = F.normalize(net(xtr), dim=1).cpu()
        zte = F.normalize(net(xte), dim=1).cpu()
    acc_clean_clf = U.linear_svm_class_acc(ztr, ytr_clean, zte, yte_clean, max_iter=1000)
    acc_noisy_clf = U.linear_svm_class_acc(ztr, yn, zte, yte_clean, max_iter=1000)
    print(f"\n[Demo summary] MCR2 loss trained on noisy train labels (mcr2_uniform lcr={lcr}, actual change={actual_chg:.4f}); eps_upstream={eps_upstream_arg} <-> skill eps={eps_upstream_arg**0.5:.4f}")
    print(f"  Clean test features evaluated by LinearSVC classification accuracy (NOT clustering NMI!):")
    print(f"    SVM fit on CLEAN train labels -> clean test class_acc = {acc_clean_clf:.4f}")
    print(f"    SVM fit on NOISY train labels -> clean test class_acc = {acc_noisy_clf:.4f}")
    print("  Reminder: 不要把这个分类准确率和 Yu et al. 2020 的聚类 ACC/NMI 混用，也不要用冻结 ImageNet 特征分数宣称复现端到端 MCR² 数字。")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mcr2-repo", default="", help="Path to unmodified Ma-Lab-Berkeley/MCR2 clone (needed for --self-test-loss).")
    p.add_argument("--device", default="cuda" if __import__("torch").cuda.is_available() else "cpu")
    p.add_argument("--self-test-loss", action="store_true", help="Compare mcr2_fast_loss against upstream loss.py on --device.")
    p.add_argument("--train-demo", action="store_true", help="Train small MLP with mcr2_fast_loss on noisy labels and report clean test classification acc.")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lcr", type=float, default=0.3)
    args = p.parse_args()

    if not args.self_test_loss and not args.train_demo:
        args.self_test_loss = True if args.mcr2_repo else False
        if not args.self_test_loss:
            p.print_help()
            return
    if args.self_test_loss:
        self_test_loss(args.mcr2_repo, args.device)
    if args.train_demo:
        U.ensure_skill_path()
        train_demo(args.device, args.epochs, args.lcr)


if __name__ == "__main__":
    main()
