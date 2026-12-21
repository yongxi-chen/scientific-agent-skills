#!/usr/bin/env python3
"""End-to-end label-noise experiments training a small encoder on features Z_theta = f_theta(X).

Compares supervised cross-entropy (label CE) on noisy labels with:
- ``mcr2_hard``: exact MCR2 supervised recipe (hard one-hot Pi built from noisy
  fine labels on a flat star tree, loss ``compress = sum P_l R_l`` minus
  ``R_root``), no CE loss on the classifier head during feature training;
- ``flat_zentropy_ce``: flat star tree with soft router ``cond[root]`` learned via
  ``code_len_root - R_root`` (label_cost ``--flat-label-cost``, default ``soft``)
  plus ``--ce-weight * CE`` on noisy labels;
- ``hier_zentropy_ce``: two-level hierarchy ``root -> coarse -> fine`` with soft
  conditional memberships from router logits, optimizing ``-G`` with
  ``label_cost='soft'`` plus ``--ce-weight * CE`` on noisy labels;
- ``hier_mcr2_ce``: ablation on the exact same two-level hierarchy and heads with
  ``label_cost='none'`` (pure leaf coding rate ``Rc`` term instead of ``Rc + Lambda``).

Mainline A is the default set ``DEFAULT_ARMS`` (the five arms above). Extra arms in
``ALL_ARMS`` run ONLY when named in ``--arms``:
- ``flat_mcr2_ce``: matched flat counterpart to ``hier_mcr2_ce`` — flat star tree with
  learned soft router ``softmax(clf(z.T))``, ``label_cost='none'`` (pure leaf ``Rc``)
  plus ``ce_weight * CE`` (no ``Lambda`` term);
- ``hier_mcr2_multirate_ce`` (experiment B switch, ``label_cost='none'``): same two-level
  router and CE as ``hier_mcr2_ce``, but adds ``--intermediate-rate-weight`` (alpha) times
  ``sum_{w non-root internal} P_w R_w`` (coarse rates in a 2-level tree) to ``code_length``;
- ``hier_zentropy_multirate_ce`` (experiment B switch, ``label_cost='soft'``): same
  two-level router and CE as ``hier_zentropy_ce``, with ``code_length`` also adding
  ``alpha * sum_{w non-root internal} P_w R_w`` (and ``--info-cost-weight`` scaling ``info_cost``).

Noise is applied ONLY to TRAINING fine labels ``y_train_fine -> y_train_noisy``.
Held-out test labels (``y_test_fine``, ``y_test_coarse``) are NEVER corrupted and
are NEVER used during training or k-means clustering; they are used exclusively
to compute clustering metrics of the predicted partitions. Feature clustering is
performed by pure-PyTorch k-means on learned test features ``Z_test`` (uniform
across all arms, permutation-invariant Hungarian accuracy, NMI, ARI, purity).

Default dataset is synthetic affine nested subspaces (simulated, offline, fast).
CIFAR-10, CIFAR-100 (20 coarse superclasses), and MNIST load offline from local
files via ``train_model.load_dataset`` (``--dataset`` choice plus ``--data-root``).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

SCENARIO_NOISE_MODES = (
    "clean",
    "symmetric",
    "pairflip",
    "mcr2_uniform",
    "within_superclass",
    "cross_superclass",
)
DEFAULT_ARMS = ("label_ce", "mcr2_hard", "flat_zentropy_ce", "hier_zentropy_ce", "hier_mcr2_ce")
EXTRA_ARMS = ("flat_mcr2_ce", "hier_mcr2_multirate_ce", "hier_zentropy_multirate_ce")
ALL_ARMS = DEFAULT_ARMS + EXTRA_ARMS


def parse_scenarios(spec: str, default_rate: float) -> list[tuple[str, float]]:
    out: list[tuple[str, float]] = []
    for chunk in str(spec).split(","):
        item = chunk.strip()
        if not item:
            continue
        if ":" in item:
            name, val = item.split(":", 1)
            mode = name.strip().lower()
            rate = float(val)
        else:
            mode = item.lower()
            rate = float(default_rate)
        if mode not in SCENARIO_NOISE_MODES:
            raise ValueError(f"unknown noise mode {mode!r}; choose from {SCENARIO_NOISE_MODES}")
        if not (0.0 <= rate <= 1.0):
            raise ValueError(f"noise rate must be in [0, 1], got {rate}")
        out.append((mode, rate))
    if not out:
        raise ValueError("scenarios list is empty")
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Label-noise robustness of label CE vs MCR2 vs hierarchical zentropy-MCR2 objectives (CPU).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--dataset", default="synthetic", choices=["synthetic", "cifar10", "cifar100", "mnist"],
                   help="synthetic uses simulated affine nested subspaces; real datasets load offline from --data-root.")
    p.add_argument("--data-root", type=str, default="./data", help="Local data root directory for CIFAR-10/100 or MNIST.")
    p.add_argument("--download", action="store_true", help="Allow downloading missing local data (off by default).")
    p.add_argument("--train-samples", type=int, default=512, help="Training subset size for real datasets.")
    p.add_argument("--test-samples", type=int, default=256, help="Clean test subset size for real datasets.")
    # Synthetic generator knobs.
    p.add_argument("--num-coarse", type=int, default=4, help="Number of coarse superclasses for synthetic dataset.")
    p.add_argument("--fine-per-coarse", type=int, default=3, help="Fine classes per coarse superclass for synthetic dataset.")
    p.add_argument("--samples-per-fine", type=int, default=60, help="Synthetic training samples per fine class.")
    p.add_argument("--test-per-fine", type=int, default=40, help="Synthetic clean test samples per fine class.")
    p.add_argument("--mean-scale", type=float, default=5.0, help="Synthetic fine-cluster mean separation scale.")
    p.add_argument("--fine-scale", type=float, default=0.8, help="Synthetic spread along fine plane.")
    p.add_argument("--parent-spread", type=float, default=0.2, help="Synthetic spread along other coarse directions.")
    p.add_argument("--bg-std", type=float, default=0.03, help="Synthetic isotropic background std.")
    # Training / scenarios.
    p.add_argument("--scenarios", type=str, default="clean:0.0,symmetric:0.5,within_superclass:0.6,cross_superclass:0.4",
                   help="Comma-separated mode:rate pairs (e.g. clean:0.0,symmetric:0.4,pairflip:0.2). "
                        "Modes: clean,symmetric,pairflip,mcr2_uniform,within_superclass,cross_superclass.")
    p.add_argument("--noise-rate", type=float, default=0.4, help="Fallback rate when a scenario omits :rate.")
    p.add_argument("--arms", type=str, default=",".join(DEFAULT_ARMS),
                   help=f"Comma-separated arms to run (default: DEFAULT_ARMS, mainline A). Choices: {','.join(ALL_ARMS)}")
    p.add_argument("--intermediate-rate-weight", type=float, default=1.0,
                   help="Weight alpha on non-root internal node rates (sum P_w R_w, coarse rates for 2-level trees) "
                        "used in multirate experiment-B arms (hier_*_multirate_ce).")
    p.add_argument("--info-cost-weight", type=float, default=1.0,
                   help="Multiplier on info_cost (label_cost_sum) in multirate experiment-B arms.")
    p.add_argument("--seeds", type=int, default=2, help="Number of random seeds averaged per scenario/arm.")
    p.add_argument("--steps", type=int, default=150, help="Full-batch gradient steps per seed.")
    p.add_argument("--lr", type=float, default=5e-3, help="Adam learning rate.")
    p.add_argument("--fd", type=int, default=16, help="Feature dimension (unit-norm columns of Z).")
    p.add_argument("--hidden", type=int, default=64, help="Hidden layer width of MLP encoder.")
    p.add_argument("--eps", type=float, default=0.45, help="Resolution epsilon (coding rate uses d_feat/eps^2).")
    p.add_argument("--ce-weight", type=float, default=2.0, help="Weight on CE term for *_ce arms.")
    p.add_argument("--flat-label-cost", choices=["soft", "hard", "none"], default="soft",
                   help="label_cost used in flat_zentropy_ce arm.")
    p.add_argument("--data-seed", type=int, default=123, help="Seed for synthetic geometry and label permutation.")
    p.add_argument("--noise-seed", type=int, default=99, help="Seed for label corruption draws.")
    p.add_argument("--seed", type=int, default=10, help="Base model initialization seed.")
    p.add_argument("--out-json", type=str, default=None, help="Optional path to write full measured results JSON.")
    return p


def _load_problem_data(args: argparse.Namespace):
    """Return (x_train, y_train_clean, y_train_coarse, x_test, y_test_clean, y_test_coarse, groups, coarse_of_fine, data_source_str).

    Note that x tensors have shape ``(N, d_in)`` (rows are samples, ready for
    ``MLPEncoder``) and group list ``groups`` has fine label values ``0..K_fine-1``
    (all fine labels present, in ``0..K_fine-1``).
    """
    import torch

    from train_model import coarse_groups_for, coarse_names, fine_to_coarse_table, load_dataset
    from subspace_sim import make_affine_nested

    if args.dataset == "synthetic":
        b0 = int(args.num_coarse)
        b1 = int(args.fine_per_coarse)
        geom = make_affine_nested(
            num_coarse=b0,
            num_fine_per_coarse=b1,
            coarse_rank=4,
            fine_rank=2,
            ambient_dim=40,
            fine_label_order=None,
            seed=int(args.data_seed),
            dtype=torch.float32,
        )
        xtr, yftr, yctr = geom.sample(
            int(args.samples_per_fine),
            mean_scale=float(args.mean_scale),
            fine_scale=float(args.fine_scale),
            parent_spread=float(args.parent_spread),
            noise_std=float(args.bg_std),
            seed=int(args.data_seed) + 101,
            dtype=torch.float32,
        )
        xte, yfte, ycte = geom.sample(
            int(args.test_per_fine),
            mean_scale=float(args.mean_scale),
            fine_scale=float(args.fine_scale),
            parent_spread=float(args.parent_spread),
            noise_std=float(args.bg_std),
            seed=int(args.data_seed) + 202,
            dtype=torch.float32,
        )
        # Fine labels are a permutation of 0..b0*b1-1, so global label set is 0..kf_total-1.
        kf_total = b0 * b1
        groups = geom.groups
        coarse_of_fine = list(geom.coarse_of_fine)
        src = "synthetic affine nested subspaces (simulated; NOT real CIFAR/MNIST data)"
        return xtr, yftr, yctr, xte, yfte, ycte, groups, coarse_of_fine, kf_total, b0, src

    # Real datasets (offline-first local loaders).
    imgs_tr, yftr, yctr = load_dataset(args.dataset, args.data_root, train=True, download=bool(args.download))
    imgs_te, yfte, ycte = load_dataset(args.dataset, args.data_root, train=False, download=bool(args.download))
    imgs_tr = imgs_tr.reshape(imgs_tr.shape[0], -1)
    imgs_te = imgs_te.reshape(imgs_te.shape[0], -1)
    ntr = min(int(args.train_samples), int(imgs_tr.shape[0]))
    nte = min(int(args.test_samples), int(imgs_te.shape[0]))
    groups = coarse_groups_for(args.dataset)
    coarse_of_fine = list(fine_to_coarse_table(args.dataset))
    kf_total = len(coarse_of_fine)
    b0 = len(coarse_names(args.dataset))
    src = f"local dataset {args.dataset} loaded offline from {args.data_root} (subset train={ntr}, test={nte})"
    return imgs_tr[:ntr], yftr[:ntr], yctr[:ntr], imgs_te[:nte], yfte[:nte], ycte[:nte], groups, coarse_of_fine, kf_total, b0, src


def train_one_arm(
    arm: str,
    xtr,
    yn,
    y_train_coarse,
    groups: list[list[int]],
    kf_total: int,
    b0: int,
    *,
    args: argparse.Namespace,
    seed: int,
):
    """Train one arm on (xtr, yn) and return trained model + training info (clean labels unused here)."""
    import torch
    from torch import nn
    from torch.nn import functional as F

    from hierarchy import (
        build_label_tree,
        evaluate_tree,
        leaf_nodes,
        leaf_probs_from_membership,
        make_flat_tree,
    )
    from train_model import MLPEncoder

    torch.manual_seed(int(seed))
    in_dim = int(xtr.shape[1])
    fd = int(args.fd)
    root_hier = build_label_tree(groups)
    root_flat = make_flat_tree(kf_total)
    n_coarse_children = len(root_hier.children)

    class HierModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = MLPEncoder(in_dim=in_dim, feat_dim=fd, hidden=int(args.hidden), normalize=True)
            self.clf = nn.Linear(fd, kf_total)
            self.r0 = nn.Linear(fd, n_coarse_children)
            self.r1 = nn.ModuleList(
                [nn.Linear(fd, len(root_hier.children[c].children)) for c in range(n_coarse_children)]
            )

        def cond_hier(self, zc):
            zt = zc.T  # (B, fd)
            cm = {root_hier: F.softmax(self.r0(zt), dim=-1)}
            for c, ch in enumerate(root_hier.children):
                cm[ch] = F.softmax(self.r1[c](zt), dim=-1)
            return cm

    model = HierModel()
    opt = torch.optim.Adam(model.parameters(), lr=float(args.lr))
    steps = int(args.steps)
    eps = float(args.eps)
    loss_hist: list[float] = []

    for _ in range(steps):
        zc = model.encoder(xtr)  # (fd, N) unit-norm columns
        if arm == "label_ce":
            loss = F.cross_entropy(model.clf(zc.T), yn)
        elif arm == "mcr2_hard":
            # mcr2 supervised Π on a flat tree of fine classes from noisy labels.
            oh = F.one_hot(yn, num_classes=kf_total).to(dtype=zc.dtype)
            st = evaluate_tree(zc, root_flat, {root_flat: oh}, eps=eps, label_cost="none")
            # st.code_length == sum P_l R_l (= Rc, mcr2 compress term) and st.r_root == R_root.
            loss = st.code_length - st.r_root
        elif arm == "flat_zentropy_ce":
            qf = F.softmax(model.clf(zc.T), dim=-1)
            st = evaluate_tree(zc, root_flat, {root_flat: qf}, eps=eps, label_cost=str(args.flat_label_cost))
            lp = leaf_probs_from_membership(st.membership, root_flat, kf_total)
            loss = (st.code_length - st.r_root) + float(args.ce_weight) * F.nll_loss(lp.clamp_min(1e-12).log(), yn)
        elif arm == "hier_zentropy_ce":
            cm = model.cond_hier(zc)
            st = evaluate_tree(zc, root_hier, cm, eps=eps, label_cost="soft")
            lp = leaf_probs_from_membership(st.membership, root_hier, kf_total)
            loss = (st.code_length - st.r_root) + float(args.ce_weight) * F.nll_loss(lp.clamp_min(1e-12).log(), yn)
        elif arm == "hier_mcr2_ce":
            cm = model.cond_hier(zc)
            st = evaluate_tree(zc, root_hier, cm, eps=eps, label_cost="none")
            # Note: label_cost='none' makes code_len_root = sum_l P_l R_l (pure MCR2 leaf rate compression).
            lp = leaf_probs_from_membership(st.membership, root_hier, kf_total)
            loss = (st.code_length - st.r_root) + float(args.ce_weight) * F.nll_loss(lp.clamp_min(1e-12).log(), yn)
        elif arm == "flat_mcr2_ce":
            qf = F.softmax(model.clf(zc.T), dim=-1)
            st = evaluate_tree(zc, root_flat, {root_flat: qf}, eps=eps, label_cost="none")
            lp = leaf_probs_from_membership(st.membership, root_flat, kf_total)
            loss = (st.code_length - st.r_root) + float(args.ce_weight) * F.nll_loss(lp.clamp_min(1e-12).log(), yn)
        elif arm in ("hier_mcr2_multirate_ce", "hier_zentropy_multirate_ce"):
            lc = "none" if arm == "hier_mcr2_multirate_ce" else "soft"
            cm = model.cond_hier(zc)
            st = evaluate_tree(
                zc, root_hier, cm, eps=eps, label_cost=lc,
                intermediate_rate_weight=float(getattr(args, "intermediate_rate_weight", 1.0)),
                info_cost_weight=float(getattr(args, "info_cost_weight", 1.0)),
            )
            lp = leaf_probs_from_membership(st.membership, root_hier, kf_total)
            loss = (st.code_length - st.r_root) + float(args.ce_weight) * F.nll_loss(lp.clamp_min(1e-12).log(), yn)
        else:
            raise ValueError(f"unknown arm {arm!r}; valid arms: {ALL_ARMS}")
        opt.zero_grad()
        loss.backward()
        opt.step()
        loss_hist.append(float(loss.detach().item()))

    model.eval()
    return model


def evaluate_on_clean_test(model, arm: str, xte, y_te_fine, y_te_coarse, groups, kf_total: int, b0: int) -> dict:
    import torch

    from diagnostics import kmeans_labels, partition_metrics

    with torch.no_grad():
        zte = model.encoder(xte)  # (fd, N_test)
        # Uniform label-free clustering on learned test features across ALL arms:
        # pure-PyTorch k-means with k=kf_total clusters on Z_test.T, matched via Hungarian algorithm.
        pred_km_fine = kmeans_labels(zte.T, k=kf_total, n_iters=25, seed=1234)
        pm_f = partition_metrics(y_te_fine.tolist(), pred_km_fine.tolist())
        metrics = {
            "kmeans_fine_acc": pm_f["acc"],
            "kmeans_fine_nmi": pm_f["nmi"],
            "kmeans_fine_ari": pm_f["ari"],
            "kmeans_fine_purity": pm_f["purity"],
        }
        if arm == "label_ce":
            # Extra reference column (only for label_ce, reported separately from uniform metrics):
            direct_cls = model.clf(zte.T).argmax(-1)
            metrics["classifier_direct_fine_acc"] = float((direct_cls == y_te_fine).float().mean().item())
    return metrics


def run_from_args(args: argparse.Namespace) -> dict:
    import torch

    from label_noise import corrupt_labels

    torch.set_num_threads(min(4, torch.get_num_threads()))
    xtr, yftr, yctr, xte, yfte, ycte, groups, coarse_of_fine, kf_total, b0, src = _load_problem_data(args)
    scenarios = parse_scenarios(args.scenarios, float(args.noise_rate))
    arms = [a.strip() for a in str(args.arms).split(",") if a.strip()]
    for a in arms:
        if a not in ALL_ARMS:
            raise ValueError(f"unknown arm {a!r}; valid choices: {ALL_ARMS}")

    print(f"Data source: {src}")
    print(f"Train samples: {xtr.shape[0]} | Clean test samples: {xte.shape[0]} | Fine classes: {kf_total} | Coarse classes: {b0}")
    print("Evaluation for all arms: pure-PyTorch k-means (label-free) on learned Z_test, Hungarian-matched to clean test labels.")

    results: dict[str, dict] = {}
    for si, (mode, rate) in enumerate(scenarios):
        yn = (
            yftr.clone()
            if mode == "clean" or rate == 0.0
            else corrupt_labels(
                yftr,
                mode=mode,
                rate=rate,
                num_classes=kf_total,
                coarse_of_fine=coarse_of_fine,
                seed=int(args.noise_seed) + 37 * si,
            )
        )
        realized_fine_flip = float((yn != yftr).float().mean().item())
        key = f"{mode}@{rate:g}"
        print(f"\nScenario {key}: realized fine label flip on training set = {realized_fine_flip:.3f}")
        results[key] = {
            "noise_mode": mode,
            "requested_noise_rate": rate,
            "realized_fine_flip_rate_on_train": realized_fine_flip,
            "arms": {},
        }
        for ai, arm in enumerate(arms):
            t0 = time.time()
            per_seed: list[dict] = []
            for s in range(int(args.seeds)):
                sd = int(args.seed) + 1009 * s
                model = train_one_arm(
                    arm, xtr, yn, yctr, groups, kf_total, b0, args=args, seed=sd
                )
                m = evaluate_on_clean_test(model, arm, xte, yfte, ycte, groups, kf_total, b0)
                per_seed.append(m)
            avg = {k: sum(d[k] for d in per_seed) / len(per_seed) for k in per_seed[0]}
            m_mean = avg["kmeans_fine_acc"]
            avg["std_across_seeds_kmeans_fine_acc"] = (
                sum((d["kmeans_fine_acc"] - m_mean) ** 2 for d in per_seed) / len(per_seed)
            ) ** 0.5
            avg["per_seed_kmeans_fine_acc"] = [d["kmeans_fine_acc"] for d in per_seed]
            results[key]["arms"][arm] = avg
            extra = f" (separate label_ce head acc={avg['classifier_direct_fine_acc']:.3f})" if "classifier_direct_fine_acc" in avg else ""
            print(f"  {arm:18s} kmeans fine ACC={avg['kmeans_fine_acc']:.3f} purity={avg['kmeans_fine_purity']:.3f} "
                  f"NMI={avg['kmeans_fine_nmi']:.3f} ARI={avg['kmeans_fine_ari']:.3f}{extra} [{time.time() - t0:.2f}s]")

    out = {
        "experiment": "run_experiment (end-to-end encoder on noisy training labels)",
        "data_source": src,
        "evaluation_protocol": (
            "Training uses ONLY y_train_noisy (or noisy membership Pi from it). Test features Z_test are clustered "
            "by pure-PyTorch k-means (k=kf_total) without labels; predicted clusters are Hungarian-matched to CLEAN "
            "held-out fine test labels to compute ACC/NMI/ARI/purity identically for every arm."
        ),
        "num_train_samples": int(xtr.shape[0]),
        "num_test_samples": int(xte.shape[0]),
        "kf_total": kf_total,
        "b0": b0,
        "eps": float(args.eps),
        "steps": int(args.steps),
        "seeds": int(args.seeds),
        "groups": groups,
        "coarse_of_fine": coarse_of_fine,
        "default_arms_mainline_a": list(DEFAULT_ARMS),
        "arms_run": arms,
        "intermediate_rate_weight": float(args.intermediate_rate_weight),
        "info_cost_weight": float(args.info_cost_weight),
        "geometry_config": {
            "mean_scale": float(getattr(args, "mean_scale", 5.0)),
            "fine_scale": float(getattr(args, "fine_scale", 0.8)),
            "parent_spread": float(getattr(args, "parent_spread", 0.2)),
            "bg_std": float(getattr(args, "bg_std", 0.03)),
            "data_seed": int(getattr(args, "data_seed", 123)),
        },
        "std_convention": "std_across_seeds_kmeans_fine_acc is population std over the per-seed kmeans fine ACC values; per_seed_kmeans_fine_acc lists all seed values in run order.",
        "results_by_scenario": results,
    }
    if args.out_json:
        outp = Path(args.out_json)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"\nSaved measured results JSON to {outp}")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    run_from_args(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
