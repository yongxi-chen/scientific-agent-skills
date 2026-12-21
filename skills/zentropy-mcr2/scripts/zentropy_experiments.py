#!/usr/bin/env python3
"""CPU-runnable synthetic experiments for fixed features Z: rates, MM/BA, label noise, and split/merge.

Examples (all offline, no downloads, small CPU defaults):
    python scripts/zentropy_experiments.py --experiment fixed-z
    python scripts/zentropy_experiments.py --experiment eps-sweep
    python scripts/zentropy_experiments.py --experiment split-merge

All reported metrics are computed from the actual executed run. Labels used by
``--noise-rate`` / ``--noise-modes`` are corrupted ONLY on the partition training
signal; evaluation metrics always compare the resulting partition memberships
against the CLEAN synthetic ground-truth labels.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Zentropy-MCR2 fixed-Z coding-rate, partition, and label-noise experiments (CPU, offline).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--experiment",
        choices=["fixed-z", "hierarchy-ablation", "eps-sweep", "split-merge"],
        default="fixed-z",
        help="Which experiment to run (default: fixed-z label-noise partition refinement).",
    )
    # Fixed-Z experiment options.
    p.add_argument("--noise-modes", type=str, default="symmetric,mcr2_uniform,within_superclass,cross_superclass",
                   help="Comma-separated noise modes for fixed-z: symmetric,pairflip,mcr2_uniform,within_superclass,cross_superclass or clean.")
    p.add_argument("--noise-rate", type=float, default=0.4, help="Noise rate parameter eta in [0, 1] for label corruption.")
    p.add_argument("--num-coarse", type=int, default=4, help="Number of coarse subspaces in fixed-z benchmark.")
    p.add_argument("--fine-per-coarse", type=int, default=3, help="Number of fine subspaces per coarse subspace.")
    p.add_argument("--coarse-rank", type=int, default=8, help="Intrinsic rank of each coarse subspace.")
    p.add_argument("--fine-rank", type=int, default=2, help="Intrinsic rank of each fine subspace.")
    p.add_argument("--ambient-dim", type=int, default=40, help="Ambient feature dimension d for fixed-z.")
    p.add_argument("--samples-per-fine", type=int, default=60, help="Samples per fine subspace on fixed Z.")
    p.add_argument("--fine-scale", type=float, default=1.5, help="Std along fine subspace directions.")
    p.add_argument("--parent-spread", type=float, default=0.4, help="Std along complementary coarse subspace directions.")
    p.add_argument("--bg-std", type=float, default=0.08, help="Ambient background Gaussian noise std.")
    p.add_argument("--eps", type=float, default=0.5, help="Resolution epsilon (coding rate uses d/eps^2).")
    p.add_argument("--mm-iters", type=int, default=50, help="MM/BA iterations for flat membership optimization.")
    p.add_argument("--mm-sweeps", type=int, default=4, help="Sweeps for nested local MM/BA refinement.")
    p.add_argument("--mm-iters-per-node", type=int, default=15, help="MM/BA iterations per node per sweep.")
    p.add_argument("--mm-eta", type=float, default=10.0, help="Initial mirror-descent step size eta0.")
    p.add_argument("--seed", type=int, default=11, help="Base random seed.")
    # hierarchy-ablation options (paired multi-seed A vs B comparison on fixed Z):
    p.add_argument("--seeds", type=int, default=5,
                   help="Number of paired trial seeds for hierarchy-ablation (each seed has its own geometry "
                        "and corruption draw, shared across all arms of that seed).")
    p.add_argument("--intermediate-rate-weight", type=float, default=1.0,
                   help="Option B weight alpha on intermediate non-root internal coding rates (sum P_w R_w) "
                        "in nested_guardB_* arms and B-weighted code_length evaluation.")
    p.add_argument("--info-cost-weight", type=float, default=1.0,
                   help="Multiplier on info_cost in nested_guardB_* global code_length (A arms stay at 1.0).")
    # eps-sweep options.
    p.add_argument("--eps-list", type=str, default="0.05,0.1,0.2,0.5,1,2,5,20",
                   help="Comma-separated eps resolutions for eps-sweep.")
    p.add_argument("--orth-subspaces", type=int, default=4, help="Number of orthogonal subspaces for eps-sweep/split-merge.")
    p.add_argument("--orth-rank", type=int, default=3, help="Rank of each orthogonal subspace.")
    p.add_argument("--orth-dim", type=int, default=16, help="Ambient dimension for eps-sweep/split-merge.")
    p.add_argument("--variance", type=float, default=2.0, help="Signal variance along subspaces for eps-sweep.")
    p.add_argument("--background", type=float, default=0.05, help="Isotropic background variance for eps-sweep.")
    # split-merge options.
    p.add_argument("--split-max-depth", type=int, default=2, help="Maximum tree depth for top_down_split.")
    p.add_argument("--split-branching", type=int, default=2, help="Children per split in top_down_split.")
    # Shared output options.
    p.add_argument("--out-json", type=str, default=None, help="Optional path to save results JSON (parent dirs created).")
    return p


def run_fixed_z(args: argparse.Namespace) -> dict:
    import torch

    from diagnostics import partition_metrics
    from hierarchy import (
        TreeNode,
        build_label_tree,
        cond_from_labels,
        evaluate_tree,
        leaf_nodes,
        make_flat_tree,
        propagate_pi,
    )
    from label_noise import corrupt_labels
    from partition_opt import optimize_cond_mm_ba, refine_tree_local_mm_ba
    from subspace_sim import make_nested_subspaces

    torch.set_num_threads(min(4, torch.get_num_threads()))
    dtype = torch.float64
    b0 = int(args.num_coarse)
    b1 = int(args.fine_per_coarse)
    lf_total = b0 * b1
    # Deterministic non-contiguous fine label placement across coarse groups:
    # position pos (coarse c = pos // b1) receives fine label perm[pos].
    g_perm = torch.Generator(device="cpu").manual_seed(int(args.seed) + 777)
    fine_labels = torch.randperm(lf_total, generator=g_perm).tolist()

    ns = make_nested_subspaces(
        num_coarse=b0,
        num_fine_per_coarse=b1,
        coarse_rank=int(args.coarse_rank),
        fine_rank=int(args.fine_rank),
        ambient_dim=int(args.ambient_dim),
        seed=int(args.seed) + 6,
        fine_labels=fine_labels,
        dtype=dtype,
    )
    z, y_fine, y_coarse = ns.sample(
        int(args.samples_per_fine),
        fine_scale=float(args.fine_scale),
        parent_spread=float(args.parent_spread),
        noise_std=float(args.bg_std),
        seed=int(args.seed),
        dtype=dtype,
    )
    groups = ns.groups()  # groups[c] = fine label values in coarse group c
    coarse_of_fine = [0] * lf_total
    for c, flist in enumerate(groups):
        for fl in flist:
            coarse_of_fine[fl] = c
    coarse_of_fine_t = torch.tensor(coarse_of_fine, dtype=torch.long)

    root_nested = build_label_tree(groups)
    # Make sure all fine labels lie in 0..lf_total-1 (they do by construction: permutation of 0..L-1).
    root_flat = make_flat_tree(lf_total)
    fl_nodes_flat = list(root_flat.children)  # leaf l has .label = l
    lnodes_nested = leaf_nodes(root_nested)
    nested_leaf_ids = torch.tensor([int(l.label) for l in lnodes_nested], dtype=torch.long)

    m = int(z.shape[1])
    eps = float(args.eps)
    modes = [s.strip() for s in str(args.noise_modes).split(",") if s.strip()]
    all_results: dict[str, dict] = {}

    def _tree_metrics(pred_fine_labels) -> dict[str, float]:
        pf_list = [int(v) for v in pred_fine_labels.tolist()]
        pc_list = [int(coarse_of_fine_t[v].item()) for v in pred_fine_labels.tolist()]
        pf = partition_metrics(y_fine.tolist(), pf_list)
        pc = partition_metrics(y_coarse.tolist(), pc_list)
        return {
            "fine_acc": pf["acc"],
            "fine_purity": pf["purity"],
            "fine_nmi": pf["nmi"],
            "fine_ari": pf["ari"],
            "coarse_acc": pc["acc"],
        }

    for mi, mode in enumerate(modes):
        yn = (
            y_fine.clone()
            if mode == "clean"
            else corrupt_labels(
                y_fine,
                mode=mode,
                rate=float(args.noise_rate),
                num_classes=lf_total,
                coarse_of_fine=coarse_of_fine,
                seed=int(args.seed) + 1000 + mi * 31,
            )
        )
        realized_flip = float((yn != y_fine).float().mean().item())
        realized_coarse_flip = float((coarse_of_fine_t[yn] != y_coarse).float().mean().item())
        entry: dict = {
            "realized_fine_flip_rate": realized_flip,
            "realized_coarse_flip_rate": realized_coarse_flip,
            "arms": {},
        }

        print(f"\nNoise mode={mode} requested_rate={args.noise_rate:.3f} "
              f"realized_fine_flip={realized_flip:.3f} realized_coarse_flip={realized_coarse_flip:.3f}")

        # Arm 0: mcr2-style hard one-hot Pi directly from y_noisy (no refinement).
        q_hard = torch.nn.functional.one_hot(yn, num_classes=lf_total).to(dtype=dtype)
        m_init = _tree_metrics(yn)
        entry["arms"]["mcr2_hard_init"] = m_init
        print(f"  {'mcr2_hard_init':27s} fine ACC={m_init['fine_acc']:.3f} NMI={m_init['fine_nmi']:.3f} "
              f"ARI={m_init['fine_ari']:.3f} | coarse ACC={m_init['coarse_acc']:.3f}")

        # Arm 1: flat star tree (P_root=1 fixed => minimizing sum P_l R_l = minimizing Rc = mcr2 pure compression).
        cflat0 = cond_from_labels(root_flat, yn, smoothing=0.05)[root_flat]
        res_f_rc = optimize_cond_mm_ba(
            z, torch.ones(m, dtype=dtype), lf_total, eps,
            cond_init=cflat0, label_cost="none", n_iters=int(args.mm_iters), eta0=float(args.mm_eta),
        )
        q1 = res_f_rc.cond
        st_f1 = evaluate_tree(z, root_flat, {root_flat: q1}, eps=eps, label_cost="soft")
        pred1 = torch.tensor([l.label for l in fl_nodes_flat])[q1.argmax(-1)]
        m1 = _tree_metrics(pred1)
        m1["objective_value"] = res_f_rc.objective_history[-1]
        m1["objective_initial"] = res_f_rc.objective_history[0]
        m1["local_objective_monotone"] = all(
            b <= a + 1e-9 for a, b in zip(res_f_rc.objective_history[:-1], res_f_rc.objective_history[1:])
        )
        m1["code_length_eval_soft_on_flat"] = float(st_f1.code_length.item())
        entry["arms"]["flat_mcr2_rc_mm_ba"] = m1
        print(f"  {'flat_mcr2_rc_mm_ba':27s} fine ACC={m1['fine_acc']:.3f} NMI={m1['fine_nmi']:.3f} "
              f"ARI={m1['fine_ari']:.3f} | coarse ACC={m1['coarse_acc']:.3f} | L(MM/BA) {m1['objective_initial']:.2f} -> {m1['objective_value']:.2f}")

        # Arm 2: flat star tree with soft label-info MI cost Lambda_v in local objective.
        res_f_s = optimize_cond_mm_ba(
            z, torch.ones(m, dtype=dtype), lf_total, eps,
            cond_init=cflat0, label_cost="soft", n_iters=int(args.mm_iters), eta0=float(args.mm_eta),
        )
        q2 = res_f_s.cond
        pred2 = torch.tensor([l.label for l in fl_nodes_flat])[q2.argmax(-1)]
        m2 = _tree_metrics(pred2)
        m2["objective_value"] = res_f_s.objective_history[-1]
        m2["objective_initial"] = res_f_s.objective_history[0]
        m2["local_objective_monotone"] = all(
            b <= a + 1e-9 for a, b in zip(res_f_s.objective_history[:-1], res_f_s.objective_history[1:])
        )
        entry["arms"]["flat_zentropy_mm_ba"] = m2
        print(f"  {'flat_zentropy_mm_ba':27s} fine ACC={m2['fine_acc']:.3f} NMI={m2['fine_nmi']:.3f} "
              f"ARI={m2['fine_ari']:.3f} | coarse ACC={m2['coarse_acc']:.3f} | L(MM/BA) {m2['objective_initial']:.2f} -> {m2['objective_value']:.2f}")

        # Arm 3: nested two-level tree, refine ONLY coarse->fine conds (root cond[root] fixed from noisy labels).
        cond0 = cond_from_labels(root_nested, yn, smoothing=0.05)
        res_leaf_only = refine_tree_local_mm_ba(
            z, root_nested, cond0, eps=eps, label_cost="soft",
            n_sweeps=int(args.mm_sweeps), n_iters_per_node=int(args.mm_iters_per_node),
            eta0=float(args.mm_eta), refine_root=False,
        )
        pi_l = propagate_pi(root_nested, res_leaf_only.cond)
        pmat_l = torch.stack([pi_l[l] for l in lnodes_nested], dim=1)
        pred_l_only = nested_leaf_ids[pmat_l.argmax(-1)]
        m3 = _tree_metrics(pred_l_only)
        entry["arms"]["nested_leaf_only_mm_ba"] = m3
        print(f"  {'nested_leaf_only_mm_ba':27s} fine ACC={m3['fine_acc']:.3f} NMI={m3['fine_nmi']:.3f} "
              f"ARI={m3['fine_ari']:.3f} | coarse ACC={m3['coarse_acc']:.3f} | (root cond held fixed)")

        # Arm 4: nested two-level tree, refine root cond[root] AND coarse conds with label_cost='soft'.
        cond0_all = cond_from_labels(root_nested, yn, smoothing=0.05)
        res_nest = refine_tree_local_mm_ba(
            z, root_nested, cond0_all, eps=eps, label_cost="soft",
            n_sweeps=int(args.mm_sweeps), n_iters_per_node=int(args.mm_iters_per_node),
            eta0=float(args.mm_eta), refine_root=True,
        )
        cm_n = res_nest.cond
        pi_n = propagate_pi(root_nested, cm_n)
        pmat_n = torch.stack([pi_n[l] for l in lnodes_nested], dim=1)
        pred_n = nested_leaf_ids[pmat_n.argmax(-1)]
        m4 = _tree_metrics(pred_n)
        st_init_n = evaluate_tree(z, root_nested, cond0_all, eps=eps, label_cost="soft")
        st_final_n = evaluate_tree(z, root_nested, cm_n, eps=eps, label_cost="soft")
        m4["code_len_root_before"] = float(st_init_n.code_length.item())
        m4["code_len_root_after"] = float(st_final_n.code_length.item())
        m4["gain_before"] = float(st_init_n.gain.item())
        m4["gain_after"] = float(st_final_n.gain.item())
        entry["arms"]["nested_zentropy_mm_ba"] = m4
        print(f"  {'nested_zentropy_mm_ba':27s} fine ACC={m4['fine_acc']:.3f} NMI={m4['fine_nmi']:.3f} "
              f"ARI={m4['fine_ari']:.3f} | coarse ACC={m4['coarse_acc']:.3f} | code_len {m4['code_len_root_before']:.2f} -> {m4['code_len_root_after']:.2f}")

        all_results[mode] = entry

    out = {
        "experiment": "fixed-z",
        "data_source": "synthetic_nested_subspaces (simulated; not real-world data)",
        "d": int(z.shape[0]),
        "m": m,
        "num_coarse": b0,
        "num_fine": lf_total,
        "groups": groups,
        "eps": eps,
        "results_by_noise_mode": all_results,
    }
    if args.out_json:
        outp = Path(args.out_json)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"Saved JSON results to {outp}")
    return out


def run_hierarchy_ablation(args: argparse.Namespace) -> dict:
    """Paired multi-seed fixed-Z comparison of mainline A vs option B (intermediate coding rates).

    All arms within one (seed, noise_mode) pair share the exact same simulated geometry,
    corrupted training labels ``yn`` (never used inside optimization objectives), and
    0.05-smoothed label initial ``cond``. Labels are evaluated only after optimization
    via permutation-invariant Hungarian metrics on leaf membership ``pi_l`` predictions
    (uniform argmax over propagated leaf memberships mapped to leaf ``.label``).
    """
    import torch

    from diagnostics import partition_metrics
    from hierarchy import (
        build_label_tree,
        cond_from_labels,
        evaluate_tree,
        leaf_nodes,
        make_flat_tree,
        propagate_pi,
    )
    from label_noise import corrupt_labels
    from partition_opt import optimize_cond_mm_ba, refine_tree_local_mm_ba
    from subspace_sim import make_nested_subspaces

    torch.set_num_threads(min(4, torch.get_num_threads()))
    dtype = torch.float64
    b0 = int(args.num_coarse)
    b1 = int(args.fine_per_coarse)
    lf_total = b0 * b1
    n_seeds = int(args.seeds)
    if n_seeds < 1:
        raise ValueError(f"--seeds must be >= 1, got {n_seeds}")
    alpha = float(args.intermediate_rate_weight)
    info_w = float(args.info_cost_weight)
    if alpha < 0.0 or info_w < 0.0:
        raise ValueError("intermediate_rate_weight and info_cost_weight must be >= 0")
    rate = float(args.noise_rate)
    eps = float(args.eps)

    canon_order = ("clean", "symmetric", "mcr2_uniform", "within_superclass", "cross_superclass", "pairflip")
    seed_offsets = {"clean": 0, "symmetric": 1, "mcr2_uniform": 2, "within_superclass": 3, "cross_superclass": 4, "pairflip": 5}
    req = {s.strip() for s in str(args.noise_modes).split(",") if s.strip()}
    unknown = sorted(m for m in req if m not in canon_order)
    if unknown:
        raise ValueError(f"unknown noise modes for hierarchy-ablation: {unknown}; choose from {list(canon_order)}")
    modes = [m for m in canon_order if m in req]
    if not modes:
        raise ValueError("noise_modes is empty")

    arms_order = [
        "noisy_init",
        "flat_none", "flat_soft",
        "nested_local_none", "nested_local_soft",
        "nested_guardA_none", "nested_guardB_none",
        "nested_guardA_soft", "nested_guardB_soft",
    ]
    arm_descriptions = {
        "noisy_init": "Corrupted training labels yn directly (no optimization baseline).",
        "flat_none": "Flat star tree, local MM/BA label_cost='none' (pure Rc on leaf children).",
        "flat_soft": "Flat star tree, local MM/BA label_cost='soft' (Lambda_root + Rc).",
        "nested_local_none": "Mainline A local updates on 2-level tree, local label_cost='none', all nodes refined, global_guard=False.",
        "nested_local_soft": "Mainline A local updates on 2-level tree, local label_cost='soft', all nodes refined, global_guard=False (same as fixed-z nested_zentropy_mm_ba).",
        "nested_guardA_none": "Local label_cost='none' proposals on 2-level tree, guarded by A global code_length (intermediate_rate_weight=0), global_guard=True.",
        "nested_guardB_none": "Same local label_cost='none' proposals, guarded by B global code_length (includes alpha * sum P_w R_w on non-root internal nodes), global_guard=True.",
        "nested_guardA_soft": "Local label_cost='soft' proposals on 2-level tree, guarded by A global code_length (intermediate_rate_weight=0, info_cost_weight=1), global_guard=True.",
        "nested_guardB_soft": "Same local label_cost='soft' proposals, guarded by B global code_length (intermediate_rate_weight=alpha, info_cost_weight from flag), global_guard=True.",
    }

    metric_keys = ("fine_acc", "fine_purity", "fine_nmi", "fine_ari", "coarse_acc")
    per_mode_store: dict[str, dict] = {
        m: {"flips": [], "coarse_flips": [], "seeds": [], "arm_metrics": {a: [] for a in arms_order},
            "arm_extra": {a: [] for a in arms_order if a != "noisy_init"}}
        for m in modes
    }

    for si in range(n_seeds):
        trial_seed = int(args.seed) + 10007 * si
        g_perm = torch.Generator(device="cpu").manual_seed(trial_seed + 777)
        fine_labels = torch.randperm(lf_total, generator=g_perm).tolist()
        ns = make_nested_subspaces(
            num_coarse=b0, num_fine_per_coarse=b1,
            coarse_rank=int(args.coarse_rank), fine_rank=int(args.fine_rank),
            ambient_dim=int(args.ambient_dim),
            seed=trial_seed + 6, fine_labels=fine_labels, dtype=dtype,
        )
        z, y_fine, y_coarse = ns.sample(
            int(args.samples_per_fine),
            fine_scale=float(args.fine_scale), parent_spread=float(args.parent_spread),
            noise_std=float(args.bg_std), seed=trial_seed, dtype=dtype,
        )
        groups = ns.groups()
        coarse_of_fine = [0] * lf_total
        for c, flist in enumerate(groups):
            for fl in flist:
                coarse_of_fine[fl] = c
        coarse_of_fine_t = torch.tensor(coarse_of_fine, dtype=torch.long)

        root_flat = make_flat_tree(lf_total)
        root_nested = build_label_tree(groups)
        lflat = leaf_nodes(root_flat)
        lnested = leaf_nodes(root_nested)
        lab_flat = torch.tensor([int(l.label) for l in lflat], dtype=torch.long)
        lab_nest = torch.tensor([int(l.label) for l in lnested], dtype=torch.long)
        m = int(z.shape[1])
        ones_m = torch.ones(m, dtype=dtype)

        def _metrics(pred) -> dict[str, float]:
            pf_list = [int(v) for v in pred.tolist()]
            pc_list = [int(coarse_of_fine_t[v].item()) for v in pf_list]
            pf = partition_metrics(y_fine.tolist(), pf_list)
            pc = partition_metrics(y_coarse.tolist(), pc_list)
            return {
                "fine_acc": float(pf["acc"]),
                "fine_purity": float(pf["purity"]),
                "fine_nmi": float(pf["nmi"]),
                "fine_ari": float(pf["ari"]),
                "coarse_acc": float(pc["acc"]),
            }

        def _pred_from_map(root, cond_map, leaves, labels_t) -> torch.Tensor:
            pi = propagate_pi(root, cond_map)
            pmat = torch.stack([pi[l] for l in leaves], dim=1)
            return labels_t[pmat.argmax(dim=-1)]

        for mode in modes:
            yn = (
                y_fine.clone() if mode == "clean" else corrupt_labels(
                    y_fine, mode=mode, rate=rate, num_classes=lf_total,
                    coarse_of_fine=coarse_of_fine,
                    seed=trial_seed + 50000 + 131 * seed_offsets[mode],
                )
            )
            st_mode = per_mode_store[mode]
            st_mode["flips"].append(float((yn != y_fine).float().mean().item()))
            st_mode["coarse_flips"].append(float((coarse_of_fine_t[yn] != y_coarse).float().mean().item()))
            st_mode["seeds"].append(int(trial_seed))
            st_mode["arm_metrics"]["noisy_init"].append(_metrics(yn))

            # 1) Flat local MM/BA arms (label_cost = none, soft).
            for fname, lc in (("flat_none", "none"), ("flat_soft", "soft")):
                q0 = cond_from_labels(root_flat, yn, smoothing=0.05)[root_flat]
                res = optimize_cond_mm_ba(
                    z, ones_m, lf_total, eps, cond_init=q0, label_cost=lc,
                    n_iters=int(args.mm_iters), eta0=float(args.mm_eta), seed=trial_seed + 3,
                )
                cm = {root_flat: res.cond}
                st_a = evaluate_tree(z, root_flat, cm, eps=eps, label_cost=lc)
                mdict = _metrics(_pred_from_map(root_flat, cm, lflat, lab_flat))
                st_mode["arm_metrics"][fname].append(mdict)
                st_mode["arm_extra"][fname].append({
                    "code_length_initial": float(evaluate_tree(z, root_flat, {root_flat: q0}, eps=eps, label_cost=lc).code_length.item()),
                    "code_length_final": float(st_a.code_length.item()),
                    "local_monotone": bool(all(b <= a + 1e-9 for a, b in zip(res.objective_history[:-1], res.objective_history[1:]))),
                    "sweep_global_monotone": True,
                    "global_guard_rejections": 0,
                })

            # 2) Nested local MM/BA arms: unguarded A, and A vs B global-guarded at label_cost none and soft.
            configs = [
                ("nested_local_none", "none", 0.0, 1.0, False),
                ("nested_local_soft", "soft", 0.0, 1.0, False),
                ("nested_guardA_none", "none", 0.0, 1.0, True),
                ("nested_guardB_none", "none", alpha, info_w, True),
                ("nested_guardA_soft", "soft", 0.0, 1.0, True),
                ("nested_guardB_soft", "soft", alpha, info_w, True),
            ]
            for aname, lc, a_w, lw, use_guard in configs:
                cond0 = cond_from_labels(root_nested, yn, smoothing=0.05)
                st_bef = evaluate_tree(z, root_nested, cond0, eps=eps, label_cost=lc,
                                       intermediate_rate_weight=a_w, info_cost_weight=lw)
                res = refine_tree_local_mm_ba(
                    z, root_nested, cond0, eps=eps, label_cost=lc,
                    n_sweeps=int(args.mm_sweeps), n_iters_per_node=int(args.mm_iters_per_node),
                    eta0=float(args.mm_eta), refine_root=True, seed=trial_seed,
                    intermediate_rate_weight=a_w, info_cost_weight=lw, global_guard=use_guard,
                )
                st_aft = evaluate_tree(z, root_nested, res.cond, eps=eps, label_cost=lc,
                                       intermediate_rate_weight=a_w, info_cost_weight=lw)
                st_mode["arm_metrics"][aname].append(_metrics(_pred_from_map(root_nested, res.cond, lnested, lab_nest)))
                st_mode["arm_extra"][aname].append({
                    "code_length_initial": float(st_bef.code_length.item()),
                    "code_length_final": float(st_aft.code_length.item()),
                    "local_monotone": bool(all(
                        b <= a + 1e-9 for _, h in res.local_histories for a, b in zip(h[:-1], h[1:])
                    )),
                    "sweep_global_monotone": bool(all(b <= a + 1e-8 for a, b in zip(res.sweep_code_lengths[:-1], res.sweep_code_lengths[1:]))),
                    "global_guard_rejections": int(res.global_guard_rejections),
                })

            print(f"seed {si + 1}/{n_seeds} (trial_seed={trial_seed}) mode={mode} done: "
                  f"flat_none={st_mode['arm_metrics']['flat_none'][-1]['fine_acc']:.3f}, "
                  f"guardA_soft={st_mode['arm_metrics']['nested_guardA_soft'][-1]['fine_acc']:.3f}, "
                  f"guardB_soft={st_mode['arm_metrics']['nested_guardB_soft'][-1]['fine_acc']:.3f}")

    pairs = [
        ("nested_local_none", "flat_none"),
        ("nested_local_soft", "flat_soft"),
        ("nested_local_soft", "nested_local_none"),
        ("nested_guardB_none", "nested_guardA_none"),
        ("nested_guardB_soft", "nested_guardA_soft"),
        ("nested_guardB_soft", "flat_none"),
    ]

    results_by_mode: dict[str, dict] = {}
    for mode in modes:
        st_mode = per_mode_store[mode]
        summary: dict[str, dict[str, float]] = {}
        for arm in arms_order:
            recs = st_mode["arm_metrics"][arm]
            summ: dict[str, float] = {}
            for k in metric_keys:
                vals = [r[k] for r in recs]
                mu = sum(vals) / len(vals)
                summ[f"{k}_mean"] = mu
                summ[f"{k}_std"] = (sum((v - mu) ** 2 for v in vals) / len(vals)) ** 0.5
            if arm != "noisy_init":
                for ek in ("code_length_initial", "code_length_final", "global_guard_rejections"):
                    vals = [float(e[ek]) for e in st_mode["arm_extra"][arm]]
                    summ[f"{ek}_mean"] = sum(vals) / len(vals)
                summ["local_monotone_all"] = all(e["local_monotone"] for e in st_mode["arm_extra"][arm])
                summ["sweep_global_monotone_all"] = all(e["sweep_global_monotone"] for e in st_mode["arm_extra"][arm])
            summary[arm] = summ

        paired: dict[str, dict] = {}
        for a1, a2 in pairs:
            key = f"{a1}__minus__{a2}"
            diffs = [r1["fine_acc"] - r2["fine_acc"] for r1, r2 in zip(st_mode["arm_metrics"][a1], st_mode["arm_metrics"][a2])]
            mu = sum(diffs) / len(diffs)
            wins = sum(1 for d in diffs if d > 1e-12)
            losses = sum(1 for d in diffs if d < -1e-12)
            paired[key] = {
                "metric": "fine_acc",
                "order": f"{a1} minus {a2}",
                "mean_diff": mu,
                "std_diff": (sum((d - mu) ** 2 for d in diffs) / len(diffs)) ** 0.5,
                "wins": wins, "ties": len(diffs) - wins - losses, "losses": losses,
            }

        results_by_mode[mode] = {
            "realized_fine_flip_rate_mean": sum(st_mode["flips"]) / len(st_mode["flips"]),
            "realized_coarse_flip_rate_mean": sum(st_mode["coarse_flips"]) / len(st_mode["coarse_flips"]),
            "summary": summary,
            "paired_fine_acc_comparisons": paired,
            "per_seed": [
                {
                    "trial_seed": st_mode["seeds"][i],
                    "realized_fine_flip_rate": st_mode["flips"][i],
                    "arms": {
                        arm: {
                            **st_mode["arm_metrics"][arm][i],
                            **(st_mode["arm_extra"][arm][i] if arm != "noisy_init" else {}),
                        }
                        for arm in arms_order
                    },
                }
                for i in range(len(st_mode["seeds"]))
            ],
        }

    out = {
        "experiment": "hierarchy-ablation",
        "data_source": "synthetic zero-mean nested subspaces on fixed Z (simulated; paired seeds; NOT real CIFAR/MNIST data)",
        "seeds": n_seeds,
        "base_seed": int(args.seed),
        "noise_rate": rate,
        "eps": eps,
        "intermediate_rate_weight": alpha,
        "info_cost_weight": info_w,
        "protocol": (
            "Paired within each (trial_seed, noise_mode): all arms share identical simulated geometry Z, corrupted training labels yn, "
            "and initial cond from yn with smoothing=0.05. Objectives never see clean labels. Each seed draws its own geometry and its own "
            "label corruption (geometry seed trial_seed+6/sample trial_seed, noise seed offset fixed per canonical mode so subsetting modes "
            "does not change corruptions). Guarded arms use identical local MM/BA proposals per label_cost and differ only in the global "
            "code_length guard objective (A: intermediate_rate_weight=0, info_cost_weight=1; B: alpha and info_w from flags). Guarded arms "
            "accept a proposed node update iff global code_length does not increase (<= old + 1e-12). Prediction for all optimized arms is "
            "uniform argmax over propagated leaf memberships pi_l mapped to leaf .label. Metrics are Hungarian-matched vs clean y_fine."
        ),
        "arm_descriptions": arm_descriptions,
        "results_by_noise_mode": results_by_mode,
    }
    if args.out_json:
        outp = Path(args.out_json)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"Saved JSON results to {outp}")
    return out


def run_eps_sweep(args: argparse.Namespace) -> dict:
    import torch

    from coding_rate import coding_rate_from_covariance, effective_dimension
    from hierarchy import evaluate_tree
    from subspace_sim import make_orthogonal_benchmark, orthogonal_balanced_closed_form

    torch.set_num_threads(min(4, torch.get_num_threads()))
    bench = make_orthogonal_benchmark(
        num_subspaces=int(args.orth_subspaces),
        rank=int(args.orth_rank),
        ambient_dim=int(args.orth_dim),
        variance=float(args.variance),
        background=float(args.background),
        samples_per_subspace=int(args.samples_per_fine),
        seed=int(args.seed) + 3,
        dtype=torch.float64,
    )
    eps_vals = [float(s.strip()) for s in str(args.eps_list).split(",") if s.strip()]
    rows = []
    prev_deff = None
    print("eps | R_root(pop) R_root(closed) | Rc(pop) Rc(closed) | G_pop | G_sample | d_eff(pop)")
    max_r_err = 0.0
    max_g_err = 0.0
    for ev in eps_vals:
        # Population covariances evaluated through the actual Cholesky coding_rate_from_covariance function:
        r_root_pop_chol = float(coding_rate_from_covariance(bench.sigma_root, ev))
        rl_pop_chol = coding_rate_from_covariance(bench.sigmas, ev)  # shape (K,)
        leaf_pop_chol = float(rl_pop_chol.mean().item())
        g_pop_chol = r_root_pop_chol - leaf_pop_chol - float(torch.log(torch.tensor(float(int(args.orth_subspaces)), dtype=torch.float64)).item())
        # Finite sample estimate via evaluate_tree on sampled Z:
        st = evaluate_tree(bench.z, bench.root, bench.cond, eps=ev, label_cost="soft")
        g_sample = float(st.gain.item())
        cf = orthogonal_balanced_closed_form(
            int(args.orth_subspaces), int(args.orth_rank), int(args.orth_dim),
            float(args.variance), float(args.background), ev,
        )
        deff_pop = float(effective_dimension(bench.sigma_root, ev).item())
        max_r_err = max(max_r_err, abs(r_root_pop_chol - cf["r_root"]), abs(leaf_pop_chol - cf["r_leaf"]))
        max_g_err = max(max_g_err, abs(g_pop_chol - cf["gain_hard"]))
        if prev_deff is not None and deff_pop > prev_deff + 1e-9:
            raise RuntimeError("d_eff increased as eps increased; expected non-increasing in eps")
        prev_deff = deff_pop
        rows.append({
            "eps": ev,
            "r_root_pop_chol": r_root_pop_chol,
            "r_root_closed_form": cf["r_root"],
            "leaf_rate_pop_chol": leaf_pop_chol,
            "leaf_rate_closed_form": cf["r_leaf"],
            "g_pop_chol": g_pop_chol,
            "g_closed_form": cf["gain_hard"],
            "g_finite_sample": g_sample,
            "d_eff_root_pop": deff_pop,
        })
        print(f"{ev:5.3f} | {r_root_pop_chol:10.4f} {cf['r_root']:15.4f} | {leaf_pop_chol:7.4f} {cf['r_leaf']:10.4f} "
              f"| {g_pop_chol:6.3f} | {g_sample:9.3f} | {deff_pop:10.4f}")
    print(f"max |Cholesky(pop cov) - closed_form| for R_root/leaf_Rc: {max_r_err:.3e}")
    out = {
        "experiment": "eps-sweep",
        "data_source": "synthetic Gaussian clouds on mutually orthogonal subspaces (simulated)",
        "closed_form_note": (
            "pop columns use Cholesky coding rate on exact population covariances Sigma_k = s*U_k U_k^T + bg*I "
            "and their exact eigenvalue closed form (these match to ~1e-13); sample columns use finite empirical Z "
            "via evaluate_tree (fluctuate around population values due to finite sample size)."
        ),
        "num_points": int(bench.z.shape[1]),
        "max_abs_diff_pop_chol_vs_closed_form": max_r_err,
        "max_abs_diff_pop_G_vs_closed_form": max_g_err,
        "rows": rows,
    }
    if args.out_json:
        outp = Path(args.out_json)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"Saved JSON results to {outp}")
    return out


def run_split_merge(args: argparse.Namespace) -> dict:
    import torch

    from hierarchy import TreeNode, evaluate_tree, leaf_nodes
    from partition_opt import bottom_up_merge, top_down_split, weighted_kmeans_cond
    from subspace_sim import make_orthogonal_benchmark

    torch.set_num_threads(min(4, torch.get_num_threads()))
    bench = make_orthogonal_benchmark(
        num_subspaces=int(args.orth_subspaces),
        rank=int(args.orth_rank),
        ambient_dim=int(args.orth_dim),
        variance=float(args.variance),
        background=float(args.background),
        samples_per_subspace=int(args.samples_per_fine),
        seed=int(args.seed) + 5,
        dtype=torch.float64,
    )
    z = bench.z
    # Start with root having 2 children initialized by soft weighted k-means on Z.
    root = TreeNode("root", children=[TreeNode("root/init0", label=None), TreeNode("root/init1", label=None)])
    cond = {root: weighted_kmeans_cond(z, torch.ones(z.shape[1], dtype=torch.float64), 2, seed=int(args.seed))}
    st_start = evaluate_tree(z, root, cond, eps=float(args.eps), label_cost="soft")
    code0 = float(st_start.code_length.item())
    leaves0 = len(leaf_nodes(root))
    print(f"Initial: leaves={leaves0} code_len_root={code0:.4f} G={float(st_start.gain.item()):.4f}")

    # Greedy top-down split maximizing global code_len reduction at eps=args.eps.
    split_moves = top_down_split(
        z, root, cond, eps=float(args.eps),
        max_depth=int(args.split_max_depth),
        num_children=int(args.split_branching),
        max_splits=None,
        label_cost="soft",
        mm_iters=int(args.mm_iters),
        seed=int(args.seed),
    )
    codes_trace = [code0]
    accepted_splits = 0
    last_acc_code = code0
    for mv in split_moves:
        if mv.accepted:
            assert abs(mv.code_before - last_acc_code) < 1e-8
            accepted_splits += 1
            codes_trace.append(mv.code_after)
            last_acc_code = mv.code_after
    st_after_split = evaluate_tree(z, root, cond, eps=float(args.eps), label_cost="soft")
    if accepted_splits > 0:
        assert abs(float(st_after_split.code_length.item()) - last_acc_code) < 1e-8
    print(f"After top_down_split (eps={args.eps}): accepted={accepted_splits}/{len(split_moves)} "
          f"leaves={len(leaf_nodes(root))} code_len_root={float(st_after_split.code_length.item()):.4f}")
    ok_split_mono = all(b < a for a, b in zip(codes_trace[:-1], codes_trace[1:]))
    leaves_after_split = len(leaf_nodes(root))

    # Now re-evaluate the SAME fixed partition at a coarse resolution (large eps) where Lambda dominates and G can go negative.
    coarse_eps = 20.0
    st_coarse = evaluate_tree(z, root, cond, eps=coarse_eps, label_cost="soft")
    print(f"Same partition at large resolution length eps={coarse_eps}: code_len_root={float(st_coarse.code_length.item()):.4f} "
          f"G={float(st_coarse.gain.item()):.4f} (at eps={args.eps}, G={float(st_after_split.gain.item()):.4f})")

    # Merge on that large eps objective so G is preserved/increased at that resolution.
    merge_moves = bottom_up_merge(
        z, root, cond, eps=coarse_eps,
        label_cost="soft",
        accept_tol=1e-9,
    )
    merge_codes = [float(st_coarse.code_length.item())]
    for mv in merge_moves:
        merge_codes.append(mv.code_after)
    # Bottom_up_merge already checks and restores rejections, so final cond gives min history[-1]:
    st_end_merge = evaluate_tree(z, root, cond, eps=coarse_eps, label_cost="soft")
    print(f"After bottom_up_merge at eps={coarse_eps}: accepted={sum(1 for m in merge_moves if m.accepted)}/{len(merge_moves)} "
          f"leaves={len(leaf_nodes(root))} code_len_root={float(st_end_merge.code_length.item()):.4f} "
          f"G={float(st_end_merge.gain.item()):.4f}")
    ok_merge_mono = all(b <= a + 1e-9 for a, b in zip(merge_codes[:-1], merge_codes[1:]))

    out = {
        "experiment": "split-merge",
        "data_source": "synthetic orthogonal Gaussian subspaces (simulated)",
        "initial_leaves": leaves0,
        "after_split_leaves": leaves_after_split,
        "accepted_splits": accepted_splits,
        "split_code_trace": codes_trace,
        "split_code_strictly_decreasing_on_accept": ok_split_mono,
        "accepted_merges": sum(1 for m in merge_moves if m.accepted),
        "final_leaves_at_merge_eps": len(leaf_nodes(root)),
        "final_code_len_root_at_merge_eps": float(st_end_merge.code_length.item()),
        "merge_code_monotone": ok_merge_mono,
    }
    if args.out_json:
        outp = Path(args.out_json)
        outp.parent.mkdir(parents=True, exist_ok=True)
        outp.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"Saved JSON results to {outp}")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.experiment == "fixed-z":
        run_fixed_z(args)
    elif args.experiment == "hierarchy-ablation":
        run_hierarchy_ablation(args)
    elif args.experiment == "eps-sweep":
        run_eps_sweep(args)
    else:
        run_split_merge(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
