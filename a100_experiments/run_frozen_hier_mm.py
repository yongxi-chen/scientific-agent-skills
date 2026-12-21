#!/usr/bin/env python3
"""Step 1 / Step 2 experiments on A100 GPU: label-free (and opt-in noisy-init) hierarchical MCR² via MM/BA.

Operates on precomputed feature tensors ``Z`` loaded from ``--features-pt`` (produced by
``extract_frozen_features.py`` OR ``eval_upstream_ckpt.py --save-features-pt``), or on synthetic feature
vectors with ``--synthetic`` for smoke tests. All arms of a run share the **exact same feature tensor Z**
(``--feat-space Zmm`` (default Step 1 Zmm, d=64) or ``--feat-space z`` (z512 / raw upstream feature)).

Core guarantees (mirrored in every JSON output):
- Mainline A defaults are hard-coded into MM/BA and evaluate_tree calls via ``mcr2_utils.MAINLINE_A``:
  ``intermediate_rate_weight=0.0, info_cost_weight=1.0, global_guard=False``.
  Local ``local_histories`` from ``refine_tree_local_mm_ba`` are non-increasing; global ``code_length``
  is NOT guaranteed monotone under ``global_guard=False`` (both reported honestly).
- ``label_cost='none'`` vs ``'soft'``: note NEITHER mode takes ground-truth labels inside ``evaluate_tree``
  (``'soft'`` adds mutual-information ``Lambda_v = H(p) - E H(q)`` computed from ``cond`` itself!). Whether
  labels are used for initialization is controlled SEPARATELY by ``--inits``:
  * ``label_free`` (default): ``cond_init`` is computed ONLY from features (label-free k-means on Z).
    Labels (neither ``y_train_clean`` nor noisy ``yn``) are NEVER read for init, MM/BA, or split/merge moves.
  * ``noisy_labels`` (explicit opt-in): ``cond_init`` is ``cond_from_labels(root, yn, smoothing=...)`` where
    ``yn`` is TRAIN labels corrupted with ``--noise-mode`` at rate ``--lcr`` -- never clean train labels and
    never test labels! (If ``--lcr 0``, ``yn == y_train_clean``.)
- Noise corrupts TRAIN labels ONLY (``label_noise.corrupt_labels`` on a copy; input ``y_train_clean`` never
  modified). Expected vs measured ``actual_train_label_change_rate`` recorded. Test is NEVER corrupted.
- Offline scoring is on clean TEST samples: test ``cond_test`` is obtained from train ``cond`` by label-free
  cosine-kNN transfer on features (``--test-eval knn_cond``), or by label-free MM on test features (``mm_test``).
  Metrics use Hungarian ACC (full ``k_true x L`` contingency matrix when ``L`` leaves > K fine classes!),
  arithmetic NMI, ARI, purity vs CLEAN test labels (``leaf_cluster_*``), Hungarian vs clean official coarse
  labels for non-leaf branches when they exist (``branch_coarse_*`` with ``coarse_is_official`` flag), and
  M2 diagnostics (``m2_soft``/``m2_hard``; flat star trees have ``None`` = N/A, NEVER ``0``).
  ``leaf.label`` is NEVER used to score leaf clusters (leaves have permuted or None ``.label``).

Examples:
  # A100 GPU, CIFAR-100 fine-100 hierarchy on Step 1 Zmm (d=64, skill eps=0.5 like Step 1):
  python run_frozen_hier_mm.py --features-pt /path/frozen_cifar100.pt --feat-space Zmm --device cuda \
      --noise-mode mcr2_uniform --lcr 0.2 --inits label_free,noisy_labels --label-costs none,soft --out-dir ./res_lcr02

  # Smoke test on CPU without any data file:
  python run_frozen_hier_mm.py --synthetic --dataset cifar100 --device cpu --mm-samples 800 --out-dir /tmp/smoke_mm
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
    p.add_argument("--features-pt", default="", help="Path to .pt file with Zmm_train/Zmm_test or z_train/z_test and clean labels.")
    p.add_argument("--dataset", choices=["auto", "cifar10", "cifar100"], default="auto", help="auto = read from .pt (prevents mixing fine-10 and fine-100!).")
    p.add_argument("--feat-space", choices=["Zmm", "z"], default="Zmm", help="Zmm: PCA-64 (d=64) of features (Step 1 convention); z: full features (e.g. z512 or upstream fd-d features).")
    p.add_argument("--out-dir", default="./mcr2_a100_artifacts/hier_mm_results")
    p.add_argument("--skill-dir", default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--dtype", choices=["float32", "float64"], default="float32", help="MM/BA tensor dtype on GPU (float32 default is fast on A100 and exact to ~1e-6 at eps=0.5).")

    p.add_argument("--trees", default="flat,hier", help="Comma separated subset of {flat,hier}. hier uses fixed scaffold build_label_tree(coarse_groups_for(ds)).")
    p.add_argument("--k-init", type=int, default=0, help="Initial number of leaves for flat star tree (0 = dataset fine count: 10 for cifar10, 100 for cifar100 fine!).")
    p.add_argument("--inits", default="label_free", help="Comma separated subset of {label_free, noisy_labels}. Default label_free touches NO labels. noisy_labels inits cond from corrupted TRAIN labels yn.")
    p.add_argument("--label-costs", default="none,soft", help="Comma separated label_cost modes for local MM and evaluate_tree ('none' = pure leaf rate MCR2, 'soft' = adds I(C;I) cost from cond; neither passes y!).")
    p.add_argument("--eps", type=float, default=0.5, help="SKILL epsilon eps (rate uses d/eps^2). Step 1 used eps=0.5. Bridge: upstream loss.py --eps is eps^2 so upstream --eps 0.5 <-> skill eps=sqrt(0.5)≈0.7071.")

    p.add_argument("--noise-mode", default="mcr2_uniform", help="mcr2_uniform (=upstream default_corrupt protocol: redraw uniform 0..K-1, expected change lcr*(K-1)/K) | symmetric (expected change lcr) | within_superclass | cross_superclass | pairflip.")
    p.add_argument("--lcr", type=float, default=0.0, help="Train label corruption rate (0..1). Corrupts TRAIN labels ONLY.")
    p.add_argument("--noise-seed", type=int, default=10)
    p.add_argument("--init-smoothing", type=float, default=0.05, help="Smoothing mixed into initial cond rows (for label_init: 1-s one-hot + s/K; for label_free kmeans-soft blend).")
    p.add_argument("--mm-samples", type=int, default=0, help="Label-free uniform subsample size of TRAIN features for MM/BA speed (0 = all train samples).")
    p.add_argument("--n-sweeps", type=int, default=2)
    p.add_argument("--n-iters-per-node", type=int, default=8)
    p.add_argument("--n-kmeans-init-iters", type=int, default=15)

    p.add_argument("--test-eval", choices=["knn_cond", "mm_test"], default="knn_cond",
                   help="knn_cond: label-free kNN transfer of refined train cond to test features (inductive on labels). mm_test: also run label-free MM on test features starting from knn-transferred cond (still zero labels!).")
    p.add_argument("--knn-transfer-k", type=int, default=15)
    p.add_argument("--knn-transfer-temp", type=float, default=0.1)

    p.add_argument("--structure-moves", choices=["none", "split", "merge"], default="none",
                   help="Optional label-free greedy split/merge moves on TRAIN features (functions take NO label input).")
    p.add_argument("--max-moves", type=int, default=10, help="Max accepted structure moves.")
    p.add_argument("--split-max-depth", type=int, default=3, help="Max leaf depth allowed for top_down_split (for flat star root, leaves start at depth 1; max_depth=2 splits them once).")
    p.add_argument("--flat-k-sweep", default="", help="Optional comma-separated K_init values for an extra flat label-free sweep to show raw code_length falls with K.")

    p.add_argument("--synthetic", action="store_true", help="Generate synthetic clustered features directly (no .pt file needed; for smoke tests).")
    p.add_argument("--synthetic-train", type=int, default=1500)
    p.add_argument("--synthetic-test", type=int, default=800)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def make_synthetic_z(n_tr, n_te, d_feat, spec, seed):
    """Synthetic spherical subspace-like clusters in dimension d_feat (deterministic, unit norm rows)."""
    import torch

    kf = spec["num_fine"]
    g = torch.Generator(device="cpu").manual_seed(int(seed) + 999)
    # Random orthonormal-ish class centers in d-dim space
    centers = torch.randn(d_feat, kf, generator=g)
    centers = torch.nn.functional.normalize(centers, p=2, dim=0)
    ytr = torch.randint(0, kf, (n_tr,), generator=g)
    yte = torch.randint(0, kf, (n_te,), generator=g)
    ztr = torch.nn.functional.normalize(centers[:, ytr].T + 0.45 * torch.randn(n_tr, d_feat, generator=g), p=2, dim=1)
    zte = torch.nn.functional.normalize(centers[:, yte].T + 0.45 * torch.randn(n_te, d_feat, generator=g), p=2, dim=1)
    return ztr, zte, ytr, yte


def build_label_free_cond(tree_kind: str, root, z_tr_cols, k_init: int, smoothing: float, seed: int, km_iters: int):
    """Label-free initialization: ONLY z_tr_cols (features) and fixed tree topology are accepted (no label arg)."""
    if tree_kind == "flat":
        q = U.label_free_flat_cond(z_tr_cols, k_init, smoothing=smoothing, n_iters=km_iters, seed=seed)
        return {root: q}
    return U.label_free_tree_cond(root, z_tr_cols, smoothing=smoothing, kmeans_iters=km_iters, seed=seed)


def build_noisy_label_init_cond(root, y_train_noisy, y_tr_len_expected: int, smoothing: float):
    """Explicit label-using init from corrupted TRAIN labels yn (never called for label_free arms)."""
    ensure = __import__("mcr2_utils")
    ensure.ensure_skill_path()
    from hierarchy import cond_from_labels

    yn = y_train_noisy.detach().long().reshape(-1)
    assert yn.numel() == y_tr_len_expected
    c = cond_from_labels(root, yn, smoothing=float(smoothing))
    # If smoothing==0 one-hot rows sum to 1 exactly; keep row-normalized for safety.
    for v, q in c.items():
        c[v] = q / q.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return c


def po_internal(root):
    from hierarchy import internal_nodes

    return internal_nodes(root)


def fresh_tree_root(tree_kind: str, k_init: int, spec):
    """Build a fresh TreeNode instance (structure moves mutate the tree passed to them in place)."""
    ensure = __import__("mcr2_utils")
    ensure.ensure_skill_path()
    from hierarchy import build_label_tree, make_flat_tree

    if tree_kind == "flat":
        return make_flat_tree(k_init, labels=list(range(k_init)))
    return build_label_tree(spec["coarse_groups"])


def main():
    args = parse_args()
    U.ensure_skill_path(args.skill_dir)
    import torch
    import torch.nn.functional as F
    from hierarchy import build_label_tree, evaluate_tree, make_flat_tree
    import partition_opt as po
    from label_noise import corrupt_labels

    device = torch.device(U.resolve_device(args.device))
    dtype = torch.float64 if args.dtype == "float64" else torch.float32
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load features (rows) and clean labels (never modified).
    if args.synthetic:
        ds_key = "cifar100" if args.dataset in ("auto", "cifar100") else "cifar10"
        spec = U.dataset_spec(ds_key)
        ztr_rows, zte_rows, ytr_clean, yte_clean = make_synthetic_z(args.synthetic_train, args.synthetic_test, 64, spec, args.seed)
        coarse_official = bool(spec["coarse_is_official"])
        data_origin = "synthetic spherical cluster features (smoke only)"
    else:
        if not args.features_pt:
            raise SystemExit("Pass --features-pt (output of extract_frozen_features.py or eval_upstream_ckpt.py --save-features-pt) or --synthetic.")
        blob = torch.load(Path(args.features_pt).expanduser().resolve(), map_location="cpu", weights_only=False)
        ds_key = blob.get("dataset", "cifar10") if args.dataset == "auto" else args.dataset
        if "dataset" in blob and args.dataset != "auto" and args.dataset != blob["dataset"]:
            raise SystemExit(f"--dataset={args.dataset} disagrees with .pt dataset={blob['dataset']} (refusing to mix fine-10 and fine-100!)")
        spec = U.dataset_spec(ds_key)
        key_tr, key_te = ("Zmm_train", "Zmm_test") if args.feat_space == "Zmm" else ("z_train", "z_test")
        if key_tr not in blob:
            raise SystemExit(f"Feature key {key_tr!r} not found in {args.features_pt}; available keys: {sorted(blob.keys())}")
        ztr_rows = blob[key_tr].float()
        zte_rows = blob[key_te].float()
        ytr_clean = blob["y_train_clean"].long()
        yte_clean = blob["y_test_clean"].long()
        assert ytr_clean.numel() == ztr_rows.shape[0] and yte_clean.numel() == zte_rows.shape[0]
        # Never modify clean label tensors stored on disk or in memory.
        ytr_clean = ytr_clean.clone()
        yte_clean = yte_clean.clone()
        coarse_official = bool(spec["coarse_is_official"])
        data_origin = f"loaded from {args.features_pt} key {key_tr} ({ztr_rows.shape[1]}-d)"

    k_init = args.k_init if args.k_init > 0 else int(spec["num_fine"])
    k_fine_true = int(spec["num_fine"])
    num_coarse = int(spec["num_coarse"])

    # Sanity check on fine labels range (labels in [0, k_fine_true)).
    assert int(ytr_clean.max().item()) < k_fine_true and int(ytr_clean.min().item()) >= 0, (
        f"y_train_clean range [{int(ytr_clean.min())}, {int(ytr_clean.max())}] inconsistent with fine count {k_fine_true}!"
    )

    # 2. Generate corrupted TRAIN labels yn (ONLY train; y_train_clean and y_test_clean never modified).
    ytr_clean_checksum_before = ytr_clean.clone()
    yte_clean_checksum_before = yte_clean.clone()
    yn = corrupt_labels(
        ytr_clean,
        mode=args.noise_mode,
        rate=args.lcr,
        num_classes=k_fine_true,
        coarse_of_fine=list(spec["fine_to_coarse"]),
        seed=args.noise_seed,
    ).cpu()
    actual_chg = float((yn != ytr_clean).float().mean().item())
    # Also compute coarse-label corruption of yn on train (offline statistic about noise model):
    c_map = U.coarse_from_fine(yn, spec["fine_to_coarse"])
    c_clean = U.coarse_from_fine(ytr_clean, spec["fine_to_coarse"])
    coarse_chg = float((c_map != c_clean).float().mean().item())
    print(f"[Noise] mode={args.noise_mode}, requested rate={args.lcr}, measured actual TRAIN fine label change={actual_chg:.4f}, "
          f"TRAIN coarse label change={coarse_chg:.4f}; clean test labels never touched.", flush=True)

    # 3. Features on device with COLUMNS = samples for skill functions (z (d, m)).
    # MM runs on (label-free subsample of) TRAIN features; test scoring uses TEST features via label-free transfer or label-free test MM.
    if args.mm_samples > 0 and args.mm_samples < ztr_rows.shape[0]:
        gen = torch.Generator(device="cpu").manual_seed(int(args.seed) + 1234)
        mm_idx = torch.randperm(ztr_rows.shape[0], generator=gen)[: args.mm_samples]
    else:
        mm_idx = torch.arange(ztr_rows.shape[0])
    z_tr_cols = F.normalize(ztr_rows[mm_idx].to(device=device, dtype=dtype).T.contiguous(), p=2, dim=0)  # (d, m_mm) columns
    # Ensure input label-free subsample indices don't need labels (they don't -- mm_idx computed from range(N)!).
    m_mm = int(z_tr_cols.shape[1])
    # Keep small label-index view ONLY for mapping initial noisy-label memberships onto subsample when init=noisy_labels.
    yn_mm = yn[mm_idx]  # used ONLY inside noisy_labels init branch (asserted below)

    y_coarse_test_clean = U.coarse_from_fine(yte_clean, spec["fine_to_coarse"])

    tree_names = [s.strip() for s in args.trees.split(",") if s.strip()]
    inits = [s.strip() for s in args.inits.split(",") if s.strip()]
    label_costs = [s.strip() for s in args.label_costs.split(",") if s.strip()]
    for t in tree_names:
        if t not in ("flat", "hier"):
            raise ValueError(f"tree must be flat or hier, got {t!r}")
    for i in inits:
        if i not in ("label_free", "noisy_labels"):
            raise ValueError(f"init must be label_free or noisy_labels, got {i!r}")

    results_list = []

    def run_config(tree_kind: str, init_source: str, lc: str, seed_offset: int):
        root = fresh_tree_root(tree_kind, k_init, spec)
        if tree_kind == "flat":
            topo_desc = f"star root -> {k_init} direct leaves (flat K_init={k_init}; fine target level has {k_fine_true} classes)"
        else:
            topo_desc = (
                f"{spec['name']} fixed scaffold build_label_tree: {len(root.children)} non-leaf direct branches -> {k_fine_true} fine leaves "
                f"(coarse_is_official={spec['coarse_is_official']}; {spec['coarse_note']}; topology fixed, not optimized from labels)"
            )

        # Initialize cond on TRAIN features (label_free branch never touches yn_mm / labels).
        if init_source == "label_free":
            cond_init = build_label_free_cond(tree_kind, root, z_tr_cols, k_init, args.init_smoothing, args.seed + seed_offset, args.n_kmeans_init_iters)
            init_uses_labels = False
            init_desc = "label-free k-means on Z_train only (zero labels used for init, MM/BA, moves)"
        else:
            # Explicit label-init arm: uses yn_mm (noisy TRAIN labels only!)
            cond_init = build_noisy_label_init_cond(root, yn_mm, m_mm, args.init_smoothing)
            init_uses_labels = True
            init_desc = "cond_from_labels on TRAIN NOISY labels yn (y_train_noisy), never clean test labels; MM operates on same Z_train"

        t0 = time.perf_counter()
        res = po.refine_tree_local_mm_ba(
            z_tr_cols,
            root,
            cond_init,
            args.eps,
            label_cost=lc,
            n_sweeps=args.n_sweeps,
            n_iters_per_node=args.n_iters_per_node,
            intermediate_rate_weight=0.0,  # mainline A explicit
            info_cost_weight=1.0,
            global_guard=False,
            seed=args.seed + seed_offset,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()
        mm_sec = time.perf_counter() - t0

        cond_train_ref = res.cond
        mono = U.local_histories_monotone_check(res)
        sweep_codes = [float(x) for x in res.sweep_code_lengths]

        # Label-free train-side diagnostics (uses features only!)
        with torch.no_grad():
            st_tr = evaluate_tree(
                z_tr_cols, root, cond_train_ref, eps=args.eps, label_cost=lc,
                intermediate_rate_weight=0.0, info_cost_weight=1.0,
            )
            train_code_len = float(st_tr.code_length.item())
            train_r_root = float(st_tr.r_root.item())
            train_gain = float((st_tr.r_root - st_tr.code_length).item())
            train_leaf_rate_sum = float(st_tr.leaf_rate_sum.item())
            from hierarchy import propagate_pi, leaf_nodes as _lf

            pi_tr_map = propagate_pi(root, cond_train_ref)
            lvs_tr = _lf(root)
            pi_leaf_tr = torch.stack([pi_tr_map[l] for l in lvs_tr], dim=1)
            hard_train_leaf = pi_leaf_tr.argmax(dim=-1)
            train_silhouette_label_free = U.cosine_silhouette_torch(z_tr_cols.T, hard_train_leaf, sample_max=2000, seed=args.seed)

        # Test features columns on device (features ONLY)
        z_te_cols = F.normalize(zte_rows.to(device=device, dtype=dtype).T.contiguous(), p=2, dim=0)  # (d, m_test)
        if args.test_eval == "knn_cond":
            cond_test = U.knn_transfer_cond_tree(root, cond_train_ref, z_tr_cols, z_te_cols, k=args.knn_transfer_k, temperature=args.knn_transfer_temp)
            test_protocol_desc = "label-free kNN transfer of refined train cond on features (no labels used; no test-side MM)"
        else:
            cond_knn0 = U.knn_transfer_cond_tree(root, cond_train_ref, z_tr_cols, z_te_cols, k=args.knn_transfer_k, temperature=args.knn_transfer_temp)
            res_te = po.refine_tree_local_mm_ba(
                z_te_cols, root, cond_knn0, args.eps, label_cost=lc,
                n_sweeps=1, n_iters_per_node=args.n_iters_per_node,
                intermediate_rate_weight=0.0, info_cost_weight=1.0, global_guard=False, seed=args.seed + 31,
            )
            cond_test = res_te.cond
            test_protocol_desc = "label-free MM on TEST FEATURES starting from kNN-transferred cond (transductive in features ONLY; test labels NEVER used)"

        # Optional label-free structure moves on TRAIN features (on a SEPARATE fresh root so base tree is untouched).
        moves_info = None
        if args.structure_moves != "none":
            root_mv = fresh_tree_root(tree_kind, k_init, spec)
            # Map train cond onto root_mv's fresh internal nodes in matching pre-order (same shapes).
            mv_internal = list(po_internal(root_mv))
            base_internal = list(po_internal(root))
            cond_moves = {vm: cond_train_ref[vb].detach().clone().to(device=z_tr_cols.device) for vm, vb in zip(mv_internal, base_internal)}
            if args.structure_moves == "split":
                mvs = po.top_down_split(
                    z_tr_cols, root_mv, cond_moves, args.eps, max_depth=args.split_max_depth,
                    num_children=2, max_splits=args.max_moves, label_cost=lc, mm_iters=5,
                    intermediate_rate_weight=0.0, info_cost_weight=1.0, seed=args.seed + 88,
                )
            else:
                mvs = po.bottom_up_merge(
                    z_tr_cols, root_mv, cond_moves, args.eps, label_cost=lc,
                    max_merges=args.max_moves, intermediate_rate_weight=0.0, info_cost_weight=1.0,
                )
            acc_moves = sum(1 for m in mvs if m.accepted)
            cond_test_m = U.knn_transfer_cond_tree(root_mv, cond_moves, z_tr_cols, z_te_cols, k=args.knn_transfer_k, temperature=args.knn_transfer_temp)
            tm_moves = U.tree_metrics_offline(
                root_mv, cond_test_m, yte_clean, y_coarse_clean=y_coarse_test_clean,
                num_coarse=num_coarse, coarse_is_official=coarse_official,
            )
            moves_info = {
                "moves_type": args.structure_moves,
                "attempted_moves": len(mvs),
                "accepted_moves": int(acc_moves),
                "labels_used_for_moves": False,
                "test_metrics_after_moves_on_fresh_tree_copy": tm_moves,
            }

        # Score clean test set offline on cond_test (evaluated on TEST samples -> m_test matches len(yte_clean)!).
        tm_test = U.tree_metrics_offline(
            root, cond_test, yte_clean,
            y_coarse_clean=y_coarse_test_clean, num_coarse=num_coarse, coarse_is_official=coarse_official,
        )
        with torch.no_grad():
            st_te = evaluate_tree(z_te_cols, root, cond_test, eps=args.eps, label_cost=lc, intermediate_rate_weight=0.0, info_cost_weight=1.0)
            test_gain_label_free = float((st_te.r_root - st_te.code_length).item())

        row = {
            "arm_id": f"{tree_kind}__{init_source}__lc_{lc}__{args.noise_mode}_lcr{args.lcr:g}",
            "tree_kind": tree_kind,
            "topology_description": topo_desc,
            "tree_label_cost_is_hierarchical": tree_kind == "hier",
            "init_source": init_source,
            "init_uses_train_labels": init_uses_labels,
            "init_description": init_desc,
            "label_cost": lc,
            "label_cost_touches_ground_truth_y": False,
            "label_cost_explanation": "'soft' uses I(C;I) computed from cond (no y arg in skill); 'none' uses pure leaf coding rates.",
            "feat_space": args.feat_space,
            "feature_dim": int(z_tr_cols.shape[0]),
            "mainline_A": dict(U.MAINLINE_A),
            "eps_skill_convention": args.eps,
            "eps_upstream_arg_equivalent_for_unit_mcr2": args.eps ** 2,
            "mm_samples_used_on_train": m_mm,
            "mm_seconds": mm_sec,
            "mm_local_histories_all_nonincreasing": mono["all_local_histories_nonincreasing"],
            "mm_max_local_increase": mono["max_local_increase"],
            "mm_global_sweep_code_lengths_global_guard_false_not_guaranteed_monotone": sweep_codes,
            "train_feature_side_metrics_no_labels": {
                "train_code_length": train_code_len,
                "train_r_root": train_r_root,
                "train_gain": train_gain,
                "train_leaf_rate_sum": train_leaf_rate_sum,
                "train_label_free_cosine_silhouette_of_leaf_argmax": train_silhouette_label_free,
            },
            "test_membership_protocol": test_protocol_desc,
            "test_label_free_gain_on_test_features": test_gain_label_free,
            "offline_clean_test_label_metrics": tm_test,
            "structure_moves_label_free": moves_info,
        }
        results_list.append(row)
        off = tm_test
        print(f"[done] {row['arm_id']} | num_leaves={off['num_leaves']} | leaf ACC/NMI={off['leaf_cluster_acc']:.4f}/{off['leaf_cluster_nmi']:.4f} "
              f"| branch coarse ACC={off['branch_coarse_acc'] if off['branch_coarse_acc'] is None else round(off['branch_coarse_acc'], 4)} "
              f"| M2_soft={off['m2_soft'] if off['m2_soft'] is None else round(off['m2_soft'], 4)} | mm_s={mm_sec:.2f}", flush=True)

    s = 0
    for tk in tree_names:
        for isrc in inits:
            for lc in label_costs:
                run_config(tk, isrc, lc, 1000 * s)
                s += 1

    k_sweep_rows = []
    if args.flat_k_sweep.strip():
        for kv in [int(x) for x in args.flat_k_sweep.split(",") if x.strip()]:
            ks_root = make_flat_tree(kv, labels=list(range(kv)))
            cond0 = build_label_free_cond("flat", ks_root, z_tr_cols, kv, args.init_smoothing, args.seed + kv, args.n_kmeans_init_iters)
            # Keep fixed original root for separate loop evaluation (fresh make_flat_tree per K, never mutating outer k_init root!)
            rk = po.refine_tree_local_mm_ba(
                z_tr_cols, ks_root, cond0, args.eps, label_cost="none",
                n_sweeps=args.n_sweeps, n_iters_per_node=args.n_iters_per_node,
                intermediate_rate_weight=0.0, info_cost_weight=1.0, global_guard=False, seed=args.seed + kv,
            )
            with torch.no_grad():
                stk = evaluate_tree(z_tr_cols, ks_root, rk.cond, eps=args.eps, label_cost="none", intermediate_rate_weight=0.0, info_cost_weight=1.0)
                cl = float(stk.code_length.item())
                gain = float(stk.r_root.item()) - cl
            from hierarchy import propagate_pi, leaf_nodes as _lf

            pim = propagate_pi(ks_root, rk.cond)
            pil = torch.stack([pim[l] for l in _lf(ks_root)], dim=1)
            sil = U.cosine_silhouette_torch(z_tr_cols.T, pil.argmax(dim=-1), sample_max=2000, seed=args.seed)
            # Offline test ACC computed purely for post-hoc reference; flag says not used for selection!
            z_te_cols = F.normalize(zte_rows.to(device=device, dtype=dtype).T.contiguous(), p=2, dim=0)
            c_te_k = U.knn_transfer_cond_tree(ks_root, rk.cond, z_tr_cols, z_te_cols, k=args.knn_transfer_k, temperature=args.knn_transfer_temp)
            tmk = U.tree_metrics_offline(ks_root, c_te_k, yte_clean)
            k_sweep_rows.append({
                "K_init": kv,
                "train_code_length_label_free": cl,
                "train_gain_label_free": gain,
                "train_silhouette_label_free": sil,
                "offline_test_leaf_cluster_acc_NOT_FOR_SELECTION": tmk["leaf_cluster_acc"],
                "offline_test_leaf_cluster_nmi_NOT_FOR_SELECTION": tmk["leaf_cluster_nmi"],
                "m2_soft": None,  # star tree -> flat star m2 is None (N/A), never 0
            })
            print(f"[K-sweep] K_init={kv}: code_length={cl:.3f}, gain={gain:.3f}, label-free silhouette={sil:.4f} (raw code_length 随 K 增大而下降，不能单独用来选 K!)", flush=True)

    # Verify clean label invariants at the very end!
    assert torch.equal(ytr_clean, ytr_clean_checksum_before), "y_train_clean was mutated (forbidden)!"
    assert torch.equal(yte_clean, yte_clean_checksum_before), "y_test_clean was touched (forbidden)!"

    summary = {
        "dataset": ds_key,
        "fine_class_count": k_fine_true,
        "coarse_class_count": num_coarse,
        "coarse_is_official": coarse_official,
        "coarse_note": spec["coarse_note"],
        "cifar100_fine_vs_coarse_reminder": "All leaf_cluster_* metrics on cifar100 are on fine-100 (y_test in 0..99). branch_coarse_* are on official 20 superclasses (coarse_is_official=True). On cifar10 coarse is local 2-group convention (coarse_is_official=False).",
        "data_origin": data_origin,
        "device": str(device),
        "dtype": str(dtype),
        "feat_space": args.feat_space,
        "noise": {
            "applied_to": "TRAIN labels ONLY (y_train_noisy = yn); y_train_clean unchanged; y_test_clean untouched",
            "noise_mode": args.noise_mode,
            "requested_rate": args.lcr,
            "measured_actual_train_fine_label_change_rate": actual_chg,
            "measured_train_coarse_label_change_rate": coarse_chg,
            "noise_seed": args.noise_seed,
            "note_mcr2_uniform": "mcr2_uniform matches upstream default_corrupt protocol: pick int(m*lcr) indices and redraw from Uniform{0..K-1} (may redraw original label), so expected ACTUAL change is rate*(K-1)/K (=0.9*lcr on K=10, 0.99*lcr on K=100). Skill RNG is torch.Generator; upstream uses np.random with seed lcs, so same protocol/distribution, not bit-identical index draws for equal integer seeds.",
        },
        "label_free_guarantee": "Arms with init_source == 'label_free' never pass ANY label tensor to init (label_free_tree_cond/label_free_flat_cond take features only), refine_tree_local_mm_ba (takes z & cond only), or structure moves (take z & cond only). Offline Hungarian metrics vs clean test labels are computed AFTER learning and NEVER used for training/K-choice.",
        "m2_definition": U.M2_DEFINITION_TEXT,
        "flat_star_m2_note": "Flat star trees (root's direct children are all leaves) have m2_soft = m2_hard = None (N/A for flat star), NEVER 0. Likewise branch_coarse_* is None (N/A) when there are no non-leaf direct branches of root.",
        "offline_label_position_in_tree_warning": "leaf_cluster_* use argmax of propagated pi_l leaf columns + Hungarian matching on full (k_true, L) contingency (works for L != K and permuted leaves). Never map leaf index by .label!",
        "results": results_list,
        "flat_k_sweep_demo": k_sweep_rows,
    }
    tag = f"{ds_key}_{args.feat_space}_{args.noise_mode}_lcr{args.lcr:g}_{'synthetic' if args.synthetic else 'real'}"
    out_path = out_dir / f"hier_mm_summary_{tag}.json"
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n全部实验完成，干净标签未被修改（断言通过）。汇总 JSON: {out_path}", flush=True)


if __name__ == "__main__":
    main()
