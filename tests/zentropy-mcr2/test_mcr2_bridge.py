"""Self-contained bridge tests against a pure-torch MCR2 loss reference.

The reference below re-implements upstream mcr2's loss.py
(`MaximalCodingRateReduction`, empirical branch) directly from its formulas
in float64 on CPU, including building dense `m x m` diagonal `Pi_j` matrices,
so the skill's `m x m`-free Cholesky coding rates are checked against the real
upstream algebra WITHOUT importing upstream mcr2 files or numpy.
"""

from __future__ import annotations

import math

import pytest
import torch

from hierarchy import (
    build_label_tree,
    cond_from_labels,
    evaluate_tree,
    internal_nodes,
    leaf_nodes,
    make_flat_tree,
    propagate_pi,
)
from label_noise import build_transition_matrix, corrupt_labels
from train_model import CIFAR100_FINE_TO_COARSE, coarse_groups_for, coarse_labels_from_fine


def mcr2_reference_empirical(z: torch.Tensor, y: torch.Tensor, num_classes: int, eps_sq_arg: float,
                            gam1: float = 1.0, gam2: float = 1.0, trace_offset: float = 1e-8):
    """Upstream loss.py empirical formulas: W = z (d, m) columns are samples.

    Returns (total_loss_empi = gam2 * (-disc_empi) + compress_empi, disc_empi, compress_empi).
    """
    d, m = z.shape
    eye = torch.eye(d, dtype=z.dtype)
    pi_dense = torch.zeros((num_classes, m, m), dtype=z.dtype)
    for i in range(m):
        k = int(y[i].item())
        pi_dense[k, i, i] = 1.0  # label_to_membership sets Pi[k, j, j] = 1.

    logdet_root = torch.logdet(eye + gam1 * (d / (m * eps_sq_arg)) * (z @ z.T))
    disc_empi = logdet_root / 2.0

    compress_sum = torch.zeros((), dtype=z.dtype)
    for j in range(num_classes):
        trpi = torch.trace(pi_dense[j]) + trace_offset
        scalar = d / (trpi * eps_sq_arg)
        log_det = torch.logdet(eye + scalar * (z @ pi_dense[j] @ z.T))
        compress_sum = compress_sum + log_det * trpi / float(m)
    compress_empi = compress_sum / 2.0
    total = gam2 * (-disc_empi) + compress_empi
    return total, disc_empi, compress_empi


@pytest.mark.parametrize(
    "d,m,k_classes,eps_mcr2_arg",
    [
        (64, 300, 5, 0.5),   # bridge.md reference setting 1 (mcr2 default --eps 0.5)
        (32, 180, 4, 0.25),  # bridge.md setting 2
        (16, 100, 3, 0.16),  # bridge.md setting 3
    ],
)
def test_flat_one_hot_label_cost_none_matches_upstream_mcr2(d: int, m: int, k_classes: int, eps_mcr2_arg: float):
    gen = torch.Generator(device="cpu").manual_seed(int(d * 10 + k_classes))
    # Unit-norm columns (like mcr2's F.normalize features), permuted fine labels so leaf order is permuted.
    raw = torch.randn(d, m, generator=gen, dtype=torch.float64)
    z = (raw / raw.norm(dim=0, keepdim=True)).contiguous()
    # Balanced class sizes but permuted leaf order relative to group index to test explicit mapping:
    y = torch.arange(m, dtype=torch.long) % k_classes
    perm = torch.randperm(m, generator=gen)
    y = y[perm]
    # Map actual label IDs l_class = labels[l] for leaf index l in [0, K):
    perm_labels = torch.tensor([1, 4, 0, 2, 3], dtype=torch.long)[:k_classes]
    y_class_ids = perm_labels[y]

    # Use make_flat_tree(K, labels=perm_labels) -> leaf l has .label == perm_labels[l].
    # cond_from_labels expects y values matching leaf labels -> use that directly!
    root = make_flat_tree(k_classes, labels=perm_labels.tolist())
    cond = cond_from_labels(root, y_class_ids, smoothing=0.0)
    st_none = evaluate_tree(z, root, cond, eps=math.sqrt(eps_mcr2_arg), label_cost="none")

    # Upstream mcr2 groups classes 0..K-1 in numeric label order; evaluate reference on numeric labels 0..K-1
    # by ordering columns of one-hot accordingly. Equivalent reference on `y` in 0..K-1:
    total_up, disc_up, rc_up = mcr2_reference_empirical(z, y, k_classes, eps_mcr2_arg, gam1=1.0, gam2=1.0)
    total_up_nofloor, disc_nofloor, rc_nofloor = mcr2_reference_empirical(
        z, y, k_classes, eps_mcr2_arg, gam1=1.0, gam2=1.0, trace_offset=0.0
    )

    # Our leaf probabilities sum over leaves l with l.label == perm_labels[l]; because perm_labels is a permutation
    # of 0..K-1 and t_j and R_j are permuted identically between leaves and reference classes, sums are identical!
    assert abs(float(st_none.label_cost_sum)) == 0.0
    assert abs(float(st_none.code_length) - float(st_none.leaf_rate_sum)) < 1e-13
    assert abs(float(st_none.r_root) - float(disc_up)) < 1e-10
    assert abs(float(st_none.code_length) - float(rc_nofloor)) < 1e-10
    assert abs(float(st_none.code_length - st_none.r_root) - float(total_up_nofloor)) < 1e-10
    # With upstream's literal +1e-8 trace offset the difference is tiny (~1e-9):
    diff_with_floor = abs(float(st_none.code_length - st_none.r_root) - float(total_up))
    assert diff_with_floor < 1e-6
    # Also code_length - r_root equals -gain
    assert abs(float(st_none.code_length - st_none.r_root) + float(st_none.gain)) < 1e-12

    # Default K-tree make_flat_tree(K) (labels 0..K-1) gives the identical code_length/r_root:
    root_std = make_flat_tree(k_classes)
    cond_std = {root_std: torch.nn.functional.one_hot(y, num_classes=k_classes).to(dtype=torch.float64)}
    st_std = evaluate_tree(z, root_std, cond_std, eps=math.sqrt(eps_mcr2_arg), label_cost="none")
    assert abs(float(st_std.code_length - st_std.r_root) - float(total_up)) < 1e-7


@pytest.mark.parametrize("gam1,gam2,eps_mcr2_arg", [(1.0, 1.0, 0.5), (0.5, 2.0, 0.3), (2.5, 0.7, 1.2)])
def test_bridge_general_gam1_gam2_formula(gam1: float, gam2: float, eps_mcr2_arg: float):
    gen = torch.Generator(device="cpu").manual_seed(77)
    d, m, k = 20, 90, 4
    z = torch.randn(d, m, generator=gen, dtype=torch.float64)
    z = z / z.norm(dim=0, keepdim=True)
    y = torch.arange(m, dtype=torch.long).remainder(k)[torch.randperm(m, generator=gen)]

    total_up, _, _ = mcr2_reference_empirical(z, y, k, eps_mcr2_arg, gam1=gam1, gam2=gam2, trace_offset=0.0)
    root = make_flat_tree(k)
    cond = {root: torch.nn.functional.one_hot(y, num_classes=k).to(dtype=torch.float64)}

    rc_st = evaluate_tree(z, root, cond, eps=math.sqrt(eps_mcr2_arg), label_cost="none")
    r_disc_st = evaluate_tree(z, root, cond, eps=math.sqrt(eps_mcr2_arg / gam1), label_cost="none")
    loss_ours = rc_st.code_length - gam2 * r_disc_st.r_root
    assert abs(float(loss_ours) - float(total_up)) < 1e-10


def test_dense_m_times_m_soft_membership_matches_leaf_weights_for_all_label_costs():
    # Compare our O(d*m) column scaling to explicit dense m x m Pi_l = diag(pi_l) reference on a small m.
    torch.manual_seed(12)
    d, m = 9, 45
    z = torch.randn(d, m, dtype=torch.float64)
    root = build_label_tree([[0, 2], [1, 3]])
    m_cols = z.shape[1]
    cond = {v: torch.softmax(torch.randn(m_cols, len(v.children), dtype=torch.float64), dim=-1) for v in internal_nodes(root)}
    pi = propagate_pi(root, cond)
    eps = 0.4
    for mode in ("none", "hard", "soft"):
        st = evaluate_tree(z, root, cond, eps=eps, label_cost=mode)
        # Manual reference using dense Pi_l = diag(pi_l) (diag(pi_l) is diagonal; W Pi W^T = (pi_l * z) @ z.T)
        leaf_rc_manual = torch.zeros((), dtype=torch.float64)
        for l in leaf_nodes(root):
            pvec = pi[l]
            tl = float(pvec.sum())
            pl_dense = torch.diag(pvec)  # explicit m x m diagonal matrix on small m
            wm = z @ pl_dense @ z.T
            tl_safe = max(tl, 1e-12)
            r_l = 0.5 * torch.logdet(torch.eye(d, dtype=torch.float64) + (d / (eps**2)) * (wm / tl_safe))
            if tl <= 1e-12:
                r_l = torch.zeros((), dtype=torch.float64)
            leaf_rc_manual = leaf_rc_manual + (tl / m) * r_l
        assert abs(float(st.leaf_rate_sum) - float(leaf_rc_manual)) < 1e-10
        assert abs(float(st.code_length - (st.leaf_rate_sum + st.label_cost_sum))) < 1e-12


def test_label_cost_none_on_two_level_tree_is_hierarchical_soft_mcr2():
    # `bridge.md` point: for label_cost="none", code_length = sum_l P_l R_l over leaves ONLY (no extra P_c R_c).
    torch.manual_seed(99)
    z = torch.randn(10, 60, dtype=torch.float64)
    root = build_label_tree([[0, 1], [2, 3]])
    cond = {v: torch.softmax(torch.randn(60, len(v.children), dtype=torch.float64), dim=-1) for v in internal_nodes(root)}
    st_n = evaluate_tree(z, root, cond, eps=0.7, label_cost="none")
    assert float(st_n.label_cost_sum) == 0.0
    manual_leaves = sum(float(st_n.prob[l] * st_n.rate[l]) for l in leaf_nodes(root))
    assert abs(float(st_n.code_length) - manual_leaves) < 1e-12
    # Internal coarse R_c appears in delta_rate, NOT as a separate P_c R_c in code_length:
    coarse_rate_part = sum(float(st_n.prob[v] * st_n.rate[v]) for v in root.children)
    assert abs(float(st_n.code_length - manual_leaves)) < 1e-12
    assert abs(float(st_n.code_length) - coarse_rate_part) > 1e-3  # generally not just coarse Rc!


def test_sparse2coarse_and_pairflip_match_upstream_mcr2_lists():
    # Exact literal list from upstream mcr2 train_func.py:307-313 (sparse2coarse):
    upstream_sparse2coarse = [
        4, 1, 14, 8, 0, 6, 7, 7, 18, 3, 3, 14, 9, 18, 7, 11, 3,
        9, 7, 11, 6, 11, 5, 10, 7, 6, 13, 15, 3, 15, 0, 11, 1, 10,
        12, 14, 16, 9, 11, 5, 5, 19, 8, 8, 15, 13, 14, 17, 18, 10, 16,
        4, 17, 4, 2, 0, 17, 4, 18, 17, 10, 3, 2, 12, 12, 16, 12, 1,
        9, 19, 2, 10, 0, 1, 16, 12, 9, 13, 15, 13, 16, 19, 2, 4, 6,
        19, 5, 5, 8, 19, 18, 1, 2, 15, 6, 0, 17, 8, 14, 13,
    ]
    assert len(upstream_sparse2coarse) == 100
    assert tuple(upstream_sparse2coarse) == CIFAR100_FINE_TO_COARSE
    # Each of 20 coarse superclasses has exactly 5 fine labels and groups partition 0..99:
    g100 = coarse_groups_for("cifar100")
    assert len(g100) == 20 and all(len(g) == 5 for g in g100)
    assert sorted(v for g in g100 for v in g) == list(range(100))
    # coarse_labels_from_fine agrees with sparse2coarse values:
    yf = torch.arange(100, dtype=torch.long)
    assert coarse_labels_from_fine(yf, "cifar100").tolist() == upstream_sparse2coarse

    # Upstream mcr2 corrupt.py noisify_pairflip is CYCLIC (a -> (a+1) % K):
    k, n = 7, 0.35
    p_up = torch.zeros(k, k, dtype=torch.float64)
    p_up[0, 0] = 1 - n
    p_up[0, 1] = n
    for i in range(1, k - 1):
        p_up[i, i] = 1 - n
        p_up[i, i + 1] = n
    p_up[k - 1, k - 1] = 1 - n
    p_up[k - 1, 0] = n
    assert torch.allclose(build_transition_matrix("pairflip", k, rate=n), p_up, atol=1e-12)

    # default_corrupt rate=0 chooses 0 indices -> identity; rate in (0,1) corrupts with redraw from all K.
    y = torch.arange(10).repeat(30)
    y0 = corrupt_labels(y, mode="mcr2_uniform", rate=0.0, num_classes=10, seed=1)
    assert torch.equal(y0, y)
