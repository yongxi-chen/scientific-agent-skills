"""Tests for coding_rate.py and hierarchy.py (float64 identities at 1e-10 tolerance)."""

from __future__ import annotations

import math

import pytest
import torch

from coding_rate import (
    coding_rate_from_covariance,
    coding_rates,
    effective_dimension,
    entropy,
    normalize_columns,
    weighted_second_moments,
)
from hierarchy import (
    LABEL_COST_MODES,
    TreeNode,
    build_label_tree,
    clone_tree,
    cond_from_labels,
    evaluate_tree,
    internal_nodes,
    iter_nodes,
    leaf_label_probabilities,
    leaf_nodes,
    leaf_probs_from_membership,
    make_balanced_tree,
    make_flat_tree,
    node_label_stats,
    propagate_pi,
    validate_cond,
)


def _rand_cond(root: TreeNode, m: int, generator: torch.Generator, temp: float = 1.5) -> dict[TreeNode, torch.Tensor]:
    out: dict[TreeNode, torch.Tensor] = {}
    for v in internal_nodes(root):
        k = len(v.children)
        logits = torch.randn(m, k, generator=generator, dtype=torch.float64) * temp
        out[v] = torch.softmax(logits, dim=-1)
    return out


def test_entropy_and_normalize_columns():
    p = torch.tensor([[0.5, 0.5], [0.0, 1.0], [1.0, 0.0]], dtype=torch.float64, requires_grad=True)
    h = entropy(p, dim=-1)
    assert h.shape == (3,)
    assert torch.allclose(h.detach(), torch.tensor([math.log(2.0), 0.0, 0.0], dtype=torch.float64), atol=1e-12)
    grad = torch.autograd.grad(h.sum(), p)[0]
    assert torch.isfinite(grad).all()

    z = torch.tensor([[3.0, 0.0], [4.0, 0.0]], dtype=torch.float64)
    zn = normalize_columns(z)
    assert torch.allclose(zn.norm(dim=0), torch.tensor([1.0, 0.0], dtype=torch.float64), atol=1e-12)


def test_weighted_second_moments_and_coding_rate_closed_match():
    torch.manual_seed(0)
    d, m, B = 7, 53, 5
    z = torch.randn(d, m, dtype=torch.float64)
    weights = torch.rand(B, m, dtype=torch.float64) * 2.0
    t, sigma = weighted_second_moments(z, weights)
    assert sigma.shape == (B, d, d) and t.shape == (B,)
    assert torch.allclose(sigma, sigma.transpose(-1, -2), atol=1e-12)
    for b in range(B):
        manual = (z * weights[b].unsqueeze(0)) @ z.T / float(t[b])
        assert torch.allclose(sigma[b], manual, atol=1e-11)

    rates, t2 = coding_rates(z, weights, eps=0.7)
    assert torch.allclose(t, t2)
    for b in range(B):
        r_manual = 0.5 * torch.logdet(torch.eye(d, dtype=torch.float64) + (d / 0.7**2) * sigma[b])
        assert abs(float(rates[b]) - float(r_manual)) < 1e-10

    # Empty mass rows (t <= t_min) have R = 0 explicitly.
    w_empty = weights.clone()
    w_empty[0] = 0.0
    r_e, t_e = coding_rates(z, w_empty, eps=0.5)
    assert float(r_e[0]) == 0.0 and float(t_e[0]) == 0.0

    with pytest.raises(ValueError):
        coding_rate_from_covariance(sigma[0], 0.0)
    with pytest.raises(ValueError):
        coding_rate_from_covariance(torch.eye(3)[:2], 0.5)


def test_coding_rate_never_needs_m_by_m():
    # Large m with tiny d works and returns (B,) rates via batched Cholesky of (B, d, d).
    d, m, B = 5, 2500, 6
    z = torch.randn(d, m, dtype=torch.float64)
    w = torch.rand(B, m, dtype=torch.float64)
    r, t = coding_rates(z, w, eps=0.4)
    assert r.shape == (B,) and t.shape == (B,) and torch.isfinite(r).all()


def test_effective_dimension_properties():
    torch.manual_seed(1)
    a = torch.randn(8, 5, dtype=torch.float64)
    sigma_rank5 = a @ a.T  # rank 5 in 8D
    eps_list = [0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 5.0, 20.0, 100.0]
    deff = [float(effective_dimension(sigma_rank5, e)) for e in eps_list]
    assert all(0.0 <= v <= 5.0 + 1e-9 for v in deff)
    assert all(b <= a + 1e-12 for a, b in zip(deff, deff[1:])), deff
    assert deff[0] > 4.9  # near rank as eps -> 0
    assert deff[-1] < 0.2  # near 0 as eps -> inf

    # Exact rank for exact zero eigenvalues at small eps
    assert abs(float(effective_dimension(sigma_rank5, 1e-4)) - 5.0) < 1e-4  # ~1e-15 eig rounding at eps=1e-4 gives ~1e-7
    assert float(effective_dimension(torch.zeros(8, 8, dtype=torch.float64), 0.5)) == 0.0

    # Derivative check: d_eff = dR / d ln(1/eps) via central finite difference on u = ln(eps)
    sig = sigma_rank5
    for eps in [0.3, 1.0, 3.0]:
        h = 1e-4
        r_minus = float(coding_rate_from_covariance(sig, eps * math.exp(-h)))
        r_plus = float(coding_rate_from_covariance(sig, eps * math.exp(h)))
        fd_deriv = (r_minus - r_plus) / (2.0 * h)
        assert abs(float(effective_dimension(sig, eps)) - fd_deriv) < 1e-8


@pytest.mark.parametrize("mode", LABEL_COST_MODES)
@pytest.mark.parametrize("eps", [0.1, 0.5, 2.0])
def test_p1_code_length_identity_and_gain(mode: str, eps: float):
    gen = torch.Generator(device="cpu").manual_seed(123 + int(eps * 100))
    z = torch.randn(11, 90, generator=gen, dtype=torch.float64)
    # Two-level non-contiguous fine labels
    root = build_label_tree([[5, 1, 9], [2, 12]])
    cond = _rand_cond(root, 90, gen)
    st = evaluate_tree(z, root, cond, eps=eps, label_cost=mode)
    assert abs(float(st.code_length - (st.leaf_rate_sum + st.label_cost_sum))) < 1e-10
    assert abs(float(st.gain - (st.r_root - st.code_length))) < 1e-12
    assert abs(float(st.subtree_code[root]) - float(st.code_length)) < 1e-10
    # sum P_l over leaves is 1
    assert abs(sum(float(st.prob[l]) for l in leaf_nodes(root)) - 1.0) < 1e-10

    # 3-level balanced tree
    root3 = make_balanced_tree([2, 3, 2])
    cond3 = _rand_cond(root3, 90, gen)
    st3 = evaluate_tree(z, root3, cond3, eps=eps, label_cost=mode)
    assert abs(float(st3.code_length - (st3.leaf_rate_sum + st3.label_cost_sum))) < 1e-10

    # Flat star tree with label_cost="none" is pure MCR2 Rc
    rf = make_flat_tree(7)
    cf = _rand_cond(rf, 90, gen)
    stf = evaluate_tree(z, rf, cf, eps=eps, label_cost="none")
    assert abs(float(stf.code_length) - float(stf.leaf_rate_sum)) < 1e-12
    assert float(stf.label_cost_sum) == 0.0


def test_p1_with_near_empty_subtree():
    gen = torch.Generator(device="cpu").manual_seed(55)
    z = torch.randn(6, 40, generator=gen, dtype=torch.float64)
    for mode in ("soft", "hard"):
        root = make_balanced_tree([3, 2])
        cond = _rand_cond(root, 40, gen)
        cond[root][:, 2] = 1e-20
        cond[root] = cond[root] / cond[root].sum(-1, keepdim=True)
        st = evaluate_tree(z, root, cond, eps=0.4, label_cost=mode)
        assert abs(float(st.code_length - (st.leaf_rate_sum + st.label_cost_sum))) < 1e-10


def test_single_leaf_root_tree():
    z = torch.randn(5, 30, dtype=torch.float64)
    root = TreeNode("only_root", label=0)
    st = evaluate_tree(z, root, None, eps=0.3, label_cost="soft")
    assert abs(float(st.code_length - st.r_root)) < 1e-12
    assert abs(float(st.gain)) < 1e-12
    assert st.leaf_rate_sum.item() == st.code_length.item()


def test_label_cost_semantics_bounds_chain_and_mi():
    torch.manual_seed(7)
    m, d = 64, 8
    z = torch.randn(d, m, dtype=torch.float64)
    root = make_balanced_tree([4, 3])
    cond = _rand_cond(root, m, torch.Generator().manual_seed(7), temp=2.0)
    st_soft = evaluate_tree(z, root, cond, eps=0.5, label_cost="soft")
    st_hard = evaluate_tree(z, root, cond, eps=0.5, label_cost="hard")
    st_none = evaluate_tree(z, root, cond, eps=0.5, label_cost="none")

    for v in internal_nodes(root):
        lam_s = float(st_soft.lambda_info[v])
        hp = float(st_soft.p_entropy[v])
        assert -1e-12 <= lam_s <= hp + 1e-10
        assert abs(float(st_none.lambda_info[v])) == 0.0
        assert float(st_soft.p_child[v].sum()) == pytest.approx(1.0, abs=1e-12)

    # hard label_cost gives info_cost == H(P_leaf) == st.h_leaf (chain rule)
    assert abs(float(st_hard.label_cost_sum) - float(st_hard.h_leaf)) < 1e-10
    p_leaf = torch.stack([st_hard.prob[l] for l in leaf_nodes(root)])
    assert abs(float(st_hard.h_leaf) - float(entropy(p_leaf, dim=0))) < 1e-12

    # soft label_cost gives info_cost == I(L; sample) = H(P_leaf) - E H(pi_{.|i}^{leaf})
    pi_leaf_mat = torch.stack([st_soft.membership[l] for l in leaf_nodes(root)], dim=1)  # (m, L)
    assert abs(float(st_soft.label_cost_sum) - float(st_soft.h_leaf - entropy(pi_leaf_mat, dim=1).mean())) < 1e-10

    # On hard one-hot cond from labels, soft == hard == H(p) == info_cost == H(P_leaf).
    lvs = leaf_nodes(root)
    labels = torch.randint(0, len(lvs), (m,))
    oh_cond = cond_from_labels(root, torch.tensor([l.label for l in lvs])[labels], smoothing=0.0)
    so = evaluate_tree(z, root, oh_cond, eps=0.5, label_cost="soft")
    ha = evaluate_tree(z, root, oh_cond, eps=0.5, label_cost="hard")
    assert abs(float(so.label_cost_sum) - float(ha.label_cost_sum)) < 1e-12
    assert abs(float(so.label_cost_sum) - float(so.h_leaf)) < 1e-12

    # Constant cond rows across samples -> Lambda == 0 (MI = 0)
    const_cond = {}
    for v in internal_nodes(root):
        row = torch.full((1, len(v.children)), 1.0 / len(v.children), dtype=torch.float64)
        const_cond[v] = row.repeat(m, 1)
    st_const = evaluate_tree(z, root, const_cond, eps=0.5, label_cost="soft")
    assert abs(float(st_const.label_cost_sum)) < 1e-12


def test_delta_rate_nonnegative():
    z = torch.randn(10, 120, dtype=torch.float64)
    root = make_balanced_tree([3, 2])
    cond = _rand_cond(root, 120, torch.Generator().manual_seed(42))
    st = evaluate_tree(z, root, cond, eps=0.6, label_cost="none")
    for v in internal_nodes(root):
        assert float(st.delta_rate[v]) >= -1e-10


def test_leaf_probs_mapping_non_contiguous_and_consistency():
    root = build_label_tree([[4, 1], [9, 2, 7]])
    y = torch.tensor([4, 1, 9, 2, 7, 1, 4, 9])
    m = y.numel()
    cond = cond_from_labels(root, y, smoothing=0.1)
    pi = propagate_pi(root, cond)
    probs = leaf_probs_from_membership(pi, root, num_classes=10)
    probs2 = leaf_label_probabilities(pi, root, num_classes=10)
    assert probs.shape == (m, 10)
    assert torch.allclose(probs, probs2, atol=1e-12)
    assert torch.allclose(probs.sum(dim=1), torch.ones(m, dtype=torch.float64), atol=1e-12)
    # Only columns {1, 2, 4, 7, 9} may be nonzero; all other columns are exactly zero
    zero_cols = [c for c in range(10) if c not in {1, 2, 4, 7, 9}]
    assert len(zero_cols) == 5
    for c in zero_cols:
        assert torch.all(probs[:, c] == 0.0)
    assert torch.all(probs[:, [1, 2, 4, 7, 9]].sum(dim=-1) > 0.99)

    st = evaluate_tree(torch.randn(6, m, dtype=torch.float64), root, cond, eps=0.4, label_cost="soft")
    st_p = leaf_probs_from_membership(st.membership, root, 10)
    assert torch.allclose(st_p, probs, atol=1e-12)

    # evaluate_tree works with label=None leaves; leaf_label_probabilities/cond_from_labels raise ValueError
    r_nolabel = TreeNode("r", children=[TreeNode("a"), TreeNode("b")])
    st_none_lab = evaluate_tree(torch.randn(4, 10, dtype=torch.float64), r_nolabel, {r_nolabel: torch.full((10, 2), 0.5, dtype=torch.float64)}, eps=0.3)
    assert st_none_lab.code_length.isfinite
    with pytest.raises(ValueError):
        cond_from_labels(r_nolabel, torch.zeros(10, dtype=torch.long), smoothing=0.05)
    with pytest.raises(ValueError):
        leaf_probs_from_membership({n: torch.ones(10, dtype=torch.float64) * 0.5 for n in [r_nolabel.children[0], r_nolabel.children[1]]}, r_nolabel, 2)


def test_build_label_tree_and_cond_from_labels_error_handling():
    with pytest.raises(ValueError):
        build_label_tree([[1, 2], [2, 3]])  # label 2 in two groups
    with pytest.raises(ValueError):
        build_label_tree([[1, 2], []])  # empty group
    root = make_flat_tree(4)
    with pytest.raises(ValueError):
        cond_from_labels(root, torch.tensor([0, 1, 5]), smoothing=0.05)  # label 5 not on leaves
    with pytest.raises(ValueError):
        cond_from_labels(root, torch.tensor([0, 1, 2]), smoothing=1.0)


def test_propagate_pi_conservation_and_validate_cond():
    root = build_label_tree([[0, 1, 2], [3, 4]])
    m = 25
    cond = _rand_cond(root, m, torch.Generator().manual_seed(3))
    assert validate_cond(root, cond, m) == []
    pi = propagate_pi(root, cond)
    for v in internal_nodes(root):
        child_sum = sum(pi[ch] for ch in v.children)
        assert torch.allclose(pi[v], child_sum, atol=1e-12)
    leaves_sum = sum(pi[l] for l in leaf_nodes(root))
    assert torch.allclose(leaves_sum, torch.ones(m, dtype=torch.float64), atol=1e-12)

    bad = dict(cond)
    bad[root] = torch.ones(m, 5, dtype=torch.float64)
    errs = validate_cond(root, bad, m)
    assert any("shape" in s for s in errs)
    with pytest.raises(ValueError):
        evaluate_tree(torch.randn(4, m, dtype=torch.float64), root, {root: torch.ones(m, 1, dtype=torch.float64)}, eps=0.5)


def test_clone_tree_independence_and_grad_semantics():
    root = make_balanced_tree([2, 2])
    c1 = torch.full((10, 2), 0.5, dtype=torch.float64, requires_grad=True)
    cond = {root: c1}
    for ch in root.children:
        cond[ch] = torch.full((10, 2), 0.5, dtype=torch.float64)
    new_root, new_cond = clone_tree(root, cond, detach=False)
    assert new_root is not root and new_root.name == root.name
    assert set(new_cond.keys()) == set(internal_nodes(new_root))
    assert all(k in [n for n in iter_nodes(new_root)] for k in new_cond)
    assert new_cond[new_root].requires_grad and new_cond[new_root].grad_fn is not None

    new_root.children[0].children = []
    assert len(root.children) == 2 and len(root.children[0].children) == 2  # original structure untouched
    new_cond[new_root].zero_()
    assert torch.allclose(cond[root], torch.full((10, 2), 0.5, dtype=torch.float64))

    nroot2, ndet2 = clone_tree(root, cond, detach=True)
    first_n = internal_nodes(nroot2)[0]
    assert not ndet2[first_n].requires_grad and ndet2[first_n].grad_fn is None
