"""Tests for partition_opt.py: MM/BA monotonicity, local proxies, exact split/merge invariants."""

from __future__ import annotations

import pytest
import torch

from hierarchy import (
    TreeNode,
    build_label_tree,
    clone_tree,
    cond_from_labels,
    evaluate_tree,
    internal_nodes,
    iter_nodes,
    leaf_nodes,
    make_balanced_tree,
    make_flat_tree,
)
from partition_opt import (
    bottom_up_merge,
    local_node_objective,
    merge_node_to_leaf,
    optimize_cond_mm_ba,
    refine_tree_local_mm_ba,
    split_leaf_node,
    top_down_split,
    try_merge_to_leaf,
    try_split_leaf,
    weighted_kmeans_cond,
)
from subspace_sim import make_orthogonal_benchmark, orthogonal_balanced_closed_form


def _tree_signature(root):
    return [(n.name, n.label, tuple(c.name for c in n.children)) for n in iter_nodes(root)]


def _cond_snapshot(root, cond):
    return {v: cond[v].clone() for v in internal_nodes(root)}


def test_local_node_objective_matches_subtree_code_for_leaf_children():
    torch.manual_seed(10)
    z = torch.randn(8, 60, dtype=torch.float64)
    # 2-level tree: root has internal children (proxy), coarse nodes have leaf children (exact)
    root = build_label_tree([[0, 1, 2], [3, 4], [5, 6]])
    m = z.shape[1]
    cond = {v: torch.softmax(torch.randn(m, len(v.children), dtype=torch.float64), dim=-1) for v in internal_nodes(root)}
    for mode in ("soft", "hard", "none"):
        st = evaluate_tree(z, root, cond, eps=0.6, label_cost=mode)
        # For coarse nodes (all children leaves), local objective == subtree_code[node]
        for cnode in root.children:
            val, info = local_node_objective(z, st.membership[cnode], cond[cnode], eps=0.6, label_cost=mode)
            assert abs(float(val) - float(st.subtree_code[cnode])) < 1e-10
            assert info["r_child"].shape == (len(cnode.children),)
            assert info["t_child"].shape == (len(cnode.children),)
        # For root with internal children, L_root != Z_root generally -> proxy check (finite)
        val_root, _ = local_node_objective(z, st.membership[root], cond[root], eps=0.6, label_cost=mode)
        assert torch.isfinite(val_root)


@pytest.mark.parametrize("mode", ["soft", "hard", "none"])
def test_optimize_cond_mm_ba_monotone_and_not_mutating_inputs(mode: str):
    torch.manual_seed(21)
    d, m, k = 12, 70, 4
    z = torch.randn(d, m, dtype=torch.float64)
    pi_parent = torch.rand(m, dtype=torch.float64) * 2.0 + 0.1
    cond_init = torch.rand(m, k, dtype=torch.float64)
    cond_init = cond_init / cond_init.sum(-1, keepdim=True)
    orig_pi = pi_parent.clone()
    orig_q = cond_init.clone()

    res = optimize_cond_mm_ba(
        z, pi_parent, k, eps=0.5, cond_init=cond_init,
        label_cost=mode, n_iters=20, eta0=10.0,
    )
    h = res.objective_history
    assert len(h) >= 1
    assert all(b <= a + 1e-11 for a, b in zip(h[:-1], h[1:])), f"non-monotone: {h}"
    assert res.cond.shape == (m, k)
    assert torch.allclose(res.cond.sum(-1), torch.ones(m, dtype=torch.float64), atol=1e-12)
    assert float(res.cond.min()) > 0.0  # q_floor keeps positive
    assert not res.cond.requires_grad
    # Inputs untouched
    assert torch.equal(pi_parent, orig_pi) and torch.equal(cond_init, orig_q)
    # History last equals exact local objective on returned cond
    val_final, _ = local_node_objective(z, pi_parent, res.cond, eps=0.5, label_cost=mode)
    assert abs(float(val_final) - h[-1]) < 1e-8


def test_optimize_cond_mm_ba_shape_and_param_validation():
    z = torch.randn(5, 20, dtype=torch.float64)
    pi = torch.ones(20, dtype=torch.float64)
    with pytest.raises(ValueError):
        optimize_cond_mm_ba(z, pi, 0, eps=0.5)
    with pytest.raises(ValueError):
        optimize_cond_mm_ba(z, pi, 3, eps=0.0)
    with pytest.raises(ValueError):
        optimize_cond_mm_ba(z, pi, 3, eps=0.5, label_cost="bogus")
    with pytest.raises(ValueError):
        optimize_cond_mm_ba(z, pi, 3, eps=0.5, uniform_mix=-0.1)
    with pytest.raises(ValueError):
        optimize_cond_mm_ba(z, torch.ones(5, dtype=torch.float64), 3, eps=0.5)


def test_weighted_kmeans_cond_deterministic_local_rng_and_separation():
    # 3 well-separated 2D clusters placed in 4D; weighted kmeans should cluster cleanly
    g = torch.Generator(device="cpu").manual_seed(5)
    centers = torch.tensor([[20.0, 0, 0, 0], [0.0, 20, 0, 0], [0.0, 0, 20, 0]], dtype=torch.float64)
    zs = []
    for j in range(3):
        pts = centers[j].unsqueeze(0) + 0.1 * torch.randn(25, 4, generator=g, dtype=torch.float64)
        zs.append(pts.T)
    z = torch.cat(zs, dim=1)  # (4, 75) columns
    w = torch.ones(75, dtype=torch.float64)

    torch.manual_seed(111)
    q1 = weighted_kmeans_cond(z, w, 3, seed=42)
    torch.manual_seed(999)
    q2 = weighted_kmeans_cond(z, w, 3, seed=42)
    assert torch.equal(q1, q2)  # global torch seed irrelevant, local generator seed=42
    assert q1.shape == (75, 3) and torch.allclose(q1.sum(-1), torch.ones(75, dtype=torch.float64), atol=1e-12)
    from diagnostics import clustering_accuracy
    true_labels = [0] * 25 + [1] * 25 + [2] * 25  # columns concatenated block-by-block above
    assert clustering_accuracy(true_labels, q1.argmax(-1).tolist()) == 1.0

    # k-means works on z inside optimize_cond_mm_ba when cond_init=None
    res = optimize_cond_mm_ba(z, w, 3, eps=0.5, cond_init=None, n_iters=5, seed=42)
    assert res.cond.shape == (75, 3)

    # Empty weights -> uniform cond without crashing
    q_empty = weighted_kmeans_cond(z, torch.zeros(75, dtype=torch.float64), 4)
    assert torch.allclose(q_empty, torch.full_like(q_empty, 0.25))


def test_refine_tree_local_mm_ba_local_histories_monotone_and_flags():
    torch.manual_seed(33)
    z = torch.randn(14, 120, dtype=torch.float64)
    root = build_label_tree([[0, 1, 2], [3, 4, 5]])
    cond0 = cond_from_labels(root, torch.randint(0, 6, (120,)), smoothing=0.05)
    orig_root_cond = cond0[root].clone()
    res = refine_tree_local_mm_ba(
        z, root, cond0, eps=0.5, label_cost="soft", n_sweeps=2, n_iters_per_node=8, refine_root=False
    )
    assert root in res.cond
    assert torch.equal(res.cond[root], orig_root_cond)  # refine_root=False leaves root cond untouched
    assert torch.equal(cond0[root], orig_root_cond)  # input cond dict's tensors untouched
    assert len(res.sweep_code_lengths) == 3  # initial + 2 sweeps
    assert len(res.local_histories) > 0
    for node, hist in res.local_histories:
        assert node is not root
        assert all(b <= a + 1e-9 for a, b in zip(hist[:-1], hist[1:]))

    # max_depth=0 restricts to root only (depth 0) when refine_root=True
    res2 = refine_tree_local_mm_ba(
        z, root, cond0, eps=0.5, label_cost="none", n_sweeps=1, n_iters_per_node=5, refine_root=True, max_depth=0
    )
    assert [n.name for n, _ in res2.local_histories] == [root.name]


def test_exact_merge_delta_identity_for_every_internal_node():
    torch.manual_seed(44)
    d, m = 10, 80
    z = torch.randn(d, m, dtype=torch.float64)
    root = make_balanced_tree([3, 3])  # 3 internal at level 1 + root -> 4 internal nodes, 9 leaves
    cond = {v: torch.softmax(torch.randn(m, len(v.children), dtype=torch.float64), dim=-1) for v in internal_nodes(root)}
    for mode in ("soft", "hard", "none"):
        st0 = evaluate_tree(z, root, cond, eps=0.7, label_cost=mode)
        for target in internal_nodes(root):
            rc, cc = clone_tree(root, cond)
            tc = next(n for n in iter_nodes(rc) if n.name == target.name)
            merge_node_to_leaf(tc, cc)
            st1 = evaluate_tree(z, rc, cc, eps=0.7, label_cost=mode)
            expected_delta = float(st0.prob[target] * (st0.rate[target] - st0.subtree_code[target]))
            actual_delta = float(st1.code_length - st0.code_length)
            assert abs(actual_delta - expected_delta) < 1e-10
            assert tc.is_leaf


def test_split_and_merge_accept_reject_restore_and_code_after_exact():
    # Use orthogonal benchmark data so splitting genuinely helps at moderate eps.
    bench = make_orthogonal_benchmark(num_subspaces=4, rank=2, ambient_dim=16, variance=2.0, background=0.05,
                                      samples_per_subspace=40, seed=19, dtype=torch.float64)
    z = bench.z  # (16, 160)
    root = make_flat_tree(2, labels=[0, 1])  # 2 leaves
    # Merge real labels into 2 super-groups to initialize root cond? Instead start with soft random 2-way cond.
    gen = torch.Generator().manual_seed(4)
    cond = {root: torch.softmax(torch.randn(z.shape[1], 2, generator=gen, dtype=torch.float64), dim=-1)}

    # 1) Rejected merge restores everything and reports code_before == code_after
    internal0 = [u for u in internal_nodes(root)]
    assert internal0 == [root]  # star tree only root is internal; root is mergeable!
    sig_before = _tree_signature(root)
    csnap = _cond_snapshot(root, cond)
    st_before = evaluate_tree(z, root, cond, eps=0.5, label_cost="soft")
    mv = try_merge_to_leaf(z, root, cond, root, eps=0.5, label_cost="soft", accept_tol=1e9)
    assert mv.accepted is False
    assert mv.code_before == mv.code_after and mv.gain_before == mv.gain_after
    assert abs(mv.code_before - float(st_before.code_length)) < 1e-12
    assert _tree_signature(root) == sig_before
    assert all(torch.equal(cond[k], csnap[k]) for k in csnap)
    st_after_call = evaluate_tree(z, root, cond, eps=0.5, label_cost="soft")
    assert abs(float(st_after_call.code_length) - mv.code_before) < 1e-10

    # 2) Forced-accept merge (very negative accept_tol) reports code_after matching fresh evaluate_tree <1e-10
    # Build a non-root internal target on a 2-level tree for merge:
    root2 = build_label_tree([[0, 1], [2, 3], [4, 5]])
    c2 = cond_from_labels(root2, bench.y[:120] % 6, smoothing=0.1)  # labels 0..5 in 0..5 groups
    z2 = z[:, :120]
    target_leaf = leaf_nodes(root2)[0]  # label 0
    st_pre_forced = evaluate_tree(z2, root2, c2, eps=0.5, label_cost="none")
    mvs = try_split_leaf(z2, root2, c2, target_leaf, eps=0.5, label_cost="none",
                         num_children=2, labels=[20, 21], accept_tol=-1e9, mm_iters=3)
    assert mvs.accepted is True  # forced accept via negative accept_tol
    assert len(target_leaf.children) == 2
    assert [l.label for l in target_leaf.children] == [20, 21]
    st_fresh = evaluate_tree(z2, root2, c2, eps=0.5, label_cost="none")
    assert abs(mvs.code_before - float(st_pre_forced.code_length)) < 1e-10
    assert abs(mvs.code_after - float(st_fresh.code_length)) < 1e-10

    # Clean rejection of a split on another leaf restores labels/children/cond exactly:
    another_leaf = [l for l in leaf_nodes(root2) if l.label in (1, 2)][0]
    sig_before_rej = _tree_signature(root2)
    cond_keys_before = set(c2.keys())
    st_pre_rej = evaluate_tree(z2, root2, c2, eps=0.5, label_cost="soft")
    mvr = try_split_leaf(z2, root2, c2, another_leaf, eps=0.5, label_cost="soft", num_children=3, labels=[30, 31, 32], accept_tol=1e9, mm_iters=2)
    assert mvr.accepted is False and mvr.code_before == mvr.code_after
    assert _tree_signature(root2) == sig_before_rej
    assert set(c2.keys()) == cond_keys_before and another_leaf.is_leaf
    assert abs(float(evaluate_tree(z2, root2, c2, eps=0.5, label_cost="soft").code_length) - st_pre_rej.code_length) < 1e-10

    # Split validation errors
    with pytest.raises(ValueError):
        try_split_leaf(z2, root2, c2, target_leaf, eps=0.5)  # no longer a leaf
    leaf_small_mass_test = TreeNode("ext", children=[])
    with pytest.raises(ValueError):
        try_split_leaf(z2, root2, c2, leaf_small_mass_test, eps=0.5)


def test_try_merge_to_leaf_on_child_and_bottom_up_top_down_invariants():
    bench = make_orthogonal_benchmark(num_subspaces=4, rank=2, ambient_dim=20, variance=2.0, background=0.05,
                                      samples_per_subspace=25, seed=33, dtype=torch.float64)
    z = bench.z
    root = build_label_tree([[0, 1], [2, 3], [4, 5], [6, 7]])
    cond = cond_from_labels(root, (torch.arange(z.shape[1]) % 8), smoothing=0.1)

    # Force-merge root.children[1] (internal) with very negative accept_tol -> accepted and matches fresh eval
    target = root.children[1]
    t_children_before = list(target.children)
    mv = try_merge_to_leaf(z, root, cond, target, eps=0.5, label_cost="soft", accept_tol=-1e9)
    assert mv.accepted and target.is_leaf
    assert target not in cond and all(n not in cond for n in t_children_before)
    st_now = evaluate_tree(z, root, cond, eps=0.5, label_cost="soft")
    assert abs(float(st_now.code_length) - mv.code_after) < 1e-10
    with pytest.raises(ValueError):
        try_merge_to_leaf(z, root, cond, root.children[2].children[0], eps=0.5)  # leaf cannot merge

    # min_mass rejection restores nothing and immediately rejects:
    r_m = make_flat_tree(4)
    cm_m = torch.full((z.shape[1], 4), 0.0, dtype=torch.float64)
    cm_m[:, 0] = 1e-10  # leaf 0 has tiny mass << min_mass
    cm_m[:, 1:] = (1.0 - 1e-10) / 3.0
    m_low = try_split_leaf(z, r_m, {r_m: cm_m}, r_m.children[0], eps=0.5, min_mass=1e-3)
    assert not m_low.accepted and m_low.code_before == m_low.code_after and r_m.children[0].is_leaf

    # Fresh flat star of 4 leaves at depth 1: top_down_split (max_depth=2) splits real depth-1 leaves
    bench2 = make_orthogonal_benchmark(num_subspaces=4, rank=3, ambient_dim=16, variance=2.0, background=0.05,
                                       samples_per_subspace=40, seed=17, dtype=torch.float64)
    z2 = bench2.z
    root_s = make_flat_tree(4)
    cond_s = {root_s: weighted_kmeans_cond(z2, torch.ones(z2.shape[1], dtype=torch.float64), 4, seed=7)}
    ms = top_down_split(z2, root_s, cond_s, eps=0.5, max_depth=2, num_children=2, label_cost="soft", mm_iters=5, min_mass=1.0, seed=3)
    acc_s = [m for m in ms if m.accepted]
    for m in acc_s:
        assert m.code_after < m.code_before - 1e-9
        assert m.gain_after > m.gain_before
    for m in ms:
        if not m.accepted:
            assert m.code_after == m.code_before
    # Sum of depth leaf weights: every accepted split adds num_children - 1 = 1 leaf
    expected_leaves = 4 + len(acc_s)
    assert len(leaf_nodes(root_s)) == expected_leaves
    if acc_s:
        st_last = evaluate_tree(z2, root_s, cond_s, eps=0.5, label_cost="soft")
        assert abs(float(st_last.code_length) - acc_s[-1].code_after) < 1e-10
    # Every leaf after top_down_split with max_depth=2 has depth <= 2:
    from hierarchy import node_depths
    assert all(node_depths(root_s)[l] <= 2 for l in leaf_nodes(root_s))

    # Also build a 2-level tree with internal depth-1 children to test bottom_up_merge on multiple internal nodes:
    root_b = build_label_tree([[0, 1], [2, 3], [4, 5], [6, 7]])
    cond_b = cond_from_labels(root_b, torch.arange(z2.shape[1]) % 8, smoothing=0.05)
    code_before_merge = float(evaluate_tree(z2, root_b, cond_b, eps=20.0, label_cost="soft").code_length)
    mm = bottom_up_merge(z2, root_b, cond_b, eps=20.0, label_cost="soft", accept_tol=1e-9)
    last_c = code_before_merge
    for m in mm:
        if m.accepted:
            assert m.code_after < last_c - 1e-9
            last_c = m.code_after
        else:
            assert m.code_after == last_c
    st_final = evaluate_tree(z2, root_b, cond_b, eps=20.0, label_cost="soft")
    assert abs(float(st_final.code_length) - last_c) < 1e-10
    # max_merges cap respected
    mm_cap = bottom_up_merge(z2, root_b, cond_b, eps=20.0, max_merges=0)
    assert mm_cap == []


def test_low_level_helpers_errors_and_mutation():
    r = TreeNode("r", children=[TreeNode("l1"), TreeNode("l2")])
    with pytest.raises(ValueError):
        merge_node_to_leaf(r.children[0])  # leaf has nothing to merge
    with pytest.raises(ValueError):
        split_leaf_node(r, 2)  # cannot split a non-leaf
    detached = merge_node_to_leaf(r, cond={})
    assert r.is_leaf and len(detached) == 2
    with pytest.raises(ValueError):
        merge_node_to_leaf(r)  # now a leaf
    kids = split_leaf_node(r, 3, labels=[7, 8, 9])
    assert not r.is_leaf and len(kids) == 3 and [k.label for k in kids] == [7, 8, 9]
    with pytest.raises(ValueError):
        split_leaf_node(TreeNode("t"), 0)
