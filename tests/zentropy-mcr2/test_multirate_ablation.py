"""Tests for mainline A vs switchable option B (intermediate coding rates in global code length).

Runs with only Python stdlib, torch, and pytest (no numpy/sklearn/torchvision).
Mainline A (defaults of evaluate_tree, refine_tree_local_mm_ba, etc.) must remain
bit-for-bit compatible with its original behavior; B is strictly opt-in.
"""

from __future__ import annotations

import inspect

import pytest
import torch

from hierarchy import (
    TreeNode,
    build_label_tree,
    cond_from_labels,
    evaluate_tree,
    internal_nodes,
    leaf_nodes,
    make_flat_tree,
    propagate_pi,
)
from partition_opt import (
    bottom_up_merge,
    local_node_objective,
    refine_tree_local_mm_ba,
    top_down_split,
    try_merge_to_leaf,
    try_split_leaf,
)

import run_experiment as rexp
import zentropy_experiments as zexp


def _three_level_tree():
    leaves = [TreeNode(f"l{i}", label=i) for i in range(8)]
    mids = [TreeNode(f"m{j}", children=[leaves[2 * j], leaves[2 * j + 1]]) for j in range(4)]
    coarse = [TreeNode(f"c{k}", children=[mids[2 * k], mids[2 * k + 1]]) for k in range(2)]
    root = TreeNode("root", children=coarse)
    return root


def _rand_cond(root: TreeNode, m: int, seed: int = 0, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    cond = {}
    for u in internal_nodes(root):
        q = torch.rand((m, len(u.children)), generator=g, dtype=dtype)
        cond[u] = q / q.sum(dim=-1, keepdim=True)
    return cond


def test_default_a_unchanged_and_explicit_zero_b_equals_default():
    torch.manual_seed(1)
    z = torch.randn(6, 40, dtype=torch.float64)
    root = _three_level_tree()
    cond = _rand_cond(root, 40, seed=11)
    for lc in ("soft", "hard", "none"):
        st_default = evaluate_tree(z, root, cond, eps=0.5, label_cost=lc)
        st_explicit = evaluate_tree(
            z, root, cond, eps=0.5, label_cost=lc, intermediate_rate_weight=0.0, info_cost_weight=1.0
        )
        assert torch.equal(st_default.code_length, st_explicit.code_length)
        assert abs(float(st_default.code_length) - float(st_default.leaf_rate_sum + st_default.label_cost_sum)) < 1e-10
        assert abs(float(st_default.code_length) - float(st_default.subtree_code[root])) < 1e-10
        assert abs(float(st_default.gain) - float(st_default.r_root - st_default.code_length)) < 1e-12
        # Intermediate sum field is computed for inspection and matches manual sum of P_w R_w on non-root internals.
        manual_mid = torch.tensor(0.0, dtype=torch.float64)
        for w in internal_nodes(root):
            if w is not root:
                manual_mid = manual_mid + st_default.prob[w] * st_default.rate[w]
        assert abs(float(st_default.intermediate_rate_sum) - float(manual_mid)) < 1e-12
        # Default A ignores intermediate rate weight in code_length when it is 0 even if info_cost_weight=1.
        st_b0 = evaluate_tree(z, root, cond, eps=0.5, label_cost=lc, intermediate_rate_weight=0.0)
        assert abs(float(st_b0.code_length) - float(st_default.code_length)) < 1e-12


def test_b_objective_formula_and_local_objective_alignment_identity():
    """Option B with alpha=1 equals sum_u P_u * local_node_objective(u), not collapsed to leaves."""
    torch.manual_seed(2)
    z = torch.randn(7, 60, dtype=torch.float64)
    root = _three_level_tree()  # 3 levels below root: coarse -> mid -> leaf
    cond = _rand_cond(root, 60, seed=22)
    alpha, lam_w = 1.0, 1.0
    st_b = evaluate_tree(
        z, root, cond, eps=0.4, label_cost="soft",
        intermediate_rate_weight=alpha, info_cost_weight=lam_w,
    )
    st_a = evaluate_tree(z, root, cond, eps=0.4, label_cost="soft")
    # Non-root internals exist on a 3-level tree, so B global code length differs from A's.
    assert float(st_b.code_length - st_a.code_length) != 0.0
    expected_b = st_b.leaf_rate_sum + alpha * st_b.intermediate_rate_sum + lam_w * st_b.label_cost_sum
    assert abs(float(st_b.code_length) - float(expected_b)) < 1e-10

    # Sum_{u internal} P_u L_u = sum_{w != root} P_w R_w + sum_u P_u Lambda_u = CL_nest at alpha=1, lam_w=1.
    pi = propagate_pi(root, cond)
    rhs = torch.tensor(0.0, dtype=torch.float64)
    for u in internal_nodes(root):
        lu, _ = local_node_objective(z, pi[u], cond[u], eps=0.4, label_cost="soft")
        rhs = rhs + st_b.prob[u] * lu
    assert abs(float(st_b.code_length) - float(rhs)) < 1e-10

    # Custom weights formula stays exact for general alpha and lam_w.
    st_bw = evaluate_tree(
        z, root, cond, eps=0.4, label_cost="hard", intermediate_rate_weight=0.7, info_cost_weight=1.3
    )
    assert abs(
        float(st_bw.code_length)
        - float(st_bw.leaf_rate_sum + 0.7 * st_bw.intermediate_rate_sum + 1.3 * st_bw.label_cost_sum)
    ) < 1e-10


def test_two_level_intermediate_sum_is_coarse_rates_and_flat_tree_b_equals_a():
    torch.manual_seed(3)
    z = torch.randn(8, 50, dtype=torch.float64)
    r2 = build_label_tree([[0, 1], [2, 3]])
    c2 = _rand_cond(r2, 50, seed=5)
    st = evaluate_tree(z, r2, c2, label_cost="none", intermediate_rate_weight=2.0)
    coarse_sum = torch.tensor(0.0, dtype=torch.float64)
    for ch in r2.children:
        assert ch.is_leaf is False
        coarse_sum = coarse_sum + st.prob[ch] * st.rate[ch]
    assert abs(float(st.intermediate_rate_sum) - float(coarse_sum)) < 1e-12

    rflat = make_flat_tree(4)
    q = torch.rand(50, 4, dtype=torch.float64)
    q /= q.sum(-1, keepdim=True)
    for lc in ("none", "hard", "soft"):
        a = evaluate_tree(z, rflat, {rflat: q}, label_cost=lc)
        b = evaluate_tree(z, rflat, {rflat: q}, label_cost=lc, intermediate_rate_weight=9.0)
        assert abs(float(b.intermediate_rate_sum)) == 0.0
        assert abs(float(a.code_length) - float(b.code_length)) < 1e-12

    # Root itself a leaf: code_length = R_root, gain = 0 even with B weights.
    rleaf = TreeNode("only", label=0)
    st1 = evaluate_tree(z, rleaf, None, label_cost="soft", intermediate_rate_weight=4.0)
    assert abs(float(st1.code_length) - float(st1.r_root)) < 1e-12
    assert abs(float(st1.gain)) < 1e-12

    with pytest.raises(ValueError):
        evaluate_tree(z, r2, c2, intermediate_rate_weight=-0.1)
    with pytest.raises(ValueError):
        evaluate_tree(z, r2, c2, info_cost_weight=-1.0)


def _cond_for_target_leaf_pi(root: TreeNode, pi_leaf_by_label: dict[int, torch.Tensor]) -> dict:
    cond = {}
    for u in internal_nodes(root):
        leaves_u = leaf_nodes(u)
        pi_u = sum(pi_leaf_by_label[int(l.label)] for l in leaves_u)
        cols = []
        for ch in u.children:
            pi_ch = sum(pi_leaf_by_label[int(l.label)] for l in leaf_nodes(ch))
            cols.append(pi_ch / pi_u)
        cond[u] = torch.stack(cols, dim=-1)
    return cond


def test_fixed_leaf_membership_collapse_holds_for_a_not_b():
    torch.manual_seed(42)
    z = torch.randn(7, 80, dtype=torch.float64)
    q = torch.rand(80, 4, dtype=torch.float64)
    q = q / q.sum(-1, keepdim=True)  # rows sum to 1 so pi_root = 1 = sum of leaf pi_l
    pi_by_label = {i: q[:, i] for i in range(4)}

    rf = make_flat_tree(4)
    ra = build_label_tree([[0, 1], [2, 3]])
    rb = build_label_tree([[0, 2], [1, 3]])
    trees_and_cond = [
        (rf, {rf: q.clone()}),
        (ra, _cond_for_target_leaf_pi(ra, pi_by_label)),
        (rb, _cond_for_target_leaf_pi(rb, pi_by_label)),
    ]
    for lc in ("none", "hard", "soft"):
        a_vals = []
        b_vals = []
        for r, c in trees_and_cond:
            st_a = evaluate_tree(z, r, c, eps=0.5, label_cost=lc)
            st_b = evaluate_tree(z, r, c, eps=0.5, label_cost=lc, intermediate_rate_weight=1.0)
            a_vals.append(float(st_a.code_length))
            b_vals.append(float(st_b.code_length))
            # Propagated leaf memberships really match q[:, label] on all three trees.
            pi_map = propagate_pi(r, c)
            for l in leaf_nodes(r):
                assert torch.allclose(pi_map[l], pi_by_label[int(l.label)], atol=1e-10)
        assert max(a_vals) - min(a_vals) < 1e-10  # A collapses intermediate topology at fixed pi_l.
        assert max(b_vals) - min(b_vals) > 1.0  # B with alpha=1 distinguishes coarse grouping geometry!


def test_global_guard_makes_b_sweep_code_lengths_non_increasing_and_consistent():
    torch.manual_seed(4)
    z = torch.randn(6, 60, dtype=torch.float64)
    root = _three_level_tree()
    cond0 = _rand_cond(root, 60, seed=44)
    alpha, lam_w = 1.0, 1.0
    res = refine_tree_local_mm_ba(
        z, root, cond0, eps=0.5, label_cost="soft", n_sweeps=3, n_iters_per_node=8,
        intermediate_rate_weight=alpha, info_cost_weight=lam_w, global_guard=True, seed=7,
    )
    assert len(res.sweep_code_lengths) == 4
    assert all(b <= a + 1e-9 for a, b in zip(res.sweep_code_lengths[:-1], res.sweep_code_lengths[1:]))
    for _, h in res.local_histories:
        assert all(b <= a + 1e-9 for a, b in zip(h[:-1], h[1:]))
    st_final = evaluate_tree(
        z, root, res.cond, eps=0.5, label_cost="soft",
        intermediate_rate_weight=alpha, info_cost_weight=lam_w,
    )
    assert abs(res.sweep_code_lengths[-1] - float(st_final.code_length)) < 1e-9
    # Input cond tensors were not mutated in place by refine_tree_local_mm_ba.
    cond_check = _rand_cond(root, 60, seed=44)
    for k in cond0:
        assert torch.equal(cond0[k], cond_check[k])


def _snapshot_tree(root: TreeNode) -> list[tuple[str, tuple[str, ...]]]:
    out = []
    stack = [root]
    while stack:
        n = stack.pop(0)
        out.append((n.name, tuple(ch.name for ch in n.children)))
        stack.extend(n.children)
    return out


def test_topology_moves_under_b_weights_accept_rule_and_exact_restore():
    torch.manual_seed(5)
    z = torch.randn(5, 60, dtype=torch.float64)
    for forced in ("accept", "reject"):
        root = build_label_tree([[0, 1], [2, 3]])
        cond = cond_from_labels(root, torch.arange(60) % 4, smoothing=0.1)
        tol = -1e6 if forced == "accept" else 1e6
        target = root.children[0]  # coarse internal node with two leaves
        snap_before = _snapshot_tree(root)
        c_before_ref = float(evaluate_tree(
            z, root, cond, eps=0.5, label_cost="soft", intermediate_rate_weight=1.5
        ).code_length)
        res = try_merge_to_leaf(
            z, root, cond, target, eps=0.5, label_cost="soft", accept_tol=tol,
            intermediate_rate_weight=1.5,
        )
        assert res.code_before == pytest.approx(c_before_ref, abs=1e-10)
        if res.accepted:
            assert res.code_after < res.code_before - tol + 1e-6 or forced == "accept"
            assert forced == "accept"
            assert target.is_leaf
        else:
            assert forced == "reject"
            assert res.code_after == res.code_before and res.gain_after == res.gain_before
            assert _snapshot_tree(root) == snap_before
            assert len(root.children[0].children) == 2
            assert len(cond) == len(internal_nodes(root))
        # On accepted path, verify fresh evaluate_tree matches res.code_after.
        if res.accepted:
            st_now = evaluate_tree(
                z, root, cond, eps=0.5, label_cost="soft", intermediate_rate_weight=1.5
            )
            assert abs(float(st_now.code_length) - res.code_after) < 1e-10


def test_split_and_top_down_bottom_up_accept_b_weights_args():
    torch.manual_seed(6)
    z = torch.randn(5, 80, dtype=torch.float64)
    # Use a 2-level tree whose leaves can still split deeper with top_down_split(max_depth=3).
    root3 = build_label_tree([[0, 1], [2, 3]])
    c3 = cond_from_labels(root3, torch.arange(80) % 4, smoothing=0.1)
    leaf0 = leaf_nodes(root3)[0]
    snap0 = _snapshot_tree(root3)
    mv = try_split_leaf(
        z, root3, c3, leaf0, eps=0.5, num_children=2, label_cost="none", mm_iters=3,
        accept_tol=1e6, intermediate_rate_weight=1.0,
    )
    assert mv.accepted is False
    assert _snapshot_tree(root3) == snap0
    # cond keys are exactly the current internal nodes of the tree after exact restore.
    assert len(c3) == len(internal_nodes(root3))

    mvs = top_down_split(
        z, root3, c3, eps=0.5, max_depth=3, num_children=2, label_cost="soft", mm_iters=2,
        intermediate_rate_weight=0.5, seed=3,
    )
    for m in mvs:
        if m.accepted:
            assert m.code_after < m.code_before
    mms = bottom_up_merge(
        z, root3, c3, eps=20.0, label_cost="soft",
        intermediate_rate_weight=0.5,
    )
    for m in mms:
        if m.accepted:
            assert m.code_after < m.code_before


def test_hierarchical_loss_from_logits_passes_b_weights_and_backprops():
    from train_model import hierarchical_loss_from_logits

    torch.manual_seed(7)
    root = build_label_tree([[0, 1], [2, 3]])
    inodes = internal_nodes(root)
    logits = {u: torch.randn(30, len(u.children), dtype=torch.float64, requires_grad=True) for u in inodes}
    z1 = torch.randn(8, 30, dtype=torch.float64, requires_grad=True)
    loss_a, _ = hierarchical_loss_from_logits(z1, logits, root, eps=0.5, label_cost="soft")
    z2 = z1.detach().clone().requires_grad_(True)
    logits_b = {u: t.detach().clone().requires_grad_(True) for u, t in logits.items()}
    loss_b, info_b = hierarchical_loss_from_logits(
        z2, logits_b, root, eps=0.5, label_cost="soft", intermediate_rate_weight=1.0
    )
    assert abs(float(loss_b.item()) - float(loss_a.item())) > 1e-3
    expected_b = evaluate_tree(
        z2, root, info_b["cond"], eps=0.5, label_cost="soft", intermediate_rate_weight=1.0
    )
    assert abs(float(loss_b.item()) - float((expected_b.code_length - expected_b.r_root).detach())) < 1e-10
    (loss_b * 1.0).backward()
    assert z2.grad is not None and torch.isfinite(z2.grad).all()


def test_run_experiment_arms_defaults_and_clean_hygiene_on_new_arms():
    args_def = rexp.build_parser().parse_args([])
    assert args_def.arms == "label_ce,mcr2_hard,flat_zentropy_ce,hier_zentropy_ce,hier_mcr2_ce"
    assert rexp.ALL_ARMS[:5] == tuple(args_def.arms.split(","))
    for a in ("flat_mcr2_ce", "hier_mcr2_multirate_ce", "hier_zentropy_multirate_ce"):
        assert a in rexp.ALL_ARMS

    sig = inspect.signature(rexp.train_one_arm)
    assert "y_train_clean" not in sig.parameters and "yftr" not in sig.parameters

    xtr = torch.randn(20, 12)
    yn = torch.tensor([i % 4 for i in range(20)], dtype=torch.long)
    yctr = torch.tensor([(i % 4) // 2 for i in range(20)], dtype=torch.long)
    groups = [[0, 1], [2, 3]]
    for arm in ("flat_mcr2_ce", "hier_mcr2_multirate_ce", "hier_zentropy_multirate_ce"):
        a1 = rexp.build_parser().parse_args(["--fd", "6", "--hidden", "8", "--steps", "3",
                                            "--intermediate-rate-weight", "1.5"])
        m1 = rexp.train_one_arm(arm, xtr, yn, yctr, groups, 4, 2, args=a1, seed=17)
        m2 = rexp.train_one_arm(arm, xtr, yn, yctr + 777, groups, 4, 2, args=a1, seed=17)
        assert not m1.training
        assert all(torch.equal(p1, p2) for p1, p2 in zip(m1.parameters(), m2.parameters()))
        assert all(torch.isfinite(p).all() for p in m1.parameters())


def test_run_from_args_multirate_tiny_population_std_correct(tmp_path):
    out_json = tmp_path / "mr_tiny.json"
    args = rexp.build_parser().parse_args([
        "--dataset", "synthetic", "--num-coarse", "2", "--fine-per-coarse", "2",
        "--samples-per-fine", "10", "--test-per-fine", "6",
        "--fd", "6", "--hidden", "8", "--steps", "4", "--seeds", "3",
        "--scenarios", "within_superclass:0.4",
        "--arms", "flat_mcr2_ce,hier_mcr2_multirate_ce,hier_zentropy_multirate_ce",
        "--intermediate-rate-weight", "1.5",
        "--out-json", str(out_json),
    ])
    out = rexp.run_from_args(args)
    assert "simulated" in out["data_source"]
    assert out["arms_run"] == ["flat_mcr2_ce", "hier_mcr2_multirate_ce", "hier_zentropy_multirate_ce"]
    blk = out["results_by_scenario"]["within_superclass@0.4"]["arms"]
    for arm, m in blk.items():
        vals = m["per_seed_kmeans_fine_acc"]
        assert len(vals) == 3
        mu = sum(vals) / 3
        sd = (sum((v - mu) ** 2 for v in vals) / 3) ** 0.5
        assert abs(m["std_across_seeds_kmeans_fine_acc"] - sd) < 1e-12
        assert all(0.0 <= v <= 1.0 for v in vals)


def test_hierarchy_ablation_tiny_monotone_and_mode_subset_invariance():
    base_cli = [
        "--experiment", "hierarchy-ablation",
        "--seeds", "2", "--noise-rate", "0.3",
        "--num-coarse", "2", "--fine-per-coarse", "2",
        "--coarse-rank", "3", "--fine-rank", "1", "--ambient-dim", "8",
        "--samples-per-fine", "16", "--mm-iters", "8", "--mm-sweeps", "2",
        "--mm-iters-per-node", "4", "--intermediate-rate-weight", "1.0",
    ]
    a1 = zexp.build_parser().parse_args(base_cli + ["--noise-modes", "symmetric,within_superclass"])
    out1 = zexp.run_hierarchy_ablation(a1)
    assert "simulated" in out1["data_source"]
    for mode, blk in out1["results_by_noise_mode"].items():
        assert len(blk["per_seed"]) == 2
        for arm in ("nested_guardA_none", "nested_guardB_none", "nested_guardA_soft", "nested_guardB_soft"):
            s = blk["summary"][arm]
            assert s["sweep_global_monotone_all"] is True
            assert s["local_monotone_all"] is True
        for srec in blk["per_seed"]:
            for arm in ("nested_guardA_none", "nested_guardB_none", "nested_guardA_soft", "nested_guardB_soft"):
                d = srec["arms"][arm]
                assert d["code_length_final"] <= d["code_length_initial"] + 1e-8

    # Subsetting noise modes does not change corruptions of shared modes (fixed canonical seed offsets).
    a2 = zexp.build_parser().parse_args(base_cli + ["--noise-modes", "within_superclass,symmetric,clean"])
    out2 = zexp.run_hierarchy_ablation(a2)
    for mode in ("symmetric", "within_superclass"):
        s1 = [r["realized_fine_flip_rate"] for r in out1["results_by_noise_mode"][mode]["per_seed"]]
        s2 = [r["realized_fine_flip_rate"] for r in out2["results_by_noise_mode"][mode]["per_seed"]]
        assert s1 == s2


def test_two_level_eq10c_eq10d_identities_and_default_switches_off():
    torch.manual_seed(123)
    z = torch.randn(9, 100, dtype=torch.float64)
    root = build_label_tree([[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]])
    cond = _rand_cond(root, 100, seed=77)
    st_a = evaluate_tree(z, root, cond, eps=0.5, label_cost="none")
    alpha = 0.6
    st_b = evaluate_tree(z, root, cond, eps=0.5, label_cost="none", intermediate_rate_weight=alpha)
    # 10c: inter_rate_sum = sum_c P_c R_c = leaf_rate_sum + sum_c P_c * DeltaR_c
    dr_mass_sum = torch.tensor(0.0, dtype=torch.float64)
    rc_mass_sum = torch.tensor(0.0, dtype=torch.float64)
    for c in root.children:
        dr_c = st_b.rate[c] - sum(st_b.p_child[c][j] * st_b.rate[ch] for j, ch in enumerate(c.children))
        dr_mass_sum = dr_mass_sum + st_b.prob[c] * dr_c
        rc_mass_sum = rc_mass_sum + st_b.prob[c] * st_b.rate[c]
    assert float(st_b.intermediate_rate_sum) == pytest.approx(float(rc_mass_sum), abs=1e-12)
    assert float(st_b.intermediate_rate_sum) == pytest.approx(
        float(st_b.leaf_rate_sum + dr_mass_sum), abs=1e-11
    )
    # 10d forms of code_length_B and gain_B:
    expected_cl_b = (1.0 + alpha) * st_b.leaf_rate_sum + alpha * dr_mass_sum
    assert float(st_b.code_length) == pytest.approx(float(expected_cl_b), abs=1e-11)
    assert float(st_b.gain) == pytest.approx(float(st_a.gain - alpha * st_b.intermediate_rate_sum), abs=1e-11)
    # subtree_code stays the mainline A recursion even for B:
    assert abs(float(st_b.subtree_code[root]) - float(st_a.subtree_code[root])) < 1e-12
