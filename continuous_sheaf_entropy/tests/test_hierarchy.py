"""Tests for the data-driven hierarchy (Plan A): the label-cost threshold gamma must bind,
and the net-gain identity must hold on trees built by the adaptive rule."""

import numpy as np

from continuous_sheaf_entropy.coding_rate import coding_rate
from continuous_sheaf_entropy.sheaf import build_topdown, net_gain, node_terms, recursive_code


def _four_blocks(seed=0, m_per=250, d=16, block=4):
    """Four mutually orthogonal 4-dimensional blocks, m_per unit-norm samples each."""
    rng = np.random.default_rng(seed)
    cols = []
    for g in range(4):
        for _ in range(m_per):
            z = np.zeros(d)
            z[g * block:(g + 1) * block] = rng.normal(size=block)
            cols.append(z)
    Z = np.stack(cols, axis=1)
    return Z / np.linalg.norm(Z, axis=0, keepdims=True)


def _leaves(v):
    return [v] if not v.children else [l for c in v.children for l in _leaves(c)]


def test_gamma_binds_the_adaptive_leaf_count():
    Z = _four_blocks()
    n = {}
    for g in [0.0, 0.5, 2.0, 8.0]:
        tree = build_topdown(Z, lambda l: 0.7, lambda l: (2, 3, 4, 5, 6) if l else (2,), gamma=g,
                             rng=1, n_null=5, max_depth=2, min_mass=5.0)
        n[g] = len(_leaves(tree))
    counts = [n[g] for g in [0.0, 0.5, 2.0, 8.0]]
    assert all(a >= b for a, b in zip(counts, counts[1:])), counts  # more label cost, fewer splits
    assert counts[0] > counts[-1], counts  # gamma changes the tree


def test_single_candidate_reduces_to_threshold_rule():
    # with one candidate the adaptive rule is the old rule: split iff dR - null > gamma * Lambda
    Z = _four_blocks(seed=3)
    tree = build_topdown(Z, lambda l: 0.7, lambda l: 2, gamma=0.1, rng=2, n_null=5, max_depth=1)
    assert len(tree.children) == 2


def test_identity_holds_on_adaptive_tree():
    Z = _four_blocks(seed=5)
    eps = 0.7
    tree = build_topdown(Z, lambda l: eps, lambda l: (2, 3, 4) if l else (2,), gamma=0.5,
                         rng=4, n_null=5, max_depth=2, min_mass=5.0)
    G = net_gain(node_terms(Z, tree, lambda l: eps))
    R_root = coding_rate(Z, tree.w, eps)
    Z_root = recursive_code(Z, tree, eps)
    assert abs(G - (R_root - Z_root)) < 1e-8


def test_pruning_partitions_and_is_monotone_in_gamma():
    from continuous_sheaf_entropy.sheaf import prune_bottom_up, soft_split

    Z = _four_blocks(seed=7)
    eps = 0.7
    Q, _ = soft_split(Z, np.ones(Z.shape[1]), 8, eps, rng=3, n_init=1)
    start = list(Q)
    counts = []
    for g in [0.0, 0.5, 2.0, 50.0]:
        pruned = prune_bottom_up(Z, start, eps, gamma=g, n_null=3, rng=0)
        total = np.sum(pruned, axis=0)
        assert np.allclose(total, np.sum(start, axis=0)), "pruning must keep every sample exactly once"
        counts.append(len(pruned))
    assert all(a >= b for a, b in zip(counts, counts[1:])), counts
    assert counts[-1] == 1, counts  # a huge label cost merges everything
