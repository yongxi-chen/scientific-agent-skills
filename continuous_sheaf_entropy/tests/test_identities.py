"""Checks of the paper's identities and of the numerical kernels."""

import numpy as np
import pytest

from continuous_sheaf_entropy import data
from continuous_sheaf_entropy.coding_rate import (
    coding_rate,
    effective_dimension,
    ideal_orthogonal_gain,
    marginal_energies,
)
from continuous_sheaf_entropy.diagnostics import flat_report
from continuous_sheaf_entropy.sheaf import (
    Node,
    _ba_step,
    build_topdown,
    memberships,
    net_gain,
    node_terms,
    prune_bottom_up,
    recursive_code,
    soft_split,
    split_terms,
)


def _random_soft_tree(rng, d=6, m=40):
    """A random two-level soft hierarchy whose children exactly partition the parent."""
    Z = rng.standard_normal((d, m))
    Z /= np.linalg.norm(Z, axis=0)
    root = Node(w=np.ones(m), depth=0)
    Q = rng.dirichlet(np.ones(3), size=m).T
    root.children = [Node(w=Q[c], depth=1) for c in range(3)]
    for c in root.children:
        q = rng.dirichlet(np.ones(2), size=m).T
        c.children = [Node(w=c.w * q[k], depth=2) for k in range(2)]
    return Z, root


@pytest.mark.parametrize("d,m", [(4, 30), (30, 6)])
def test_gram_form_matches_direct_determinant(d, m):
    rng = np.random.default_rng(0)
    Z = rng.standard_normal((d, m))
    w = rng.uniform(0.1, 1.0, m)
    eps = 0.7
    Sigma = (Z * (w / w.sum())) @ Z.T
    direct = 0.5 * np.linalg.slogdet(np.eye(d) + d / eps**2 * Sigma)[1]
    assert coding_rate(Z, w, eps) == pytest.approx(direct, rel=1e-10)


def test_marginal_energy_is_gradient_of_t_times_rate():
    """e_c(i) = d(t R)/dw_i, checked by central finite differences."""
    rng = np.random.default_rng(1)
    d, m, eps = 5, 20, 0.8
    Z = rng.standard_normal((d, m))
    W = rng.uniform(0.2, 1.0, (1, m))
    E = marginal_energies(Z, W, eps)[0]
    h = 1e-6

    def tR(w):
        return w.sum() * coding_rate(Z, w, eps)

    for i in [0, 7, 19]:
        wp, wm = W[0].copy(), W[0].copy()
        wp[i] += h
        wm[i] -= h
        fd = (tR(wp) - tR(wm)) / (2 * h)
        assert E[i] == pytest.approx(fd, rel=1e-5, abs=1e-7)


def test_ideal_orthogonal_gain_is_attained_exactly():
    rng = np.random.default_rng(2)
    d, K = 100, 4
    bases = data.flat_bases(d, K, rng)
    Z, labels = data.orthogonal_frame(bases, n_rep=2)
    Q = data.one_hot(labels, K)
    for eps in [0.3, 0.5, 1.0]:
        s = split_terms(Z, np.ones(Z.shape[1]), Q, eps)
        assert s["dR"] == pytest.approx(ideal_orthogonal_gain(d, K, eps), rel=1e-9)
        assert s["Lam"] == pytest.approx(np.log(K), rel=1e-12)


def test_paper_numerical_example():
    # d = 100, K = 4, eps = 0.5: Delta R* ≈ 45.06 nat, Lambda* = ln 4 ≈ 1.39 nat.
    assert ideal_orthogonal_gain(100, 4, 0.5) == pytest.approx(45.06, abs=0.01)


def test_chain_rule_and_net_gain_identity():
    """R_root = sum_int P Delta R + sum_leaf P R, and G = R_root - Z_root (single scale)."""
    rng = np.random.default_rng(3)
    Z, root = _random_soft_tree(rng)
    eps = 0.9
    rows = node_terms(Z, root, lambda depth: eps)
    R_root = coding_rate(Z, root.w, eps)
    chain = sum(r["P"] * r["dR"] for r in rows if r["kind"] == "internal") + sum(
        r["P"] * r["R"] for r in rows if r["kind"] == "leaf"
    )
    assert R_root == pytest.approx(chain, rel=1e-10)
    Z_root = recursive_code(Z, root, eps)
    assert net_gain(rows) == pytest.approx(R_root - Z_root, rel=1e-10)


def test_jensen_gap_nonnegative_for_soft_splits():
    rng = np.random.default_rng(4)
    Z, root = _random_soft_tree(rng)
    for _ in range(20):
        Q = rng.dirichlet(np.ones(4), size=Z.shape[1]).T
        assert split_terms(Z, np.ones(Z.shape[1]), Q, 0.6)["dR"] >= -1e-10


def test_lambda_equals_mean_kl_to_marginal():
    """Lambda = H(p) - E_x H(pi(i)) = E_x KL(pi(i) || p) (mutual information)."""
    rng = np.random.default_rng(5)
    m = 30
    Z = rng.standard_normal((4, m))
    Q = rng.dirichlet(np.ones(3), size=m).T
    w = rng.uniform(0.5, 1.5, m)
    s = split_terms(Z, w, Q, 0.5)
    x = w / w.sum()
    kl = np.sum(Q * (np.log(Q) - np.log(s["p"])[:, None]), axis=0)
    assert s["Lam"] == pytest.approx(float(x @ kl), rel=1e-10)
    assert s["Lam"] >= -1e-12


def test_effective_dimension_is_log_derivative_of_rate():
    rng = np.random.default_rng(6)
    d, m = 6, 50
    Z = rng.standard_normal((d, m))
    w = np.ones(m)
    eps, h = 0.6, 1e-6
    # Moving ln(1/eps) by +h means eps -> eps * exp(-h).
    R_plus = coding_rate(Z, w, eps * np.exp(-h))
    R_minus = coding_rate(Z, w, eps * np.exp(h))
    fd = (R_plus - R_minus) / (2 * h)
    assert effective_dimension(Z, w, eps) == pytest.approx(fd, rel=1e-5)


def test_ba_step_decreases_objective():
    """MM + Blahut-Arimoto: J(Q) is non-increasing along the iterates (§2.3)."""
    rng = np.random.default_rng(7)
    d, m, K, eps, gamma = 8, 120, 3, 0.5, 0.3
    Z = rng.standard_normal((d, m))
    Z /= np.linalg.norm(Z, axis=0)
    w = np.ones(m)
    Q = rng.dirichlet(np.ones(K), size=m).T
    from continuous_sheaf_entropy.sheaf import split_objective

    prev = split_objective(Z, w, Q, eps, gamma)
    for _ in range(30):
        Q = _ba_step(Z, w, Q, eps, gamma)
        cur = split_objective(Z, w, Q, eps, gamma)
        assert cur <= prev + 1e-9
        prev = cur


def test_multiscale_schedule_breaks_telescoping():
    """With one eps the layered sum equals R - Z; a resolution schedule does not telescope."""
    rng = np.random.default_rng(8)
    Z, root = _random_soft_tree(rng)
    G_same = net_gain(node_terms(Z, root, lambda l: 0.8))
    Z_root = recursive_code(Z, root, 0.8)
    assert G_same == pytest.approx(coding_rate(Z, root.w, 0.8) - Z_root, rel=1e-10)
    G_sched = net_gain(node_terms(Z, root, lambda l: [1.5, 0.4, 0.2][l]))
    assert abs(G_sched - G_same) > 1e-3


def test_bottom_up_merges_arbitrary_split_of_one_subspace():
    rng = np.random.default_rng(9)
    d, K, eps = 16, 2, 0.5
    bases = data.flat_bases(d, K, rng)
    Z, labels = data.subspace_mixture(bases, n_per=120, noise=0.0, rng=rng)
    # Over-split each true class into two random halves: 4 clusters.
    weights = []
    for k in range(K):
        idx = np.flatnonzero(labels == k)
        half = rng.permutation(idx)
        for part in np.array_split(half, 2):
            w = np.zeros(Z.shape[1])
            w[part] = 1.0
            weights.append(w)
    merged = prune_bottom_up(Z, weights, eps, gamma=1.0)
    assert len(merged) == K


def test_topdown_recovers_flat_structure():
    rng = np.random.default_rng(10)
    d, K = 24, 3
    bases = data.flat_bases(d, K, rng)
    Z, labels = data.subspace_mixture(bases, n_per=80, noise=0.02, rng=rng)
    root = build_topdown(Z, lambda l: 0.5, lambda l: K, gamma=1.0, rng=rng, max_depth=1)
    assert len(root.children) == K
    Q = memberships(root)
    pred = Q.argmax(axis=0)
    # Cluster labels are arbitrary; check the induced partition is pure.
    for c in range(K):
        assert np.unique(labels[pred == c]).size == 1


def test_flat_report_consistency():
    rng = np.random.default_rng(11)
    bases = data.flat_bases(16, 2, rng)
    Z, labels = data.subspace_mixture(bases, n_per=60, noise=0.02, rng=rng)
    Q = data.one_hot(labels, 2)
    rep = flat_report(Z, Q, 0.5)
    assert rep["G"] == pytest.approx(rep["dR"] - rep["Lambda"])
    assert rep["rho"] < 1.0
    assert rep["max_principal_cos"] < 0.2
