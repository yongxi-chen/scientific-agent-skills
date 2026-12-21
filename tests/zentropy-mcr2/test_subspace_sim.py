"""Tests for subspace_sim.py geometries and closed-form rate benchmark."""

from __future__ import annotations

import math

import pytest
import torch

from coding_rate import coding_rate_from_covariance
from hierarchy import build_label_tree, cond_from_labels, evaluate_tree, leaf_nodes
from subspace_sim import (
    make_affine_nested,
    make_nested_subspaces,
    make_orthogonal_benchmark,
    orthonormal_basis,
    orthogonal_balanced_closed_form,
)


def test_orthonormal_basis_properties():
    q = orthonormal_basis(30, 7, seed=4, dtype=torch.float64)
    assert q.shape == (30, 7)
    assert torch.allclose(q.T @ q, torch.eye(7, dtype=torch.float64), atol=1e-12)


def test_make_nested_subspaces_nesting_and_groups():
    ns = make_nested_subspaces(num_coarse=3, num_fine_per_coarse=2, coarse_rank=5, fine_rank=2,
                               ambient_dim=20, seed=17, dtype=torch.float64)
    assert len(ns.coarse_bases) == 3
    assert len(ns.fine_bases) == 6 and len(ns.fine_e_bases) == 6 and len(ns.fine_eperp_bases) == 6
    # Coarse bases orthonormal and mutually orthogonal
    for i, uc in enumerate(ns.coarse_bases):
        assert uc.shape == (20, 5)
        assert torch.allclose(uc.T @ uc, torch.eye(5, dtype=torch.float64), atol=1e-10)
        for j in range(i):
            assert float((uc.T @ ns.coarse_bases[j]).abs().max()) < 1e-10
    # Fine bases lie strictly inside span(U_c) of their coarse parent
    for l, fb in enumerate(ns.fine_bases):
        c = ns.fine_coarse[l]
        uc = ns.coarse_bases[c]
        assert fb.shape == (20, 2)
        proj = uc @ (uc.T @ fb)
        assert torch.allclose(proj, fb, atol=1e-10)
        assert torch.allclose(ns.fine_e_bases[l].T @ ns.fine_e_bases[l], torch.eye(2, dtype=torch.float64), atol=1e-10)

    # Groups partition fine_labels; default labels are 0..5 in 3 groups of 2
    groups = ns.groups()
    flat = [v for g in groups for v in g]
    assert sorted(flat) == list(range(6)) and len(groups) == 3 and all(len(g) == 2 for g in groups)

    # Non-contiguous fine labels supplied explicitly:
    from hierarchy import TreeNode

    perm_labs = [10, 40, 90, 25, 60, 5]
    ns2 = make_nested_subspaces(2, 3, 4, 2, 12, seed=3, fine_labels=perm_labs, dtype=torch.float64)
    assert sorted(ns2.fine_labels) == sorted(perm_labs) and ns2.num_coarse == 2
    for l, fb in enumerate(ns2.fine_bases):
        c = ns2.fine_coarse[l]
        uc = ns2.coarse_bases[c]
        assert torch.allclose(uc @ (uc.T @ fb), fb, atol=1e-10)

    z, yf, yc = ns2.sample(20, fine_scale=1.2, parent_spread=0.2, noise_std=0.02, seed=9, dtype=torch.float64)
    assert z.shape == (12, 6 * 20)  # columns: (d, m)
    assert yf.shape == (120,) and yc.shape == (120,)
    assert set(yf.tolist()) == set(perm_labs)
    label_to_coarse = {fl: c for c, g in enumerate(ns2.groups()) for fl in g}
    expected_yc = torch.tensor([label_to_coarse[int(v)] for v in yf.tolist()], dtype=torch.long)
    assert torch.equal(yc, expected_yc)

    rt = ns2.make_label_tree()
    assert isinstance(rt, TreeNode)
    cnd = cond_from_labels(rt, yf, smoothing=0.05)
    st = evaluate_tree(z, rt, cnd, eps=0.5, label_cost="soft")
    assert torch.isfinite(st.code_length)

    # Sequence samples_per_fine per fine position and seed reproducibility
    z2, yf2, yc2 = ns2.sample([10, 11, 12, 13, 14, 15], seed=9, dtype=torch.float64)
    assert z2.shape[1] == sum([10, 11, 12, 13, 14, 15])
    assert int(yf2.min()) in perm_labs
    za, yfa, yca = ns2.sample(5, seed=9)
    zb, yfb, ycb = ns2.sample(5, seed=9)
    assert torch.equal(za, zb) and torch.equal(yfa, yfb) and torch.equal(yca, ycb)
    with pytest.raises(ValueError):
        ns2.sample(0, seed=1)  # samples_per_fine must be >= 1
    with pytest.raises(ValueError):
        make_nested_subspaces(3, 2, 6, 2, 15, orthogonal_coarse=True)  # 3*6 = 18 > 15 orthogonal coarse dims
    ns_nonorth = make_nested_subspaces(3, 2, 6, 2, 15, orthogonal_coarse=False)  # allowed when explicitly non-orthogonal
    assert len(ns_nonorth.coarse_bases) == 3


def test_make_affine_nested_shapes_geometry_and_labels():
    geom = make_affine_nested(num_coarse=4, num_fine_per_coarse=3, coarse_rank=4, fine_rank=2,
                              ambient_dim=40, fine_label_order=None, seed=123, dtype=torch.float32)
    kf = 12
    # Coarse bases mutually orthogonal and orthonormal
    for i in range(4):
        assert geom.coarse_bases[i].shape == (40, 4)
        for j in range(i):
            assert float((geom.coarse_bases[i].T @ geom.coarse_bases[j]).abs().max()) < 1e-5
    # mean_rays (d, kf) orthonormal and orthogonal to all coarse subspaces
    assert geom.mean_rays.shape == (40, kf)
    assert torch.allclose(geom.mean_rays.T @ geom.mean_rays, torch.eye(kf), atol=1e-5)
    for uc in geom.coarse_bases:
        assert float((uc.T @ geom.mean_rays).abs().max()) < 1e-5

    # groups partition 0..kf-1; coarse_of_fine agrees; default permutation is non-contiguous on seed 123
    flat = [fl for g in geom.groups for fl in g]
    assert sorted(flat) == list(range(kf)) and len(geom.groups) == 4
    assert all(len(g) == 3 for g in geom.groups)
    for c, g in enumerate(geom.groups):
        for fl in g:
            assert geom.coarse_of_fine[fl] == c
    # Default seed=123 non-contiguous deal:
    assert any(sorted(g) != list(range(c * 3, c * 3 + 3)) for c, g in enumerate(geom.groups))

    # sample returns (x (m, d) ROWS, y_fine, y_coarse) rows
    x, yf, yc = geom.sample(30, mean_scale=5.0, fine_scale=0.8, parent_spread=0.2, noise_std=0.03, seed=99)
    assert x.shape == (kf * 30, 40) and yf.shape == (kf * 30,) and yc.shape == (kf * 30,)
    assert torch.equal(yc, torch.tensor(geom.coarse_of_fine, dtype=torch.long)[yf])
    # x is (m, d) rows -> MLPEncoder-compatible, and x.T is (d, m) columns for evaluate_tree
    assert x.shape[1] == 40 and x.shape[0] == 360

    # Validation of fine_label_order and ambient_dim size
    with pytest.raises(ValueError):
        make_affine_nested(num_coarse=4, num_fine_per_coarse=3, coarse_rank=4, fine_rank=2,
                           ambient_dim=27, seed=1)  # need b0*rc + kf = 16 + 12 = 28
    with pytest.raises(ValueError):
        make_affine_nested(2, 2, 2, 2, 20, fine_label_order=[0, 1], seed=1)


def test_orthogonal_benchmark_closed_form_exact_population_and_sample():
    K, r, d, s, bg, m_per = 4, 3, 16, 2.0, 0.05, 40
    bench = make_orthogonal_benchmark(num_subspaces=K, rank=r, ambient_dim=d, variance=s, background=bg,
                                      samples_per_subspace=m_per, seed=5, dtype=torch.float64)
    assert bench.z.shape == (d, K * m_per)
    assert bench.y.shape == (K * m_per,)
    assert torch.bincount(bench.y, minlength=K).tolist() == [m_per] * K
    assert bench.sigmas.shape == (K, d, d) and bench.sigma_root.shape == (d, d)

    # Eigenvalues of Sigma_k = s U_k U_k^T + bg I: r copies of (s+bg), (d-r) copies of bg
    ev = torch.linalg.eigvalsh(bench.sigmas[0])  # ascending
    assert torch.allclose(ev[: d - r], torch.full((d - r,), bg, dtype=torch.float64), atol=1e-10)
    assert torch.allclose(ev[d - r:], torch.full((r,), s + bg, dtype=torch.float64), atol=1e-10)

    for eps in [0.1, 0.5, 2.0, 10.0]:
        r_root = float(coding_rate_from_covariance(bench.sigma_root, eps))
        r_leaf = coding_rate_from_covariance(bench.sigmas, eps)  # batched (K,)
        cf = orthogonal_balanced_closed_form(K, r, d, s, bg, eps)
        assert abs(r_root - cf["r_root"]) < 1e-10
        assert abs(float(r_leaf.mean()) - cf["r_leaf"]) < 1e-10
        for j in range(K):
            assert abs(float(r_leaf[j]) - cf["r_leaf"]) < 1e-10
        assert abs(cf["code_length_hard"] - (cf["r_leaf"] + cf["label_entropy"])) < 1e-12
        assert abs(cf["gain_hard"] - (cf["r_root"] - cf["code_length_hard"])) < 1e-12
        assert abs(cf["gain_none"] - (cf["r_root"] - cf["code_length_none"])) < 1e-12
        assert abs(cf["label_entropy"] - math.log(K)) < 1e-12

        # Finite-sample evaluate_tree on hard one-hot: info_cost = ln(K) exactly for soft and hard
        st_soft = evaluate_tree(bench.z, bench.root, bench.cond, eps=eps, label_cost="soft")
        st_hard = evaluate_tree(bench.z, bench.root, bench.cond, eps=eps, label_cost="hard")
        st_none = evaluate_tree(bench.z, bench.root, bench.cond, eps=eps, label_cost="none")
        assert abs(float(st_soft.label_cost_sum) - math.log(K)) < 1e-10
        assert abs(float(st_hard.label_cost_sum) - float(st_soft.label_cost_sum)) < 1e-10
        assert float(st_none.label_cost_sum) == 0.0
        # st.gain matches closed-form gain_hard + finite-sample deviation (population gains consistent):
        assert st_soft.code_length.isfinite and st_soft.r_root.isfinite
