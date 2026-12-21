"""Tests for label_noise.py and diagnostics.py (offline, deterministic)."""

from __future__ import annotations

import itertools
import math
import random

import pytest
import torch

from diagnostics import (
    active_leaves_per_depth,
    adjusted_rand_index,
    clustering_accuracy,
    contingency_matrix,
    hungarian_assignment,
    kmeans_labels,
    normalized_mutual_information,
    one_hot_cond,
    partition_metrics,
    purity,
    tree_class_probabilities,
)
from hierarchy import build_label_tree, cond_from_labels, leaf_nodes, propagate_pi
from label_noise import (
    NOISE_MODES,
    build_transition_matrix,
    coarse_labels_from_mapping,
    corrupt_labels,
)


def test_symmetric_pairflip_noise_rates_and_immutability():
    y = torch.arange(10).repeat(500).contiguous()  # 5000 samples, K=10
    orig = y.clone()
    for mode in ("symmetric", "pairflip"):
        t = build_transition_matrix(mode, 10, rate=0.3)
        assert torch.allclose(t.sum(-1), torch.ones(10, dtype=torch.float64), atol=1e-12)
        y1 = corrupt_labels(y, mode=mode, rate=0.3, num_classes=10, seed=123)
        y2 = corrupt_labels(y, mode=mode, rate=0.3, num_classes=10, seed=123)
        y3 = corrupt_labels(y, mode=mode, rate=0.3, num_classes=10, seed=124)
        assert torch.equal(y, orig)  # never mutates input
        assert torch.equal(y1, y2) and not torch.equal(y1, y3)
        assert int((y1 != y).sum()) > 0
        flip = float((y1 != y).float().mean())
        assert abs(flip - 0.3) < 0.03
        if mode == "pairflip":
            changed = y1 != y
            assert torch.equal(y1[changed], (y[changed] + 1) % 10)
        # rate=0 leaves everything identical
        y0 = corrupt_labels(y, mode=mode, rate=0.0, num_classes=10, seed=1)
        assert torch.equal(y0, y)


def test_mcr2_uniform_redraw_exact_subset_size_and_expected_flip():
    k = 10
    y = torch.arange(k).repeat(2000).contiguous()  # m = 20000
    orig = y.clone()
    changed_counts = []
    for s in range(20):
        yn = corrupt_labels(y, mode="mcr2_uniform", rate=0.4, num_classes=k, seed=100 + s)
        # Exact int(m * rate) indices are selected; only those can change value!
        n_changed = int((yn != y).sum().item())
        assert n_changed <= int(len(y) * 0.4)
        changed_counts.append(float(n_changed) / len(y))
    # Mean realized flip over 20 draws close to rate*(k-1)/k = 0.36 (tolerance generous & deterministic).
    mean_flip = sum(changed_counts) / len(changed_counts)
    assert abs(mean_flip - 0.4 * 0.9) < 0.02
    assert torch.equal(y, orig)
    # Marginal transition matrix reflects expectation (T[a,a] = 1-r+r/k):
    tm = build_transition_matrix("mcr2_uniform", k, rate=0.4)
    assert abs(float(tm[0, 0]) - (0.6 + 0.04)) < 1e-12


def test_within_and_cross_superclass_noise_coarse_invariants():
    # CIFAR-100-like coarse_of_fine: 20 coarse groups of 5 fine labels (non-contiguous fine IDs!)
    coarse_of_fine = [4, 1, 14, 8, 0, 6, 7, 7, 18, 3] * 10
    # Better: make non-contiguous fine label values mapped through a list indexed by fine label:
    ctab = [0, 0, 0, 1, 1, 1, 2, 2, 2]  # 9 fine classes 0..8 in 3 coarse groups of 3
    y = torch.arange(9).repeat(2000).contiguous()
    yc_true = coarse_labels_from_mapping(y, ctab)

    yn_in = corrupt_labels(y, mode="within_superclass", rate=0.8, num_classes=9, coarse_of_fine=ctab, seed=9)
    assert torch.equal(coarse_labels_from_mapping(yn_in, ctab), yc_true)  # coarse 100% clean!
    assert int((yn_in != y).sum()) > 0
    # Every changed label stays in same coarse group by definition above
    assert float((yn_in != y).float().mean()) == pytest.approx(0.8, abs=0.03)

    yn_out = corrupt_labels(y, mode="cross_superclass", rate=0.5, num_classes=9, coarse_of_fine=ctab, seed=10)
    ch = yn_out != y
    assert torch.equal(coarse_labels_from_mapping(yn_out, ctab)[ch] != yc_true[ch], torch.ones(int(ch.sum()), dtype=torch.bool))
    # At rate=1.0 cross_superclass flips every coarse label deterministically
    yn_full = corrupt_labels(y, mode="cross_superclass", rate=1.0, num_classes=9, coarse_of_fine=ctab, seed=10)
    assert torch.equal(coarse_labels_from_mapping(yn_full, ctab) != yc_true, torch.ones_like(y, dtype=torch.bool))


def test_allowed_mask_custom_and_coarse_mapping_errors():
    k = 5
    y = torch.arange(k).repeat(200)
    mask = torch.zeros(k, k, dtype=torch.bool)
    mask[torch.arange(k), (torch.arange(k) + 1) % k] = True  # only next label allowed
    yn = corrupt_labels(y, mode="allowed_mask", rate=1.0, allowed_mask=mask, seed=3)
    assert torch.equal(yn, (y + 1) % k)

    # Custom matrix
    perm_t = torch.zeros(k, k, dtype=torch.float64)
    for a in range(k):
        perm_t[a, (a + 2) % k] = 1.0
    yc = corrupt_labels(y, mode="custom", trans_matrix=perm_t, seed=4)
    assert torch.equal(yc, (y + 2) % k)
    # Deterministic mapping with dict
    ymap = torch.tensor([10, 20, 30, 10, 20, 30])
    assert coarse_labels_from_mapping(ymap, {10: 2, 20: 1, 30: 2}).tolist() == [2, 1, 2, 2, 1, 2]

    # Error conditions
    with pytest.raises(ValueError):
        build_transition_matrix("symmetric", 10, rate=1.5)
    with pytest.raises(ValueError):
        corrupt_labels(torch.tensor([-1, 0]), mode="symmetric", rate=0.2)
    with pytest.raises(ValueError):
        corrupt_labels(y, mode="within_superclass", rate=0.5, coarse_of_fine=None)
    with pytest.raises(ValueError):
        # coarse group of size 1 -> no valid alternative to flip to
        build_transition_matrix("within_superclass", 2, rate=0.5, coarse_of_fine=[0, 1])
    with pytest.raises(ValueError):
        build_transition_matrix("custom", 3, trans_matrix=None)
    with pytest.raises(ValueError):
        corrupt_labels(y, mode="not_a_mode", rate=0.2)
    assert "symmetric" in NOISE_MODES
    assert "clean" not in NOISE_MODES


def test_hungarian_clustering_accuracy_against_brute_force_k_le_5():
    rng = random.Random(2026)
    for k in range(1, 6):
        for trial in range(12):
            yt = [rng.randrange(k) for _ in range(35)]
            yp = [rng.randrange(k) for _ in range(35)]
            got = clustering_accuracy(yt, yp, k_true=k, k_pred=k)
            # Brute force over all permutations of k predicted labels matched to true labels 0..k-1
            best = 0.0
            for perm in itertools.permutations(range(k)):
                correct = sum(1 for a, b in zip(yt, yp) if perm[a] == b)
                best = max(best, correct / float(len(yt)))
            assert abs(got - best) < 1e-12, f"k={k}, got={got}, brute={best}"

    # Known permuted partition: ACC = 1.0, purity = 1.0, NMI = 1.0, ARI = 1.0
    yt = [0, 0, 1, 1, 2, 2]
    yp = [7, 7, 4, 4, 9, 9]  # labels 7 and 9 non-contiguous -> shift by min for contingency helpers or remap
    # Remap to contiguous for clustering helpers with default k:
    yp_c = [2, 2, 0, 0, 1, 1]
    pm = partition_metrics(yt, yp_c)
    assert pm["acc"] == 1.0 and pm["purity"] == 1.0 and abs(pm["nmi"] - 1.0) < 1e-12 and abs(pm["ari"] - 1.0) < 1e-12

    cm = contingency_matrix(yt, yp_c)
    assert cm == [[0, 0, 2], [2, 0, 0], [0, 2, 0]]  # C[a][b] counts y_true == a, y_pred == b
    # Minimum-cost assignment: row0->col0 (-2), row1->col1 (-3), row2->col2 (0) -> total -5 (unique min)
    ha = hungarian_assignment([[-2.0, 0.0, 0.0], [0.0, -3.0, -1.0], [0.0, -1.0, 0.0]])
    assert ha == [0, 1, 2]


def test_metrics_basic_identities():
    assert clustering_accuracy([0, 0, 1, 1], [0, 0, 0, 0]) == 0.5
    # One cluster for two balanced classes matches half the points (size 2 of 4)
    assert purity([0, 0, 1, 1], [0, 0, 0, 0]) == 0.5
    assert normalized_mutual_information([0, 0, 1, 1], [1, 1, 0, 0]) == pytest.approx(1.0, abs=1e-12)
    for meth in ("arithmetic", "geometric", "min", "max"):
        assert 0.0 <= normalized_mutual_information([0, 1, 0, 1], [0, 0, 1, 1], average_method=meth) <= 1.0
    with pytest.raises(ValueError):
        normalized_mutual_information([0, 1], [1, 0], average_method="bad")
    assert adjusted_rand_index([0, 1, 2], [2, 0, 1]) == pytest.approx(1.0, abs=1e-12)

    oh = one_hot_cond(torch.tensor([0, 2, 1]), k=3)
    assert oh.shape == (3, 3) and torch.allclose(oh[1], torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64))


def test_kmeans_labels_separates_blobs_and_ignores_global_rng():
    g = torch.Generator().manual_seed(11)
    centers = torch.tensor([[0.0, 0.0], [60.0, 0.0], [0.0, 60.0], [60.0, 60.0]], dtype=torch.float32)
    pts = torch.cat([c.unsqueeze(0) + 0.5 * torch.randn(30, 2, generator=g) for c in centers], dim=0)
    yt = torch.arange(4).repeat_interleave(30).tolist()
    torch.manual_seed(1)
    p1 = kmeans_labels(pts, 4, seed=99)
    torch.manual_seed(2)
    p2 = kmeans_labels(pts, 4, seed=99)
    assert torch.equal(p1, p2)
    assert p1.shape == (120,) and int(p1.min()) >= 0 and int(p1.max()) < 4
    assert clustering_accuracy(yt, p1.tolist()) == 1.0
    assert abs(normalized_mutual_information(yt, p1.tolist()) - 1.0) < 1e-12


def test_tree_class_probabilities_and_active_leaves():
    root = build_label_tree([[0, 2], [1, 3]])
    cond = cond_from_labels(root, torch.tensor([0, 2, 1, 3, 0, 1]), smoothing=0.1)
    cp = tree_class_probabilities(root, cond, num_classes=4)
    assert cp.shape == (6, 4) and torch.allclose(cp.sum(-1), torch.ones(6, dtype=torch.float64), atol=1e-12)
    pi = propagate_pi(root, cond)
    cnt = active_leaves_per_depth(root, pi, t_threshold=1e-6)
    assert isinstance(cnt, dict) and sum(cnt.values()) == 4  # 4 non-empty leaves at depth 2
