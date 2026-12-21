"""CIFAR-10 experiments with hyper-parameter tuning on a held-out validation split.

    python -m continuous_sheaf_entropy.cifar_experiments <stage>

Stages (each writes results/cifar/<stage>.json):
    supervised   class-subspace classifier, tune (d, eps) on validation, test once
    cluster      unsupervised soft BA vs k-means, tune (eps, gamma) on validation
    select       choose K by the null-corrected net gain G_null, without labels
    noise        net gain G under label corruption on real features

Protocol. Training images are split 45k train / 5k validation (stratified, fixed seed).
PCA is fitted on the 45k training split only. Hyper-parameters are chosen on the
validation split; the 10k test split is used once, after selection.
"""

from __future__ import annotations

import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler

from . import data
from .cifar import load_cifar10
from .diagnostics import flat_report
from .sheaf import null_gain, soft_split, split_terms

OUT = Path(__file__).resolve().parent / "results" / "cifar"
SEED = 0


# --------------------------------------------------------------------------- #
# Features
# --------------------------------------------------------------------------- #
def make_splits(y: np.ndarray, n_val_per_class: int = 500, seed: int = SEED):
    """Stratified train/validation indices from the 50k training set."""
    rng = np.random.default_rng(seed)
    val = np.concatenate(
        [rng.choice(np.flatnonzero(y == k), n_val_per_class, replace=False) for k in np.unique(y)]
    )
    tr = np.setdiff1d(np.arange(y.size), val)
    return tr, val


def pixel_pca(Xtr: np.ndarray, d_max: int, n_fit: int = 10000, seed: int = SEED):
    """Mean-centre and PCA-project flattened pixels. Returns a function X -> (d_max, n)."""
    rng = np.random.default_rng(seed)
    flat = Xtr.reshape(len(Xtr), -1).astype(np.float32) / 255.0
    mu = flat.mean(axis=0)
    sub = flat[rng.choice(len(flat), min(n_fit, len(flat)), replace=False)] - mu
    _, _, Vt = np.linalg.svd(sub, full_matrices=False)
    V = Vt[:d_max].T.astype(np.float32)

    def project(X: np.ndarray) -> np.ndarray:
        F = (X.reshape(len(X), -1).astype(np.float32) / 255.0 - mu) @ V
        return F

    return project


def to_unit_columns(F: np.ndarray, d: int) -> np.ndarray:
    """Keep the first d components and normalise each sample to unit norm, shape (d, n)."""
    Z = F[:, :d].T.astype(np.float64)
    return Z / np.linalg.norm(Z, axis=0, keepdims=True)


def best_accuracy(pred, truth, K):
    """Clustering accuracy by Hungarian matching. With K clusters and 10 true classes the
    contingency table is padded to square; unmatched clusters or classes count as errors."""
    n = max(K, int(truth.max()) + 1)
    C = np.zeros((n, n), dtype=np.int64)
    np.add.at(C, (pred, truth), 1)
    r, c = linear_sum_assignment(-C)
    return float(C[r, c].sum() / truth.size)


# --------------------------------------------------------------------------- #
# Supervised: class-subspace classifier
# --------------------------------------------------------------------------- #
def fit_class_subspaces(Z: np.ndarray, y: np.ndarray, eps: float, K: int):
    """Class bases U_k from the second moment Sigma_k. A direction is kept iff its
    variance exceeds the resolution, lambda > eps^2 / d, i.e. its per-direction coding
    rate 0.5 log(1 + a lambda) exceeds 0.5 log 2 (a = d / eps^2). The rank is
    therefore set by the coding-precision parameter eps, not by a fixed energy."""
    d = Z.shape[0]
    bases = []
    for k in range(K):
        Zk = Z[:, y == k]
        S = Zk @ Zk.T / Zk.shape[1]
        lam, U = np.linalg.eigh(S)
        keep = lam > eps**2 / d
        if not keep.any():
            keep[-1] = True
        bases.append(U[:, keep])
    return bases


def subspace_predict(Z: np.ndarray, bases) -> np.ndarray:
    """Assign each sample to the subspace with the smallest squared residual."""
    res = np.stack([np.sum((Z - U @ (U.T @ Z)) ** 2, axis=0) for U in bases])
    return res.argmin(axis=0)


def stage_supervised(out: dict) -> None:
    Xtr, ytr, Xte, yte = load_cifar10()
    tr, va = make_splits(ytr)
    d_grid = [32, 64, 128, 256, 512, 1024]
    eps_grid = [0.3, 0.5, 0.7, 0.9, 1.1]
    project = pixel_pca(Xtr[tr], max(d_grid))
    Ftr_all, Fva = project(Xtr[tr]), project(Xtr[va])
    ytr_s, yva_s = ytr[tr], ytr[va]

    rows = []
    for d, eps in itertools.product(d_grid, eps_grid):
        bases = fit_class_subspaces(to_unit_columns(Ftr_all, d), ytr_s, eps, 10)
        acc = float(np.mean(subspace_predict(to_unit_columns(Fva, d), bases) == yva_s))
        rank = float(np.mean([U.shape[1] for U in bases]))
        rows.append(dict(d=d, eps=eps, val_acc=acc, mean_rank=rank))
        print(f"  d={d:4d} eps={eps:.1f}  val acc={acc:.4f}  mean rank={rank:5.1f}")
    best = max(rows, key=lambda r: r["val_acc"])
    print(f"  selected on validation: d={best['d']}, eps={best['eps']}, val acc={best['val_acc']:.4f}")

    # Test once with the selected configuration, trained on the full 45k training split.
    d, eps = best["d"], best["eps"]
    Fte = project(Xte)
    bases = fit_class_subspaces(to_unit_columns(Ftr_all, d), ytr_s, eps, 10)
    test_acc = float(np.mean(subspace_predict(to_unit_columns(Fte, d), bases) == yte))

    # Baselines on the same features (logistic regression on standardised features, C = 1).
    Ftr_d = to_unit_columns(Ftr_all, d).T
    Fte_d = to_unit_columns(Fte, d).T
    centroids = np.stack([Ftr_d[ytr_s == k].mean(axis=0) for k in range(10)])
    nc_acc = float(np.mean(np.argmax(Fte_d @ centroids.T, axis=1) == yte))
    scaler = StandardScaler().fit(Ftr_d)
    lr = LogisticRegression(max_iter=1000, C=1.0).fit(scaler.transform(Ftr_d), ytr_s)
    lr_acc = float(np.mean(lr.predict(scaler.transform(Fte_d)) == yte))
    print(f"  TEST  subspace classifier = {test_acc:.4f}   nearest centroid = {nc_acc:.4f}   logistic = {lr_acc:.4f}")
    out.update(grid=rows, selected=best, test_subspace=test_acc, test_nearest_centroid=nc_acc, test_logistic=lr_acc)


# --------------------------------------------------------------------------- #
# Unsupervised: soft BA vs k-means
# --------------------------------------------------------------------------- #
def cluster_subset(Xtr, ytr, tr, d: int, m: int, seed: int = SEED):
    """A class-balanced random subset of the training split, with its features."""
    rng = np.random.default_rng(seed)
    per = m // 10
    idx = np.concatenate([rng.choice(tr[ytr[tr] == k], per, replace=False) for k in range(10)])
    project = pixel_pca(Xtr[tr], d)
    return to_unit_columns(project(Xtr[idx]), d), ytr[idx]


def stage_cluster(out: dict) -> None:
    """Tune (d, eps, gamma_end) for soft BA on validation; compare with k-means."""
    Xtr, ytr, Xte, yte = load_cifar10()
    tr, va = make_splits(ytr)
    d_max = 128
    Zv_full, yv = cluster_subset(Xtr, ytr, va, d_max, m=2000)
    km = KMeans(10, n_init=5, random_state=SEED).fit(Zv_full.T)
    km_acc = best_accuracy(km.labels_, yv, 10)
    km_nmi = float(normalized_mutual_info_score(yv, km.labels_))
    print(f"  k-means (validation, d=128)  ACC={km_acc:.4f}  NMI={km_nmi:.4f}")

    grid = []
    for d, eps, gamma_end in itertools.product([32, 64, 128], [0.5, 0.9, 1.3, 1.8], [1.0, 0.3, 0.1]):
        Zv = Zv_full[:d] / np.linalg.norm(Zv_full[:d], axis=0, keepdims=True)
        w = np.ones(Zv.shape[1])
        gammas = np.geomspace(1.0, gamma_end, 6)
        Q, J = soft_split(Zv, w, 10, eps, gammas=gammas, n_iter=60, n_init=3, rng=SEED)
        pred = Q.argmax(axis=0)
        acc, nmi = best_accuracy(pred, yv, 10), float(normalized_mutual_info_score(yv, pred))
        grid.append(dict(d=d, eps=eps, gamma_end=gamma_end, val_acc=acc, val_nmi=nmi, J=J))
        print(f"  BA d={d:3d} eps={eps:.1f} gamma_end={gamma_end:.1f}  ACC={acc:.4f}  NMI={nmi:.4f}")
    best = max(grid, key=lambda r: r["val_acc"])
    print(f"  selected on validation (uses labels): {best}")

    # Test the selected configuration on a fresh 3000-image test subset.
    d = best["d"]
    rng = np.random.default_rng(SEED + 1)
    tidx = rng.choice(len(yte), 3000, replace=False)
    project = pixel_pca(Xtr[tr], d_max)
    Zt = to_unit_columns(project(Xte[tidx]), d)
    gammas = np.geomspace(1.0, best["gamma_end"], 6)
    Qt, _ = soft_split(Zt, np.ones(Zt.shape[1]), 10, best["eps"], gammas=gammas, n_iter=60, n_init=3, rng=SEED)
    test_acc = best_accuracy(Qt.argmax(axis=0), yte[tidx], 10)
    Zt128 = to_unit_columns(project(Xte[tidx]), 128)
    km_test = best_accuracy(KMeans(10, n_init=5, random_state=SEED).fit(Zt128.T).labels_, yte[tidx], 10)
    print(f"  TEST (3000 imgs): soft BA ACC={test_acc:.4f}   k-means(d=128) ACC={km_test:.4f}")
    out.update(
        val_kmeans=dict(acc=km_acc, nmi=km_nmi),
        grid=grid,
        selected=best,
        test_soft_ba_acc=test_acc,
        test_kmeans_acc=km_test,
    )


def stage_select(out: dict) -> None:
    """Choose K without labels, by G_null, and compare with the oracle choice."""
    Xtr, ytr, _, _ = load_cifar10()
    tr, va = make_splits(ytr)
    d, eps = 64, 0.7
    Zv, yv = cluster_subset(Xtr, ytr, va, d, m=2000)
    w = np.ones(Zv.shape[1])
    rng = np.random.default_rng(SEED)
    rows = []
    for K in range(2, 17):
        Q, _ = soft_split(Zv, w, K, eps, gammas=np.geomspace(1.0, 0.1, 6), n_iter=30, n_init=2, rng=SEED)
        s = split_terms(Zv, w, Q, eps)
        base = null_gain(Zv, w, K, eps, 10, rng)
        acc = best_accuracy(Q.argmax(axis=0), yv, K)
        rows.append(dict(K=K, G=s["dR"] - s["Lam"], G_null=s["dR"] - base - s["Lam"], Lambda=s["Lam"], acc=acc))
        print(f"  K={K:2d}  G={rows[-1]['G']:8.3f}  G_null={rows[-1]['G_null']:8.3f}  acc={acc:.4f}")
    K_null = max(rows, key=lambda r: r["G_null"])["K"]
    K_plain = max(rows, key=lambda r: r["G"])["K"]
    K_oracle = max(rows, key=lambda r: r["acc"])["K"]
    print(f"  argmax G_null K = {K_null}   argmax G K = {K_plain}   oracle (best ACC) K = {K_oracle}")
    out.update(rows=rows, K_null=K_null, K_plain=K_plain, K_oracle=K_oracle)


def stage_noise(out: dict) -> None:
    """Net gain on real features as labels are corrupted (true labels: CIFAR-10, K = 10)."""
    Xtr, ytr, _, _ = load_cifar10()
    tr, va = make_splits(ytr)
    d, eps = 64, 0.7
    Zv, yv = cluster_subset(Xtr, ytr, va, d, m=2000)
    rng = np.random.default_rng(SEED + 2)
    rows = []
    for frac in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
        lab = data.corrupt_labels(yv, frac, 10, rng)

        rep = flat_report(Zv, data.one_hot(lab, 10), eps)
        rows.append(dict(frac=frac, G=rep["G"], dR=rep["dR"], Lambda=rep["Lambda"], rho=rep["rho"]))
        print(f"  noise={frac:.1f}  G={rep['G']:8.3f}  dR={rep['dR']:8.3f}  Lambda={rep['Lambda']:.3f}  rho={rep['rho']:.3f}")
    # Critical resolution of the true partition on real features (clean labels).
    grid = np.geomspace(0.2, 5.0, 30)
    G = []
    for e in grid:
        rep = flat_report(Zv, data.one_hot(yv, 10), e)
        G.append(rep["G"])
    G = np.array(G)
    pos = np.flatnonzero(G > 0)
    eps_star = float(grid[pos.max()]) if pos.size else float("nan")
    print(f"  clean-label critical resolution eps* = {eps_star:.3f}  (G > 0 for eps <= eps*)")
    out.update(rows=rows, eps_grid=grid.tolist(), G_clean=G.tolist(), eps_star_clean=eps_star)


STAGES = dict(supervised=stage_supervised, cluster=stage_cluster, select=stage_select, noise=stage_noise)


def main() -> None:
    stage = sys.argv[1]
    out: dict = {}
    t = time.time()
    print(f"[{stage}]")
    STAGES[stage](out)
    out["seconds"] = time.time() - t
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{stage}.json").write_text(json.dumps(out, indent=2, ensure_ascii=False, default=float))
    print(f"saved {OUT / (stage + '.json')}  ({out['seconds']:.0f}s)")


if __name__ == "__main__":
    main()
