"""Synthetic data: subspace mixtures and an exact orthogonal-frame benchmark."""

from __future__ import annotations

import numpy as np


def random_frame(d: int, rng) -> np.ndarray:
    """A random orthogonal d x d matrix."""
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    return Q


def flat_bases(d: int, K: int, rng) -> list[np.ndarray]:
    """K mutually orthogonal subspaces of dimension d // K."""
    Q = random_frame(d, rng)
    r = d // K
    return [Q[:, k * r : (k + 1) * r] for k in range(K)]


def nested_mixture(d: int, K_super: int, K_sub: int, n_per: int, noise: float, boost: float, rng):
    """Two-level mixture with a coarse and a fine structure.

    Superclass s lives in its own d / K_super dimensional subspace P_s; different
    superclasses are mutually orthogonal, so they are separated at every scale.
    Inside P_s the K_sub leaves share the subspace and differ by an anisotropy:
    the variance along a leaf-specific direction v is multiplied by `boost`.

    Returns (Z, leaf_labels, superclass_labels).
    """
    Q = random_frame(d, rng)
    dp = d // K_super
    cols, leaf, sup = [], [], []
    k = 0
    for s in range(K_super):
        P = Q[:, s * dp : (s + 1) * dp]
        for _ in range(K_sub):
            v = rng.standard_normal(dp)
            v /= np.linalg.norm(v)
            g = rng.standard_normal((dp, n_per))
            coef = g + (np.sqrt(boost) - 1.0) * np.outer(v, v @ g)
            X = P @ coef + noise * rng.standard_normal((d, n_per)) / np.sqrt(d)
            cols.append(X / np.linalg.norm(X, axis=0, keepdims=True))
            leaf += [k] * n_per
            sup += [s] * n_per
            k += 1
    return np.hstack(cols), np.array(leaf), np.array(sup)


def subspace_mixture(bases, n_per: int, noise: float, rng):
    """Unit-norm samples drawn from each subspace, plus isotropic noise of total scale `noise`."""
    d = bases[0].shape[0]
    cols, labels = [], []
    for k, U in enumerate(bases):
        X = U @ rng.standard_normal((U.shape[1], n_per))
        X = X + noise * rng.standard_normal((d, n_per)) / np.sqrt(d)
        cols.append(X / np.linalg.norm(X, axis=0, keepdims=True))
        labels.append(np.full(n_per, k))
    return np.hstack(cols), np.concatenate(labels)


def orthogonal_frame(bases, n_rep: int):
    """Exact benchmark: each basis vector of each block repeated n_rep times.

    Then each class has (1/m_k) Z_k Z_k^T = U_k U_k^T / r exactly, so the
    closed form ideal_orthogonal_gain is attained with no sampling error.
    """
    cols, labels = [], []
    for k, U in enumerate(bases):
        for j in range(U.shape[1]):
            cols.extend([U[:, j]] * n_rep)
            labels.extend([k] * n_rep)
    return np.stack(cols, axis=1), np.array(labels)


def corrupt_labels(labels: np.ndarray, frac: float, K: int, rng) -> np.ndarray:
    """Replace a fraction `frac` of labels by uniform random labels."""
    out = labels.copy()
    idx = rng.choice(len(labels), size=int(frac * len(labels)), replace=False)
    out[idx] = rng.integers(0, K, size=idx.size)
    return out


def one_hot(labels: np.ndarray, K: int) -> np.ndarray:
    """(K, m) hard membership matrix from integer labels."""
    Q = np.zeros((K, labels.size))
    Q[labels, np.arange(labels.size)] = 1.0
    return Q
