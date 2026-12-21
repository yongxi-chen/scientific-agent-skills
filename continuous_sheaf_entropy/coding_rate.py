"""Coding-rate primitives (paper §0, §1.2, §2.3, §3.3).

Notation
--------
Z        : (d, m) feature matrix, columns z_i are unit-norm samples (MCR^2 convention).
w        : (m,) nonnegative weights, the diagonal of a membership matrix Pi_v.
t        : sum(w), the effective sample count t_v.
Sigma_w  : Z diag(w) Z^T / t, the weighted second moment of a node.
eps      : coding precision (resolution); a = d / eps^2.
R(w)     : 1/2 logdet(I_d + a Sigma_w), the coding rate in nats.
"""

from __future__ import annotations

import numpy as np


def weighted_moment(Z: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Sigma_w = Z diag(w) Z^T / sum(w)."""
    t = float(np.sum(w))
    if t <= 0:
        return np.zeros((Z.shape[0], Z.shape[0]))
    return (Z * (w / t)) @ Z.T


def coding_rate(Z: np.ndarray, w: np.ndarray, eps: float) -> float:
    """R(w; eps) = 1/2 logdet(I_d + (d/eps^2) Sigma_w), in nats.

    Uses Sylvester's identity det(I_d + A B) = det(I_m + B A) to work with
    the smaller of the d x d and m x m matrices.
    """
    t = float(np.sum(w))
    if t <= 0:
        return 0.0
    d, m = Z.shape
    a = d / eps**2
    Zs = Z * np.sqrt(w / t)  # Zs @ Zs.T == Sigma_w
    if d <= m:
        M = np.eye(d) + a * (Zs @ Zs.T)
    else:
        M = np.eye(m) + a * (Zs.T @ Zs)
    return 0.5 * float(np.linalg.slogdet(M)[1])


def marginal_energies(Z: np.ndarray, W: np.ndarray, eps: float) -> np.ndarray:
    """Marginal coding cost E[c, i] = d(t_c R_c) / d W[c, i].

    W[c] are the unnormalised child weights (w_v * pi_{c|v}). Writing
    M_c = I + a Sigma_c and using Sigma_c = Z W_c Z^T / t_c, one gets
        E[c, i] = 1/2 [ logdet M_c + a z_i^T M_c^{-1} z_i + tr M_c^{-1} - d ].
    The first term is the volume cost, the second a Mahalanobis residual and
    the third a correction for the uncentred moment (see the derivation in
    README.md). Used as the energy in the Blahut-Arimoto update (§2.3).
    """
    d, _ = Z.shape
    a = d / eps**2
    E = np.empty(W.shape)
    for c in range(W.shape[0]):
        t = max(float(W[c].sum()), 1e-12)
        M = np.eye(d) + a * ((Z * W[c]) @ Z.T) / t
        Minv = np.linalg.inv(M)
        quad = np.sum(Z * (Minv @ Z), axis=0)  # z_i^T M^{-1} z_i for all i
        E[c] = 0.5 * (np.linalg.slogdet(M)[1] + a * quad + np.trace(Minv) - d)
    return E


def effective_dimension(Z: np.ndarray, w: np.ndarray, eps: float) -> float:
    """d_eff(eps) = sum_j a lam_j / (1 + a lam_j) = dR / d ln(1/eps)."""
    d = Z.shape[0]
    a = d / eps**2
    lam = np.clip(np.linalg.eigvalsh(weighted_moment(Z, w)), 0.0, None)
    x = a * lam
    return float(np.sum(x / (1.0 + x)))


def ideal_orthogonal_gain(d: int, K: int, eps: float) -> float:
    """Closed-form Delta R* for K orthogonal, isotropic, equal blocks of dim d/K (§3.3)."""
    return d / 2 * np.log1p(eps**-2) - d / (2 * K) * np.log1p(K * eps**-2)
