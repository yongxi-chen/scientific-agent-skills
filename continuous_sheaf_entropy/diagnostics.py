"""Plan C: judging an MCR^2 partition with sheaf entropy (paper §3.2).

Metrics
-------
M1 net gain          G = Delta R - Lambda                    (> 0: the split is worth it)
M2 node diagnostics  P_v (Delta R_v - Lambda_v) per node      (see sheaf.node_terms)
M3 efficiency        eta = Delta R / Lambda                   (nat of geometry per nat of label)
M4 critical scale    eps* = sup{eps : G(eps) > 0}
M5 compression       rho = Z_root / R_root                    (< 1: the partition compresses)
M6 fuzziness         mean membership entropy, and Lambda / H(p) in [0, 1]
M7 geometry          largest principal cosine between cluster subspaces, d_eff profile
"""

from __future__ import annotations

import numpy as np

from .coding_rate import effective_dimension, weighted_moment
from .sheaf import _column_entropy, shannon, split_terms


def flat_report(Z: np.ndarray, Q: np.ndarray, eps: float, energy: float = 0.99) -> dict:
    """Flat (single-level) diagnostics of a soft or hard partition Q (K, m)."""
    m = Z.shape[1]
    w_all = np.ones(m)
    s = split_terms(Z, w_all, Q, eps)
    dR, Lam, R = s["dR"], s["Lam"], s["R"]
    H_p = shannon(s["p"])
    Z_code = Lam + float(s["p"] @ _recursive_leaves(Z, Q, eps))
    return dict(
        dR=dR,
        Lambda=Lam,
        G=dR - Lam,
        eta=dR / Lam if Lam > 1e-12 else np.inf,
        rho=Z_code / R,
        membership_entropy=float(np.mean(_column_entropy(Q))),
        label_sharpness=Lam / H_p if H_p > 1e-12 else 0.0,
        max_principal_cos=max_principal_cosine(Z, Q, energy),
        d_eff_clusters=[effective_dimension(Z, Q[c], eps) for c in range(Q.shape[0])],
    )


def _recursive_leaves(Z, Q, eps):
    """R_c for each child of a flat partition (the leaf values of Z_root)."""
    from .coding_rate import coding_rate

    return np.array([coding_rate(Z, Q[c], eps) for c in range(Q.shape[0])])


def max_principal_cosine(Z: np.ndarray, Q: np.ndarray, energy: float = 0.99) -> float:
    """max_{k != l} ||U_k^T U_l||_2, where U_k spans the energy-`energy` principal subspace."""
    bases = []
    for c in range(Q.shape[0]):
        lam, U = np.linalg.eigh(weighted_moment(Z, Q[c]))
        lam, U = lam[::-1], U[:, ::-1]
        cum = np.cumsum(np.clip(lam, 0, None)) / max(np.sum(np.clip(lam, 0, None)), 1e-300)
        r = int(np.searchsorted(cum, energy) + 1)
        bases.append(U[:, :r])
    best = 0.0
    for k in range(len(bases)):
        for l in range(k + 1, len(bases)):
            best = max(best, float(np.linalg.norm(bases[k].T @ bases[l], 2)))
    return best


def critical_resolution(Z: np.ndarray, Q: np.ndarray, eps_grid: np.ndarray) -> tuple[float, np.ndarray]:
    """M4: largest eps on the grid with G(eps) > 0, and the whole G curve."""
    m = Z.shape[1]
    w_all = np.ones(m)
    G = np.empty(len(eps_grid))
    for j, e in enumerate(eps_grid):
        s = split_terms(Z, w_all, Q, e)
        G[j] = s["dR"] - s["Lam"]
    pos = np.flatnonzero(G > 0)
    eps_star = float(eps_grid[pos.max()]) if pos.size else float("nan")
    return eps_star, G
