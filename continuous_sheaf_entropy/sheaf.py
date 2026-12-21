"""Continuous sheaf entropy on a hierarchy (paper §1.2–1.3, §2).

Hierarchy
---------
A node v carries its membership weights w_v (the diagonal of Pi_v) and a list
of children. Children satisfy sum_c w_c = w_v (recursive consistency), so the
conditional membership is pi_{c|v}(i) = w_c(i) / w_v(i).

Symbols
-------
p_{c|v} = t_c / t_v            conditional probability of child c given v
Lambda_v                       label information of node v (mutual information)
Delta R_v = R_v - sum_c p_{c|v} R_c   Jensen gap (geometric gain of splitting v)
Z_v = Lambda_v + sum_c p_{c|v} Z_c,   Z_leaf = R_leaf   (continuous sheaf entropy)
G = R_root - Z_root = sum_{internal v} P_v (Delta R_v - Lambda_v)   (net gain)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np

from .coding_rate import coding_rate, marginal_energies


# --------------------------------------------------------------------------- #
# Entropy helpers
# --------------------------------------------------------------------------- #
def shannon(p: np.ndarray) -> float:
    """Shannon entropy in nats, with 0 log 0 = 0."""
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)))


def _column_entropy(Q: np.ndarray) -> np.ndarray:
    """H(Q(i)) for every sample i; Q is (K, m) with columns summing to one."""
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(Q > 0, Q * np.log(Q), 0.0)
    return -terms.sum(axis=0)


# --------------------------------------------------------------------------- #
# Tree structure
# --------------------------------------------------------------------------- #
@dataclass
class Node:
    """A node of the hierarchy: membership weights w (= diag Pi_v) and children."""

    w: np.ndarray
    depth: int = 0
    children: list = field(default_factory=list)

    @property
    def t(self) -> float:
        return float(self.w.sum())


def memberships(parent: Node) -> np.ndarray:
    """Conditional memberships pi_{c|v}(i) = w_c(i) / w_v(i), shape (K, m)."""
    W = np.stack([c.w for c in parent.children])
    Q = np.divide(W, parent.w, out=np.zeros_like(W), where=parent.w > 0)
    if not np.allclose(Q.sum(axis=0)[parent.w > 0], 1.0, atol=1e-8):
        raise ValueError("children do not partition the parent's weights")
    return Q


def split_terms(Z: np.ndarray, w_parent: np.ndarray, Q: np.ndarray, eps: float) -> dict:
    """All quantities of a single split of a node into K children.

    Q is the (K, m) conditional membership pi_{c|v}. Returns p_{c|v}, Lambda_v,
    R_v, R_c and Delta R_v.
    """
    t_v = float(w_parent.sum())
    W = Q * w_parent
    t_c = W.sum(axis=1)
    p = t_c / t_v
    x = w_parent / t_v  # sample distribution induced by the parent
    # Lambda = H(p) - sum_i x_i H(pi(i)) = I(X; C), exact mutual information.
    Lam = shannon(p) - float(np.sum(x * _column_entropy(Q)))
    R_v = coding_rate(Z, w_parent, eps)
    R_c = np.array([coding_rate(Z, W[c], eps) for c in range(Q.shape[0])])
    return dict(p=p, Lam=Lam, R=R_v, R_c=R_c, dR=R_v - float(p @ R_c))


# --------------------------------------------------------------------------- #
# Evaluation of a hierarchy
# --------------------------------------------------------------------------- #
def node_terms(Z: np.ndarray, root: Node, eps_of_depth) -> list[dict]:
    """Per-node records. Internal node v at depth l uses resolution eps_of_depth(l)."""
    m = Z.shape[1]
    rows: list[dict] = []

    def visit(v: Node) -> None:
        P = v.t / m
        if not v.children:
            eps = eps_of_depth(v.depth)
            rows.append(dict(kind="leaf", depth=v.depth, P=P, R=coding_rate(Z, v.w, eps)))
            return
        s = split_terms(Z, v.w, memberships(v), eps_of_depth(v.depth))
        rows.append(dict(kind="internal", depth=v.depth, P=P, **s))
        for c in v.children:
            visit(c)

    visit(root)
    return rows


def net_gain(rows: list[dict]) -> float:
    """G = sum_{internal v} P_v (Delta R_v - Lambda_v).

    With one resolution this equals R_root - Z_root exactly (test_identities).
    With a resolution schedule it is the layered objective of §2.1.
    """
    return float(sum(r["P"] * (r["dR"] - r["Lam"]) for r in rows if r["kind"] == "internal"))


def recursive_code(Z: np.ndarray, v: Node, eps: float) -> float:
    """Continuous sheaf entropy Z_v by the recursion Z_v = Lambda_v + sum_c p_{c|v} Z_c."""
    if not v.children:
        return coding_rate(Z, v.w, eps)
    s = split_terms(Z, v.w, memberships(v), eps)
    return s["Lam"] + sum(p * recursive_code(Z, c, eps) for p, c in zip(s["p"], v.children))


# --------------------------------------------------------------------------- #
# Soft partition by MM + Blahut-Arimoto (§2.3)
# --------------------------------------------------------------------------- #
DEFAULT_GAMMAS = tuple(np.geomspace(1.0, 0.02, 10))


def split_objective(Z, w_parent, Q, eps, gamma) -> float:
    """J(Q) = sum_c p_c R_c + gamma * Lambda. Minimising J maximises Delta R - gamma Lambda."""
    s = split_terms(Z, w_parent, Q, eps)
    return float(s["p"] @ s["R_c"] + gamma * s["Lam"])


def _ba_step(Z, w_parent, Q, eps, gamma) -> np.ndarray:
    """One Blahut-Arimoto update: pi_{c|v}(i) ∝ p_{c|v} exp(-e_c(i) / gamma)."""
    t_v = float(w_parent.sum())
    W = Q * w_parent
    p = np.maximum(W.sum(axis=1) / t_v, 1e-300)
    E = marginal_energies(Z, W, eps)
    logits = np.log(p)[:, None] - E / gamma
    logits -= logits.max(axis=0, keepdims=True)
    Qn = np.exp(logits)
    return Qn / Qn.sum(axis=0, keepdims=True)


def soft_split(
    Z: np.ndarray,
    w_parent: np.ndarray,
    K: int,
    eps: float,
    gammas=DEFAULT_GAMMAS,
    n_iter: int = 60,
    n_init: int = 4,
    tol: float = 1e-6,
    rng=None,
):
    """Minimise J(Q) over conditional memberships Q (K, m) by annealed MM + BA.

    Each BA step exactly minimises the majoriser obtained by linearising the
    concave term sum_c t_c R_c, so J is non-increasing along the iterates.
    The temperature gamma is annealed from gammas[0] (soft) to gammas[-1] (near hard).
    Returns the best (Q, J) over n_init random starts.
    """
    rng = np.random.default_rng(rng)
    m = Z.shape[1]
    best_Q, best_J = None, np.inf
    for _ in range(n_init):
        Q = rng.dirichlet(np.ones(K), size=m).T
        for g in gammas:
            for _ in range(n_iter):
                Qn = _ba_step(Z, w_parent, Q, eps, g)
                converged = np.abs(Qn - Q).max() < tol
                Q = Qn
                if converged:
                    break
        J = split_objective(Z, w_parent, Q, eps, gammas[-1])
        if J < best_J:
            best_Q, best_J = Q, J
    return best_Q, best_J


def null_gain(Z, w_parent, K, eps, n_null: int, rng) -> float:
    """Mean Delta R over random balanced hard partitions (finite-sample correction, §2.4)."""
    rng = np.random.default_rng(rng)
    idx = np.flatnonzero(w_parent > 0)
    vals = []
    for _ in range(n_null):
        perm = rng.permutation(idx)
        Q = np.zeros((K, Z.shape[1]))
        for c, chunk in enumerate(np.array_split(perm, K)):
            Q[c, chunk] = 1.0
        vals.append(split_terms(Z, w_parent, Q, eps)["dR"])
    return float(np.mean(vals))


# --------------------------------------------------------------------------- #
# Hierarchy construction
# --------------------------------------------------------------------------- #
def build_topdown(
    Z: np.ndarray,
    eps_of_depth,
    K_of_depth,
    gamma: float,
    rng=None,
    n_null: int = 10,
    max_depth: int = 3,
    min_mass: float = 5.0,
    split_kwargs: dict | None = None,
) -> Node:
    """Top-down construction (§2.4 step 1).

    K_of_depth(l) is either an int or a sequence of candidate child counts. For each
    candidate K a soft split is fitted at resolution eps_of_depth(l) and scored by
        crit(K) = Delta R_v - mean(Delta R under random partitions) - gamma * Lambda_v,
    the geometric gain net of both the finite-sample null and the label cost. The
    node is split into the best-scoring K if crit > 0 and every child keeps at least
    min_mass samples; otherwise it stays a leaf. With a single candidate this is the
    rule "split iff the geometric gain beats both the null and gamma * Lambda".
    """
    rng = np.random.default_rng(rng)
    m = Z.shape[1]
    root = Node(w=np.ones(m), depth=0)
    stack = [root]
    while stack:
        v = stack.pop()
        if v.depth >= max_depth:
            continue
        eps = eps_of_depth(v.depth)
        cands = K_of_depth(v.depth)
        cands = (cands,) if np.isscalar(cands) else tuple(cands)
        best = None
        for K in cands:
            Q, _ = soft_split(Z, v.w, K, eps, rng=rng, **(split_kwargs or {}))
            child_mass = Q * v.w
            if not np.all(child_mass.sum(axis=1) >= min_mass):
                continue
            s = split_terms(Z, v.w, Q, eps)
            baseline = null_gain(Z, v.w, K, eps, n_null, rng)
            crit = s["dR"] - baseline - gamma * s["Lam"]
            if best is None or crit > best[0]:
                best = (crit, K, child_mass)
        if best is not None and best[0] > 0:
            _, K, child_mass = best
            v.children = [Node(w=child_mass[c], depth=v.depth + 1) for c in range(K)]
            stack.extend(v.children)
    return root


def prune_bottom_up(
    Z: np.ndarray,
    weights: list[np.ndarray],
    eps: float,
    gamma: float,
    n_null: int = 5,
    rng=None,
) -> list[np.ndarray]:
    """Bottom-up MDL pruning (§2.4 step 2).

    Start from clusters (indicator weight vectors). Repeatedly merge the pair with the smallest
    local gain  Delta R_ab - mean(Delta R under random splits of the pair) - gamma * Lambda_ab,
    and stop when every remaining pair is worth its label cost (gain >= 0). The null term makes the
    merge threshold insensitive to the sample size; with n_null = 0 it is the uncorrected rule.
    Pair statistics are cached and only pairs involving a new cluster are recomputed.
    """
    rng = np.random.default_rng(rng)

    def pair_stats(wa, wb):
        parent = wa + wb
        Q = np.stack([wa, wb]) / np.maximum(parent, 1e-300)
        s = split_terms(Z, parent, Q, eps)
        base = null_gain(Z, parent, 2, eps, n_null, rng) if n_null > 0 else 0.0
        return s["dR"] - base, s["Lam"]

    C = {i: np.asarray(w, float) for i, w in enumerate(weights)}
    nxt = len(C)
    cache: dict = {}
    while len(C) > 1:
        best = None
        for a, b in combinations(sorted(C), 2):
            if (a, b) not in cache:
                cache[(a, b)] = pair_stats(C[a], C[b])
            dR, lam = cache[(a, b)]
            gain = dR - gamma * lam
            if best is None or gain < best[0]:
                best = (gain, a, b)
        gain, a, b = best
        if gain >= 0:
            break
        merged = C.pop(a) + C.pop(b)
        cache = {k: v for k, v in cache.items() if a not in k and b not in k}
        C[nxt] = merged
        nxt += 1
    return list(C.values())
