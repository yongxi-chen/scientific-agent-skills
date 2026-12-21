"""Partition / clustering evaluation metrics and membership diagnostics.

Only the Python standard library and PyTorch are required so metrics run offline
and CPU-cheaply even in minimal environments. All metrics compare predicted
cluster labels against ground-truth labels without assuming label alignment:
``hungarian_accuracy`` uses an exact O(n^3) assignment algorithm on the
contingency matrix (maximum-weight bipartite matching), and ``normalized_mutual_information``
and ``adjusted_rand_index`` are permutation-invariant.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
from torch import Tensor

from hierarchy import (
    TreeNode,
    leaf_label_probabilities,
    leaf_nodes,
    node_depths,
    propagate_pi,
)


def _as_list(values: Sequence[int] | Tensor) -> list[int]:
    if isinstance(values, Tensor):
        return [int(v) for v in values.detach().cpu().reshape(-1).tolist()]
    return [int(v) for v in values]


def contingency_matrix(
    y_true: Sequence[int] | Tensor,
    y_pred: Sequence[int] | Tensor,
    k_true: int | None = None,
    k_pred: int | None = None,
) -> list[list[int]]:
    """Build contingency matrix ``C[a][b]`` counting pairs with ``y_true == a`` and ``y_pred == b``."""
    yt = _as_list(y_true)
    yp = _as_list(y_pred)
    if len(yt) != len(yp):
        raise ValueError(f"y_true length {len(yt)} != y_pred length {len(yp)}")
    if yt and (min(yt) < 0 or min(yp) < 0):
        raise ValueError("labels must be nonnegative integers (shift them by their minimum first)")
    kt = int(k_true) if k_true is not None else (max(yt) + 1 if yt else 0)
    kp = int(k_pred) if k_pred is not None else (max(yp) + 1 if yp else 0)
    mat = [[0 for _ in range(kp)] for _ in range(kt)]
    for a, b in zip(yt, yp):
        if a >= kt or b >= kp:
            raise ValueError(f"labels exceed specified matrix sizes ({kt}, {kp})")
        mat[a][b] += 1
    return mat


def hungarian_assignment(cost: Sequence[Sequence[float]]) -> list[int]:
    """Minimum-cost assignment for rectangular matrix ``cost`` (rows -> distinct columns).

    Classic O(n m^2) potential-based Hungarian algorithm. Returns ``assignment``
    list of length ``n`` where ``assignment[i]`` is in ``0..m-1`` (or ``-1`` for a
    surplus row when ``n > m``) so the matched entries minimize total cost.
    """
    n_rows = len(cost)
    if n_rows == 0:
        return []
    n_cols = len(cost[0])
    for row in cost:
        if len(row) != n_cols:
            raise ValueError("cost matrix must be rectangular")
    if n_cols == 0:
        return [-1] * n_rows
    pairs = _assignment_on_rect(cost)
    ans = [-1] * n_rows
    for r, c in pairs:
        ans[r] = c
    return ans


def _assignment_on_rect(cost: Sequence[Sequence[float]]) -> list[int]:
    """Internal: return ``[(row, col), ...]`` optimal matching covering min(n_rows, n_cols) pairs."""
    nr = len(cost)
    nc = len(cost[0]) if nr else 0
    if nr == 0 or nc == 0:
        return []
    if nr > nc:
        # Solve transpose (nc rows, nr cols) and swap coordinates.
        tmat = [[float(cost[i][j]) for i in range(nr)] for j in range(nc)]
        pairs = _assignment_square_min(tmat)
        return [(col, row) for row, col in pairs]
    return _assignment_square_min([[float(v) for v in row] for row in cost])


def _assignment_square_min(a: Sequence[Sequence[float]]) -> list[tuple[int, int]]:
    n = len(a)
    m = len(a[0])
    # n <= m guaranteed by _assignment_on_rect
    u = [0.0] * (n + 1)
    v = [0.0] * (m + 1)
    p = [0] * (m + 1)
    way = [0] * (m + 1)
    inf = float("inf")
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [inf] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = inf
            j1 = 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = a[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    res: list[tuple[int, int]] = []
    for j in range(1, m + 1):
        if p[j] > 0:
            res.append((p[j] - 1, j - 1))
    return res


def clustering_accuracy(
    y_true: Sequence[int] | Tensor,
    y_pred: Sequence[int] | Tensor,
    k_true: int | None = None,
    k_pred: int | None = None,
) -> float:
    """Hungarian matching clustering accuracy ``ACC = (1/N) max_perm sum_i C[i, perm(i)]``."""
    yt = _as_list(y_true)
    yp = _as_list(y_pred)
    n = len(yt)
    if n == 0:
        return 0.0
    cmat = contingency_matrix(yt, yp, k_true=k_true, k_pred=k_pred)
    cost = [[-float(v) for v in row] for row in cmat]
    pairs = _assignment_on_rect(cost)
    total = 0.0
    for r, c in pairs:
        if 0 <= r < len(cmat) and 0 <= c < len(cmat[r]):
            total += float(cmat[r][c])
    return float(total) / float(n)


def purity(
    y_true: Sequence[int] | Tensor,
    y_pred: Sequence[int] | Tensor,
) -> float:
    """Cluster purity ``(1/N) sum_{clusters b} max_a C[a][b]``."""
    yt = _as_list(y_true)
    yp = _as_list(y_pred)
    n = len(yt)
    if n == 0:
        return 0.0
    cmat = contingency_matrix(yt, yp)
    if not cmat:
        return 0.0
    kp = len(cmat[0])
    if kp == 0:
        return 0.0
    total = sum(max(cmat[r][c] for r in range(len(cmat))) for c in range(kp))
    return float(total) / float(n)


def normalized_mutual_information(
    y_true: Sequence[int] | Tensor,
    y_pred: Sequence[int] | Tensor,
    average_method: str = "arithmetic",
) -> float:
    """Normalized mutual information ``I(Y; P) / norm(H(Y), H(P))`` in ``[0, 1]``.

    Supports ``average_method`` in ``{"arithmetic", "geometric", "min", "max"}``.
    On constant partitions returns ``0.0`` unless both are identical single-cluster.
    """
    if average_method not in {"arithmetic", "geometric", "min", "max"}:
        raise ValueError(f"unsupported average_method {average_method!r}")
    yt = _as_list(y_true)
    yp = _as_list(y_pred)
    n = len(yt)
    if n == 0:
        return 0.0
    cmat = contingency_matrix(yt, yp)
    kt = len(cmat)
    kp = len(cmat[0]) if kt else 0
    if kt == 0 or kp == 0:
        return 0.0
    rows = [sum(cmat[r]) for r in range(kt)]
    cols = [sum(cmat[r][c] for r in range(kt)) for c in range(kp)]
    mi = 0.0
    for r in range(kt):
        for c in range(kp):
            nrc = cmat[r][c]
            if nrc > 0:
                mi += (nrc / n) * math.log((nrc * n) / (rows[r] * cols[c]))
    hy = -sum((v / n) * math.log(v / n) for v in rows if v > 0)
    hp = -sum((v / n) * math.log(v / n) for v in cols if v > 0)
    if average_method == "arithmetic":
        denom = 0.5 * (hy + hp)
    elif average_method == "geometric":
        denom = math.sqrt(hy * hp)
    elif average_method == "min":
        denom = min(hy, hp)
    else:
        denom = max(hy, hp)
    if denom <= 1e-15:
        # Both partitions have zero entropy iff there is a single non-empty cluster.
        return 1.0 if abs(hy) <= 1e-15 and abs(hp) <= 1e-15 else 0.0
    val = mi / denom
    return float(min(max(val, 0.0), 1.0))


def adjusted_rand_index(
    y_true: Sequence[int] | Tensor,
    y_pred: Sequence[int] | Tensor,
) -> float:
    """Hubert-Arable Adjusted Rand Index (ARI) with random-clustering expected value baseline."""
    yt = _as_list(y_true)
    yp = _as_list(y_pred)
    n = len(yt)
    if n < 2:
        return 1.0
    cmat = contingency_matrix(yt, yp)
    kt = len(cmat)
    kp = len(cmat[0]) if kt else 0

    def comb2(x: float) -> float:
        return x * (x - 1.0) / 2.0

    sum_ij = 0.0
    rows = [sum(cmat[r]) for r in range(kt)]
    cols = [sum(cmat[r][c] for r in range(kt)) for c in range(kp)]
    for r in range(kt):
        for c in range(kp):
            sum_ij += comb2(cmat[r][c])
    sum_a = sum(comb2(a) for a in rows)
    sum_b = sum(comb2(b) for b in cols)
    total_pairs = comb2(n)
    if total_pairs == 0.0:
        return 1.0
    expected = (sum_a * sum_b) / total_pairs
    max_index = 0.5 * (sum_a + sum_b)
    denom = max_index - expected
    if abs(denom) <= 1e-15:
        return 1.0 if abs(sum_ij - max_index) <= 1e-9 else 0.0
    return float((sum_ij - expected) / denom)


def partition_metrics(
    y_true: Sequence[int] | Tensor,
    y_pred: Sequence[int] | Tensor,
) -> dict[str, float]:
    """Convenience bundle: ``acc`` (Hungarian), ``purity``, ``nmi``, ``ari``."""
    yt = _as_list(y_true)
    yp = _as_list(y_pred)
    return {
        "acc": clustering_accuracy(yt, yp),
        "purity": purity(yt, yp),
        "nmi": normalized_mutual_information(yt, yp),
        "ari": adjusted_rand_index(yt, yp),
    }


def one_hot_cond(y: Sequence[int] | Tensor, k: int, dtype: torch.dtype = torch.float64) -> Tensor:
    """One-hot matrix of shape ``(m, k)`` for integer labels ``y``."""
    yt = torch.tensor(_as_list(y), dtype=torch.long) if not isinstance(y, Tensor) else y.detach().long().reshape(-1)
    if yt.numel() and (int(yt.min()) < 0 or int(yt.max()) >= k):
        raise ValueError(f"labels must be in [0, {k}) for one_hot_cond")
    return torch.nn.functional.one_hot(yt, num_classes=int(k)).to(dtype=dtype)


def argmax_labels(pi: Tensor) -> Tensor:
    """Convert ``pi`` of shape ``(m, k)`` to hard cluster labels of shape ``(m,)``."""
    if pi.ndim != 2:
        raise ValueError(f"pi must be 2D of shape (m, k), got {tuple(pi.shape)}")
    return pi.argmax(dim=-1)


def tree_class_probabilities(
    root: TreeNode,
    cond: dict[TreeNode, Tensor],
    num_classes: int,
    t_min: float = 1e-12,
) -> Tensor:
    """Compute leaf-marginal class probability matrix ``P(class=k | sample=i)`` of shape ``(m, C)``.

    Walks down ``root`` along ``pi_root(i) = 1`` and ``pi_ch(i) = pi_v(i) * cond[v][i, c]``
    (using ``propagate_pi``), then sums ``pi_l(i)`` over all leaves ``l`` with
    ``l.label == k``. Rows sum to 1 whenever ``cond`` rows sum to 1 at internal nodes.
    Leaves must have ``.label`` in ``[0, num_classes)``.
    """
    pi_map = propagate_pi(root, cond)
    return leaf_label_probabilities(pi_map, root, num_classes=num_classes, t_min=t_min)


def kmeans_labels(
    points: Tensor,
    k: int,
    *,
    n_iters: int = 25,
    seed: int = 0,
) -> Tensor:
    """Pure-PyTorch Lloyd's k-means (k-means++ seeding) on ``points`` of shape ``(m, d)`` (rows = points).

    Returns integer cluster assignments ``labels`` of shape ``(m,)`` with values
    in ``0..k-1``. Uses its own CPU ``torch.Generator`` seeded by ``seed`` (global
    RNG untouched). Suitable for compact Euclidean clusters; note that zero-mean
    subspace mixtures all have the same centroid (the origin), so for zero-mean
    subspaces prefer partition memberships from ``cond``/``Pi`` or shift subspaces
    with distinct means (``make_affine_nested`` in ``subspace_sim.py``).
    """
    x = points.detach().reshape(-1, points.shape[-1]).clone()
    m = x.shape[0]
    kk = int(k)
    if kk < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if m == 0:
        return torch.zeros(0, dtype=torch.long, device=points.device)
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))

    # k-means++ seeding on detached CPU-side random draws mapped to point device.
    idx0 = int(torch.randint(m, (1,), generator=g).item())
    centers = [x[idx0].clone()]
    for _ in range(1, kk):
        cmat = torch.stack(centers, dim=0)
        d2 = torch.cdist(x, cmat).pow(2).min(dim=-1).values.clamp_min(1e-12)
        probs = d2.detach().cpu() / float(d2.sum().item())
        nxt = int(torch.multinomial(probs, 1, generator=g).item())
        centers.append(x[nxt].clone())
    c = torch.stack(centers, dim=0)
    labels = torch.zeros(m, dtype=torch.long, device=x.device)
    for _ in range(int(n_iters)):
        labels = torch.cdist(x, c).argmin(dim=-1)
        for j in range(kk):
            mask = labels == j
            if bool(mask.any()):
                c[j] = x[mask].mean(dim=0)
    return labels


def active_leaves_per_depth(
    root: TreeNode,
    pi: dict[TreeNode, Tensor],
    t_threshold: float = 1e-6,
) -> dict[int, int]:
    """Count non-negligible leaves (``sum_i pi_l(i) > t_threshold``) at each depth."""
    depths = node_depths(root)
    counts: dict[int, int] = {}
    for l in leaf_nodes(root):
        d = depths[l]
        counts.setdefault(d, 0)
        if float(pi[l].sum().item()) > t_threshold:
            counts[d] += 1
    return counts
