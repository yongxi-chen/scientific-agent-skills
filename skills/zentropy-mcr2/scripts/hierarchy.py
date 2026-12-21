"""Soft nested hierarchies, membership propagation, and zentropy code-length recursions.

Notation (natural logs, nats, ``k_B = 1``):
- ``pi_v(i)`` is the soft membership of sample column ``i`` in node ``v``;
  ``pi_root(i) = 1`` (so ``Pi_root = I`` when written as a diagonal operator).
- ``cond[v]`` is ``pi_{c|v}(i)``, a row-stochastic tensor of shape ``(m, K_v)``
  (``K_v = len(v.children)``), and child membership is the path product
  ``pi_c(i) = pi_v(i) * cond[v][i, c]``. Consequently ``sum_c pi_c(i) = pi_v(i)``
  and ``Pi_c = Pi_v * diag(pi_{c|v})`` without materializing ``m x m`` matrices.
- Masses ``t_v = sum_i pi_v(i)``, global masses ``P_v = t_v / m`` (``P_root = 1``),
  aggregate child probabilities ``p_{c|v} = t_c / t_v`` for ``t_v > t_min``.
- Label-information cost ``Lambda_v`` on internal nodes:
    * ``label_cost="hard"``: ``Lambda_v = H(p_{.|v})``.
    * ``label_cost="soft"``: ``Lambda_v = H(p_{.|v}) - (1/t_v) sum_i pi_v(i) H(pi_{.|v}(i))``
      (mutual information ``I(C; I)`` between child label and sample index under
      ``q(i, c) = (pi_v(i)/t_v) * pi_{c|v}(i)``, hence provably in ``[0, H(p_{.|v})]``).
    * ``label_cost="none"``: ``Lambda_v = 0`` (pure MCR2 coding-rate compression).
- Default mainline A code length (``intermediate_rate_weight=0``, ``info_cost_weight=1``):
  ``subtree_code`` (``Z_v``) is the local code length of subtree ``v``:
    leaf ``Z_l = R_l``; internal ``Z_v = Lambda_v + sum_c p_{c|v} Z_c``.
  Root expanded form (P1): ``code_len_root = sum_{v in int} P_v Lambda_v + sum_{l in leaf} P_l R_l``
  and net gain ``G = R_root - code_len_root``. In this default A line the root
  ``code_length`` depends on ``cond`` only through the leaf memberships ``pi_l``
  (changing intermediate grouping alone with ``pi_l`` fixed leaves it unchanged).
- Optional experiment B (``intermediate_rate_weight=alpha > 0``): keeps ``subtree_code``
  as above, but evaluates root ``code_length`` with intermediate non-root internal node
  rates added explicitly:
  ``code_length = leaf_rate_sum + alpha * intermediate_rate_sum + info_cost_weight * label_cost_sum``
  where ``intermediate_rate_sum = sum_{w internal, w != root} P_w R_w`` (for a 2-level
  tree ``root -> coarse -> fine``, ``intermediate_rate_sum = sum_c P_c R_c``). On a flat
  star tree ``intermediate_rate_sum == 0`` so A and B coincide.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

import torch
from torch import Tensor

from coding_rate import coding_rates, entropy, weighted_second_moments

LABEL_COST_MODES = ("soft", "hard", "none")


class TreeNode:
    """Node of a rooted hierarchy tree.

    ``label`` is an optional integer label (typically the fine class label on
    leaves, used by ``cond_from_labels`` and CE-anchored training). Two nodes are
    equal only if they are the same object (identity semantics, so nodes can be
    keys of ``dict``/``set``). Mutating ``node.children`` is done through helpers
    in ``partition_opt.py`` so structure search stays consistent with ``cond``.
    """

    def __init__(
        self,
        name: str,
        label: int | None = None,
        children: Iterable["TreeNode"] | None = None,
    ) -> None:
        self.name = str(name)
        self.label = label
        self.children: list[TreeNode] = list(children) if children is not None else []

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0

    def __repr__(self) -> str:
        return f"TreeNode({self.name!r}, label={self.label!r}, children={len(self.children)})"


@dataclass
class TreeStats:
    """Result of ``evaluate_tree``. Scalar fields are tensors (differentiable)."""

    root: TreeNode
    eps: float
    label_cost: str
    membership: dict[TreeNode, Tensor]  # pi_v of shape (m,)
    mass: dict[TreeNode, Tensor]  # t_v = tr(Pi_v), scalar
    prob: dict[TreeNode, Tensor]  # P_v = t_v / m, scalar
    rate: dict[TreeNode, Tensor]  # R_v, scalar (nats)
    lambda_info: dict[TreeNode, Tensor]  # Lambda_v on internal nodes, 0 on leaves
    p_child: dict[TreeNode, Tensor]  # p_{c|v} of shape (K_v,) for internal nodes
    p_entropy: dict[TreeNode, Tensor]  # H(p_{.|v}) on internal nodes, 0 on leaves
    delta_rate: dict[TreeNode, Tensor]  # DeltaR_v = R_v - sum_c p_{c|v} R_c (0 on leaves)
    subtree_code: dict[TreeNode, Tensor]  # local code length Z_v of subtree rooted at v
    r_root: Tensor  # R_root scalar
    code_length: Tensor  # code_len_root = Z_root scalar
    label_cost_sum: Tensor  # sum_{v in int} P_v Lambda_v
    leaf_rate_sum: Tensor  # sum_{l in leaf} P_l R_l (= mcr2 R^c when leaves are classes)
    h_leaf: Tensor  # H(P_{leaf}) = -sum_l P_l log P_l
    intermediate_rate_sum: Tensor | None = None  # sum_{w non-root internal} P_w R_w (0 if none)
    intermediate_rate_weight: float = 0.0  # alpha used in code_length (0 = mainline A)
    info_cost_weight: float = 1.0  # multiplier on label_cost_sum used in code_length

    @property
    def gain(self) -> Tensor:
        """Net coding-rate gain ``G = R_root - code_len_root`` (nats per point)."""
        return self.r_root - self.code_length


def iter_nodes(node: TreeNode) -> list[TreeNode]:
    """All nodes of subtree rooted at ``node`` in deterministic pre-order."""
    out: list[TreeNode] = [node]
    for ch in node.children:
        out.extend(iter_nodes(ch))
    return out


def internal_nodes(root: TreeNode) -> list[TreeNode]:
    """Internal nodes (nodes with children) of subtree in pre-order."""
    return [n for n in iter_nodes(root) if not n.is_leaf]


def leaf_nodes(root: TreeNode) -> list[TreeNode]:
    """Leaves of subtree in deterministic left-to-right order."""
    return [n for n in iter_nodes(root) if n.is_leaf]


def node_depths(root: TreeNode) -> dict[TreeNode, int]:
    """Map each node in subtree to its depth (``depth(root) == 0``)."""
    depths: dict[TreeNode, int] = {root: 0}

    def _walk(n: TreeNode) -> None:
        for ch in n.children:
            depths[ch] = depths[n] + 1
            _walk(ch)

    _walk(root)
    return depths


def postorder_internal(root: TreeNode) -> list[TreeNode]:
    """Internal nodes of subtree with all descendants before their ancestors."""
    return [n for n in reversed(iter_nodes(root)) if not n.is_leaf]


def make_flat_tree(
    num_classes: int,
    labels: Sequence[int] | None = None,
    root_name: str = "root",
) -> TreeNode:
    """Star tree ``root -> num_classes`` leaves (one-level MCR2 partition)."""
    if num_classes < 1:
        raise ValueError(f"num_classes must be >= 1, got {num_classes}")
    labs = [int(x) for x in labels] if labels is not None else list(range(num_classes))
    if len(labs) != num_classes:
        raise ValueError(f"labels length {len(labs)} != num_classes {num_classes}")
    kids = [TreeNode(f"{root_name}/l{k}", label=labs[k]) for k in range(num_classes)]
    return TreeNode(root_name, children=kids)


def clone_tree(
    root: TreeNode,
    cond: Mapping[TreeNode, Tensor] | None = None,
    *,
    detach: bool = True,
) -> tuple[TreeNode, dict[TreeNode, Tensor]] | TreeNode:
    """Return a fresh tree with identical structure, names, and ``.label`` values (no ``deepcopy``).

    Manual recursive reconstruction is used instead of ``copy.deepcopy`` so that
    tensor ``cond`` values are cloned explicitly with predictable ``detach``
    semantics (never ``deepcopy`` tensors carrying ``grad_fn``). When ``cond`` is
    provided, ``(new_root, new_cond)`` is returned with ``new_cond`` re-keyed to
    the new ``TreeNode`` instances; otherwise ``new_root`` is returned.
    """
    mapping: dict[TreeNode, TreeNode] = {}

    def _copy(n: TreeNode) -> TreeNode:
        kids = [_copy(ch) for ch in n.children]
        cn = TreeNode(n.name, label=n.label, children=kids)
        mapping[n] = cn
        return cn

    r_new = _copy(root)
    if cond is None:
        return r_new
    cond_new: dict[TreeNode, Tensor] = {}
    for old_n, new_n in mapping.items():
        if old_n in cond:
            t = cond[old_n]
            cond_new[new_n] = t.detach().clone() if detach else t.clone()
    return r_new, cond_new


def make_balanced_tree(
    branching: Sequence[int],
    root_name: str = "root",
    leaf_labels: Sequence[int] | None = None,
) -> TreeNode:
    """Balanced tree with branching factor ``branching[level]`` at each level.

    Example ``branching=(4, 3)`` creates 1 root, 4 depth-1 internal nodes, and
    ``4*3 = 12`` leaves (each depth-1 node has 3 leaf children). Leaves are given
    ``.label`` equal to ``leaf_labels`` in DFS order (default ``0..L-1``).
    """
    b = [int(x) for x in branching]
    if not b or any(x < 1 for x in b):
        raise ValueError(f"branching must be a non-empty sequence of positive ints, got {branching}")
    num_leaves = 1
    for x in b:
        num_leaves *= x
    if leaf_labels is not None and len(leaf_labels) != num_leaves:
        raise ValueError(f"leaf_labels must have length {num_leaves}, got {len(leaf_labels)}")

    leaf_cursor = 0

    def _rec(level: int, parts: list[int]) -> TreeNode:
        nonlocal leaf_cursor
        name = root_name if not parts else f"{root_name}/" + ".".join(str(p) for p in parts)
        if level == len(b):
            lab = int(leaf_labels[leaf_cursor]) if leaf_labels is not None else leaf_cursor
            leaf_cursor += 1
            return TreeNode(name, label=lab)
        kids = [_rec(level + 1, parts + [j]) for j in range(b[level])]
        return TreeNode(name, children=kids)

    return _rec(0, [])


def build_label_tree(
    groups: Sequence[Sequence[int]] | Mapping[int, Sequence[int]],
    root_name: str = "root",
) -> TreeNode:
    """Two-level tree ``root -> coarse nodes -> fine leaves`` from fine-label groups.

    ``groups`` is an ordered sequence where ``groups[c]`` lists the fine labels
    belonging to coarse group ``c``. If a mapping ``{coarse_key: [fine_labels]}``
    is given, items are taken in sorted order of the keys and coarse labels are
    ``0..len(groups)-1`` (the position of the group). Each coarse node gets
    ``label = c`` (its group index ``0..G-1``) and each fine leaf gets
    ``label = fine_label`` (the actual fine class label value, e.g. ``0..99`` for
    CIFAR-100, which need NOT be contiguous inside a coarse group!).
    """
    if isinstance(groups, Mapping):
        seq = [groups[k] for k in sorted(groups)]
    else:
        seq = [list(g) for g in groups]
    if not seq:
        raise ValueError("groups must contain at least one coarse group")
    all_labels: list[int] = []
    clean_groups: list[list[int]] = []
    for c, g in enumerate(seq):
        fl = [int(x) for x in g]
        if not fl:
            raise ValueError(f"coarse group {c} is empty; every coarse group needs >= 1 fine label")
        clean_groups.append(fl)
        all_labels.extend(fl)
    if len(set(all_labels)) != len(all_labels):
        raise ValueError("fine labels must be disjoint across coarse groups (no label in two groups)")
    if any(x < 0 for x in all_labels):
        raise ValueError("fine labels must be nonnegative integers")

    coarse_nodes: list[TreeNode] = []
    for c, fl in enumerate(clean_groups):
        leaves = [TreeNode(f"{root_name}/c{c}/f{j}", label=lab) for j, lab in enumerate(fl)]
        coarse_nodes.append(TreeNode(f"{root_name}/c{c}", label=c, children=leaves))
    return TreeNode(root_name, children=coarse_nodes)


def leaf_class_ids(root: TreeNode, num_classes: int | None = None) -> tuple[list[TreeNode], Tensor, int]:
    """Return ``(leaves, leaf_label_ids, C)`` where leaf ``leaves[k]`` maps to class ``leaf_label_ids[k]``.

    Every leaf must carry an integer ``.label`` (or raise ``ValueError``). ``C``
    defaults to ``max(leaf_label) + 1``.
    """
    leaves = leaf_nodes(root)
    raw = [l.label for l in leaves]
    if any(v is None for v in raw):
        raise ValueError(
            "every leaf needs an integer .label to map leaf probabilities to class labels; "
            "use make_balanced_tree (which sets labels) or build_label_tree, or assign leaf.label"
        )
    ids = torch.tensor([int(v) for v in raw], dtype=torch.long)
    c_max = int(ids.max().item()) + 1 if ids.numel() > 0 else 0
    c = int(num_classes) if num_classes is not None else c_max
    if c < c_max or (ids.numel() and (int(ids.min().item()) < 0)):
        raise ValueError(f"leaf labels must lie in [0, num_classes) with num_classes >= {c_max}, got {num_classes}")
    return leaves, ids, c


def leaf_label_probabilities(
    pi: Mapping[TreeNode, Tensor],
    root: TreeNode,
    num_classes: int | None = None,
    t_min: float = 1e-12,
) -> Tensor:
    """Aggregate leaf memberships ``pi[l]`` into class probabilities of shape ``(m, C)``.

    ``probs[i, k]`` sums ``pi_v(i)`` of all leaves whose ``.label == k`` and is then
    normalized so rows sum to 1 (exact row-stochastic when ``sum_l pi[l](i) == 1``).
    Differentiable with respect to the tensors in ``pi``.
    """
    leaves, ids, c = leaf_class_ids(root, num_classes)
    first = pi[leaves[0]]
    m = first.shape[0]
    mat = torch.stack([pi[l] for l in leaves], dim=1)  # (m, L)
    ids_dev = ids.to(device=mat.device)
    probs = mat.new_zeros((m, c)).index_add(1, ids_dev, mat)
    denom = probs.sum(dim=-1, keepdim=True).clamp_min(t_min)
    return probs / denom


def leaf_probs_from_membership(
    membership: Mapping[TreeNode, Tensor],
    root: TreeNode,
    num_classes: int,
    t_min: float = 1e-12,
) -> Tensor:
    """Aggregate leaf ``pi_l`` tensors from ``evaluate_tree(...).membership`` into ``(m, num_classes)``.

    Column ``k`` sums ``pi_l`` over all leaves ``l`` whose ``.label == k``; rows are
    then normalized by ``clamp_min(t_min)``. Reuses precomputed ``pi_l`` tensors
    (no second ``propagate_pi`` pass), so it is fast inside training loops.
    """
    return leaf_label_probabilities(membership, root, num_classes=num_classes, t_min=t_min)


def node_label_stats(
    pi_parent: Tensor,
    cond_node: Tensor,
    label_cost: str = "soft",
    t_min: float = 1e-12,
) -> dict[str, Tensor]:
    """Compute masses and ``Lambda_v`` for one internal node with fixed ``pi_parent``.

    Args:
        pi_parent: ``pi_v`` vector of shape ``(m,)``.
        cond_node: Conditional child distribution ``pi_{c|v}(i)`` of shape ``(m, K_v)``
            whose rows sum to 1.
    Returns dict with ``mass`` (scalar ``t_v``), ``t_child`` (``(K,)``), ``p_child``
    (``p_{c|v} = t_c/t_v``), ``p_entropy`` (``H(p_{.|v})``), ``mean_row_entropy``
    (``(1/t_v) sum_i pi_v(i) H(pi_{.|v}(i))``), and ``lambda_info`` (``Lambda_v``).
    """
    if label_cost not in LABEL_COST_MODES:
        raise ValueError(f"label_cost must be one of {LABEL_COST_MODES}, got {label_cost!r}")
    tv = pi_parent.sum()
    ts = tv.clamp_min(t_min)
    t_child = (pi_parent.unsqueeze(-1) * cond_node).sum(dim=0)
    pc = t_child / ts
    h_p = entropy(pc, dim=0)
    row_h = entropy(cond_node, dim=-1)
    mean_row_h = (pi_parent * row_h).sum() / ts
    active = (tv > t_min).to(dtype=pi_parent.dtype)
    if label_cost == "soft":
        lam = h_p - mean_row_h
    elif label_cost == "hard":
        lam = h_p
    else:
        lam = torch.zeros_like(h_p)
    lam = torch.where(tv > t_min, lam, torch.zeros_like(lam))
    # Keep p_child summed to 1 on active nodes and 0 on empty nodes for clean outputs.
    pc = torch.where(tv > t_min, pc, torch.zeros_like(pc))
    h_p = torch.where(tv > t_min, h_p, torch.zeros_like(h_p))
    mean_row_h = mean_row_h * active
    return {
        "mass": tv,
        "t_child": t_child,
        "p_child": pc,
        "p_entropy": h_p,
        "mean_row_entropy": mean_row_h,
        "lambda_info": lam,
    }


def validate_cond(
    root: TreeNode,
    cond: Mapping[TreeNode, Tensor],
    m: int,
    tol: float = 1e-4,
) -> list[str]:
    """Return a list of validation error strings for ``cond`` (empty list means valid)."""
    problems: list[str] = []
    for v in internal_nodes(root):
        if v not in cond:
            problems.append(f"missing cond entry for internal node {v.name!r}")
            continue
        q = cond[v]
        expected = (m, len(v.children))
        if q.shape != expected:
            problems.append(f"cond[{v.name}] shape {tuple(q.shape)} != expected {expected}")
            continue
        if not bool(torch.isfinite(q).all()):
            problems.append(f"cond[{v.name}] has non-finite values")
            continue
        min_v = float(q.min().item()) if q.numel() else 0.0
        if min_v < -tol:
            problems.append(f"cond[{v.name}] has negative entries (min={min_v:.4g})")
        row_sum = q.sum(dim=-1)
        max_err = float((row_sum - 1.0).abs().max().item()) if q.numel() else 0.0
        if max_err > tol:
            problems.append(f"cond[{v.name}] row sums deviate from 1 by up to {max_err:.4g}")
    return problems


def propagate_pi(
    root: TreeNode,
    cond: Mapping[TreeNode, Tensor],
    pi_root: Tensor | None = None,
) -> dict[TreeNode, Tensor]:
    """Propagate ``pi_c = pi_v * cond[v][:, c]`` from root down to every node.

    ``pi_root`` defaults to ``ones(m)`` (so ``Pi_root = I``). Returned dict maps
    every node in ``root``'s subtree (internal and leaf) to its ``pi_v`` tensor of
    shape ``(m,)``. Differentiable with respect to tensors in ``cond``.
    """
    if pi_root is None:
        first_q = next((cond[v] for v in internal_nodes(root) if v in cond), None)
        if first_q is None:
            raise ValueError(
                "pi_root (shape (m,)) is required when root is a single leaf and cond is empty"
            )
        pi_root = torch.ones(first_q.shape[0], dtype=first_q.dtype, device=first_q.device)
    pi: dict[TreeNode, Tensor] = {root: pi_root}

    def _walk(n: TreeNode) -> None:
        if n.is_leaf:
            return
        if n not in cond:
            raise KeyError(f"cond is missing internal node {n.name!r}")
        q = cond[n]
        k_exp = len(n.children)
        m_exp = pi[n].shape[0]
        if q.shape != (m_exp, k_exp):
            raise ValueError(
                f"cond[{n.name}] has shape {tuple(q.shape)}, expected ({m_exp}, {k_exp})"
            )
        for j, ch in enumerate(n.children):
            pi[ch] = pi[n] * q[:, j]
            _walk(ch)

    _walk(root)
    return pi


def evaluate_tree(
    z: Tensor,
    root: TreeNode,
    cond: Mapping[TreeNode, Tensor] | None,
    eps: float = 0.5,
    label_cost: str = "soft",
    t_min: float = 1e-12,
    intermediate_rate_weight: float = 0.0,
    info_cost_weight: float = 1.0,
) -> TreeStats:
    """Evaluate coding rates, ``Lambda_v``, subtree code lengths, and ``G`` on ``z``.

    Args:
        z: Feature matrix of shape ``(d, m)`` (columns are samples).
        root: Root ``TreeNode`` (``pi_root(i) = 1`` fixed, i.e. ``Pi_root = I``).
        cond: Mapping from each internal node ``v`` to its conditional soft
            membership tensor ``pi_{c|v}(i)`` of shape ``(m, len(v.children))``
            (rows summing to 1). If ``root`` itself is a leaf, ``cond`` may be
            ``None`` or ``{}`` and ``code_length = R_root`` so ``G = 0``.
        eps: Resolution ``epsilon > 0`` (coding rate uses ``d / eps**2``).
        label_cost: One of ``"soft"``, ``"hard"``, ``"none"`` (see module docstring).
        t_min: Mass threshold for treating a node as empty (``t_v <= t_min``
            implies ``R_v = 0`` and ``Lambda_v = 0``).
        intermediate_rate_weight: Non-negative weight ``alpha`` on the intermediate
            rate sum ``sum_{w internal, w != root} P_w R_w``. Default ``0.0`` is
            mainline A (exact original ``code_length = subtree_code[root]``).
            When ``alpha > 0`` (experiment B), ``code_length`` explicitly includes
            intermediate non-root internal coding rates so different groupings of
            the same leaf memberships can give different global ``code_length``.
        info_cost_weight: Non-negative multiplier on ``label_cost_sum``
            (default ``1.0``). In mainline A both new arguments are at defaults and
            all P1 identities hold verbatim.

    Note:
        Coding rates of all nodes are computed in ONE batched Cholesky pass via
        ``coding_rates`` over the stacked ``(num_nodes, m)`` matrix of ``pi_v``
        vectors, so evaluation is fast and fully differentiable. ``subtree_code``
        always stores the default-A subtree code lengths ``Z_v``; ``code_length``
        is ``subtree_code[root]`` when both weights are at their defaults.
    """
    if z.ndim != 2:
        raise ValueError(f"z must have shape (d, m), got {tuple(z.shape)}")
    if label_cost not in LABEL_COST_MODES:
        raise ValueError(f"label_cost must be one of {LABEL_COST_MODES}, got {label_cost!r}")
    alpha = float(intermediate_rate_weight)
    lam_w = float(info_cost_weight)
    if not (alpha >= 0.0) or alpha != alpha:
        raise ValueError(f"intermediate_rate_weight must be a finite non-negative number, got {intermediate_rate_weight}")
    if not (lam_w >= 0.0) or lam_w != lam_w:
        raise ValueError(f"info_cost_weight must be a finite non-negative number, got {info_cost_weight}")
    m = z.shape[1]
    pi_root = z.new_ones(m)
    if root.is_leaf:
        pi: dict[TreeNode, Tensor] = {root: pi_root}
    else:
        cond_map = cond if cond is not None else {}
        problems = validate_cond(root, cond_map, m, tol=1e-3)
        # Only hard-fail on missing/shape errors (row-sum tolerance left to caller).
        hard_problems = [
            p for p in problems if p.startswith("missing") or "shape" in p or "non-finite" in p
        ]
        if hard_problems:
            raise ValueError("; ".join(hard_problems))
        pi = propagate_pi(root, cond_map, pi_root=pi_root)

    all_n = iter_nodes(root)
    pi_mat = torch.stack([pi[n] for n in all_n], dim=0)
    r_vec, t_vec = coding_rates(z, pi_mat, eps, t_min=t_min)

    membership: dict[TreeNode, Tensor] = {}
    mass: dict[TreeNode, Tensor] = {}
    prob: dict[TreeNode, Tensor] = {}
    rate: dict[TreeNode, Tensor] = {}
    lam_map: dict[TreeNode, Tensor] = {}
    pc_map: dict[TreeNode, Tensor] = {}
    hp_map: dict[TreeNode, Tensor] = {}
    dr_map: dict[TreeNode, Tensor] = {}
    zloc: dict[TreeNode, Tensor] = {}
    m_f = float(m)
    zero = torch.zeros((), dtype=z.dtype, device=z.device)
    cond_map = cond if cond is not None else {}

    for idx, n in enumerate(all_n):
        membership[n] = pi[n]
        mass[n] = t_vec[idx]
        prob[n] = t_vec[idx] / m_f
        rate[n] = r_vec[idx]

    # Compute local code lengths bottom-up so children come before parents.
    for n in reversed(all_n):
        if n.is_leaf:
            lam_map[n] = zero
            p_entropy_lam = zero
            hp_map[n] = p_entropy_lam
            pc_map[n] = z.new_zeros(0)
            dr_map[n] = zero
            zloc[n] = rate[n]
            continue
        q = cond_map[n]
        ns = node_label_stats(pi[n], q, label_cost=label_cost, t_min=t_min)
        lam_map[n] = ns["lambda_info"]
        pc_map[n] = ns["p_child"]
        hp_map[n] = ns["p_entropy"]
        r_ch = torch.stack([rate[ch] for ch in n.children], dim=0)
        z_ch = torch.stack([zloc[ch] for ch in n.children], dim=0)
        active = (mass[n] > t_min).to(dtype=z.dtype)
        zloc[n] = (ns["lambda_info"] + (ns["p_child"] * z_ch).sum()) * active
        dr_map[n] = (rate[n] - (ns["p_child"] * r_ch).sum()) * active

    inodes = [n for n in all_n if not n.is_leaf]
    leaves = [n for n in all_n if n.is_leaf]
    label_cost_sum = (
        torch.stack([prob[n] * lam_map[n] for n in inodes], dim=0).sum()
        if inodes
        else zero
    )
    leaf_rate_sum = (
        torch.stack([prob[l] * rate[l] for l in leaves], dim=0).sum()
        if leaves
        else zero
    )
    mid_inodes = [n for n in inodes if n is not root]
    inter_rate_sum = (
        torch.stack([prob[n] * rate[n] for n in mid_inodes], dim=0).sum()
        if mid_inodes
        else zero
    )
    if alpha == 0.0 and lam_w == 1.0:
        code_len = zloc[root]
    else:
        code_len = leaf_rate_sum + alpha * inter_rate_sum + lam_w * label_cost_sum
    h_leaf = entropy(torch.stack([prob[l] for l in leaves], dim=0), dim=0) if leaves else zero

    return TreeStats(
        root=root,
        eps=float(eps),
        label_cost=label_cost,
        membership=membership,
        mass=mass,
        prob=prob,
        rate=rate,
        lambda_info=lam_map,
        p_child=pc_map,
        p_entropy=hp_map,
        delta_rate=dr_map,
        subtree_code=zloc,
        r_root=rate[root],
        code_length=code_len,
        label_cost_sum=label_cost_sum,
        leaf_rate_sum=leaf_rate_sum,
        h_leaf=h_leaf,
        intermediate_rate_sum=inter_rate_sum,
        intermediate_rate_weight=alpha,
        info_cost_weight=lam_w,
    )


def cond_from_labels(
    root: TreeNode,
    y_fine: Tensor,
    smoothing: float = 0.0,
) -> dict[TreeNode, Tensor]:
    """Build initial hard-or-smoothed ``cond[v]`` from fine labels ``y_fine``.

    Samples ``i`` with fine label ``y_fine[i]`` are assigned to child ``ch`` of
    internal node ``v`` iff ``y_fine[i]`` equals the ``.label`` of a leaf in
    ``ch``'s subtree. This works for arbitrary tree depth and non-contiguous fine
    label values (e.g. CIFAR-100 fine indices in non-contiguous sets per coarse
    superclass). ``smoothing`` in ``[0, 1)`` mixes in ``smoothing / K_v`` so rows
    stay interior for multiplicative algorithms. Every ``y_fine[i]`` must equal
    ``leaf.label`` of at least one leaf (else ``ValueError``).
    """
    if not (0.0 <= float(smoothing) < 1.0):
        raise ValueError(f"smoothing must lie in [0, 1), got {smoothing}")
    leaves = leaf_nodes(root)
    lvals = [l.label for l in leaves]
    if any(v is None for v in lvals):
        raise ValueError("cond_from_labels requires every leaf to have an integer .label")
    y = y_fine.detach().reshape(-1).to(dtype=torch.long)
    m = y.shape[0]
    unique_labels = torch.tensor(sorted(set(int(v) for v in lvals)), dtype=torch.long, device=y.device)
    in_tree = torch.isin(y, unique_labels)
    if not bool(in_tree.all()):
        missing = torch.unique(y[~in_tree]).tolist()
        raise ValueError(f"y_fine contains labels {missing} not present on any leaf of the tree")
    # Check disjointness of leaf label sets in subtrees.
    all_labels = torch.tensor([int(v) for v in lvals], dtype=torch.long)
    if int(torch.unique(all_labels).numel()) != all_labels.numel():
        raise ValueError("leaf labels in the tree must be unique across leaves")

    out: dict[TreeNode, Tensor] = {}
    for v in internal_nodes(root):
        k = len(v.children)
        cols = []
        for ch in v.children:
            ch_labels = torch.tensor(
                [int(l.label) for l in leaf_nodes(ch)],
                dtype=torch.long,
                device=y.device,
            )
            cols.append(torch.isin(y, ch_labels).to(dtype=torch.float32))
        hits = torch.stack(cols, dim=-1)
        hits = hits / hits.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        q = (1.0 - float(smoothing)) * hits + float(smoothing) / float(k)
        out[v] = q.to(dtype=y_fine.dtype if y_fine.is_floating_point() else torch.float64)
    return out


# Provide weighted_second_moments import re-export for callers computing leaf d_eff.
__all__ = [
    "LABEL_COST_MODES",
    "TreeNode",
    "TreeStats",
    "build_label_tree",
    "clone_tree",
    "cond_from_labels",
    "evaluate_tree",
    "internal_nodes",
    "iter_nodes",
    "leaf_class_ids",
    "leaf_label_probabilities",
    "leaf_probs_from_membership",
    "leaf_nodes",
    "make_balanced_tree",
    "make_flat_tree",
    "node_depths",
    "node_label_stats",
    "postorder_internal",
    "propagate_pi",
    "validate_cond",
    "weighted_second_moments",
]
