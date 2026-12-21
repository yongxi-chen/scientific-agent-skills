"""Given Z, optimize Pi: MM + Blahut-Arimoto membership updates, split, and merge.

All routines in this module treat the feature matrix ``z`` (shape ``(d, m)``) and
the parent membership ``pi_parent`` of a local step as FIXED (detached tensors).
Gradients with respect to model parameters on features should be taken through
``hierarchy.evaluate_tree`` directly or via ``train_model.py`` instead.

Monotonicity guarantee:
- ``optimize_cond_mm_ba`` computes the exact local objective ``L(Q)`` via autograd
  gradient ``g`` at the current iterate ``Q^k``, proposes a multiplicative
  (exponentiated-gradient / Blahut-Arimoto style) step ``Q_new[i] ∝ Q^k[i] exp(-eta g[i])``
  (exact minimizer of the KL-proximal linearized surrogate on each simplex row),
  and accepts ``Q_new`` only if exact ``L(Q_new) <= L(Q^k)`` (up to ``1e-12``
  floating tolerance), halving ``eta`` otherwise. Therefore ``objective_history``
  is mathematically guaranteed to be non-increasing.
- ``try_split_leaf`` and ``try_merge_to_leaf`` mutate and then evaluate the full
  tree and accept a topology change only if global ``code_len_root`` strictly
  improves (drops by more than ``accept_tol``). Rejected moves restore the exact
  original children lists and ``cond`` mapping.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import torch
from torch import Tensor

from coding_rate import coding_rates
from hierarchy import (
    LABEL_COST_MODES,
    TreeNode,
    evaluate_tree,
    internal_nodes,
    iter_nodes,
    leaf_nodes,
    node_depths,
    node_label_stats,
    postorder_internal,
    propagate_pi,
)


@dataclass
class NodeOptResult:
    """Result of ``optimize_cond_mm_ba``.

    ``objective_history`` stores ``[L(Q^(0)), L(Q^(1)), ..., L(Q^(T))]`` for the
    initial iterate and each accepted iterate, so its last element is the exact
    local objective of the returned ``cond`` and each step is non-increasing.
    """

    cond: Tensor
    objective_history: list[float]
    label_cost: str

    @property
    def n_steps(self) -> int:
        return max(0, len(self.objective_history) - 1)


@dataclass
class TreeOptResult:
    """Result of ``refine_tree_local_mm_ba``."""

    cond: dict[TreeNode, Tensor]
    local_histories: list[tuple[TreeNode, list[float]]]
    sweep_code_lengths: list[float]
    global_guard_rejections: int = 0


@dataclass
class MoveResult:
    """Outcome of a proposed structural move (``try_split_leaf`` or ``try_merge_to_leaf``).

    ``code_before`` and ``gain_before`` are the global values before the call and
    ``code_after`` and ``gain_after`` are the global values of the tree returned
    by the call (equal to ``*_before`` when ``accepted`` is False).
    """

    action: str
    node_name: str
    accepted: bool
    code_before: float
    code_after: float
    gain_before: float
    gain_after: float

    @property
    def delta_code_length(self) -> float:
        return self.code_after - self.code_before


def local_node_objective(
    z: Tensor,
    pi_parent: Tensor,
    cond_node: Tensor,
    eps: float = 0.5,
    label_cost: str = "soft",
    t_min: float = 1e-12,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Local cost ``Lambda_v(Q) + sum_c p_{c|v}(Q) R_c(Q)`` for direct children as leaves.

    ``pi_parent`` is ``pi_v`` of shape ``(m,)`` and ``cond_node`` has shape
    ``(m, K)``. Returns ``(value, info)`` where ``info`` has ``lambda_info``,
    ``p_child`` (``(K,)``), ``r_child`` (``(K,)``), ``rc_mean`` (``sum_c p_{c|v} R_c``),
    and ``t_child`` (``(K,)``). Matches ``stats.subtree_code[v]`` from
    ``evaluate_tree`` whenever ``v``'s children are all leaves and ``pi_parent``
    is ``stats.membership[v]``.
    """
    k = cond_node.shape[-1]
    weights = (pi_parent.unsqueeze(-1) * cond_node).T  # (K, m)
    if weights.shape != (k, z.shape[1]):
        raise ValueError(f"unexpected weights shape {tuple(weights.shape)}")
    rc, _ = coding_rates(z, weights, eps, t_min=t_min)
    ns = node_label_stats(pi_parent, cond_node, label_cost=label_cost, t_min=t_min)
    active = (ns["mass"] > t_min).to(dtype=z.dtype)
    rc_mean = (ns["p_child"] * rc).sum()
    val = (ns["lambda_info"] + rc_mean) * active
    info = {
        "lambda_info": ns["lambda_info"],
        "p_child": ns["p_child"],
        "r_child": rc,
        "rc_mean": rc_mean,
        "t_child": ns["t_child"],
    }
    return val, info


def weighted_kmeans_cond(
    z: Tensor,
    weights: Tensor,
    k: int,
    *,
    n_kmeans_iters: int = 12,
    temperature: float | None = None,
    seed: int = 0,
    t_min: float = 1e-10,
) -> Tensor:
    """Soft membership ``(m, k)`` from weighted k-means++ and Lloyd iterations.

    Centers are computed from samples with ``weights > t_min`` using weighted
    k-means++ initialization (all draws from a local CPU generator ``seed``,
    never global RNG). Soft conditional memberships are ``softmax(-d^2 / tau)``
    where ``tau`` is ``temperature`` if given, else the mean squared distance to
    centers on active points (clamped below by ``1e-6``).
    """
    if z.ndim != 2:
        raise ValueError(f"z must be (d, m), got {tuple(z.shape)}")
    m = z.shape[1]
    k = int(k)
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    w = weights.detach().reshape(-1).to(dtype=z.dtype, device=z.device)
    if w.shape[0] != m:
        raise ValueError(f"weights length {w.shape[0]} must match m={m}")
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    active_mask = w > t_min
    if not bool(active_mask.any()):
        # Uniform soft memberships when the parent is empty.
        return torch.full((m, k), 1.0 / float(k), dtype=z.dtype, device=z.device)

    idx_cpu = torch.nonzero(active_mask.detach().cpu(), as_tuple=False).squeeze(-1)
    idx = idx_cpu.to(device=z.device)
    sub = z.detach()[:, idx].T  # (n_a, d) rows are active points
    w_sub = w[idx]
    w_cpu = w_sub.detach().cpu().clamp_min(0.0)
    w_sum = w_cpu.sum()
    if float(w_sum) <= 0.0:
        w_cpu = torch.ones_like(w_cpu)
        w_sum = w_cpu.sum()
    p_init = w_cpu / w_sum

    first = int(torch.multinomial(p_init, 1, generator=gen).item())
    centers_list = [sub[first].clone()]
    for _ in range(1, k):
        cmat = torch.stack(centers_list, dim=0)  # (c, d)
        d2 = torch.cdist(sub, cmat).pow(2).min(dim=-1).values
        probs = d2 * w_sub.detach()
        p_sum = float(probs.sum().item())
        if p_sum <= 1e-30:
            # Fall back to weighted choice over active points.
            pick = int(torch.multinomial(p_init, 1, generator=gen).item())
        else:
            pick = int(torch.multinomial((probs.detach().cpu() / p_sum).clamp_min(0), 1, generator=gen).item())
        centers_list.append(sub[pick].clone())
    centers = torch.stack(centers_list, dim=0).detach()  # (k, d)

    for _ in range(int(n_kmeans_iters)):
        d2 = torch.cdist(sub, centers).pow(2)  # (n_a, k)
        labels = d2.argmin(dim=-1)
        new_centers = centers.clone()
        for j in range(k):
            mask = labels == j
            if bool(mask.any()):
                wj = w_sub[mask]
                denom = wj.sum().clamp_min(1e-12)
                new_centers[j] = (sub[mask] * wj.unsqueeze(-1)).sum(dim=0) / denom
        centers = new_centers.detach()

    dall = torch.cdist(z.detach().T, centers).pow(2)  # (m, k)
    if temperature is None:
        d_sub = dall[idx]
        tau = float(d_sub.mean().item())
    else:
        tau = float(temperature)
    tau = max(tau, 1e-6)
    return torch.softmax(-dall / tau, dim=-1)


def optimize_cond_mm_ba(
    z: Tensor,
    pi_parent: Tensor,
    num_children: int,
    eps: float = 0.5,
    cond_init: Tensor | None = None,
    *,
    label_cost: str = "soft",
    n_iters: int = 20,
    eta0: float = 10.0,
    max_backtracks: int = 20,
    uniform_mix: float = 1e-3,
    seed: int = 0,
    temperature: float | None = None,
    t_min: float = 1e-12,
    q_floor: float = 1e-6,
) -> NodeOptResult:
    """Optimize ``cond[v]`` (conditional memberships ``pi_{c|v}``) with fixed ``pi_v`` on fixed ``Z``.

    Minimizes ``L(Q) = Lambda_v(Q) + sum_c p_{c|v}(Q) R_c(Q)`` (choose
    ``label_cost="soft"`` or ``"hard"`` for zentropy label cost, or ``"none"`` for
    pure MCR2 child compression ``sum_c p_{c|v} R_c``).

    Each update solves the KL-proximal linearized surrogate per row:
        ``Q^{k+1}_i ∝ Q^k_i * exp(-eta * g_norm_i)``,
    which is the Blahut-Arimoto / exponentiated-gradient multiplicative form,
    safeguarded by exact backtracking on ``L`` so ``objective_history`` never
    increases. ``uniform_mix`` (fraction of uniform ``1/K`` mixed in on every row
    initially) keeps ``Q^(0)`` interior so exact zeros in a warm start can be
    revived by multiplicative weights.
    """
    if label_cost not in LABEL_COST_MODES:
        raise ValueError(f"label_cost must be one of {LABEL_COST_MODES}, got {label_cost!r}")
    if not (0.0 <= uniform_mix <= 1.0):
        raise ValueError(f"uniform_mix must lie in [0, 1], got {uniform_mix}")
    if eps <= 0:
        raise ValueError(f"eps must be > 0, got {eps}")
    z_d = z.detach()
    m = z_d.shape[1]
    k = int(num_children)
    if k < 1:
        raise ValueError("num_children must be >= 1")
    pi_p = pi_parent.detach().reshape(-1).to(dtype=z_d.dtype, device=z_d.device)
    if pi_p.shape[0] != m:
        raise ValueError(f"pi_parent length {pi_p.shape[0]} != m={m}")

    if cond_init is None:
        q0 = weighted_kmeans_cond(
            z_d,
            pi_p,
            k,
            temperature=temperature,
            seed=seed,
            t_min=max(t_min, 1e-10),
        ).to(dtype=z_d.dtype)
    else:
        if cond_init.shape != (m, k):
            raise ValueError(
                f"cond_init shape {tuple(cond_init.shape)} != expected ({m}, {k})"
            )
        q0 = cond_init.detach().to(dtype=z_d.dtype, device=z_d.device).clone()

    if uniform_mix > 0.0:
        q0 = (1.0 - uniform_mix) * q0 + uniform_mix / float(k)
    q0 = q0 / q0.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(z_d.dtype).tiny)
    q = q0.detach().clone()

    def _loss_tensor(q_in: Tensor) -> Tensor:
        val, _ = local_node_objective(z_d, pi_p, q_in, eps, label_cost=label_cost, t_min=t_min)
        return val

    with torch.no_grad():
        cur_l = float(_loss_tensor(q).item())
    history = [cur_l]
    eta_work = float(eta0) if eta0 > 0 else 1.0

    for _ in range(int(n_iters)):
        qg = q.detach().requires_grad_(True)
        with torch.enable_grad():
            lg = _loss_tensor(qg)
            grad = torch.autograd.grad(lg, qg)[0]
        g = grad.detach()
        gscale = g.abs().max() + 1e-12
        g_norm = g / gscale  # in [-1, 1] on active rows

        step = eta_work
        accepted = False
        for _ in range(int(max_backtracks)):
            with torch.no_grad():
                base_q = q.clamp_min(q_floor)
                base_q = base_q / base_q.sum(dim=-1, keepdim=True)
                logits = torch.log(base_q) - step * g_norm
                logits = logits - logits.amax(dim=-1, keepdim=True)
                q_new = torch.exp(logits).clamp_min(q_floor)
                q_new = q_new / q_new.sum(dim=-1, keepdim=True)
                l_new = float(_loss_tensor(q_new).item())
            # Exact non-increase check on the true objective.
            if l_new <= cur_l:
                improvement = cur_l - l_new
                q = q_new.detach()
                cur_l = l_new
                history.append(cur_l)
                eta_work = min(max(step * 2.0, 1e-4), 1e4)
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break
        if improvement <= 1e-12 * (1.0 + abs(history[0])):
            break

    with torch.no_grad():
        history[-1] = float(_loss_tensor(q).item())
    return NodeOptResult(cond=q.detach(), objective_history=history, label_cost=label_cost)


def refine_tree_local_mm_ba(
    z: Tensor,
    root: TreeNode,
    cond: Mapping[TreeNode, Tensor],
    eps: float = 0.5,
    *,
    label_cost: str = "soft",
    n_sweeps: int = 1,
    n_iters_per_node: int = 10,
    eta0: float = 10.0,
    uniform_mix: float = 1e-3,
    refine_root: bool = True,
    max_depth: int | None = None,
    seed: int = 0,
    t_min: float = 1e-12,
    intermediate_rate_weight: float = 0.0,
    info_cost_weight: float = 1.0,
    global_guard: bool = False,
) -> TreeOptResult:
    """Hierarchical top-down local refinement of ``cond`` given fixed ``z``.

    For each internal node ``v`` in pre-order (parents before children), freezes
    ``pi_v`` from the current ``cond`` and optimizes ``cond[v]`` over its
    ``len(v.children)`` children via ``optimize_cond_mm_ba`` with local cost
    ``Lambda_v + sum_c p_{c|v} R_c`` evaluated on direct children of ``v``
    (``label_cost`` here is the LOCAL label cost used during optimization).
    Each accepted local step decreases ``local_node_objective`` (``Lambda_v`` plus
    ``sum_c p_{c|v} R_c`` on direct children, evaluated with fixed ``pi_v``), so each
    history list in ``local_histories`` is non-increasing.

    ``sweep_code_lengths`` records the global ``evaluate_tree`` code length under
    ``(label_cost, intermediate_rate_weight, info_cost_weight)``. With the default
    ``global_guard=False`` it is NOT guaranteed to decrease. If ``global_guard=True``
    (optional experiment switch, defaults off), each proposed node update is kept
    only if it also does not increase that global ``code_length`` (within ``1e-12``);
    otherwise ``cond[v]`` is reverted to its pre-update tensor and
    ``global_guard_rejections`` is incremented, making ``sweep_code_lengths``
    non-increasing (up to ``1e-12`` per update) under the chosen global objective.
    Mainline A is recovered exactly with all new arguments at their defaults.
    """
    z_d = z.detach()
    cond_w = {k: v.detach().clone().to(device=z_d.device, dtype=z_d.dtype) for k, v in cond.items()}
    st0 = evaluate_tree(
        z_d, root, cond_w, eps, label_cost=label_cost,
        intermediate_rate_weight=intermediate_rate_weight, info_cost_weight=info_cost_weight,
    )
    sweep_codes = [float(st0.code_length)]
    histories: list[tuple[TreeNode, list[float]]] = []
    depths = node_depths(root)
    guard_rejects = 0

    for sweep in range(int(n_sweeps)):
        for idx, v in enumerate(internal_nodes(root)):
            if not refine_root and v is root:
                continue
            if max_depth is not None and depths[v] > max_depth:
                continue
            pi_map = propagate_pi(root, cond_w)
            pi_v = pi_map[v].detach()
            init_q = cond_w.get(v)
            if global_guard:
                c_g_old = float(evaluate_tree(
                    z_d, root, cond_w, eps, label_cost=label_cost,
                    intermediate_rate_weight=intermediate_rate_weight, info_cost_weight=info_cost_weight,
                ).code_length.item())
            res = optimize_cond_mm_ba(
                z_d,
                pi_v,
                len(v.children),
                eps,
                cond_init=init_q,
                label_cost=label_cost,
                n_iters=n_iters_per_node,
                eta0=eta0,
                uniform_mix=uniform_mix,
                seed=int(seed) + 10007 * sweep + 101 * idx,
                t_min=t_min,
            )
            prev_q = cond_w.get(v)
            cond_w[v] = res.cond
            if global_guard:
                c_g_new = float(evaluate_tree(
                    z_d, root, cond_w, eps, label_cost=label_cost,
                    intermediate_rate_weight=intermediate_rate_weight, info_cost_weight=info_cost_weight,
                ).code_length.item())
                if c_g_new <= c_g_old + 1e-12:
                    pass
                else:
                    if prev_q is not None:
                        cond_w[v] = prev_q
                    else:
                        cond_w.pop(v, None)
                    guard_rejects += 1
            histories.append((v, res.objective_history))
        st_s = evaluate_tree(
            z_d, root, cond_w, eps, label_cost=label_cost,
            intermediate_rate_weight=intermediate_rate_weight, info_cost_weight=info_cost_weight,
        )
        sweep_codes.append(float(st_s.code_length))

    return TreeOptResult(
        cond=cond_w,
        local_histories=histories,
        sweep_code_lengths=sweep_codes,
        global_guard_rejections=guard_rejects,
    )


def split_leaf_node(
    target: TreeNode,
    num_children: int | Sequence[TreeNode] = 2,
    labels: Sequence[int | None] | None = None,
) -> list[TreeNode]:
    """Mutate leaf ``target`` into an internal node with ``num_children`` children.

    ``num_children`` can be an integer ``k >= 1`` (creates ``TreeNode`` objects
    named ``f"{target.name}.{j}"`` with ``label`` from ``labels`` or ``None``) or
    an explicit sequence of new ``TreeNode`` children. ``target`` must currently
    be a leaf (its existing ``.label`` attribute is left untouched).
    """
    if not target.is_leaf:
        raise ValueError(f"cannot split non-leaf node {target.name!r}")
    if isinstance(num_children, int):
        k = num_children
        if k < 1:
            raise ValueError("num_children must be >= 1")
        labs = list(labels) if labels is not None else [None] * k
        if len(labs) != k:
            raise ValueError(f"labels length {len(labs)} must match num_children {k}")
        kids = [
            TreeNode(f"{target.name}/c{j}", label=None if labs[j] is None else int(labs[j]))
            for j in range(k)
        ]
    else:
        kids = list(num_children)
        if not kids or any(ch is target for ch in kids):
            raise ValueError("explicit new children must be non-empty and distinct from target")
        if labels is not None:
            labs = list(labels)
            if len(labs) != len(kids):
                raise ValueError("labels length must match number of new children")
            for ch, lab in zip(kids, labs):
                ch.label = None if lab is None else int(lab)
    target.children = kids
    return kids


def merge_node_to_leaf(target: TreeNode, cond: dict[TreeNode, Tensor] | None = None) -> list[TreeNode]:
    """Turn internal node ``target`` into a leaf (``children = []``), keeping ``pi_target``.

    Returns the detached former descendant nodes. When ``cond`` is supplied,
    removes ``target`` and all detached subtree nodes from ``cond`` so ``cond``
    contains only keys for current internal nodes of the tree.
    """
    if target.is_leaf:
        raise ValueError(f"cannot merge leaf node {target.name!r} (it has no children)")
    old_nodes = iter_nodes(target)
    target.children = []
    if cond is not None:
        for n in old_nodes:
            cond.pop(n, None)
    return old_nodes[1:]


def try_split_leaf(
    z: Tensor,
    root: TreeNode,
    cond: dict[TreeNode, Tensor],
    target: TreeNode,
    eps: float = 0.5,
    *,
    num_children: int = 2,
    label_cost: str = "soft",
    mm_iters: int = 10,
    accept_tol: float = 1e-9,
    seed: int = 0,
    labels: Sequence[int | None] | None = None,
    min_mass: float = 1e-6,
    temperature: float | None = None,
    intermediate_rate_weight: float = 0.0,
    info_cost_weight: float = 1.0,
) -> MoveResult:
    """Propose splitting leaf ``target`` into ``num_children`` children and keep iff global code length drops.

    Uses fixed ``pi_target`` (leaf mass ``pi_l`` is unchanged by splitting ``l``),
    k-means initialization, and optional local MM+BA on ``cond[target]``.
    Acceptance rule: global ``code_len_root`` after ``<`` before ``- accept_tol``
    (equivalently, global gain ``G = R_root - code_len_root`` increases by more than
    ``accept_tol`` since ``R_root`` depends only on ``z`` and ``pi_root = 1``).
    On rejection, tree structure and ``cond`` are restored exactly.
    """
    present = any(n is target for n in iter_nodes(root))
    if not present:
        raise ValueError(f"target {target.name!r} is not a node of root")
    if not target.is_leaf:
        raise ValueError(f"target {target.name!r} must be a leaf to split")

    z_d = z.detach()
    st_before = evaluate_tree(
        z_d, root, cond, eps, label_cost=label_cost,
        intermediate_rate_weight=intermediate_rate_weight, info_cost_weight=info_cost_weight,
    )
    c_before = float(st_before.code_length.item())
    g_before = float(st_before.gain.item())
    pi_t = st_before.membership[target].detach()
    t_mass = float(pi_t.sum().item())

    def _reject() -> MoveResult:
        return MoveResult("split", target.name, False, c_before, c_before, g_before, g_before)

    if t_mass <= min_mass:
        return _reject()

    q0 = weighted_kmeans_cond(z_d, pi_t, num_children, temperature=temperature, seed=seed)
    cond_target: Tensor
    if mm_iters > 0:
        opt = optimize_cond_mm_ba(
            z_d,
            pi_t,
            num_children,
            eps,
            cond_init=q0,
            label_cost=label_cost,
            n_iters=mm_iters,
            seed=seed + 17,
        )
        cond_target = opt.cond
    else:
        cond_target = q0

    saved_children = target.children  # empty list on leaf
    had_cond_key = target in cond
    old_cond_val = cond.get(target)

    split_leaf_node(target, num_children, labels=labels)
    cond[target] = cond_target
    st_after = evaluate_tree(
        z_d, root, cond, eps, label_cost=label_cost,
        intermediate_rate_weight=intermediate_rate_weight, info_cost_weight=info_cost_weight,
    )
    c_after = float(st_after.code_length.item())
    g_after = float(st_after.gain.item())

    if c_after < c_before - accept_tol:
        return MoveResult("split", target.name, True, c_before, c_after, g_before, g_after)

    # Revert exactly.
    target.children = saved_children
    if had_cond_key and old_cond_val is not None:
        cond[target] = old_cond_val
    else:
        cond.pop(target, None)
    return _reject()


def try_merge_to_leaf(
    z: Tensor,
    root: TreeNode,
    cond: dict[TreeNode, Tensor],
    target: TreeNode,
    eps: float = 0.5,
    *,
    label_cost: str = "soft",
    accept_tol: float = 1e-9,
    intermediate_rate_weight: float = 0.0,
    info_cost_weight: float = 1.0,
) -> MoveResult:
    """Propose collapsing internal ``target`` to a single leaf and keep iff global code length drops.

    ``pi_target`` is unchanged by replacing ``target``'s subtree with a leaf at
    ``target``, so ``P_target`` and ``R_target`` are unchanged. In mainline A
    (``intermediate_rate_weight=0``, ``info_cost_weight=1``) exact identity
    (proved in ``references/optimization.md``):
        ``code_len_root(after) - code_len_root(before) = P_target * (R_target - Z_target_old)``
    where ``Z_target_old`` is ``st_before.subtree_code[target]`` (holds for the
    default ``subtree_code``; under option B use fresh ``evaluate_tree.code_length``).
    Acceptance always uses fresh ``evaluate_tree(...).code_length`` before and
    after with the passed weights: ``code_len_root(after) < before - accept_tol``.
    On rejection everything (child lists and ``cond``) is restored identically.
    """
    present = any(n is target for n in iter_nodes(root))
    if not present:
        raise ValueError(f"target {target.name!r} is not a node of root")
    if target.is_leaf:
        raise ValueError(f"target {target.name!r} must be an internal node to merge")

    z_d = z.detach()
    st_before = evaluate_tree(
        z_d, root, cond, eps, label_cost=label_cost,
        intermediate_rate_weight=intermediate_rate_weight, info_cost_weight=info_cost_weight,
    )
    c_before = float(st_before.code_length.item())
    g_before = float(st_before.gain.item())

    old_subtree_nodes = iter_nodes(target)
    saved_children = {n: n.children for n in old_subtree_nodes}
    saved_cond = dict(cond)

    merge_node_to_leaf(target, cond)
    st_after = evaluate_tree(
        z_d, root, cond, eps, label_cost=label_cost,
        intermediate_rate_weight=intermediate_rate_weight, info_cost_weight=info_cost_weight,
    )
    c_after = float(st_after.code_length.item())
    g_after = float(st_after.gain.item())

    if c_after < c_before - accept_tol:
        return MoveResult("merge", target.name, True, c_before, c_after, g_before, g_after)

    for n, chs in saved_children.items():
        n.children = chs
    cond.clear()
    cond.update(saved_cond)
    return MoveResult("merge", target.name, False, c_before, c_before, g_before, g_before)


def top_down_split(
    z: Tensor,
    root: TreeNode,
    cond: dict[TreeNode, Tensor],
    eps: float = 0.5,
    *,
    max_depth: int = 2,
    num_children: int = 2,
    max_splits: int | None = None,
    label_cost: str = "soft",
    mm_iters: int = 10,
    accept_tol: float = 1e-9,
    min_mass: float = 1.0,
    seed: int = 0,
    intermediate_rate_weight: float = 0.0,
    info_cost_weight: float = 1.0,
) -> list[MoveResult]:
    """Greedy top-down splitting pass(es) on current leaves up to ``max_depth``.

    A leaf at depth ``d`` can be split only when ``d < max_depth`` (so its new
    children lie at depth ``<= max_depth``). Repeats passes until a pass accepts
    zero splits (greedy fixed point) or ``max_splits`` accepted splits is reached.
    Returns all attempted ``MoveResult`` records in order.
    """
    if max_depth < 1:
        raise ValueError(f"max_depth must be >= 1 for splitting, got {max_depth}")
    moves: list[MoveResult] = []
    accepted_total = 0

    while True:
        pass_accepted = 0
        depths = node_depths(root)
        for cand in leaf_nodes(root):
            if max_splits is not None and accepted_total >= max_splits:
                return moves
            if not cand.is_leaf:
                continue
            d = depths.get(cand, max_depth)
            if d >= max_depth:
                continue
            res = try_split_leaf(
                z,
                root,
                cond,
                cand,
                eps,
                num_children=num_children,
                label_cost=label_cost,
                mm_iters=mm_iters,
                accept_tol=accept_tol,
                seed=int(seed) + 1009 * len(moves),
                min_mass=min_mass,
                intermediate_rate_weight=intermediate_rate_weight,
                info_cost_weight=info_cost_weight,
            )
            moves.append(res)
            if res.accepted:
                pass_accepted += 1
                accepted_total += 1
        if pass_accepted == 0:
            break
    return moves


def bottom_up_merge(
    z: Tensor,
    root: TreeNode,
    cond: dict[TreeNode, Tensor],
    eps: float = 0.5,
    *,
    label_cost: str = "soft",
    accept_tol: float = 1e-9,
    max_merges: int | None = None,
    intermediate_rate_weight: float = 0.0,
    info_cost_weight: float = 1.0,
) -> list[MoveResult]:
    """Greedy bottom-up merging of internal nodes (post-order: children before parents).

    Repeats passes until a pass makes zero merges or ``max_merges`` total accepted
    merges is reached. Each accepted merge strictly decreases ``code_len_root``
    (increases ``G``), so this loop always terminates on finite trees.
    """
    moves: list[MoveResult] = []
    accepted_total = 0
    while True:
        pass_accepted = 0
        current_internals = set(internal_nodes(root))
        for u in postorder_internal(root):
            if max_merges is not None and accepted_total >= max_merges:
                return moves
            if u not in current_internals or u.is_leaf:
                continue
            res = try_merge_to_leaf(
                z,
                root,
                cond,
                u,
                eps,
                label_cost=label_cost,
                accept_tol=accept_tol,
                intermediate_rate_weight=intermediate_rate_weight,
                info_cost_weight=info_cost_weight,
            )
            moves.append(res)
            if res.accepted:
                pass_accepted += 1
                accepted_total += 1
                # Refresh still-active internal set for subsequent candidates.
                current_internals = set(internal_nodes(root))
        if pass_accepted == 0:
            break
    return moves


__all__ = [
    "MoveResult",
    "NodeOptResult",
    "TreeOptResult",
    "bottom_up_merge",
    "local_node_objective",
    "merge_node_to_leaf",
    "optimize_cond_mm_ba",
    "refine_tree_local_mm_ba",
    "split_leaf_node",
    "top_down_split",
    "try_merge_to_leaf",
    "try_split_leaf",
    "weighted_kmeans_cond",
]
