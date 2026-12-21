# Optimization: fixed-`Z` MM/BA updates, structural split/merge, and end-to-end learning

Companion to `theory.md` (P1 identity and `Lambda` bounds) and `bridge.md`.
Notation matches `scripts/partition_opt.py` and `scripts/hierarchy.py`.

## 1. What is fixed and what varies

`partition_opt.py` treats `z` (`(d, m)` feature matrix, columns = samples) and parent
membership `pi_parent` (`pi_v`, shape `(m,)`) as **fixed detached tensors**. Only the local
row-stochastic matrix `Q = cond[v]` (`(m, K_v)`) changes during a local step. This avoids
forming an `m x m` `Pi_v` and keeps the optimization on simplex products.

Two very different regimes must not be confused:

1. **Fixed-`Z` local optimization (`partition_opt.py`):** `optimize_cond_mm_ba` and
   `refine_tree_local_mm_ba` optimize `cond` with respect to geometry of a *given* feature
   matrix `z`. Any supervised signal enters only through initial `cond` (`cond_from_labels(y_noisy)`);
   after that, the local objective uses **no labels `y`** (`y` is not an argument to
   `local_node_objective`, `optimize_cond_mm_ba`, or `refine_tree_local_mm_ba`). It is therefore an
   **unsupervised geometric objective given `z`**.
2. **End-to-end learning (`train_model.py:hierarchical_loss_from_logits` or `run_experiment.py`):**
   features `z = encoder(x)` depend on network weights, and losses are minimized by gradient descent
   (`Adam`) through Cholesky (`evaluate_tree` is differentiable w.r.t. `z` and `cond`). Clean labels
   are never used for checkpoint selection or model training in `run_experiment.py` (only the
   corrupted training labels `y_noisy` and geometry on `x_train`).

## 2. Local objective `L_v(Q)`

`local_node_objective(z, pi_parent, Q, eps, label_cost, t_min)` returns scalar tensor

```
L_v(Q) = active * ( Lambda_v(Q) + sum_{j=1}^{K_v} p_{j|v}(Q) * R_j(Q) ),
Q = cond[v] (shape (m, K_v)), pi_parent = pi_v (shape (m,)), t_c(Q) = sum_i pi_v(i) Q[i, j],
S_j(Q) = (1 / max(t_j, t_min)) sum_i pi_v(i) Q[i, j] * z_{:, i} z_{:, i}^T,
R_j(Q) = 0.5 logdet(I_d + (d/eps^2) S_j(Q))    (0 when t_j <= t_min),
p_{j|v}(Q) = t_j / max(t_v, t_min)             (0 vector on empty nodes),
Lambda_v(Q) =  H(p_{.|v}) - (1/max(t_v,t_min)) sum_i pi_v(i) H(Q[i, :])   if label_cost == "soft",
            =  H(p_{.|v})                                                if label_cost == "hard",
            =  0                                                         if label_cost == "none".
```
(all multiplied by `active = 1[t_v > t_min]`).

**When does `L_v(Q)` equal the subtree code `subtree_code[v]`?**
`L_v` evaluates `R_j` directly on the **direct children `ch_j` of `v`** (`sum_j p_{j|v} R_{ch_j}`)
and computes `Lambda_v` on `pi_v`, without multiplying `Lambda_v` by `P_v = t_v/m`.
Compare with the subtree code of `theory.md`: `Z_v = Lambda_v + sum_j p_{j|v} Z_{ch_j}` where
`Z_{ch}` recursively includes `Lambda` of deeper internal nodes and rates of leaves at depth below `v`.
Therefore:

- If **every child `ch` of `v` is a leaf**, then `Z_{ch} = R_{ch}` and `Z_v` from `evaluate_tree`
  equals `L_v(Q)` exactly (`local_node_objective` matches `stats.subtree_code[v]`).
- If `v` has **internal children** (e.g. `root` of a 2-level hierarchy with internal coarse children),
  `sum_j p_{j|v} R_j` substitutes one-step rate `R_{ch}` for multi-level `Z_{ch}` (`Z_{ch}` includes
  `Lambda_{ch}` and lower `R_l` weights), so `L_v` is a **local proxy** for `v`'s subtree code.
- Even when children of `v` are leaves, `P_v = t_v/m` weighting of `Lambda_v` in global code length
  differs from the local coefficient `1` on `Lambda_v` in `L_v` (global `Lambda` term is `P_v Lambda_v`).

**Monotonicity rule (critical to state honestly):**
- `optimize_cond_mm_ba` returns `NodeOptResult.objective_history` = `[L(Q^(0)), ..., L(Q^(T))]` which is
  **always non-increasing** (proven below in Section 3).
- `refine_tree_local_mm_ba` (`local_histories`) guarantees each per-node `objective_history` is
  non-increasing. Global `sweep_code_lengths` (evaluated with `label_cost` passed to `refine_tree_local_mm_ba`)
  is **recorded for inspection and is NOT guaranteed to decrease**: children of refined nodes are not always
  leaves, local `Lambda` is unweighted by `P_v`, and after changing `cond` at `v`, propagated memberships
  `pi_w` of *descendant* nodes `w` change, altering their `pi_w`, `t_w`, `R_w`, and `Lambda_w`.
  (Example observed in `fixed-z` with `refine_root=False` on `within_superclass`: per-node local histories
  decreased, yet global `code_length` went `27.99 -> 28.71` while `info_cost` went `2.11 -> 1.97`.)

**Sign convention of `Lambda` — understand before optimizing.**
`Lambda_v = H(p_{.|v}) - E_w H(Q[i, :]) = mean_w KL(Q[i] || p_{.|v}) = I(C ; i)` (under fixed `pi_v`).
So minimizing `+Lambda_v` in `L_v` **penalizes dependence of routing `Q[i, :]` on the sample index `i`**:

| Local `Q` rows on 2 children | `p_{.|v}` | `H(p)` | `mean H(Q)` | `Lambda_v = I(C; i)` |
|---|---|---|---|---|
| Every row uniform `[0.5, 0.5]` | `[0.5, 0.5]` | `0.6931` | `0.6931` | **`0`** |
| Half rows `[1, 0]`, half `[0, 1]` | `[0.5, 0.5]` | `0.6931` | `0` | **`0.6931`** |

`Lambda_v` is minimized (`0`) by *constant* routing independent of `i` (and equals marginal entropy
`H(p)` on one-hot routing rows). Thus `"soft"` is a mutual-information penalty (information bottleneck
on routes given sample index), NOT a standard entropy-bonus encouraging uniform `Q[i]` rows!
Why does `fixed-z` improve subspace clusters anyway? Because `Lambda_v` is only one additive part of `L_v`
alongside `Rc(Q) = sum_j p_{j|v} R_j(Q)`. On points lying on low-rank fine subspaces inside a coarse
plane (`fine_scale=1.5` vs `parent_spread=0.4` in `fixed-z`), concentrating mass on leaves aligned with
coherent low-dimensional directions makes `R_j` of those weighted second moments small relative to `R_v`,
and the geometric gain `DeltaR` outweighs the `Lambda` cost at well-chosen `eps`. On noise modes where
`R_root - Rc` is small relative to `Lambda` (e.g. large `eps`, Section 6), `+Lambda` dominates and
encourages diffuse routing.

Similarly `label_cost="hard"` puts `H(p_{.|v})` in `L_v`, which is **concave** (not convex) in `Q` for
fixed `pi_v` (see `theory.md` eq. (9) discussion). The optimizer never assumes `Lambda` is concave or convex:
it uses the exact gradient `grad_Q L_v` computed by `torch.autograd.grad` inside `torch.enable_grad()`
and certifies monotonicity by direct function evaluation + backtracking.

## 3. `optimize_cond_mm_ba`: KL-proximal (exponentiated-gradient / Blahut-Arimoto-type) surrogate with exact safeguarding

Why named MM/BA? Classical Blahut-Arimoto for rate-distortion / mutual information optimizes
`I(X; Y) + ...` via multiplicative `exp(-beta d(x, y))` fixed-point updates that majorize mutual
information (`-sum q log sum ...` via log-sum-exp / Jensen majorization). Here we use a generalized
MM / exponentiated-gradient framework that works for all three `label_cost` choices without hand-derived
`Lambda` gradients:

1. **Initialization (`Q^(0)`):**
   - If `cond_init` is `None`, start from `weighted_kmeans_cond(z, pi_parent, K, ...)` (weighted
     k-means++ + weighted Lloyd iterations on active points `weights > t_min`, soft assignments
     `softmax(-d^2 / tau)` with `tau` = mean squared distance on active points, clamped `>= 1e-6`).
   - Else `q0 = cond_init.detach().clone()` (shape `(m, K_v)` checked explicitly).
   - Blend with uniform: `q0 <- (1 - uniform_mix) * q0 + uniform_mix / K` (`uniform_mix = 1e-3` default),
     then renormalize each row `q0[i] /= sum_c q0[i, c]`.
   - **Detail on `history[0]`:** `Q^(0)` stored in `objective_history[0]` is this **post-mix** iterate
     (`cur_l = L(q)` after mixing). That is why `history[-1] == L(returned cond)` holds to the last bit.

2. **Iteration `k = 0, 1, ...` up to `n_iters`:**
   - Compute gradient `g` of exact `L_v` at detached `qg = q.requires_grad_(True)` via:
     `lg = _loss_tensor(qg)` inside `with torch.enable_grad():` and `torch.autograd.grad(lg, qg)[0]`
     (never hand-code `logdet` derivatives and never `deepcopy` trees holding grad tensors).
   - Normalize gradient scale: `g_norm = g / (g.abs().max() + 1e-12)` so entries lie in `[-1, 1]`
     (`g_norm` is translation-invariant across each row's constant shift since softmax is shift-invariant).
   - Backtracking line search with step size `step` starting at `eta_work` (initial `eta0`, default `10.0`;
     adapted across accepted steps):
     For each backtrack (up to `max_backtracks = 20`):
     ```
     base_q  = q.clamp_min(q_floor);  base_q /= base_q.sum(-1, keepdim=True)   (q_floor default 1e-6)
     logits  = log(base_q) - step * g_norm
     logits  = logits - logits.max(-1, keepdim=True)
     q_new   = exp(logits).clamp_min(q_floor);  q_new /= q_new.sum(-1, keepdim=True)
     L_new   = L_v(q_new)   (evaluated under torch.no_grad())
     ```
     Accept `q_new` iff `L_new <= cur_l` (exact floating comparison `l_new <= cur_l`, no positive slack).
     On acceptance: set `q = q_new.detach()`, `cur_l = l_new`, append `cur_l` to `history`, and grow
     step for next outer iteration `eta_work = min(max(step * 2.0, 1e-4), 1e4)`. On failure to accept
     within `max_backtracks`: break outer loop immediately.
   - Early stopping: if `cur_l_before - cur_l <= 1e-12 * (1 + abs(history[0]))`, break.

**Why `objective_history` is provably non-increasing:**
`cur_l` is initialized to `float(L(Q^(0)).item())`. In every outer iteration we only update
`cur_l <- l_new` inside the branch `if l_new <= cur_l`. Every appended element is a previously verified
`cur_l` value. The final line sets `history[-1]` to `L(q)` recomputed on the final `q`; since `history[-1]`
was that same `L(q)` value from the last accepted step (and `q` was unchanged after acceptance), it
equals the last element. Thus `h[t+1] <= h[t]` for all `t` (within at most `~1e-12` rounding on the last
recomputed element — tests use `b <= a + 1e-9` for tolerance and also direct float checks).

**Why `q_floor` and `uniform_mix` matter:**
Multiplicative updates `Q_new[i] ~ Q[i] * exp(...)` cannot revive an exact `0` entry (log `0` = `-inf`).
`uniform_mix = 1e-3` keeps initial rows strictly interior (`>= uniform_mix/K`), and `q_floor = 1e-6`
prevents entries from decaying to exact zero before renormalization. Consequence: returned `Q` rows are
strictly positive (`>= ~1e-6`), never exact hard 0/1 — good for avoiding collapse, but meaning argmax
prediction is needed to get hard assignments and `Lambda` is never *exactly* `H(p)` after mixing.

**Practical hyperparameter lessons (measured, see `experiments.md`):**
- `eta0 = 1.0` barely moved smoothed one-hot `cond` from labels (`max |Q_new - Q_old|` around `0.018`
  on `d=40` geometric data): logdet rates are O(`10–60`) nats and gradients after normalization needed
  larger `eta`. Default `eta0 = 10.0` with doubling after successes (`eta_work` up to `1e4`) fixed this.
- Warm starting with `cond_from_labels(root, y_noisy, smoothing=0.05)` is much better than `smoothing=0.0`
  (`smoothing=0` on hard labels + pure `-G` optimization collapsed clusters from one-hot init).
- Local optimization slightly perturbs clean labels when started from clean labels: e.g. clean `1.000` fine
  ACC can drift to `~0.94–0.997` when pushing pure geometry — fixed-`Z` refinement is geometric, not label-CE.

## 4. Weighted k-means initialization (`weighted_kmeans_cond`)

Input `z` `(d, m)`, nonnegative weights `w` `(m,)`, cluster count `k`:
- Active points = indices with `w_i > t_min` (default `1e-10`). If none exist, returns uniform `1/k` `(m, k)`.
- Weighted k-means++ seeding using its own `torch.Generator(device="cpu")` (`seed`) — never global RNG:
  first center chosen from distribution proportional to `w_sub` among active points; subsequent centers
  with probability proportional to `w_sub[i] * min_c ||x_i - center_c||^2` (fallback to `p_init` if sum `<= 1e-30`).
- `n_kmeans_iters = 12` weighted Lloyd steps: each center updates to `sum_{i in C_j} w_i z_i / sum_{i in C_j} w_i`
  (skips clusters that become empty). Distance `cdist` on rows of `x = z[:, idx].T` (so `z` `(d, m)` -> `z.T` `(m, d)`).
- Output soft `cond` = `softmax(-cdist(z.T, centers)^2 / tau, dim=-1)` where `tau` is `temperature` if given
  else mean squared distance of active points to centers (`tau` clamped `>= 1e-6`).
- Note: k-means assumes roughly Euclidean, centroid-clustered points. Zero-mean subspaces all share centroid
  `0` — for zero-mean nested planes use label warm start (`cond_from_labels`) or coarse mean-shifted geometry
  (`make_affine_nested` in `subspace_sim.py`), not blind Euclidean k-means (see `experiments.md`).

## 5. Structural moves: exact split/merge delta and acceptance rules

Global objective is always `code_len_root` (`code_length` of `evaluate_tree` with fixed `z`, fixed
`pi_root = 1`, chosen `label_cost`), equivalently maximize net gain `G = R_root - code_len_root`
(since `pi_root = 1` fixed, `R_root = stats.r_root` depends only on `z` and `eps` and is **invariant**
under all topology changes of the tree below root!). Therefore

*(Option B note.)* By default (`intermediate_rate_weight=0.0`, `info_cost_weight=1.0`) all split/merge
functions evaluate this mainline A `code_length` and maximize mainline A gain `G`. All of `try_split_leaf`,
`try_merge_to_leaf`, `top_down_split`, and `bottom_up_merge` accept optional `intermediate_rate_weight` and
`info_cost_weight` arguments and thread them into **both** the `before` and `after` `evaluate_tree` calls, so the
guarantees `accepted => code_after < code_before - accept_tol` and `not accepted => exact restore of tree and
cond` hold verbatim for whichever `code_length` objective was selected — **but the closed-form merge identity
`P_target * (R_target - Z_target_old)` below only applies to mainline A (`alpha = 0`, `beta = 1`)**, because
merging changes which internal nodes exist (`inter_rate_sum` gains/loses their `P_w R_w` terms).

```
G(after) - G(before) = -( code_length(after) - code_length(before) )    (exactly).
```

### 5.1 Merging internal node `target` to a single leaf (`try_merge_to_leaf` / `merge_node_to_leaf`)

`merge_node_to_leaf(target, cond)` sets `target.children = []`, keeps `target.label` unchanged, and removes
`target` plus all detached descendant nodes from `cond` if `cond` dict supplied (returns list of detached
non-target descendant nodes). `try_merge_to_leaf` snapshots `n.children` for every node in `iter_nodes(target)`
and snapshots `dict(cond)` before mutating.

**Exact merge delta identity (`label_cost` and `pi_target` unchanged above `target`).**
Suppose `cond` above `target` is unchanged so `pi_target` (`membership[target]`) is unchanged. For any
`w` in subtree of `target`, its membership `pi_w` propagated down subtree(`target`) from `pi_target` depends
only on `pi_target` and descendant `cond` entries (all unchanged until `target` becomes a leaf!). Thus for
every `l in Leaves(target)` and `w in Int(target)` its global mass fraction satisfies `P_l` (global) =
`P_target * (P_l / P_target)` and summing `P_l R_l` and `P_w Lambda_w` over `l in Leaves(target)`, `w in Int(target)`
equals `P_target * Z_target_local` where `Z_target_local = stats.subtree_code[target]` (because local
normalization divides masses `t_w` by `t_target` and `P_target * (t_w/t_target) = t_w/m = P_w`). After merging,
`target` is a leaf with rate `R_target` (`stats.rate[target]` — unchanged because `pi_target` and `z` are
unchanged!), `Lambda_target` disappears (`0` on leaves), and its contribution becomes `P_target * R_target`.
Leaves outside `subtree(target)` have identical `pi_l` and `R_l`. Consequently:

```
code_len_root(after) - code_len_root(before) = P_target * ( R_target - Z_target_old )
     where P_target = st_before.prob[target], Z_target_old = st_before.subtree_code[target].
```

Verified numerically to `~1e-15` across `label_cost` in `{"soft", "hard", "none"}`.
- Interpretation: merging is beneficial (`code` drops) iff `Z_target_old` (the local subtree code per unit
  mass routed to `target` — weighted internal `Lambda` plus leaf rates under local subtree fractions) is
  **larger** than the single node rate `R_target`. Equivalently collapsing subtree `target` into one leaf
  saves `P_target * (Z_target_old - R_target)` nats per sample globally.
- Acceptance in code: accept iff `c_after < c_before - accept_tol` (`accept_tol = 1e-9` default). Note
  `code_after` in returned `MoveResult` equals `float(st_after.code_length.item())` when accepted (and equals
  `code_before` — **identical** to fresh `evaluate_tree` `< 1e-10` — when rejected or accepted, because
  `code_after` is literally read off `st_after` and rejection reverts everything).
- On rejection, restores every `children` list from `saved_children`, `cond.clear()`, `cond.update(saved_cond)`,
  and returns `MoveResult` with `accepted=False`, `code_before == code_after`, `gain_before == gain_after`.

`bottom_up_merge` repeatedly visits `postorder_internal(root)` (skips nodes already collapsed into an
ancestor leaf via `current_internals = set(internal_nodes(root))` refresh after each accepted merge, plus
`u.is_leaf` guard) until a full pass makes 0 merges or `max_merges` accepted merges is reached. Since every
accepted merge strictly drops `code_length` by `> accept_tol` and there are finitely many tree topologies on
finite nodes, it always terminates.

### 5.2 Splitting leaf `target` into `num_children` leaves (`try_split_leaf` / `split_leaf_node`)

`split_leaf_node(target, num_children, labels=None)` requires `target.is_leaf` else `ValueError`.
If integer `k`: creates `k` fresh `TreeNode(f"{target.name}/c{j}", label=labels[j] if labels else None)`;
note default new child labels are `None` (`label_cost` loss itself uses `pi` and `cond` and does not read
`.label`, **but** `leaf_label_probabilities`/`cond_from_labels`/`leaf_class_ids` require every leaf `.label`
to be a valid integer — so pass explicit integer `labels` when you need leaf class probabilities or `cond_from_labels`
after splitting!). `target.label` on the now-internal node is left untouched (`cond_from_labels` ignores
internal `.label`s and reads `leaf_nodes(ch)` labels). `split_leaf_node` also accepts an explicit list of
pre-built `TreeNode` children.

What `try_split_leaf` does:
1. Checks `target` is present in `root` (`iter_nodes(root)`) and `target.is_leaf` (`ValueError` otherwise).
2. Evaluates `st_before`; if `target` mass `t_target = sum(pi_target) <= min_mass` (`1e-6` default) rejects immediately.
3. Computes `q0 = weighted_kmeans_cond(z, pi_target, num_children, temperature=temperature, seed=seed)`
   (k-means with weights = fixed `pi_target` of leaf `target`) and optionally refines `cond[target]` via
   `optimize_cond_mm_ba(..., cond_init=q0, label_cost=label_cost, n_iters=mm_iters)` with local objective on
   `pi_target` over the new children (note `optimize_cond_mm_ba` inside `try_split_leaf` uses its own default
   `eta0=10.0`).
4. Mutates `target.children`, sets `cond[target] = cond_target`, evaluates full tree `st_after`.
   **Why `pi_target` and all nodes above `target` are unchanged:** `pi_target` came from `cond` of ancestors of
   `target`, none of which was touched! And since new children are leaves (`Z_{ch} = R_{ch}` and `Lambda` on
   them = `0`), after split `target`'s subtree code is `Lambda_{target} + sum_{j} p_{ch_j|target} R_{ch_j}`.
   All leaves outside `target` and all internal `Lambda` outside `target` unchanged (`pi_v` unchanged outside
   `subtree(target)`). Therefore the exact global delta is

   ```
   code_len_root(after) - code_len_root(before) = P_target * ( Lambda_target(Q_target) + sum_j p_{j|target} R_{ch_j}(Q_target) - R_target )
   = P_target * ( Z_target_local_new - R_target )
   = P_target * ( L_local(target) - R_target ).
   ```

   A split lowers `code_len_root` iff it converts a group's coding cost per unit of `pi_target` from `R_target`
   (one plane rate for all of `pi_target`) to its local fine-partition cost (`Rc_local + Lambda_local`)!
   This is why `G` splits less (or not at all) when `Lambda_local` exceeds `DeltaR_target = R_target - sum_j p_j R_{ch_j}`
   (high `Lambda` penalty can prevent a geometrically useful split -> split/merge is coupled to `label_cost` and `eps`!).
5. Accepts iff `c_after < c_before - accept_tol`. On reject restores `target.children = saved_children`
   (the original empty `[]` list) and restores/pops `cond[target]` to `old_cond_val` (`had_cond_key` preserved).
   Since `split_leaf_node` added fresh `TreeNode`s only as children of `target` and they are dropped on revert,
   external references to `root` and all original nodes are preserved.

`top_down_split` greedily loops passes over current `leaf_nodes(root)` while `depth < max_depth`
(node `d` with `d >= max_depth` skipped so new leaves have depth `<= max_depth`), using seeds
`seed + 1009 * len(moves)` (`mm_iters`, `num_children` branching, `min_mass`), stopping after a pass
with 0 accepted splits or `max_splits` total accepted splits.

## 6. End-to-end differentiable objective on learned `Z`

`train_model.py:hierarchical_loss_from_logits(z, root_logits_list, tree_root, eps=0.5, label_cost="soft")`:
- Input `z` `(d_feat, m)` (note: `hierarchical_loss_from_logits` keys `root_logits_list` by **internal
  `TreeNode` objects**, mapping to `(batch_size, len(v.children))` logits). It computes `cond[v] = softmax(logits, dim=-1)` (row-stochastic).
- Calls `evaluate_tree` and returns `(loss, info_dict)` with `loss = st.code_length - st.r_root = -G` and
  `info` containing `"code_length"`, `"r_root"`, `"gain"`, `"cond"`, `"stats"`.
- **Permutation symmetry warning (crucial, learned from testing):** minimizing `loss = -G = st.code_length - st.r_root`
  alone on router logits is **completely invariant to permuting leaf labels**! Compression geometry will often
  find clean subspace clusters (label-free `kmeans_labels` on `Z` gets high ACC/NMI/ARI), but the `.label` attached
  to each leaf by the router is **unanchored** (argmax of leaf label probs then sits at permutation-unanchored
  class IDs, possibly near chance in label-aligned accuracy).
- How to anchor the permutation: add a label cross-entropy term on leaf probabilities computed from
  memberships (`leaf_probs_from_membership(st.membership, root, K)` gives `(m, K)` with column `k` = total
  membership of leaves with `.label == k`, row-normalized):
  ```
  lp = leaf_probs_from_membership(st.membership, root, K)     # (m, K), rows sum to 1
  L_total = w_code * (st.code_length - st.r_root) + w_ce * F.nll_loss(lp.clamp_min(1e-12).log(), y_target)
  ```
  For `label_ce` pure baseline: `F.cross_entropy(clf(z.T), y_noisy)` (no compression term).
  In `run_experiment.py` `*_ce` arms use `w_code = 1`, `w_ce = args.ce_weight` (`--ce-weight` default `2.0`),
  corrupting ONLY training labels `yn` via `corrupt_labels` while holding out a clean test set for label-free
  k-means evaluation (`kmeans_labels(zte.T, k=kf_total)` + Hungarian `partition_metrics`).
- Implementation gotchas to respect:
  - `z` is `(d, m)` columns for `evaluate_tree`/`MLPEncoder`/`ConvEncoder`/`coding_rates`; `z.T` is `(m, d)`
    rows for `nn.Linear` heads and `F.cross_entropy` / `F.nll_loss`.
  - Inside `torch.no_grad()` you cannot compute loss with gradients; run `evaluate_tree` under grad for training
    and only inference under `torch.no_grad()`. For probes/clustering inference use `torch.no_grad()` then
    run pure-PyTorch `kmeans_labels` on `zte.T.detach()`.
  - Cholesky `torch.linalg.cholesky(I + a Sigma)` needs SPD: `coding_rate_from_covariance` forms `I_d + a Sigma`
    (eigenvalues `>= 1` whenever `Sigma` is PSD, i.e. weights `>= 0`), so Cholesky never blows up on rank-deficient
    features even at tiny `eps`. Under `float32`, Cholesky backward on near-degenerate `Sigma` can be noisy —
    use float64 when testing analytic identities to `1e-10` (CPU).


## 7. Option B (experimental) and global guard switches: exact guarantees and where proposals mismatch

**Mainline A defaults (nothing changes unless you opt in).**
`refine_tree_local_mm_ba(..., intermediate_rate_weight=0.0, info_cost_weight=1.0, global_guard=False)` is the
original mainline A local refinement. Passing `intermediate_rate_weight=alpha` or `info_cost_weight=beta`
to `refine_tree_local_mm_ba` changes **only two things**:

1. the weights passed to `evaluate_tree` when recording `sweep_code_lengths` (and initial code length), and
2. **only when `global_guard=True`**, the guard test that decides whether a proposed node update is kept.

It does **not** change the local proposals themselves: for each internal node `v` in pre-order, `refine_tree_local_mm_ba`
still freezes `pi_v` from current `cond`, and still calls `optimize_cond_mm_ba(z, pi_v, K_v, cond_init=cond[v], label_cost=label_cost, ...)`
minimizing `local_node_objective(z, pi_v, Q)` on **direct children of `v`** — a function of `(z, pi_v, label_cost)`
alone, independent of `intermediate_rate_weight` and `info_cost_weight`. Therefore:

- Every list `h` in `TreeOptResult.local_histories` is **non-increasing** (`b <= a + 1e-9` checked in tests) regardless
  of `alpha`, `beta`, or `global_guard`, because each local step is safeguarded inside `optimize_cond_mm_ba`.
- With default `global_guard=False`, `sweep_code_lengths` has length `1 + n_sweeps` (initial plus one entry after each
  sweep, evaluated at `label_cost` and `(alpha, beta)` passed in) and is **not guaranteed to be non-increasing**.
- With `global_guard=True`, before installing node `v`'s candidate `res.cond` the code computes global `c_g_old` with
  the active `(label_cost, alpha, beta)`, then computes `c_g_new` after `cond_w[v] = res.cond`; it keeps the update iff
  `c_g_new <= c_g_old + 1e-12`, otherwise restores the previous `cond_w[v]` (or removes the key if previously absent)
  and increments `TreeOptResult.global_guard_rejections` by `1`. Consequently `sweep_code_lengths` IS non-increasing
  (up to floating-point accumulation of `1e-12` per node) and `sweep_code_lengths[-1]` equals fresh
  `evaluate_tree(..., label_cost, alpha, beta).code_length` to `< 1e-9`. Input `cond` tensors are cloned at entry and
  never mutated in place.

**Why global `code_length` guards can reject good local proposals (and why B behaves differently from A here).**
Two exact mismatches exist between `L_v(Q)` optimized by `refine_tree_local_mm_ba` and global `code_length`:

1. **Direct-child rates `R_c` vs recursive leaf rates `R_l`.** `L_root(Q)` on a 2-level tree (`root -> coarse c -> fine l`)
   minimizes `Lambda_root(Q) + sum_c p_{c|root}(Q) * R_c(Q)` — coding rates `R_c` of its **direct children `c` (the coarse
   groups)**. By contrast mainline A's global `code_length` recurses through `Z_c = Lambda_c + sum_{l} p_{l|c} R_l` and
   expands to `leaf_rate_sum` (`sum_l P_l R_l` on **fine leaves**) + `label_cost_sum`, containing **no** `P_c R_c` term
   (`theory.md` eq. (10d)).
2. **Unweighted local `Lambda_v` vs `P_v`-weighted global `Lambda_v`.** `L_v` puts weight `1` on `Lambda_v`, while global
   `code_length` puts weight `P_v` on `Lambda_v` (so on non-root internal `v` with `P_v < 1` a local step can lower `L_v`
   while raising `P_v Lambda_v + sum_{l} P_l R_l`).

On a 2-level tree, B's global `code_length` at `alpha > 0` contains `+alpha * inter_rate_sum = +alpha * sum_c P_c R_c`,
which **is** the coarse-rate sum that `root`'s local `L_root(Q)` tries to reduce (`L_root` uses `p_{c|root} = P_c` since
`P_root = 1`). For local coarse-node updates (`v = c`, `pi_c` fixed, only leaves `l` below `c` change membership weights
within `c`), `pi_c` does not change, so `P_c R_c` is unchanged by local `cond[c]` proposals (`d(inter_rate_sum) = 0`) and
guard A and guard B agree on those leaf-level proposals (`dB_CL = dA_CL`) given the same starting `cond`.

This creates a sharp difference at **non-root proposals after `root` updates**: on 2-level trees `guardA` and `guardB` only
differ on proposals that change `pi_w` of non-root internal nodes `w` (primarily `cond[root]` on 2-level trees — changes
to `cond[root]` alter `pi_c` and hence `pi_l` through `propagate_pi`). Once one guard accepts a `cond[root]` update and the
other rejects it, the two arms' `cond` states diverge, so later local proposals are computed on **different states** (only
proposals while their states are still equal are literally identical). Measurements for fixed-Z global guards and for
end-to-end training with B's `code_length` are in `experiments.md` ("Mainline A vs option B") — do not assume B's guard or
B's gradient loss helps in general; whether accepting more `cond[root]` moves helps depends on whether `yn`'s coarse routing
is clean (`within_superclass`) or noisy (`clean` labels that already separate all fine classes).

`hierarchical_loss_from_logits(z, logits, tree_root, eps=0.5, label_cost="soft", *, intermediate_rate_weight=0.0, info_cost_weight=1.0)`
passes both weights straight to `evaluate_tree` (all keyword-only) and returns `loss = st.code_length - st.r_root` with
`info["stats"]` holding `st` for the chosen weights (`info["cond"]` is the softmax `cond` actually used). Gradients flow
through `code_length` (both `leaf_rate_sum` and `alpha * inter_rate_sum` and `beta * label_cost_sum`) and through `r_root`;
in `evaluate_tree` `subtree_code` and `gain` stay differentiable as well (`gain` property = `r_root - code_length`).
