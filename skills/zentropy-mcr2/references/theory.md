# Theory: soft nested partitions, coding rates, and code-length gain G

This file proves the identities implemented in `scripts/coding_rate.py` and
`scripts/hierarchy.py`. All logarithms are natural (`nats`, i.e. `k_B = 1`).

## 1. Objects, shapes, and invariants

| Symbol | Code object | Shape / type | Meaning |
|---|---|---|---|
| `Z` | `z` | tensor `(d, m)` | Features: `d` coordinates in rows, `m` samples in **columns** |
| `v` | `TreeNode` | tree node with `children` | A node of the fixed rooted hierarchy; `v.is_leaf` iff `children == []` |
| `pi_v` | `stats.membership[v]` | `(m,)` | Soft membership weight of node `v` on sample columns `i` |
| `cond[v]` | `cond[v]` | `(m, K_v)` with `K_v = len(v.children)` | Conditional route probabilities `pi_{c|v}(i) = cond[v][i, j]` for child `v.children[j]` |
| `t_v` | `stats.mass[v]` | scalar `>= 0` | Total mass `t_v = sum_i pi_v(i)` (`tr(Pi_v)` in operator notation) |
| `P_v` | `stats.prob[v]` | scalar in `[0, 1]` | Global node mass fraction `P_v = t_v / m` |
| `p_{c|v}` | `stats.p_child[v]` | `(K_v,)` | Aggregate child fraction `p_{c|v} = t_c / t_v` (with denominator `t_v.clamp_min(t_min)`) |

**Fixed root mass.** Root `Pi_root` is fixed to identity (`pi_root(i) = 1` for every
sample `i`), so `t_root = m` and `P_root = 1`. No `m x m` matrix `Pi_v` is ever
allocated.

**Nesting / path-product law.** `propagate_pi` computes, for `ch = v.children[j]`,
`pi_{ch} = pi_v * cond[v][:, j]`. Therefore, whenever `cond[v]` is row-stochastic
(`sum_j cond[v][i, j] = 1`, nonneg entries), for every sample `i`:

```
sum_{ch in children(v)} pi_ch(i) = pi_v(i) * sum_j cond[v][i, j] = pi_v(i).       (1)
```

Summing (1) over `i` gives `sum_{ch} t_{ch} = t_v` and hence `sum_{ch} P_{ch} = P_v`
whenever `t_v > 0` (globally `sum_{non-root u} P_u = sum_{depth-1} P_{child} = ...` by
telescoping: for every node `v`, `sum_{c in children(v)} P_c = P_v`). Induction down
the tree gives `sum_{l in leaves} pi_l(i) = pi_root(i) = 1` and
`sum_{l in leaves} P_l = 1`. Operator form with `Pi_v = diag(pi_v)`:
`Pi_{ch} = Pi_v * diag(cond[v][:, j])`, so `Pi_l = Pi_root * diag(product along path pi_{.|v})`,
which is why soft nested `Pi` are **soft, nested** partitions: `Pi_a Pi_b = Pi_b` for
ancestor `b` of `a` in the hard case, and soft leaf weights are products along root-to-leaf paths.

**Leaf class marginals.** `leaf_label_probabilities` sums `pi_l(i)` over leaves with
`l.label == k` to give `probs[i, k]` of shape `(m, num_classes)`; when `sum_l pi_l(i) = 1`
its rows sum to 1. Leaves must carry integer `.label` values in `[0, num_classes)` (summed via `index_add`; `cond_from_labels` additionally requires every leaf `.label` unique).

## 2. Per-node coding rate `R_v`

For node `v` with mass `t_v` and `t_min` (default `1e-12`, always `t_min > 0`):

```
t_s = max(t_v, t_min),
S_v = (1 / t_s) * sum_{i=1}^m pi_v(i) * z_{:, i} z_{:, i}^T       (symmetrized M M^T average)
```

`S_v` is **uncentered** (`mcr2` uses `W W^T` without subtracting cluster means). Let
resolution parameter be `eps > 0` and `a = d / eps^2`. Define

```
R_v = 0.5 * logdet(I_d + a * S_v) = sum_j log L_{jj},   where (I_d + a S_v) = L L^T.   (2)
```

For `t_v <= t_min` the code sets `R_v = 0` via `torch.where`. Because `a > 0` and `S_v`
is symmetric positive semi-definite (`S_v = Z diag(pi_v) Z^T / t_s` with `pi_v >= 0`),
`I_d + a S_v >= I_d` is strictly positive definite, so Cholesky exists on every
nonzero scale and never forms an `m x m` Gram matrix (cost `O(B d^2 m)` for `B` nodes).
Rate is measured in nats. Note also `logdet(I + A B) = logdet(I + B A)` (`d x d` vs
`m x m` Sylvester identity) explains why Cholesky of a `d x d` matrix equals
`0.5 logdet` of `I + a S_v` without building `m x m` matrices.

## 3. Label-information cost `Lambda_v` (internal nodes only)

At internal node `v` (skipped on leaves, where `Lambda_v = 0` in `lambda_info`), with
`w_{i|v} = pi_v(i) / max(t_v, t_min)` and aggregate child probability vector
`p_{.|v}` with `p_{c|v} = t_c / max(t_v, t_min)`:

- `label_cost="soft"` (default):
  `Lambda_v = H(p_{.|v}) - sum_i w_{i|v} * H(cond[v][i, :])`
  where `H(q) = -sum_k q_k log q_k`.
- `label_cost="hard"`: `Lambda_v = H(p_{.|v})` (marginal child entropy only; equals
  `soft` on one-hot `cond[v]` rows, since then `H(cond[v][i, :]) = 0`).
- `label_cost="none"`: `Lambda_v = 0` (pure MCR2 coding-rate compression).

For `t_v <= t_min` (`node_label_stats`) `Lambda_v`, `p_child`, and `H(p)` are all set
to `0` so an empty node contributes exactly `0`.

## 4. Code length recursion, P1 identity, and the three forms of G

The local subtree code length `Z_v` (stored in `stats.subtree_code[v]`) is:

- Leaf `l`: `Z_l = R_l`.
- Internal `v`: `Z_v = Lambda_v + sum_{c in children(v)} p_{c|v} * Z_c` (multiplied by
  `1` when `t_v > t_min`, else `0`).

**Theorem P1 (recursion = expansion, `code_len_root = Rc + info_cost`).**
Let `cond[v]` be row-stochastic for every internal `v`, `pi_root = 1`, and all internal
nodes have `t_v > t_min`. Then

```
Z_root = sum_{l in leaves} P_l * R_l  +  sum_{u internal} P_u * Lambda_u
       = leaf_rate_sum (Rc) + label_cost_sum (info_cost)                            (3)
       = code_length (stats.code_length).
```

*Proof.* We prove the stronger statement for every node `u` by induction on subtree height:
`t_u Z_u = sum_{l in Leaves(u)} t_l R_l + sum_{w in Int(u)} t_w Lambda_w`,
where `Leaves(u)` are leaves below `u` and `Int(u)` are internal nodes inside `u` (`u` itself included).
- Base case (`u = l` leaf): LHS `t_l R_l`, RHS `t_l R_l + 0`.
- Inductive step: for internal `u`, since `t_{ch} = t_u * p_{ch|u}` by definition `p_{ch|u} = t_{ch}/t_u`
  and `sum_ch t_ch = t_u` (row-stochasticity, eq. (1)),
  ```
  t_u Z_u = t_u Lambda_u + sum_{ch} t_u p_{ch|u} Z_{ch}
          = t_u Lambda_u + sum_{ch} t_{ch} Z_{ch}
          = t_u Lambda_u + sum_{ch} ( sum_{l in Leaves(ch)} t_l R_l + sum_{w in Int(ch)} t_w Lambda_w )
          = sum_{l in Leaves(u)} t_l R_l + sum_{w in Int(u)} t_w Lambda_w.
  ```
  The two unions partition `Leaves(u)` and `Int(u) \ {u}` cleanly because children subtrees
  are disjoint. Apply `u = root`, `t_root = m` (`P_root = 1`) and divide by `m`: (3) follows. QED

This is a **disjoint-additivity** statement, not an approximation: leaf codes are counted once
under their own leaves, and each internal node's route cost `Lambda_u` is weighted by its own
global mass fraction `P_u` (its arrival mass fraction).

**Net gain `G` (three equivalent forms).**
Define coding-rate drop (at internal `v`) `DeltaR_v = R_v - sum_{c} p_{c|v} R_c` (`stats.delta_rate[v]`,
zero on leaves). Then

```
G = R_root - code_len_root = R_root - (Rc + info_cost) = sum_{v internal} P_v * (DeltaR_v - Lambda_v).   (4)
```

*Proof.* Since `P_v p_{c|v} = (t_v/m)*(t_c/t_v) = t_c/m = P_c` and `P_root = 1`,
```
sum_{v internal} P_v * DeltaR_v
  = sum_{v internal} P_v R_v - sum_{v internal} sum_{c in ch(v)} P_c R_c
  = sum_{v internal} P_v R_v - sum_{u != root} P_u R_u
  = P_root R_root - sum_{l in leaves} P_l R_l = R_root - Rc.
```
Subtracting `info_cost = sum_{v internal} P_v Lambda_v` gives (4). QED

Childless tree (`root` is a single leaf) gives `code_length = R_root` so `G = 0`.

**Subtree local-normalization identity.** For a subtree `u` with `t_u > t_min`, normalize its
membership to `pi_u^{loc}(i) = pi_u(i) / t_u` on node `u` and propagate `cond` inside `u` unchanged.
Then every node `w` inside subtree `u` (including `u` itself with `pi_u^{loc} = pi_u / t_u`, leaves included)
has local mass `t_w^{loc} = t_w / t_u` and local leaf rate weights `P_w^{loc} = t_w / t_u`. Consequently
local code length `Z_u^{loc} = Z_u(u)` computed on `pi_u^{loc}` is exactly `stats.subtree_code[u]`, and
its global contribution scaled by `P_u = t_u / m` satisfies `P_u * Z_u^{loc} = (1/m) * (sum_{l in Leaves(u)} t_l R_l + sum_{w in Int(u)} t_w Lambda_w)`.
We use this for merge deltas (`P_v` weighting on `t_merged / t_v = 1` inside the merged node).

## 5. Chain rule and non-double-counting soft MI identity

For `label_cost="hard"` (`Lambda_v = H(p_{.|v})` with `p_{c|v} = P_c / P_v`):

**Chain rule.** `H(P_leaf) = -sum_l P_l log P_l` satisfies

```
H(P_leaf) = sum_{v internal} P_v * H(p_{.|v}).                                    (5)
```

*Proof.* By grouping property of Shannon entropy applied to the distribution `P` over all leaves:
for internal `u` (`P_u = t_u/m > 0`), let `E_P(u) = H( {P_l / P_u}_{l in Leaves(u)} )`. Grouping `Leaves(u)` by
its children gives `P_u * E_P(u) = P_u H(p_{.|u}) + sum_{ch} P_{ch} E_P(ch)` because
`P_{ch} / P_u = (t_{ch}/m)/(t_u/m) = p_{ch|u}`. Induction on subtree height down to leaves (`E_P(leaf) = 0`)
gives `H(P_leaf) = P_root * E_P(root) = sum_{v internal} P_v * H(p_{.|v})` since `P_root = 1` and
`P_u E_P(u) = sum_{l in Leaves(u)} P_l log(P_u/P_l)` (`-sum P_l log(P_l/P_u)` summed and telescoping `P_u sum (P_l/P_u)`):
more explicitly, `-sum_{ch} sum_{l in Leaves(ch)} P_l log(p_{ch|u} * (P_l/P_{ch})) = P_u H(p_{.|u}) + sum_{ch} P_{ch} E_P(ch)`
by splitting the logarithm `log(P_l/P_u) = log(p_{ch|u}) + log(P_l/P_{ch})` (valid whenever `P_l > 0`; terms with
`P_l = 0` contribute `0` on both sides). QED

**Soft-membership mutual-information identity (`label_cost="soft"`).** Treat the sample index `I`
as uniform on `{1..m}` (`Pr(I = i) = 1/m`). Given sample `i`, draw a random walk from the root to a
leaf `L`: at each internal node `v` reached, pick its `j`-th child `v.children[j]` with probability
`cond[v][i, j]`. By induction down the tree, the probability that this walk visits any node `u` equals
`pi_u(i)` (since `pi_u(i)` is the sum of path products along all root-to-`u` paths, and paths to distinct
nodes are disjoint events in the walk on the tree), and hence `Pr(L = l | I = i) = pi_l(i)`. So joint
distribution of `(I, L)` is `q(i, l) = pi_l(i) / m`, its leaf marginal is
`Pr(L = l) = (1/m) sum_i pi_l(i) = P_l`, and

```
H(L) = H(P_leaf),
H(L | I) = sum_i (1/m) H( pi_{.|leaf}(i) ) = (1/m) sum_i H( [pi_l(i)]_{l in leaves} ).
```

On the other hand, compute `H(L | I)` directly as a weighted sum of `cond` entropies:

*Lemma (`H(L | I)` expansion).* For each sample `i` with all nodes along its active routes having
`pi_u(i) > 0` (more generally, define `E_u` only for nodes with `pi_u(i) > 0` and multiply by `pi_u(i) = 0`
otherwise, since `pi_v(i) = 0` implies `pi_w(i) = 0` for all descendants `w` below `v`):

```
H( [pi_l(i)]_{l in leaves} ) = sum_{v internal} pi_v(i) * H( cond[v][i, :] ).                     (5a)
```

*Proof of (5a).* Fix `i` (and suppress `i` in this short induction). For any node `u` with `pi_u > 0`,
let `E(u)` denote the Shannon entropy of the normalized probability vector `(pi_l / pi_u)_{l in Leaves(u)}`,
which sums to 1 because `sum_{l in Leaves(u)} pi_l = pi_u` (path-product + row-stochasticity (1)).
The grouping property of Shannon entropy applied to the partition of `Leaves(u)` into disjoint sets
`Leaves(ch)` for `ch in children(u)` states

```
E(u) = H( {pi_{ch}/pi_u}_{ch in children(u)} ) + sum_{ch in children(u)} (pi_{ch}/pi_u) * E(ch).
```

Multiply by `pi_u`. Since `pi_{ch}(i)/pi_u(i) = cond[u][i, j]` (by definition `pi_{ch} = pi_u * cond[u][:, j]`),
the first term on the right is `pi_u * H(cond[u][i, :])`, so
`pi_u * E(u) = pi_u H(cond[u][i, :]) + sum_{ch} pi_{ch} E(ch)`. Induction on `children(ch)` down to leaves
(where `pi_l E(l) = pi_l * H({1}) = 0`) gives
`pi_u * E(u) = sum_{v internal in subtree(u)} pi_v(i) * H(cond[v][i, :])`. Taking `u = root`
(`pi_root = 1`, so `E(root) = H([pi_l(i)]_{l in leaves})`) proves (5a). QED

Averaging (5a) over uniform `I` (`P(I=i) = 1/m`) and grouping `sum_i pi_v(i) = t_v` gives
`H(L | I) = (1/m) sum_{v internal} t_v * (1/t_v sum_i pi_v(i) H(cond[v][i, :])) = sum_{v internal} P_v * mean_{w_{i|v}} H(cond[v][i, :])`.
Subtracting from `H(L) = H(P_leaf) = sum_{v internal} P_v * H(p_{.|v})` (using (5), since `Pr(L = l) = P_l`) gives

```
info_cost = sum_{v internal} P_v * Lambda_v
          = I(L ; I)   where joint q(i, l) = pi_l(i) / m,                                     (6)
          = H(P_leaf) - (1/m) * sum_{i=1}^m H( [pi_l(i)]_{l in leaves} ).                   (7)
```

*Sanity checks and interpretation of (6)-(7).*
1. Hard one-hot leaf assignment (`pi_l(i)` one-hot in `l` per sample `i`): `H(pi_{.|i}) = 0`,
   so `info_cost = I(L; I) = H(L) = H(P_leaf)`, equal to `soft` and `hard` `Lambda` sums.
2. Soft uncertain routes (`cond` rows not one-hot): `info_cost` equals `H(L)` minus expected
   leaf uncertainty `H(L|I)`; it is **0** iff every sample's leaf distribution is deterministic
   (`pi_l(i)` delta in `l` for all `i`), NOT merely iff `cond` rows are deterministic at an
   unreachable node. It never counts entropy of `cond[v][i]` at nodes `v` that sample `i` does
   not visit, because the weight in `H(L|I)` is `pi_v(i)` (hence global `P_v` weight on `Lambda_v`).

## 6. Bounds and convexity of `Lambda_v` (`label_cost="soft"`)

Fix `pi_v` (`pi_parent` in code) with `t_v > t_min`, and consider `Lambda_v` as a function of
`Q = cond[v]` in the simplex space `Delta = prod_{i=1}^m Delta^{K_v - 1}` (rows `Q_{i,.}` in
the probability simplex):

1. `Lambda_v(Q)` is the mutual information `I(C; I)` of the joint distribution
   `p(i, c) = w_{i|v} * Q[i, c]` on `(i in 1..m, c in 1..K_v)` because marginal of `c` is
   `sum_i w_{i|v} Q[i, c] = (1/t_v) sum_i pi_v(i) cond[v][i,c] = t_c/t_v = p_{c|v}` and
   marginal of `i` is `w_{i|v}`. Hence by Shannon's theorem on mutual information:
   ```
   0 <= Lambda_v(Q) <= H(p_{.|v}),                                              (8)
   ```
   with `Lambda_v = 0` iff `Q` is independent of `i` (`cond[v][i, :] = p_{.|v}` for all active `i`).
   (On the probability simplex, row-summing `Q` to 1 keeps `p(i, c)` summing to 1.)
2. **Convexity in `Q` for fixed `pi_v`:** for `Q^{(1)}, Q^{(2)}` and `alpha in [0, 1]`, let
   `Q^{alpha} = alpha Q^{(1)} + (1-alpha) Q^{(2)}`. For fixed marginal weights `w_{i|v}`:
   `Lambda_v(Q) = H( sum_i w_{i|v} Q[i, .] ) - sum_i w_{i|v} H(Q[i, .])`. By concavity of Shannon
   entropy `H`, `H(alpha p^1 + (1-alpha) p^2) >= alpha H(p^1) + (1-alpha) H(p^2)` where
   `p^k = sum_i w_{i|v} Q^{(k)}[i, :]`; and `-sum w H(Q[i])` is convex (sum of convex negatives of
   concave functions with nonnegative fixed weights `w`). Adding them,
   ```
   Lambda_v(alpha Q^{(1)} + (1-alpha) Q^{(2)}) <= alpha Lambda_v(Q^{(1)}) + (1-alpha) Lambda_v(Q^{(2)}).   (9)
   ```
   So for fixed parent weights `pi_v`, the local label cost is convex in `cond[v]`. (Without fixing
   `pi_v`, global `P_v` also depends on `Q` of ancestors, so convexity is stated for local fixed `pi_v`.)
3. For `label_cost="hard"`, `Lambda_v = H(p_{.|v})` is **not** convex in `Q` (entropy is concave);
   `"hard"` is concave in `Q` for fixed `pi_v` (since `p = sum_i w_i Q_i` is linear in `Q` and `H` concave).

## 7. Coding-rate drop `DeltaR_v >= 0`

The map `Sigma -> logdet(I_d + a Sigma)` is concave on the cone of positive semi-definite matrices
(composition of log-determinant concavity with linear map; `logdet` is concave on SPD matrices).
Since `S_c` is linear in `pi_c = pi_v * cond[v][:, c]`, for `t_v > t_min` and children masses
`t_c` with `sum_c p_{c|v} = 1` (`p_{c|v} >= 0`):

```
sum_{c} p_{c|v} S_c
  = sum_c (t_c / t_v) * [ (1 / t_c) * sum_i pi_v(i) cond[v][i, c] * z_{:, i} z_{:, i}^T ]      (each t_c > t_min)
  = (1/t_v) * sum_i pi_v(i) * (sum_c cond[v][i, c]) * z_{:, i} z_{:, i}^T
  = (1/t_v) * sum_i pi_v(i) * z_{:, i} z_{:, i}^T = S_v,                                              (10)
```
using `sum_c cond[v][i, c] = 1` on active rows (`t_v > t_min`).

(Equation (10) uses `t_c > t_min` so `t_c / max(t_c, t_min) = 1`; nodes with zero mass `t_c = 0`
have `p_{c|v} = 0` anyway, so (10) holds exactly for all nodes with nonnegative `pi_c` and no
empty-child denominator perturbation beyond `t_min`.) Therefore, for all children with mass `> t_min`
and row-stochastic `cond` on active `v`:

```
R_v = 0.5 logdet(I + a S_v) = 0.5 logdet(I + a sum_c p_{c|v} S_c)
      >= sum_c p_{c|v} * 0.5 logdet(I + a S_c) = sum_c p_{c|v} R_c,       so DeltaR_v >= 0.   (11)
```

Interpretation: splitting mass `pi_v` into child groups with weights summing to `pi_v` can never
increase total second-moment volume weight (`sum p R_c`) beyond the single group's rate `R_v`;
separation into distinct subspaces is what makes children `S_c` smaller and concentrated so
`R_root` of mixture exceeds weighted `Rc`. This is the exact analogue of MCR2's `R - Rc >= 0`
generalized to weighted soft membership and deeper internal subtrees where `Z_c` also has `Lambda`
(inequality (11) applies to `R_c` coding rates, while `Z_v` adds nonnegative `Lambda` costs).

## 8. `eps`, resolution limits, and effective dimension `d_eff`

With `Sigma` symmetric PSD and eigenvalues `lambda_j >= 0`, `R(Sigma; eps) = 0.5 sum_j log(1 + (d/eps^2) lambda_j)`.
Two asymptotic regimes:

- **Coarse / weak resolution (`eps -> inf`):** `ln(1+x) ~ x` for small `x` gives
  `R_v ~ 0.5 * a * tr(S_v) = (d / (2 eps^2)) * tr(S_v)` (where `tr(S_v) = (1/t_v) sum_i pi_v(i) ||z_{:, i}||^2`
  for `t_v > t_min`), so `R_v` decays at order `1/eps^2`. Hence on a flat clean hard partition
  with `K` equal classes, `G = R_root - Rc - Lambda_root -> 0 - 0 - ln K = -ln K < 0`.
- **Fine / strong resolution (`eps -> 0`):** each nonzero eigenvalue `lambda_j > 0` contributes
  `0.5 ln(a lambda_j) = 0.5 ln(d/eps^2) + 0.5 ln lambda_j` while zero eigenvalues contribute `0`.
  For rank-`r` covariance (`rank(S_v) = r`) and fixed matrix dimensions, `R_v ~ (r/2) ln(d/eps^2) + O(1)`.
  So tiny `eps` resolves intrinsic dimension (fine subspace rank) while `Lambda` limits proliferation
  of tiny pure leaves via `info_cost`.

**Resolution / granularity trade-off (why `G` has an optimal `eps` range).**
`G = (R_root - Rc) - info_cost` compares coding-rate expansion minus compression benefit against
label/route information cost. As `eps` grows past the subspace signal scale, `R_root - Rc` shrinks like
`1/eps^2` (`O(d/eps^2 * variance)`), while for one-hot `K` equal classes `info_cost` stays fixed
(`ln K` in hard/soft one-hot case, or grows with `H(P_leaf)` if assignments distribute more evenly).
Beyond a critical resolution length `eps_c`, `G` becomes negative (`G < 0` means keeping the
partition is worse than coding everything at root `code_len_root = R_root` by that metric, and
`try_split_leaf`/`top_down_split` will refuse splits with non-negative `Delta code_len`). The
`eps-sweep` experiment in `scripts/zentropy_experiments.py` measures exactly this crossover.

**Effective dimension.** Differentiate `R(eps)` with respect to log inverse resolution `u = ln(1/eps)`:

```
d_eff(Sigma, eps) := dR / d ln(1/eps) = sum_{j=1}^d (a * lambda_j) / (1 + a * lambda_j),   a = d / eps^2.   (12)
```

*Derivation:* `da/du = 2a` (`u = ln(1/eps) => eps = e^{-u}, a = d e^{2u}`), so
`d/du [0.5 ln(1 + a lambda)] = 0.5 * (lambda * da/du)/(1 + a lambda) = (a lambda)/(1 + a lambda)`. QED

`0 <= d_eff <= d` (also `d_eff <= rank(Sigma)` up to tiny `bg` contributions): `d_eff -> 0` as `eps -> inf`
and `d_eff -> rank(Sigma)` as `eps -> 0` (counting `bg` isotropic dimensions once `eps` resolves `bg`).
Tested numerically by central finite difference of `R(exp(-u))` with step `h = 1e-4` to tolerance `1e-8`.

## 9. Closed-form benchmark for mutually orthogonal subspaces

Take `K` subspaces with orthonormal bases `U_k` of shape `(d, r)` (`U_a^T U_b = 0` for `a != b`,
`K*r <= d`), Gaussian draws with covariance `Sigma_k = s * U_k U_k^T + bg * I_d` (`s >= 0, bg >= 0`)
and equal number of points per class so hard one-hot leaf assignment gives `P_l = 1/K`.

Eigenvalues:
- Leaf `Sigma_k`: eigenvalue `s + bg` with multiplicity `r` and `bg` with multiplicity `d - r`.
  So `R_leaf_pop = 0.5 * [ r * ln(1 + a(s+bg)) + (d - r) * ln(1 + a bg) ]` with `a = d/eps^2`.
- Root `Sigma_root = (1/K) sum_k Sigma_k = (s/K) * (sum_k U_k U_k^T) + bg * I_d`:
  projection `sum_k U_k U_k^T` has rank `K*r`, so eigenvalue `s/K + bg` with multiplicity `K*r`
  and `bg` with multiplicity `d - K*r`. Hence
  `R_root_pop = 0.5 * [ K*r * ln(1 + a(s/K+bg)) + (d - K*r) * ln(1 + a bg) ]`.

For balanced one-hot `cond`, `info_cost = Lambda_root = ln K` for both `"soft"` and `"hard"`, and
`Rc_pop = R_leaf_pop` so `G_pop = R_root_pop - R_leaf_pop - ln K`. This formula is implemented in
`orthogonal_balanced_closed_form` (`scripts/subspace_sim.py`); its difference from Cholesky rates on
exact population covariances is tested to `< 1e-10` (measured `~7.1e-15`). Finite-sample Gaussian
draws fluctuate around this population closed form (see `G_sample` vs `G_pop` in the CLI output).

## 10. Mainline A (default) vs switchable experiment option B (intermediate coding rates)

**Design rule.** Mainline **A** is the default everywhere: `evaluate_tree` has keyword arguments
`intermediate_rate_weight=0.0` and `info_cost_weight=1.0`, and `refine_tree_local_mm_ba`,
`try_split_leaf`, `try_merge_to_leaf`, `top_down_split`, `bottom_up_merge`,
`hierarchical_loss_from_logits` expose the same weight names with the same defaults (`global_guard`
in `refine_tree_local_mm_ba` defaults to `False`). At these defaults, P1 (eq. (3)) and (4) hold
bit-for-bit because `evaluate_tree` literally sets `code_len = subtree_code[root]` (`zloc[root]`).
Option **B** is only turned on by explicitly passing `intermediate_rate_weight = alpha > 0`.

Let `label_cost_sum = sum_{u in Int(root)} P_u Lambda_u` (`stats.label_cost_sum`), `leaf_rate_sum =
sum_{l in Leaves} P_l R_l` (`stats.leaf_rate_sum`), and define `stats.intermediate_rate_sum` as

```
inter_rate_sum = sum_{w in Int(root), w != root} P_w * R_w      (sum of global mass times rate of
                                                               every non-root internal node).
```

`intermediate_rate_sum` is computed and stored on every `TreeStats` tensor-wise (even under mainline A,
for inspection), and equals the scalar `0` tensor on a flat star tree (`make_flat_tree(K)`) or when
`root` is a single leaf, since neither has non-root internal nodes.

With `alpha = intermediate_rate_weight` and `beta = info_cost_weight`:

```
code_length(alpha, beta) = leaf_rate_sum + alpha * inter_rate_sum + beta * label_cost_sum.     (10a)
```

In particular (`TreeStats.code_length`, with `gain = r_root - code_length` as always):

- **Mainline A** (`alpha = 0`, `beta = 1`): `code_length = Z_root = subtree_code[root] =
  leaf_rate_sum + label_cost_sum` (Theorem P1). `subtree_code` keeps the standard recursion
  (`Z_l = R_l`, `Z_v = Lambda_v + sum_c p_{c|v} Z_c`) for **every** value of `alpha` and `beta`.
- **Option B** (`alpha > 0`, typically `beta = 1`): `code_length = leaf_rate_sum + alpha *
  inter_rate_sum + beta * label_cost_sum`. Relative to A at the same `label_cost`:
  `code_length(alpha, 1) = code_length_A + alpha * inter_rate_sum` and
  `G(alpha, 1) = G_A - alpha * inter_rate_sum` (both exact identities, tested to `< 1e-12`).
  Note `info_cost` (`label_cost_sum`) is unchanged by `alpha`; changing `beta` away from `1` simply
  re-weights `label_cost_sum`. B is **additive**: it *adds* `alpha * sum_{w != root} P_w R_w` to A's
  `code_length`, it does not replace leaf rates `R_l` by coarse rates `R_c` and it does not drop `Lambda`.
- Validation: `alpha < 0` or `beta < 0` (including `NaN`) raises `ValueError`.

### 10.1 Topology collapse at fixed leaf `pi_l`: exact for A, broken for B

Suppose two rooted trees `T_1` and `T_2` have the same leaf nodes (same labels `.label`, allowing
non-contiguous integers) and their propagated leaf membership vectors `pi_l` from `propagate_pi` coincide
for every leaf `l` (`pi_l^{(1)} = pi_l^{(2)}` as vectors in `R^m`), while intermediate groupings of the
leaves differ (e.g. `[[0,1],[2,3]]` vs `[[0,2],[1,3]]`, or a flat star tree vs any internal regrouping).
Then, for every `label_cost` in `{"none", "hard", "soft"}`:

```
code_length_A(T_1) = code_length_A(T_2)   and   G_A(T_1) = G_A(T_2)        (exactly, up to float roundoff).
```

*Proof.* From P1 (eq. (3)), `code_length_A = sum_l P_l R_l + sum_u P_u Lambda_u`, and
`P_l = t_l / m` with `t_l = sum_i pi_l(i)`. Under `"none"`, `label_cost_sum = 0`. Under `"hard"`,
eq. (5) gives `label_cost_sum = H(P_leaf)` which is a function only of `{P_l}`. Under `"soft"`, Section 5
proves `label_cost_sum = I(L ; I) = H(P_leaf) - (1/m) sum_i H([pi_l(i)]_{l in leaves})`, which is a function
only of the matrix of propagated leaf memberships `[pi_l]` and the leaf set. Also `R_l` depends only on
`pi_l`, `z`, and `eps`. Hence `code_length_A` and `G_A = R_root - code_length_A` are functions of `(z, eps,
{pi_l}_{l in leaves}, labels)` alone. QED (Verified numerically on a flat star tree and two different
2-level groupings of the same 4 fine classes with matched leaf `pi_l` and `cond` built by summing child
`pi` divided by parent `pi`: difference `< 1e-10` in tests, `< 2e-15` observed for `label_cost="none"`;
asserted in `tests/zentropy-mcr2/test_multirate_ablation.py`.)

**Consequence for `optimize_cond_mm_ba` vs global A.** Even if `L_root(Q)` at `root` treats its direct
coarse children `c` as leaves and charges `R_c`, mainline A's *global* `code_length` charges leaf rates
`sum_l P_l R_l` and total leaf label-information `label_cost_sum`, both determined only by final leaf
memberships `pi_l`. Hierarchy in A therefore enters (a) through **path-product factorization**
(`pi_l = product along path of cond` ties leaf memberships to shared coarse routes `pi_c`), and (b) through
**node-by-node local refinement** minimizing `L_u(Q)` on direct children of each `u`.

For option B (`alpha > 0`), `inter_rate_sum = sum_{w != root} P_w R_w` sums `R_w` evaluated on `pi_w` of
**non-root internal nodes `w`**. Re-grouping leaves into different internal nodes changes which leaf
memberships sum to form each `pi_w` (`pi_w(i) = sum_{l in Leaves(w)} pi_l(i)`), hence changes `P_w`, `S_w`,
and `R_w` **even when every leaf `pi_l` is held identical**. Consequently B's `code_length` is **not**
invariant to intermediate regrouping at fixed `pi_l` (tested: `inter_rate_sum` shifts by `~10+` nats between
`[[0,1],[2,3]]` and `[[0,2],[1,3]]` while A's `code_length` moves by `< 1e-10`, and `pi_l` are identical).

### 10.2 Two-level tree decomposition of B's rate sum (`DeltaR_c` expansion gain)

On a 2-level hierarchy (`root -> coarse c -> fine leaves l`, with `root` having internal coarse children
`c` whose children are leaves), `pi_root(i) = 1` and nesting (eq. (1)) gives `pi_c = sum_{l in Leaves(c)} pi_l`
per sample. Summing `pi_c(i) z_i z_i^T` over samples gives `t_c S_c = sum_{l in Leaves(c)} t_l S_l`,
so whenever `t_c > t_min`, the uncentered second moments satisfy the **exact** convex mixture law

```
S_c = sum_{l in Leaves(c)} p_{l|c} * S_l      (p_{l|c} = t_l / t_c, sum_l p_{l|c} = 1).        (10b)
```

Concavity of `logdet` on the positive-definite cone (Section 7) immediately yields `DeltaR_c = R_c -
sum_l p_{l|c} R_l >= 0`, and `P_c p_{l|c} = (t_c/m)(t_l/t_c) = t_l/m = P_l` gives

```
sum_{c} P_c R_c = sum_{l in leaves} P_l R_l + sum_{c} P_c * DeltaR_c.                           (10c)
```

(On such a 2-level tree the non-root internal nodes are exactly the coarse nodes `c`, so
`inter_rate_sum = sum_c P_c R_c`.) Therefore, with `label_cost = "none"` (`label_cost_sum = 0`):

```
code_length_A(none)        = sum_l P_l R_l,
gain_A(none)  = R_root - sum_l P_l R_l = DeltaR_root + sum_c P_c * DeltaR_c,
code_length_B(alpha, none) = sum_l P_l R_l + alpha * sum_c P_c R_c
                            = (1 + alpha) * sum_l P_l R_l + alpha * sum_c P_c DeltaR_c,          (10d)
gain_B(alpha, none)         = gain_A(none) - alpha * sum_c P_c R_c.
```

Here `DeltaR_root = R_root - sum_c P_c R_c >= 0` measures separation of the coarse group subspaces, and
`DeltaR_c = R_c - sum_{l in Leaves(c)} p_{l|c} R_l >= 0` measures separation/expansion of the fine leaf
subspaces relative to their parent coarse group (`DeltaR_c` is small when fine classes inside `c` share
essentially the same covariance as the pooled coarse group, and larger when fine classes occupy distinct
directions inside `span(U_c)`).

Read eq. (10d) together with minimizing `-gain_B = code_length_B - R_root`:
- `sum_l P_l R_l` (leaf coding volume to compress) gets multiplied by `(1 + alpha)` instead of `1`, and the cost
  `code_length_B(alpha, none)` also contains a positive **`+alpha * sum_c P_c DeltaR_c`** term (equivalently
  `G_B` subtracts `alpha * sum_c P_c DeltaR_c` relative to the same basis).
- In the gain form `G_B(alpha, none) = gain_A(none) - alpha * sum_c P_c R_c`, maximizing `G_B` adds a negative
  reward `-alpha * sum_c P_c R_c` that pushes down the **total coding rate of the coarse groups themselves**
  (`R_c` of each pooled coarse group), rather than adding reward for their separation `DeltaR_root` or their
  internal fine separation `DeltaR_c`.
- For `label_cost = "soft"`, A's `label_cost_sum` (`info_cost`) is still included on both sides (so
  `code_length_B(alpha, beta) = code_length_A(soft) + alpha * sum_c P_c R_c + (beta - 1) * info_cost`).

These exact algebraic facts pin down *what* objective is minimized and *which* guarantees survive; whether
they help in a given noise regime is an empirical question answered in `experiments.md` ("Mainline A vs option B").
