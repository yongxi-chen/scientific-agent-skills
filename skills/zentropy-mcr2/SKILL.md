---
name: zentropy-mcr2
description: Hierarchical maximum coding rate reduction (MCR2) with zentropy-inspired entropy and information-cost terms on label trees. Builds soft nested subspace partitions (Pi_v, membership propagation, Cholesky coding rates R_v and logdet gain G = R_root - code_len), optimizes conditional memberships on fixed features via safeguarded MM/Blahut-Arimoto updates with provably non-increasing local objectives, searches tree topology by global code-length split/merge, trains MLP/Conv encoders on CIFAR-10, CIFAR-100, MNIST, or synthetic nested/affine subspaces under label noise (symmetric, mcr2_uniform redraw, within-superclass, cross-superclass), and measures Hungarian clustering accuracy, purity, NMI, and ARI offline on CPU.
metadata:
  version: "1.0"
compatibility: Python with PyTorch (CPU works, tested with torch 2.14.1). Offline by default; network only when download=True.
---

# Zentropy-MCR2 on Label Trees

## Overview

This skill bridges **MCR2** (maximal coding rate reduction: expand the pooled coding rate `R_root` relative to
weighted class coding rates `Rc`) with a **tree-structured entropy/information cost** inspired by ZENN's emphasis on
entropy and resolution/temperature balance — computed explicitly from feature second moments and Shannon entropies
rather than learned energy/entropy heads. It bridges ideas on fixed label hierarchies (`root -> coarse -> fine`, flat
star trees, or user-built trees of arbitrary depth) with two interchangeable modes of optimization:

1. **Fixed features `Z` (`partition_opt.py`):** optimize soft conditional route matrices `cond[v]` with multiplicative
   (MM / Blahut-Arimoto / exponentiated-gradient type) updates with exact backtracking (every local objective history is
   guaranteed non-increasing), plus greedy split/merge structural moves accepted **only** if global `code_length` drops.
2. **End-to-end encoder training (`train_model.py`):** differentiate `-G = st.code_length - st.r_root` (or local CE anchor
   terms) through a differentiable Cholesky `logdet` coding rate on features `z = encoder(x)`, optionally adding cross-entropy
   on leaf marginal label probabilities to anchor cluster permutation to target labels.

**Everything runs on CPU and offline by default.** Dataset loaders (`load_dataset`) never touch the network unless you
explicitly pass `download=True`. This skill's documented measured numbers come from **simulated synthetic data only**
(see `references/experiments.md`); never present them as real CIFAR or MNIST results.

## Setup and how to import

Only `torch` (PyTorch CPU or GPU tensors) and the Python standard library are required by `scripts/` (`torch 2.14.1` tested;
math identities and fixed-`Z` tests use `dtype=torch.float64` on CPU). Scripts in `scripts/` import each other by bare module
name (e.g., `from hierarchy import evaluate_tree`), so put `scripts/` on `sys.path` or run Python from inside `scripts/`.

When running from the skill directory `skills/zentropy-mcr2/`:

```bash
# Fast --help (~0.04 s; torch imported lazily inside functions in the CLI scripts)
python scripts/zentropy_experiments.py --help
python scripts/run_experiment.py --help
```

In your Python code (starting from the skill root `skills/zentropy-mcr2/`):

```python
import sys
sys.path.insert(0, "scripts")  # or absolute path to skills/zentropy-mcr2/scripts

import torch
from hierarchy import build_label_tree, cond_from_labels, evaluate_tree, leaf_probs_from_membership
from coding_rate import coding_rate_from_covariance, effective_dimension
```

Do not hand-copy code from upstream `mcr2` (which hardcodes `.cuda()`, `.numpy()` inside forward, builds `K` dense `m x m`
matrices `Pi`, and defaults torchvision loaders to `download=True`). Use `references/bridge.md` for exact upstream formulas.

## Shape conventions (most common source of bugs — read carefully)

| Function / API | Input shapes | Returns | Notes |
|---|---|---|---|
| `coding_rates(z, weights, eps)`, `weighted_second_moments(z, weights)` | `z` `(d, m)` **columns**; `weights` `(B, m)` | `(rates (B,), t (B,))` or `(t, sigma (B, d, d))` | Uncentered `Sigma_b = sum_i w_bi z_i z_i^T / max(t_b, t_min)`; rows with `t_b <= t_min` have `R_b = 0` |
| `evaluate_tree(z, root, cond, eps, label_cost)` | `z` `(d, m)` **columns**; `cond[v]` `(m, len(v.children))` row-stochastic | `TreeStats` | `pi_root = 1` fixed (`t_root = m`); `cond` keys = internal `TreeNode` objects |
| `propagate_pi(root, cond)` | `cond` `(m, K_v)` on internal nodes | `dict[TreeNode, Tensor]` (`pi_v` `(m,)`) | Path-product `pi_child = pi_v * cond[v][:, j]` (never forms `m x m` `Pi_v`) |
| `leaf_probs_from_membership(st.membership, root, num_classes)` (alias `leaf_label_probabilities`) | `st.membership` from `evaluate_tree` | `(m, num_classes)` row-normalized | Sums `pi_l` over leaves with `l.label == k` (`index_add` into class `.label`) |
| `tree_class_probabilities(root, cond, num_classes)` | `root`, `cond` on internal nodes | `(m, num_classes)` | Propagates `pi` from root internally |
| `cond_from_labels(root, y_fine, smoothing=0.05)` | `y_fine` `(m,)` fine labels matching leaf `.label` values | `cond` dict | Works with non-contiguous fine labels (e.g. CIFAR-100 fine indices); `smoothing` in `[0, 1)` |
| `train_model.MLPEncoder` / `ConvEncoder` (`forward(x)`) | `x` `(batch, ...)` **rows** | `z` `(feat_dim, batch)` **columns** | `nn.Linear` heads take `z.T` (`(batch, feat_dim)` rows)! |
| `train_model.HierarchicalRouter(feat_dim, tree_root, hidden=None)(z)` | `z` `(feat_dim, batch)` | `dict` mapping each internal `TreeNode` to logits `(batch, K_v)` | Pass straight to `hierarchical_loss_from_logits(z, router(z), tree_root, eps=..., label_cost=...)` |
| `partition_opt.weighted_kmeans_cond(z, weights, k)` | `z` `(d, m)` | soft `cond` `(m, k)` | Weighted k-means++ + Lloyd on `z.T` rows; seed on private `torch.Generator` |
| `diagnostics.kmeans_labels(points, k)` | `points` `(m, d)` **rows**! (`zte.T` for encoder features!) | integer labels `(m,)` | Pure PyTorch Lloyd on rows; Euclidean k-means is bad for zero-mean overlapping planes |
| `subspace_sim.NestedHierarchy.sample(...)` (`make_nested_subspaces`) | — | `(z (d, m), y_fine, y_coarse)` | Zero-mean nested subspaces (`U_c` coarse planes, fine planes inside `U_c`), **columns** in `z` |
| `subspace_sim.AffineNestedGeometry.sample(...)` (`make_affine_nested`) | — | `(x (m, d), y_fine, y_coarse)` | Affinely translated subspaces (distinct mean rays), **rows** in `x` (`(m, d)` ready for `MLPEncoder`!) |
| `subspace_sim.make_orthogonal_benchmark(...)` | — | `OrthogonalBenchmark(.z (d,m), .y, .sigmas, .sigma_root, .root, .cond)` | `K` mutually orthogonal Gaussian subspaces; `.cond` is hard one-hot on flat `K`-leaf tree |
| `train_model.load_dataset(name, root, train=True, download=False)` | local root dir | `(images (N, C, H, W), y_fine (N,), y_coarse (N,))` on CPU | `name` in `"cifar10"`, `"cifar100"`, `"mnist"` |

## The tree objective `G`, code length, and `label_cost` choices

All rates and entropies use **natural logarithms (nats)**. For node `v` with soft membership `pi_v` (`pi_root(i) = 1`),
mass `t_v = sum_i pi_v(i)`, global mass fraction `P_v = t_v / m`, child mass fractions `p_{j|v} = t_j / t_v` (where `t_v > t_min`):

- Coding rate (`coding_rate.py`):
  `R_v = 0.5 * logdet(I_d + (d / eps^2) * S_v)` where `S_v` is the weighted **uncentered** covariance, computed by one batched
  Cholesky `L` (`sum(log(diag(L)))` — no `m x m` matrices needed).
- Internal-node `Lambda_v` (0 on leaves, and 0 on any node with `t_v <= t_min`):
  - `label_cost="soft"` (default in `evaluate_tree`): `Lambda_v = H(p_{.|v}) - sum_i (pi_v(i)/t_v) H(cond[v][i, :])`
    = mutual information `I(C ; sample index)` under weights `w_{i|v} = pi_v(i)/t_v` = `mean_w KL(cond[i] || p_{.|v})`.
    Satisfies `0 <= Lambda_v <= H(p_{.|v})`. Equal to `H(p)` on one-hot `cond` rows, and **0** for sample-independent routing
    (`cond[v][i, :] = p_{.|v}` for all `i`).
  - `label_cost="hard"`: `Lambda_v = H(p_{.|v})` (marginal child entropy only). Its sum weighted by `P_v` obeys chain rule
    `info_cost = sum_{v internal} P_v Lambda_v = H(P_leaf)` (entropy of marginal leaf masses `P_l = t_l/m`).
  - `label_cost="none"`: `Lambda_v = 0` (pure MCR2 leaf compression). On a flat star tree with `label_cost="none"`,
    `st.code_length` equals `st.leaf_rate_sum = Rc` and `st.code_length - st.r_root = Rc - R_root` (`-G`).
- Subtree code length `Z_l = R_l` on leaves and `Z_v = Lambda_v + sum_j p_{j|v} Z_{ch_j}` on internal nodes.
- **Exact P1 identity** (proven in `references/theory.md`, machine-precision verified, holds on non-contiguous label trees):
  ```
  st.code_length = st.leaf_rate_sum + st.label_cost_sum = sum_{l leaf} P_l R_l + sum_{u internal} P_u Lambda_u
  st.gain = st.r_root - st.code_length = R_root - Rc - info_cost = sum_{v internal} P_v * (DeltaR_v - Lambda_v)
  ```
- **Mainline A vs experimental option B (`intermediate_rate_weight`, default `0.0`):**
  Mainline **A is the default mainline** (`intermediate_rate_weight=0.0`, `info_cost_weight=1.0`): `code_length` is literally
  `subtree_code[root]` and the P1 identities above hold. Option **B** is an opt-in experiment: passing
  `intermediate_rate_weight=alpha > 0` to `evaluate_tree` (also accepted by `hierarchical_loss_from_logits`, `refine_tree_local_mm_ba`,
  and all split/merge functions) computes `code_length = leaf_rate_sum + alpha * intermediate_rate_sum + info_cost_weight * label_cost_sum`
  where `intermediate_rate_sum = sum_{w internal, w != root} P_w R_w` (`0` on flat trees), while `subtree_code` still stores A's `Z_v`.
  At fixed leaf memberships `pi_l`, **A's `code_length`/`gain` are invariant to how leaves are grouped into internal nodes** (proven in
  `references/theory.md` Section 10), whereas **B is not** (`R_w` on coarse `w` changes when leaf grouping changes at fixed `pi_l`).
  Default A vs B measured comparison: `references/experiments.md` ("Mainline A vs option B"). Never make B the default.
- **Crucial warning about `"soft"` `Lambda` sign:** `Lambda_v` is *mutual information between route and sample* (or KL to marginal),
  not entropy bonus for uncertain routes! Minimizing `Lambda` alone is minimized by *constant* routing (`Lambda = 0`) and *penalizes*
  sharp one-hot per-sample decisions (`Lambda = H(p)`). The geometry benefit comes from `R_root - Rc` (compressing child subspaces),
  and class-label alignment comes from `cond_from_labels` initialization (fixed `Z`) or cross-entropy on `leaf_probs_from_membership` (training encoders).

## End-to-end minimal example (CPU, gradients through Cholesky)

```python
import torch
from torch.nn import functional as F
from train_model import MLPEncoder, HierarchicalRouter, hierarchical_loss_from_logits
from hierarchy import build_label_tree, leaf_probs_from_membership

torch.manual_seed(0)
# Coarse group 0 holds fine labels [0, 1], coarse group 1 holds fine labels [2, 3]
groups = [[0, 1], [2, 3]]
root = build_label_tree(groups)  # root.children[c].label == c; leaf .label values are 0, 1, 2, 3
kf_total = 4
enc = MLPEncoder(in_dim=16, feat_dim=8, hidden=32, normalize=True)
router = HierarchicalRouter(feat_dim=8, tree_root=root)
x = torch.randn(40, 16)  # (batch, in_dim)
y_fine = torch.randint(0, 4, (40,))

opt = torch.optim.Adam(list(enc.parameters()) + list(router.parameters()), lr=3e-3)
for step in range(20):
    z = enc(x)  # (8, 40) columns, unit norm
    loss, info = hierarchical_loss_from_logits(z, router(z), root, eps=0.5, label_cost="soft")
    lp = leaf_probs_from_membership(info["stats"].membership, root, kf_total)
    ce = F.nll_loss(lp.clamp_min(1e-12).log(), y_fine)
    total = loss + 2.0 * ce  # minimize -G plus CE anchor; CE anchors leaf .label IDs to classes
    opt.zero_grad()
    total.backward()
    opt.step()

st = info["stats"]
print("code_len:", float(st.code_length), "R_root:", float(st.r_root), "G:", float(st.gain))
```

**Why CE anchor on `leaf_probs_from_membership` matters:** minimizing `-G` alone on router logits is **invariant to permuting
leaf labels**. Features can cluster beautifully by `kmeans_labels(zte.T, k=K)` while leaf `.label` IDs are scrambled relative to
`y`. Always separate:
- Label-free clustering quality: Hungarian `partition_metrics(y_true, kmeans_labels(...))` (`"acc"`, `"purity"`, `"nmi"`, `"ari"` in `diagnostics.py`).
- Label-aligned classifier quality: `(leaf_probs.argmax(-1) == y).mean()` (only if permutation anchored, and do not mix silently with Hungarian ACC).

## Fixed-`Z` optimization and topology moves (`scripts/partition_opt.py`)

```python
import torch
from hierarchy import build_label_tree, make_flat_tree, cond_from_labels, leaf_nodes
from partition_opt import optimize_cond_mm_ba, refine_tree_local_mm_ba, top_down_split, bottom_up_merge, try_split_leaf

torch.manual_seed(0)
groups = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]]  # 4 coarse groups x 3 fine labels = 12
root = build_label_tree(groups)
root_flat = make_flat_tree(12)
z = torch.randn(16, 120, dtype=torch.float64)            # (d=16, m=120) columns are samples
y_noisy = torch.randint(0, 12, (120,))                   # e.g. corrupted training labels

# 1) Optimize flat cond[root_flat] on fixed features z with fixed parent weights pi_parent:
cond_init_flat = cond_from_labels(root_flat, y_noisy, smoothing=0.05)[root_flat]
res = optimize_cond_mm_ba(z, torch.ones(z.shape[1], dtype=torch.float64), num_children=12,
                          eps=0.5, cond_init=cond_init_flat, label_cost="soft",
                          n_iters=50, eta0=10.0)
assert all(b <= a + 1e-9 for a, b in zip(res.objective_history, res.objective_history[1:]))

# 2) Hierarchical top-down local sweeps (pre-order, pi_v frozen at current cond during each node update):
cond0 = cond_from_labels(root, y_noisy, smoothing=0.05)
tres = refine_tree_local_mm_ba(z, root, cond0, eps=0.5, label_cost="soft", n_sweeps=2, n_iters_per_node=15, refine_root=True)
# tres.cond: new cond dict; tres.local_histories: [(node, history)] each non-increasing.
# tres.sweep_code_lengths is RECORDED, NOT guaranteed monotone (local proxy weights Lambda by 1, not global P_v, and omits deeper child Lambda on internal children).
# Opt-in switch: global_guard=True keeps each proposed cond[v] update iff active global code_length does not increase
# (>1e-12 increase -> exact revert of cond[v], tres.global_guard_rejections += 1). Local proposals themselves are unchanged.

# 3) Greedy structural moves (mutate root and cond_search in place; revert everything on reject):
cond_search = cond_from_labels(root, y_noisy, smoothing=0.05)
moves_s = top_down_split(z, root, cond_search, eps=0.5, max_depth=2, num_children=2, label_cost="soft")  # leaves at depth < max_depth
moves_m = bottom_up_merge(z, root, cond_search, eps=20.0, label_cost="soft")  # post-order internal merge
# Try one explicit leaf split on a fresh tree; new leaves have label=None unless you pass labels=...:
root_s = build_label_tree([[0, 1, 2, 3]])
cond_s = cond_from_labels(root_s, y_noisy % 4, smoothing=0.05)
leaf0 = leaf_nodes(root_s)[0]
mv = try_split_leaf(z, root_s, cond_s, leaf0, eps=0.5, num_children=2, labels=[10, 11])
```

Facts to remember on fixed-`Z` optimization:
- **It is unsupervised given `z`:** `optimize_cond_mm_ba` / `refine_tree_local_mm_ba` never see `y` — labels enter only via `cond_init`
  (e.g., `cond_from_labels(root, y_noisy, smoothing=0.05)`). `smoothing=0.05` keeps initial `cond` interior so multiplicative weights can revive entries.
- `optimize_cond_mm_ba` returns `cond` tensor with row sums 1 (`q_floor` keeps rows interior); `objective_history[0]` is measured after
  `uniform_mix` (`1e-3` default) blending toward uniform.
- `local_node_objective` (`Lambda_v + sum_{direct child j} p_{j|v} R_j`) equals `stats.subtree_code[v]` **only when `v`'s children are all leaves** and `pi_parent` is `st.membership[v]`.
- `top_down_split` and `bottom_up_merge` mutate the passed `root` and `cond` in place, accept iff `code_after < code_before - accept_tol`
  (`1e-9`), and restore `children` lists and `cond` identically on rejection. `MoveResult` has `.accepted`, `.code_before`, `.code_after`, `.gain_before`, `.gain_after`.
- Use `clone_tree(root, cond)` (in `hierarchy.py`) to copy a tree before experiments — **never `copy.deepcopy`** trees holding tensors with `grad_fn`.
- Split leaves created by `top_down_split` get `label=None` unless via `try_split_leaf(..., labels=...)`; `evaluate_tree` works fine because it
  uses `pi_l` directly, but `cond_from_labels` / `leaf_probs_from_membership` require integer leaf `.label`s! So pass `labels` or relabel leaves after topology search.

## Label trees and tree utilities (`scripts/hierarchy.py`)

- `TreeNode(name, label=None, children=None)` — identity-equality objects (safe as `dict` keys); `.is_leaf` iff `children == []`.
- `make_flat_tree(K, labels=None)` — 1 root + `K` leaves `.label = labels[k]` (default `0..K-1`).
- `build_label_tree(groups)` — `groups` = sequence of lists of fine labels per coarse group (or dict `coarse_key -> [fine labels]`, sorted by key).
  Coarse nodes get `.label = c` (their index `0..G-1`, matching `y_coarse` when `groups = ns.groups()` or `coarse_groups_for(dataset)`), and fine
  leaves get `.label = fine_label` (non-contiguous fine labels fine). Raises `ValueError` on empty groups or duplicate fine labels.
- `make_balanced_tree(branching)` — balanced multi-level tree with leaf `.label = 0..L-1` (or `leaf_labels`).
- `validate_cond(root, cond, m)` -> list of problem strings (checks missing keys, shapes, finiteness, negative entries, row sums).
  `evaluate_tree` hard-fails on missing/shape/non-finite errors and propagates `pi` via `pi_child = pi_v * cond[v][:, j]` (assumes row-stochastic `cond`).
- `cond_from_labels(root, y_fine, smoothing=0.05)` — constructs `cond` for all internal nodes from leaf `.label` membership (`smoothing` in `[0, 1)`).
- `clone_tree(root, cond, detach=True)` -> `(new_root, new_cond)` with fresh `TreeNode` identities and cloned tensors.

## Datasets, loaders, label noise, and encoders (`scripts/train_model.py`, `label_noise.py`, `subspace_sim.py`)

### Real datasets (offline-first)

`load_dataset(name, root, train=True, download=False, normalize=False, dtype=torch.float32)` (`load_cifar10`, `load_cifar100`, `load_mnist`)
returns `(images (N, C, H, W), y_fine (N,), y_coarse (N,))`:
- `"cifar10"`: `root/cifar-10-batches-py` with `data_batch_1..5` and `test_batch` pickles (`pickle.load(..., encoding="latin1")`, `data` `(N, 3072)` reshaped `(N, 3, 32, 32)`).
  Fine `0..9` official; coarse **binary local convention**: `0 = animals` (fine `2..7`), `1 = vehicles` (fine `{0, 1, 8, 9}`) — non-contiguous fine labels in `vehicles`!
- `"cifar100"`: `root/cifar-100-python` with `train`, `test` pickles (`data`, `fine_labels` `0..99`, `coarse_labels` `0..19`). Official 20 superclasses.
  `CIFAR100_FINE_TO_COARSE` matches official `coarse_labels` and mcr2 `sparse2coarse` (`fine_to_coarse_table("cifar100")`).
- `"mnist"`: IDX files (plain or `.gz`) in `root`, `root/raw`, `root/MNIST/raw`, or `root/mnist`; magic `2051` images (`>IIII`) / `2049` labels (`>II`), strict size checks. Coarse `y_fine // 5` (`0..4` vs `5..9`, local convention).
- Missing files with `download=False` (default) raise `FileNotFoundError` naming expected paths, never hitting network. Pass `download=True` only when you intend fetching (URLs in `references/bridge.md`; tar extraction rejects traversal/symlinks).

Fine-to-coarse helpers: `coarse_groups_for(dataset)` (list `groups[c]` of fine labels for coarse `c`, ready for `build_label_tree` so `root.children[c]` is coarse `c`!), `fine_to_coarse_table`, `coarse_labels_from_fine`, `coarse_names`, `fine_names`.

### Label noise (`label_noise.corrupt_labels(y_clean, mode=..., rate=..., ...)`)

Never modifies `y_clean`; uses its own CPU `torch.Generator(seed)`. `y` values in `0..num_classes-1`.
- `"symmetric"`: with prob `rate` flips to one of the `K-1` other labels -> expected actual flip = `rate`.
- `"pairflip"`: flips label `a` to `(a + 1) % K` with prob `rate`.
- `"mcr2_uniform"`: replicates mcr2 `corrupt.py:default_corrupt` — picks exact `int(m * rate)` sample indices and redraws uniformly from `0..K-1` -> expected actual flip = `rate * (K-1)/K` (e.g., rate 0.5 on 12 classes -> ~`0.458` expected actual flips; run 1 of seed 11 gave `0.511` realized on `symmetric@0.5` and `0.361` realized on `mcr2_uniform@0.4`). `build_transition_matrix` for `"mcr2_uniform"` only gives marginal expectations (`T[a,a] = 1-r+r/K`), not the exact subset draw!
- `"within_superclass"` (requires `coarse_of_fine` sequence): flips to another fine class in the same coarse group (`coarse_of_fine` vs `coarse_labels_from_fine`!) -> coarse labels stay 100% clean.
- `"cross_superclass"` (requires `coarse_of_fine`): flips to fine classes outside the current coarse group -> coarse labels change with probability `rate`.
- `"allowed_mask"` (pass `allowed_mask` bool `(K, K)`, diagonal ignored/False) and `"custom"` (pass row-stochastic `trans_matrix` `(K, K)`).

### Simulated subspaces (`subspace_sim.py`)

- `make_nested_subspaces(num_coarse=4, num_fine_per_coarse=2, coarse_rank=4, fine_rank=2, ambient_dim=32, seed=123, fine_labels=None, orthogonal_coarse=True)`:
  fine planes nested strictly inside coarse subspaces (`fine_bases = U_c @ E_f`). `.sample(samples_per_fine, fine_scale=1.5, parent_spread=0.35, noise_std=0.05, seed=...)` -> **`(z (d, m), y_fine, y_coarse)` columns**. Zero-mean planes -> Euclidean k-means fails because all class means are ~0; use `cond` memberships / Hungarian metrics on them or `cond_from_labels` init.
- `make_affine_nested(num_coarse=4, num_fine_per_coarse=3, coarse_rank=4, fine_rank=2, ambient_dim=40, fine_label_order=None, seed=123)`:
  orthogonal coarse planes plus distinct mean rays orthogonal to all coarse subspaces (need `ambient_dim >= b0*rc + kf`!).
  Default `fine_label_order=None` permutes `0..kf-1` across groups (`geom.groups[c]` = fine labels in group `c`, `geom.coarse_of_fine[fl]` = coarse index of fine label `fl`).
  `.sample(samples_per_fine, mean_scale=5.0, fine_scale=0.8, parent_spread=0.2, noise_std=0.03, seed=..., dtype=float32)` -> **`(x (m, d), y_fine, y_coarse)` rows** (x `.T` for `evaluate_tree`, `x` straight into `MLPEncoder`!).
- `make_orthogonal_benchmark(num_subspaces, rank, ambient_dim, variance, background, samples_per_subspace)` -> `z` `(d, m)` Gaussian points on `K` orthogonal subspaces with exact covariances `Sigma_k = s U_k U_k^T + bg I_d`; `orthogonal_balanced_closed_form(K, r, d, s, bg, eps)` gives closed-form `r_root`, `r_leaf`, `gain_hard`, `gain_none`, `d_eff_root`.

## Ready-to-run CLI experiments (`scripts/zentropy_experiments.py`, `scripts/run_experiment.py`)

Both write a JSON with a `data_source` field labeling simulated vs real data (`--out-json` creates parent directories automatically).

From skill root (`skills/zentropy-mcr2/`):

1. Fixed-`Z` MM/BA on overlapping zero-mean nested subspaces (`label_cost` and frozen-root ablations):
   `python scripts/zentropy_experiments.py --experiment fixed-z --noise-rate 0.4 --eps 0.5 --out-json runs/fixed_z.json`
   Arms: `mcr2_hard_init`, `flat_mcr2_rc_mm_ba` (`label_cost="none"`), `flat_zentropy_mm_ba` (`"soft"`), `nested_leaf_only_mm_ba` (`refine_root=False`, `"soft"`), `nested_zentropy_mm_ba` (`refine_root=True`, `"soft"`).
   Default modes: `symmetric,mcr2_uniform,within_superclass,cross_superclass`. (~15s on CPU.)
2. Resolution sweep comparing population Cholesky `R` vs closed form, sample `G`, and `d_eff`:
   `python scripts/zentropy_experiments.py --experiment eps-sweep --out-json runs/eps_sweep.json` (~2s).
3. Split and merge tree structure at two resolutions (`top_down_split` at `eps=0.5`, `bottom_up_merge` at `eps=20`):
   `python scripts/zentropy_experiments.py --experiment split-merge --out-json runs/split_merge.json` (~2s).
4. End-to-end encoder label-noise benchmark (uniform k-means on learned test features across all arms):
   `python scripts/run_experiment.py --dataset synthetic --out-json runs/run_experiment.json` (defaults: `make_affine_nested` 4 coarse x 3 fine = 12 fine classes, `fd=16`, `eps=0.45`, `steps=150`, `ce_weight=2.0`, `seeds=2`, scenarios `clean:0.0,symmetric:0.5,within_superclass:0.6,cross_superclass:0.4` — ~45s on CPU).
   - Default arms (`--arms` defaults to the original 5 mainline A arms `label_ce,mcr2_hard,flat_zentropy_ce,hier_zentropy_ce,hier_mcr2_ce`): `label_ce`, `mcr2_hard` (hard one-hot `y_noisy` `Rc - R_root`), `flat_zentropy_ce` (`label_cost` = `--flat-label-cost`, default `soft`), `hier_zentropy_ce` (`label_cost="soft"` + CE anchor), `hier_mcr2_ce` (`label_cost="none"` on 2-level `cond` + CE anchor).
   - **Opt-in extra arms (not in default `--arms`, for mainline A vs experiment B comparison):** `flat_mcr2_ce` (flat star `label_cost="none"` + CE control), `hier_mcr2_multirate_ce` (`hier_mcr2_ce` plus `--intermediate-rate-weight` on non-root internal rates in global `code_length`, `label_cost="none"`), `hier_zentropy_multirate_ce` (same on `hier_zentropy_ce`, `label_cost="soft"`). Flags `--intermediate-rate-weight` (default `1.0`) and `--info-cost-weight` (default `1.0`). All arms are evaluated identically by label-free k-means on clean `Z_test` matched to clean `y_te_fine` only in `evaluate_on_clean_test`.
5. **Opt-in fixed-`Z` paired multi-seed comparison of mainline A vs experiment B (global guards, local MM/BA, flat controls):**
   `python scripts/zentropy_experiments.py --experiment hierarchy-ablation --seeds 5 --noise-rate 0.4 --intermediate-rate-weight 1.0 --out-json runs/hier_ab.json`
   Compares `noisy_init`, `flat_{none,soft}`, `nested_local_{none,soft}` (unguarded local A) against `nested_guard{A,B}_{none,soft}` where `guardA` uses mainline A global `code_length` in the guard (`alpha=0`) and `guardB` uses B (`alpha=--intermediate-rate-weight`) on the same tree from the same corrupted label init. Leaves/skeleton from `groups` prior; `cond` initialized from corrupted `yn` (`smoothing=0.05`); clean labels only used for post-opt Hungarian metrics. `--noise-modes` accepts comma list from `clean,symmetric,mcr2_uniform,within_superclass,cross_superclass,pairflip` (default 4 noisy modes).
   - For real datasets use `--dataset cifar10|cifar100|mnist --data-root ./data` (`download=False` unless `--download` flag given; takes first `--train-samples` (`512`) and `--test-samples` (`256`) flattened images — raise on CIFAR-100 where `kf_total=100`).

## Headline findings (SIMULATED DATA ONLY — read `references/experiments.md` for full tables and caveats)

1. **Fixed-`Z` MM/BA (`zentropy_experiments.py --experiment fixed-z`, 12 fine classes on overlapping zero-mean 2D planes inside 8D coarse planes in `R^40`, 720 points, `eps=0.5`, single seed 11):**
   - Initial membership from `y_noisy` (rate `0.4`, fine flips `0.361–0.415`): fine ACC `0.585–0.639`.
   - Flat MM/BA (`label_cost="none"` pure `Rc` or `"soft"` `Lambda + Rc`, local `objective_history` non-increasing in all runs) lifts fine Hungarian ACC to `0.832–0.896` on modes with coarse corruption (`symmetric`, `mcr2_uniform`, `cross_superclass`), reaching coarse ACC `0.988–1.000`.
   - `label_cost="soft"` clearly helps `within_superclass` noise (coarse labels 100% clean): fine ACC `0.719` vs `0.643` (`label_cost="none"`) on flat, and `0.724` for nested all-node refinement (`code_length` `27.99 -> 27.24`). On modes that cross coarse groups, `"none"` is slightly better on flat trees (`0.875` vs `0.850` symmetric, `0.896` vs `0.861` cross-superclass).
   - **Failure we explicitly measured:** freezing noisy `cond[root]` (`refine_root=False`, `nested_leaf_only_mm_ba`) dropped fine ACC to `0.317–0.335` under cross-coarse noise (fine memberships `pi_l = pi_c * cond[c]` are multiplied by frozen `pi_c` from wrong coarse labels) and slightly dropped `0.615 -> 0.588` fine ACC on `within_superclass` even as NMI rose `0.629 -> 0.728` (argmax collapsed to 8 distinct fine labels; local objective weights `Lambda_c` by 1 not `P_c`).
2. **End-to-end `run_experiment.py` on affine nested subspaces (`make_affine_nested`, distinct cluster mean rays `mean_scale=5`, `fd=16` unit-norm features, 150 full-batch Adam steps, `ce_weight=2.0`, 2 seeds averaged, pure k-means on learned `Z_test` Hungarian-matched to clean labels):**
   - `label_ce` (CE on noisy `y_noisy`) drops fine k-means ACC to **`0.511`** (and its own classifier head to `0.492` clean fine accuracy) on `within_superclass@0.6` (realized fine flip `0.617`, coarse labels clean) and `0.766` on `symmetric@0.5` (realized flip `0.511`).
   - Compression-based arms preserve cluster geometry far better (`0.815–1.000` k-means fine ACC), with mixed winners by noise mode:
     `within_superclass@0.6` won by `hier_zentropy_ce` at **`1.000`** (vs `hier_mcr2_ce` `0.945`, `mcr2_hard` `0.933`);
     `symmetric@0.5` won by `hier_mcr2_ce` (`label_cost="none"`) at **`1.000`** (vs `hier_zentropy_ce` `0.939`, `mcr2_hard` `0.815`);
     `cross_superclass@0.4` tied by `hier_zentropy_ce` and `hier_mcr2_ce` at **`1.000`** (`flat_zentropy_ce` `0.999`).
     On clean labels (`clean@0.0`), `label_ce` and the three `*_ce` arms get `1.000` while pure hard `mcr2_hard` gets `0.907`.
   - Limits: synthetic affine clusters are already quite well separated (`mean_scale=5` vs `fine_scale=0.8`); 2 seeds, 150 steps, CPU only, zero real-dataset accuracy numbers reported.
3. **Resolution `eps` and tree granularity (`eps-sweep` and `split-merge`):**
   - On balanced orthogonal subspaces (`K=4` rank-3 subspaces in `d=16`, variance `2.0`, `bg=0.05`, one-hot hard `cond` -> `info_cost = ln 4 ≈ 1.3863`), population Cholesky rates match eigenvalue closed form to `7.1e-15` and `d_eff_root` falls strictly (`15.98` at `eps=0.05` to `0.266` at `eps=20`).
   - `G_pop` decreases monotonically across the tested grid `0.05..20` (`7.418 -> 1.443` at `eps=2` -> **`-0.976` at `eps=5`** and **`-1.383` at `eps=20`**): when `eps` is coarse enough that `R_root - Rc` shrinks below `Lambda` (`ln 4`), `G` turns negative. Sample `G` fluctuates (`8.350` vs pop `7.418` at `eps=0.05` on `240` points) — never mix population closed-form and sample `evaluate_tree` values.
   - `split-merge` on the same data (`label_cost="soft"`): initial 2-leaf k-means tree had `G = -0.001` at `eps=0.5` (`code 24.0408`); `top_down_split` accepted 2 splits to 4 leaves, driving `code_length` strictly along `[24.0408, 21.4897, 19.9039]` (`G = +4.1359` at `eps=0.5`). Re-evaluated at `eps=20` that same 4-leaf tree had `G = -0.6922`, and `bottom_up_merge` at `eps=20` collapsed it all the way to 1 root leaf (`code_length` `0.1316`, `G = 0.0`, monotone merge trace). Granularity decisions depend on `eps` and `label_cost`!

4. **Mainline A (default) vs option B (`intermediate_rate_weight` switch) — multi-seed SIMULATED tests (5 seeds fixed-`Z`, 6 seeds end-to-end; details in `references/experiments.md` "Mainline A vs option B"):**
   - **Conclusion: keep A as default; B is not better overall.** Do not pass `intermediate_rate_weight > 0` unless running an explicit ablation.
   - End-to-end on baseline separated geometry (`mean_scale=5.0`, 6 seeds, 150 steps): B (`hier_mcr2_multirate_ce`, `hier_zentropy_multirate_ce`) has negative paired `kmeans_fine_acc` diff vs A on 16 of 24 cells (`alpha` in `0.05, 0.2, 1.0` x 4 scenarios x 2 label costs), exact ties on 7, and positive mean diff on only 1 (`+0.02` to ceiling `1.000`). On `within_superclass@0.6` B drops A's `0.937`/`0.962` to **`0.45–0.52` for every tested `alpha`** (`0/0/6` W/T/L on every cell). On the overlap-heavy geometry (`mean_scale=0.5`), B's few `alpha=0.05` wins are non-monotone in `alpha` and vanish at `0.2` while flat `flat_mcr2_ce` beats both A and B hierarchies on average.
   - Fixed-`Z` global guard (`global_guard=True`) is regime-dependent with no net average gain: guard B vs guard A ties exactly on all 4 coarse-scrambling noise modes (`0.0000` diff, `5/5` ties), helps on `within_superclass` (`+0.028` `none`, `+0.103` `soft`, `5/5` wins — it accepts `cond[root]` moves A's guard vetoes), and **hurts on `clean`** (`1.000` -> `0.989`/`0.914` because A's guard protects clean initial labels by rejecting `20/20` moves). Both guards lose to mainline A's default unguarded local MM/BA (`global_guard=False`, average over 6 modes `0.832–0.851` vs guarded `0.744–0.747`).

## Common pitfalls and do's

- **`label_cost="hard"` vs `"soft"` vs `"none"`:** do not confuse `hier_mcr2_ce` (`label_cost="none"` — zero `Lambda`) with `label_cost="hard"` (`Lambda = H(p)`).
- **Shape mismatch:** passing `x` `(m, d)` rows into `evaluate_tree` instead of `x.T` `(d, m)` treats `m` as feature dimension `d` and runs Cholesky on `m x m` (slow, wrong `R`!). Always check `z.shape == (d_feat, batch_size)` for `evaluate_tree` and `points.shape == (m, d)` (rows) for `diagnostics.kmeans_labels` and `partition_opt` k-means uses `z` `(d, m)`.
- **`cond` vs leaf label probabilities vs `.label` values:**
  `cond[v]` has shape `(m, len(v.children))` whose columns are the **children of internal node `v`** (not fine labels in general).
  Use `leaf_probs_from_membership(st.membership, root, num_classes)` to sum leaves' `pi_l` into `(m, num_classes)` columns indexed by
  `leaf.label` — this raises `ValueError` if any leaf `.label` is missing (`None`) or outside `[0, num_classes)`. For non-contiguous
  fine labels (e.g. `[10, 20, 5, 30]`), either relabel them to `0..K-1` first or pass a `num_classes` larger than `max(label)+1` and slice
  the active columns. (`cond_from_labels(root, y_fine)` also requires every leaf `.label` unique and every `y_fine[i]` equal to some leaf `.label`.)
- **Checkpoint/evaluation hygiene:** never select epochs or hyperparameters using clean test labels when training with corrupted labels (`run_experiment.py` trains fixed `steps` and evaluates only at the end).
- **Hungarian matching:** `partition_metrics` (`diagnostics.py`) is pure Python/PyTorch (no scipy/sklearn required); `clustering_accuracy` uses pure-Python Hungarian implementation (exact for tested sizes; cubic in cluster count, which is `K`, not `m`).
- **No labels under `torch.no_grad()` for training losses:** compute `evaluate_tree` under grad for backprop, and use `torch.no_grad()` only for inference before `kmeans_labels(zte.T, ...)` (`kmeans_labels` itself detaches `points`).
- **Never `copy.deepcopy` trees with grad tensors:** use `clone_tree` (`hierarchy.py`) which reconstructs nodes manually and clones `cond` tensors (`detach=True` by default so gradients are dropped cleanly; pass `detach=False` to keep the autograd graph when continuing optimization through the copy).

## References (read when needed)

- `references/theory.md` — proofs of P1 (`code_length = Rc + info_cost`), `G` three forms, chain rule and `info_cost = I(L; sample)` for `label_cost="soft"` (non-double-counting weighted by `pi_v(i)`), `0 <= Lambda_v <= H(p)`, convexity of `Lambda` in `Q` for fixed `pi_v`, `DeltaR >= 0` concavity proof, `d_eff = dR / d ln(1/eps)` formula, exact orthogonal-subspace closed form (`orthogonal_balanced_closed_form`), and Section 10 (mainline A default vs option B switch, fixed-`pi_l` topology invariance of A vs non-invariance of B, 2-level `DeltaR_c` decomposition).
- `references/optimization.md` — local objective `L_v(Q)` vs global `code_length` (when they match, why global `sweep_code_lengths` is not guaranteed monotone, exact merge delta `P_target*(R_target - Z_target_old)` and exact split delta derivation), `optimize_cond_mm_ba` KL-proximal surrogate proof of non-increasing history, `q_floor`/`uniform_mix` semantics, k-means init, end-to-end `-G` + CE recipes and permutation-symmetry pitfalls.
- `references/bridge.md` — exact `mcr2` source formulas (`--eps` is `eps^2`, `loss.py` empirical loss `Rc - gam2*R_disc` with `gam1` inside `logdet`, `sparse2coarse` match, `default_corrupt` redraw semantics, `m x m` memory cost and `.cuda()` pitfalls), exact bridge formula `eps_ours = sqrt(eps_mcr2)` (numerically verified to `~2e-9` incl. mcr2's `1e-8` trace floor); exact ZENN code equations (`Fe3Pt` free energy `sum p_k F_k + k_B T sum p_k log p_k` with `KLDivergenceLoss`/JS symmetrized KL + 2nd-derivative penalty, and classification `E_net`/`S_net`, `S_pos = softplus`, `scores = -(E - T*S_pos)/(k_B*(T+eps)) - (S_pos/(100 k_B))^2`, `qT = softmax(-5*CE)` loss, hardcoded `cuda` devices) contrasted honestly with our Cholesky `R` and `Lambda`. Dataset tables, file layouts, safe extraction, offline rules.
- `references/experiments.md` — full measured tables for the 4 baseline CPU experiments and the multi-seed mainline-A vs option-B experiments on simulated data (exact commands, settings, hyperparameters, noise realized flips, ACC/NMI/ARI/purity, `code_length`/`G` traces, wall times, `max_abs_diff` to closed forms), detailed failure analyses, tuning notes, and how to run real CIFAR/MNIST offline responsibly without conflating label-free k-means ACC and classifier accuracy.
