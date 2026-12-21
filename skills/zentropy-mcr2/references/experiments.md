# Experiments: measured evidence, honest limits, and reproducible CPU commands

**Read this before quoting any number from this skill.**

- All numeric results in this file are **simulated synthetic data** (`data_source` in every script's
  JSON output explicitly says `synthetic ... (simulated)` or similar). None of the tables below are
  real CIFAR-10, CIFAR-100, or MNIST benchmarks.
- **No real-dataset accuracy claims are made in this skill.** Real-dataset loaders (`load_dataset` in
  `scripts/train_model.py`) are offline-first (`download=False` default). In the environment where these
  results were recorded, real CIFAR/MNIST files were not present on disk and downloads were not requested
  (and outbound network to dataset hosts is normally blocked). Real-data loaders are validated by unit
  tests on tiny synthetic pickle/IDX fixture files plus tests that `download=False` raises `FileNotFoundError`
  without network calls, never by reported CIFAR/MNIST numbers here.
- **Environment recorded:** CPU-only PyTorch (`torch.cuda.is_available() == False`; wheel build `2.14.1`,
  CPU tensors `float64` for math/fixed-`Z` tests and `float32` for encoder runs), `torch.set_num_threads(min(4, ...))`,
  running under Python `3.11.2`. Note the repository's `pyproject.toml` declares `requires-python = ">=3.13"`:
  code here avoids 3.12+/3.13-only syntax and is tested on both interpreters where available, but the measured
  runs below ran on the Python `3.11.2` + `torch 2.14.1` environment used to execute the scripts.
- Each experiment's script prints measured values and writes them to `--out-json` (which you can save anywhere
  on your filesystem; examples below write under a local `runs/` directory that you should not confuse with
  real-data results — the script's `data_source` field labels simulated vs real).

All commands below are run **from `skills/zentropy-mcr2/`** (the skill root directory), e.g.:
`python scripts/zentropy_experiments.py --experiment fixed-z --out-json runs/fixed_z.json`.
Each script keeps heavy `import torch` inside functions, so `--help` returns in `~0.04s` and never imports heavy deps at parse time.

---

## Experiment 1: `fixed-z` — unsupervised local MM/BA refinement on fixed synthetic features

Command (defaults, all defaults were used for the numbers below):
`python scripts/zentropy_experiments.py --experiment fixed-z --out-json runs/fixed_z.json`

Setup (simulated):
- Geometry: `make_nested_subspaces(num_coarse=4, num_fine_per_coarse=3, coarse_rank=8, fine_rank=2, ambient_dim=40)`
  (fine label values permuted by `seed+777` so `groups[c]` holds non-contiguous fine labels; coarse subspaces mutually
  orthogonal, rank 8; fine planes rank 2 inside each coarse plane).
- Sampling (`NestedHierarchy.sample`): `60` samples per fine leaf (`m = 720` points), `fine_scale = 1.5` variance
  along fine 2D planes, `parent_spread = 0.4` along the remaining `8 - 2 = 6` coarse directions (`Ep`), isotropic
  background `noise_std = 0.08` (`--bg-std`), `d = 40` ambient dims. Note fine planes are **zero-mean nested subspaces**
  (`mean = 0` for every class — overlapping through origin!) — Euclidean k-means on raw `z` would have all centroids near 0.
- Initial memberships `cond0 = cond_from_labels(root, y_noisy, smoothing=0.05)` (`smoothing=0.05` on all internal `cond` nodes).
- Four noise modes at `rate = 0.4` (`seed=11`, per-mode corruption seed `seed + 1000 + mi*31`):
  `symmetric`, `mcr2_uniform`, `within_superclass` (needs `coarse_of_fine`, coarse labels **100% clean**), `cross_superclass`.
- Five arms evaluated at fixed `Z`, `eps = 0.5`:
  1. `mcr2_hard_init`: hard one-hot `y_noisy` baseline (`predicted = y_noisy`).
  2. `flat_mcr2_rc_mm_ba`: star tree `make_flat_tree(12)`, `optimize_cond_mm_ba` on root `cond` (`pi_parent = 1`, `50` iters,
     `eta0 = 10.0`) with **`label_cost = "none"`** -> minimizes `Rc` (`sum_c p_c R_c` with `t_root = m` -> `p_c = P_c`, pure MCR2 compression).
  3. `flat_zentropy_mm_ba`: same flat star tree, **`label_cost = "soft"`** local objective `Lambda_root + Rc` (label-info cost on `cond` routes).
  4. `nested_leaf_only_mm_ba`: 2-level tree `build_label_tree(groups)`, `refine_tree_local_mm_ba` with `refine_root=False`
     (`4` sweeps, `15` iters/node, `eta0 = 10.0`, **`label_cost = "soft"`**), i.e. root `cond[root]` frozen at noisy init.
  5. `nested_zentropy_mm_ba`: same 2-level tree, `refine_root=True` (`cond[root]` also refined), `label_cost = "soft"`.
- Prediction & metrics: arms 2–3 predict leaf `.label` of `argmax` root `cond`; arms 4–5 predict leaf `.label` of `argmax`
  over all leaf memberships `pi_l` from `propagate_pi` (so arm 4's fine leaf `pi_l = pi_c * cond[c]` multiplies by frozen `pi_c`).
  Metrics (`partition_metrics` vs clean ground-truth labels) are Hungarian-matched `acc`, `purity`, `nmi`, `ari` — permutation-invariant.

**Measured results (one run, `seed = 11` — not multi-seed averaged, single sample of 720 points):**

Noise flips (realized fraction of training labels changed):
- `symmetric` (rate 0.4): fine flip `0.415`, coarse flip `0.338`.
- `mcr2_uniform` (rate 0.4): fine flip `0.361`, coarse flip `0.289` (expected fine flip `0.4 * 11/12 = 0.367`; redraw can re-draw same class).
- `within_superclass` (rate 0.4): fine flip `0.385`, coarse flip **`0.000`** (coarse labels 100% uncorrupted by construction).
- `cross_superclass` (rate 0.4): fine flip `0.414`, coarse flip `0.414` (any label change changes coarse group by design).

Fine ACC (`acc`, Hungarian), fine NMI, and fine ARI (`coarse ACC` shown last):

| Noise mode | Metric | `mcr2_hard_init` | `flat_mcr2_rc_mm_ba` (`none`) | `flat_zentropy_mm_ba` (`soft`) | `nested_leaf_only_mm_ba` (`soft`, root fixed) | `nested_zentropy_mm_ba` (`soft`, all refined) |
|---|---|---|---|---|---|---|
| `symmetric` (0.4) | fine ACC / NMI / ARI | 0.585 / 0.358 / 0.295 | **0.875 / 0.827 / 0.752** | 0.850 / 0.797 / 0.708 | **0.335 (FAIL)** / 0.441 / 0.264 | 0.840 / 0.788 / 0.693 |
| | coarse ACC | 0.662 | **1.000** | **1.000** | 0.662 | **1.000** |
| `mcr2_uniform` (0.4) | fine ACC / NMI / ARI | 0.639 / 0.424 / 0.364 | 0.849 / 0.807 / 0.713 | 0.832 / 0.789 / 0.684 | **0.321 (FAIL)** / 0.518 / 0.320 | **0.853** / **0.805** / 0.715 |
| | coarse ACC | 0.711 | 0.994 | 0.999 | 0.711 | **1.000** |
| `within_superclass` (0.4) | fine ACC / NMI / ARI | 0.615 / 0.629 / 0.400 | 0.643 / 0.646 / 0.429 | 0.719 / 0.696 / 0.526 | **0.588** / **0.728** / 0.537 | **0.724 / 0.699** / 0.530 |
| | coarse ACC | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| `cross_superclass` (0.4) | fine ACC / NMI / ARI | 0.586 / 0.396 / 0.300 | **0.896 / 0.842 / 0.790** | 0.861 / 0.811 / 0.728 | **0.317 (FAIL)** / 0.470 / 0.261 | 0.863 / 0.811 / 0.729 |
| | coarse ACC | 0.586 | 0.988 | **1.000** | 0.586 | **1.000** |

Local monotonicity and global code lengths from the run:
- All `flat_mcr2_rc_mm_ba` and `flat_zentropy_mm_ba` local objective histories are non-increasing (`local_objective_monotone=True` for all 8 flat runs).
- Flat MM/BA objective traces (`L` from first post-mix iterate to last accepted iterate):
  - `symmetric`: `none` `41.01 -> 24.87`; `soft` `43.19 -> 27.06`.
  - `mcr2_uniform`: `none` `39.65 -> 25.14`; `soft` `41.82 -> 27.08`.
  - `within_superclass`: `none` `32.52 -> 25.84`; `soft` `34.71 -> 27.26`.
  - `cross_superclass`: `none` `41.27 -> 25.18`; `soft` `43.45 -> 26.96`.
- Global tree `code_length` (and gain `G` evaluated with `label_cost="soft"`) for `nested_zentropy_mm_ba` (`refine_root=True`):
  `40.33 -> 27.09` (`G` `11.37 -> 24.61`) on `symmetric`; `38.60 -> 26.96` (`G` `13.10 -> 24.74`) on `mcr2_uniform`;
  `27.99 -> 27.24` (`G` `23.72 -> 24.46`) on `within_superclass`; `40.95 -> 26.95` (`G` `10.75 -> 24.75`) on `cross_superclass`.
  (Note: global `code_length` decreased in all 4 runs of arm 5 here, but as explained in `optimization.md` Section 2,
  per-sweep `sweep_code_lengths` is NOT theoretically guaranteed monotone for local proxy updates — measure, don't assume.)

What `fixed-z` supports — and what it refutes:
1. **Fixed-`Z` local compression (`Rc` with `label_cost="none"`, or `Lambda + Rc` with `"soft"`) recovers subspace structure from strongly corrupted labels.** On flat `cond` warm-started at 0.05-smoothed `y_noisy` (fine ACC `0.585–0.639`), MM/BA lifts fine clustering ACC to `0.83–0.90` on modes that corrupt coarse groups (`symmetric`, `mcr2_uniform`, `cross_superclass`), even without ever seeing clean labels in the objective! Coarse accuracy rises to `0.988–1.000` (recovering true coarse clusters geometrically, Hungarian-matched so label permutation is free). Note `mcr2_hard_init` is just noisy-label `y_noisy` (`mcr2_hard` init, not learned features), so we do not claim fixed-`Z` MM/BA beats trained MCR² networks — it refines memberships on *fixed* features.
2. **Entropy-cost term (`label_cost="soft"`) helps specifically on within-superclass confusion where coarse routing is clean.** When noise stays inside the true coarse group (`within_superclass` rate 0.4, coarse ACC `1.000`), adding `"soft"` `Lambda` improves flat fine ACC from `0.643` (`label_cost="none"`) to **`0.719` (+7.6 points)** and nested all-node refinement reaches **`0.724` (+8.1 points over `none` flat, best in row)**. On noise that crosses coarse groups, pure `Rc` (`"none"`) is slightly better on flat trees (`0.875` vs `0.850` symmetric, `0.849` vs `0.832` `mcr2_uniform`, `0.896` vs `0.861` cross-superclass). So `Lambda` is not a universal free lunch — it is a regularizer whose benefit depends on what structure is already shared with geometry.
3. **Freezing noisy coarse `cond[root]` (`nested_leaf_only_mm_ba`) is a clear failure mode — report it, don't hide it.**
   Freezing `cond[root]` at the noisy labels (`refine_root=False`) and optimizing only fine-level `cond[c]` with `"soft"` local objective **collapsed fine Hungarian ACC from `0.585–0.639` down to `0.317–0.335` in the three modes with cross-coarse noise** (`symmetric`, `mcr2_uniform`, `cross_superclass`), even though `NMI` on symmetric rose (`0.358 -> 0.441`)!
   Mechanism (verified by math and inspection):
   - Every leaf membership is `pi_l(i) = pi_c(i) * cond[c][i, l_local]` with `pi_c` fixed from `cond[root]` (smoothed to `~0.95` on noisy coarse `c_noisy` and `~0.0125` on every other coarse group). Because `sum_{l in Leaves(c)} pi_l(i) = pi_c(i)`, leaves of the true coarse group `c_true` have total weight at most `pi_{c_true}(i) ≈ 0.0125` for a misrouted point, while leaves in `c_wrong` share `pi_{c_wrong}(i) ≈ 0.9625` (best single leaf in `c_wrong` gets at least `pi_{c_wrong}/3 ≈ 0.32` weight in expectation over uniform routing — ~26x bigger!). So `argmax_l pi_l(i)` is structurally trapped in the wrong coarse group, and locally optimizing `cond[c_wrong]` reorganizes points inside `pi_{c_wrong}` (including foreign-subspace points) into locally compressible leaves of `c_wrong`.
   - Even on `within_superclass` (where `cond[root]` is 100% right on coarse groups, coarse ACC `1.000`), `nested_leaf_only_mm_ba` with `label_cost="soft"` dropped fine ACC `0.615 -> 0.588` while raising `NMI` (`0.629 -> 0.728`) and `ARI` (`0.400 -> 0.537`): in a direct re-check with the exact recorded arguments, only **`8` distinct fine labels** appeared among the 12 `argmax` predictions (cluster consolidation into fewer fine groups raises per-cluster overlap NMI/ARI while Hungarian one-to-one matching loses the merged true fine classes!). Also global `code_length` can increase locally (`27.99 -> 28.71` in that re-check) because `local_node_objective` weights `Lambda_c` by `1` instead of global `P_c` and changing `cond[c]` changes downstream `pi_l`.
   - Lesson: if you keep coarse supervision noisy, refine the root `cond[root]` too (arm 5 did and reached `0.724` fine ACC / `1.000` coarse ACC), and never equate `NMI` increase with `ACC` increase.

Caveat on Hungarian metrics in `fixed-z`: Hungarian `acc` on `.label`-predicted fine classes is permutation-invariant and happens to agree numerically with label-aligned `(pred == y_fine).mean()` in these runs (e.g. `pur` equals `acc` to 3 decimals), so `acc` reflects genuine cluster-label recovery here, not just optimal re-labeling.

---

## Experiment 2: End-to-end encoder training (`run_experiment.py`) on well-separated affine nested geometry

Command (all defaults used):
`python scripts/run_experiment.py --out-json runs/run_experiment.json`

Setup (`data_source` in JSON: `"synthetic affine nested subspaces (simulated; NOT real CIFAR/MNIST data)"`):
- Geometry `make_affine_nested(num_coarse=4, num_fine_per_coarse=3, coarse_rank=4, fine_rank=2, ambient_dim=40, fine_label_order=None, seed=123)`:
  - Fine labels `0..11` permuted across coarse groups by fixed `seed+1009` permutation -> `groups` are non-contiguous fine label lists!
  - 4 mutually orthogonal coarse planes `U_c` of rank 4; each fine class has a plane of rank `fine_rank=2` inside `U_c` (variance `fine_scale^2` with `fine_scale=0.8` along `fine_rank=2` dims and `parent_spread=0.2` along the other `2` dims of `U_c`) **plus a distinct unit-norm mean offset `mean_scale * mu_fl` (`mean_scale=5.0`) along an orthonormal ray `mu_fl` orthogonal to ALL coarse subspaces** (`4*4 + 12 = 28 <= 40` dims used), plus Gaussian noise `bg_std=0.03`. Hence classes occupy well-separated affine clusters in `R^40` (`mean_scale=5` >> `fine_scale=0.8`).
- Splits: `720` train (`60`/fine class) and `480` clean held-out test (`40`/fine class), generated with seeds `data_seed+101` and `data_seed+202` from the same geometry.
- Encoder: `MLPEncoder(in_dim=40, feat_dim=16, hidden=64, normalize=True)` -> features `z` of shape `(16, batch)` with **unit-L2-norm columns** (`F.normalize` on rows of `h` `(batch, 16)`).
- Training: full-batch `Adam(lr=5e-3)` for `150` steps (`--steps=150`), **`ce_weight = 2.0`** (`--ce-weight`), `eps = 0.45` (`d_feat / eps^2` factor in coding rate). Only training labels are corrupted (`y_noisy` per scenario & seed); clean test labels (`y_te_fine`) are never touched during training and never used to select checkpoints.
- Five arms (loss formulas exactly as implemented in `run_experiment.py:train_one_arm`):
  | Arm | What loss uses | Formula minimized |
  |---|---|---|
  | `label_ce` | `model.clf` linear head on `z.T` (`fd -> kf_total`) | `F.cross_entropy(clf(z.T), y_noisy)` |
  | `mcr2_hard` | hard one-hot `Pi` from `y_noisy` on flat star tree `make_flat_tree(kf_total)` | `st.code_length - st.r_root` with `label_cost="none"` -> `Rc - R_root` = **negative of MCR2 coding gain** (supervised hard MCR² using noisy labels) |
  | `flat_zentropy_ce` | router `softmax(model.clf(z.T))` on flat star tree, `--flat-label-cost` default `"soft"` | `(st.code_length - st.r_root)` (`label_cost="soft"`) `+ ce_weight * NLL(leaf_probs, y_noisy)` |
  | `hier_zentropy_ce` | router heads `r0` (`fd -> 4` coarse logits on root of `build_label_tree(groups)`) and `r1[c]` (`fd -> 3` fine logits for each coarse child) -> `cond_hier(z)` (`cond` over children of `root` and `cond` over fine leaves of each coarse node) | `evaluate_tree(..., label_cost="soft")`: `code_length - r_root = (Rc + sum P_u Lambda_u) - R_root`, `+ ce_weight * NLL(leaf_probs, y_noisy)` |
  | `hier_mcr2_ce` | same hierarchical router `cond_hier(z)` on `root_hier` (`cond` factorized through coarse nodes) | `evaluate_tree(..., label_cost="none")` -> `code_length - r_root = Rc - R_root` (NO `Lambda` entropy term in loss; `pi_l` still factorized through coarse `cond`), `+ ce_weight * NLL(leaf_probs, y_noisy)` |

  Note carefully:
  - `hier_mcr2_ce` uses **`label_cost="none"`** (not `"hard"`), so its coding term is `Rc - R_root` on hierarchical leaf memberships, whereas `hier_zentropy_ce` adds the `"soft"` label-info cost `info_cost` (`Lambda` terms). Comparing `hier_zentropy_ce` vs `hier_mcr2_ce` isolates the effect of including `Lambda` (`info_cost`) in a matched two-level router architecture and CE anchoring!
  - All four `*_ce` arms anchor leaf permutation with CE on `y_noisy` (`ce_weight = 2.0`); `mcr2_hard` uses noisy `y_noisy` directly in hard `Pi` (one-hot `Pi` inherently tied to class `j = y_noisy` via `make_flat_tree` so permutation is anchored to noisy labels too).
  - Why `label_cost="soft"` `Lambda` is a mild part of `code_length` here: with CE pushing `cond` toward one-hot on clusters, `Lambda_v = H(p_{.|v}) - mean H(cond[v])` approaches `H(p_{.|v})` (`info_cost -> H(P_leaf)`).
- **Uniform label-free evaluation across all 5 arms on held-out clean test features `zte`:**
  pure-PyTorch `kmeans_labels(zte.T, k=kf_total, n_iters=25, seed=1234)` on rows of `zte.T` (12 clusters for 12 fine classes — k-means never sees any labels), then Hungarian-matched `partition_metrics(y_te_fine, pred_km)` (`acc` fine ACC, `purity`, `nmi`, `ari`).
  Only for `label_ce` do we additionally print a **separate, clearly labeled** reference `(classifier_direct_fine_acc)` = `(model.clf(zte.T).argmax(-1) == y_te_fine)` — that head is NOT trained by the other 4 arms, so its direct accuracy is never mixed into uniform comparisons.
- Seeds averaged: **2 seeds** (`--seeds 2`) per scenario/arm — small number of seeds, expect `0.01–0.05` variance on borderline numbers. Scenario list default: `clean:0.0`, `symmetric:0.5`, `within_superclass:0.6`, `cross_superclass:0.4`. Total wall time measured: **`44.71s`** on CPU for the entire 4-scenario x 5-arm x 2-seed grid.

**Measured results (mean over 2 seeds; `fine ACC / purity / NMI / ARI` all from uniform label-free k-means on `Z_test`):**

| Scenario (requested noise, realized fine flip avg) | `label_ce` | `mcr2_hard` | `flat_zentropy_ce` | `hier_zentropy_ce` | `hier_mcr2_ce` |
|---|---|---|---|---|---|
| `clean@0.0` (flip `0.000`) | 1.000 / 1.000 / 1.000 / 1.000 | 0.907 / 0.927 / 0.958 / 0.893 | 1.000 / 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 / 1.000 |
| `symmetric@0.5` (realized fine flip `0.511`) | 0.766 / 0.783 / 0.759 / 0.645 | 0.815 / 0.850 / 0.899 / 0.787 | 0.940 / 0.958 / 0.982 / 0.945 | 0.939 / 0.958 / 0.982 / 0.945 | **1.000 / 1.000 / 1.000 / 1.000** |
| `within_superclass@0.6` (realized fine flip `0.617`, coarse clean) | **0.511** / 0.568 / 0.724 / 0.465 | 0.933 / 0.950 / 0.975 / 0.935 | 0.923 / 0.939 / 0.965 / 0.911 | **1.000 / 1.000 / 1.000 / 1.000** | 0.945 / 0.958 / 0.983 / 0.947 |
| `cross_superclass@0.4` (realized fine flip `0.385`) | 0.850 / 0.875 / 0.893 / 0.814 | 0.854 / 0.889 / 0.941 / 0.844 | 0.999 / 0.999 / 0.998 / 0.998 | **1.000 / 1.000 / 1.000 / 1.000** | **1.000 / 1.000 / 1.000 / 1.000** |

`label_ce` direct classifier head accuracy on clean test (`model.clf` argmax vs clean `y_te_fine` — only trained on `label_ce` arm):
- `clean@0.0`: `1.000` (matching its `1.000` k-means).
- `symmetric@0.5`: `0.834` vs k-means `0.766` (direct head slightly better than k-means on CE features here).
- `within_superclass@0.6`: **`0.492`** on clean test — `label_ce` memorized corrupted fine labels so its own classifier head gets barely `49.2%` clean fine accuracy on this affine geometry, and its learned features have collapsed subspace clustering to `0.511` k-means ACC! Meanwhile `within_superclass` leaves coarse labels 100% clean (it flips within the 3 fine classes of each superclass), yet pure fine-label CE degrades badly because nothing distinguishes coarse truth from fine noise in flat CE.
- `cross_superclass@0.4`: `0.938` vs k-means `0.850` — notable example: a CE-trained linear head on CE-trained features classifies clean test labels at `0.938` label-aligned accuracy while k-means on its features gets Hungarian `0.850` (CE classifier separability != Euclidean cluster compactness for k-means; never assume linear-probe/classifier accuracy equals k-means ACC!).

What `run_experiment.py` supports — and limits:
1. **Robust geometry formation vs noisy-label memorization.** On this clean synthetic geometry where ground-truth classes are well-separated affine subspaces, compression-based objectives (`Rc - R_root` in `mcr2_hard`, and `code_length - R_root` variants) shape features `Z` whose **label-free k-means clusters** match clean test fine labels far better (`0.815–1.000` ACC) than training pure CE on corrupted fine labels (`0.511` on `within_superclass@0.6`, `0.766` on `symmetric@0.5`).
2. **Hierarchical factorization and `label_cost` choice matter differently per noise regime (mixed wins, not uniform dominance):**
   - On `within_superclass` (`0.6` rate, fine classes inside same coarse plane confused): `hier_zentropy_ce` (`label_cost="soft"`) reaches **`1.000` across all 4 metrics**, whereas `hier_mcr2_ce` (same router, `label_cost="none"`) gets `0.945` and flat `flat_zentropy_ce` gets `0.923`. This is the cleanest controlled evidence in this skill for the `"soft"` entropy/information cost term on label trees helping preserve fine clusters under within-superclass confusion. Honest caveat: 2 seeds, 150 steps, `ce_weight=2.0`, synthetic data — do not extrapolate magnitude to real images!
   - On `symmetric@0.5`: `hier_mcr2_ce` (`label_cost="none"`!) reaches `1.000` while `hier_zentropy_ce` gets `0.939` and `flat_zentropy_ce` gets `0.940` — here `Lambda` slightly slows perfect separation at 150 steps. On `cross_superclass@0.4` `hier_zentropy_ce` (`1.000`) beats `flat_zentropy_ce` (`0.999`) by rounding difference (`0.001`), basically tied with `hier_mcr2_ce` (`1.000`).
   - On `clean@0.0`, pure hard MCR² (`mcr2_hard`) gets `0.907` k-means ACC vs `1.000` for all `*_ce` arms: without CE anchoring, hard MCR² `Rc - R_root` on a 150-step MLP on 720 points leaves slightly softer feature clusters for Euclidean k-means (`k=12`), and `label_ce` is unnecessary noise-free — CE anchoring helps cluster compactness even on clean data!
3. **Why `kmeans_labels` (Euclidean) is used on `make_affine_nested` (`run_experiment.py`) but not on `make_nested_subspaces` (`fixed-z`):**
   Zero-mean nested subspaces (`make_nested_subspaces`) all pass through the origin (every class has mean ~`0`), so Euclidean k-means (which partitions by Voronoi cells of centroids) merges overlapping planes regardless of `Z` unless the encoder translates clusters apart. `make_affine_nested` explicitly separates fine classes with distinct means (`mean_scale=5` along 12 mutually orthogonal rays perpendicular to the 4 coarse planes), making Euclidean k-means meaningful on `Z`. Even on raw features `x` before training, Euclidean separation is high (~`0.875` raw fine k-means ACC observed in geometry prototype) — so report numbers as *relative to this well-separated synthetic setting*, not as evidence of subspace learning from overlapping zero-mean manifolds by end-to-end training (for overlapping zero-mean subspaces we used fixed-`Z` MM/BA on `pi` memberships in Experiment 1 instead — see `bridge.md`/notes on geometry choice).

---

## Experiment 3: `eps-sweep` — resolution `eps`, effective dimension `d_eff`, and negative `G` at large `eps`

Command (all defaults used):
`python scripts/zentropy_experiments.py --experiment eps-sweep --out-json runs/eps_sweep.json`

Setup (`data_source`: synthetic orthogonal Gaussian subspaces): `make_orthogonal_benchmark` with `num_subspaces = K = 4`,
`rank = r = 3`, `ambient_dim = d = 16` (note `K*r = 12 <= 16`, so 12 signal dims + `4` purely background dims of variance `bg`),
subspace variance `s = variance = 2.0` (`Sigma_k = s U_k U_k^T + bg I_16` with `bg = background = 0.05`), `60` samples per subspace
(`240` points total). Flat star tree `make_flat_tree(4)` with **hard one-hot** `cond` = `one_hot(y)` (so `label_cost="soft"`
and `"hard"` give identical `info_cost = H(p) = ln 4 ≈ 1.3863` nats because `cond` rows are one-hot!).

Measured values (population covariances exact -> Cholesky `coding_rate_from_covariance` vs eigenvalue formula `orthogonal_balanced_closed_form`):
- `max |Cholesky(pop cov) - closed_form|` across all `R_root` and `R_leaf` values and all 8 `eps` = **`7.105e-15`**;
  max difference on `G` = **`1.066e-14`** (`closed_form` tests exact analytic eigenvalue formula in `theory.md` Section 9).
- Effective dimension of population root covariance `d_eff_root` is **strictly non-increasing** across all 8 `eps` (`15.984 -> 0.266`) and tends toward rank `12` at very small `eps` (slightly above `12` here — `15.98` at `eps=0.05` — because `bg=0.05` on the other `d - K*r = 4` background directions is still resolved at tiny `eps` once `d/eps^2 * bg >> 1`: at `eps=0.05`, `d/eps^2 = 16/0.0025 = 6400`, `a*bg = 320`, so background dims are resolved too and `d_eff` approaches **`d = 16`**, not `K*r = 12`! Important correction of intuition: with nonzero background variance `bg` on ALL `d` dims, `d_eff -> d = 16` as `eps -> 0`, not rank `K*r = 12`, unless `bg = 0`!).

| `eps` | `R_root` (pop Cholesky) | `R_leaf` pop (`Rc_pop` since balanced) | `G_pop = R_root - Rc_pop - ln 4` | `G_sample` (finite `m=240` via `evaluate_tree`) | `d_eff_root` (pop) |
|---|---|---|---|---|---|
| 0.05 | 60.5419 | 51.7373 | 7.418 | 8.350 | 15.984 |
| 0.10 | 49.4752 | 40.7078 | 7.381 | 8.291 | 15.937 |
| 0.20 | 38.4780 | 29.8552 | 7.237 | 8.066 | 15.755 |
| 0.50 | 24.4045 | 16.6545 | 6.364 | 6.853 | 14.716 |
| 1.00 | 14.8699 | 9.1013 | 4.382 | 4.532 | 12.553 |
| 2.00 | 7.3435 | 4.5139 | 1.443 | 1.467 | 8.917 |
| 5.00 | 1.8725 | 1.4619 | **-0.976** | **-0.964** | 3.248 |
| 20.00 | 0.1346 | 0.1312 | **-1.383** | **-1.383** | 0.266 |

Takeaways and honest limits:
- **Population Cholesky implementation and closed-form eigenvalue theory agree to `~7e-15`**, confirming `coding_rate_from_covariance` (`a = d/eps^2`, sum of `log` of Cholesky diagonal `= 0.5 logdet`) is correctly normalized.
- On this balanced orthogonal benchmark, `G_pop` is **monotonically decreasing over the tested grid `0.05` through `20`** (`7.418` down to `-1.383`) — do NOT claim we located an interior maximizing peak inside this grid; its maximum on the grid is at the leftmost point `eps = 0.05`. What we do verify cleanly is:
  (a) `G` falls roughly quadratically (`~1/eps^2` scaling of `R - Rc`) as `eps` grows (`7.418, 7.381, 7.237, 6.364, 4.382, 1.443` for `eps = 0.05..2`);
  (b) once `eps` is coarse enough (`eps >= 5` here), `R_root - Rc` drops **below** the marginal label entropy `ln 4 = 1.3863`, turning `G` **negative** (`-0.976`, `-1.383`), meaning the partition's total code length exceeds root coding (`code_length > R_root`) so splitting is penalized;
  (c) `d_eff_root(eps)` is strictly non-increasing in `eps` (verified across the sweep and tested by finite-difference derivative in pytest).
- **Finite-sample rates fluctuate appreciably from population rates** (`G_sample` `8.350` vs `G_pop` `7.418` at `eps=0.05` — difference `~0.93` nats with only `60` samples per 16D covariance). In `eps-sweep` the script prints and JSON-reports both explicitly so population theory numbers and sample-based `evaluate_tree` numbers are never conflated.

---

## Experiment 4: `split-merge` — greedy topology moves and resolution-dependent merging

Command (all defaults used):
`python scripts/zentropy_experiments.py --experiment split-merge --out-json runs/split_merge.json`

Setup (`data_source`: `"synthetic orthogonal Gaussian subspaces (simulated)"`):
- `make_orthogonal_benchmark(num_subspaces=4, rank=3, ambient_dim=16, variance=2.0, background=0.05, samples_per_subspace=60, seed=args.seed+5, dtype=float64)` (`args.seed = 11` -> benchmark seed `16`; `240` points on 4 orthogonal 3D planes).
- Initial tree `root` with **2** leaf children initialized with `cond[root] = weighted_kmeans_cond(z, ones, 2, seed=11)` (soft k-means memberships, not ground-truth labels!), leaves `label=None`, `label_cost="soft"`, `eps = args.eps = 0.5` for splitting.
- `top_down_split(z, root, cond, eps=0.5, max_depth=2, num_children=2, label_cost="soft", mm_iters=10, seed=11)` (note `max_depth=2` allows splitting depth-1 leaves so new leaves sit at depth `2`; `min_mass=1.0` default).
- Then hold that tree structure and `cond` fixed and re-evaluate at coarse resolution **`eps = 20.0`** (`coarse_eps = 20.0` hardcoded in script), then run `bottom_up_merge(z, root, cond, eps=20.0, label_cost="soft", accept_tol=1e-9)` **at `eps=20.0`**.

Measured numbers:
- Initial 2-leaf tree at `eps=0.5`: `code_len_root = 24.0408`, `G = -0.0010` (k-means 2-way partition slightly *worse* than coding the whole mixture at root once `Lambda` included: `code` slightly `> R_root`!).
- After `top_down_split` at `eps=0.5` (2 candidates attempted, **2/2 accepted** -> **4 leaves**):
  - `code_len_root` trace over `[initial, after accepted split 1, after accepted split 2]` = `[24.0408, 21.4897, 19.9039]` (**strictly decreasing**: `split_code_strictly_decreasing_on_accept = True` in JSON), and final `G` at `eps=0.5` = **`4.1359`** (up from `-0.0010` -> `G` increases by `+4.14`!).
  - `assert` in script confirmed accepted `code_after` sequence matches global `code_len_root` evaluated fresh after each accepted move within `1e-8`.
- Same 4-leaf tree re-evaluated at `eps = 20.0`: `code_len_root = 0.8239`, **`G = -0.6922`** (vs `G = +4.1359` at `eps=0.5`!).
  At coarse resolution the coding-rate expansion benefit `R_root - Rc` nearly vanishes (`~0.13` rate difference order) while `info_cost` (`sum P_u Lambda_u`) dominates (`> 0.8`), making the finer partition worse than coding at root!
- After `bottom_up_merge` at `eps=20.0`: **`3/3` internal merges accepted** (collapse of the 2 internal level-1 children plus collapsing root, taking `leaves` from `4` all the way back to **`1`** — `root` itself becomes a leaf!):
  - Final `code_len_root = 0.1316` at `eps=20` (dropped from `0.8239`), `G = 0.0000` (single leaf tree: `code_length = R_root` so `G = 0` by definition), and merge code trace monotone non-increasing (`merge_code_monotone = True`).

Takeaways:
- Global-`code_length`-guarded `top_down_split` and `bottom_up_merge` do exactly what is proven: accepted moves strictly decrease global `code_length` (and hence strictly increase `G` since `pi_root` is fixed to `1`), rejected moves leave `root` and `cond` unchanged (tests in `tests/zentropy-mcr2/` check `code_after == fresh evaluate_tree` `< 1e-10` and exact `cond` restore on reject).
- Split/merge decisions are **resolution- and objective-dependent**: the same 4-leaf structure is strongly beneficial at `eps=0.5` (`G=+4.14`) and undesirable at `eps=20` (`G=-0.69`), where `bottom_up_merge` happily collapses everything back to a single leaf (`G=0`). Changing `label_cost` from `"soft"` to `"none"` removes `info_cost` from acceptance and will change which merges are kept — always report `(eps, label_cost)` alongside any split/merge tree result.

---

---

## Mainline A (default) vs option B (intermediate coding rates): multi-seed paired experiments

**Everything in this section is SIMULATED data on CPU** (zero real CIFAR/MNIST numbers). Mainline **A** (`intermediate_rate_weight=0`,
`info_cost_weight=1` in `evaluate_tree`) stays the default. Option **B** adds `alpha * intermediate_rate_sum` (`alpha =
intermediate_rate_weight`, `intermediate_rate_sum = sum_{w internal, w != root} P_w R_w`) to global `code_length` only via explicit
switches. Clean held-out labels are **never** used in training, refinement objectives, or model/hyperparameter selection within a run
(all runs use fixed pre-set budgets: `150` steps end-to-end, `4` sweeps fixed-`Z` — no early stopping or tuning on test labels).

Two environments / entry points are used (`--arms` and default `--experiment fixed-z` are **unchanged**, so default runs still execute
mainline A only):
- `zentropy_experiments.py --experiment hierarchy-ablation` (fixed-`Z` paired multi-seed benchmark written for this ablation).
- `run_experiment.py` with `EXTRA_ARMS` listed explicitly in `--arms`:
  - `flat_mcr2_ce` — flat star tree (`make_flat_tree(kf_total)`), `label_cost="none"`, loss `(code_length - r_root) + ce_weight * CE` (matched flat MCR2+CE control, no `r0`/`r1` hierarchy routing).
  - `hier_mcr2_multirate_ce` — identical to `hier_mcr2_ce` (`root_hier` from `cond_hier`, `label_cost="none"`) **except** `evaluate_tree` gets `intermediate_rate_weight = --intermediate-rate-weight`.
  - `hier_zentropy_multirate_ce` — identical to `hier_zentropy_ce` (`label_cost="soft"`) **except** `evaluate_tree` gets `intermediate_rate_weight` and `info_cost_weight` (`--info-cost-weight`, `1.0` in all runs below).
  - Verified (`/home/user/exp_records/ab_e2e_alpha0_equivalence_check.json`): running `hier_mcr2_multirate_ce` and `hier_zentropy_multirate_ce` with `--intermediate-rate-weight 0.0` reproduces `hier_mcr2_ce` and `hier_zentropy_ce` **bit-for-bit on all 6 seeds x all 4 scenarios**. Also proved per-seed numbers do not depend on which other arms run alongside them in `--arms` (model init and optimizer RNG re-seeded by `sd = args.seed + 1009*s` at the start of `train_one_arm`; k-means uses a private generator with fixed `seed=1234`), so per-seed pairing `B(seed) - A(seed)` below is exact.

### B.1 Fixed-`Z` experiment `hierarchy-ablation` (simulated zero-mean nested subspaces, `float64`)

Commands (all other arguments at script defaults: `num_coarse=4`, `fine_per_coarse=3` -> `12` fine labels in `0..11` permuted per trial seed by `randperm` so fine labels are non-contiguous within coarse blocks, `coarse_rank=8`, `fine_rank=2`, `ambient_dim=40`, `samples_per_fine=60` -> `m=720` points in columns `(40, 720)`, `fine_scale=1.5`, `parent_spread=0.4`, `bg_std=0.08`, `eps=0.5`, `mm_iters=50` flat, `mm_sweeps=4`, `mm_iters_per_node=15` per internal node, `mm_eta=10.0`, base `--seed 11` with `trial_seed = 11 + 10007*i` for `i=0..4`):
```bash
# 5 seeds, all 6 canonical noise modes, rate=0.4, B guard weight alpha=1.0:
python scripts/zentropy_experiments.py --experiment hierarchy-ablation \
  --noise-modes clean,symmetric,mcr2_uniform,within_superclass,cross_superclass,pairflip \
  --noise-rate 0.4 --seeds 5 --intermediate-rate-weight 1.0 --info-cost-weight 1.0 \
  --out-json runs/ab_fz_a10.json
# Same with --intermediate-rate-weight 0.2; and separately rate=0.6 alpha=1.0 on default 4 noisy modes:
python scripts/zentropy_experiments.py --experiment hierarchy-ablation --noise-rate 0.6 --seeds 5 --intermediate-rate-weight 1.0 --out-json runs/ab_fz_r06_a10.json
```

Protocol (`hierarchy-ablation` JSON `protocol` field and `arm_descriptions` are the source of truth):
- Per `(trial_seed, mode)` pair, `make_nested_subspaces` draws fresh bases and samples `Z` (`NestedHierarchy.sample` returns `z` `(d, m)` column-major); `yn` is `y_fine` corrupted by `corrupt_labels(..., seed=trial_seed + 50000 + 131*offset[mode])` with **fixed canonical per-mode offset** (`clean:0, symmetric:1, mcr2_uniform:2, within_superclass:3, cross_superclass:4, pairflip:5`) so subsetting `--noise-modes` never changes `yn` on shared modes.
- Initial tree skeleton for all nested arms is the **true coarse grouping `ns.groups()`** (`build_label_tree(groups)` — prior coarse structure of fine labels given in the tree shape, not learned from clean labels inside this run), and `cond` is initialized from **corrupted training labels `yn`** (`cond_from_labels(root, yn, smoothing=0.05)`). Flat arms use `make_flat_tree(12)` initialized from `yn` (`smoothing=0.05`).
- Arms:
  - `noisy_init`: predicts `yn` directly (no optimization).
  - `flat_none` / `flat_soft`: `optimize_cond_mm_ba` on flat root with `label_cost="none"` or `"soft"` (`50` iters).
  - `nested_local_none` / `nested_local_soft`: `refine_tree_local_mm_ba` on the 2-level tree with `label_cost` `none`/`soft`, `refine_root=True`, **`global_guard=False`** (mainline A's default local mode).
  - `nested_guardA_none` / `nested_guardA_soft`: same `refine_tree_local_mm_ba` arguments with **`global_guard=True`** and mainline A global `code_length` in the guard (`intermediate_rate_weight=0`, `info_cost_weight=1`).
  - `nested_guardB_none` / `nested_guardB_soft`: identical local settings, `global_guard=True`, **B global `code_length`** in the guard (`intermediate_rate_weight=alpha` from flag, `info_cost_weight` from flag).
  - Global guard rule: keep node update iff global `code_length` changes by `<= +1e-12`, else revert `cond[v]` (records `global_guard_rejections`). Local `optimize_cond_mm_ba` history is non-increasing by safeguard regardless of guard.
- Metrics vs clean labels (post-optimization only): predicted fine label = `leaf .label` of `argmax` over propagated leaf memberships `pi_l` from `propagate_pi` (uniform argmax across leaves, all arms), Hungarian-matched `partition_metrics` -> `fine_acc`, `fine_nmi`, `coarse_acc`.

Measured noise flips at `rate=0.4` (averaged over 5 seeds; `coarse_flip = 0.000` only for `clean` and `within_superclass`):
`clean` (`0.000 / 0.000`), `symmetric` (`0.401 / 0.327`), `mcr2_uniform` (`0.366 / 0.288`), `within_superclass` (`0.403 / 0.000`), `cross_superclass` (`0.411 / 0.411`), `pairflip` (`0.398 / 0.347`).

**Fine Hungarian ACC (mean +- std over 5 seeds) at `rate=0.4`, `alpha=1.0`** (`alpha=0.2` gave **identical** fine ACC and guard rejection counts on every arm/mode — only `code_length_final` values reported for `guardB` differ by linear `alpha` rescaling):

| Mode | `noisy_init` | `flat_none` | `flat_soft` | `nested_local_none` (`global_guard=False`) | `nested_local_soft` (`global_guard=False`) | `guardA_none` | `guardB_none` | `guardA_soft` | `guardB_soft` |
|---|---|---|---|---|---|---|---|---|---|
| `clean` | 1.0000 | 0.9892 | 0.9142 | 0.9889 | 0.9144 | **1.0000** | 0.9889 | **1.0000** | 0.9144 |
| `symmetric` | 0.5992 | 0.8442 | 0.8289 | 0.8497 | 0.8306 | 0.7058 | 0.7058 | 0.7058 | 0.7058 |
| `mcr2_uniform` | 0.6344 | 0.8594 | 0.8294 | 0.8611 | 0.8419 | 0.7269 | 0.7269 | 0.7269 | 0.7269 |
| `within_superclass` | 0.5967 | 0.6225 | 0.6942 | 0.6247 | 0.6992 | 0.5967 | 0.6247 | 0.5967 | 0.6992 |
| `cross_superclass` | 0.5894 | 0.9050 | 0.8558 | 0.9114 | 0.8681 | 0.7258 | 0.7258 | 0.7258 | 0.7258 |
| `pairflip` | 0.6022 | 0.6286 | 0.5858 | 0.8678 | 0.8397 | 0.7111 | 0.7111 | 0.7111 | 0.7111 |
| **Average over 6 modes** | 0.6703 | 0.8081 | 0.7847 | **0.8506** | 0.8323 | 0.7444 | 0.7472 | 0.7444 | 0.7472 |

Guarded-arm mechanism details (measured `global_guard_rejections_mean` out of `4 sweeps * 5 internal nodes = 20` node proposals, and monotonicity):
- **Every** guarded arm had `sweep_global_monotone_all = True` and `local_monotone_all = True` (in both `alpha=1.0` and `alpha=0.2` runs and across all modes). Unguarded `nested_local_soft` (`global_guard=False`) had `sweep_global_monotone_all = False` on `clean` and `within_superclass` (its mean final global `code_length` `27.02` was slightly above its mean initial `26.95` on `clean`), which is expected because local `L_v` is not global `code_length`.
- `guardA` (`global_guard=True`, mainline A global `code_length`): rejects **`20/20`** node updates on `clean` (`code_length` frozen `24.84` / `26.95`) and **`20/20`** on `within_superclass` (`25.94` / `28.05`), so it **stays at initial labels** (`ACC=1.000` on clean, `ACC=0.5967` on `within_superclass`). On the 4 coarse-scrambling modes it rejects `16.0` (`none`) or `16.8–17.0` (`soft`) of `20` updates.
- `guardB` (`global_guard=True`, B global `code_length` with `alpha=1`): on `clean` and `within_superclass` its rejection counts match unguarded `nested_local` behavior at root (`grej = 0` for `none`, `1.8` for `soft` out of `20`) and its fine ACC becomes **numerically equal to unguarded `nested_local`** on those modes (`0.9889` vs `0.9889`, `0.9144` vs `0.9144`, `0.6247` vs `0.6247`, `0.6992` vs `0.6992`); on the 4 coarse-scrambling modes `guardB` has the **same final fine ACC and NMI** as `guardA` to 4 decimals (`diff = 0.0000`).

Paired `fine_acc` differences `guardB - guardA` (`alpha=1.0`, `n=5` seeds):
- `clean`: `none` `-0.0111` (`0W/0T/5L`), `soft` **`-0.0856`** (`0W/0T/5L`).
- `within_superclass`: `none` **`+0.0281`** (`5W/0T/0L`), `soft` **`+0.1025`** (`5W/0T/0L`).
- All four other modes (`symmetric`, `mcr2_uniform`, `cross_superclass`, `pairflip`): `0.0000` (`0W/5T/0L`) for both `none` and `soft` (`8` of `12` total `(mode, label_cost)` cells are exact ties).
- At `rate=0.6`, `alpha=1.0`, default 4 noisy modes (5 seeds; mean ACC `guardA_none` = `0.5386`, `guardB_none` = `0.5403`, unguarded `nested_local_none` = `0.6967`): `guardB - guardA` is `+0.0069` on `within_superclass` (`none`, `5W/0T/0L`) and `+0.0822` on `within_superclass` (`soft`, `5W/0T/0L` vs `guardA_soft` avg `0.5386` / `guardB_soft` avg `0.5592`), and `0.0000` (`0/5` ties) on `symmetric`, `mcr2_uniform`, `cross_superclass`.

Why this happens (traced on trial seed `11`, `within_superclass` `soft`):
- Local `L_root` on direct coarse children computes `sum_c p_{c|root} R_c` (coarse-group rates `R_c`); B's global `code_length` on a 2-level tree contains `alpha * sum_c P_c R_c` (`inter_rate_sum`), whereas mainline A's global `code_length` contains `sum_l P_l R_l` (leaf rates) and no coarse `R_c` (`theory.md` eq. (10d)).
- On `within_superclass` (`yn` coarse labels 100% clean), a local update of `cond[root]` can reduce `inter_rate_sum` by `-5.72` while raising A's `leaf_rate_sum + label_cost_sum` by `+0.66` before deeper `cond[c]` is updated. A's guard vetoes this root update (freezing `cond` at label init; once `cond[root]` is reverted, subsequent coarse updates also fail A's global guard), whereas B's guard credits the drop in `sum_c P_c R_c` and accepts it, allowing `cond[c]` updates to proceed and recover unguarded refinement.
- On `clean` labels, that same mechanism **overrides correct clean labels**: `yn = y_fine` already gives `ACC = 1.0`, A's global guard rejects all moves and **protects the clean labels (`1.000`)**, while B's guard accepts `cond` moves toward better local geometric compression and drops fine ACC to `0.989` / `0.914`.
- Mainline A's **default** local refinement never used a global `code_length` guard anyway (`global_guard=False`), and that default (`nested_local_*`) is far stronger on all noisy modes than either guarded variant (`avg` over 6 modes `0.851`/`0.832` vs `0.744`/`0.747`; e.g. `pairflip` fine ACC `0.868` (`none`) / `0.840` (`soft`) vs guarded `~0.711`).

Secondary fixed-`Z` control comparison (mainline A local hierarchy vs flat, `global_guard=False`):
- At `rate=0.4`, matched `nested_local` vs `flat` differ by tiny amounts on `clean` (`-0.0003` / `+0.0003`), `symmetric` (`+0.0056` / `+0.0017`), `mcr2_uniform` (`+0.0017` / `+0.0125`), `within_superclass` (`+0.0022` / `+0.0050`), `cross_superclass` (`+0.0064` / `+0.0122`) — and very large amounts on **`pairflip`** where `nested_local` beats `flat` by **`+0.2392`** (`none`, `0.8678` vs `0.6286`, `5W/0T/0L`) and **`+0.2539`** (`soft`, `0.8397` vs `0.5858`, `5W/0T/0L`).
- At `rate=0.6` (5 seeds), unguarded `nested_local` beats matched `flat` clearly on cross-coarse modes: `symmetric` `+0.0506` (`none`) / `+0.0725` (`soft`); `mcr2_uniform` `+0.0261` / `+0.0408`; `cross_superclass` **`+0.1853` / `+0.2247`** (all `5W/0T/0L` for `none` except `symmetric` `4/0/1`); on `within_superclass` (`coarse` clean) `nested_local` and `flat` are near chance for `none` (`0.414` vs `0.414`, diff `0.0000`) and `soft` helps both (`0.489` vs `0.484`, diff `+0.0058`).
- So the fixed-`Z` data supports **hierarchical local MM/BA (`global_guard=False`) over flat on pairflip/high-noise cross-coarse settings**, not switching global `code_length` to B.

### B.2 End-to-end encoder training (`run_experiment.py` A arms vs `EXTRA_ARMS` B arms)

Commands (run with `--dataset synthetic` explicitly — **simulated** affine nested subspaces, `NOT` real CIFAR/MNIST):
For each geometry `G`, A and controls were run once via `--arms label_ce,mcr2_hard,flat_zentropy_ce,hier_zentropy_ce,hier_mcr2_ce,flat_mcr2_ce` (`Arefs`) and B arms via `--arms hier_mcr2_multirate_ce,hier_zentropy_multirate_ce --intermediate-rate-weight {0.05, 0.2, 1.0}` (plus `--intermediate-rate-weight 0.0` in the verified equivalence check). Common settings: `--dataset synthetic --eps 0.45 --steps 150 --seeds 6 --scenarios clean:0.0,symmetric:0.5,within_superclass:0.6,cross_superclass:0.4` (defaults: `fd=16` unit-norm columns `Z`, `ce_weight=2.0`, `lr=5e-3` full-batch Adam, `num_coarse=4`, `fine_per_coarse=3` -> `12` fine classes, `ambient_dim=40`, `coarse_rank=4`, `fine_rank=2` in `make_affine_nested`).
- Geometry **E1** (baseline default separation): `--mean-scale 5.0 --fine-scale 0.8 --parent-spread 0.2 --bg-std 0.03` (`data_seed=123`, `noise_seed=99`). Realized training fine flips: `clean` `0.0000`, `symmetric@0.5` `0.5111`, `within_superclass@0.6` `0.6167` (coarse labels clean), `cross_superclass@0.4` `0.3847`.
- Geometry **E2** (weak mean separation, overlapping fine clusters): `--mean-scale 0.5 --fine-scale 1.5 --parent-spread 0.2 --bg-std 0.05` (`data_seed=123`, `noise_seed=99`). Same realized fine flips as E1 (same `noise_seed`).

Protocol & honest caveats (`run_experiment.py` `evaluation_protocol`):
- Training (`train_one_arm`) sees **only** `x_train`, `yn` (corrupted training labels; `label_cost` inside loss uses router outputs `cond_hier`, never clean labels), tree structure `groups` (coarse group skeleton prior), `eps`, and `args`. Clean labels are used **only** after `model.eval()` in `evaluate_on_clean_test`, and even there all reported metrics come from **pure-PyTorch k-means (`k=kf_total=12`, `n_iters=25`, `seed=1234`) on clean `Z_test`** Hungarian-matched to clean `y_te_fine` (`kmeans_fine_acc`, NMI, purity, ARI — label-free clustering metrics on learned features, **not** supervised classifier test accuracy). Only `label_ce` additionally reports a separate `classifier_direct_fine_acc` (not used in tables below).
- Because `yn` is drawn once per scenario from `noise_seed=99 + 37*si`, all seeds `s` and all arms share the exact same `x_train` and the exact same noisy label realization `yn` on a scenario; varying `s` varies model initialization `sd = 10 + 1009*s` (same initial `HierModel` weights for every arm on a given `sd`). Metrics are reported on the fixed held-out synthetic clean test split (`test_per_fine` default `40` -> `480` points; `samples_per_fine` default `60` -> `720` train points).
- Population std (`std`) is computed across the `6` per-seed `kmeans_fine_acc` values (fixed from earlier baseline `max - min` field bug in `std_across_seeds_kmeans_fine_acc` — original baseline docs/report JSONs had mislabeled range under that key; fixed here to true std and `per_seed_kmeans_fine_acc` added).
- On E1, mainline A is at or near ceiling (`1.000`) on `clean`, `symmetric` (`hier_mcr2_ce`), and `cross_superclass`, so on those cells B can at best tie A (ceiling effect). Geometry E2 was added precisely so A is **not** at ceiling on clean (`0.886–0.941`), `symmetric` (`0.705–0.799`), or `cross_superclass` (`0.880–0.887`), giving B genuine room to beat A. On E2 `within_superclass@0.6`, **all** arms including A and `label_ce` sit near `0.40` (`fine_scale=1.5` vs `mean_scale=0.5` heavy overlap plus `0.6` fine-label noise inside superclass — this scenario is too hard/overlapping to distinguish methods there on E2).

**E1 (`mean_scale=5.0, fine_scale=0.8`), `kmeans_fine_acc` mean +- std over 6 seeds** (pairwise diff = mean of `B_s - A_s` over 6 paired seeds, W/T/L = number of seeds where B's fine ACC is higher / equal / lower than A's):

| Scenario | Mainline A (or control) arm | A mean+-std | B arm | `alpha` | B mean+-std | Paired diff (B - A) | W/T/L |
|---|---|---|---|---|---|---|---|
| `clean@0` | `hier_mcr2_ce` (`none`) | 1.0000 +- 0.0000 | `hier_mcr2_multirate_ce` | 0.05 | 1.0000 +- 0.0000 | 0.0000 | 0/6/0 |
| `clean@0` | `hier_mcr2_ce` | 1.0000 | `hier_mcr2_multirate_ce` | 0.2 | 1.0000 | 0.0000 | 0/6/0 |
| `clean@0` | `hier_mcr2_ce` | 1.0000 | `hier_mcr2_multirate_ce` | 1.0 | 0.9271 +- 0.0530 | **-0.0729** | 0/2/4 |
| `clean@0` | `hier_zentropy_ce` (`soft`) | 1.0000 +- 0.0000 | `hier_zentropy_multirate_ce` | 0.05 | 1.0000 +- 0.0000 | 0.0000 | 0/6/0 |
| `clean@0` | `hier_zentropy_ce` | 1.0000 +- 0.0000 | `hier_zentropy_multirate_ce` | 0.2 | 1.0000 +- 0.0000 | 0.0000 | 0/6/0 |
| `clean@0` | `hier_zentropy_ce` | 1.0000 +- 0.0000 | `hier_zentropy_multirate_ce` | 1.0 | 0.9024 +- 0.0437 | **-0.0976** | 0/1/5 |
| `symmetric@0.5` | `hier_mcr2_ce` | 1.0000 +- 0.0000 | `hier_mcr2_multirate_ce` | 0.05 | 1.0000 +- 0.0000 | 0.0000 | 0/6/0 |
| `symmetric@0.5` | `hier_mcr2_ce` | 1.0000 +- 0.0000 | `hier_mcr2_multirate_ce` | 0.2 | 0.8771 +- 0.0659 | **-0.1229** | 0/1/5 |
| `symmetric@0.5` | `hier_mcr2_ce` | 1.0000 +- 0.0000 | `hier_mcr2_multirate_ce` | 1.0 | 0.8253 +- 0.0902 | **-0.1747** | 0/0/6 |
| `symmetric@0.5` | `hier_zentropy_ce` | 0.9795 +- 0.0458 | `hier_zentropy_multirate_ce` | 0.05 | 1.0000 +- 0.0000 | +0.0205 | 1/5/0 |
| `symmetric@0.5` | `hier_zentropy_ce` | 0.9795 +- 0.0458 | `hier_zentropy_multirate_ce` | 0.2 | 0.8576 +- 0.0392 | -0.1219 | 0/0/6 |
| `symmetric@0.5` | `hier_zentropy_ce` | 0.9795 +- 0.0458 | `hier_zentropy_multirate_ce` | 1.0 | 0.8399 +- 0.1049 | -0.1396 | 0/0/6 |
| `within_superclass@0.6` | `hier_mcr2_ce` | 0.9372 +- 0.0849 | `hier_mcr2_multirate_ce` | 0.05 | 0.5208 +- 0.0246 | **-0.4163** | **0/0/6** |
| `within_superclass@0.6` | `hier_mcr2_ce` | 0.9372 +- 0.0849 | `hier_mcr2_multirate_ce` | 0.2 | 0.4944 +- 0.0450 | **-0.4427** | **0/0/6** |
| `within_superclass@0.6` | `hier_mcr2_ce` | 0.9372 +- 0.0849 | `hier_mcr2_multirate_ce` | 1.0 | 0.4514 +- 0.0482 | **-0.4858** | **0/0/6** |
| `within_superclass@0.6` | `hier_zentropy_ce` | 0.9618 +- 0.0854 | `hier_zentropy_multirate_ce` | 0.05 | 0.5198 +- 0.0496 | **-0.4420** | **0/0/6** |
| `within_superclass@0.6` | `hier_zentropy_ce` | 0.9618 +- 0.0854 | `hier_zentropy_multirate_ce` | 0.2 | 0.5167 +- 0.0318 | **-0.4451** | **0/0/6** |
| `within_superclass@0.6` | `hier_zentropy_ce` | 0.9618 +- 0.0854 | `hier_zentropy_multirate_ce` | 1.0 | 0.4517 +- 0.0514 | **-0.5101** | **0/0/6** |
| `cross_superclass@0.4` | `hier_mcr2_ce` | 1.0000 +- 0.0000 | `hier_mcr2_multirate_ce` | 0.05 | 1.0000 +- 0.0000 | 0.0000 | 0/6/0 |
| `cross_superclass@0.4` | `hier_mcr2_ce` | 1.0000 +- 0.0000 | `hier_mcr2_multirate_ce` | 0.2 | 0.9392 +- 0.0581 | -0.0608 | 0/2/4 |
| `cross_superclass@0.4` | `hier_mcr2_ce` | 1.0000 +- 0.0000 | `hier_mcr2_multirate_ce` | 1.0 | 0.8271 +- 0.0566 | **-0.1729** | 0/0/6 |
| `cross_superclass@0.4` | `hier_zentropy_ce` | 1.0000 +- 0.0000 | `hier_zentropy_multirate_ce` | 0.05 | 1.0000 +- 0.0000 | 0.0000 | 0/6/0 |
| `cross_superclass@0.4` | `hier_zentropy_ce` | 1.0000 +- 0.0000 | `hier_zentropy_multirate_ce` | 0.2 | 0.8997 +- 0.0831 | -0.1003 | 0/1/5 |
| `cross_superclass@0.4` | `hier_zentropy_ce` | 1.0000 +- 0.0000 | `hier_zentropy_multirate_ce` | 1.0 | 0.8250 +- 0.0544 | **-0.1750** | 0/0/6 |

E1 A/control reference arms (`kmeans_fine_acc`, 6 seeds): `label_ce` = `1.000`, `0.767`, `0.538`, `0.916` and its own supervised head `classifier_direct_fine_acc` is `1.000, 0.848, 0.478, 0.933`); `mcr2_hard` = `0.887, 0.813, 0.917, 0.844`; `flat_zentropy_ce` = `1.000, 0.980, 0.900, 1.000`; `flat_mcr2_ce` = `1.000, 1.000, 0.884, 1.000`. On E1 mainline A's hierarchical arms beat their matched flat MCR2/zentropy controls on the key `within_superclass@0.6` cell (`hier_mcr2_ce` `0.937` vs `flat_mcr2_ce` `0.884`, paired `+0.053` with `5W/0T/1L`; `hier_zentropy_ce` `0.962` vs `flat_zentropy_ce` `0.900`, paired `+0.062` with `5/0/1`), and tie them on the ceiling cells.
Across E1's 24 `B`-vs-`A(same label_cost)` cells (4 scenarios x 2 label_cost pairings x 3 alphas), B's mean paired diff is **positive in 1/24** cells (`+0.0205` on `symmetric` `soft` at `alpha=0.05`, where `B` only reaches `1.000` which A's `hier_mcr2_ce` and `flat_mcr2_ce` already hit), **zero in 7/24**, and **negative in 16/24**. Averaged over the 4 scenarios, `hier_mcr2_multirate_ce` / `hier_zentropy_multirate_ce` trail their matching A arms by **`-0.10` to `-0.23` absolute ACC** for every `alpha` in `{0.05, 0.2, 1.0}` (`avg4` e.g. `alpha=0.05`: `0.880` vs A `0.984–0.985`; `alpha=1.0`: `0.755–0.758` vs A `0.984–0.985`).

**E2 (`mean_scale=0.5, fine_scale=1.5`), `kmeans_fine_acc` mean over 6 seeds** (stds across all reported E2 runs range from `0.0016` to `0.0967`; paired W/T/L vs A given):

A/control arms on E2 (invariant to `alpha`): `label_ce` = `0.964, 0.587, 0.449, 0.760`; `flat_mcr2_ce` = **`0.984, 0.955, 0.425, 0.908`**; `flat_zentropy_ce` = `0.999, 0.860, 0.443, 0.873`; `mcr2_hard` = `0.515, 0.487, 0.401, 0.669`; mainline A `hier_mcr2_ce` = `0.941, 0.799, 0.405, 0.880`; `hier_zentropy_ce` = `0.886, 0.705, 0.405, 0.887`.

| Scenario | B arm | `alpha=0.05` mean (diff vs matching A, W/T/L) | `alpha=0.2` mean (diff vs A, W/T/L) | `alpha=1.0` mean (diff vs A, W/T/L) |
|---|---|---|---|---|
| `clean@0` | `hier_mcr2_multirate_ce` (`vs hier_mcr2_ce 0.941`) | 0.965 (`+0.024`, `5/0/1`) | 0.924 (`-0.017`, `2/0/4`) | 0.872 (`-0.069`, `1/0/5`) |
| `clean@0` | `hier_zentropy_multirate_ce` (`vs hier_zentropy_ce 0.886`) | 0.964 (`+0.078`, `4/1/1`) | 0.932 (`+0.046`, `5/0/1`) | 0.900 (`+0.014`, `5/0/1`) |
| `symmetric@0.5` | `hier_mcr2_multirate_ce` (`vs 0.799`) | 0.748 (`-0.051`, `1/1/4`) | 0.528 (`-0.271`, `0/0/6`) | 0.689 (`-0.110`, `0/0/6`) |
| `symmetric@0.5` | `hier_zentropy_multirate_ce` (`vs 0.705`) | 0.748 (`+0.043`, `4/0/2`) | 0.403 (`-0.302`, `0/0/6`) | 0.679 (`-0.026`, `4/0/2`) |
| `within_superclass@0.6` | both B arms (`vs A ~0.405`) | 0.373 / 0.365 (`-0.032` / `-0.040`) | 0.372 / 0.372 (`-0.033` / `-0.033`) | 0.393 / 0.392 (`-0.013` / `-0.013`) |
| `cross_superclass@0.4` | `hier_mcr2_multirate_ce` (`vs 0.880`) | 0.957 (`+0.077`, `5/0/1`) | 0.760 (`-0.120`, `1/0/5`) | 0.782 (`-0.098`, `1/0/5`) |
| `cross_superclass@0.4` | `hier_zentropy_multirate_ce` (`vs 0.887`) | 0.935 (`+0.048`, `4/0/2`) | 0.564 (`-0.324`, `0/0/6`) | 0.781 (`-0.106`, `2/0/4`) |

Takeaways for E2 (why the few bright cells are **not** evidence that B should be enabled by default):
- On E2 across 24 paired cells, B's mean diff is positive in `7`, negative in `17` (none zero). The positive cells at `alpha=0.05` (`clean` `soft` `+0.078` and `cross_superclass` `none` `+0.077`) are **not robust to `alpha`**: changing `alpha` from `0.05` to `0.2` makes those very arms fall to `0.932` (`clean` `soft`) and `0.760` (`cross` `none`), while `hier_zentropy_multirate_ce` on `cross_superclass` plunges to **`0.564` (`-0.324` vs A, `0/0/6`)**. Response to `alpha` is strongly **non-monotone** and init-sensitive.
- Even at its best `alpha=0.05` on E2 (`cross_superclass` `none` B `0.957`), B's 4-scenario average is only **`0.761`** vs A `0.756` (`+0.0045`) for `none` (`0.753` vs `0.721` for `soft` at `0.05` while losing on 3 of 4 cells for `none`), and **flat control `flat_mcr2_ce` scores `0.984, 0.955, 0.425, 0.908` (4-scenario average `0.818`)**, comfortably beating **both** A `hier_mcr2_ce` (`0.756` avg) and every B arm on E2 average! On this overlapping-geometry setup, flat MCR2+CE outperforms both mainline hierarchical routing and B's multirate term.
- Therefore the honest overall conclusion from **both** fixed-`Z` and end-to-end multi-seed simulations is:
  1. **B does NOT provide a general or reliable improvement — keep mainline A as default** (user's stated decision and fallback).
  2. Narrow regimes where B's global guard / small `alpha` term helps (`within_superclass` fixed-`Z` global guard when A's guard freezes at `0.597` -> B reaches `0.625`/`0.699`; two `alpha=0.05` cells on overlapping E2 `clean`/`cross_superclass` vs `hier` A) are offset by losses on clean labels (`fixed-`Z` clean guard drops `1.000 -> 0.914` for `soft`) and by **large, consistent collapses on end-to-end `within_superclass@0.6` on E1** (`0.937–0.962` down to `0.45–0.52` across all tested `alpha`), plus non-monotonic instability on E2.
  3. Mainline A's real strengths in these simulated benchmarks come from **A's global code length staying collapsed to leaves at fixed leaf `pi_l`** (`theory.md` Section 10.1), **path-product hierarchy on local MM/BA without a global guard** (fixed-`Z` `pairflip` and high-noise cross-coarse modes), and for end-to-end **`hier_mcr2_ce` (`label_cost="none"`) / `hier_zentropy_ce` (`label_cost="soft"`) without the extra coarse `P_c R_c` penalty** on the well-separated geometry E1.

Reproducibility artifacts from these runs (JSON + tee'd console logs) are saved by the authors outside the package (`/home/user/exp_records/ab_*.json` and `ab_*.txt`, consolidated into `ab_summary_tables.json` / `.txt`); they are not part of the skill directory and need not exist on another user's machine — all commands above reproduce them.


## Additional tuning observations (development probes, not part of the 4 recorded CLI runs above)

These were observed in one-off prototype checks during implementation before defaults were frozen; treat them as practical
guidance and reproduce before citing exact numbers in papers:

- `eta0 = 1.0` in `optimize_cond_mm_ba` barely moved `cond` warm-started with `cond_from_labels(..., smoothing=0.05)`
  (typical max row change `~0.018` on `d=40` data), because gradient scale relative to multiplicative log-space step is small.
  Default `eta0 = 10.0` with step doubling on accepted steps (`eta_work` up to `1e4`) and `q_floor = 1e-6` fixed the stall.
- Starting MM/BA from **hard** `smoothing = 0` one-hot labels is brittle: `smoothing=0` hard `cond` (`cond_from_labels` default
  is `smoothing=0.0`!) can collapse clusters quickly under `-G` — even on clean labels, optimizing geometry alone from clean labels
  slightly perturbed Hungarian fine ACC from `1.000` to roughly `0.94–0.997`. `smoothing=0.05` in `fixed-z` gives interior `cond`.
- Running pure `minimize(st.code_length - st.r_root)` on router logits **without** CE anchor (`w_ce = 0`) is permutation-invariant
  on labels: `kmeans_labels` on the learned `Z` can get near-`1.000` fine Hungarian ACC while directly comparing `argmax` leaf `.label`
  probabilities to true class labels `(pred == y).mean()` gives near-chance label IDs (~`1/K_fine`)! Use Hungarian clustering metrics on
  label-free predictions, and include a CE term on `leaf_probs_from_membership` (`label_cost` itself uses `cond`, never clean labels).

## How to run real CIFAR-10 / CIFAR-100 / MNIST responsibly (offline-first)

1. Obtain official archives through approved channels and extract into your local data directory so layout matches:
   - `<data_root>/cifar-10-batches-py/{data_batch_1..5,test_batch}`
   - `<data_root>/cifar-100-python/{train,test}` (or `<data_root>/meta` not required by loader)
   - `<data_root>/MNIST/raw/{train-images-idx3-ubyte, ...}` (plain or `.gz`, also flat `<data_root>/` accepted)
   Alternatively run `run_experiment.py --dataset cifar10 --data-root /your/local/path --download ...` with explicit
   `--download` flag (which calls `load_dataset(..., download=True)` from `https://www.cs.toronto.edu/...` or MNIST mirrors
   listed in `bridge.md`). Without `--download` (default), if files are missing you get `FileNotFoundError` immediately
   with zero network traffic.
2. Command example (CPU smoke size on CIFAR-10 where `kf_total = 10`, `b0 = 2` coarse groups `animals` vs `vehicles`):
   `python scripts/run_experiment.py --dataset cifar10 --data-root ./data --train-samples 2000 --test-samples 1000 --steps 200 --arms label_ce,mcr2_hard,hier_zentropy_ce,hier_mcr2_ce --out-json runs/cifar10_local.json`
3. Interpret results honestly when you run them:
   - `run_experiment.py` takes the first `min(train_samples, N)` training rows of the loader (not class-balanced stratified sampling), flattens images for `MLPEncoder` (not convolutional `ConvEncoder` — for convolutional real-data training write your own loop using `ConvEncoder` + `HierarchicalRouter` + `hierarchical_loss_from_logits` from `scripts/train_model.py` as shown in `bridge.md`).
   - Metrics reported are **Hungarian-matched k-means clustering metrics on `Z_test`** vs clean held-out fine labels (except `label_ce`'s extra explicitly-labeled `classifier_direct_fine_acc`). Do not report them as supervised test classification accuracy!
   - CIFAR-10 `y_coarse` in this skill uses a **2-class animal/vehicle convention**, MNIST `y_coarse` uses **digits `0..4` vs `5..9`** — only CIFAR-100's 20 superclasses are official. Report this alongside numbers.
   - CIFAR-100 has `kf_total = 100` fine classes and `b0 = 20` coarse classes, so keep `--train-samples` and `--test-samples` reasonably large relative to `100` fine classes if you evaluate Hungarian fine k-means (`k=100`).
