# Bridge: MCR2 (coding rate reduction) meets ZENN (zentropy) on label trees

This file documents the exact upstream formulas, where they come from, and precisely
what this skill takes, changes, or rejects.

## 1. Upstream sources inspected

1. **MCR2** — `github.com/ryanchankh/mcr2`, commit `005c2f7`.
   Paper: Yu et al., *Learning Diverse and Discriminative Representations via the Principle of
   Maximal Coding Rate Reduction*, NeurIPS 2020 (arXiv:2006.08558).
   Files read: `loss.py`, `train_func.py`, `train_sup.py`, `train_selfsup.py`, `corrupt.py`,
   `architectures/resnet_cifar.py`.
2. **ZENN** — `github.com/WilliamMoriaty/ZENN`, commit `e09cf45`.
   Paper (as given in repo `README.md` BibTeX): Shun Wang, Shun-Li Shang, Zi-Kui Liu, Wenrui Hao,
   *ZENN: A thermodynamics-inspired computational framework for heterogeneous data–driven modeling*,
   PNAS 123(1):e2511227122 (2026), DOI `10.1073/pnas.2511227122`.
   Files read: `README.md`, `Fe3Pt/CZ_1D_Fe3pt.py`, `Image_Classification/CIFAR10/ViT-B:32/CZnew4_LT_image_ddp.py`,
   `Image_Classification/CIFAR100/ResNet/CZnew_LT_image.ipynb`.

Neither upstream codebase is imported or vendored. Everything here is standalone PyTorch on CPU.

## 2. MCR2: exact upstream math vs our math

### 2.1 Upstream code facts (`loss.py` and `train_sup.py`)

In `mcr2/loss.py` class `MaximalCodingRateReduction(gam1, gam2, eps)`:
- Input `X` is feature matrix `(m, p)` (`m` samples, `p = d` feature dims; `train_sup.py` default
  `--arch resnet18`, `--fd` = `feature_dim` default `128`), and `W = X.T` has shape `(p, m)` (samples
  are columns of `W`). `resnet_cifar.py` returns `F.normalize(out)` (`F.normalize` default `dim=1` on
  `(batch, fd)` output -> each sample row has L2 norm 1, so columns of `W` have unit norm).
- Upstream **builds `K` explicit `m x m` matrices** `Pi` via `label_to_membership` (`train_func.py:249`):
  for each sample `j` with class `k`, it sets `Pi[k, j, j] = 1.` — i.e., `Pi[j]` is the **diagonal**
  projection matrix `diag(1[y_i = j])` (`tr Pi[j] = t_j` = number of samples in class `j`), NOT a
  `(m, K)` soft assignment matrix. Then `W.matmul(Pi[j])` zeroes out columns of `W` not belonging to
  class `j`, and `W.matmul(Pi[j]).matmul(W.T)` equals `sum_{i in class j} z_i z_i^T`.
  - Consequence of dense `Pi`: with `K = 100`, `m = 1000` (`train_sup.py` default batch size `--bs` is
    `1000`), `Pi` alone is `100 * 1000^2 = 10^8` float32 entries = **400 MB per batch forward** before
    `W @ Pi[j]` multiplications (`K` multiplications of `(p, m) @ (m, m)`), and `label_to_membership`
    loops `for j in range(len(targets))` in Python. Our implementation computes `W * w_col` (`O(d*m)`)
    and `d x d` Cholesky with zero `m x m` matrices.
- Empirical discriminative (expansion) term (`loss.py` lines 17–24):
  ```
  scalar = p / (m * self.eps)
  discrimn_loss_empi = (1/2) * logdet(I_p + gam1 * scalar * (W @ W.T)).
  ```
- Empirical compressive term (`loss.py` lines 26–36):
  ```
  trPi = trace(Pi[j]) + 1e-8
  log_det = logdet(I_p + (p / (trPi * self.eps)) * (W @ Pi[j] @ W.T))
  compress_loss += log_det * trPi / m
  ... returns compress_loss / 2
  ```
- `forward` returns `total_loss_empi = gam2 * (-discrimn_loss_empi) + compress_loss_empi` — i.e. **loss to
  minimize is `Rc - gam2 * R_disc`** (with `gam1` inside `logdet` of `disc_empi` and `Rc` weighted by
  `trPi/m`, `gam1` NOT applied to `Rc`). Default CLI `train_sup.py`: `--gam1 1.0`, `--gam2 1.0`,
  `--eps 0.5` whose help string literally reads `'eps squared (default: 0.5)'`! (`train_selfsup.py` defaults:
  `--gam1 1.0`, `--gam2 10`, `--eps 2`, also help `'eps squared'`.)
- `train_sup.py` minimizes ONLY `criterion(features, batch_lbls, num_classes=trainset.num_classes)`:
  **there is no CE classifier head or cross-entropy loss in upstream supervised MCR2**. Labels
  `batch_lbls` enter solely by forming hard partition `Pi`.
- `train_sup.py` corruption: `--lcr` (label corruption ratio, default `0.`), `--lcs` (label corruption
  seed, default `10`), `--corrupt` (`default` -> `corrupt.py:default_corrupt`), which mutates
  `trainset.targets` with `int(N * ratio)` random indices chosen without replacement and redraws their
  labels **uniformly from `0..K-1` (including the original label!)**.
  Therefore expected realized flip fraction is `ratio * (K - 1) / K`, not `ratio`.
- Coarse labels in upstream MCR2: `train_func.py:82` supports `"cifar100coarse"` which sets
  `trainset.targets = sparse2coarse(trainset.targets)` and `trainset.num_classes = 20` — training a
  **flat** 20-leaf star tree, not a nested 20-coarse / 100-fine hierarchy. `sparse2coarse` (`train_func.py:307`)
  is a length-100 list with 5 fine labels per coarse group `0..19`:
  `CIFAR100_FINE_TO_COARSE` in `scripts/train_model.py` is **character-for-character identical** to this
  list (verified against source). It also matches official CIFAR-100 `coarse_labels` stored in the
  CIFAR-100 Python pickles (`fine_label` -> `coarse_label` from official `meta` batch).
- Porting traps in upstream `mcr2` (never copy these into CPU-friendly code):
  - `loss.py` uses `.cuda()` on every `I`, `Pi`, `train_sup.py` puts `batch_imgs.cuda()`, and `loss.py` `forward`
    calls `Y.numpy()` (which crashes on tensors on GPU or requiring grad). Never call `.numpy()` inside
    loss computations (breaks autograd) and never hardcode `.cuda()`.
  - `train_func.py` `load_trainset` hardcodes `download=True` on torchvision datasets (violates offline-first)
    and default relative `path="./data/"`. Our loaders default `download=False` and raise `FileNotFoundError`
    naming expected local paths unless `download=True` explicitly passed.
  - Some mcr2 experimental scripts import `sparse_encode` from `sklearn` (removed in modern scikit-learn).
    Our `scripts/` never imports `sparse_encode` (and `sklearn` is not required at all).

### 2.2 Exact bridge theorem

In our `coding_rate.py` and `hierarchy.py`:
- `z` has shape `(d, m)` (`W` in mcr2); `eps` is the resolution `epsilon` itself (not squared).
  Rate for weights `w` of shape `(B, m)` with mass `t_b = sum_i w_{b,i} > t_min`:
  ```
  S_b = (1/t_b) sum_i w_{b,i} z_{:, i} z_{:, i}^T,      R_b = (1/2) logdet(I_d + (d/eps^2) S_b).
  ```
- For `pi_root(i) = 1` (`t_root = m`), `sum_i pi_root(i) z_i z_i^T = z z^T = W W^T`, so
  `S_root = (1/m) W W^T` and
  ```
  R_root(ours, eps_ours) = (1/2) logdet(I_d + (d / (m * eps_ours^2)) W W^T).
  ```
  Equating `(d / (m * eps_ours^2))` with mcr2's `d / (m * eps_mcr2_arg)` gives **exact bridge**:

  ```
  eps_ours = sqrt(eps_mcr2_arg)   (so mcr2 CLI default --eps 0.5 corresponds to eps_ours = sqrt(0.5) ≈ 0.7071).
  ```
  (Equivalently `eps_ours` resolution squared `eps_ours^2` equals `mcr2`'s `self.eps` argument.)

- On a flat star tree `make_flat_tree(K)` with one-hot `cond[root] = one_hot(y, K)` and `label_cost="none"`:
  `Lambda = 0`, `sum_{non-leaf} ... = 0`, so `st.code_length = st.leaf_rate_sum = sum_{j=0}^{K-1} (t_j/m) R_j`
  with `S_j = (1/t_j) sum_{i in class j} z_i z_i^T`, giving

  ```
  st.code_length - st.r_root = Rc_ours - R_root(ours)   (negative of mcr2 gain G with Lambda = 0).
  ```

- For general `gam1, gam2` and `label_cost="none"` on flat one-hot tree (all `t_j > 0`, ignoring mcr2's
  negligible `+1e-8` trace floor), upstream `total_loss_empi` is matched to machine precision by:

  ```
  loss_mcr2(gam1, gam2) = Rc_ours(eps = sqrt(eps_mcr2))  -  gam2 * R_root_ours(eps = sqrt(eps_mcr2 / gam1))
  ```

  because `gam1 * d/(m*eps_mcr2)` equals `(d/m) / (eps_mcr2/gam1)`. When `gam1 = gam2 = 1` this is
  just `st.code_length - st.r_root` of `evaluate_tree(z, make_flat_tree(K), {root: oh}, eps=sqrt(eps_mcr2), label_cost="none")`.
  Numerical check (float64 CPU, unit-norm columns, non-empty classes): difference between mcr2's literal
  formula (with its `+1e-8` trace offset) and our `st.code_length - st.r_root` was `2.05e-9` (`d=64, m=300, K=5`),
  `2.98e-10` (`d=32, m=180, K=4`), and `3.17e-9` (`d=16, m=100, K=3`) — entirely accounted for by the `+1e-8` trace floor.

- Relation when `label_cost="none"` on ANY tree with soft `cond`:
  `st.code_length = leaf_rate_sum = sum_l P_l R_l = sum_l (t_l/m) R_l` — i.e., soft MCR2 `Rc` (compressive
  loss) over the leaves weighted by global leaf masses `P_l`, and `st.gain = R_root - Rc`. For a **2-level**
  hierarchy (`build_label_tree(groups)`) with `label_cost="none"`, `evaluate_tree` compares only root `R_root`
  with leaf `Rc` in `G` (intermediate coarse rates `R_c` appear in `delta_rate` and local `subtree_code`
  proxies, not as separate additive `P_c R_c` terms in global `code_length` when `label_cost="none"` — P1
  says `code_length = sum_{l leaf} P_l R_l + sum_{u internal} P_u * 0`). So `G(label_cost="none")` is still a
  **flat-leaf MCR2 coding reduction evaluated on leaf marginal memberships `pi_l`**, propagated hierarchically
  through `cond[root]` and `cond[c]`! That is an important subtlety: hierarchy shapes **how `pi_l` factorizes**
  (`pi_l = pi_{parent(l)} * cond[...]`) even when `label_cost="none"`.

## 3. ZENN: exact upstream math vs our math

### 3.1 What ZENN code actually computes (source facts)

The repo `README.md` summarizes ZENN theory: replace each configuration's energy `E^(k)` and entropy `S^(k)`
with neural networks, and integrate across configurations through total free energy `F`.
In the actual code two forms appear (verified by reading source, not assuming):

1. **Thermodynamic free-energy form (`Fe3Pt/CZ_1D_Fe3pt.py`, class `CoupledModel` lines 95–138, `KLDivergenceLoss` lines 151–202):**
   - `num_networks = 24` sub-networks (`Two_NN`, default `kb = 0.1`) used in pairs `for i in range(num_networks // 2)` (12 pairs):
     `net1_out = sub_networks[2*i](x)` (line 115) is energy `E_k`, and `net2_out = (sub_networks[2*i+1](x))**2` (lines 116–117) is non-negative entropy `S_k`.
     Temperature `T` comes from an input column `x[:, 1]` (line 103), not a scalar constant.
   - Unnormalized score `logit_k = exp( -(E_k - T*S_k)/(k_B*T) - (S_k/(5.0*k_B))^2 )` (line 118), normalized by
     `softmax_weights = logits / logits.sum(dim=1, keepdim=True)` (line 127) -> call these weights `p_k` (`(B, 12)`).
   - Per-configuration value `F_k = E_k - T*S_k` (`value = net1_out - T*net2_out`, line 119).
   - Final output `output` (lines 130–138) is
     `weighted_values + self.kb * T * weighted_log_probs` = `sum_k p_k F_k + k_B * T * sum_k p_k * log(p_k + 1e-9)`,
     i.e. mean free energy `sum_k p_k F_k` plus `k_B T` times `sum_k p_k log(p_k + 1e-9)` (`p_k` carries an extra
     `(S_k/(5*k_B))^2` bias relative to plain Boltzmann weights `exp(-F_k/(k_B*T))`, and `1e-9` is added inside `log`).
     `forward` returns `(output, sub_network_outputs)`; `output` is a **scalar free-energy value per sample `(B, 1)`**,
     trained via `KLDivergenceLoss` (lines 151–202), not classification CE.
   - `KLDivergenceLoss.forward` (lines 160–200) computes predicted density `y_pred = (1/dx) * softmax(-output/(T*k_B), dim=0)`
     (`dim=0` softmax over the batch of `x` grid points!), clamps both `y_pred` and `y_true` to `[1e-9, 100]`, forms
     Jensen-Shannon divergence `mean(0.5*(KL(y_true || m) + KL(y_pred || m)))` with mixture `m = 0.5*(y_pred + y_true)`
     (lines 162–167, `torch.mean` when `reduction='mean'`, otherwise `torch.sum` — default `reduction='batchmean'` so `else` branch
     `torch.sum(0.5*(kl_pt + kl_tp))`), plus `lambda_reg` (default `1e-4`) times summed per-pair convexity penalty
     `mean(clamp(-d^2 F_k/dx^2 + 1e-8, min=0))` (lines 170–200, derivatives taken by `torch.autograd.grad` w.r.t. `x[:, 0]`).

2. **Classification form (`Image_Classification/CIFAR10/ViT-B:32/CZnew4_LT_image_ddp.py` and `CIFAR100/ResNet/CZnew_LT_image.ipynb`):**
   - `CoupledModel` has TWO large backbones (`E_net` and `S_net`, e.g. two full `ViT_B_32_CIFAR` in the `.py` line 364/366 or two `ResNet18_CIFAR` in the notebook cell 3):
     `E_mat = E_net(x)` of shape `(B, C)` and `S_mat = S_net(x)` of shape `(B, C)` (lines 376–385).
     There are `C` entries of `E` and `S` per sample — one per **class `c`**, not per pair of a separate discrete configuration set.
   - Positivity: `S_pos = F.softplus(S_mat)` (`forward` line 429, training step line 488 — unlike `Fe3Pt`'s `net_out**2`).
   - Scores per temperature `T_m` on a grid of temperatures (`_normalize_T` at lines 390–412 only reshapes `T` to `[B, M, 1]`):
     ```
     scores_bmc[B, m, c] = -(E_b - T_m * S_b) / (k_B * (T_m + eps)) - (S_b / (100.0 * k_B))^2
     ```
     with hardcoded `eps = 1e-9` (line 424 in `forward` and line 494 in `em_train_step_optimized_T`, used in line 438 and line 496 respectively) and `100.0` divisor on `S_pos`.
     `LearnableTSet` (lines 452–463, default `K=3, T_min=0.1, T_max=10.0`) returns `cat([tensor([1.0]), T_1, ..., T_K])` — a
     temperature grid of length **`K + 1`** whose first entry is fixed to `1.0` and the remaining `K` entries are
     `T_k = T_min + (T_max - T_min)*sigmoid(raw_lambdas[k])` (`K=4` in the notebook cell 8 -> `M = 5` temperatures).
   - Inference `forward` (lines 414–449): computes `probs_bmc = softmax(scores_bmc, dim=2)` per temperature (line 439), then
     `return probs, scores, sub_outs` (line 449). When `scores_bmc.size(1) == 1` it squeezes dim 1 (`[B, C]`); when `M > 1` it returns
     `probs = probs_bmc.mean(dim=1)` (uniform average of per-temperature softmax probabilities) and `scores = scores_bmc.mean(dim=1)`
     (uniform average of raw scores — lines 445–447), which are not `softmax(scores)` in general.
   - Training (`em_train_step_optimized_T` in `.py` lines 469–518, also mirrored in `CIFAR100/ResNet/CZnew_LT_image.ipynb` cell 6):
     computes `scores_bmc` directly (line 496, not via `forward`), `log_probs_bmc = F.log_softmax(scores_bmc, dim=2)` (line 497) and per-temperature
     cross-entropy `ce_bm` on `y_onehot` (`-(y_onehot.unsqueeze(1) * log_probs_bmc).sum(dim=2)`, line 500). It sets
     `qT = torch.softmax(-ce_bm.detach(), dim=1)` on the E-step line (line 503) and **immediately overwrites it**
     with `qT = torch.softmax(-lambda_sharp * ce_bm, dim=1)` (`lambda_sharp = 5.0`, lines 506–507; this second `softmax` is
     NOT detached, so gradients also flow through `qT` into `scores_bmc` and hence into both `E_net` and `S_net`). Loss is
     `loss = (qT * ce_bm).sum() / N` (line 508, i.e. `mean_n sum_m qT[n, m] * ce_bm[n, m]`), then divided by `grad_accum_steps` (line 511).
   - Classification accuracy at evaluation (`evaluate_accuracy_posterior_labeled` in `.py` lines 521–566 and notebook cell 7) uses
     `@torch.no_grad()`, expands `(x, T)` to `N*M` rows (`x_rep`, `T_rep`, so `model.forward` returns `M_local = 1` per row and `scores` equals
     `scores_bmc` per temperature), computes `qT = softmax(-ce_mat)` (line 558), marginalizes probabilities `probs_marg_q = (qT.unsqueeze(-1) * probs_nm).sum(dim=1)` (line 561)
     and predicts `pred = probs_marg_q.argmax(dim=1)` (line 564) — **posterior-weighted marginal class probabilities**, not `qT.argmax`.
     The `idx_map = qT.argmax(dim=1)` lines (`.py` line 608 / `posterior_T_labeled` in notebook cell 9, and `max_idx` in notebook cell 11)
     belong to separate diagnostic helpers that report MAP temperature statistics (`T_map`), not the accuracy metric.
   - Hardware/mismatch traps: `CIFAR100/ResNet/CZnew_LT_image.ipynb` cell 3 hardcodes `device_E = device_S = torch.device("cuda:5")`,
     `.py` scripts use `torch.device(f"cuda:{rank}")` (lines 359–360), `with torch.cuda.device(...)`, and `with autocast('cuda', dtype=torch.bfloat16)`;
     additionally notebook cell 8 instantiates `CoupledModel(num_classes=20)` while forming `y_onehot = F.one_hot(y, num_classes=100)` in the loop.
     None of these upstream scripts can be run unmodified on CPU or without fixing shape/device mismatches.

### 3.2 ZENN training-objective summary vs what we implement

| Aspect | Upstream ZENN classification (`CZnew4_LT_image_ddp.py`) | Upstream ZENN thermo (`Fe3Pt/CZ_1D_Fe3pt.py`) | This skill (`zentropy-mcr2`) |
|---|---|---|---|
| Parameters representing branches | Two full backbones `E_net`, `S_net` -> per-class `E_c(x)` and `S_pos[c](x) = softplus(S_mat[c])` | 12 pairs of small `Two_NN` -> `E_k(x)` and `S_k(x) = net(2k+1)(x)^2` (24 subnetworks, 12 `F_k`) | MLP/Conv encoder -> feature matrix `Z` (`d x m`, columns unit-normed by encoder `F.normalize`); routers produce soft `cond[v]` (or `Pi` given by `y`); no learned `E`/`S` heads |
| Object being scored/mixed | Classes `c = 0..C-1` (`scores` shape `[B, C]`, temperature index `m`) | Configurations `k` (`p_k` weights sum to 1 per sample) | Fixed label tree `TreeNode` hierarchy (`root -> coarse -> fine` or flat star or arbitrary fixed tree) via soft memberships `pi_v(i)` and `cond[v][i]` |
| Temperature-like control | Explicit temperature grid `T_m` (`k_B*T` dividing `E - T*S`, `S/(100 k_B)` squared regularizer) | Temperature `T` column of input `x[:, 1]` | Coding resolution `eps > 0` in `d/eps^2` inside `0.5 logdet(I + (d/eps^2) S_v)` |
| Entropy term | Intrinsic entropy `S_pos` enters linearly inside scores `+T*S_pos`; entropy per se (`H(p)`) not the loss | Mixing entropy `k_B*T*sum_k p_k log p_k` added to `sum_k p_k F_k` | Shannon entropy / mutual information `Lambda_v` on internal nodes (`"hard"`: `H(p_{.|v})`; `"soft"`: `H(p_{.|v}) - mean H(cond)` = MI `I(C;i)`), weighted by global node mass `P_v` |
| Geometry term | None (scores come from network outputs `E_mat`) | Target free energy via `KLDivergenceLoss` + 2nd-derivative convexity penalty | Cholesky coding rate `R_v` of covariance `S_v` from feature `z` (`Rc = sum P_l R_l`) |
| Loss trained | `sum_n sum_m qT[n,m] * CE[n,m] / N` with `qT = softmax(-5 * CE)` (CE of log-softmax of `scores_bmc`) | Jensen-Shannon divergence `sum_{P,Q} 0.5*(KL(P||M) + KL(Q||M))` (`M = 0.5*(P+Q)`, default `reduction='batchmean'` sums over grid, mean over batch) between `P = y_true` and `Q = (1/dx)*softmax(-F/(k_B*T), dim=0)` (clamped `[1e-9, 100]`), plus `lambda_reg * sum_k mean(clamp(-d^2 F_k/dx^2 + 1e-8, min=0))` | Maximize `G = R_root - code_len_root`, i.e. minimize `-G = (Rc + sum P_u Lambda_u) - R_root`, plus optional CE anchor on leaf probs; or local MM/BA on `Lambda_v + sum p R_c` |

## 4. The bridge on label trees: why `G` is an entropy/information regularized coding objective

The bridge connects the two principles in information-theoretic terms without confusing their formulas:

1. **Coding rate `R_v` is a regularized log-volume (entropy-like) measure, not mcr2's Gaussian entropy literal.**
   For Gaussian `N(0, Sigma)`, Shannon differential entropy is `0.5 logdet(2 pi e Sigma)` (diverges for rank-deficient
   subspaces or `det Sigma -> 0`). Coding rate `R(Sigma; eps) = 0.5 logdet(I_d + (d/eps^2) Sigma)` regularizes the
   eigenvalues with `+1` (avoiding `-inf` on zero-variance directions) and sets a resolution length `eps`:
   directions with variance `lambda >> eps^2/d` contribute `~ log(sqrt(d/eps^2 * lambda))` each, while directions with
   `lambda << eps^2/d` contribute `~ 0`. In the spirit of statistical physics entropy (phase-space volume at resolution
   `eps`), `R_root` measures the log-volume occupied by the pooled point cloud at resolution `eps` and `Rc = sum_l P_l R_l`
   measures the average log-volume inside classes. Expanding `R_root - Rc` = nonparametric compression gain
   (features of distinct fine subspaces should be spread relative to root yet tight within each fine class).

2. **Where `Lambda` (`Lambda_v`, `info_cost`) comes in — and exact global identities.**
   With row-stochastic `cond` at all internal nodes and `pi_root = 1`:
   - `label_cost="hard"` (`Lambda_u = H(p_{.|u})`): by Shannon's chain rule (`theory.md` eq. (5)),
     ```
     info_cost = sum_{u internal} P_u * H(p_{.|u}) = H(P_leaf).
     ```
     That is the Shannon entropy of the marginal fine-leaf distribution `P_leaf`, expressed through internal
     node masses — the tree analogue of mixing entropy `sum_k p_k log p_k`, except summed over dataset node
     probabilities `P_l` rather than per-sample configuration probabilities `p_k(x)`.
   - `label_cost="soft"` (`Lambda_u = H(p_{.|u}) - mean_{w_u} H(cond[u])`): by `theory.md` eqs. (6)–(7),
     ```
     info_cost = sum_{u internal} P_u Lambda_u = I(L ; I_sample) = H(P_leaf) - E_{sample}[ H( pi_{.|sample}^{leaf} ) ],
     ```
     where `L` is the leaf label of a random walk `L` down the tree using `cond` (drawn independently at each
     node) and `I_sample ~ Uniform{1..m}`. Here `mean_{w_u}` uses sample weights `pi_u(i)/t_u`, and multiplying
     `P_u = t_u/m` gives global sample weights `pi_u(i)/m`:
     `sum_u P_u * (1/t_u) sum_i pi_u(i) H(cond[u][i, :]) = (1/m) sum_u sum_i pi_u(i) H(cond[u][i, :])` — the
     `pi_v(i)` path-mass weighting is already embedded inside `P_v Lambda_v`, never double-counting leaf branches.
     On one-hot `cond` (`pi_l` deterministic per sample) `"hard"` and `"soft"` coincide (`info_cost = H(P_leaf)`).
   - `label_cost="none"` (`Lambda_u = 0`): pure soft-MCR² objective `G = R_root - Rc` (hierarchical soft `cond`
     propagates to leaf memberships `pi_l`, while the global objective sums `P_l R_l` over leaves with no `Lambda`).
   - Combining coding rate and entropy on the label tree: minimizing `code_len_root = Rc + info_cost` (to maximize
     `G = R_root - code_len_root`) balances **compact, well-separated leaf subspaces** (`R_root - Rc` large) against
     **the label/route information term** (`info_cost`). Because `info_cost` for `"soft"` equals `I(L ; sample)` and
     is `0` when routing is sample-independent, adding `info_cost` into a minimized cost penalizes mutual information
     between sample identity and leaf label — so always pair it with the coding reduction (`R_root - Rc`) and (when
     target classes matter) a label CE anchor (`F.cross_entropy` / `nll_loss` on `leaf_probs_from_membership`).
     Never expect minimizing `Lambda` alone to sharpen clusters — see `optimization.md` Section 2 for the 2-row example.

3. **Analogy with ZENN's temperature `T` vs our resolution `eps`:**
   - In ZENN scores, raising `T` changes the `E/(k_B(T+eps))` scale relative to `T*S/(k_B*(T+eps))` and softens `softmax` logits.
   - In coding rate `R`, raising `eps` shrinks `a = d/eps^2` so `R_v` becomes `~ (d/(2 eps^2)) tr S_v` (proportional to
     second moment / trace variance, insensitive to *direction* of small eigenvalues) — so at large `eps` all clusters
     look alike in total variance and `R_root - Rc` collapses toward 0 while `H(P_leaf)` (`Lambda`) remains `~ ln K`
     on one-hot routing. Then `G = R_root - Rc - Lambda < 0` — **a negative net gain**, which we measure in
     `eps-sweep` and `split-merge` (`references/experiments.md`) and use to reject splits/merges. Lowering `eps`
     makes `R` resolve fine subspace dimensions (`d_eff` rises toward intrinsic rank) where subspaces separate.
   - Crucially: we do **not** claim that `eps` literally equals physical temperature `k_B T` or that `R` is ZENN's `F`.
     It is an information-geometric bridge between two principles on a shared label hierarchy.

## 5. What `train_model.py` provides for datasets and how tree labels map

`scripts/train_model.py` supports three datasets offline-first (`download=False` default, never touches network
unless `download=True`; `load_dataset(name, root, train=True, *, download=False, normalize=False, dtype=torch.float32)`
returns `(images (N, C, H, W), y_fine (N,), y_coarse (N,))` on CPU):

| Dataset | Fine labels `y_fine` (`num_fine`) | Coarse labels `y_coarse` (`num_coarse`) | Fine-to-coarse mapping | Images |
|---|---|---|---|---|
| `cifar10` | Official `0..9` (`CIFAR10_FINE_NAMES`: airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck) | **Binary convention (documented, not official CIFAR-10 meta):** coarse `0 = "animals"` (`bird, cat, deer, dog, frog, horse` = fine `2..7`), coarse `1 = "vehicles"` (`airplane, automobile, ship, truck` = fine `0, 1, 8, 9`). Note fine labels in coarse 1 (`0,1,8,9`) are non-contiguous! | `CIFAR10_FINE_TO_COARSE = (1, 1, 0, 0, 0, 0, 0, 0, 1, 1)` | `(N, 3, 32, 32)` in `[0, 1]` (`normalize=True` uses mean `(0.4914, 0.4822, 0.4465)` and std `(0.2470, 0.2435, 0.2616)` per channel) |
| `cifar100` | Official fine `0..99` (`CIFAR100_FINE_NAMES`, alphabetical `meta` fine names) | Official 20 superclasses `0..19` (`CIFAR100_COARSE_NAMES`, alphabetical `coarse_label_names`) | `CIFAR100_FINE_TO_COARSE` — identical to official pickle `coarse_labels` AND mcr2 `sparse2coarse` (5 fine per coarse, e.g. fine `0` apple -> coarse `4` fruit_and_vegetables, fine `1` aquarium_fish -> coarse `1` fish) | `(N, 3, 32, 32)` |
| `mnist` | Digits `0..9` | **Convention (`0..4` vs `5..9`):** `y_coarse = y_fine // 5`, `MNIST_COARSE_NAMES = ("digits_0_4", "digits_5_9")` | `MNIST_FINE_TO_COARSE = (0, 0, 0, 0, 0, 1, 1, 1, 1, 1)` | `(N, 1, 28, 28)` in `[0, 1]` (`normalize=True` -> `(x-0.1307)/0.3081`) |

CIFAR-100 `normalize=True` uses mean `(0.5071, 0.4867, 0.4408)` and std `(0.2675, 0.2569, 0.2761)` per channel.
Only CIFAR-100's 20 superclasses are official (`coarse_label_names` and pickle `coarse_labels`); the binary
CIFAR-10 (`animals` vs `vehicles`) and binary MNIST (`digits_0_4` vs `digits_5_9`) splits are **documented local
conventions**, so never report them as official labels. Note `CIFAR10_FINE_TO_COARSE` puts coarse `0` on fine
`2..7` (6 classes) and coarse `1` on fine `{0,1,8,9}` (4 classes) — group sizes differ!

**Coarse tree node order matches `y_coarse`:** `coarse_groups_for(dataset)` builds `groups[c]` as the list of
fine labels `f` with `fine_to_coarse_table[f] == c`, sorted in fine-label order. Passing `groups` to
`build_label_tree(groups)` creates `root.children[c]` with coarse node `label = c` and 3..6 fine leaf children
whose `.label` values are the actual fine labels (e.g. for CIFAR-10 `root.children[1]` has fine leaves with
`.label` in `[0, 1, 8, 9]`, and `cond_from_labels(root, y_fine)` works out of the box because it uses leaf
`.label` sets). Therefore:
- `cond[root][:, c]` is the conditional probability that sample `i` belongs to **coarse label `c`** (`root_hier.children[c]`
  is coarse class `c`).
- `leaf_probs_from_membership(st.membership, root, num_classes=kf_total)` (or `tree_class_probabilities(root, cond, kf_total)`)
  returns `(m, kf_total)` where column `k` is total leaf membership with `.label == k` (fine label `k`), row-normalized.

**Local file layouts and safe downloading (offline default `download=False`):**
- **CIFAR-10**: expects `root/cifar-10-batches-py/` (or `root` itself pointing at `cifar-10-batches-py/`) with
  `data_batch_1..5` (for `train=True`) and `test_batch` (`train=False`). Official URL
  `https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz` -> directory `cifar-10-batches-py/`. Pickles read with
  `pickle.load(f, encoding="latin1")`; keys `"data"` (`(N, 3072)` uint8 channel-major `R` then `G` then `B`, reshaped
  directly by `arr.reshape(-1, 3, 32, 32)`) and `"labels"`. Pixels divided by `255.0`.
- **CIFAR-100**: expects `root/cifar-100-python/{train,test}` with keys `"data"`, `"fine_labels"`, and
  `"coarse_labels"` (uses `"coarse_labels"` if present else computes from `CIFAR100_FINE_TO_COARSE`, which equal each
  other on official files). Official URL `https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz` (official MD5
  `16019d7e3df5f24257cddd939b257f8d` — `load_cifar100` downloads via `urlretrieve` without MD5 enforcement, so verify
  hashes yourself if fetching manually). Searches `root/cifar-100-python` or `root` if named that.
- **MNIST**: standard 4 IDX files (`train-images-idx3-ubyte`, `train-labels-idx1-ubyte`, `t10k-images-idx3-ubyte`,
  `t10k-labels-idx1-ubyte`) accepted in `root`, `root/raw`, `root/MNIST/raw` (torchvision layout), or `root/mnist`,
  **plain or `.gz`** (`.gz` read via `gzip.open` without decompressing files on disk when already local). IDX headers:
  images magic `2051` (`>IIII` = magic, N, rows, cols, 16-byte header, `N*rows*cols` uint8 bytes), labels magic `2049`
  (`>II` = magic, N, 8-byte header, `N` uint8 labels); strict byte-length check and magic `ValueError` otherwise.
  Only when `download=True` and files missing, fetches `.gz` from mirrors `https://ossci-datasets.s3.amazonaws.com/mnist/`
  or `https://storage.googleapis.com/cvdf-datasets/mnist/` into `<root>/MNIST/raw/` and decompresses there.
- **Tar extraction safety**: `_safe_extract_tar` rejects absolute paths, `..` components, colons (`:` in member names),
  symlinks, hardlinks, and special files, and verifies resolved paths stay inside `dest_dir`.

**Encoders and router -> hierarchical loss:**
- `MLPEncoder(in_dim, feat_dim=32, hidden=128, normalize=True)`: `Linear(in_dim, hidden) -> GELU -> Linear(hidden, feat_dim)`
  on `x.reshape(x.shape[0], -1)` (`(batch, in_dim)` rows); optional `F.normalize(h, dim=-1)`; returns **`h.T.contiguous()`
  of shape `(feat_dim, batch)`** (columns are samples, ready for `evaluate_tree`).
- `ConvEncoder(in_channels=1, feat_dim=32, width=32, normalize=True)`: two conv+GELU+maxpool blocks with
  `AdaptiveAvgPool2d(1)` (works on both `28x28` MNIST and `32x32` CIFAR), linear to `feat_dim`, returns **`(feat_dim, batch)`**.
- `HierarchicalRouter(feat_dim, tree_root, hidden=None)`: one linear head per internal node `v` of `internal_nodes(tree_root)`
  producing logits `(batch, len(v.children))`; `router(z)` returns `dict` mapping **`TreeNode` objects** (internal nodes of
  `tree_root`) to logit tensors `(m, K_v)`. Pass directly to:
  ```
  loss, info = hierarchical_loss_from_logits(z, router(z), tree_root, eps=0.5, label_cost="soft")
  # loss = st.code_length - st.r_root = -G; info has code_length, r_root, gain, cond, stats.
  # For fine-label CE anchor:
  lp = leaf_probs_from_membership(info["stats"].membership, tree_root, num_classes)
  loss_total = loss + ce_weight * F.nll_loss(lp.clamp_min(1e-12).log(), y_fine_target)
  ```
- **Real-dataset subset sizes on CPU:** `run_experiment.py` with `--dataset {cifar10,cifar100,mnist}` loads local data
  via `load_dataset(..., download=bool(args.download))` (`--download` is `store_true` default `False`), flattens images
  to `(N, C*H*W)` for `MLPEncoder`, and takes the **first** `min(args.train_samples, N)` training images and first
  `min(args.test_samples, N)` test images (`--train-samples` default `512`, `--test-samples` default `256` — not stratified).
  These defaults are quick CPU smoke sizes: on CIFAR-100 (`kf_total = 100` fine classes, `k = 100` in k-means on only
  `256` test images with ~5 samples per fine class in training) clustering metrics will be noisy. For meaningful real-data
  checks prefer CIFAR-10 (`kf_total = 10`, `b0 = 2`) or raise `--train-samples`/`--test-samples` — and **always label
  measured results by their `data_source`** (`run_experiment.py` writes `data_source` explicitly into JSON).
