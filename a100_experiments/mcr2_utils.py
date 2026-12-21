"""Shared math, label-free initialization, and offline metric helpers for A100 experiments.

Tensor layout conventions (read before using):
- ``*_rows`` (e.g. ``z_rows``, ``z_train_rows``) has shape ``(num_samples, feat_dim)``: rows are samples.
  Used by ``mcr2_loss_fast``, ``kmeans_torch``, kNN / linear-SVM helpers.
- ``*_cols`` (e.g. ``z_cols``, ``z`` passed to skill ``evaluate_tree`` / ``refine_tree_local_mm_ba`` /
  ``ConvEncoder`` output) has shape ``(feat_dim, num_samples)``: columns are samples.

Metric & label hygiene rules (enforced throughout this package):
- Label noise corrupts TRAIN labels ONLY (``y_train_noisy``). Clean ``y_train_clean`` and clean
  ``y_test_clean`` are never modified in place. All evaluation scores against clean test labels.
- Clustering metrics (``leaf_cluster_*``, ``branch_coarse_*``, k-means cluster metrics) are strictly
  permutation-invariant: Hungarian matching ACC (on full ``k_true x k_pred`` contingency matrix),
  NMI (arithmetic entropy normalization) and ARI computed offline against clean labels. Predicted
  cluster indices come from ``argmax`` of leaf/branch propagated membership columns ``0..L-1`` --
  NEVER raw ``TreeNode.label`` order (CIFAR-100 ``build_label_tree`` leaves are NOT ordered 0..99!).
- Supervised kNN / linear-SVM accuracies are CLASSIFICATION accuracies and are returned under
  ``class_acc`` keys only; they are never reported as clustering ACC/NMI.
- Mainline A is always explicit: ``intermediate_rate_weight=0.0``, ``info_cost_weight=1.0``,
  and ``global_guard=False`` for ``refine_tree_local_mm_ba``.

M2 convention (no symbol named "M2" exists inside skill scripts; explicit definition below):
- ``V = [v for v in root.children if not v.is_leaf]`` (non-leaf direct branches of root).
- ``m2_soft`` = ``mean_{v in V} NMI_{pi_v}(y_fine_clean, argmax_j cond[v][:, j])``, where ``pi_v`` is
  propagated subtree membership and ``NMI_{pi_v}`` is NMI computed from the ``pi_v``-weighted joint
  distribution of (clean fine label, local child index 0..len(children_v)-1).
- ``m2_hard`` = mean over ``v in V`` of unweighted NMI on hard-routed samples
  ``{i : argmax_j cond[root][i, j] == pos_in_root_children(v)}``.
- Flat star trees (all direct children of root are leaves, ``V = []``) have ``m2_soft = m2_hard = None``
  (N/A for flat star), NEVER ``0``. Clean labels passed into ``m2_diagnostics_offline`` are used for
  OFFLINE evaluation diagnostics ONLY, never inside training / MM / BA / split / merge decisions.

Top-level imports are stdlib only so ``--help`` and module import work without GPU/torch initialization.
"""

from __future__ import annotations

import hashlib
import math
import sys
from pathlib import Path

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
WEIGHTS_URL = "https://download.pytorch.org/models/resnet18-f37072fd.pth"
WEIGHTS_SHA256 = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"

CIFAR10_TGZ_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
CIFAR10_TGZ_MD5 = "c58f30108f718f92721af3b95e74349a"
CIFAR100_TGZ_URL = "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz"
CIFAR100_TGZ_MD5 = "eb9058c3a382ffc7106e4002c42a8d85"
MCR2_REPO_URL = "https://github.com/Ma-Lab-Berkeley/MCR2.git"
MCR2_PINNED_COMMIT = "78d3c45ed8e985c516d3c20c14cdd7f95e8a1126"

MAINLINE_A = {
    "intermediate_rate_weight": 0.0,
    "info_cost_weight": 1.0,
    "global_guard": False,
}

M2_DEFINITION_TEXT = (
    "M2 defined here (skill has no built-in M2 symbol): V = non-leaf direct children of root. "
    "m2_soft = mean_{v in V} NMI_{pi_v}(y_fine_clean, local_child_argmax(v)) where NMI_{pi_v} uses "
    "arithmetic entropy normalization on the pi_v-weighted joint distribution; m2_hard = mean_{v in V} "
    "unweighted NMI on samples whose root cond argmax routes them into branch position of v. "
    "Flat star trees have V empty so M2 = None (N/A for flat star), never 0. "
    "Clean labels here are offline evaluation only."
)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def skill_scripts_dir(skill_dir: str | None = None) -> Path:
    if skill_dir:
        p = Path(skill_dir).expanduser().resolve()
        cand = p / "scripts" if (p / "scripts" / "hierarchy.py").is_file() else p
    else:
        cand = repo_root() / "skills" / "zentropy-mcr2" / "scripts"
    if not (cand / "hierarchy.py").is_file():
        raise FileNotFoundError(f"skill scripts (hierarchy.py) not found at {cand}; pass --skill-dir")
    return cand


def ensure_skill_path(skill_dir: str | None = None) -> str:
    s = str(skill_scripts_dir(skill_dir))
    if s not in sys.path:
        sys.path.insert(0, s)
    return s


def resolve_device(name: str = "auto") -> str:
    """Return a torch device string; explicit 'cuda' fails loudly if CUDA is unavailable (never silently CPU)."""
    import torch

    n = str(name).lower()
    if n == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if n.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("Requested CUDA device but torch.cuda.is_available() is False.")
    return str(torch.device(n))


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dataset_spec(dataset: str) -> dict:
    """Return canonical fine class count, coarse mapping, and coarse_is_official flag."""
    key = str(dataset).lower().replace("_", "")
    ensure_skill_path()
    from train_model import CIFAR10_FINE_TO_COARSE, CIFAR100_FINE_TO_COARSE, coarse_groups_for

    if key == "cifar10":
        return {
            "name": "cifar10",
            "num_fine": 10,
            "num_coarse": 2,
            "coarse_groups": coarse_groups_for("cifar10"),
            "fine_to_coarse": tuple(CIFAR10_FINE_TO_COARSE),
            "coarse_is_official": False,
            "coarse_note": "CIFAR-10 has NO official superclasses; local convention coarse 0=animals {2..7} (6), coarse 1=vehicles {0,1,8,9} (4).",
        }
    if key == "cifar100":
        return {
            "name": "cifar100",
            "num_fine": 100,
            "num_coarse": 20,
            "coarse_groups": coarse_groups_for("cifar100"),
            "fine_to_coarse": tuple(CIFAR100_FINE_TO_COARSE),
            "coarse_is_official": True,
            "coarse_note": "Official CIFAR-100 20 superclasses x 5 fine classes (= official coarse_labels and skill CIFAR100_FINE_TO_COARSE). Flat 20-task (--data cifar100coarse upstream) is a different flat task, not this hierarchy.",
        }
    raise ValueError(f"dataset must be cifar10 or cifar100, got {dataset!r}")


def coarse_from_fine(y_fine, fine_to_coarse):
    import torch

    lut = torch.tensor(list(fine_to_coarse), dtype=torch.long)
    y = y_fine.detach().cpu().reshape(-1).long() if hasattr(y_fine, "detach") else torch.tensor(y_fine, dtype=torch.long)
    out = lut[y]
    return out.to(device=y_fine.device) if hasattr(y_fine, "device") else out


def fit_train_pca_zmm(z_train, z_test, pca_dim: int = 64):
    """Label-free PCA on **train features rows only** + row L2 normalization -> ``Zmm_train, Zmm_test``.

    Inputs ``z_train`` ``(N_train, d_in)`` and ``z_test`` ``(N_test, d_in)``. Computes mean and principal
    directions strictly from ``z_train`` (zero labels, zero test data used for basis), projects both sets,
    and L2-normalizes each row. Returns ``(mm_train_rows, mm_test_rows, info_dict)``.
    """
    import torch
    import torch.nn.functional as F

    ztr_d = z_train.double()
    zte_d = z_test.double()
    d_in = ztr_d.shape[1]
    d_pca = min(int(pca_dim), d_in)
    pca_mean = ztr_d.mean(dim=0)
    zc_tr = ztr_d - pca_mean
    cov = (zc_tr.T @ zc_tr) / float(max(ztr_d.shape[0] - 1, 1))
    evals, evecs = torch.linalg.eigh(cov)
    idx = torch.arange(evals.numel() - 1, max(evals.numel() - 1 - d_pca, -1), -1)
    top_evals = evals[idx].clamp_min(0.0)
    components = evecs[:, idx].T.contiguous()
    evr_sum = float(top_evals.sum().item() / evals.clamp_min(0.0).sum().clamp_min(1e-12).item())
    mm_tr = F.normalize((ztr_d - pca_mean) @ components.T, p=2, dim=1).float()
    mm_te = F.normalize((zte_d - pca_mean) @ components.T, p=2, dim=1).float()
    info = {
        "pca_dim": d_pca,
        "pca_evr_sum": evr_sum,
        "pca_mean": pca_mean.float(),
        "pca_components": components.float(),
        "pca_fit_spec": "label-free PCA fit on TRAIN features rows only (mean and basis from train features only, zero labels)",
    }
    return mm_tr, mm_te, info


# ---------------------------------------------------------------------------
# Flat / soft-group MCR2 loss (bridge-verified to upstream loss.py)
# ---------------------------------------------------------------------------


def mcr2_loss_fast(z_rows, group_ids, num_classes=None, gam1=1.0, gam2=1.0, eps_sq=0.5):
    """Vectorized GPU-safe loss identical in math to upstream ``loss.MaximalCodingRateReduction``.

    Inputs:
      z_rows: shape ``(m_samples, d_feat)``, already L2-normalized per row (upstream networks return
        unit-norm features and ``loss.py`` does ``W = X.T`` without normalizing again).
      group_ids: ``(m_samples,)`` integer tensor -- clean/noisy class labels ``yn`` for supervised MCR2,
        or per-image instance ids ``0..num_img-1`` for self-supervised MCR2 (e.g. ``bs//aug`` groups,
        each appearing ``aug`` times). NEVER pass clean labels here for a noisy-label run!
      gam1, gam2: upstream flags with upstream meaning: ``gam1`` multiplies the inner factor inside
        ``disc_empi`` logdet; ``gam2`` multiplies ``-disc_empi`` outside the logdet.
      eps_sq: upstream ``--eps`` CLI argument (WHICH ALREADY EQUALS eps^2 in ``loss.py``!).
        Bridge to skill ``eps``: ``eps_skill = sqrt(eps_sq)`` (e.g. upstream ``--eps 0.5`` <-> skill ``0.7071``).

    Exact math:
      loss_total = gam2 * (-0.5*logdet(I + gam1*d/(m*eps_sq) * W W^T))
                   + 0.5 * sum_j (trPi_j/m) * logdet(I + d/(trPi_j*eps_sq) * W_j W_j^T)
    where ``W`` is ``d x m`` (columns are samples), ``W_j`` are columns with ``group_id == j``, and
    ``trPi_j`` is the number of rows in group ``j`` plus ``1e-8``. Empty groups contribute 0 exactly.
    Never materializes any ``(K, m, m)`` tensor. Works on CUDA tensors on the GPU.
    """
    import torch

    if z_rows.ndim != 2:
        raise ValueError(f"z_rows must be (m_samples, d_feat), got {tuple(z_rows.shape)}")
    if not float(eps_sq) > 0:
        raise ValueError("eps_sq (upstream --eps, i.e. eps^2) must be > 0")
    z = z_rows if z_rows.dtype in (torch.float32, torch.float64) else z_rows.float()
    dt = z.dtype
    W = z.T.contiguous()  # (d, m)
    p, m = W.shape
    ids = group_ids.to(device=W.device, dtype=torch.long).reshape(-1)
    if ids.numel() != m:
        raise ValueError(f"group_ids length {ids.numel()} != m_samples {m}")
    k = int(num_classes) if num_classes is not None else (int(ids.max().item()) + 1)
    if k <= 0:
        raise ValueError("num_classes must be positive")
    eye = torch.eye(p, dtype=dt, device=W.device)

    disc_empi = 0.5 * torch.logdet(eye + float(gam1) * (float(p) / (m * float(eps_sq))) * (W @ W.T))

    sorted_ids, perm = torch.sort(ids)
    uniq, counts = torch.unique_consecutive(sorted_ids, return_counts=True)
    starts = torch.cumsum(counts, dim=0) - counts
    spans = torch.stack([starts, counts], dim=1).detach().cpu().tolist()
    w_sorted = W.index_select(1, perm)  # (d, m)
    grams = []
    tr_pis = []
    for s0, cnt in spans:
        s0, cnt = int(s0), int(cnt)
        wj = w_sorted[:, s0 : s0 + cnt]
        grams.append(wj @ wj.T)
        tr_pis.append(float(cnt))
    gram_all = torch.stack(grams, dim=0)  # (u, d, d), u = number of non-empty groups
    tr_pi_all = torch.tensor(tr_pis, dtype=dt, device=W.device) + 1e-8  # (u,)
    scale_all = (float(p) / float(eps_sq)) / tr_pi_all
    mats = eye.unsqueeze(0) + scale_all.view(-1, 1, 1) * gram_all  # (u, d, d)
    chol, info = torch.linalg.cholesky_ex(mats)
    logdet_all = 2.0 * torch.log(torch.diagonal(chol, dim1=1, dim2=2).clamp_min(1e-30)).sum(dim=-1)
    logdet_all = torch.where(info == 0, logdet_all, torch.logdet(mats))
    comp_empi = 0.5 * ((logdet_all * tr_pi_all) / float(m)).sum()
    total = float(gam2) * (-disc_empi) + comp_empi
    return total, {"disc_empi": disc_empi, "comp_empi": comp_empi}


# ---------------------------------------------------------------------------
# Feature-space label-free k-means and membership propagation
# ---------------------------------------------------------------------------


def _dist2(z_rows, centers):
    z_sq = (z_rows * z_rows).sum(dim=-1, keepdim=True)
    c_sq = (centers * centers).sum(dim=-1).unsqueeze(0)
    return (z_sq + c_sq - 2.0 * (z_rows @ centers.T)).clamp_min(0.0)


def kmeans_torch(z_rows, k: int, n_iters: int = 20, seed: int = 0):
    """Pure PyTorch Lloyd k-means with k-means++ seeding (labels never used; runs on z.device)."""
    import torch

    z = z_rows.float()
    m = z.shape[0]
    k = int(k)
    if k < 1 or m < k:
        raise ValueError(f"need k >= 1 and m >= k for kmeans, got m={m}, k={k}")
    dev = z.device
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 7919)
    perm0 = torch.randperm(m, generator=gen).tolist()

    chosen = [int(perm0[0])]
    d2_min = _dist2(z, z[chosen[0]].unsqueeze(0)).squeeze(-1).detach().cpu().double()
    for _ in range(1, k):
        total = float(d2_min.sum().item())
        if total <= 1e-20:
            pick = int(perm0[len(chosen) % m])
        else:
            probs = (d2_min / total).clamp_min(0.0)
            probs = probs / probs.sum()
            pick = int(torch.multinomial(probs, 1, generator=gen).item())
        chosen.append(pick)
        d2_c = _dist2(z, z[pick].unsqueeze(0)).squeeze(-1).detach().cpu().double()
        d2_min = torch.minimum(d2_min, d2_c)

    centers = z[chosen].clone().to(device=dev)
    labels = torch.zeros(m, dtype=torch.long, device=dev)
    for _ in range(max(1, int(n_iters))):
        labels = _dist2(z, centers).argmin(dim=1)
        sums = torch.zeros_like(centers).index_add(0, labels, z)
        counts = torch.bincount(labels, minlength=k).to(dtype=z.dtype)
        nonempty = counts > 0
        new_c = centers.clone()
        new_c[nonempty] = sums[nonempty] / counts[nonempty].unsqueeze(-1)
        centers = new_c
    labels = _dist2(z, centers).argmin(dim=1)
    return labels, centers


def label_free_flat_cond(z_cols, k: int, smoothing: float = 0.05, n_iters: int = 20, seed: int = 0):
    """Label-free soft ``cond`` of shape ``(m, k)`` from k-means on ``z_cols`` ``(d, m)`` (never uses labels)."""
    import torch

    labels, _ = kmeans_torch(z_cols.T, k, n_iters=n_iters, seed=seed)
    oh = torch.nn.functional.one_hot(labels, num_classes=int(k)).to(dtype=z_cols.dtype, device=z_cols.device)
    s = min(max(float(smoothing), 0.0), 0.99)
    q = (1.0 - s) * oh + s / float(k)
    return q / q.sum(dim=-1, keepdim=True)


def label_free_tree_cond(root, z_cols, smoothing: float = 0.05, kmeans_iters: int = 15, seed: int = 0):
    """Label-free ``cond`` dict for every internal node of ``root``, using ONLY ``z_cols`` ``(d, m)``.

    Topology of ``root`` is fixed; memberships ``cond[v]`` are initialized from feature-space k-means
    on candidate samples inside subtree ``v``'s current soft support. Zero label tensors are touched.
    """
    import torch
    from hierarchy import internal_nodes

    m = z_cols.shape[1]
    pi_map = {root: torch.ones(m, dtype=torch.float32, device=z_cols.device)}
    cond: dict = {}
    for idx, v in enumerate(internal_nodes(root)):
        kv = len(v.children)
        pi_v = pi_map[v]
        active_cpu = (pi_v > 1e-3).detach().cpu()
        idx_pool = torch.nonzero(active_cpu, as_tuple=False).squeeze(-1)
        if idx_pool.numel() < kv:
            idx_pool = torch.arange(m)
        idx_pool_dev = idx_pool.to(device=z_cols.device)
        z_pool = z_cols.index_select(1, idx_pool_dev).T.contiguous()
        _, centers = kmeans_torch(z_pool, kv, n_iters=kmeans_iters, seed=int(seed) + 131 * idx)
        d2_all = _dist2(z_cols.T.float(), centers)
        tau = d2_all.min(dim=-1, keepdim=True).values.mean().clamp_min(1e-3)
        q_soft = torch.softmax(-d2_all / tau, dim=-1)
        s = min(max(float(smoothing), 0.0), 0.9)
        q = (1.0 - s) * q_soft + s / float(kv)
        q = q.to(dtype=z_cols.dtype)
        q = q / q.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        cond[v] = q
        for j, ch in enumerate(v.children):
            pi_map[ch] = pi_v * q[:, j]
    return cond


def knn_propagate_membership(z_src_rows, pi_src, z_dst_rows, k: int = 15, temperature: float = 0.1, chunk_size: int = 512):
    """Label-free cosine kNN propagation of soft memberships ``pi_src`` from train rows to dst rows.

    ``z_src_rows`` ``(m_s, d)``, ``pi_src`` ``(m_s, L)``, ``z_dst_rows`` ``(m_d, d)`` -> returns ``(m_d, L)``
    row-stochastic tensor on ``z_dst_rows.device``. Computes at most ``chunk_size x m_s`` similarities at
    once (never a full ``N_test x N_train`` matrix) and NEVER touches labels.
    """
    import torch
    import torch.nn.functional as F

    z_s = F.normalize(z_src_rows.float(), p=2, dim=-1)
    z_d = F.normalize(z_dst_rows.float(), p=2, dim=-1)
    if z_s.shape[0] != pi_src.shape[0]:
        raise ValueError(f"z_src rows {z_s.shape[0]} != pi_src rows {pi_src.shape[0]}")
    pi_s = pi_src.to(device=z_d.device, dtype=torch.float32)
    kk = max(1, min(int(k), z_s.shape[0]))
    l = pi_s.shape[1]
    outs = []
    for start in range(0, z_d.shape[0], max(1, int(chunk_size))):
        dst_c = z_d[start : start + int(chunk_size)]
        sim = dst_c @ z_s.T  # (chunk, m_s)
        vals, idx = sim.topk(kk, dim=-1)
        w = torch.softmax(vals / max(float(temperature), 1e-6), dim=-1)
        pi_chunk = (w.unsqueeze(-1) * pi_s[idx]).sum(dim=1)
        pi_chunk = pi_chunk / pi_chunk.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        outs.append(pi_chunk)
    out = torch.cat(outs, dim=0) if outs else torch.zeros((0, l), device=z_d.device)
    return out.to(dtype=pi_src.dtype)


def knn_predict_test_labels(z_train_rows, clf_train_labels, z_test_rows, k: int = 10, chunk_size: int = 512):
    """Supervised cosine kNN CLASSIFIER (uses ``clf_train_labels`` which may be clean OR noisy labels!).

    Callers must label the output explicitly as ``knn_class_acc_*`` (classification accuracy), never
    clustering NMI/ACC. Labels are only read inside this function, never for label-free arms.
    """
    import torch
    import torch.nn.functional as F

    z_s = F.normalize(z_train_rows.float(), p=2, dim=-1)
    z_d = F.normalize(z_test_rows.float(), p=2, dim=-1)
    y_s = clf_train_labels.detach().long().reshape(-1).to(device=z_d.device)
    kk = max(1, min(int(k), z_s.shape[0]))
    c_max = int(y_s.max().item()) + 1
    preds = []
    for start in range(0, z_d.shape[0], max(1, int(chunk_size))):
        sim = z_d[start : start + int(chunk_size)] @ z_s.T
        idx = sim.topk(kk, dim=-1).indices  # (chunk, k)
        lab = y_s[idx]  # (chunk, k)
        votes = torch.zeros(lab.shape[0], c_max, dtype=torch.float32, device=lab.device)
        votes.scatter_add_(1, lab, torch.ones_like(lab, dtype=torch.float32))
        preds.append(votes.argmax(dim=-1))
    return torch.cat(preds, dim=0)


# ---------------------------------------------------------------------------
# Permutation-invariant clustering metrics (Hungarian ACC, NMI, ARI, purity)
# ---------------------------------------------------------------------------


def _contingency_np(y_true, y_pred, k_true: int, k_pred: int):
    import numpy as np

    yt = np.asarray(y_true.detach().cpu().numpy() if hasattr(y_true, "detach") else y_true, dtype=np.int64).reshape(-1)
    yp = np.asarray(y_pred.detach().cpu().numpy() if hasattr(y_pred, "detach") else y_pred, dtype=np.int64).reshape(-1)
    if yt.shape[0] != yp.shape[0]:
        raise ValueError(f"len(y_true)={yt.shape[0]} != len(y_pred)={yp.shape[0]}")
    if yt.size and (int(yt.min()) < 0 or int(yp.min()) < 0):
        raise ValueError("labels must be non-negative integers")
    kt = max(int(k_true), int(yt.max()) + 1 if yt.size else 1)
    kp = max(int(k_pred), int(yp.max()) + 1 if yp.size else 1)
    flat = yt * kp + yp
    return np.bincount(flat, minlength=kt * kp).reshape(kt, kp).astype(np.float64), kt, kp


def cluster_metrics(y_true, y_pred, k_true=None, k_pred=None) -> dict:
    """Hungarian ACC on full ``(k_true, k_pred)`` matrix + arithmetic NMI + ARI + purity."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    yt_arr = y_true.detach().cpu().numpy() if hasattr(y_true, "detach") else np.asarray(y_true)
    yp_arr = y_pred.detach().cpu().numpy() if hasattr(y_pred, "detach") else np.asarray(y_pred)
    kt_in = int(k_true) if k_true is not None else (int(np.max(yt_arr)) + 1 if len(yt_arr) else 1)
    kp_in = int(k_pred) if k_pred is not None else (int(np.max(yp_arr)) + 1 if len(yp_arr) else 1)
    cmat, kt, kp = _contingency_np(y_true, y_pred, kt_in, kp_in)
    n = float(cmat.sum())
    if n <= 0:
        return {"acc": 0.0, "nmi": 0.0, "ari": 0.0, "purity": 0.0}
    r, c = linear_sum_assignment(-cmat)
    acc = float(cmat[r, c].sum() / n)
    purity = float(cmat.max(axis=0).sum() / n) if cmat.shape[1] > 0 else 0.0

    # NMI (arithmetic mean of marginal entropies, natural log) -- matches sklearn & skill diagnostics.py
    ps = cmat / n
    pr = ps.sum(axis=1)
    pc = ps.sum(axis=0)
    nz_r = pr > 0
    nz_c = pc > 0
    hr = float(-(pr[nz_r] * np.log(pr[nz_r])).sum())
    hc = float(-(pc[nz_c] * np.log(pc[nz_c])).sum())
    nonz = ps > 0
    denom_outer = np.outer(pr, pc)[nonz]
    mi = float((ps[nonz] * np.log(ps[nonz] / denom_outer)).sum())
    denom_nmi = 0.5 * (hr + hc)
    nmi = 1.0 if denom_nmi <= 1e-15 and hr <= 1e-15 else (float(max(0.0, min(1.0, mi / denom_nmi))) if denom_nmi > 1e-15 else 0.0)

    # ARI (Hubert-Arabie)
    comb2 = lambda x: x * (x - 1.0) * 0.5  # noqa: E731
    sum_ij = float(comb2(cmat).sum())
    sum_a = float(comb2(cmat.sum(axis=1)).sum())
    sum_b = float(comb2(cmat.sum(axis=0)).sum())
    total_pairs = comb2(n)
    if total_pairs <= 0:
        ari = 1.0
    else:
        expected = (sum_a * sum_b) / total_pairs
        max_idx = 0.5 * (sum_a + sum_b)
        denom_ari = max_idx - expected
        if abs(denom_ari) <= 1e-15:
            ari = 1.0 if abs(sum_ij - max_idx) <= 1e-15 else 0.0
        else:
            ari = float((sum_ij - expected) / denom_ari)
    return {"acc": acc, "nmi": nmi, "ari": ari, "purity": purity}


def pi_leaf_matrix(root, cond):
    """Propagated leaf memberships ``pi_leaf`` of shape ``(m, L)`` in ``leaf_nodes(root)`` DFS order."""
    ensure_skill_path()
    import torch
    from hierarchy import leaf_nodes, propagate_pi

    pi = propagate_pi(root, cond)
    leaves = leaf_nodes(root)
    return torch.stack([pi[l] for l in leaves], dim=1), len(leaves)


def pi_branch_matrix(root, cond):
    """Propagated memberships of non-leaf direct children of root ``(m, G_eff)``; ``None`` if none exist."""
    ensure_skill_path()
    import torch
    from hierarchy import propagate_pi

    branches = [v for v in root.children if not v.is_leaf]
    if not branches:
        return None
    pi = propagate_pi(root, cond)
    return torch.stack([pi[v] for v in branches], dim=1)


def knn_transfer_cond_tree(root, cond_train, z_train_cols, z_test_cols, k: int = 15, temperature: float = 0.1):
    """Transfer ``cond`` from train samples to test samples by label-free kNN averaging per internal node.

    ``z_train_cols`` ``(d, m_train)``, ``z_test_cols`` ``(d, m_test)`` (features ONLY). For each internal
    node ``v``, ``cond_train[v]`` (``(m_train, K_v)``) is averaged over feature-space kNN neighbors of each
    test point among train points and row-normalized. The returned ``cond_test`` maps internal nodes of
    ``root`` to row-stochastic tensors of shape ``(m_test, K_v)`` on ``z_test_cols.device``; downstream
    ``propagate_pi(root, cond_test)`` yields factorized test leaf memberships ``pi_l`` summing to 1.
    Never touches train or test labels.
    """
    from hierarchy import internal_nodes

    m_train = z_train_cols.shape[1]
    m_test = z_test_cols.shape[1]
    out = {}
    for v in internal_nodes(root):
        q_tr = cond_train[v]
        if q_tr.shape[0] != m_train:
            raise ValueError(f"cond_train[{v.name}] has m={q_tr.shape[0]}, expected m_train={m_train}")
        q_te = knn_propagate_membership(
            z_train_cols.T, q_tr.to(device=z_test_cols.device), z_test_cols.T, k=k, temperature=temperature
        )
        out[v] = q_te.to(dtype=z_test_cols.dtype)
    return out


def tree_metrics_offline(root, cond, y_fine_clean, *, y_coarse_clean=None, num_coarse=None, coarse_is_official=None) -> dict:
    """Offline clustering metrics on samples `cond` is evaluated on, scored against clean labels.

    Requires `len(y_fine_clean) == m` where `m = cond[root].shape[0]` (asserts no train/test mismatch).
    - ``leaf_cluster_*``: Hungarian ACC / NMI / ARI / purity of ``argmax`` of propagated ``pi_leaf`` (``L`` leaf
      columns in DFS order, ``k_pred = L`` so over-complete ``L > K_true`` trees match on ``k_true x L`` matrix).
      NEVER aligns by ``leaf.label`` (``.label`` can be ``None`` after split or non-ordered, e.g. C100).
    - ``branch_coarse_*``: when non-leaf branch children exist and ``y_coarse_clean`` is given, Hungarian
      metrics of ``argmax(pi_branch)`` vs clean coarse labels; flat star trees get ``None`` (N/A).
    - ``m2_soft`` / ``m2_hard``: ``m2_diagnostics_offline`` (``None`` on flat star trees, never ``0``).
    """
    pl, num_leaves = pi_leaf_matrix(root, cond)
    m_cond = int(pl.shape[0])
    n_y = int(y_fine_clean.numel()) if hasattr(y_fine_clean, "numel") else len(y_fine_clean)
    if m_cond != n_y:
        raise ValueError(f"cond columns m={m_cond} != len(y_fine_clean)={n_y} (train/test mismatch!)")
    if y_coarse_clean is not None:
        n_yc = int(y_coarse_clean.numel()) if hasattr(y_coarse_clean, "numel") else len(y_coarse_clean)
        if n_yc != n_y:
            raise ValueError(f"len(y_coarse_clean)={n_yc} != len(y_fine_clean)={n_y}")
    mleaf = cluster_metrics(y_fine_clean, pl.argmax(dim=-1), k_true=int(torch_max_plus_one(y_fine_clean)), k_pred=num_leaves)
    out = {
        "num_leaves": num_leaves,
        "leaf_cluster_acc": mleaf["acc"],
        "leaf_cluster_nmi": mleaf["nmi"],
        "leaf_cluster_ari": mleaf["ari"],
        "leaf_cluster_purity": mleaf["purity"],
    }
    pb = pi_branch_matrix(root, cond)
    if pb is not None and y_coarse_clean is not None:
        nc = int(num_coarse) if num_coarse is not None else int(torch_max_plus_one(y_coarse_clean))
        mb = cluster_metrics(y_coarse_clean, pb.argmax(dim=-1), k_true=nc, k_pred=pb.shape[1])
        out.update(
            {
                "num_nonleaf_branches": int(pb.shape[1]),
                "branch_coarse_acc": mb["acc"],
                "branch_coarse_nmi": mb["nmi"],
                "branch_coarse_ari": mb["ari"],
                "branch_coarse_is_official": coarse_is_official,
            }
        )
    else:
        out.update(
            {
                "num_nonleaf_branches": int(pb.shape[1]) if pb is not None else 0,
                "branch_coarse_acc": None,
                "branch_coarse_nmi": None,
                "branch_coarse_ari": None,
                "branch_coarse_is_official": coarse_is_official,
            }
        )
    m2 = m2_diagnostics_offline(root, cond, y_fine_clean)
    out.update({"m2_soft": m2["m2_soft"], "m2_hard": m2["m2_hard"], "m2_num_internal_branches_V": m2["num_internal_branches_V"]})
    return out


def torch_max_plus_one(t) -> int:
    return int(t.detach().max().item()) + 1 if hasattr(t, "detach") else int(max(t)) + 1


# ---------------------------------------------------------------------------
# M2 diagnostics (offline only; None on flat star trees)
# ---------------------------------------------------------------------------


def _weighted_nmi(w, y_true, y_pred) -> float:
    import numpy as np

    wn = np.asarray(w.detach().float().cpu().numpy() if hasattr(w, "detach") else w, dtype=np.float64).reshape(-1)
    yt = np.asarray(y_true.detach().cpu().numpy() if hasattr(y_true, "detach") else y_true, dtype=np.int64).reshape(-1)
    yp = np.asarray(y_pred.detach().cpu().numpy() if hasattr(y_pred, "detach") else y_pred, dtype=np.int64).reshape(-1)
    k1 = int(yt.max()) + 1
    k2 = int(yp.max()) + 1
    joint = np.bincount(yt * k2 + yp, weights=wn, minlength=k1 * k2).reshape(k1, k2)
    tot = float(joint.sum())
    if tot <= 0:
        return 0.0
    p = joint / tot
    pr = p.sum(axis=1, keepdims=True)
    pc = p.sum(axis=0, keepdims=True)
    denom = np.outer(pr, pc)
    mask = (p > 0) & (denom > 0)
    mi = float((p[mask] * np.log(p[mask] / denom[mask])).sum())
    hr = float(-(pr[pr > 0] * np.log(pr[pr > 0])).sum())
    hc = float(-(pc[pc > 0] * np.log(pc[pc > 0])).sum())
    dn = 0.5 * (hr + hc)
    if dn <= 1e-12:
        return 0.0
    return max(0.0, min(1.0, mi / dn))


def m2_diagnostics_offline(root, cond, y_fine_clean) -> dict:
    """Compute offline M2 (``m2_soft`` and ``m2_hard``); flat star tree returns ``None`` (N/A), never ``0``."""
    ensure_skill_path()
    import torch
    from diagnostics import normalized_mutual_information
    from hierarchy import propagate_pi

    cond_cpu = {k: v.detach().cpu() for k, v in cond.items()}
    yt = y_fine_clean.detach().cpu().reshape(-1)
    pi = propagate_pi(root, cond_cpu)
    nonleaf_children = [v for v in root.children if not v.is_leaf]
    nv = len(nonleaf_children)
    if nv == 0:
        return {
            "m2_soft": None,
            "m2_hard": None,
            "num_internal_branches_V": 0,
            "branches": [],
            "definition": M2_DEFINITION_TEXT,
        }
    root_hard = cond_cpu[root].argmax(dim=-1)
    soft_sum, hard_sum = 0.0, 0.0
    details = []
    for pos, v in enumerate(root.children):
        if v.is_leaf:
            continue
        local_pred = cond_cpu[v].argmax(dim=-1)
        mv_soft = _weighted_nmi(pi[v], yt, local_pred)
        mask = root_hard == pos
        n_hard = int(mask.sum().item())
        if n_hard < 2:
            mv_hard = 0.0
        else:
            mv_hard = float(normalized_mutual_information(yt[mask], local_pred[mask], average_method="arithmetic"))
        soft_sum += mv_soft
        hard_sum += mv_hard
        details.append(
            {
                "branch_name": v.name,
                "pos_in_root_children": pos,
                "num_local_children": len(v.children),
                "pi_mass_fraction": float(pi[v].sum().item()) / float(max(yt.numel(), 1)),
                "n_hard_routed": n_hard,
                "m_v_soft": mv_soft,
                "m_v_hard": mv_hard,
            }
        )
    return {
        "m2_soft": soft_sum / nv,
        "m2_hard": hard_sum / nv,
        "num_internal_branches_V": nv,
        "branches": details,
        "definition": M2_DEFINITION_TEXT,
    }


# ---------------------------------------------------------------------------
# Supervised linear-SVM classification accuracy (explicitly NOT clustering)
# ---------------------------------------------------------------------------


def linear_svm_class_acc(z_train_rows, clf_train_labels, z_test_rows, y_test_clean, c: float = 1.0, max_iter: int = 2000, seed: int = 0) -> float:
    """LinearSVC trained on ``(z_train_rows, clf_train_labels)``, scored on clean ``(z_test_rows, y_test_clean)``.

    Returns CLASSIFICATION accuracy (same label space on train and test). Never use as NMI or clustering ACC.
    """
    import numpy as np
    from sklearn.svm import LinearSVC

    Xtr = z_train_rows.detach().float().cpu().numpy()
    Xte = z_test_rows.detach().float().cpu().numpy()
    ytr = np.asarray(clf_train_labels.detach().cpu().numpy() if hasattr(clf_train_labels, "detach") else clf_train_labels, dtype=np.int64)
    yte = np.asarray(y_test_clean.detach().cpu().numpy() if hasattr(y_test_clean, "detach") else y_test_clean, dtype=np.int64)
    clf = LinearSVC(C=float(c), dual="auto", max_iter=int(max_iter), random_state=int(seed))
    clf.fit(Xtr, ytr)
    return float(clf.score(Xte, yte))


def local_histories_monotone_check(res) -> dict:
    """Check that MM/BA local ``objective_history`` lists are non-increasing (they must be)."""
    worst = 0.0
    n_checked = 0
    for item in res.local_histories:
        hist = item[1] if isinstance(item, tuple) else item
        n_checked += 1
        for a, b in zip(hist[:-1], hist[1:]):
            worst = max(worst, float(b) - float(a))
    return {"num_local_histories_checked": n_checked, "max_local_increase": worst, "all_local_histories_nonincreasing": worst <= 1e-9}


def cosine_silhouette_torch(z_rows, labels, sample_max: int = 2000, seed: int = 0) -> float:
    """Label-free silhouette on at most ``sample_max`` points using cosine distance (selection helper)."""
    import torch

    z = z_rows.float()
    y = labels.detach().reshape(-1).to(z.device)
    n = z.shape[0]
    if n > sample_max:
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 4242)
        idx = torch.randperm(n, generator=gen)[:sample_max].to(z.device)
        z = z[idx]
        y = y[idx]
    n = z.shape[0]
    uniq = torch.unique(y)
    k_c = int(uniq.numel())
    if k_c < 2 or n < k_c + 1:
        return 0.0
    remap = torch.zeros(int(y.max().item()) + 1, dtype=torch.long, device=z.device)
    remap[uniq] = torch.arange(k_c, dtype=torch.long, device=z.device)
    yc = remap[y]
    z = z / z.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    dist = (1.0 - z @ z.T).clamp_min(0.0)
    h_mat = torch.nn.functional.one_hot(yc, num_classes=k_c).to(dtype=torch.float32)
    counts = h_mat.sum(dim=0)
    sum_d = dist @ h_mat
    rows = torch.arange(n, device=z.device)
    a_i = sum_d[rows, yc] / (counts[yc] - 1.0).clamp_min(1.0)
    mean_d = sum_d / counts.clamp_min(1.0).unsqueeze(0)
    mean_d[:, counts == 0] = float("inf")
    mean_d[rows, yc] = float("inf")
    b_i = mean_d.min(dim=-1).values
    b_i = torch.where(torch.isfinite(b_i), b_i, torch.zeros_like(b_i))
    denom = torch.maximum(a_i, b_i)
    s_i = torch.where(denom > 1e-12, (b_i - a_i) / denom.clamp_min(1e-12), torch.zeros_like(a_i))
    s_i = torch.where(counts[yc] > 1, s_i, torch.zeros_like(s_i))
    return float(s_i.mean().item())


def nearest_subspace_class_acc(z_train_rows, labels_for_subspace, z_test_rows, y_test_clean, num_classes: int, n_comp: int = 30):
    """Nearest-subspace classification accuracy on clean test labels (PAPER Table 1 metric = class_acc, NOT NMI!).

    Implements exactly the formula in Yu et al. 2020 §3.1:
        mean_j = mean of training features of class j (grouped by ``labels_for_subspace``!)
        U_j    = first ``r_j`` principal components (orthonormal eigenvectors of centered covariance) of class j
        score_j(x') = || (I - U_j U_j^T) (f(x') - mean_j) ||_2
        pred = argmin_j score_j(x')      (ties broken by smallest j via argmin)
    Only touches ``z_train_rows, labels_for_subspace`` to fit class subspaces; never fits on test data or test labels.
    ``labels_for_subspace`` is made EXPLICIT: for label-noise settings, report BOTH:
      - subspaces fit on NOISY training labels ``yn`` (what you actually have from training when labels are noisy), and
      - subspaces fit on CLEAN training labels ``y_train_clean`` (oracle clean-label readout, never mix the two!).

    Returns (acc_float, info_dict) and never corrupts any label tensor.
    """
    import numpy as np

    Xtr = z_train_rows.detach().float().cpu().numpy().astype(np.float64) if hasattr(z_train_rows, "detach") else np.asarray(z_train_rows, dtype=np.float64)
    Xte = z_test_rows.detach().float().cpu().numpy().astype(np.float64) if hasattr(z_test_rows, "detach") else np.asarray(z_test_rows, dtype=np.float64)
    ytr = np.asarray(labels_for_subspace.detach().cpu().numpy() if hasattr(labels_for_subspace, "detach") else labels_for_subspace, dtype=np.int64).reshape(-1)
    yte = np.asarray(y_test_clean.detach().cpu().numpy() if hasattr(y_test_clean, "detach") else y_test_clean, dtype=np.int64).reshape(-1)

    assert Xtr.shape[0] == ytr.shape[0] and Xte.shape[0] == yte.shape[0]
    K = int(num_classes)
    d = Xtr.shape[1]
    min_counts = []
    used_rjs = []
    score_mat = np.full((Xte.shape[0], K), np.inf, dtype=np.float64)
    for j in range(K):
        Xj = Xtr[ytr == j]
        n_j = int(Xj.shape[0])
        min_counts.append(n_j)
        if n_j < 2:
            continue
        mu = Xj.mean(axis=0)
        Xc = Xj - mu[None, :]
        cov = (Xc.T @ Xc) / float(max(1, n_j - 1))
        vals, vecs = np.linalg.eigh(cov)  # ascending eigenvalues
        rj = int(min(int(n_comp), n_j - 1, d))
        rj = max(1, min(rj, vecs.shape[1]))
        used_rjs.append(rj)
        U = vecs[:, -rj:]  # (d, rj) orthonormal columns
        D = (Xte - mu[None, :])  # (m_te, d)
        resid = D - (D @ U) @ U.T
        score_mat[:, j] = np.sqrt(np.maximum(np.sum(resid * resid, axis=1), 0.0))

    pred = np.argmin(score_mat, axis=1)
    acc = float(np.mean(pred == yte))
    info = {
        "n_comp_requested": int(n_comp),
        "n_comp_actual_range_used": [int(min(used_rjs)), int(max(used_rjs))] if used_rjs else [0, 0],
        "num_classes": K,
        "min_train_count_in_a_subspace_class": int(min(min_counts)) if min_counts else 0,
        "formula": "argmin_j ||(I - U_j U_j^T)(f(x_test) - mu_j)||_2 where mu_j and PCA basis U_j are computed ONLY on TRAIN features grouped by the specified train labels",
        "metric_type": "supervised classification accuracy on clean test labels (class_acc), NOT clustering ACC/NMI",
    }
    return acc, info


def build_ce_penultimate_resnet18(mcr2_repo: str):
    """Build and return ONLY the feature trunk nn.Module for our CE baseline (no classifier head).

    forward(x) returns the (B, 512) penultimate avgpool vector (NOT L2-normalized). `train_ce_gpu.py` wraps
    this trunk with its own nn.Linear(512, k_train_labels) classifier head trained by cross-entropy.
    Paper Yu et al. 2020 App B.2 (CE training details): standard ResNet-18 with 4 residual stages of widths
    [64, 128, 256, 512]; representation taken from the second-last layer (penultimate avgpool 512-d).
    Uses upstream BasicBlock definitions; NO hardcoded .cuda() inside forward. Keep 32x32 CIFAR inputs
    (because forward uses F.avg_pool2d(out, 4)).
    """
    import sys
    from pathlib import Path

    if mcr2_repo:
        rp = str(Path(mcr2_repo).expanduser().resolve())
        if rp not in sys.path:
            sys.path.insert(0, rp)
    import torch.nn as nn
    import torch.nn.functional as F
    from architectures.resnet_cifar import BasicBlock

    class PenultimateResNet18(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_planes = 64
            self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(64)

            def make_layer(planes, num_blocks, stride):
                strides = [stride] + [1] * (num_blocks - 1)
                layers = []
                in_p = self.in_planes
                for s in strides:
                    layers.append(BasicBlock(in_p, planes, s))
                    in_p = planes * BasicBlock.expansion
                self.in_planes = planes * BasicBlock.expansion
                return nn.Sequential(*layers)

            self.layer1 = make_layer(64, 2, 1)
            self.layer2 = make_layer(128, 2, 2)
            self.layer3 = make_layer(256, 2, 2)
            self.layer4 = make_layer(512, 2, 2)

        def forward(self, x):
            out = F.relu(self.bn1(self.conv1(x)))
            out = self.layer1(out)
            out = self.layer2(out)
            out = self.layer3(out)
            out = self.layer4(out)
            out = F.avg_pool2d(out, 4)
            return out.view(out.size(0), -1)  # (B, 512) penultimate feature, not L2-normalized

    trunk = PenultimateResNet18()
    return trunk
