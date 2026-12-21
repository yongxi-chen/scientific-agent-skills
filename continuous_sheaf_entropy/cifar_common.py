"""Shared data, feature and metric helpers for the CIFAR-10 experiments of Plans A, B and C.

Each plan has its own script and its own output file:

    python -m continuous_sheaf_entropy.cifar_plan_a    hierarchy (Plan A)
    python -m continuous_sheaf_entropy.cifar_plan_b    flat soft BA, pruning, MCR^2 and k-means (Plan B)
    python -m continuous_sheaf_entropy.cifar_plan_c    diagnostics and K selection (Plan C; reads plan_b.json)

Features are chosen by the environment variable FEATURES:
    pixel   raw pixels, PCA on the 45k training split (default, no external file)
    dino    frozen DINO ViT-S/16 CLS features, set FEATURE_FILE to an .npz with tr (50000, d) and te (10000, d)
    cnn     frozen smoke-test CNN features, same file format (not comparable with MCR^2-Ctrl)

Outputs go to results/cifar/<FEATURES>/.

Protocol. 50k training images are split into 45k train and 5k held-out (stratified). Hyper-parameters
are chosen on a class-balanced validation subset of the held-out split. A fixed test subset of the test split
is evaluated once per selected configuration, over FIT_SEEDS fitting seeds. Validation and test have the same
size (N_EVAL): the pruning threshold gamma changes the number of clusters with the sample size (see plan_b.md),
so a gamma chosen at one size does not transfer to another.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from sklearn.metrics import normalized_mutual_info_score

from .cifar import load_cifar10
from .cifar_experiments import best_accuracy, make_splits, pixel_pca, to_unit_columns
from .coding_rate import coding_rate
from .sheaf import Node, build_topdown, net_gain, node_terms, recursive_code, soft_split, split_terms, _column_entropy

RESULTS = Path(__file__).resolve().parent / "results" / "cifar"
FEATURES = os.environ.get("FEATURES", "pixel")
OUT = RESULTS / FEATURES
SEED = 0  # split seed and the selection-stage fitting seed
N_EVAL = 2000  # validation and test subset size (equal, see the module docstring)
FIT_SEEDS = (0, 1, 2, 3, 4)  # fitting seeds for the test-set evaluation
D_GRID = (32, 64, 128)
EPS_GRID = (0.9, 1.3, 1.8)
GAMMA_END = {"softBA-0.3": 0.3, "softBA-0.1": 0.1, "MCR2-flat": 0.01}
SUPER = np.array([1, 1, 0, 0, 0, 0, 0, 0, 1, 1])  # 1 = vehicle (airplane, automobile, ship, truck)


def log(msg: str) -> None:
    print(msg, flush=True)


# --------------------------------------------------------------------------- #
# Features
# --------------------------------------------------------------------------- #
def build_features() -> dict:
    """Validation (N_EVAL, class balanced) and test (N_EVAL) features, 128 dimensions each.

    Pixel: mean-centred PCA on the 45k training split. External features (FEATURE_FILE): centred and
    rotated by their own PCA on the 45k training split, so the first d coordinates are principal
    components as for pixels.
    """
    Xtr, ytr, Xte, yte = load_cifar10()
    tr, va = make_splits(ytr)
    rng = np.random.default_rng(SEED)
    vidx = np.concatenate([rng.choice(va[ytr[va] == k], N_EVAL // 10, replace=False) for k in range(10)])
    tidx = np.random.default_rng(SEED + 1).choice(len(yte), N_EVAL, replace=False)
    if FEATURES == "pixel":
        project = pixel_pca(Xtr[tr], 128)
        return dict(Fv=project(Xtr[vidx]), yv=ytr[vidx], Ft=project(Xte[tidx]), yt=yte[tidx])
    path = os.environ.get("FEATURE_FILE")
    if not path:
        raise SystemExit("FEATURES != pixel requires FEATURE_FILE=<path to .npz with tr and te arrays>")
    f = np.load(path)
    Ftr, Fte = f["tr"], f["te"]
    if Ftr.shape[0] != 50000 or Fte.shape[0] != 10000 or Ftr.shape[1] < 128:
        raise ValueError("feature file must hold tr (50000, d) and te (10000, d) with d >= 128")
    rng_fit = np.random.default_rng(SEED)
    sub = Ftr[rng_fit.choice(tr, min(10000, tr.size), replace=False)].astype(np.float64)
    mu = sub.mean(axis=0)
    _, _, Vt = np.linalg.svd(sub - mu, full_matrices=False)
    V = Vt[:128].T
    return dict(Fv=(Ftr[vidx] - mu) @ V, yv=ytr[vidx], Ft=(Fte[tidx] - mu) @ V, yt=yte[tidx])


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #
def save_json(name: str, obj) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=float), encoding="utf-8")


def load_json(name: str):
    path = OUT / name
    if not path.exists():
        raise SystemExit(f"{path} is missing; run the earlier plan script first")
    return json.loads(path.read_text(encoding="utf-8"))


def write_md(name: str, lines: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# Flat partitions
# --------------------------------------------------------------------------- #
def gammas_for(method: str) -> np.ndarray:
    return np.geomspace(1.0, GAMMA_END[method], 6)


def fit_partition(F: np.ndarray, method: str, d: int, eps: float, K: int = 10, n_init: int = 3, seed: int = SEED):
    Z = to_unit_columns(F, d)
    w = np.ones(Z.shape[1])
    Q, _ = soft_split(Z, w, K, eps, gammas=gammas_for(method), n_iter=60, n_init=n_init, rng=seed)
    return Z, Q


def partition_metrics(Z, Q, eps, y, seed: int = SEED) -> dict:
    """Accuracy, NMI and the flat diagnostics of a partition Q (K, m)."""
    from .sheaf import null_gain

    rng = np.random.default_rng(seed)
    m, K = Z.shape[1], Q.shape[0]
    w = np.ones(m)
    s = split_terms(Z, w, Q, eps)
    base = null_gain(Z, w, K, eps, 10, rng)
    pred = Q.argmax(axis=0)
    return dict(
        acc=best_accuracy(pred, y, K),
        nmi=float(normalized_mutual_info_score(y, pred)),
        dR=s["dR"],
        Lambda=s["Lam"],
        G=s["dR"] - s["Lam"],
        G_null=s["dR"] - base - s["Lam"],
        eta=s["dR"] / max(s["Lam"], 1e-12),
        mem_entropy=float(np.mean(_column_entropy(Q))),
    )


# --------------------------------------------------------------------------- #
# Hierarchies
# --------------------------------------------------------------------------- #
def leaves_of(v: Node) -> list:
    if not v.children:
        return [v]
    return [leaf for c in v.children for leaf in leaves_of(c)]


ROOT_K = (2,)  # two superclasses at the root
LEAF_K = (2, 3, 4, 5, 6)  # candidate leaf counts per superclass, chosen label-free


def build_tree(Z, sched, gamma, seed: int = SEED) -> Node:
    """Two-level hierarchy: root split into 2 superclasses, each split into 2..6 leaves.

    The leaf count of each superclass is chosen by the label-free criterion of build_topdown,
    and gamma is the label-cost threshold of the acceptance test.
    """
    rng = np.random.default_rng(seed)
    return build_topdown(
        Z,
        eps_of_depth=lambda l: sched[min(l, 1)],
        K_of_depth=lambda l: ROOT_K if l == 0 else LEAF_K,
        gamma=gamma,
        rng=rng,
        n_null=10,
        max_depth=2,
        min_mass=5.0,
        split_kwargs=dict(gammas=gammas_for("softBA-0.1"), n_iter=60, n_init=2),
    )


def eval_tree(Z, y, tree: Node, sched) -> dict:
    """Leaf and superclass accuracy, layered net gain and the identity check G_const = R_root - Z_root."""
    leaves = leaves_of(tree)
    leaf_pred = np.stack([leaf.w for leaf in leaves]).argmax(axis=0)
    leaf_acc = best_accuracy(leaf_pred, y, len(leaves))
    leaf_nmi = float(normalized_mutual_info_score(y, leaf_pred))
    if tree.children:
        sup_pred = np.stack([c.w for c in tree.children]).argmax(axis=0)
        sup_acc = best_accuracy(sup_pred, SUPER[y], len(tree.children))
    else:
        sup_acc = float("nan")
    G_layered = net_gain(node_terms(Z, tree, lambda l: sched[min(l, 1)]))
    e = sched[1]
    G_const = net_gain(node_terms(Z, tree, lambda l: e))
    identity_err = abs(G_const - (coding_rate(Z, tree.w, e) - recursive_code(Z, tree, e)))
    leaves_per_super = [len(c.children) if c.children else 1 for c in tree.children] if tree.children else []
    return dict(
        leaf_acc=leaf_acc,
        leaf_nmi=leaf_nmi,
        sup_acc=sup_acc,
        n_leaves=len(leaves),
        leaves_per_superclass=leaves_per_super,
        G_layered=G_layered,
        identity_err=float(identity_err),
    )


def mean_sd(xs) -> dict:
    a = np.asarray(xs, dtype=float)
    return dict(mean=float(a.mean()), sd=float(a.std(ddof=1)) if a.size > 1 else 0.0, values=[float(x) for x in a])
