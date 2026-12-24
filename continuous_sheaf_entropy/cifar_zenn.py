"""ZENN-style experiment on CIFAR-10 with frozen features (replicates the ZENN training recipe).

    python -m continuous_sheaf_entropy.cifar_zenn            # FEATURES=pixel by default
    FEATURES=dino FEATURE_FILE=... python -m continuous_sheaf_entropy.cifar_zenn

Three methods share the same frozen features (d = 64, unit-norm columns), the same coupled
E/S heads, the same temperature grid, AdamW, and the same epochs:

    zenn_ce     ZENN's supervised objective (CE with soft-min over T); evaluated with ZENN's labelled
                posterior over T, as in the ZENN script.
    sheaf_gd    our net-gain objective, label-free; predictions use the label-free soft-min over T.
    kmeans, logreg   references on the same features (k-means is label-free, logreg is supervised).

ZENN trains a ViT-B/32 end to end on 8 GPUs; that cannot run here. Only the heads, the loss
structure and the optimiser are replicated, on frozen features. Hyper-parameters of sheaf_gd (eps,
gamma) are chosen on the validation subset (oracle accuracy, as in the earlier plans). Test
subset: N_EVAL points, FIT_SEEDS seeds; mean +- standard error reported.
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler

from . import zenn_gd as zg
from .cifar import load_cifar10
from .cifar_common import FEATURES, FIT_SEEDS, N_EVAL, OUT, SEED, log, save_json, write_md
from .cifar_experiments import best_accuracy, make_splits, pixel_pca, to_unit_columns

D = 64
K = 10
EPOCHS = int(os.environ.get("ZENN_EPOCHS", 20))
EPS_GRID = (0.9, 1.3)
GAMMA_GRID = (0.5, 1.0)


def load_splits():
    """Unit-norm features (d, n) for train (45k), validation and test subsets.

    The validation and test indices are the same as in cifar_common.build_features."""
    Xtr, ytr, Xte, yte = load_cifar10()
    tr, va = make_splits(ytr)
    rng = np.random.default_rng(SEED)
    vidx = np.concatenate([rng.choice(va[ytr[va] == k], N_EVAL // 10, replace=False) for k in range(10)])
    tidx = np.random.default_rng(SEED + 1).choice(len(yte), N_EVAL, replace=False)
    if FEATURES == "pixel":
        project = pixel_pca(Xtr[tr], 128)
        Ftr, Fv, Ft = project(Xtr[tr]), project(Xtr[vidx]), project(Xte[tidx])
    else:
        f = np.load(os.environ["FEATURE_FILE"])
        rng_fit = np.random.default_rng(SEED)
        sub = f["tr"][rng_fit.choice(tr, min(10000, tr.size), replace=False)].astype(np.float64)
        mu = sub.mean(axis=0)
        _, _, Vt = np.linalg.svd(sub - mu, full_matrices=False)
        V = Vt[:128].T
        Ftr = (f["tr"][tr] - mu) @ V
        Fv = (f["tr"][vidx] - mu) @ V
        Ft = (f["te"][tidx] - mu) @ V
    return (
        to_unit_columns(Ftr, D), ytr[tr],
        to_unit_columns(Fv, D), ytr[vidx],
        to_unit_columns(Ft, D), yte[tidx],
    )


def heads_input(Z: np.ndarray) -> np.ndarray:
    """Head input X = sqrt(d) Z^T, about unit variance per coordinate."""
    return np.sqrt(Z.shape[0]) * Z.T


def run_sheaf(Ztr, ytr, eps, gamma, seed):
    loss = lambda zb, lp, yb: zg.sheaf_objective(zb, lp, eps, gamma)[0]  # noqa: E731
    params, hist = zg.train(loss, heads_input(Ztr), Ztr, zg.one_hot(ytr, K), d=D, K=K, seed=seed, epochs=EPOCHS)
    return params, hist


def run_zenn_ce(Ztr, ytr, seed):
    params, hist = zg.train(
        lambda zb, lp, yb: zg.zenn_ce_loss(lp, yb), heads_input(Ztr), Ztr, zg.one_hot(ytr, K),
        d=D, K=K, seed=seed, epochs=EPOCHS,
    )
    return params, hist


def eval_sheaf(params, Z, y, eps, gamma):
    X = heads_input(Z)
    pred = zg.predict_label_free(params, Z, eps, gamma, X=X)
    return dict(
        acc=best_accuracy(pred, y, K),
        nmi=float(normalized_mutual_info_score(y, pred)),
        labelled_acc=float(np.mean(zg.predict_labeled(params, X, zg.one_hot(y, K)) == y)),
        objective=zg.label_free_objective(params, Z, eps, gamma, X=X),
        cluster_sizes=np.bincount(pred, minlength=K).tolist(),
    )


def eval_zenn(params, Z, y):
    """ZENN model. acc_T1 and acc_entropy are label-free; acc_labelled is ZENN's protocol and uses y."""
    X = heads_input(Z)
    return dict(
        acc_T1=float(np.mean(zg.predict_T1(params, X) == y)),
        acc_entropy=float(np.mean(zg.predict_entropy_mix(params, X) == y)),
        acc_labelled=float(np.mean(zg.predict_labeled(params, X, zg.one_hot(y, K)) == y)),
        T=np.asarray(zg.temperatures(params)).tolist(),
    )


def main() -> None:
    t0 = time.time()
    Ztr, ytr, Zv, yv, Zt, yt = load_splits()
    log(f"features={FEATURES} d={D} train={Ztr.shape[1]} val={Zv.shape[1]} test={Zt.shape[1]} epochs={EPOCHS}")

    # ---- selection of (eps, gamma) for sheaf_gd on the validation subset (seed 0)
    grid = []
    for eps in EPS_GRID:
        for gamma in GAMMA_GRID:
            params, hist = run_sheaf(Ztr, ytr, eps, gamma, SEED)
            r = eval_sheaf(params, Zv, yv, eps, gamma)
            grid.append(dict(eps=eps, gamma=gamma, val_acc=r["acc"], val_nmi=r["nmi"],
                             final_loss=hist[-1], G_val=r["objective"]["G"], sizes=r["cluster_sizes"]))
            log(f"  val eps={eps} gamma={gamma}: ACC {r['acc']:.4f} NMI {r['nmi']:.4f} "
                f"G_val={np.round(r['objective']['G'], 3).tolist()} t={time.time() - t0:.0f}s")
    best = max(grid, key=lambda g: g["val_acc"])
    eps_s, gamma_s = best["eps"], best["gamma"]
    log(f"selected eps={eps_s} gamma={gamma_s} (validation ACC {best['val_acc']:.4f})")

    # ---- test: three seeds per method
    test = dict(zenn_ce=[], sheaf_gd=[], kmeans=[], logreg=[])
    for seed in FIT_SEEDS[:3]:
        p_ce, h_ce = run_zenn_ce(Ztr, ytr, seed)
        r = eval_zenn(p_ce, Zt, yt)
        test["zenn_ce"].append(dict(seed=seed, **r, final_loss=h_ce[-1]))
        log(f"  seed {seed} zenn_ce test ACC T=1 {r['acc_T1']:.4f} entropy-mix {r['acc_entropy']:.4f} "
            f"(labelled protocol {r['acc_labelled']:.4f}) T={np.round(r['T'], 3).tolist()}")

        p_sh, h_sh = run_sheaf(Ztr, ytr, eps_s, gamma_s, seed)
        r = eval_sheaf(p_sh, Zt, yt, eps_s, gamma_s)
        test["sheaf_gd"].append(dict(seed=seed, acc=r["acc"], nmi=r["nmi"], labelled_acc=r["labelled_acc"],
                                     final_loss=h_sh[-1], G=r["objective"]["G"], dR=r["objective"]["dR"],
                                     Lambda=r["objective"]["Lambda"], T=r["objective"]["T"],
                                     cluster_sizes=r["cluster_sizes"]))
        log(f"  seed {seed} sheaf_gd test ACC {r['acc']:.4f} NMI {r['nmi']:.4f} "
            f"(labelled-posterior ACC {r['labelled_acc']:.4f}) sizes {r['cluster_sizes']}")

        km = KMeans(K, n_init=3, random_state=seed).fit(Zt.T)
        test["kmeans"].append(dict(seed=seed, acc=best_accuracy(km.labels_, yt, K),
                                   nmi=float(normalized_mutual_info_score(yt, km.labels_))))

        sc = StandardScaler().fit(Ztr.T)
        lr = LogisticRegression(max_iter=2000, C=1.0).fit(sc.transform(Ztr.T), ytr)
        test["logreg"].append(dict(seed=seed, acc=float(np.mean(lr.predict(sc.transform(Zt.T)) == yt))))

    def summary(rows, key):
        a = np.array([r[key] for r in rows], dtype=float)
        se = a.std(ddof=1) / np.sqrt(a.size) if a.size > 1 else 0.0
        return float(a.mean()), float(se)

    rows = {
        "ZENN objective, supervised CE, T=1 head (label-free prediction)": summary(test["zenn_ce"], "acc_T1"),
        "ZENN objective, supervised CE, entropy-weighted T mix (label-free)": summary(test["zenn_ce"], "acc_entropy"),
        "ZENN objective, labelled-posterior protocol (uses test labels; not a valid accuracy)": summary(test["zenn_ce"], "acc_labelled"),
        "Sheaf objective, ZENN optimiser (label-free, Hungarian ACC)": summary(test["sheaf_gd"], "acc"),
        "Sheaf objective, ZENN optimiser (label-free, NMI)": summary(test["sheaf_gd"], "nmi"),
        "Sheaf objective, labelled-posterior protocol (uses test labels; diagnostic)": summary(test["sheaf_gd"], "labelled_acc"),
        "k-means (label-free, Hungarian ACC)": summary(test["kmeans"], "acc"),
        "k-means (label-free, NMI)": summary(test["kmeans"], "nmi"),
        "logistic regression (supervised, ACC)": summary(test["logreg"], "acc"),
    }
    out = dict(features=FEATURES, d=D, K=K, epochs=EPOCHS, selected=dict(eps=eps_s, gamma=gamma_s),
               grid=grid, test=test, summary={k: dict(mean=v[0], se=v[1]) for k, v in rows.items()},
               seconds=time.time() - t0)
    save_json("zenn_gd.json", out)
    lines = [f"# ZENN-style experiment, frozen features `{FEATURES}`, d={D}", "",
             f"Epochs {EPOCHS}, selected eps={eps_s}, gamma={gamma_s} (validation). "
             f"Test {N_EVAL} points, seeds {list(FIT_SEEDS[:3])}; mean +- standard error.", "",
             "ACC of the sheaf and k-means rows is Hungarian-matched clustering accuracy (cluster labels are "
             "unknown); the supervised rows are direct accuracies.", "",
             "| method | test |", "|---|---|"]
    lines += [f"| {k} | {m:.4f} +- {s:.4f} |" for k, (m, s) in rows.items()]
    write_md("zenn_gd.md", lines)
    log("wrote " + str(OUT / "zenn_gd.json"))


if __name__ == "__main__":
    sys.exit(main())
