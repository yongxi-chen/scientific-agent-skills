"""Head-to-head comparison of Plans A, B, C and the MCR^2 objective on CIFAR-10.

    python -m continuous_sheaf_entropy.cifar_compare <stage>

Stages (each updates results/cifar/compare.json):
    grid     Plan B/MCR^2 flat grid over (d, eps, method) on the validation split
    prune    Plan B bottom-up pruning from an over-clustered K = 20 partition
    kmeans   k-means baseline, d tuned on validation
    planA    Plan A top-down hierarchy grid (2 superclasses x 5 leaves), validation
    select   Plan C model selection over K = 2..16 by G_null, validation
    corr     Plan C: how well each diagnostic tracks ACC across the grid
    test     every selected configuration evaluated once on the test subset
    report   writes results/cifar/comparison.md

Methods.
    softBA-0.3 / softBA-0.1  soft Blahut-Arimoto with sheaf penalty, gamma annealed to 0.3 / 0.1
    MCR2-flat                same solver with gamma annealed to 0.01, i.e. maximise Delta R only
                             (the MCR^2 objective, no label cost, no hierarchy)
Selection rules.
    oracle   best validation ACC (uses labels; upper reference)
    label-free  Plan B: argmax G_null; MCR^2: argmax Delta R; Plan A: argmax layered G
"""

from __future__ import annotations

import itertools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score

from .cifar import load_cifar10
from .cifar_experiments import best_accuracy, make_splits, pixel_pca, to_unit_columns
from .coding_rate import coding_rate
from .diagnostics import critical_resolution
from .sheaf import (
    Node,
    _column_entropy,
    build_topdown,
    net_gain,
    node_terms,
    null_gain,
    prune_bottom_up,
    recursive_code,
    soft_split,
    split_terms,
)

BASE = Path(__file__).resolve().parent / "results" / "cifar"
# FEATURES=cnn selects the smoke-test encoder features; the output then goes to a separate folder.
FEATURES = os.environ.get("FEATURES", "pixel")
OUT = BASE if FEATURES == "pixel" else BASE / f"smoke_{FEATURES}"
STATE = OUT / "compare.json"
SEED = 0
SUPER = np.array([1, 1, 0, 0, 0, 0, 0, 0, 1, 1])  # 1 = vehicle (airplane, automobile, ship, truck)
GAMMA_END = {"softBA-0.3": 0.3, "softBA-0.1": 0.1, "MCR2-flat": 0.01}
PLAN_A_SCHEDULES = [(0.9, 0.9), (0.9, 0.5), (0.7, 0.7), (0.7, 0.5), (0.5, 0.5)]
PLAN_A_GAMMAS = [0.1, 0.25, 0.5]


# --------------------------------------------------------------------------- #
# Data and shared helpers
# --------------------------------------------------------------------------- #
def build_features():
    """Validation (2000, class balanced, from the 5k held-out split) and test (3000) features.
    PCA is fitted on the 45k training split only; features are returned at 128 dimensions."""
    Xtr, ytr, Xte, yte = load_cifar10()
    tr, va = make_splits(ytr)
    project = pixel_pca(Xtr[tr], 128)
    rng = np.random.default_rng(SEED)
    vidx = np.concatenate([rng.choice(va[ytr[va] == k], 200, replace=False) for k in range(10)])
    tidx = np.random.default_rng(SEED + 1).choice(len(yte), 3000, replace=False)
    if FEATURES != "pixel":
        # External features (FEATURE_FILE): centred, PCA-rotated on the 45k training split so
        # that the first d coordinates are principal components, as for the pixel features.
        f = np.load(os.environ.get("FEATURE_FILE", "/tmp/cifar/cnn_feats.npz"))
        Ftr, Fte = f["tr"], f["te"]
        if Ftr.shape[0] != 50000 or Fte.shape[0] != 10000 or Ftr.shape[1] < 128:
            raise ValueError("feature file must hold tr (50000, d) and te (10000, d) with d >= 128")
        tr, _ = make_splits(ytr)
        rng_fit = np.random.default_rng(SEED)
        sub = Ftr[rng_fit.choice(tr, min(10000, tr.size), replace=False)].astype(np.float64)
        mu = sub.mean(axis=0)
        _, _, Vt = np.linalg.svd(sub - mu, full_matrices=False)
        V = Vt[:128].T
        return dict(Fv=((Ftr[vidx] - mu) @ V), yv=ytr[vidx], Ft=((Fte[tidx] - mu) @ V), yt=yte[tidx])
    return dict(Fv=project(Xtr[vidx]), yv=ytr[vidx], Ft=project(Xte[tidx]), yt=yte[tidx])


def load_state() -> dict:
    return json.loads(STATE.read_text(encoding="utf-8")) if STATE.exists() else {}


def save_state(st: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(st, indent=2, ensure_ascii=False, default=float), encoding="utf-8")


def gammas_for(method: str) -> np.ndarray:
    return np.geomspace(1.0, GAMMA_END[method], 6)


def fit_partition(F: np.ndarray, method: str, d: int, eps: float, K: int = 10, n_init: int = 3):
    Z = to_unit_columns(F, d)
    w = np.ones(Z.shape[1])
    Q, _ = soft_split(Z, w, K, eps, gammas=gammas_for(method), n_iter=60, n_init=n_init, rng=SEED)
    return Z, Q


def partition_metrics(Z, Q, eps, y, seed=SEED) -> dict:
    """Accuracy, NMI and the Plan C diagnostics of a partition Q (K, m)."""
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


def leaves_of(v: Node) -> list:
    if not v.children:
        return [v]
    return [leaf for c in v.children for leaf in leaves_of(c)]


def build_tree(Z, sched, gamma, seed=SEED):
    rng = np.random.default_rng(seed)
    return build_topdown(
        Z,
        eps_of_depth=lambda l: sched[min(l, 1)],
        K_of_depth=lambda l: 2 if l == 0 else 5,
        gamma=gamma,
        rng=rng,
        n_null=10,
        max_depth=2,
        min_mass=5.0,
    )


def eval_tree(Z, y, tree, sched) -> dict:
    """Leaf and superclass accuracy of a hierarchy, the layered net gain, and the
    exact identity G_const = R_root - Z_root checked at one scale on real data."""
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
    return dict(
        leaf_acc=leaf_acc,
        leaf_nmi=leaf_nmi,
        sup_acc=sup_acc,
        n_leaves=len(leaves),
        n_depth1=len(tree.children),
        G_layered=G_layered,
        identity_err=float(identity_err),
    )


def log(msg: str) -> None:
    print(msg, flush=True)


# --------------------------------------------------------------------------- #
# Stages
# --------------------------------------------------------------------------- #
def stage_grid(st: dict, F: dict) -> None:
    rows = []
    for d, eps, method in itertools.product([32, 64, 128], [0.9, 1.3, 1.8], list(GAMMA_END)):
        t = time.time()
        Z, Q = fit_partition(F["Fv"], method, d, eps)
        met = partition_metrics(Z, Q, eps, F["yv"])
        rows.append(dict(method=method, d=d, eps=eps, **met))
        log(
            f"  {method:11s} d={d:3d} eps={eps:.1f}  ACC={met['acc']:.4f} NMI={met['nmi']:.4f} "
            f"dR={met['dR']:7.3f} G={met['G']:7.3f} G_null={met['G_null']:7.3f}  ({time.time() - t:.0f}s)"
        )
    st["grid"] = rows


def _best(rows, key, method_filter=None):
    cand = [r for r in rows if method_filter is None or method_filter(r["method"])]
    return max(cand, key=lambda r: r[key])


def stage_prune(st: dict, F: dict) -> None:
    best = _best(st["grid"], "acc", lambda m: m.startswith("softBA"))
    d, eps, method = best["d"], best["eps"], best["method"]
    log(f"  base partition (oracle softBA): {method} d={d} eps={eps}")
    Z = to_unit_columns(F["Fv"], d)
    Q20, _ = soft_split(Z, np.ones(Z.shape[1]), 20, eps, gammas=gammas_for(method), n_iter=60, n_init=2, rng=SEED)
    weights = list(Q20)
    rows = []
    for gamma in [0.5, 1.0, 2.0]:
        pruned = prune_bottom_up(Z, weights, eps, gamma=gamma)
        pred = np.stack(pruned).argmax(axis=0)
        acc = best_accuracy(pred, F["yv"], len(pruned))
        nmi = float(normalized_mutual_info_score(F["yv"], pred))
        rows.append(dict(gamma=gamma, K_after=len(pruned), acc=acc, nmi=nmi))
        log(f"  prune gamma={gamma:.1f}: K 20 -> {len(pruned)}  ACC={acc:.4f} NMI={nmi:.4f}")
    st["prune"] = dict(base=dict(method=method, d=d, eps=eps), rows=rows)


def stage_kmeans(st: dict, F: dict) -> None:
    rows = []
    for d in [32, 64, 128]:
        Z = to_unit_columns(F["Fv"], d)
        lab = KMeans(10, n_init=5, random_state=SEED).fit(Z.T).labels_
        rows.append(dict(d=d, acc=best_accuracy(lab, F["yv"], 10), nmi=float(normalized_mutual_info_score(F["yv"], lab))))
        log(f"  k-means d={d}: ACC={rows[-1]['acc']:.4f} NMI={rows[-1]['nmi']:.4f}")
    st["kmeans"] = rows


def stage_planA(st: dict, F: dict) -> None:
    d = _best(st["grid"], "acc", lambda m: m.startswith("softBA"))["d"]
    Z = to_unit_columns(F["Fv"], d)
    rows = []
    for sched, g in itertools.product(PLAN_A_SCHEDULES, PLAN_A_GAMMAS):
        t = time.time()
        tree = build_tree(Z, sched, g)
        res = eval_tree(Z, F["yv"], tree, sched)
        rows.append(dict(d=d, sched=list(sched), gamma=g, **res))
        log(
            f"  planA d={d} eps=({sched[0]},{sched[1]}) gamma={g}: leaves={res['n_leaves']} "
            f"superclass ACC={res['sup_acc']:.4f} leaf ACC={res['leaf_acc']:.4f} "
            f"G_layered={res['G_layered']:.3f} identity_err={res['identity_err']:.1e} ({time.time() - t:.0f}s)"
        )
    st["planA"] = rows


def stage_select(st: dict, F: dict) -> None:
    best = _best(st["grid"], "acc", lambda m: m.startswith("softBA"))
    d, eps = best["d"], best["eps"]
    Z = to_unit_columns(F["Fv"], d)
    w = np.ones(Z.shape[1])
    rng = np.random.default_rng(SEED)
    rows = []
    for K in range(2, 17):
        Q, _ = soft_split(Z, w, K, eps, gammas=gammas_for("softBA-0.1"), n_iter=60, n_init=2, rng=SEED)
        met = partition_metrics(Z, Q, eps, F["yv"])
        rows.append(dict(K=K, **met))
        log(f"  K={K:2d}  G={met['G']:8.3f}  G_null={met['G_null']:8.3f}  ACC={met['acc']:.4f}")
    st["select"] = dict(
        d=d,
        eps=eps,
        rows=rows,
        K_null=max(rows, key=lambda r: r["G_null"])["K"],
        K_plain=max(rows, key=lambda r: r["G"])["K"],
        K_oracle=max(rows, key=lambda r: r["acc"])["K"],
    )
    log(f"  argmax G_null K={st['select']['K_null']}  argmax G K={st['select']['K_plain']}  oracle K={st['select']['K_oracle']}")


def stage_corr(st: dict, F: dict) -> None:
    rows = st["grid"]
    acc = np.array([r["acc"] for r in rows])
    out = {}
    for key in ["G", "G_null", "dR", "Lambda", "eta", "mem_entropy"]:
        v = np.array([r[key] for r in rows])
        rho, p = spearmanr(v, acc)
        out[key] = dict(rho=float(rho), p=float(p))
        log(f"  Spearman({key:12s}, ACC) = {rho:+.3f}  (p = {p:.3g})")
    st["corr"] = out


def stage_test(st: dict, F: dict) -> None:
    yt, Ft = F["yt"], F["Ft"]
    grid = st["grid"]
    sb = [r for r in grid if r["method"].startswith("softBA")]
    mc = [r for r in grid if r["method"] == "MCR2-flat"]
    picks = {
        "softBA oracle (val ACC)": _best(grid, "acc", lambda m: m.startswith("softBA")),
        "softBA label-free (G_null)": _best(grid, "G_null", lambda m: m.startswith("softBA")),
        "MCR2-flat oracle (val ACC)": _best(grid, "acc", lambda m: m == "MCR2-flat"),
        "MCR2-flat label-free (max dR)": _best(grid, "dR", lambda m: m == "MCR2-flat"),
        "Plan C: all configs, label-free (G_null)": _best(grid, "G_null"),
    }
    out = {}
    for name, cfg in picks.items():
        t = time.time()
        Z, Q = fit_partition(Ft, cfg["method"], cfg["d"], cfg["eps"])
        met = partition_metrics(Z, Q, cfg["eps"], yt)
        eps_grid = np.geomspace(0.2, 5.0, 30)
        eps_star, _ = critical_resolution(Z, Q, eps_grid)
        out[name] = dict(method=cfg["method"], d=cfg["d"], eps=cfg["eps"], eps_star=eps_star, **met)
        log(f"  {name:42s} {cfg['method']:11s} d={cfg['d']:3d} eps={cfg['eps']:.1f}  test ACC={met['acc']:.4f} NMI={met['nmi']:.4f}  ({time.time() - t:.0f}s)")

    # k-means at the validation-selected d
    kd = max(st["kmeans"], key=lambda r: r["acc"])["d"]
    Zt = to_unit_columns(Ft, kd)
    lab = KMeans(10, n_init=5, random_state=SEED).fit(Zt.T).labels_
    out["k-means (val-tuned d)"] = dict(d=kd, acc=best_accuracy(lab, yt, 10), nmi=float(normalized_mutual_info_score(yt, lab)))
    log(f"  k-means d={kd}  test ACC={out['k-means (val-tuned d)']['acc']:.4f}")

    # Plan B pruning at the validation-selected gamma (label-based choice)
    pr = st["prune"]
    gbest = max(pr["rows"], key=lambda r: r["acc"])["gamma"]
    b = pr["base"]
    Z = to_unit_columns(Ft, b["d"])
    Q20, _ = soft_split(Z, np.ones(Z.shape[1]), 20, b["eps"], gammas=gammas_for(b["method"]), n_iter=60, n_init=2, rng=SEED)
    pruned = prune_bottom_up(Z, list(Q20), b["eps"], gamma=gbest)
    pred = np.stack(pruned).argmax(axis=0)
    out["softBA + bottom-up pruning (val-tuned gamma)"] = dict(
        method=b["method"], d=b["d"], eps=b["eps"], gamma=gbest, K_after=len(pruned),
        acc=best_accuracy(pred, yt, len(pruned)), nmi=float(normalized_mutual_info_score(yt, pred)),
    )
    log(f"  prune gamma={gbest}: K={len(pruned)} test ACC={out['softBA + bottom-up pruning (val-tuned gamma)']['acc']:.4f}")

    # Plan A: oracle leaf ACC and label-free layered G, rebuilt on the test features
    pa = st["planA"]
    d = pa[0]["d"]
    Zt = to_unit_columns(Ft, d)
    for name, row in [("Plan A oracle (val leaf ACC)", max(pa, key=lambda r: r["leaf_acc"])),
                      ("Plan A label-free (layered G)", max(pa, key=lambda r: r["G_layered"]))]:
        sched = tuple(row["sched"])
        tree = build_tree(Zt, sched, row["gamma"])
        res = eval_tree(Zt, yt, tree, sched)
        out[name] = dict(d=d, sched=list(sched), gamma=row["gamma"], **res)
        log(f"  {name}: sched={sched} gamma={row['gamma']}  test leaf ACC={res['leaf_acc']:.4f} superclass ACC={res['sup_acc']:.4f} leaves={res['n_leaves']}")
    st["test"] = out


def stage_report(st: dict, F: dict) -> None:
    t = st["test"]
    ref = ""
    if (BASE / "supervised.json").exists():
        sup = json.loads((BASE / "supervised.json").read_text(encoding="utf-8"))
        ref = (f"Reference (full test set, 10000 images, pixel PCA features): subspace classifier {sup['test_subspace']:.4f}, "
               f"nearest centroid {sup['test_nearest_centroid']:.4f}, logistic regression {sup['test_logistic']:.4f}.")
    lines = [
        f"# CIFAR-10: Plans A/B/C and MCR^2 on {'pixel PCA' if FEATURES == 'pixel' else FEATURES + ' smoke-test'} features",
        "",
        "Test subset: 3000 CIFAR-10 test images (the classifier rows use all 10000).",
        "Hyper-parameters chosen on a 2000-image validation subset of the training split.",
        "",
        "| Method | Selection | d | eps | Test ACC | Test NMI |",
        "|---|---|---|---|---|---|",
    ]
    for name in [
        "softBA oracle (val ACC)", "softBA label-free (G_null)",
        "softBA + bottom-up pruning (val-tuned gamma)",
        "MCR2-flat oracle (val ACC)", "MCR2-flat label-free (max dR)",
        "Plan C: all configs, label-free (G_null)",
    ]:
        r = t[name]
        lines.append(f"| {name} | {r['method']} | {r['d']} | {r['eps']} | {r['acc']:.4f} | {r['nmi']:.4f} |")
    km = t["k-means (val-tuned d)"]
    lines.append(f"| k-means | val-tuned | {km['d']} | - | {km['acc']:.4f} | {km['nmi']:.4f} |")
    for name in ["Plan A oracle (val leaf ACC)", "Plan A label-free (layered G)"]:
        r = t[name]
        lines.append(f"| {name} | hierarchy | {r['d']} | {r['sched']} | leaf {r['leaf_acc']:.4f}, superclass {r['sup_acc']:.4f} | {r['leaf_nmi']:.4f} |")
    lines += [
        "",
        ref,
        "",
        "## Plan C: which diagnostic tracks clustering accuracy (validation, 27 flat configurations)",
        "",
        "| Diagnostic | Spearman rho with ACC | p |",
        "|---|---|---|",
    ]
    for k, v in st["corr"].items():
        lines.append(f"| {k} | {v['rho']:+.3f} | {v['p']:.3g} |")
    lines += [
        "",
        f"K selection without labels: argmax G_null = {st['select']['K_null']}, argmax G = {st['select']['K_plain']}, "
        f"oracle ACC = {st['select']['K_oracle']} (true 10).",
    ]
    (OUT / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log("\n".join(lines))


STAGES = dict(grid=stage_grid, prune=stage_prune, kmeans=stage_kmeans, planA=stage_planA,
              select=stage_select, corr=stage_corr, test=stage_test, report=stage_report)


def main() -> None:
    stage = sys.argv[1]
    t0 = time.time()
    log(f"== {stage}")
    st = load_state()
    F = build_features() if stage in ("grid", "prune", "kmeans", "planA", "select", "test") else None
    STAGES[stage](st, F)
    st.setdefault("seconds", {})[stage] = round(time.time() - t0)
    save_state(st)
    log(f"saved stage {stage} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
