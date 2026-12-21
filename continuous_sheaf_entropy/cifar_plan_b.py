"""Plan B on CIFAR-10: the flat soft Blahut-Arimoto algorithm, pruning, and the baselines.

    python -m continuous_sheaf_entropy.cifar_plan_b [grid|prune|kmeans|test|report]

Stages (default: all, in order; each writes plan_b.json):
    grid    validation grid over d, eps and method (softBA-0.3, softBA-0.1, MCR2-flat)
    prune   bottom-up pruning from a K = 20 over-clustering, for PRUNE_GAMMAS and FIT_SEEDS,
            on the validation and the test features (both reported; nothing is selected silently)
    kmeans  k-means baseline, d chosen on validation
    test    each selected configuration on the test subset over FIT_SEEDS
    report  writes plan_b.md

Selection rules. oracle: best validation ACC (uses labels). label-free: softBA picks argmax G_null
(Plan C criterion), MCR2-flat picks argmax dR (its objective). Pruning gamma: best mean validation
ACC over the seeds (oracle); the test table shows every gamma.
"""

from __future__ import annotations

import itertools
import sys
import time

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score

from .cifar_common import (
    D_GRID,
    EPS_GRID,
    FEATURES,
    FIT_SEEDS,
    GAMMA_END,
    N_EVAL,
    SEED,
    build_features,
    fit_partition,
    gammas_for,
    load_json,
    log,
    mean_sd,
    partition_metrics,
    save_json,
    write_md,
)
from .cifar_experiments import best_accuracy, to_unit_columns
from .sheaf import prune_bottom_up, soft_split

NAME = "plan_b.json"
PRUNE_GAMMAS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
PRUNE_START_K = 20


def _pick(rows, key, keep=lambda m: True):
    cand = [r for r in rows if keep(r["method"])]
    return max(cand, key=lambda r: r[key])


def stage_grid(F: dict) -> dict:
    rows = []
    for d, eps, method in itertools.product(D_GRID, EPS_GRID, list(GAMMA_END)):
        t = time.time()
        Z, Q = fit_partition(F["Fv"], method, d, eps, seed=SEED)
        met = partition_metrics(Z, Q, eps, F["yv"])
        rows.append(dict(method=method, d=d, eps=eps, **met))
        log(f"  {method:11s} d={d:3d} eps={eps:.1f} ACC={met['acc']:.4f} NMI={met['nmi']:.4f} "
            f"dR={met['dR']:7.3f} G={met['G']:7.3f} G_null={met['G_null']:7.3f} ({time.time() - t:.0f}s)")
    return dict(grid=rows)


def _prune_once(F_split: np.ndarray, y: np.ndarray, d: int, eps: float, method: str, seed: int, gamma: float):
    """Over-cluster to K=20 with soft BA, then prune with threshold gamma. Returns (K_after, ACC, NMI)."""
    Z = to_unit_columns(F_split, d)
    Q20, _ = soft_split(Z, np.ones(Z.shape[1]), PRUNE_START_K, eps, gammas=gammas_for(method),
                        n_iter=60, n_init=2, rng=seed)
    pruned = prune_bottom_up(Z, list(Q20), eps, gamma=gamma, n_null=5, rng=seed)
    pred = np.stack(pruned).argmax(axis=0)
    return len(pruned), best_accuracy(pred, y, len(pruned)), float(normalized_mutual_info_score(y, pred))


def stage_prune(F: dict, st: dict) -> dict:
    base = _pick(st["grid"], "acc", lambda m: m.startswith("softBA"))
    d, eps, method = base["d"], base["eps"], base["method"]
    rows = []
    for split, X, y in [("val", F["Fv"], F["yv"]), ("test", F["Ft"], F["yt"])]:
        for seed, g in itertools.product(FIT_SEEDS, PRUNE_GAMMAS):
            k, acc, nmi = _prune_once(X, y, d, eps, method, seed, g)
            rows.append(dict(split=split, seed=seed, gamma=g, K_after=k, acc=acc, nmi=nmi))
            log(f"  prune {split:4s} seed={seed} gamma={g:<5} K {PRUNE_START_K} -> {k:2d}  ACC={acc:.4f}")
    # oracle gamma: best mean validation ACC across seeds
    val_mean = {g: np.mean([r["acc"] for r in rows if r["split"] == "val" and r["gamma"] == g]) for g in PRUNE_GAMMAS}
    g_star = max(val_mean, key=val_mean.get)
    st["prune"] = dict(base=dict(method=method, d=d, eps=eps), rows=rows, gamma_oracle=g_star,
                       val_mean_acc={str(g): float(v) for g, v in val_mean.items()})
    log(f"  oracle gamma (val mean ACC) = {g_star}")
    return st


def stage_kmeans(F: dict) -> dict:
    rows = []
    for d in D_GRID:
        Z = to_unit_columns(F["Fv"], d)
        lab = KMeans(10, n_init=5, random_state=SEED).fit(Z.T).labels_
        rows.append(dict(d=d, acc=best_accuracy(lab, F["yv"], 10),
                         nmi=float(normalized_mutual_info_score(F["yv"], lab))))
        log(f"  k-means d={d}: val ACC={rows[-1]['acc']:.4f}")
    return dict(kmeans=rows)


def _kmeans_test(F: dict, d: int) -> list[dict]:
    out = []
    Z = to_unit_columns(F["Ft"], d)
    for seed in FIT_SEEDS:
        lab = KMeans(10, n_init=5, random_state=seed).fit(Z.T).labels_
        out.append(dict(acc=best_accuracy(lab, F["yt"], 10), nmi=float(normalized_mutual_info_score(F["yt"], lab))))
    return out


def stage_test(F: dict, st: dict) -> dict:
    grid = st["grid"]
    picks = {
        "softBA oracle (val ACC)": _pick(grid, "acc", lambda m: m.startswith("softBA")),
        "softBA label-free (G_null)": _pick(grid, "G_null", lambda m: m.startswith("softBA")),
        "MCR2-flat oracle (val ACC)": _pick(grid, "acc", lambda m: m == "MCR2-flat"),
        "MCR2-flat label-free (max dR)": _pick(grid, "dR", lambda m: m == "MCR2-flat"),
    }
    out = {}
    for name, cfg in picks.items():
        runs = []
        for seed in FIT_SEEDS:
            Z, Q = fit_partition(F["Ft"], cfg["method"], cfg["d"], cfg["eps"], seed=seed)
            runs.append(partition_metrics(Z, Q, cfg["eps"], F["yt"], seed=seed))
        out[name] = _summarise(cfg, runs)
        log(f"  {name:32s} {cfg['method']:11s} d={cfg['d']} eps={cfg['eps']}  test ACC "
            f"{out[name]['acc']['mean']:.4f} ± {out[name]['acc']['sd']:.4f}")

    # pruning at the oracle gamma, refit on the test features with each seed
    pr = st["prune"]
    g = pr["gamma_oracle"]
    runs = []
    for seed in FIT_SEEDS:
        k, acc, nmi = _prune_once(F["Ft"], F["yt"], pr["base"]["d"], pr["base"]["eps"],
                                  pr["base"]["method"], seed, g)
        runs.append(dict(K_after=k, acc=acc, nmi=nmi))
    out["softBA + pruning (val-oracle gamma)"] = dict(
        method=pr["base"]["method"], d=pr["base"]["d"], eps=pr["base"]["eps"], gamma=g,
        K_after=mean_sd([r["K_after"] for r in runs]), acc=mean_sd([r["acc"] for r in runs]),
        nmi=mean_sd([r["nmi"] for r in runs]),
    )
    log(f"  softBA + pruning gamma={g}: K {PRUNE_START_K} -> {out['softBA + pruning (val-oracle gamma)']['K_after']['mean']:.1f}"
        f"  test ACC {out['softBA + pruning (val-oracle gamma)']['acc']['mean']:.4f}")

    km_d = _pick(st["kmeans"], "acc")["d"]
    km = _kmeans_test(F, km_d)
    out["k-means (val-tuned d)"] = dict(d=km_d, acc=mean_sd([r["acc"] for r in km]),
                                        nmi=mean_sd([r["nmi"] for r in km]))
    log(f"  k-means d={km_d}: test ACC {out['k-means (val-tuned d)']['acc']['mean']:.4f}")
    st["test"] = out
    return st


def _summarise(cfg: dict, runs: list[dict]) -> dict:
    return dict(
        method=cfg["method"], d=cfg["d"], eps=cfg["eps"],
        val=dict(acc=cfg["acc"], G_null=cfg["G_null"], dR=cfg["dR"]),
        acc=mean_sd([r["acc"] for r in runs]),
        nmi=mean_sd([r["nmi"] for r in runs]),
        dR=mean_sd([r["dR"] for r in runs]),
        Lambda=mean_sd([r["Lambda"] for r in runs]),
        G=mean_sd([r["G"] for r in runs]),
        G_null=mean_sd([r["G_null"] for r in runs]),
    )


def stage_report(st: dict) -> None:
    t = st["test"]
    lines = [
        f"# Plan B on CIFAR-10 ({FEATURES} features): flat soft Blahut-Arimoto, pruning, baselines",
        "",
        f"Test subset: {N_EVAL} images; mean ± standard deviation over {len(FIT_SEEDS)} fitting seeds.",
        f"Hyper-parameters chosen on the {N_EVAL}-image validation subset.",
        "",
        "| Method | Selection | d | eps | Test ACC | Test NMI |",
        "|---|---|---|---|---|---|",
    ]
    for name, r in t.items():
        if "method" in r and "eps" in r and "K_after" not in r:
            sel = name
            lines.append(f"| {r['method']} | {sel} | {r['d']} | {r['eps']} | "
                         f"{r['acc']['mean']:.4f} ± {r['acc']['sd']:.4f} | {r['nmi']['mean']:.4f} |")
        elif "K_after" in r:
            lines.append(f"| softBA + pruning | gamma={r['gamma']}, K 20 -> {r['K_after']['mean']:.1f} ± "
                         f"{r['K_after']['sd']:.1f} | {r['d']} | {r['eps']} | "
                         f"{r['acc']['mean']:.4f} ± {r['acc']['sd']:.4f} | {r['nmi']['mean']:.4f} |")
        else:
            lines.append(f"| k-means | val-tuned | {r['d']} | - | {r['acc']['mean']:.4f} ± {r['acc']['sd']:.4f} | "
                         f"{r['nmi']['mean']:.4f} |")
    lines += ["", "Pruning sweep (all gammas, both splits) is in plan_b.json under prune.rows."]
    write_md("plan_b.md", lines)
    log("\n".join(lines))


def main() -> None:
    stages = sys.argv[1:] or ["grid", "prune", "kmeans", "test", "report"]
    st = {} if "grid" in stages else load_json(NAME)
    F = build_features() if any(s in stages for s in ("grid", "prune", "kmeans", "test")) else None
    for s in stages:
        t0 = time.time()
        log(f"== plan B stage {s}")
        if s == "grid":
            st.update(stage_grid(F))
        elif s == "prune":
            st = stage_prune(F, st)
        elif s == "kmeans":
            st.update(stage_kmeans(F))
        elif s == "test":
            st = stage_test(F, st)
        elif s == "report":
            stage_report(st)
        save_json(NAME, st)
        log(f"saved plan B stage {s} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
