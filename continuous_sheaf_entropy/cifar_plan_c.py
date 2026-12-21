"""Plan C on CIFAR-10: diagnostics, label-free model selection, and the diagnostic checks M1-M7.

    python -m continuous_sheaf_entropy.cifar_plan_c [corr|select|test|report]

Requires plan_b.json (the validation grid and the oracle softBA choice). Stages (default: all):
    corr    Spearman correlation of each diagnostic with validation ACC over the flat grid,
            pooled, within each d and within each eps (the grid has 27 rows, but the three methods at
            one (d, eps) are nearly the same partition, so these are not independent tests)
    select  choose K in 2..16 at the oracle softBA (d, eps) by argmax G_null (label-free) and by argmax
            G and by oracle ACC, over FIT_SEEDS; K_sel = median of the per-seed argmax G_null
    test    fit K_sel on the test features over FIT_SEEDS; report M1 (net gain), M3 (eta), M4 (critical
            scale), M5 (compression rho), M6 (membership entropy, Lambda/H(p)), M7 (max principal cosine)
    report  writes plan_c.md
"""

from __future__ import annotations

import sys
import time

import numpy as np
from scipy.stats import spearmanr

from .cifar_common import (
    FEATURES,
    FIT_SEEDS,
    build_features,
    gammas_for,
    load_json,
    log,
    mean_sd,
    partition_metrics,
    save_json,
    write_md,
)
from .cifar_experiments import to_unit_columns
from .diagnostics import critical_resolution, flat_report
from .sheaf import soft_split

NAME = "plan_c.json"
K_RANGE = range(2, 17)
DIAGNOSTICS = ["G", "G_null", "dR", "Lambda", "eta", "mem_entropy"]
EPS_CRIT = np.geomspace(0.2, 5.0, 30)


def _corr(rows):
    acc = np.array([r["acc"] for r in rows])
    out = {}
    for key in DIAGNOSTICS:
        v = np.array([r[key] for r in rows], dtype=float)
        rho, p = spearmanr(v, acc)
        out[key] = dict(rho=float(rho), p=float(p))
    return out


def stage_corr(pb: dict) -> dict:
    grid = pb["grid"]
    res = {"pooled": _corr(grid)}
    for d in sorted({r["d"] for r in grid}):
        res[f"d={d}"] = _corr([r for r in grid if r["d"] == d])
    for e in sorted({r["eps"] for r in grid}):
        res[f"eps={e}"] = _corr([r for r in grid if r["eps"] == e])
    for key in ["pooled", "d=32", "d=64", "d=128"]:
        log(f"  {key:9s} " + "  ".join(f"{k}={res[key][k]['rho']:+.2f}" for k in DIAGNOSTICS))
    return dict(corr=res)


def stage_select(F: dict, pb: dict) -> dict:
    base = max((r for r in pb["grid"] if r["method"].startswith("softBA")), key=lambda r: r["acc"])
    d, eps = base["d"], base["eps"]
    per_seed = []
    for seed in FIT_SEEDS:
        Z = to_unit_columns(F["Fv"], d)
        rows = []
        for K in K_RANGE:
            Q, _ = soft_split(Z, np.ones(Z.shape[1]), K, eps, gammas=gammas_for("softBA-0.1"), n_iter=60,
                              n_init=2, rng=seed)
            met = partition_metrics(Z, Q, eps, F["yv"], seed=seed)
            rows.append(dict(K=K, **met))
            log(f"  seed={seed} K={K:2d} G={met['G']:8.3f} G_null={met['G_null']:8.3f} ACC={met['acc']:.4f}")
        per_seed.append(rows)
    curves = {}
    for key in ["G", "G_null", "acc"]:
        curves[key] = [float(np.mean([rows[i][key] for rows in per_seed])) for i in range(len(K_RANGE))]
    sel = dict(
        d=d, eps=eps,
        curves_mean=curves,
        K_null_per_seed=[max(rows, key=lambda r: r["G_null"])["K"] for rows in per_seed],
        K_plain_per_seed=[max(rows, key=lambda r: r["G"])["K"] for rows in per_seed],
        K_oracle_per_seed=[max(rows, key=lambda r: r["acc"])["K"] for rows in per_seed],
        rows_seed0=per_seed[0],
    )
    sel["K_sel"] = int(np.median(sel["K_null_per_seed"]))
    log(f"  K_sel (median argmax G_null) = {sel['K_sel']}; per seed {sel['K_null_per_seed']}")
    return dict(select=sel)


def stage_test(F: dict, st: dict) -> dict:
    sel = st["select"]
    d, eps, K = sel["d"], sel["eps"], sel["K_sel"]
    runs = []
    for seed in FIT_SEEDS:
        t = time.time()
        Z = to_unit_columns(F["Ft"], d)
        Q, _ = soft_split(Z, np.ones(Z.shape[1]), K, eps, gammas=gammas_for("softBA-0.1"), n_iter=60, n_init=2,
                          rng=seed)
        met = partition_metrics(Z, Q, eps, F["yt"], seed=seed)
        rep = flat_report(Z, Q, eps)
        eps_star, _ = critical_resolution(Z, Q, EPS_CRIT)
        runs.append(dict(
            acc=met["acc"], nmi=met["nmi"], G=met["G"], G_null=met["G_null"], eta=met["eta"],
            M4_eps_star=eps_star, M5_rho=rep["rho"], M6_membership_entropy=rep["membership_entropy"],
            M6_label_sharpness=rep["label_sharpness"], M7_max_principal_cos=rep["max_principal_cos"],
        ))
        log(f"  test seed={seed} K={K} ACC={met['acc']:.4f} G={met['G']:.3f} eps*={eps_star:.3f} "
            f"rho={rep['rho']:.3f} cos={rep['max_principal_cos']:.3f} ({time.time() - t:.0f}s)")
    out = {k: mean_sd([r[k] for r in runs]) for k in runs[0]}
    st["test"] = dict(d=d, eps=eps, K=K, metrics=out)
    return st


def stage_report(st: dict) -> None:
    sel, t = st["select"], st["test"]
    lines = [
        f"# Plan C on CIFAR-10 ({FEATURES} features): diagnostics and label-free model selection",
        "",
        "## Which diagnostic tracks validation ACC (flat grid of plan_b.json)",
        "",
        "| Group | " + " | ".join(DIAGNOSTICS) + " |",
        "|---|" + "---|" * len(DIAGNOSTICS),
    ]
    for g, res in st["corr"].items():
        lines.append(f"| {g} | " + " | ".join(f"{res[k]['rho']:+.2f}" for k in DIAGNOSTICS) + " |")
    lines += [
        "",
        "Spearman rho with validation ACC. The pooled row has 27 rows but only about 9 independent (d, eps) cells.",
        "",
        f"## K selection at the oracle softBA configuration (d={sel['d']}, eps={sel['eps']}; oracle K = 10)",
        "",
        f"Per-seed argmax G_null: {sel['K_null_per_seed']}; argmax G: {sel['K_plain_per_seed']}; "
        f"oracle ACC: {sel['K_oracle_per_seed']}. Selected K (median argmax G_null) = {sel['K_sel']}.",
        "",
        f"## Test subset at K = {t['K']}: diagnostics M1-M7 (mean ± sd over {len(FIT_SEEDS)} seeds)",
        "",
        "| Quantity | Value |",
        "|---|---|",
    ]
    labels = {
        "acc": "ACC", "nmi": "NMI", "G": "M1 net gain G", "G_null": "M1 null-corrected G_null",
        "eta": "M3 efficiency eta", "M4_eps_star": "M4 critical scale eps*",
        "M5_rho": "M5 compression rho", "M6_membership_entropy": "M6 membership entropy",
        "M6_label_sharpness": "M6 Lambda/H(p)", "M7_max_principal_cos": "M7 max principal cosine",
    }
    for k, lab in labels.items():
        v = t["metrics"][k]
        lines.append(f"| {lab} | {v['mean']:.4f} ± {v['sd']:.4f} |")
    write_md("plan_c.md", lines)
    log("\n".join(lines))


def main() -> None:
    stages = sys.argv[1:] or ["corr", "select", "test", "report"]
    pb = load_json("plan_b.json")
    st = {} if "corr" in stages else load_json(NAME)
    F = build_features() if any(s in stages for s in ("select", "test")) else None
    for s in stages:
        t0 = time.time()
        log(f"== plan C stage {s}")
        if s == "corr":
            st.update(stage_corr(pb))
        elif s == "select":
            st.update(stage_select(F, pb))
        elif s == "test":
            st = stage_test(F, st)
        elif s == "report":
            stage_report(st)
        save_json(NAME, st)
        log(f"saved plan C stage {s} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
