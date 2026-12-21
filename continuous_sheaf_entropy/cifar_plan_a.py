"""Plan A on CIFAR-10: the two-level hierarchy (theory: recursion, net gain, identity checks).

    python -m continuous_sheaf_entropy.cifar_plan_a [grid|test|report]

Stages (default: all three, in order):
    grid    validation grid over d, the (eps_root, eps_leaf) schedule and gamma
    test    select on validation (oracle: best leaf ACC; label-free: best layered G), then
            evaluate each selected configuration on the test subset over FIT_SEEDS
    report  writes plan_a.md

Each tree has 2 superclasses at the root; the leaf count of each superclass is chosen label-free
from LEAF_K by build_topdown, and gamma sets the label-cost threshold of the split test.
"""

from __future__ import annotations

import itertools
import sys
import time

from .cifar_common import (
    D_GRID,
    FEATURES,
    FIT_SEEDS,
    N_EVAL,
    build_features,
    build_tree,
    eval_tree,
    load_json,
    log,
    mean_sd,
    save_json,
    write_md,
)
from .cifar_experiments import to_unit_columns

SCHEDULES = [(0.9, 0.9), (0.9, 0.5), (0.7, 0.7), (0.7, 0.5), (0.5, 0.5)]
GAMMAS = [0.25, 0.5, 0.75]
NAME = "plan_a.json"


def stage_grid(F: dict) -> dict:
    rows = []
    for d, sched, g in itertools.product(D_GRID, SCHEDULES, GAMMAS):
        t = time.time()
        Z = to_unit_columns(F["Fv"], d)
        tree = build_tree(Z, sched, g)
        res = eval_tree(Z, F["yv"], tree, sched)
        rows.append(dict(d=d, sched=list(sched), gamma=g, **res))
        log(
            f"  d={d:3d} sched=({sched[0]},{sched[1]}) gamma={g:<5} leaves={res['n_leaves']:2d} "
            f"{res['leaves_per_superclass']} leaf ACC={res['leaf_acc']:.4f} superclass ACC={res['sup_acc']:.4f} "
            f"G_layered={res['G_layered']:7.3f} identity_err={res['identity_err']:.1e} ({time.time() - t:.0f}s)"
        )
    return dict(grid=rows)


def stage_test(F: dict, st: dict) -> dict:
    grid = st["grid"]
    picks = {
        "oracle (val leaf ACC)": max(grid, key=lambda r: r["leaf_acc"]),
        "label-free (max layered G)": max(grid, key=lambda r: r["G_layered"]),
    }
    out = {}
    for name, cfg in picks.items():
        sched = tuple(cfg["sched"])
        runs = []
        for seed in FIT_SEEDS:
            t = time.time()
            Z = to_unit_columns(F["Ft"], cfg["d"])
            tree = build_tree(Z, sched, cfg["gamma"], seed=seed)
            res = eval_tree(Z, F["yt"], tree, sched)
            runs.append(res)
            log(f"  {name} seed={seed}: leaves={res['n_leaves']} leaf ACC={res['leaf_acc']:.4f} "
                f"superclass ACC={res['sup_acc']:.4f} ({time.time() - t:.0f}s)")
        out[name] = dict(
            d=cfg["d"], sched=cfg["sched"], gamma=cfg["gamma"],
            val=dict(leaf_acc=cfg["leaf_acc"], G_layered=cfg["G_layered"], sup_acc=cfg["sup_acc"]),
            leaf_acc=mean_sd([r["leaf_acc"] for r in runs]),
            leaf_nmi=mean_sd([r["leaf_nmi"] for r in runs]),
            sup_acc=mean_sd([r["sup_acc"] for r in runs]),
            n_leaves=mean_sd([r["n_leaves"] for r in runs]),
            G_layered=mean_sd([r["G_layered"] for r in runs]),
            identity_err=max(r["identity_err"] for r in runs),
        )
    st["test"] = out
    return st


def stage_report(st: dict) -> None:
    t = st["test"]
    lines = [
        f"# Plan A on CIFAR-10 ({FEATURES} features): two-level hierarchy",
        "",
        f"Test subset: {N_EVAL} images, mean and standard deviation over "
        f"{len(FIT_SEEDS)} fitting seeds. Hyper-parameters (d, schedule, gamma) chosen on the validation split.",
        "",
        "| Selection | d | schedule (eps_root, eps_leaf) | gamma | leaves | leaf ACC | superclass ACC | leaf NMI | identity error |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, r in t.items():
        lines.append(
            f"| {name} | {r['d']} | ({r['sched'][0]}, {r['sched'][1]}) | {r['gamma']} | "
            f"{r['n_leaves']['mean']:.1f} | {r['leaf_acc']['mean']:.4f} ± {r['leaf_acc']['sd']:.4f} | "
            f"{r['sup_acc']['mean']:.4f} ± {r['sup_acc']['sd']:.4f} | {r['leaf_nmi']['mean']:.4f} | "
            f"{r['identity_err']:.1e} |"
        )
    lines += ["", "Validation grid: see plan_a.json (key grid)."]
    write_md("plan_a.md", lines)
    log("\n".join(lines))


def main() -> None:
    stages = sys.argv[1:] or ["grid", "test", "report"]
    st = {} if "grid" in stages else load_json(NAME)
    F = build_features() if ("grid" in stages or "test" in stages) else None
    for s in stages:
        t0 = time.time()
        log(f"== plan A stage {s}")
        if s == "grid":
            st.update(stage_grid(F))
        elif s == "test":
            st = stage_test(F, st)
        elif s == "report":
            stage_report(st)
        save_json(NAME, st)
        log(f"saved plan A stage {s} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
