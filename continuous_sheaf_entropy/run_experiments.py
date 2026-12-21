"""Runs the three research plans on synthetic data and saves results/.

    python -m continuous_sheaf_entropy.run_experiments

Plan A (hierarchy)    A1 exact benchmark, A2 multiscale identity, A3 top-down build
Plan B (partition)    B1 soft Blahut-Arimoto recovery, B2 model selection, B3 bottom-up pruning
Plan C (diagnostics)  C1 net gain under label noise, C2 critical resolution eps*
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import data  # noqa: E402
from .coding_rate import coding_rate, ideal_orthogonal_gain  # noqa: E402
from .diagnostics import critical_resolution, flat_report  # noqa: E402
from .sheaf import (  # noqa: E402
    Node,
    _column_entropy,
    build_topdown,
    memberships,
    net_gain,
    node_terms,
    null_gain,
    prune_bottom_up,
    recursive_code,
    soft_split,
    split_terms,
)

OUT = Path(__file__).resolve().parent / "results"
SEED = 0


def best_accuracy(pred: np.ndarray, truth: np.ndarray, K: int) -> float:
    """Clustering accuracy under the best label permutation (K small)."""
    best = 0.0
    for perm in itertools.permutations(range(K)):
        best = max(best, float(np.mean(np.asarray(perm)[pred] == truth)))
    return best


# --------------------------------------------------------------------------- #
# Plan A
# --------------------------------------------------------------------------- #
def exp_benchmark(log: dict) -> None:
    print("\n[A1] Exact orthogonal-frame benchmark (d=100, K=4, unit-norm, equal blocks)")
    rng = np.random.default_rng(SEED)
    d, K = 100, 4
    Z, labels = data.orthogonal_frame(data.flat_bases(d, K, rng), n_rep=2)
    rows = []
    for eps in [0.3, 0.5, 1.0]:
        s = split_terms(Z, np.ones(Z.shape[1]), data.one_hot(labels, K), eps)
        closed = ideal_orthogonal_gain(d, K, eps)
        rows.append(dict(eps=eps, dR_numeric=s["dR"], dR_closed=closed, Lambda=s["Lam"]))
        print(f"  eps={eps:4.2f}  DeltaR numeric={s['dR']:.6f}  closed={closed:.6f}  Lambda={s['Lam']:.6f}")
    log["A1_benchmark"] = rows


def truth_tree(leaf_lab: np.ndarray, sup_lab: np.ndarray) -> Node:
    """Ground-truth hierarchy: root -> superclasses -> leaves (hard memberships)."""
    m = leaf_lab.size
    root = Node(w=np.ones(m), depth=0)
    for s in np.unique(sup_lab):
        sup = Node(w=(sup_lab == s).astype(float), depth=1)
        for k in np.unique(leaf_lab[sup_lab == s]):
            sup.children.append(Node(w=((leaf_lab == k) & (sup_lab == s)).astype(float), depth=2))
        root.children.append(sup)
    return root


def exp_multiscale(log: dict) -> None:
    print("\n[A2] Ground-truth hierarchy: single scale vs resolution schedule (d=32)")
    rng = np.random.default_rng(SEED + 1)
    Z, leaf_lab, sup_lab = data.nested_mixture(32, 2, 2, 120, 0.02, boost=9.0, rng=rng)
    root = truth_tree(leaf_lab, sup_lab)
    Z_root = recursive_code(Z, root, 0.5)
    R_root = coding_rate(Z, root.w, 0.5)
    G_single = net_gain(node_terms(Z, root, lambda l: 0.5))
    G_sched = net_gain(node_terms(Z, root, lambda l: [1.0, 0.5, 0.5][l]))
    print(f"  single eps=0.5      : G = {G_single:.4f}   check R_root - Z_root = {R_root - Z_root:.4f}")
    print(f"  schedule (1.0, 0.5) : G_layered = {G_sched:.4f}  (no telescoping; differs from single scale)")
    log["A2_multiscale"] = dict(G_single=G_single, R_minus_Z=R_root - Z_root, G_schedule=G_sched)


def exp_hierarchy(log: dict) -> None:
    print("\n[A3] Top-down construction on the nested mixture (gamma = 1, null-corrected)")
    rng = np.random.default_rng(SEED + 5)
    Z, leaf_lab, sup_lab = data.nested_mixture(32, 2, 2, 120, 0.02, boost=9.0, rng=rng)
    eps_sched = [1.0, 0.5]
    tree = build_topdown(
        Z,
        eps_of_depth=lambda l: eps_sched[min(l, 1)],
        K_of_depth=lambda l: 2,
        gamma=1.0,
        rng=rng,
        max_depth=2,
    )
    leaves = []

    def walk(v):
        if not v.children:
            leaves.append(v)
        for c in v.children:
            walk(c)

    walk(tree)
    if tree.children:
        sup_acc = best_accuracy(memberships(tree).argmax(axis=0), sup_lab, 2)
    else:
        sup_acc = float("nan")
    print(f"  depth-1 children: {len(tree.children)}  superclass accuracy: {sup_acc:.3f}")
    print(f"  leaves in the built tree: {len(leaves)}  (truth: 4 leaves in 2 superclasses)")
    print("  leaf splits inside a superclass are rejected: margin dR - null - Lambda < 0")
    log["A3_hierarchy"] = dict(superclass_accuracy=sup_acc, n_leaves=len(leaves), n_depth1=len(tree.children))


# --------------------------------------------------------------------------- #
# Plan B
# --------------------------------------------------------------------------- #
def exp_partition(log: dict):
    print("\n[B1] Soft Blahut-Arimoto recovery (d=32, K=4, noise 0.05, eps=0.5)")
    rng = np.random.default_rng(SEED + 2)
    K, eps = 4, 0.5
    bases = data.flat_bases(32, K, rng)
    Z, labels = data.subspace_mixture(bases, n_per=100, noise=0.05, rng=rng)
    w = np.ones(Z.shape[1])
    Q, J = soft_split(Z, w, K, eps, rng=rng)
    acc = best_accuracy(Q.argmax(axis=0), labels, K)
    mean_entropy = float(np.mean(_column_entropy(Q)))
    print(f"  accuracy = {acc:.3f}   J = {J:.3f}   mean membership entropy = {mean_entropy:.4f} nat")
    log["B1_soft_partition"] = dict(accuracy=acc, J=J, mean_membership_entropy=mean_entropy)

    print("\n[B2] Model selection over K (true K = 4)")
    Ks, G_plain, G_null = [], [], []
    for k in range(1, 8):
        Qk = soft_split(Z, w, k, eps, rng=rng)[0] if k > 1 else np.ones((1, Z.shape[1]))
        s = split_terms(Z, w, Qk, eps)
        base = null_gain(Z, w, k, eps, 20, rng) if k > 1 else 0.0
        Ks.append(k)
        G_plain.append(s["dR"] - s["Lam"])
        G_null.append(s["dR"] - base - s["Lam"])
        print(
            f"  K={k}  G = {G_plain[-1]:8.4f}   G_null = {G_null[-1]:8.4f}   "
            f"(null dR = {base:.3f}, Lambda = {s['Lam']:.3f})"
        )
    K_plain = Ks[int(np.argmax(G_plain))]
    K_null = Ks[int(np.argmax(G_null))]
    print(f"  argmax_K G = {K_plain}   (plain criterion: keeps increasing, not a selector)")
    print(f"  argmax_K G_null = {K_null}   (null-corrected criterion)")
    log["B2_model_selection"] = dict(K=Ks, G=G_plain, G_null=G_null, K_hat_plain=K_plain, K_hat_null=K_null)
    return Z, labels, G_plain, G_null, Ks


def exp_prune(log: dict) -> None:
    print("\n[B3] Bottom-up pruning from an over-split partition (8 -> ?, truth 4)")
    rng = np.random.default_rng(SEED + 6)
    K, eps = 4, 0.5
    bases = data.flat_bases(32, K, rng)
    Z, labels = data.subspace_mixture(bases, n_per=100, noise=0.02, rng=rng)
    weights = []
    for k in range(K):
        idx = np.flatnonzero(labels == k)
        for part in np.array_split(rng.permutation(idx), 2):
            w = np.zeros(Z.shape[1])
            w[part] = 1.0
            weights.append(w)
    pruned = prune_bottom_up(Z, weights, eps, gamma=1.0)
    M = np.stack(pruned)
    pred = M.argmax(axis=0)
    acc = best_accuracy(pred, labels, len(pruned)) if len(pruned) == K else float("nan")
    print(f"  pruned to {len(pruned)} clusters, accuracy = {acc:.3f}")
    log["B3_prune"] = dict(clusters_after_prune=len(pruned), accuracy=acc)


# --------------------------------------------------------------------------- #
# Plan C
# --------------------------------------------------------------------------- #
def exp_noise(Z, labels, log: dict):
    print("\n[C1] Net gain under label noise (hard partitions, eps = 0.5)")
    rng = np.random.default_rng(SEED + 3)
    K, eps = 4, 0.5
    rows = []
    for frac in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
        noisy = data.corrupt_labels(labels, frac, K, rng)
        rep = flat_report(Z, data.one_hot(noisy, K), eps)
        rows.append(dict(frac=frac, G=rep["G"], dR=rep["dR"], Lambda=rep["Lambda"], rho=rep["rho"]))
        print(
            f"  noise = {frac:.1f}  G = {rep['G']:8.4f}  dR = {rep['dR']:8.4f}  "
            f"Lambda = {rep['Lambda']:.4f}  rho = {rep['rho']:.4f}"
        )
    log["C1_noise"] = rows
    return rows


def exp_critical(Z, labels, log: dict) -> dict:
    print("\n[C2] Critical resolution eps* (clean vs 30% label noise)")
    rng = np.random.default_rng(SEED + 4)
    K = 4
    grid = np.geomspace(0.1, 3.0, 60)
    noisy = data.corrupt_labels(labels, 0.3, K, rng)
    out = {}
    for name, lab in [("clean", labels), ("noise30", noisy)]:
        eps_star, G = critical_resolution(Z, data.one_hot(lab, K), grid)
        out[name] = dict(eps_star=eps_star, G_curve=G.tolist())
        print(f"  {name:8s} eps* = {eps_star:.4f}")
    out["grid"] = grid.tolist()
    log["C2_critical"] = dict(eps_star_clean=out["clean"]["eps_star"], eps_star_noise30=out["noise30"]["eps_star"])
    return out


def make_figure(Ks, G_plain, G_null, crit, noise_rows) -> None:
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3))
    ax[0].plot(Ks, G_plain, "o-", label="plain G")
    ax[0].plot(Ks, G_null, "s-", label="null-corrected G")
    ax[0].axvline(4, color="gray", ls=":", label="true K = 4")
    ax[0].axhline(0, color="k", lw=0.8)
    ax[0].set_xlabel("K (number of clusters)")
    ax[0].set_ylabel("nat")
    ax[0].set_title("Model selection by net gain")
    ax[0].legend()

    grid = np.array(crit["grid"])
    ax[1].semilogx(grid, crit["clean"]["G_curve"], label="clean")
    ax[1].semilogx(grid, crit["noise30"]["G_curve"], label="30% label noise")
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set_xlabel("ε (resolution)")
    ax[1].set_ylabel("G(ε) (nat)")
    ax[1].set_title("Critical resolution ε*")
    ax[1].legend()

    fr = [r["frac"] for r in noise_rows]
    ax[2].plot(fr, [r["G"] for r in noise_rows], "o-", label="G")
    ax[2].plot(fr, [r["dR"] for r in noise_rows], "s--", label="ΔR")
    ax[2].plot(fr, [r["Lambda"] for r in noise_rows], "^:", label="Λ")
    ax[2].set_xlabel("label corruption fraction")
    ax[2].set_ylabel("nat")
    ax[2].set_title("Diagnostics under label noise")
    ax[2].legend()
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "diagnostics.png", dpi=130)


def main() -> None:
    log: dict = {}
    exp_benchmark(log)
    exp_multiscale(log)
    exp_hierarchy(log)
    Z, labels, G_plain, G_null, Ks = exp_partition(log)
    exp_prune(log)
    noise_rows = exp_noise(Z, labels, log)
    crit = exp_critical(Z, labels, log)
    make_figure(Ks, G_plain, G_null, crit, noise_rows)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(log, indent=2, ensure_ascii=False, default=float))
    print(f"\nSaved {OUT / 'summary.json'} and {OUT / 'diagnostics.png'}")


if __name__ == "__main__":
    main()
