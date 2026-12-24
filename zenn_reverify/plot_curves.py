#!/usr/bin/env python3
"""Plot training-dynamics curves for zenn_reverify.py runs from saved logs (no GPU or torch needed).

Usage on A100 (can be run while training is still in progress; plots completed epochs so far):
    python3 plot_curves.py /path/to/real_out_root

Inputs read from each run directory (<out_root>/*arm*_lcr*_lcs*_s*/):
  - params.json       (for tag: arm, lcr, seed, synthetic flag, gam2)
  - history.csv       (epoch, train_loss_total, train_code_loss_Rc_minus_gam2R, train_R_root, train_Rc)
  - qt_history.jsonl  (Ours_zennT only: epoch, qT_mean list of length K+1)
  - result.json       (optional: used only for final temperature list when run is already complete)

Honesty rules built in:
  - CE_base has NO coding term (columns are blank in history.csv). Rows 1-3 plot ONLY Ours_base and
    Ours_zennT (identical coding formula); CE_base's missing coding rate is NEVER drawn as 0.
  - Row 4 shows mean qT weight over temperature slots (slot 0 is fixed T=1.0; slots 1..K are learnable).
  - Synthetic smoke runs are EXCLUDED by default (pass --include-synthetic to plot them, and then the
    output is named synthetic_training_dynamics.png with a prominent SYNTHETIC warning title).

Dependency: numpy + matplotlib only (both are already in $HOME/mcr2_a100_work/venv).
"""

import argparse
import csv
import json
import pathlib

import numpy as np

ARM_COLORS = {
    "Ours_base": "#5b8ff9",
    "Ours_zennT": "#2e8b57",
}


def to_float_or_none(v):
    if v is None or str(v).strip() == "" or str(v).strip().lower() in ("nan", "none"):
        return None
    try:
        x = float(v)
    except ValueError:
        return None
    return x if np.isfinite(x) else None


def load_runs(base: pathlib.Path, include_synthetic: bool):
    runs = []
    search_dirs = [base]
    if include_synthetic and (base / "synthetic_smoke").is_dir():
        search_dirs.append(base / "synthetic_smoke")

    for root_dir in search_dirs:
        if not root_dir.is_dir():
            continue
        for sub in sorted(root_dir.iterdir()):
            if not sub.is_dir():
                continue
            if sub.name == "synthetic_smoke" and not include_synthetic:
                continue
            pj = sub / "params.json"
            hf = sub / "history.csv"
            if not pj.exists() or not hf.exists():
                continue
            try:
                tag = json.loads(pj.read_text(encoding="utf-8"))["tag"]
            except Exception:
                continue
            is_syn = bool(tag.get("synthetic", False)) or (sub.parent.name == "synthetic_smoke")
            if is_syn and not include_synthetic:
                continue

            series = {"code_loss": {}, "r_root": {}, "rc": {}}
            with hf.open(newline="") as fh:
                for row in csv.DictReader(fh):
                    ep = int(row["epoch"])
                    vals = {
                        "code_loss": to_float_or_none(row.get("train_code_loss_Rc_minus_gam2R")),
                        "r_root": to_float_or_none(row.get("train_R_root")),
                        "rc": to_float_or_none(row.get("train_Rc")),
                    }
                    for k, v in vals.items():
                        if v is not None:
                            series[k][ep] = v

            qt_series = {}
            qt_file = sub / "qt_history.jsonl"
            if qt_file.exists():
                for line in qt_file.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        d = json.loads(line)
                        ep = int(d["epoch"])
                        arr = [float(x) for x in d["qT_mean"]]
                        qt_series[ep] = arr  # keep LAST logged entry for that epoch if duplicated
                    except Exception:
                        continue

            final_ts = None
            rj = sub / "result.json"
            if rj.exists():
                try:
                    final_ts = json.loads(rj.read_text(encoding="utf-8")).get("zenn_tset_for_Ours_zennT", {}).get("final_temperatures_with_fixed_1_included")
                except Exception:
                    final_ts = None

            runs.append({
                "dir": sub, "arm": tag["arm"], "lcr": float(tag["lcr"]), "seed": int(tag["seed"]),
                "gam2": float(tag.get("gam2", 1.0)), "synthetic": is_syn,
                "series": series, "qt": qt_series, "final_ts": final_ts,
            })
    return runs


def agg_over_seeds(epoch_dicts):
    """epoch_dicts: list of {epoch: value}. Return (epochs_arr, mean_arr, std_arr_or_None_list)."""
    all_eps = sorted({ep for d in epoch_dicts for ep in d})
    if not all_eps:
        return [], [], []
    ms, sds = [], []
    for ep in all_eps:
        vs = [d[ep] for d in epoch_dicts if ep in d]
        ms.append(float(np.mean(vs)))
        sds.append(float(np.std(vs, ddof=1)) if len(vs) >= 2 else None)
    return all_eps, ms, sds


def plot_metric(ax, runs_sub, arm, key):
    arm_runs = [r for r in runs_sub if r["arm"] == arm]
    ep, m, sd = agg_over_seeds([r["series"][key] for r in arm_runs])
    if not ep:
        return False
    c = ARM_COLORS[arm]
    label_en = "Ours_base (coding rate + CE)" if arm == "Ours_base" else "Ours_zennT (coding rate + ZENN temp CE)"
    ax.plot(ep, m, color=c, lw=2.0, label=f"{label_en} (n={len(arm_runs)} seeds)", zorder=3)
    valid = [(e, mm, ss) for e, mm, ss in zip(ep, m, sd) if ss is not None]
    if valid:
        ve, vm, vs = zip(*valid)
        # Only draw shading for contiguous ranges with >=2 seeds (simple fill between full span of valid pts is fine when uniform)
        ax.fill_between(ve, [a - b for a, b in zip(vm, vs)], [a + b for a, b in zip(vm, vs)], color=c, alpha=0.14, zorder=1)
    return True


def plot_qt(ax, runs_sub):
    zt_runs = [r for r in runs_sub if r["arm"] == "Ours_zennT" and r["qt"]]
    if not zt_runs:
        ax.text(0.5, 0.5, "qT history not available yet", ha="center", va="center", transform=ax.transAxes, color="#666666")
        return
    m_slots = max(len(arr) for r in zt_runs for arr in r["qt"].values())
    palette = ["#d62728", "#1f77b4", "#ff7f0e", "#9467bd", "#8c564b", "#17becf"]
    for s in range(m_slots):
        ep_dicts = []
        for r in zt_runs:
            d = {ep: arr[s] for ep, arr in r["qt"].items() if len(arr) > s}
            if d:
                ep_dicts.append(d)
        eps, ms, _ = agg_over_seeds(ep_dicts)
        if not eps:
            continue
        lbl = "slot 0: fixed T=1" if s == 0 else f"slot {s}: learnable T"
        ax.plot(eps, ms, lw=1.8, color=palette[s % len(palette)], label=lbl)

    # Show mean of final learned temperatures across completed seeds (if result.json exists)
    t_lists = [r["final_ts"] for r in zt_runs if r["final_ts"]]
    if t_lists:
        ml = min(len(t) for t in t_lists)
        t_mean = np.mean([[t[i] for t in t_lists] for i in range(ml)], axis=1)
        t_str = ", ".join(f"{v:.2f}" for v in t_mean)
        ax.text(0.02, 0.04, f"Final mean Ts (incl. T=1): [{t_str}]", transform=ax.transAxes, fontsize=8.3,
                bbox=dict(boxstyle="round,pad=0.3", fc="#f7f7f7", ec="#cccccc"), zorder=5)
    ax.legend(fontsize=7.6, loc="upper right", ncol=2, frameon=True)


def make_figure(runs, lcrs, out_path, is_syn):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, len(lcrs), figsize=(6.8 * len(lcrs), 16.5), dpi=150, squeeze=False)
    gam2_vals = sorted({r["gam2"] for r in runs})
    gam2_txt = str(gam2_vals[0]) if len(gam2_vals) == 1 else "see runs"

    for j, lcr in enumerate(lcrs):
        sub = [r for r in runs if r["lcr"] == lcr]
        s_lbl = f"lcr = {lcr:g}"

        # Row 0: coding loss (Rc - gam2*R_root) -- only groups that compute it
        ax = axes[0][j]
        a0 = plot_metric(ax, sub, "Ours_base", "code_loss")
        a1 = plot_metric(ax, sub, "Ours_zennT", "code_loss")
        ax.set_title(f"{s_lbl}: Coding objective (Rc - {gam2_txt}*R_root)\nlower = larger coding-rate reduction", fontsize=10.5)
        ax.set_ylabel("Rc - gam2 * R_root")
        ax.set_xlabel("epoch")
        if a0 or a1:
            ax.legend(fontsize=8, loc="best")
        else:
            ax.text(0.5, 0.5, "no coding runs yet", ha="center", va="center", transform=ax.transAxes)

        # Row 1: R_root
        ax = axes[1][j]
        a0 = plot_metric(ax, sub, "Ours_base", "r_root")
        a1 = plot_metric(ax, sub, "Ours_zennT", "r_root")
        ax.set_title(f"{s_lbl}: Root coding rate R_root (global feature spread)", fontsize=10.5)
        ax.set_ylabel("R_root")
        ax.set_xlabel("epoch")
        if a0 or a1:
            ax.legend(fontsize=8, loc="best")

        # Row 2: Rc
        ax = axes[2][j]
        a0 = plot_metric(ax, sub, "Ours_base", "rc")
        a1 = plot_metric(ax, sub, "Ours_zennT", "rc")
        ax.set_title(f"{s_lbl}: Mean leaf coding rate Rc (lower = tighter leaves)", fontsize=10.5)
        ax.set_ylabel("Rc")
        ax.set_xlabel("epoch")
        if a0 or a1:
            ax.legend(fontsize=8, loc="best")

        # Row 3: qT
        ax = axes[3][j]
        plot_qt(ax, sub)
        ax.set_title(f"{s_lbl}: Ours_zennT mean temperature weights qT (sum=1)", fontsize=10.5)
        ax.set_ylabel("mean qT weight")
        ax.set_xlabel("epoch")
        ax.set_ylim(-0.03, 1.03)

        for row in range(4):
            axes[row][j].grid(True, alpha=0.25, ls="--", zorder=0)

    title = "Our soft-routing + coding-rate model: training dynamics (Ours_base vs Ours_zennT)"
    if is_syn:
        title = "SYNTHETIC SMOKE ONLY -- NOT REAL CIFAR RESULTS!"
    fig.suptitle(title, fontsize=14, fontweight="bold", y=0.995)
    fig.text(0.5, 0.009,
             "Lines = mean over available seeds per epoch; shaded band = +/- 1 sample std (ddof=1, drawn where >=2 seeds).\n"
             "Rows 1-3 use the identical coding formula for Ours_base vs Ours_zennT. CE_base is pure CE and has NO coding term (N/A, never plotted as 0).",
             ha="center", fontsize=8.8, color="#333333")
    fig.tight_layout(rect=[0, 0.035, 1, 0.975])
    fig.savefig(out_path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Plot training dynamics for zenn_reverify runs (numpy + matplotlib only).")
    ap.add_argument("out_root", help="The --out-root directory used by grid/train.")
    ap.add_argument("--include-synthetic", action="store_true", help="Allow plotting --synthetic smoke runs (saved under a different filename).")
    args = ap.parse_args()

    base = pathlib.Path(args.out_root).expanduser()
    runs = load_runs(base, bool(args.include_synthetic))
    if not runs:
        raise SystemExit(f"No runs with history.csv found under {base} (pass --include-synthetic only for smoke runs).")

    lcrs = sorted({r["lcr"] for r in runs})
    is_syn = any(r["synthetic"] for r in runs)
    out_name = "synthetic_training_dynamics.png" if is_syn else "training_dynamics.png"
    out_path = base / out_name
    make_figure(runs, lcrs, out_path, is_syn)
    print(f"Saved {out_path} (lcr values: {lcrs}, runs found: {len(runs)})")


if __name__ == "__main__":
    main()
