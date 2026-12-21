"""Tests for zentropy_experiments.py and run_experiment.py (tiny simulated runs and offline fixtures)."""

from __future__ import annotations

import inspect
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest
import torch

SKILL_DIR = Path(__file__).resolve().parents[2] / "skills" / "zentropy-mcr2"
SCRIPTS_DIR = SKILL_DIR / "scripts"
ZEXP_SCRIPT = SCRIPTS_DIR / "zentropy_experiments.py"
RUN_EXP_SCRIPT = SCRIPTS_DIR / "run_experiment.py"

import zentropy_experiments as zexp  # noqa: E402
import run_experiment as rexp  # noqa: E402
import label_noise as ln  # noqa: E402


def _run_cli(script: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    return subprocess.run(
        [sys.executable, str(script), *[str(a) for a in args]],
        capture_output=True,
        text=True,
        cwd=str(SCRIPTS_DIR),
        env=env,
        timeout=180,
        check=False,
    )


def test_help_for_both_cli_scripts_runs_fast_and_offline():
    for script in (ZEXP_SCRIPT, RUN_EXP_SCRIPT):
        res = _run_cli(script, "--help")
        assert res.returncode == 0, res.stderr
        assert "usage:" in res.stdout.lower()
        res.stdout.encode("cp1252")  # console output safe on legacy encodings
        assert "--download" in res.stdout if script == RUN_EXP_SCRIPT else True


def test_zentropy_experiments_all_three_experiments_tiny_subprocess(tmp_path):
    # 1) eps-sweep tiny grid
    eps_json = tmp_path / "sub" / "eps.json"
    res = _run_cli(
        ZEXP_SCRIPT, "--experiment", "eps-sweep",
        "--eps-list", "0.05,0.5,2,20", "--samples-per-fine", "20",
        "--out-json", eps_json,
    )
    assert res.returncode == 0, res.stderr
    data = json.loads(eps_json.read_text(encoding="utf-8"))
    assert data["experiment"] == "eps-sweep"
    assert "simulated" in data["data_source"]
    assert data["num_points"] == 80  # 4 subspaces * 20 samples
    assert data["max_abs_diff_pop_chol_vs_closed_form"] < 1e-10
    assert data["max_abs_diff_pop_G_vs_closed_form"] < 1e-10
    rows = data["rows"]
    assert len(rows) == 4
    deff = [r["d_eff_root_pop"] for r in rows]
    assert all(b < a for a, b in zip(deff, deff[1:]))
    assert rows[-1]["g_pop_chol"] < 0.0 and rows[0]["g_pop_chol"] > 0.0

    # 2) split-merge tiny run
    sm_json = tmp_path / "sm.json"
    res = _run_cli(
        ZEXP_SCRIPT, "--experiment", "split-merge",
        "--samples-per-fine", "25", "--mm-iters", "6",
        "--out-json", sm_json,
    )
    assert res.returncode == 0, res.stderr
    sm = json.loads(sm_json.read_text(encoding="utf-8"))
    assert sm["experiment"] == "split-merge" and "simulated" in sm["data_source"]
    assert sm["initial_leaves"] == 2
    assert sm["after_split_leaves"] == 2 + sm["accepted_splits"]
    assert sm["split_code_strictly_decreasing_on_accept"] is True
    assert sm["merge_code_monotone"] is True
    assert sm["final_leaves_at_merge_eps"] >= 1

    # 3) fixed-z tiny run (2 coarse x 2 fine = 4 fine labels, low ambient dim for speed)
    fz_json = tmp_path / "fz.json"
    res = _run_cli(
        ZEXP_SCRIPT, "--experiment", "fixed-z",
        "--noise-modes", "symmetric,within_superclass", "--noise-rate", "0.3",
        "--num-coarse", "2", "--fine-per-coarse", "2",
        "--coarse-rank", "3", "--fine-rank", "1", "--ambient-dim", "8",
        "--samples-per-fine", "15", "--mm-iters", "10", "--mm-sweeps", "2", "--mm-iters-per-node", "5",
        "--out-json", fz_json,
    )
    assert res.returncode == 0, res.stderr
    fz = json.loads(fz_json.read_text(encoding="utf-8"))
    assert fz["experiment"] == "fixed-z" and "simulated" in fz["data_source"]
    assert set(fz["results_by_noise_mode"].keys()) == {"symmetric", "within_superclass"}
    for entry in fz["results_by_noise_mode"].values():
        assert set(entry["arms"].keys()) == {
            "mcr2_hard_init", "flat_mcr2_rc_mm_ba", "flat_zentropy_mm_ba",
            "nested_leaf_only_mm_ba", "nested_zentropy_mm_ba",
        }
        assert entry["arms"]["flat_mcr2_rc_mm_ba"]["local_objective_monotone"] is True
        assert entry["arms"]["flat_zentropy_mm_ba"]["local_objective_monotone"] is True


def test_run_experiment_parser_and_clean_label_hygiene(monkeypatch, tmp_path):
    # Scenario parser accepts clean mode (rate 0 for supervised baseline) and rejects unknown/rate out of [0,1].
    sc = rexp.parse_scenarios("clean:0.0,within_superclass:0.5", default_rate=0.2)
    assert sc == [("clean", 0.0), ("within_superclass", 0.5)]
    with pytest.raises(ValueError):
        rexp.parse_scenarios("nonexistent_noise:0.3", default_rate=0.2)
    with pytest.raises(ValueError):
        rexp.parse_scenarios("symmetric:1.5", default_rate=0.2)
    with pytest.raises(ValueError):
        rexp.parse_scenarios("", default_rate=0.2)
    # label_noise.corrupt_labels itself has NO "clean" mode:
    assert "clean" not in ln.NOISE_MODES

    # train_one_arm signature only receives noisy labels yn, never y_train_clean:
    sig = inspect.signature(rexp.train_one_arm)
    param_names = list(sig.parameters.keys())
    assert "yn" in param_names and "y_train_clean" not in param_names and "yftr" not in param_names

    # Prove by running train_one_arm twice with identical (xtr, yn) and identical seed, varying y_train_coarse wildly:
    args = rexp.build_parser().parse_args([
        "--dataset", "synthetic", "--num-coarse", "2", "--fine-per-coarse", "2",
        "--samples-per-fine", "8", "--test-per-fine", "6", "--fd", "6", "--hidden", "8", "--steps", "4",
    ])
    xtr = torch.randn(32, 40)
    yn = torch.randint(0, 4, (32,))
    yctr_clean = torch.tensor(rexp_groups_of(yn, [[0, 1], [2, 3]]))
    m1 = rexp.train_one_arm("label_ce", xtr, yn, yctr_clean, [[0, 1], [2, 3]], 4, 2, args=args, seed=5)
    m2 = rexp.train_one_arm("label_ce", xtr, yn, torch.full_like(yctr_clean, 999), [[0, 1], [2, 3]], 4, 2, args=args, seed=5)
    for (n1, p1), (n2, p2) in zip(m1.named_parameters(), m2.named_parameters()):
        assert n1 == n2 and torch.equal(p1, p2), "train_one_arm depends on passed coarse labels"

    # Changing yn DOES change training (so yn is genuinely used):
    yn_alt = (yn + 1) % 4
    m3 = rexp.train_one_arm("label_ce", xtr, yn_alt, torch.full_like(yctr_clean, 999), [[0, 1], [2, 3]], 4, 2, args=args, seed=5)
    assert not torch.equal(m1.clf.weight, m3.clf.weight)

    # Full tiny run_from_args in-process: spy on evaluate_on_clean_test and train_one_arm calls.
    seen_train_calls = []
    seen_eval_calls = []

    orig_train = rexp.train_one_arm
    orig_eval = rexp.evaluate_on_clean_test

    def spy_train(arm, xtr_a, yn_a, y_train_coarse, groups, kf_total, b0, *, args, seed):
        seen_train_calls.append((arm, seed, xtr_a.shape[0], int(yn_a.numel())))
        # Verify train loop does not touch model.eval()/test: training runs fixed steps on model in train mode initially
        m = orig_train(arm, xtr_a, yn_a, y_train_coarse, groups, kf_total, b0, args=args, seed=seed)
        assert not m.training  # train_one_arm calls model.eval() only at the end, after fixed steps
        return m

    def spy_eval(model, arm, xte, y_te_fine, y_te_coarse, groups, kf_total, b0):
        # Clean test labels arrive ONLY at post-training evaluation, when model.training is False.
        assert model.training is False
        seen_eval_calls.append(arm)
        return orig_eval(model, arm, xte, y_te_fine, y_te_coarse, groups, kf_total, b0)

    monkeypatch.setattr(rexp, "train_one_arm", spy_train)
    monkeypatch.setattr(rexp, "evaluate_on_clean_test", spy_eval)

    run_args = rexp.build_parser().parse_args([
        "--dataset", "synthetic", "--num-coarse", "2", "--fine-per-coarse", "2",
        "--samples-per-fine", "8", "--test-per-fine", "6",
        "--fd", "6", "--hidden", "8", "--steps", "5", "--seeds", "2",
        "--scenarios", "clean:0.0,within_superclass:0.5", "--arms", "label_ce,hier_zentropy_ce",
        "--out-json", str(tmp_path / "re_tiny.json"),
    ])
    out = rexp.run_from_args(run_args)
    assert "simulated" in out["data_source"]
    assert len(seen_train_calls) == 2 * 2 * 2 == len(seen_eval_calls) == 8
    assert set(out["results_by_scenario"].keys()) == {"clean@0", "within_superclass@0.5"}
    clean_entry = out["results_by_scenario"]["clean@0"]
    assert clean_entry["realized_fine_flip_rate_on_train"] == 0.0
    for sk, entry in out["results_by_scenario"].items():
        for arm, m in entry["arms"].items():
            assert 0.0 <= m["kmeans_fine_acc"] <= 1.0
            assert (("classifier_direct_fine_acc" in m) == (arm == "label_ce"))
    saved = json.loads((tmp_path / "re_tiny.json").read_text(encoding="utf-8"))
    assert saved["steps"] == 5 and saved["seeds"] == 2


def rexp_groups_of(y: torch.Tensor, groups: list[list[int]]) -> list[int]:
    tab = [0] * int(y.max().item() + 1)
    for c, g in enumerate(groups):
        for fl in g:
            tab[fl] = c
    return [tab[int(v)] for v in y.tolist()]


def test_run_experiment_local_mnist_fixture_offline(tmp_path, monkeypatch):
    # Build a tiny synthetic pixel IDX dataset (NOT real MNIST!) in tmp_path/MNIST/raw and raw:
    torch.manual_seed(123)
    ntr, nte = 50, 30
    # Make 10 well-separated tiny pixel clusters so even a 2-step run is fast and finite:
    imgs_tr = torch.randint(0, 30, (ntr, 1, 28, 28), dtype=torch.uint8)
    y_tr = (torch.arange(ntr) % 10).to(torch.long)
    imgs_te = torch.randint(0, 30, (nte, 1, 28, 28), dtype=torch.uint8)
    y_te = (torch.arange(nte) % 10).to(torch.long)

    def write_idx(d: Path, name_img: str, name_lab: str, imgs: torch.Tensor, ys: torch.Tensor):
        d.mkdir(parents=True, exist_ok=True)
        # Pure torch buffer to bytes without numpy: use .tolist() + bytes()
        payload_i = bytes(v for v in imgs.reshape(-1).tolist())
        (d / name_img).write_bytes(struct.pack(">IIII", 2051, imgs.shape[0], 28, 28) + payload_i)
        (d / name_lab).write_bytes(struct.pack(">II", 2049, ys.numel()) + bytes(ys.tolist()))

    write_idx(tmp_path / "MNIST" / "raw", "train-images-idx3-ubyte", "train-labels-idx1-ubyte", imgs_tr, y_tr)
    write_idx(tmp_path / "raw", "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte", imgs_te, y_te)

    # Autouse network-blocking fixture in tests/zentropy-mcr2/conftest.py raises if urlretrieve/urlopen called.
    args = rexp.build_parser().parse_args([
        "--dataset", "mnist", "--data-root", str(tmp_path),  # --download NOT passed -> default False!
        "--train-samples", "40", "--test-samples", "24",
        "--fd", "6", "--hidden", "8", "--steps", "2", "--seeds", "1",
        "--scenarios", "symmetric:0.2", "--arms", "label_ce,mcr2_hard",
    ])
    assert args.download is False
    out = rexp.run_from_args(args)
    assert "local dataset mnist loaded offline" in out["data_source"]
    assert "simulated" not in out["data_source"]
    assert out["kf_total"] == 10 and out["b0"] == 2 and out["num_train_samples"] == 40 and out["num_test_samples"] == 24
    assert set(out["results_by_scenario"]["symmetric@0.2"]["arms"].keys()) == {"label_ce", "mcr2_hard"}
