"""Tests for Step-1 real-data frozen feature extraction and fixed-Z experiment scripts (offline, CPU)."""

from __future__ import annotations

import ast
import inspect
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

SKILL_DIR = Path(__file__).resolve().parents[2] / "skills" / "zentropy-mcr2"
SCRIPTS_DIR = SKILL_DIR / "scripts"
REAL_SCRIPTS_DIR = Path("/home/user/exp_records/real_step1/scripts")
if not (REAL_SCRIPTS_DIR / "real_experiments.py").is_file():
    REAL_SCRIPTS_DIR = SCRIPTS_DIR
if not (REAL_SCRIPTS_DIR / "real_experiments.py").is_file():
    pytest.skip("External Step-1 real-data scripts (exp_records/real_step1/scripts) not present", allow_module_level=True)

sys.dont_write_bytecode = True
for _d in (str(SCRIPTS_DIR), str(REAL_SCRIPTS_DIR)):
    if _d not in sys.path:
        sys.path.insert(0, _d)

import diagnostics as dg  # noqa: E402
import hierarchy as hmod  # noqa: E402
import extract_real_features as erf  # noqa: E402
import real_experiments as rex  # noqa: E402

ALLOWED_TOP_IMPORTS = {"__future__", "argparse", "hashlib", "json", "sys", "time", "pathlib"}


def test_both_scripts_top_level_imports_are_stdlib_only_and_help_is_offline_fast():
    for script_name in ("extract_real_features.py", "real_experiments.py"):
        path = REAL_SCRIPTS_DIR / script_name
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] in ALLOWED_TOP_IMPORTS, (script_name, alias.name)
            elif isinstance(node, ast.ImportFrom):
                assert (node.module or "").split(".")[0] in ALLOWED_TOP_IMPORTS, (script_name, node.module)
        # Run --help in a clean environment without cwd on PYTHONPATH; must succeed offline.
        clean_env = {"PATH": os.environ.get("PATH", ""), "PYTHONDONTWRITEBYTECODE": "1"}
        res = subprocess.run(
            [sys.executable, str(path), "--help"],
            cwd=str(path.parent),
            env=clean_env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert res.returncode == 0, res.stderr
        assert "usage:" in res.stdout.lower()
        res.stdout.encode("cp1252")


def test_fast_cluster_metrics_matches_skill_diagnostics():
    g = torch.Generator().manual_seed(123)
    yt = torch.randint(0, 8, (300,), generator=g).tolist()
    yp = torch.randint(0, 13, (300,), generator=g).tolist()
    got = rex.fast_cluster_metrics(yt, yp, k_true=8, k_pred=13)
    assert got["acc"] == pytest.approx(dg.clustering_accuracy(yt, yp, k_true=8, k_pred=13), abs=1e-12)
    assert got["nmi"] == pytest.approx(dg.normalized_mutual_information(yt, yp), abs=1e-12)
    assert got["ari"] == pytest.approx(dg.adjusted_rand_index(yt, yp), abs=1e-12)
    assert got["purity"] == pytest.approx(dg.purity(yt, yp), abs=1e-12)
    # Identical labels -> perfect acc and nmi.
    same = rex.fast_cluster_metrics(yt, yt, k_true=8, k_pred=8)
    assert same["acc"] == pytest.approx(1.0) and same["nmi"] == pytest.approx(1.0)


def test_weighted_local_nmi_and_m2_offline_and_label_semantics():
    y_true = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3])
    weights = torch.ones(8, dtype=torch.float32)
    assert rex.weighted_local_nmi(weights, y_true, y_true) == pytest.approx(1.0, abs=1e-12)
    # Uniformly random predictions over 4 classes -> low MI relative to perfect.
    y_pred_uniform = torch.tensor([0, 2, 1, 3, 3, 0, 2, 1])
    v = rex.weighted_local_nmi(weights, y_true, y_pred_uniform)
    assert 0.0 <= v < 1.0

    root = hmod.build_label_tree([[0, 1], [2, 3]])
    cond = hmod.cond_from_labels(root, y_true, smoothing=0.02)
    cond_before = {k: v.clone() for k, v in cond.items()}
    m2_good = rex.m2_diagnostics(root, cond, y_true)
    assert 0.0 <= m2_good["m2_soft"] <= 1.0
    assert m2_good["num_internal_branches_V"] == 2
    assert m2_good["m2_soft"] > 0.5
    assert m2_good["definition"] == rex.M2_DEFINITION_TEXT
    # Must not mutate cond.
    for k, v in cond.items():
        assert torch.equal(v, cond_before[k])
    # Works when leaf .label is None (post-split/prune trees) and y_coarse_clean is None.
    root.children[0].children[0].label = None
    m2_none_label = rex.m2_diagnostics(root, cond, y_true, None)
    assert np.isfinite(m2_none_label["m2_soft"])


def test_label_free_init_and_project_have_no_label_arguments_or_calls(monkeypatch):
    # Forbid cond_from_labels and corrupt_labels from being invoked inside label-free helpers.
    monkeypatch.setattr(hmod, "cond_from_labels", lambda *a, **k: (_ for _ in ()).throw(AssertionError("cond_from_labels called")))

    params = set(inspect.signature(rex.project_leaf_memberships).parameters)
    assert params == {"z_src_rows", "pi_leaf_src", "z_dst_rows", "reg_rel"}

    z = torch.randn(16, 80, generator=torch.Generator().manual_seed(5))
    q1 = rex.weighted_kmeans_q(z, torch.ones(80), 4, smoothing=0.05, seed=3)
    q2 = rex.weighted_kmeans_q(z, torch.ones(80), 4, smoothing=0.05, seed=3)
    assert torch.equal(q1, q2)
    assert q1.shape == (80, 4)
    assert torch.allclose(q1.sum(dim=-1), torch.ones(80), atol=1e-5)

    groups = [[0, 1], [2, 3]]
    root = hmod.build_label_tree(groups)
    c0 = rex.make_label_free_hier_init(root, z, smoothing=0.05, seed=9)
    assert set(c0.keys()) == set(hmod.internal_nodes(root))
    for k, mat in c0.items():
        assert torch.allclose(mat.sum(dim=-1), torch.ones(80), atol=1e-5)

    z_dst = torch.randn(16, 30, generator=torch.Generator().manual_seed(6))
    pi_dst = rex.project_leaf_memberships(z.T, q1, z_dst.T)
    assert pi_dst.shape == (30, 4)
    assert (pi_dst >= 0).all()
    assert torch.allclose(pi_dst.sum(dim=-1), torch.ones(30), atol=1e-4)

    # kNN membership propagation: correct shapes, rejects transposed (d, m) inputs.
    src_rows = z.T.contiguous()  # (80, 16)
    dst_rows = z_dst.T.contiguous()  # (30, 16)
    pk = rex.knn_propagate_memberships(src_rows, q1, dst_rows, k=5)
    assert pk.shape == (30, 4)
    assert torch.allclose(pk.sum(dim=-1), torch.ones(30), atol=1e-5)
    with pytest.raises(ValueError):
        rex.knn_propagate_memberships(z, q1, z_dst, k=5)  # z is (16, 80) -> pi_src rows mismatch


def test_prune_and_split_run_label_free_on_tiny_tree(monkeypatch):
    monkeypatch.setattr(hmod, "cond_from_labels", lambda *a, **k: (_ for _ in ()).throw(AssertionError("cond_from_labels called")))
    from partition_opt import bottom_up_merge, top_down_split
    from hierarchy import make_flat_tree

    z = torch.randn(12, 80, generator=torch.Generator().manual_seed(17))
    groups = [[0, 1, 2, 3], [4, 5, 6, 7]]
    root = hmod.build_label_tree(groups)
    cond = rex.make_label_free_hier_init(root, z, smoothing=0.05, seed=2)
    moves = bottom_up_merge(z, root, cond, eps=0.5, label_cost="soft", max_merges=2, intermediate_rate_weight=0.0, info_cost_weight=1.0)
    assert isinstance(moves, list)
    y_clean = torch.arange(80) % 8
    y_coarse_clean = (torch.arange(80) % 8) // 4
    _ = rex.score_memberships_offline(root, cond, y_clean, y_coarse_clean, None, 8, 2, is_hierarchy=True, has_semantic_leaf_labels=False)

    # Split from flat leaves (children get label=None) and score without relying on .label.
    root_f = make_flat_tree(4, labels=[0, 1, 2, 3])
    cond_f = {root_f: rex.weighted_kmeans_q(z, torch.ones(80), 4, smoothing=0.05, seed=1)}
    _ = top_down_split(z, root_f, cond_f, eps=0.5, max_depth=2, num_children=2, label_cost="none", mm_iters=2, max_splits=1, intermediate_rate_weight=0.0, info_cost_weight=1.0)
    _, pil = rex.propagated_leaf_matrix(root_f, cond_f)
    assert pil.shape[0] == 80 and pil.shape[1] == len(hmod.leaf_nodes(root_f))


def test_extract_avgpool_matches_hook_and_freezes(tmp_path):
    import torch.nn.functional as F
    import torchvision

    m = torchvision.models.resnet18(weights=None)
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    captured = []

    def hook(mod, inp, out):
        captured.append(out.detach())

    h = m.avgpool.register_forward_hook(hook)
    imgs = torch.rand(6, 3, 32, 32, generator=torch.Generator().manual_seed(8))
    mean_t = torch.tensor(erf.IMAGENET_MEAN).view(1, 3, 1, 1)
    std_t = torch.tensor(erf.IMAGENET_STD).view(1, 3, 1, 1)
    imgs_n = (imgs - mean_t) / std_t
    with torch.no_grad():
        _ = m(imgs_n)
    h.remove()
    ref = F.normalize(torch.flatten(captured[0], 1), p=2, dim=1)

    w_before = m.conv1.weight.detach().clone()
    got = erf.extract_backbone_avgpool(m, imgs, size=32, batch_size=2)
    assert got.shape == (6, 512)
    assert torch.allclose(got, ref, atol=1e-5), float((got - ref).abs().max())
    assert torch.equal(w_before, m.conv1.weight.detach())
    assert all(not p.requires_grad for p in m.parameters())

    # build_frozen_resnet18 sha check
    wpath = tmp_path / "resnet.pth"
    torch.save(m.state_dict(), str(wpath))
    with pytest.raises(ValueError):
        erf.build_frozen_resnet18(wpath, expected_sha256="0" * 64)
    m2, sha = erf.build_frozen_resnet18(wpath, expected_sha256="any")
    assert sha == erf.file_digest(wpath, "sha256")
    assert sum(p.numel() for p in m2.parameters() if p.requires_grad) == 0
    assert not m2.training


def test_run_extraction_end_to_end_tiny_synthetic_loader(tmp_path, monkeypatch):
    # Replace loader with tiny synthetic tensors (still goes through real frozen ResNet-18 backbone extraction).
    # No CIFAR files exist in tmp_path so source MD5 loop skips them cleanly; network is blocked by conftest.
    import torchvision
    import train_model as tm

    gen = torch.Generator().manual_seed(44)
    train_imgs = torch.rand(40, 3, 32, 32, generator=gen)
    test_imgs = torch.rand(15, 3, 32, 32, generator=gen)
    ytr = torch.arange(40) % 10
    yte = torch.arange(15) % 10

    def fake_load_cifar10(root, train=True, *, download=False, normalize=False, dtype=torch.float32):
        assert download is False  # offline default respected
        if train:
            return train_imgs.clone(), ytr.clone(), tm.coarse_labels_from_fine(ytr, "cifar10")
        return test_imgs.clone(), yte.clone(), tm.coarse_labels_from_fine(yte, "cifar10")

    monkeypatch.setattr(tm, "load_cifar10", fake_load_cifar10)
    model = torchvision.models.resnet18(weights=None)
    wpath = tmp_path / "r18_local.pth"
    torch.save(model.state_dict(), str(wpath))
    w_sha_before = erf.file_digest(wpath, "sha256")
    del model

    cache_dir = tmp_path / "cache"
    parser = erf.build_parser()
    args = parser.parse_args([
        "--data-root", str(tmp_path / "data"),
        "--cache-dir", str(cache_dir),
        "--weights", str(wpath),
        "--expected-weights-sha256", "any",
        "--input-size", "32",
        "--batch-size", "16",
        "--pca-dim", "4",
        "--datasets", "cifar10",
    ])
    manifest = erf.run_extraction(args)
    assert manifest["num_parameters_trainable"] == 0
    assert manifest["model_eval_mode"] is True
    assert manifest["requires_grad_any_param"] is False
    assert manifest["stage"] == "step1_frozen_features_only_no_backbone_training"
    assert manifest["label_free_pca"]["fit_scope"].startswith("fit ONLY on unlabeled train")
    assert manifest["datasets"]["cifar10"]["train_count"] == 40
    assert manifest["datasets"]["cifar10"]["test_count"] == 15

    saved = json.loads((cache_dir / "manifest.json").read_text(encoding="utf-8"))
    for name, info in saved["files"].items():
        assert erf.file_digest(cache_dir / name, "sha256") == info["sha256"]
    assert (cache_dir / "cifar10_train_pca4_l2.npy").is_file()
    assert (cache_dir / "cifar10_test_pca4_l2.npy").is_file()
    # Frozen cached loader returns (d, m) with sha verification.
    z, yf, yc, meta, _ = rex.load_cached_split(cache_dir, "cifar10", "train", pca_dim=4, z_source="pca_l2")
    assert tuple(z.shape) == (4, 40)
    assert meta["z_shape_d_m"] == [4, 40]
    # Backbone weight file not modified.
    assert erf.file_digest(wpath, "sha256") == w_sha_before
