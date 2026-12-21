"""Tests for train_model.py (offline loaders, local fixture round-trips, encoders, router, loss)."""

from __future__ import annotations

import gzip
import io
import pickle
import random
import struct
import tarfile
from pathlib import Path
from unittest import mock

import pytest
import torch
from torch.nn import functional as F

import train_model as tm
from hierarchy import build_label_tree, evaluate_tree, internal_nodes, leaf_nodes
from train_model import (
    CIFAR10_FINE_TO_COARSE,
    CIFAR100_FINE_TO_COARSE,
    ConvEncoder,
    HierarchicalRouter,
    MLPEncoder,
    coarse_groups_for,
    coarse_labels_from_fine,
    fine_to_coarse_table,
    hierarchical_loss_from_logits,
    load_dataset,
)


def test_coarse_mappings_and_groups():
    assert CIFAR10_FINE_TO_COARSE == (1, 1, 0, 0, 0, 0, 0, 0, 1, 1)
    assert fine_to_coarse_table("mnist") == (0, 0, 0, 0, 0, 1, 1, 1, 1, 1)
    assert coarse_labels_from_fine(torch.tensor([0, 1, 2, 7, 8, 9]), "cifar10").tolist() == [1, 1, 0, 0, 1, 1]
    assert coarse_groups_for("cifar10") == [[2, 3, 4, 5, 6, 7], [0, 1, 8, 9]]  # group 0 = animals 2..7, group 1 = vehicles
    assert coarse_groups_for("mnist") == [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]
    g100 = coarse_groups_for("cifar-100")
    assert len(g100) == 20 and all(len(g) == 5 for g in g100)
    # build_label_tree on coarse_groups_for puts root.children[c].label == c matching y_coarse:
    root10 = build_label_tree(coarse_groups_for("cifar10"))
    assert [ch.label for ch in root10.children] == [0, 1]
    assert [l.label for l in leaf_nodes(root10)] == [2, 3, 4, 5, 6, 7, 0, 1, 8, 9]

    with pytest.raises(ValueError):
        coarse_labels_from_fine(torch.tensor([10]), "cifar10")
    with pytest.raises(ValueError):
        coarse_groups_for("not-a-dataset")
    with pytest.raises(ValueError):
        load_dataset("unknown", "/nonexistent", download=False)


def test_offline_default_never_touches_network_and_raises_filenotfound(tmp_path):
    # Even when download=True is NOT set, monkeypatch urlretrieve/urlopen to raise a distinct sentinel if called.
    with mock.patch("urllib.request.urlretrieve", side_effect=AssertionError("network urlretrieve called")) as m_ret, \
         mock.patch("urllib.request.urlopen", side_effect=AssertionError("network urlopen called")) as m_open:
        for name in ("cifar10", "cifar100", "mnist"):
            for train in (True, False):
                with pytest.raises(FileNotFoundError):
                    load_dataset(name, tmp_path, train=train, download=False)
        # Partial local files still count as missing -> FileNotFoundError without urlretrieve:
        bdir = tmp_path / "cifar-10-batches-py"
        bdir.mkdir()
        (bdir / "data_batch_1").write_bytes(b"incomplete")
        with pytest.raises(FileNotFoundError):
            load_dataset("cifar10", tmp_path, train=True, download=False)
        assert m_ret.call_count == 0 and m_open.call_count == 0


def _make_cifar_row(ch_values: tuple[int, int, int], size: int = 32) -> list[int]:
    # Row-major (channel * 32 + row) * 32 + col = plane R, then G, then B
    return [ch_values[0]] * (size * size) + [ch_values[1]] * (size * size) + [ch_values[2]] * (size * size)


def test_cifar10_and_cifar100_local_fixture_roundtrip(tmp_path):
    rng = random.Random(123)
    # CIFAR-10 train has 5 batches data_batch_1..5, test_batch:
    d10 = tmp_path / "cifar10_root" / "cifar-10-batches-py"
    d10.mkdir(parents=True)
    batch_size = 6
    for idx in range(1, 6):
        rows = [_make_cifar_row((10 * idx, 20, 30)) for _ in range(batch_size)]
        labels = [(idx * 7 + i) % 10 for i in range(batch_size)]
        with open(d10 / f"data_batch_{idx}", "wb") as f:
            pickle.dump({"data": rows, "labels": labels}, f)
    t_rows = [_make_cifar_row((200, 50, 25)) for _ in range(9)]
    t_labels = [0, 1, 2, 5, 8, 9, 3, 4, 6]
    with open(d10 / "test_batch", "wb") as f:
        pickle.dump({"data": t_rows, "labels": t_labels}, f)

    imgs, yf, yc = tm.load_dataset("cifar10", tmp_path / "cifar10_root", train=True, download=False)
    assert imgs.shape == (5 * batch_size, 3, 32, 32) and imgs.dtype == torch.float32
    assert yf.shape == (30,) and yc.shape == (30,)
    assert float(imgs[0, 0, 0, 0]) == pytest.approx(10.0 / 255.0)  # R plane
    assert float(imgs[0, 1, 5, 5]) == pytest.approx(20.0 / 255.0)  # G plane
    assert float(imgs[0, 2, 31, 31]) == pytest.approx(30.0 / 255.0)  # B plane
    assert yc.tolist() == [CIFAR10_FINE_TO_COARSE[v] for v in yf.tolist()]
    assert coarse_labels_from_fine(yf, "cifar10").tolist() == yc.tolist()

    # Test split, normalize=True, and pointing root directly at cifar-10-batches-py:
    imgt, yft, yct = tm.load_dataset("cifar-10", d10, train=False, download=False, normalize=True)
    assert imgt.shape == (9, 3, 32, 32) and yft.tolist() == t_labels and yct.shape == (9,)
    # Normalized channel means differ from plain [0,1]: values should be standardized
    assert float(imgt.min()) < -1.0

    # CIFAR-100 with official coarse_labels present, and fallback with only "labels":
    d100 = tmp_path / "cifar100_root" / "cifar-100-python"
    d100.mkdir(parents=True)
    f_rows = [_make_cifar_row((11, 22, 33)) for _ in range(8)]
    f_fine = [0, 1, 5, 10, 25, 50, 75, 99]
    f_coarse = [CIFAR100_FINE_TO_COARSE[v] for v in f_fine]
    with open(d100 / "train", "wb") as f:
        pickle.dump({"data": f_rows, "fine_labels": f_fine, "coarse_labels": f_coarse}, f)
    with open(d100 / "test", "wb") as f:
        # "labels" key only, no coarse_labels -> computed via CIFAR100_FINE_TO_COARSE
        pickle.dump({"data": f_rows[:3], "labels": [3, 4, 99]}, f)
    im100, yf100, yc100 = tm.load_dataset("cifar100", tmp_path / "cifar100_root", train=True, download=False)
    assert im100.shape == (8, 3, 32, 32) and yf100.tolist() == f_fine and yc100.tolist() == f_coarse
    imt100, yft100, yct100 = tm.load_dataset("cifar100", tmp_path / "cifar100_root", train=False, download=False)
    assert imt100.shape == (3, 3, 32, 32) and yft100.tolist() == [3, 4, 99]
    assert yct100.tolist() == [CIFAR100_FINE_TO_COARSE[v] for v in [3, 4, 99]]


def _idx_images_bytes(n: int, seed: int = 0) -> tuple[bytes, torch.Tensor]:
    rng = random.Random(seed)
    payload = bytes(rng.randrange(256) for _ in range(n * 28 * 28))
    hdr = struct.pack(">IIII", 2051, n, 28, 28)
    raw = hdr + payload
    t = torch.frombuffer(bytearray(payload), dtype=torch.uint8).clone().reshape(n, 1, 28, 28)
    return raw, t


def _idx_labels_bytes(labels: list[int]) -> tuple[bytes, torch.Tensor]:
    raw = struct.pack(">II", 2049, len(labels)) + bytes(labels)
    return raw, torch.tensor(labels, dtype=torch.long)


def test_mnist_plain_gz_and_validation(tmp_path):
    tr_raw, tr_u8 = _idx_images_bytes(12, seed=1)
    lbls = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 4, 5]
    tl_raw, tl_long = _idx_labels_bytes(lbls)

    # torchvision-style <root>/MNIST/raw/*.gz:
    mgz = tmp_path / "mnist_gz" / "MNIST" / "raw"
    mgz.mkdir(parents=True)
    with gzip.open(mgz / "train-images-idx3-ubyte.gz", "wb") as f:
        f.write(tr_raw)
    with gzip.open(mgz / "train-labels-idx1-ubyte.gz", "wb") as f:
        f.write(tl_raw)
    # test (t10k) uncompressed IDX under root/raw:
    raw_dir = tmp_path / "mnist_gz" / "raw"
    raw_dir.mkdir()
    te_raw, te_u8 = _idx_images_bytes(7, seed=2)
    tel_raw, tel_long = _idx_labels_bytes([0, 9, 5, 2, 6, 8, 1])
    (raw_dir / "t10k-images-idx3-ubyte").write_bytes(te_raw)
    (raw_dir / "t10k-labels-idx1-ubyte").write_bytes(tel_raw)

    im_tr, yf_tr, yc_tr = tm.load_dataset("mnist", tmp_path / "mnist_gz", train=True, download=False)
    assert im_tr.shape == (12, 1, 28, 28)
    assert torch.equal((im_tr * 255.0).round().to(torch.uint8), tr_u8)
    assert yf_tr.tolist() == lbls and yc_tr.tolist() == (yf_tr // 5).tolist()

    im_te, yf_te, yc_te = tm.load_dataset("mnist", tmp_path / "mnist_gz", train=False, download=False)
    assert im_te.shape == (7, 1, 28, 28) and yc_te.tolist() == (yf_te // 5).tolist()

    # Read functions on paths and error conditions:
    assert torch.equal(tm.read_idx_labels(mgz / "train-labels-idx1-ubyte.gz", gzipped=True), tl_long)
    bad_magic = tmp_path / "bad.idx"
    bad_magic.write_bytes(struct.pack(">IIII", 9999, 1, 28, 28) + b"\x00" * 784)
    with pytest.raises(ValueError):
        tm.read_idx_images(bad_magic)
    bad_short = tmp_path / "short.idx"
    bad_short.write_bytes(b"1234")
    with pytest.raises(ValueError):
        tm.read_idx_images(bad_short)
    bad_lab = tmp_path / "bad_lab.idx"
    bad_lab.write_bytes(struct.pack(">II", 2049, 10) + b"\x00" * 3)
    with pytest.raises(ValueError):
        tm.read_idx_labels(bad_lab)

    # Mismatched image vs label counts raises ValueError:
    mm_dir = tmp_path / "mismatch"
    mm_dir.mkdir()
    r2, _ = _idx_images_bytes(5, seed=3)
    l2, _ = _idx_labels_bytes([0, 1, 2, 3])  # 4 labels vs 5 images
    (mm_dir / "train-images-idx3-ubyte").write_bytes(r2)
    (mm_dir / "train-labels-idx1-ubyte").write_bytes(l2)
    with pytest.raises(ValueError):
        tm.load_mnist(mm_dir, train=True, download=False)


def test_safe_tar_extraction_rejects_traversal_and_symlinks(tmp_path):
    dest = tmp_path / "dest"
    dest.mkdir()
    evil_tar = tmp_path / "evil.tar.gz"
    with tarfile.open(evil_tar, "w:gz") as tf:
        payload = b"owned"
        ti = tarfile.TarInfo("cifar-10-batches-py/../../evil.txt")
        ti.size = len(payload)
        tf.addfile(ti, io.BytesIO(payload))
    with pytest.raises(ValueError):
        tm._safe_extract_tar(evil_tar, dest)
    assert not (tmp_path / "evil.txt").exists()

    # Symlink member rejected:
    sym_tar = tmp_path / "sym.tar.gz"
    with tarfile.open(sym_tar, "w:gz") as tf:
        ti = tarfile.TarInfo("cifar-10-batches-py/link")
        ti.type = tarfile.SYMTYPE
        ti.linkname = "/etc/passwd"
        tf.addfile(ti)
    with pytest.raises(ValueError):
        tm._safe_extract_tar(sym_tar, dest)

    # Good archive works through load_cifar10(..., download=True) with mocked urlretrieve (no network):
    bdir = tmp_path / "safe_src" / "cifar-10-batches-py"
    bdir.mkdir(parents=True)
    rows = [_make_cifar_row((5, 10, 15)) for _ in range(4)]
    with open(bdir / "test_batch", "wb") as f:
        pickle.dump({"data": rows, "labels": [2, 3, 0, 8]}, f)
    good_tar = tmp_path / "good.tar.gz"
    with tarfile.open(good_tar, "w:gz") as tf:
        tf.add(str(bdir), arcname="cifar-10-batches-py")

    def fake_urlretrieve(url: str, filename: str):
        assert url == tm.CIFAR10_URL
        import shutil
        shutil.copyfile(good_tar, filename)
        return filename, None

    dl_root = tmp_path / "dl_target"
    with mock.patch("urllib.request.urlretrieve", side_effect=fake_urlretrieve) as m_fake:
        imgs, yf, yc = tm.load_cifar10(dl_root, train=False, download=True)
    assert m_fake.call_count == 1  # download=True explicitly asked -> calls urlretrieve once
    assert imgs.shape == (4, 3, 32, 32) and yf.tolist() == [2, 3, 0, 8]


def test_encoders_shapes_unit_norm_and_grad():
    torch.manual_seed(0)
    mlp = MLPEncoder(in_dim=24, feat_dim=10, hidden=32, normalize=True)
    x = torch.randn(37, 24)
    z = mlp(x)
    assert z.shape == (10, 37)
    assert torch.allclose(z.norm(dim=0), torch.ones(37), atol=1e-5)
    mlp_raw = MLPEncoder(in_dim=12, feat_dim=7, hidden=16, normalize=False)
    zr = mlp_raw(torch.randn(5, 1, 2, 6))  # (batch, ...) flattened by forward
    assert zr.shape == (7, 5)

    c1 = ConvEncoder(in_channels=1, feat_dim=11, width=6, normalize=True)
    zc1 = c1(torch.randn(19, 1, 28, 28))
    assert zc1.shape == (11, 19)
    assert torch.allclose(zc1.norm(dim=0), torch.ones(19), atol=1e-5)
    c3 = ConvEncoder(in_channels=3, feat_dim=8, width=6, normalize=False)
    zc3 = c3(torch.randn(15, 3, 32, 32))
    assert zc3.shape == (8, 15)


def test_hierarchical_router_and_loss_flow_gradients():
    torch.manual_seed(4)
    groups = [[0, 1, 2], [3, 4], [5, 6, 7, 8]]  # 3 coarse nodes of sizes 3, 2, 4 -> 9 fine leaves
    root = build_label_tree(groups)
    inodes = internal_nodes(root)
    enc = MLPEncoder(in_dim=18, feat_dim=12, hidden=20, normalize=True)
    x = torch.randn(50, 18)
    y = torch.randint(0, 9, (50,))

    for hidden in (None, 10):
        router = HierarchicalRouter(feat_dim=12, tree_root=root, hidden=hidden)
        for mode in ("soft", "hard", "none"):
            z = enc(x)  # fresh forward per backward pass so each graph is independent
            logits_dict = router(z)
            assert set(logits_dict.keys()) == set(inodes)
            for v in inodes:
                assert logits_dict[v].shape == (50, len(v.children))
            loss, info = hierarchical_loss_from_logits(z, logits_dict, root, eps=0.5, label_cost=mode)
            assert set(info.keys()) == {"code_length", "r_root", "gain", "cond", "stats"}
            assert abs(float(loss.detach()) - float((info["code_length"] - info["r_root"]).detach())) < 1e-5
            assert abs(float(loss.detach()) + float(info["gain"].detach())) < 1e-5
            loss.backward()
            enc_grads = [p.grad for p in enc.parameters()]
            rt_grads = [p.grad for p in router.parameters()]
            assert all(g is not None and torch.isfinite(g).all() for g in enc_grads + rt_grads)
            enc.zero_grad(set_to_none=True)
            router.zero_grad(set_to_none=True)

    # Bad logits shape raises ValueError:
    z = enc(x)
    bad = {v: torch.randn(50, len(v.children) + 1) for v in inodes}
    with pytest.raises(ValueError):
        hierarchical_loss_from_logits(z, bad, root)
    from hierarchy import TreeNode
    with pytest.raises(ValueError):
        HierarchicalRouter(feat_dim=12, tree_root=TreeNode("single_leaf", label=0))


def test_compression_alone_is_leaf_label_permutation_invariant_and_ce_anchors():
    torch.manual_seed(8)
    d, m, k = 10, 80, 4
    z = torch.randn(d, m, dtype=torch.float64)
    root = build_label_tree([[0, 1], [2, 3]])  # 2 coarse of 2 leaves each
    # Flat 4-leaf star with soft cond:
    from hierarchy import make_flat_tree

    rf = make_flat_tree(k)
    q0 = torch.softmax(torch.randn(m, k, dtype=torch.float64), dim=-1)
    st_a = evaluate_tree(z, rf, {rf: q0}, eps=0.5, label_cost="none")
    perm = torch.tensor([2, 0, 3, 1])
    q1 = q0[:, perm]  # permutes which leaf column gets which sample -> permutes leaf labels
    st_b = evaluate_tree(z, rf, {rf: q1}, eps=0.5, label_cost="none")
    # code_length (Rc) and r_root are identical -> -G identical!
    assert abs(float(st_a.code_length) - float(st_b.code_length)) < 1e-10
    assert abs(float(st_a.r_root) - float(st_b.r_root)) < 1e-10
    # CE with fixed target y differs unless q0 happened to be symmetric -> label permutation matters to CE:
    from hierarchy import leaf_probs_from_membership

    p_a = leaf_probs_from_membership(st_a.membership, rf, k)
    p_b = leaf_probs_from_membership(st_b.membership, rf, k)
    y_target = torch.arange(m) % k
    loss_ce_a = F.nll_loss(p_a.clamp_min(1e-12).log(), y_target)
    loss_ce_b = F.nll_loss(p_b.clamp_min(1e-12).log(), y_target)
    assert abs(float(loss_ce_a) - float(loss_ce_b)) > 1e-3
