"""CIFAR-10 loader for the experiments.

The official Toronto archive is not reachable from the sandbox, so the data are read from
the image export https://github.com/YoongiKim/CIFAR-10-images (train/ and test/ folders,
one folder per class). Clone it once, then the loader caches arrays as .npz:

    git clone --depth 1 https://github.com/YoongiKim/CIFAR-10-images.git /tmp/cifar/cifar_png
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

CLASSES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
DEFAULT_ROOT = Path("/tmp/cifar/cifar_png")
CACHE = Path("/tmp/cifar/cifar10_uint8.npz")


def _read_split(root: Path, split: str):
    from PIL import Image

    X, y = [], []
    for k, name in enumerate(CLASSES):
        for p in sorted((root / split / name).glob("*.jpg")):
            X.append(np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8))
            y.append(k)
    return np.stack(X), np.array(y, dtype=np.int64)


def load_cifar10(root: Path = DEFAULT_ROOT, cache: Path = CACHE):
    """Return (X_train, y_train, X_test, y_test); X has shape (n, 32, 32, 3), uint8."""
    if cache.exists():
        f = np.load(cache)
        return f["Xtr"], f["ytr"], f["Xte"], f["yte"]
    Xtr, ytr = _read_split(root, "train")
    Xte, yte = _read_split(root, "test")
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte)
    return Xtr, ytr, Xte, yte
