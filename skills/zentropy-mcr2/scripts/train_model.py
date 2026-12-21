"""Offline-first dataset loaders (CIFAR-10, CIFAR-100, MNIST), coarse maps, and encoders.

Conventions
-----------
- All loaders have ``download=False`` by default and never touch the network
  unless ``download=True`` is explicitly requested (CLI entry points also
  default to ``--download`` off). Missing local files raise ``FileNotFoundError``
  with the exact expected paths.
- Returned features ``images`` have shape ``(N, C_in, H, W)`` in ``float32``
  (or the requested ``dtype``) on CPU: CIFAR ``(N, 3, 32, 32)`` reshaped from the
  row-major 3072-vector ``(channel * 32 + row) * 32 + col`` storage (i.e. ``R``
  plane followed by ``G`` plane followed by ``B`` plane, row-major within each
  plane) and MNIST ``(N, 1, 28, 28)`` from uncompressed IDX format (``.gz``
  also accepted via ``gzip.open``).
- Returned ``(images, y_fine, y_coarse)`` always provide THREE tensors so
  experiments can corrupt ``y_fine`` (or ``y_coarse``) and evaluate against
  clean held-out test labels.
- Encoders take images or flattened vectors of shape ``(batch, ...)`` and return
  features ``z`` of shape ``(d_feat, batch)`` (columns are samples, matching
  ``coding_rate.py`` and ``hierarchy.py``).
"""

from __future__ import annotations

import gzip
import os
import pickle
import shutil
import struct
import tarfile
import urllib.request
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

CIFAR10_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
CIFAR100_URL = "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz"
MNIST_BASE_URLS = (
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
)
MNIST_RAW_FILES = (
    "train-images-idx3-ubyte",
    "train-labels-idx1-ubyte",
    "t10k-images-idx3-ubyte",
    "t10k-labels-idx1-ubyte",
)

# Official CIFAR-10 label_names order (batches.meta):
CIFAR10_FINE_NAMES: tuple[str, ...] = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)
# Documented binary coarse grouping (non-official convention widely used for
# coarse CIFAR-10, e.g. animal vs vehicle supergroups):
# - coarse 0 ("animals"): fine indices 2..7 = bird, cat, deer, dog, frog, horse.
# - coarse 1 ("vehicles"): fine indices {0, 1, 8, 9} = airplane, automobile, ship, truck.
CIFAR10_COARSE_NAMES: tuple[str, ...] = ("animals", "vehicles")
CIFAR10_FINE_TO_COARSE: tuple[int, ...] = (1, 1, 0, 0, 0, 0, 0, 0, 1, 1)

# Official CIFAR-100 coarse_label_names order (alphabetical in meta file):
CIFAR100_COARSE_NAMES: tuple[str, ...] = (
    "aquatic_mammals",
    "fish",
    "flowers",
    "food_containers",
    "fruit_and_vegetables",
    "household_electrical_devices",
    "household_furniture",
    "insects",
    "large_carnivores",
    "large_man-made_outdoor_things",
    "large_natural_outdoor_scenes",
    "large_omnivores_and_herbivores",
    "medium_mammals",
    "non-insect_invertebrates",
    "people",
    "reptiles",
    "small_mammals",
    "trees",
    "vehicles_1",
    "vehicles_2",
)

# Official CIFAR-100 fine_label_names order (alphabetical in meta file):
CIFAR100_FINE_NAMES: tuple[str, ...] = (
    "apple", "aquarium_fish", "baby", "bear", "beaver", "bed", "bee", "beetle", "bicycle", "bottle",
    "bowl", "boy", "bridge", "bus", "butterfly", "camel", "can", "castle", "caterpillar", "cattle",
    "chair", "chimpanzee", "clock", "cloud", "cockroach", "couch", "crab", "crocodile", "cup", "dinosaur",
    "dolphin", "elephant", "flatfish", "forest", "fox", "girl", "hamster", "house", "kangaroo", "keyboard",
    "lamp", "lawn_mower", "leopard", "lion", "lizard", "lobster", "man", "maple_tree", "motorcycle", "mountain",
    "mouse", "mushroom", "oak_tree", "orange", "orchid", "otter", "palm_tree", "pear", "pickup_truck", "pine_tree",
    "plain", "plate", "poppy", "porcupine", "possum", "rabbit", "raccoon", "ray", "road", "rocket",
    "rose", "sea", "seal", "shark", "shrew", "skunk", "skyscraper", "snail", "snake", "spider",
    "squirrel", "streetcar", "sunflower", "sweet_pepper", "table", "tank", "telephone", "television", "tiger", "tractor",
    "train", "trout", "tulip", "turtle", "wardrobe", "whale", "willow_tree", "wolf", "woman", "worm",
)

# Fine index y -> coarse index in CIFAR100_COARSE_NAMES. Matches the official
# coarse_labels field stored in the CIFAR-100 pickles AND mcr2 train_func.py sparse2coarse.
CIFAR100_FINE_TO_COARSE: tuple[int, ...] = (
    4, 1, 14, 8, 0, 6, 7, 7, 18, 3, 3, 14, 9, 18, 7, 11, 3, 9, 7, 11,
    6, 11, 5, 10, 7, 6, 13, 15, 3, 15, 0, 11, 1, 10, 12, 14, 16, 9, 11, 5,
    5, 19, 8, 8, 15, 13, 14, 17, 18, 10, 16, 4, 17, 4, 2, 0, 17, 4, 18, 17,
    10, 3, 2, 12, 12, 16, 12, 1, 9, 19, 2, 10, 0, 1, 16, 12, 9, 13, 15, 13,
    16, 19, 2, 4, 6, 19, 5, 5, 8, 19, 18, 1, 2, 15, 6, 0, 17, 8, 14, 13,
)

# MNIST coarse grouping convention used here (documented binary digit halves):
# coarse 0 = "digits_0_4" (fine digits 0,1,2,3,4); coarse 1 = "digits_5_9" (fine digits 5,6,7,8,9).
MNIST_FINE_NAMES: tuple[str, ...] = tuple(str(i) for i in range(10))
MNIST_COARSE_NAMES: tuple[str, ...] = ("digits_0_4", "digits_5_9")
MNIST_FINE_TO_COARSE: tuple[int, ...] = (0, 0, 0, 0, 0, 1, 1, 1, 1, 1)


def coarse_labels_from_fine(y_fine: Tensor, dataset: str) -> Tensor:
    """Map fine labels ``y_fine`` to coarse labels for ``dataset`` (``cifar10``, ``cifar100``, ``mnist``)."""
    key = _canon_dataset(dataset)
    if key == "cifar10":
        tab = torch.tensor(CIFAR10_FINE_TO_COARSE, dtype=torch.long)
    elif key == "cifar100":
        tab = torch.tensor(CIFAR100_FINE_TO_COARSE, dtype=torch.long)
    else:
        tab = torch.tensor(MNIST_FINE_TO_COARSE, dtype=torch.long)
    y = y_fine.detach().long().cpu().reshape(-1)
    if y.numel() and (int(y.min().item()) < 0 or int(y.max().item()) >= tab.numel()):
        raise ValueError(f"y_fine values must lie in [0, {tab.numel()}) for {key}")
    return tab[y].to(device=y_fine.device)


def fine_to_coarse_table(dataset: str) -> tuple[int, ...]:
    """Return the fine->coarse mapping tuple for ``dataset``."""
    key = _canon_dataset(dataset)
    if key == "cifar10":
        return CIFAR10_FINE_TO_COARSE
    if key == "cifar100":
        return CIFAR100_FINE_TO_COARSE
    return MNIST_FINE_TO_COARSE


def coarse_names(dataset: str) -> tuple[str, ...]:
    """Return coarse group names (in coarse label index order) for ``dataset``."""
    key = _canon_dataset(dataset)
    if key == "cifar10":
        return CIFAR10_COARSE_NAMES
    if key == "cifar100":
        return CIFAR100_COARSE_NAMES
    return MNIST_COARSE_NAMES


def fine_names(dataset: str) -> tuple[str, ...]:
    """Return fine class names (in fine label index order) for ``dataset``."""
    key = _canon_dataset(dataset)
    if key == "cifar10":
        return CIFAR10_FINE_NAMES
    if key == "cifar100":
        return CIFAR100_FINE_NAMES
    return MNIST_FINE_NAMES


def coarse_groups_for(dataset: str) -> list[list[int]]:
    """Return list of fine-label lists, one per coarse group ``0..num_coarse-1``."""
    key = _canon_dataset(dataset)
    f2c = fine_to_coarse_table(key)
    nc = len(coarse_names(key))
    groups: list[list[int]] = [[] for _ in range(nc)]
    for y_f, c in enumerate(f2c):
        groups[c].append(y_f)
    return groups


def _canon_dataset(name: str) -> str:
    s = str(name).lower().strip().replace("-", "").replace("_", "")
    if s in ("cifar10", "c10"):
        return "cifar10"
    if s in ("cifar100", "c100"):
        return "cifar100"
    if s == "mnist":
        return "mnist"
    raise ValueError(f"unknown dataset {name!r}; expected cifar10, cifar100, or mnist")


def _find_root_with_subdir(root: str | os.PathLike[str], folder: str) -> Path:
    """Locate ``folder`` (e.g. ``cifar-10-batches-py``) at ``root`` or directly inside ``root``."""
    rp = Path(root).expanduser()
    direct_is_target = rp.name == folder and rp.is_dir()
    if direct_is_target:
        return rp
    cand = rp / folder
    if cand.is_dir():
        return cand
    raise FileNotFoundError(
        f"expected extracted folder {folder!r} inside {str(rp)!r} (or root pointing directly to {folder!r})"
    )


def _safe_extract_tar(archive: Path, dest_dir: Path) -> None:
    """Safely extract regular files and directories from a tar archive, rejecting path traversal.

    Rejects absolute paths, ``..`` components, drive-letter colons, symlinks,
    hardlinks, and special device files, and writes each regular file via a
    verified resolved path inside ``dest_dir``.
    """
    base = dest_dir.resolve()
    base.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, mode="r:*") as tar:
        for member in tar.getmembers():
            parts = Path(member.name).parts
            if member.name.startswith("/") or member.name.startswith("\\"):
                raise ValueError(f"unsafe absolute member path in archive: {member.name!r}")
            if ".." in parts or ":" in member.name:
                raise ValueError(f"unsafe member path in archive: {member.name!r}")
            if not (member.isdir() or member.isreg()):
                raise ValueError(
                    f"unsafe non-regular member {member.name!r} in archive (only regular files and directories allowed)"
                )
            target = (base / Path(*parts)).resolve()
            if not target.is_relative_to(base):
                raise ValueError(f"archive member escapes destination: {member.name!r}")
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                src = tar.extractfile(member)
                if src is None:
                    raise RuntimeError(f"failed to read archive member {member.name!r}")
                with src, open(target, "wb") as out_f:
                    shutil.copyfileobj(src, out_f)


def load_cifar10(
    root: str | os.PathLike[str],
    train: bool = True,
    *,
    download: bool = False,
    normalize: bool = False,
    dtype: torch.dtype = torch.float32,
) -> tuple[Tensor, Tensor, Tensor]:
    """Load CIFAR-10 locally (never downloads unless ``download=True``).

    Looks for ``root/cifar-10-batches-py`` (or ``root`` itself if it is that
    directory) containing ``data_batch_1..5`` and ``test_batch`` (Python pickled
    dicts with keys ``data`` of shape ``(N, 3072)`` uint8 and ``labels`` of length ``N``).
    Returns ``(images (N, 3, 32, 32), y_fine (N,), y_coarse (N,))`` where pixels
    are in ``[0, 1]`` (or standardized per channel when ``normalize=True``).
    Coarse labels use ``CIFAR10_FINE_TO_COARSE`` (2 classes).
    """
    folder = Path(root).expanduser()
    if folder.is_dir():
        sub = folder / "cifar-10-batches-py"
        bdir = folder if folder.name == "cifar-10-batches-py" else sub
    else:
        bdir = folder / "cifar-10-batches-py"

    needed = [f"data_batch_{i}" for i in range(1, 6)] if train else ["test_batch"]
    present = bdir.is_dir() and all((bdir / fn).is_file() for fn in needed)
    if not present and download:
        archive = Path(root).expanduser() / "cifar-10-python.tar.gz"
        archive.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(CIFAR10_URL, str(archive))
        _safe_extract_tar(archive, Path(root).expanduser())
        bdir = Path(root).expanduser() / "cifar-10-batches-py"
    if not bdir.is_dir() or not all((bdir / fn).is_file() for fn in needed):
        raise FileNotFoundError(
            f"CIFAR-10 local files not found in {str(bdir)!r} (need {needed}; "
            f"pass download=True to fetch from {CIFAR10_URL} or place extracted files there)"
        )

    files = [bdir / f"data_batch_{i}" for i in range(1, 6)] if train else [bdir / "test_batch"]
    xs: list[Tensor] = []
    ys: list[Tensor] = []
    for p in files:
        with open(p, "rb") as f:
            d = pickle.load(f, encoding="latin1")
        arr = torch.as_tensor(d["data"], dtype=torch.uint8)
        if arr.ndim != 2 or arr.shape[1] != 3072:
            raise ValueError(f"unexpected CIFAR-10 data shape {tuple(arr.shape)} in {p}")
        labels = torch.as_tensor(d["labels"], dtype=torch.long).reshape(-1)
        if labels.shape[0] != arr.shape[0]:
            raise ValueError(f"CIFAR-10 labels length {labels.shape[0]} != data rows {arr.shape[0]} in {p}")
        xs.append(arr.reshape(-1, 3, 32, 32))
        ys.append(labels)
    imgs = torch.cat(xs, dim=0).to(dtype=dtype) / 255.0
    y_fine = torch.cat(ys, dim=0)
    if normalize:
        mean = torch.tensor([0.4914, 0.4822, 0.4465], dtype=dtype).view(1, 3, 1, 1)
        std = torch.tensor([0.2470, 0.2435, 0.2616], dtype=dtype).view(1, 3, 1, 1)
        imgs = (imgs - mean) / std
    y_coarse = coarse_labels_from_fine(y_fine, "cifar10")
    return imgs, y_fine, y_coarse


def load_cifar100(
    root: str | os.PathLike[str],
    train: bool = True,
    *,
    download: bool = False,
    normalize: bool = False,
    dtype: torch.dtype = torch.float32,
) -> tuple[Tensor, Tensor, Tensor]:
    """Load CIFAR-100 locally (never downloads unless ``download=True``).

    Looks for ``root/cifar-100-python`` (or ``root`` itself if it is that folder)
    containing ``train`` and ``test`` pickle files with keys ``data``
    (``(N, 3072)`` uint8, row-major ``3 x 32 x 32``), ``fine_labels`` (``0..99``),
    and ``coarse_labels`` (``0..19``, used when present; otherwise computed from
    ``CIFAR100_FINE_TO_COARSE`` which matches official ``coarse_labels``). Returns
    ``(images (N, 3, 32, 32), y_fine (N,), y_coarse (N,))``.
    """
    folder = Path(root).expanduser()
    if folder.is_dir():
        sub = folder / "cifar-100-python"
        bdir = folder if folder.name == "cifar-100-python" else sub
    else:
        bdir = folder / "cifar-100-python"

    needed = ["train"] if train else ["test"]
    present = bdir.is_dir() and all((bdir / fn).is_file() for fn in needed)
    if not present and download:
        archive = Path(root).expanduser() / "cifar-100-python.tar.gz"
        archive.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(CIFAR100_URL, str(archive))
        _safe_extract_tar(archive, Path(root).expanduser())
        bdir = Path(root).expanduser() / "cifar-100-python"
    if not bdir.is_dir() or not all((bdir / fn).is_file() for fn in needed):
        raise FileNotFoundError(
            f"CIFAR-100 local files not found in {str(bdir)!r} (need {needed}; "
            f"pass download=True to fetch from {CIFAR100_URL} or place extracted files there)"
        )

    fnames = ["train"] if train else ["test"]
    xs: list[Tensor] = []
    yfs: list[Tensor] = []
    ycs: list[Tensor] = []
    for name in fnames:
        p = bdir / name
        with open(p, "rb") as f:
            d = pickle.load(f, encoding="latin1")
        arr = torch.as_tensor(d["data"], dtype=torch.uint8)
        if arr.ndim != 2 or arr.shape[1] != 3072:
            raise ValueError(f"unexpected CIFAR-100 data shape {tuple(arr.shape)} in {p}")
        f_key = "fine_labels" if "fine_labels" in d else "labels"
        yf = torch.as_tensor(d[f_key], dtype=torch.long).reshape(-1)
        if "coarse_labels" in d:
            yc = torch.as_tensor(d["coarse_labels"], dtype=torch.long).reshape(-1)
        else:
            yc = coarse_labels_from_fine(yf, "cifar100")
        if yf.shape[0] != arr.shape[0] or yc.shape[0] != arr.shape[0]:
            raise ValueError(f"CIFAR-100 label lengths do not match data rows in {p}")
        xs.append(arr.reshape(-1, 3, 32, 32))
        yfs.append(yf)
        ycs.append(yc)
    imgs = torch.cat(xs, dim=0).to(dtype=dtype) / 255.0
    y_fine = torch.cat(yfs, dim=0)
    y_coarse = torch.cat(ycs, dim=0)
    if normalize:
        mean = torch.tensor([0.5071, 0.4867, 0.4408], dtype=dtype).view(1, 3, 1, 1)
        std = torch.tensor([0.2675, 0.2569, 0.2761], dtype=dtype).view(1, 3, 1, 1)
        imgs = (imgs - mean) / std
    return imgs, y_fine, y_coarse


def _mnist_search_dirs(root: str | os.PathLike[str]) -> list[Path]:
    rp = Path(root).expanduser()
    return [rp, rp / "raw", rp / "MNIST" / "raw", rp / "mnist"]


def _locate_mnist_file(root: str | os.PathLike[str], basename: str) -> tuple[Path, bool] | None:
    for d in _mnist_search_dirs(root):
        plain = d / basename
        if plain.is_file():
            return plain, False
        gz = d / (basename + ".gz")
        if gz.is_file():
            return gz, True
    return None


def read_idx_images(path: str | os.PathLike[str], *, gzipped: bool | None = None) -> Tensor:
    """Read IDX image file (magic 2051) from plain or ``.gz`` file as ``uint8`` ``(N, 1, 28, 28)``."""
    p = Path(path)
    is_gz = p.name.endswith(".gz") if gzipped is None else bool(gzipped)
    with (gzip.open(p, "rb") if is_gz else open(p, "rb")) as f:
        raw = f.read()
    if len(raw) < 16:
        raise ValueError(f"IDX image file {str(p)!r} is shorter than its 16-byte header")
    magic, n, rows, cols = struct.unpack(">IIII", raw[:16])
    if magic != 2051:
        raise ValueError(f"invalid IDX image magic {magic} in {str(p)!r} (expected 2051)")
    expect = 16 + n * rows * cols
    if len(raw) != expect:
        raise ValueError(f"IDX image payload size mismatch in {str(p)!r}: got {len(raw)}, expected {expect}")
    buf = bytearray(raw[16:])
    data = torch.frombuffer(buf, dtype=torch.uint8).clone().reshape(n, 1, rows, cols)
    return data


def read_idx_labels(path: str | os.PathLike[str], *, gzipped: bool | None = None) -> Tensor:
    """Read IDX label file (magic 2049) from plain or ``.gz`` file as ``long`` ``(N,)``."""
    p = Path(path)
    is_gz = p.name.endswith(".gz") if gzipped is None else bool(gzipped)
    with (gzip.open(p, "rb") if is_gz else open(p, "rb")) as f:
        raw = f.read()
    if len(raw) < 8:
        raise ValueError(f"IDX label file {str(p)!r} is shorter than its 8-byte header")
    magic, n = struct.unpack(">II", raw[:8])
    if magic != 2049:
        raise ValueError(f"invalid IDX label magic {magic} in {str(p)!r} (expected 2049)")
    if len(raw) != 8 + n:
        raise ValueError(f"IDX label payload size mismatch in {str(p)!r}: got {len(raw)}, expected {8 + n}")
    buf = bytearray(raw[8:])
    return torch.frombuffer(buf, dtype=torch.uint8).clone().to(dtype=torch.long)


def load_mnist(
    root: str | os.PathLike[str],
    train: bool = True,
    *,
    download: bool = False,
    normalize: bool = False,
    dtype: torch.dtype = torch.float32,
) -> tuple[Tensor, Tensor, Tensor]:
    """Load MNIST locally in torchvision ``<root>/MNIST/raw/`` or flat ``root`` layout.

    Accepts uncompressed IDX files or ``.gz`` archives (``.gz`` files found on
    disk are read in place with ``gzip.open`` without modifying them). If
    ``download=True`` and files are missing, downloads standard ``mnist/`` gzip
    files into ``root/MNIST/raw/`` and decompresses ``.gz`` members safely.
    Returns ``(images (N, 1, 28, 28), y_fine (N,), y_coarse (N,))`` with
    ``y_coarse = y_fine // 5`` (2 classes: ``digits_0_4`` and ``digits_5_9``).
    """
    img_base = "train-images-idx3-ubyte" if train else "t10k-images-idx3-ubyte"
    lab_base = "train-labels-idx1-ubyte" if train else "t10k-labels-idx1-ubyte"
    img_loc = _locate_mnist_file(root, img_base)
    lab_loc = _locate_mnist_file(root, lab_base)

    if (img_loc is None or lab_loc is None) and download:
        target_dir = Path(root).expanduser() / "MNIST" / "raw"
        target_dir.mkdir(parents=True, exist_ok=True)
        for base in (img_base, lab_base):
            found = _locate_mnist_file(root, base)
            if found is not None:
                continue
            last_err: Exception | None = None
            for url_root in MNIST_BASE_URLS:
                try:
                    dest_gz = target_dir / f"{base}.gz"
                    urllib.request.urlretrieve(url_root + base + ".gz", str(dest_gz))
                    with gzip.open(dest_gz, "rb") as fsrc, open(target_dir / base, "wb") as fdst:
                        shutil.copyfileobj(fsrc, fdst)
                    last_err = None
                    break
                except Exception as exc:  # try next mirror
                    last_err = exc
            if last_err is not None:
                raise RuntimeError(f"failed to download {base} from all mirrors") from last_err
        img_loc = _locate_mnist_file(root, img_base)
        lab_loc = _locate_mnist_file(root, lab_base)

    if img_loc is None or lab_loc is None:
        raise FileNotFoundError(
            f"MNIST IDX files not found under {str(root)!r} (looked for {img_base} and {lab_base} "
            "in root, root/raw, root/MNIST/raw, root/mnist, plain or .gz; pass download=True to fetch)"
        )

    imgs_u8 = read_idx_images(img_loc[0], gzipped=img_loc[1])
    labels = read_idx_labels(lab_loc[0], gzipped=lab_loc[1])
    if imgs_u8.shape[0] != labels.shape[0]:
        raise ValueError(
            f"MNIST images count {imgs_u8.shape[0]} != labels count {labels.shape[0]}"
        )
    imgs = imgs_u8.to(dtype=dtype) / 255.0
    if normalize:
        imgs = (imgs - 0.1307) / 0.3081
    y_fine = labels.to(device="cpu")
    y_coarse = y_fine // 5
    return imgs, y_fine, y_coarse


def load_dataset(
    name: str,
    root: str | os.PathLike[str],
    train: bool = True,
    *,
    download: bool = False,
    normalize: bool = False,
    dtype: torch.dtype = torch.float32,
) -> tuple[Tensor, Tensor, Tensor]:
    """Unified offline-first loader returning ``(images (N, C, H, W), y_fine, y_coarse)``."""
    key = _canon_dataset(name)
    if key == "cifar10":
        return load_cifar10(root, train=train, download=download, normalize=normalize, dtype=dtype)
    if key == "cifar100":
        return load_cifar100(root, train=train, download=download, normalize=normalize, dtype=dtype)
    return load_mnist(root, train=train, download=download, normalize=normalize, dtype=dtype)


class ConvEncoder(nn.Module):
    """Small convolutional encoder mapping images ``(batch, C, H, W)`` to ``z`` of shape ``(d_out, batch)``.

    Uses ``AdaptiveAvgPool2d(1)`` at the end so it works for both ``28x28`` MNIST
    and ``32x32`` CIFAR inputs. Columns of returned ``z`` are L2-normalized to unit
    norm when ``normalize=True`` (matching the unit-norm feature convention of
    mcr2's ResNet features).
    """

    def __init__(self, in_channels: int = 1, feat_dim: int = 32, width: int = 32, normalize: bool = True) -> None:
        super().__init__()
        self.normalize = normalize
        self.feat_dim = int(feat_dim)
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, width, kernel_size=3, padding=1),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(width, 2 * width, kernel_size=3, padding=1),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(2 * width, feat_dim),
        )

    def forward(self, images: Tensor) -> Tensor:
        h = self.net(images)
        if self.normalize:
            h = F.normalize(h, p=2, dim=-1, eps=1e-12)
        # Return (d_out, batch) so columns are samples.
        return h.T.contiguous()


class MLPEncoder(nn.Module):
    """Small MLP encoder mapping flat or image batches ``(batch, ...)`` to ``z`` of shape ``(d_out, batch)``."""

    def __init__(self, in_dim: int, feat_dim: int = 32, hidden: int = 128, normalize: bool = True) -> None:
        super().__init__()
        self.normalize = normalize
        self.feat_dim = int(feat_dim)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, feat_dim),
        )

    def forward(self, x: Tensor) -> Tensor:
        h = self.net(x.reshape(x.shape[0], -1))
        if self.normalize:
            h = F.normalize(h, p=2, dim=-1, eps=1e-12)
        return h.T.contiguous()


def hierarchical_loss_from_logits(
    z: Tensor,
    root_logits_list: dict[int, Tensor],
    tree_root,
    eps: float = 0.5,
    label_cost: str = "soft",
    *,
    intermediate_rate_weight: float = 0.0,
    info_cost_weight: float = 1.0,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Differentiably compute ``code_len_root - R_root`` (and ``G``) from per-node routing logits.

    ``root_logits_list`` maps internal ``TreeNode`` objects to logits of shape
    ``(batch_size, len(v.children))`` (rows over children, e.g. produced by
    ``nn.Linear(feat_dim, K_v)`` on the batch of feature vectors ``z.T``).
    ``cond[v] = softmax(root_logits_list[v], dim=-1)`` then
    ``st = evaluate_tree(z, tree_root, cond, eps=eps, label_cost=label_cost)``,
    returning ``(loss = st.code_length - st.r_root, {"code_length": ..., "r_root": ..., "gain": ..., "cond": ...})``
    so callers can add an optional label-CE term ``ce_weight * CE``. Pass
    ``intermediate_rate_weight > 0`` (experiment B) to include non-root internal
    rates in ``code_length``; defaults keep mainline A unchanged.
    """
    from hierarchy import evaluate_tree, internal_nodes

    cond: dict = {}
    for v in internal_nodes(tree_root):
        logits = root_logits_list[v]
        expected_k = len(v.children)
        if logits.shape[-1] != expected_k or logits.shape[0] != z.shape[1]:
            raise ValueError(
                f"logits for node {v.name} have shape {tuple(logits.shape)}, expected (m={z.shape[1]}, {expected_k})"
            )
        cond[v] = F.softmax(logits, dim=-1)
    st = evaluate_tree(
        z,
        tree_root,
        cond,
        eps=eps,
        label_cost=label_cost,
        intermediate_rate_weight=intermediate_rate_weight,
        info_cost_weight=info_cost_weight,
    )
    loss = st.code_length - st.r_root  # = -G (minimizing code length minus coding rate = maximizing G)
    return loss, {"code_length": st.code_length, "r_root": st.r_root, "gain": st.gain, "cond": cond, "stats": st}


class HierarchicalRouter(nn.Module):
    """One linear head per internal node ``v`` of ``tree_root``, returning ``{TreeNode: logits}``.

    ``forward(z)`` takes features ``z`` of shape ``(d_feat, batch)`` (columns are samples, as
    returned by ``MLPEncoder`` and ``ConvEncoder``) and returns a dict mapping each internal
    ``TreeNode`` of ``tree_root`` to logit tensor of shape ``(batch, len(v.children))``.
    Feed its output directly into ``hierarchical_loss_from_logits(z, logits, tree_root, ...)``.
    """

    def __init__(self, feat_dim: int, tree_root, hidden: int | None = None) -> None:
        super().__init__()
        from hierarchy import internal_nodes

        self.nodes = list(internal_nodes(tree_root))
        self.feat_dim = int(feat_dim)
        if not self.nodes:
            raise ValueError("HierarchicalRouter requires a tree_root with at least one internal node")
        if hidden is not None:
            self.hidden_layer: nn.Module | None = nn.Sequential(nn.Linear(self.feat_dim, int(hidden)), nn.GELU())
            in_h = int(hidden)
        else:
            self.hidden_layer = None
            in_h = self.feat_dim
        self.heads = nn.ModuleDict(
            {f"n{i}": nn.Linear(in_h, len(v.children)) for i, v in enumerate(self.nodes)}
        )

    def forward(self, z: Tensor) -> dict:
        if z.ndim != 2 or z.shape[0] != self.feat_dim:
            raise ValueError(f"expected z of shape ({self.feat_dim}, batch), got {tuple(z.shape)}")
        h = z.T  # (batch, feat_dim) rows for nn.Linear
        if self.hidden_layer is not None:
            h = self.hidden_layer(h)
        return {v: self.heads[f"n{i}"](h) for i, v in enumerate(self.nodes)}
