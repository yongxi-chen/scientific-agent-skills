"""Export frozen encoder features in the layout read by cifar_compare (FEATURES=...).

Run this on a machine that has the pretrained weights (for example your laptop):

    python -m continuous_sheaf_entropy.export_features --encoder my_encoder.py --out cifar_feats.npz

--encoder is a Python file that defines get_encoder() -> torch.nn.Module. The module maps a
float tensor in [0, 1] of shape (N, 3, 32, 32) to features of shape (N, d). Put any
resizing or ImageNet normalisation inside the module.

Output (npz, float32): tr with shape (50000, d) and te with shape (10000, d). Rows follow the
order of continuous_sheaf_entropy.cifar.load_cifar10, which is what the pipeline indexes.
Features are centred with the mean of the 45k training split. Unit-normalisation happens
inside the pipeline.

Requires torch and numpy, plus the CIFAR-10 image folders (see cifar.py for the clone command).
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import numpy as np
import torch

from .cifar import load_cifar10
from .cifar_experiments import make_splits


def load_encoder(path: str) -> torch.nn.Module:
    spec = importlib.util.spec_from_file_location("user_encoder", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    enc = mod.get_encoder().eval()
    return enc


def extract(enc: torch.nn.Module, X: np.ndarray, batch: int = 250) -> np.ndarray:
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            x = torch.from_numpy(X[i : i + batch]).permute(0, 3, 1, 2).float().div(255.0)
            out.append(enc(x).reshape(len(x), -1).cpu().numpy())
    return np.concatenate(out).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--out", default="cifar_feats.npz")
    args = ap.parse_args()

    Xtr, ytr, Xte, _ = load_cifar10()
    tr_idx, _ = make_splits(ytr)
    enc = load_encoder(args.encoder)
    Ftr, Fte = extract(enc, Xtr), extract(enc, Xte)
    mu = Ftr[tr_idx].mean(axis=0)
    np.savez(args.out, tr=Ftr - mu, te=Fte - mu)
    print(f"saved {args.out}: tr {Ftr.shape}, te {Fte.shape}")


if __name__ == "__main__":
    main()
