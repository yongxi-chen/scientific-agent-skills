"""Smoke-test encoder: a small CNN trained for one epoch on rotation prediction.

No class label is used, so the features are admissible for unsupervised clustering.
This is NOT a substitute for a pretrained MCR^2-CTRL / ResNet encoder; it only checks that
the feature pipeline runs end to end. Output: /tmp/cifar/cnn_feats.npz with centred
128-dim features for all 50k training and 10k test images.
"""

from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F_

from .cifar import load_cifar10
from .cifar_experiments import make_splits

OUT = "/tmp/cifar/cnn_feats.npz"
SEED = 0


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.MaxPool2d(2))


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), nn.Conv2d(128, 128, 3, padding=1),
                                 nn.ReLU(inplace=True), nn.AdaptiveAvgPool2d(1), nn.Flatten())

    def forward(self, x):
        return self.net(x)


def to_tensor(X):
    return torch.from_numpy(X).permute(0, 3, 1, 2).float().div(255.0).sub(0.5).div(0.25)


def main() -> None:
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    Xtr, ytr, Xte, _ = load_cifar10()
    tr, _ = make_splits(ytr)  # rotation pretext uses the 45k training split only
    enc, head = Encoder(), nn.Linear(128, 4)
    opt = torch.optim.Adam(list(enc.parameters()) + list(head.parameters()), lr=2e-3)
    rng = np.random.default_rng(SEED)
    order = rng.permutation(tr)
    t0 = time.time()
    enc.train()
    for step, s in enumerate(range(0, len(order), 128)):
        idx = order[s : s + 128]
        x = to_tensor(Xtr[idx])
        rot = torch.from_numpy(rng.integers(0, 4, len(idx)))
        x = torch.stack([torch.rot90(xi, int(r), dims=(1, 2)) for xi, r in zip(x, rot)])
        loss = F_.cross_entropy(head(enc(x)), rot)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 100 == 0:
            print(f"  step {step:4d}  rotation loss {loss.item():.3f}  ({time.time() - t0:.0f}s)", flush=True)

    enc.eval()
    def extract(X):
        with torch.no_grad():
            return np.concatenate([enc(to_tensor(X[i : i + 500])).numpy() for i in range(0, len(X), 500)])

    Ftr, Fte = extract(Xtr), extract(Xte)
    mu = Ftr[tr].mean(axis=0)  # centre with training-split mean
    np.savez(OUT, tr=(Ftr - mu).astype(np.float32), te=(Fte - mu).astype(np.float32))
    print(f"saved {OUT}  shapes {Ftr.shape} {Fte.shape}  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
