"""Label-noise models for robustness experiments on partitions and objectives.

Every function uses a private ``torch.Generator(device="cpu")`` seeded from
``seed`` and never mutates input label tensors. ``y`` values are arbitrary
nonnegative integers ``0..K-1`` (typically fine labels ``0..C-1`` of classes).

Noise models provided (see ``references/experiments.md`` for semantics):
- ``"symmetric"``: with probability ``rate`` flip to one of the OTHER ``K - 1``
  classes uniformly, i.e. transition ``T[a, b] = 1 - rate`` for ``a == b`` and
  ``rate / (K - 1)`` for ``a != b``. Expected flip fraction is exactly ``rate``.
- ``"pairflip"``: flip label ``a`` to ``(a + 1) % K`` with probability ``rate``.
- ``"mcr2_uniform"``: replicates ``mcr2``'s ``corrupt.py:default_corrupt`` — pick
  ``int(m * rate)`` uniformly random sample indices (without replacement) and redraw
  their labels from ``Uniform{0..K-1}``. Because a redraw can draw the SAME label again,
  the expected fraction of labels that ACTUALLY change is ``rate * (K - 1) / K``
  (e.g. for ``rate=0.4, K=10`` the expected change fraction is ``0.36``, NOT ``0.4``).
- ``"within_superclass"``: confine flips to OTHER fine classes sharing the same
  coarse superclass (requires ``coarse_of_fine`` sequence mapping fine label ->
  coarse group; probability ``rate`` of flipping inside the superclass to a different fine class, ``0``
  otherwise). Coarse labels (hence ``pi_{coarse}`` initial hard membership) are
  100% uncorrupted.
- ``"cross_superclass"``: confine flips to fine classes in DIFFERENT coarse
  superclasses (probability ``rate`` of flipping to one of the classes outside
  the current superclass uniformly). Coarse labels are corrupted at exactly the
  expected rate ``rate`` while fine labels change at ``rate``.
- ``"allowed_mask"``: requires boolean ``allowed_mask`` of shape ``(K, K)``
  (diagonal forced False) and flips with probability ``rate`` to a uniformly chosen
  alternative ``b != a`` with ``allowed_mask[a, b] == True``.
- ``"custom"``: explicit row-stochastic ``trans_matrix`` ``T`` of shape ``(K, K)``
  where ``y_clean[i]`` transitions to column label ``k`` with probability ``T[y_clean[i], k]``
  (independent draws per sample via ``torch.multinomial``).
"""

from __future__ import annotations

from typing import Mapping, Sequence

import torch
from torch import Tensor

NOISE_MODES = (
    "symmetric",
    "pairflip",
    "mcr2_uniform",
    "within_superclass",
    "cross_superclass",
    "allowed_mask",
    "custom",
)


def coarse_labels_from_mapping(y_fine: Tensor, coarse_of_fine: Sequence[int] | Mapping[int, int]) -> Tensor:
    """Map fine label indices ``y_fine`` to coarse labels via ``coarse_of_fine`` (list or dict)."""
    y = y_fine.detach().long().reshape(-1).cpu()
    max_y = int(y.max().item()) if y.numel() else -1
    min_y = int(y.min().item()) if y.numel() else 0
    if min_y < 0:
        raise ValueError("y_fine must be nonnegative integers")
    if isinstance(coarse_of_fine, Mapping):
        out = []
        for v in y.tolist():
            if int(v) not in coarse_of_fine:
                raise ValueError(f"fine label {v} missing from coarse_of_fine mapping")
            out.append(int(coarse_of_fine[int(v)]))
        return torch.tensor(out, dtype=torch.long, device=y_fine.device)
    table = torch.tensor([int(v) for v in coarse_of_fine], dtype=torch.long)
    if max_y >= table.numel():
        raise ValueError(f"y_fine max {max_y} >= coarse_of_fine table length {table.numel()}")
    return table[y].to(device=y_fine.device)


def build_transition_matrix(
    mode: str,
    num_classes: int,
    rate: float = 0.2,
    *,
    coarse_of_fine: Sequence[int] | None = None,
    allowed_mask: Tensor | None = None,
    trans_matrix: Tensor | None = None,
) -> Tensor:
    """Construct the ``(K, K)`` row-stochastic transition matrix ``T`` for a noise mode.

    In ``T``, ``T[a, b]`` is ``P(label=b | clean label=a)`` (so ``y_noisy ~ Categorical(T[y_clean])``
    for all modes EXCEPT ``"mcr2_uniform"``, whose exact subset-without-replacement
    semantics are implemented directly in ``corrupt_labels`` and NOT represented
    by a single multinomial row-draw). Calling ``build_transition_matrix`` with
    ``mode="mcr2_uniform"`` returns its marginal expected transition matrix
    ``T[a, a] = (1 - rate) + rate/K`` and off-diagonal ``T[a, b] = rate / K``,
    which is documented as marginal expectations.
    """
    k = int(num_classes)
    if k < 2:
        raise ValueError(f"num_classes must be >= 2 for label noise, got {k}")
    r = float(rate)
    if not (0.0 <= r <= 1.0):
        raise ValueError(f"noise rate must lie in [0, 1], got {rate}")
    dtype = torch.float64
    eye = torch.eye(k, dtype=dtype)

    if mode == "symmetric":
        t = (r / (k - 1)) * (torch.ones(k, k, dtype=dtype) - eye) + (1.0 - r) * eye
        return t
    if mode == "pairflip":
        t = torch.zeros(k, k, dtype=dtype)
        for a in range(k):
            t[a, (a + 1) % k] = r
            t[a, a] = 1.0 - r
        return t
    if mode == "mcr2_uniform":
        t = (r / k) * torch.ones(k, k, dtype=dtype) + (1.0 - r) * eye
        return t
    if mode == "custom":
        if trans_matrix is None:
            raise ValueError("mode='custom' requires trans_matrix")
        t = trans_matrix.detach().clone().to(dtype=torch.float64)
        if t.shape != (k, k):
            raise ValueError(f"trans_matrix shape {tuple(t.shape)} != ({k}, {k})")
        if float(t.min().item()) < -1e-12:
            raise ValueError("trans_matrix must be nonnegative")
        rs = t.sum(dim=-1, keepdim=True)
        if float((rs - 1.0).abs().max().item()) > 1e-6:
            raise ValueError("trans_matrix rows must sum to 1")
        return t / rs.clamp_min(1e-30)

    # Remaining modes work from a candidate mask M[a, b] with M[a, a] == False.
    mask = torch.zeros(k, k, dtype=torch.bool)
    if mode in ("within_superclass", "cross_superclass"):
        if coarse_of_fine is None:
            raise ValueError(f"mode={mode!r} requires coarse_of_fine mapping of length >= {k}")
        ctab = torch.tensor([int(v) for v in coarse_of_fine[:k]], dtype=torch.long)
        if ctab.numel() < k:
            raise ValueError(f"coarse_of_fine has length {ctab.numel()}, expected >= {k}")
        if mode == "within_superclass":
            mask = (ctab.unsqueeze(0) == ctab.unsqueeze(1)) & ~eye.bool()
        else:
            mask = (ctab.unsqueeze(0) != ctab.unsqueeze(1))
    elif mode == "allowed_mask":
        if allowed_mask is None:
            raise ValueError("mode='allowed_mask' requires allowed_mask")
        mask = allowed_mask.detach().bool().clone()
        if mask.shape != (k, k):
            raise ValueError(f"allowed_mask shape {tuple(mask.shape)} != ({k}, {k})")
        mask.fill_diagonal_(False)
    else:
        raise ValueError(f"unknown noise mode {mode!r}; valid modes: {NOISE_MODES}")

    counts = mask.to(dtype=dtype).sum(dim=-1)
    if bool((counts == 0).any()):
        raise ValueError(f"mode={mode!r} has classes with no valid alternative labels to flip to")
    t = r * (mask.to(dtype=dtype) / counts.unsqueeze(-1)) + (1.0 - r) * eye
    return t


def corrupt_labels(
    y_clean: Tensor,
    mode: str = "symmetric",
    rate: float = 0.2,
    *,
    num_classes: int | None = None,
    coarse_of_fine: Sequence[int] | None = None,
    allowed_mask: Tensor | None = None,
    trans_matrix: Tensor | None = None,
    seed: int = 0,
) -> Tensor:
    """Return a NEW tensor ``y_noisy`` with labels corrupted according to ``mode``.

    ``y_clean`` is never modified in place. Use ``torch.Generator`` seeded with
    ``seed`` for all draws so runs are reproducible and independent of global RNG.
    """
    y = y_clean.detach().long().reshape(-1).clone().cpu()
    m = y.numel()
    if m == 0:
        return y.to(device=y_clean.device)
    k = int(num_classes) if num_classes is not None else (int(y.max().item()) + 1)
    if int(y.min().item()) < 0 or int(y.max().item()) >= k:
        raise ValueError(f"y_clean labels must lie in [0, {k}), got min={int(y.min())}, max={int(y.max())}")
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    if mode in ("mcr2_uniform",):
        r = float(rate)
        if not (0.0 <= r <= 1.0):
            raise ValueError(f"rate must lie in [0, 1], got {rate}")
        n_flip_idx = int(m * r)
        perm = torch.randperm(m, generator=gen)
        chosen = perm[:n_flip_idx]
        redraw = torch.randint(0, k, (n_flip_idx,), generator=gen)
        out = y.clone()
        out[chosen] = redraw
        return out.to(device=y_clean.device)

    t = build_transition_matrix(
        mode,
        k,
        rate=rate,
        coarse_of_fine=coarse_of_fine,
        allowed_mask=allowed_mask,
        trans_matrix=trans_matrix,
    )
    probs = t[y]
    drawn = torch.multinomial(probs, 1, replacement=True, generator=gen).squeeze(-1)
    return drawn.to(device=y_clean.device)
