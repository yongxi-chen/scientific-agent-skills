"""Synthetic subspace hierarchies and the orthogonal balanced closed-form benchmark.

Generators never touch PyTorch's global RNG state: they always use a local
``torch.Generator`` seeded from ``seed`` (an unseeded private generator is used
when ``seed=None``). Features are returned as ``z`` of shape ``(d, m)`` so columns
are samples, matching ``coding_rate.py`` and ``hierarchy.py``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import torch
from torch import Tensor

from hierarchy import TreeNode, build_label_tree, make_flat_tree


def _local_gen(seed: int | None) -> torch.Generator:
    g = torch.Generator(device="cpu")
    if seed is not None:
        g.manual_seed(int(seed))
    return g


def orthonormal_basis(
    dim: int,
    rank: int,
    *,
    seed: int | None = None,
    generator: torch.Generator | None = None,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str | None = None,
) -> Tensor:
    """Orthonormal columns ``U`` of shape ``(dim, rank)`` via QR of a Gaussian matrix."""
    if rank < 1 or dim < rank:
        raise ValueError(f"require 1 <= rank <= dim, got rank={rank}, dim={dim}")
    gen = generator if generator is not None else _local_gen(seed)
    a = torch.randn(dim, rank, generator=gen, dtype=torch.float64)
    q, _ = torch.linalg.qr(a, mode="reduced")
    return q.to(dtype=dtype, device=device)


@dataclass
class NestedHierarchy:
    """Nested subspace geometry.

    Coarse bases ``U_c`` have shape ``(ambient_dim, coarse_rank)`` (mutually
    orthogonal subspaces when ``orthogonal_coarse=True``, which requires
    ``num_coarse * coarse_rank <= ambient_dim``). Each fine subspace ``l`` has
    ambient basis ``fine_bases[l] = U_c @ E_f[l]`` strictly inside ``span(U_c)``
    of dimension ``fine_rank``. Sampling also spreads variance along
    ``E_perp[l]`` (the orthogonal complement of ``E_f[l]`` inside ``R^{coarse_rank}``)
    with scale ``parent_spread`` so the parent coarse subspace has intrinsic
    dimension ``coarse_rank`` while a fine leaf concentrates along ``fine_rank``
    directions.
    """

    coarse_bases: list[Tensor]
    fine_bases: list[Tensor]
    fine_e_bases: list[Tensor]
    fine_eperp_bases: list[Tensor]
    fine_coarse: list[int]  # coarse index c of fine position l
    fine_labels: list[int]  # fine label value for fine position l
    ambient_dim: int
    coarse_rank: int
    fine_rank: int

    @property
    def num_coarse(self) -> int:
        return len(self.coarse_bases)

    @property
    def num_fine_positions(self) -> int:
        return len(self.fine_bases)

    def groups(self) -> list[list[int]]:
        """Fine label lists per coarse group, ordered by coarse index ``0..num_coarse-1``."""
        out: list[list[int]] = []
        for c in range(self.num_coarse):
            out.append(
                [
                    self.fine_labels[l]
                    for l in range(self.num_fine_positions)
                    if self.fine_coarse[l] == c
                ]
            )
        return out

    def make_label_tree(self, root_name: str = "root") -> TreeNode:
        """Two-level ``build_label_tree`` whose leaf ``.label`` values are ``fine_labels``."""
        return build_label_tree(self.groups(), root_name=root_name)

    def sample(
        self,
        samples_per_fine: int | Sequence[int],
        *,
        fine_scale: float = 1.5,
        parent_spread: float = 0.35,
        noise_std: float = 0.05,
        coarse_means: Tensor | None = None,
        seed: int = 0,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Draw samples from the nested hierarchy as ``(z, y_fine, y_coarse)``.

        Returns ``z`` of shape ``(d, m)`` (columns are samples), ``y_fine`` of
        shape ``(m,)`` containing fine label values from ``self.fine_labels``,
        and ``y_coarse`` of shape ``(m,)`` containing coarse indices ``0..num_coarse-1``.
        Distribution of fine leaf ``l`` has covariance (in local coordinates of
        ``U_c``) ``fine_scale**2 * E_f E_f^T + parent_spread**2 * E_perp E_perp^T``
        plus ambient isotropic variance ``noise_std**2``.
        """
        dev = torch.device(device) if device is not None else self.coarse_bases[0].device
        dt = dtype if dtype is not None else self.coarse_bases[0].dtype
        L = self.num_fine_positions
        if isinstance(samples_per_fine, int):
            ns = [int(samples_per_fine)] * L
        else:
            ns = [int(v) for v in samples_per_fine]
        if len(ns) != L or any(v < 1 for v in ns):
            raise ValueError(
                f"samples_per_fine must give >= 1 samples for each of {L} fine subspaces, got {samples_per_fine}"
            )
        gen = _local_gen(seed)
        u_c_dt = [u.to(dtype=dt, device=dev) for u in self.coarse_bases]
        xs: list[Tensor] = []
        yfs: list[Tensor] = []
        ycs: list[Tensor] = []
        r_f = self.fine_rank
        r_c = self.coarse_rank
        d = self.ambient_dim
        for l in range(L):
            c = self.fine_coarse[l]
            n = ns[l]
            ef = self.fine_e_bases[l].to(dtype=dt, device=dev)
            ep = self.fine_eperp_bases[l].to(dtype=dt, device=dev)
            w_fine = fine_scale * torch.randn(r_f, n, generator=gen, dtype=dt).to(dev)
            w = ef @ w_fine
            if r_c > r_f and parent_spread != 0.0:
                w_perp = parent_spread * torch.randn(r_c - r_f, n, generator=gen, dtype=dt).to(dev)
                w = w + ep @ w_perp
            x = u_c_dt[c] @ w  # (d, n)
            if coarse_means is not None:
                mu = coarse_means[c].to(dtype=dt, device=dev).reshape(d, 1)
                x = x + mu
            if noise_std != 0.0:
                x = x + noise_std * torch.randn(d, n, generator=gen, dtype=dt).to(dev)
            xs.append(x)
            lab_val = int(self.fine_labels[l])
            yfs.append(torch.full((n,), lab_val, dtype=torch.long, device=dev))
            ycs.append(torch.full((n,), c, dtype=torch.long, device=dev))

        z = torch.cat(xs, dim=1)
        y_fine = torch.cat(yfs, dim=0)
        y_coarse = torch.cat(ycs, dim=0)
        perm = torch.randperm(z.shape[1], generator=gen).to(dev)
        return z[:, perm], y_fine[perm], y_coarse[perm]


def make_nested_subspaces(
    num_coarse: int = 4,
    num_fine_per_coarse: int = 2,
    coarse_rank: int = 4,
    fine_rank: int = 2,
    ambient_dim: int = 32,
    *,
    seed: int = 123,
    fine_labels: Sequence[int] | None = None,
    orthogonal_coarse: bool = True,
    dtype: torch.dtype = torch.float64,
) -> NestedHierarchy:
    """Build a nested subspace hierarchy with exact nesting ``Uf_{c,b} in span(U_c)``.

    Args:
        num_coarse: Number of coarse subspaces ``B_0``.
        num_fine_per_coarse: Number of fine subspaces inside each coarse subspace ``B_1``.
        coarse_rank: Intrinsic dimension ``r_c`` of each coarse subspace.
        fine_rank: Intrinsic dimension ``r_f`` of each fine subspace (``<= coarse_rank``).
        ambient_dim: Ambient dimension ``d_x``.
        seed: Local seed for basis generation.
        fine_labels: Optional explicit fine label values (length ``B_0 * B_1``) in
            leaf order ``l = c * B_1 + b``; defaults to ``0..B_0*B_1-1``.
        orthogonal_coarse: When True (and ``num_coarse * coarse_rank <= ambient_dim``),
            coarse subspaces are pairwise mutually orthogonal. When False (or when
            they cannot fit orthogonally and you explicitly set False), coarse bases
            are drawn independently.
    """
    b0, b1 = int(num_coarse), int(num_fine_per_coarse)
    rc, rf, d = int(coarse_rank), int(fine_rank), int(ambient_dim)
    if b0 < 1 or b1 < 1:
        raise ValueError("num_coarse and num_fine_per_coarse must be >= 1")
    if not (1 <= rf <= rc):
        raise ValueError(f"require 1 <= fine_rank <= coarse_rank, got fine_rank={rf}, coarse_rank={rc}")
    if orthogonal_coarse and b0 * rc > d:
        raise ValueError(
            f"cannot place {b0} pairwise orthogonal coarse subspaces of rank {rc} in ambient dim {d} "
            f"(need {b0 * rc} <= {d}); increase ambient_dim or set orthogonal_coarse=False"
        )
    if d < 1:
        raise ValueError("ambient_dim must be >= 1")

    total_l = b0 * b1
    labs = [int(v) for v in fine_labels] if fine_labels is not None else list(range(total_l))
    if len(labs) != total_l:
        raise ValueError(f"fine_labels must have length {total_l}, got {len(labs)}")
    if len(set(labs)) != total_l or any(v < 0 for v in labs):
        raise ValueError("fine_labels must be unique nonnegative integers")

    gen = _local_gen(seed)
    coarse_bases: list[Tensor] = []
    if orthogonal_coarse:
        qall = orthonormal_basis(d, b0 * rc, generator=gen, dtype=dtype)
        for c in range(b0):
            coarse_bases.append(qall[:, c * rc : (c + 1) * rc].contiguous())
    else:
        for c in range(b0):
            coarse_bases.append(orthonormal_basis(d, rc, generator=gen, dtype=dtype))

    fine_bases: list[Tensor] = []
    fine_e: list[Tensor] = []
    fine_ep: list[Tensor] = []
    fine_coarse: list[int] = []
    fine_labs: list[int] = []
    pos = 0
    for c in range(b0):
        uc_dt = coarse_bases[c]
        for _ in range(b1):
            qfull = orthonormal_basis(rc, rc, generator=gen, dtype=torch.float64)
            ef_use = qfull[:, :rf].to(dtype=dtype)
            ep_use = qfull[:, rf:].to(dtype=dtype)
            fine_e.append(ef_use)
            fine_ep.append(ep_use)
            fine_bases.append((uc_dt @ ef_use).contiguous())
            fine_coarse.append(c)
            fine_labs.append(labs[pos])
            pos += 1

    return NestedHierarchy(
        coarse_bases=coarse_bases,
        fine_bases=fine_bases,
        fine_e_bases=fine_e,
        fine_eperp_bases=fine_ep,
        fine_coarse=fine_coarse,
        fine_labels=fine_labs,
        ambient_dim=d,
        coarse_rank=rc,
        fine_rank=rf,
    )


@dataclass
class OrthogonalBenchmark:
    """Data and tree for the balanced mutually orthogonal subspace benchmark."""

    z: Tensor  # (d, m) sampled Gaussian features in exact covariance Sigma_k
    y: Tensor  # (m,) balanced labels 0..K-1
    sigmas: Tensor  # (K, d, d) exact Sigma_k = s U_k U_k^T + bg I
    sigma_root: Tensor  # (d, d) exact mean Sigma = (1/K) sum_k Sigma_k
    root: TreeNode
    cond: dict[TreeNode, Tensor]  # {root: one_hot(y, K)} hard leaf assignments


def make_orthogonal_benchmark(
    num_subspaces: int = 4,
    rank: int = 3,
    ambient_dim: int = 16,
    variance: float = 2.0,
    background: float = 0.05,
    samples_per_subspace: int = 400,
    *,
    seed: int = 7,
    dtype: torch.dtype = torch.float64,
) -> OrthogonalBenchmark:
    """Sample balanced points on mutually orthogonal isotropic subspaces.

    Each class ``k`` is drawn from ``N(0, s * U_k U_k^T + bg * I_d)`` with pairwise
    orthogonal ``U_k`` (``U_a^T U_b = 0`` for ``a != b``, each ``U_k`` of size
    ``(ambient_dim, rank)`` and ``K*rank <= ambient_dim``). All classes have
    exactly ``samples_per_subspace`` points so ``P_l = 1/K`` under hard one-hot
    leaf assignment ``cond[root] = one_hot(y, K)``.
    """
    k_count = int(num_subspaces)
    r = int(rank)
    d = int(ambient_dim)
    n = int(samples_per_subspace)
    if k_count < 1 or r < 1 or n < 1:
        raise ValueError("num_subspaces, rank, samples_per_subspace must be >= 1")
    if k_count * r > d:
        raise ValueError(f"need num_subspaces * rank <= ambient_dim ({k_count * r} > {d})")
    if variance < 0 or background < 0:
        raise ValueError("variance and background must be nonnegative")

    uall = orthonormal_basis(d, k_count * r, seed=seed, dtype=torch.float64)
    sigmas_list: list[Tensor] = []
    xs: list[Tensor] = []
    ys: list[Tensor] = []
    gen = _local_gen(seed + 1)
    for k in range(k_count):
        uk = uall[:, k * r : (k + 1) * r].contiguous()
        sig = variance * (uk @ uk.T) + background * torch.eye(d, dtype=torch.float64)
        sigmas_list.append(sig)
        # Factor directly as [sqrt(s) U_k, sqrt(bg) I_d] so singular Sigma_k is exact.
        fac = torch.cat(
            [
                math.sqrt(variance) * uk,
                math.sqrt(background) * torch.eye(d, dtype=torch.float64),
            ],
            dim=1,
        )
        draw = fac @ torch.randn(r + d, n, generator=gen, dtype=torch.float64)
        xs.append(draw)
        ys.append(torch.full((n,), k, dtype=torch.long))

    z_all = torch.cat(xs, dim=1).to(dtype=dtype)
    y_all = torch.cat(ys, dim=0)
    perm = torch.randperm(z_all.shape[1], generator=gen).to(z_all.device)
    z_shuf = z_all[:, perm]
    y_shuf = y_all[perm]

    sig_t = torch.stack(sigmas_list, dim=0).to(dtype=dtype)
    sig_root = sig_t.mean(dim=0)
    root = make_flat_tree(k_count)
    cond = {root: torch.nn.functional.one_hot(y_shuf, num_classes=k_count).to(dtype=dtype)}
    return OrthogonalBenchmark(
        z=z_shuf,
        y=y_shuf,
        sigmas=sig_t,
        sigma_root=sig_root,
        root=root,
        cond=cond,
    )


@dataclass
class AffineNestedGeometry:
    """Generator holding fixed subspace bases and fine mean rays for ``make_affine_nested``."""

    coarse_bases: list[Tensor]  # B0 orthonormal matrices (d, coarse_rank)
    fine_e: dict[int, Tensor]  # fine label -> (coarse_rank, fine_rank) basis inside coarse
    fine_ep: dict[int, Tensor]  # fine label -> (coarse_rank, coarse_rank - fine_rank) complement
    mean_rays: Tensor  # (d, K_fine_total) orthonormal mean directions orthogonal to all coarse subspaces
    groups: list[list[int]]  # groups[c] = list of fine labels (0..Kf-1 permuted among groups)
    coarse_of_fine: list[int]  # length K_fine_total mapping fine label -> coarse group index
    ambient_dim: int

    def sample(
        self,
        samples_per_fine: int,
        *,
        mean_scale: float = 5.0,
        fine_scale: float = 0.8,
        parent_spread: float = 0.2,
        noise_std: float = 0.03,
        seed: int = 0,
        dtype: torch.dtype = torch.float32,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Sample balanced fine classes: ``x = U_c (Ef w_f + Ep w_p) + mean_scale * mu_{fl} + noise``.

        Returns ``(x, y_fine, y_coarse)`` with ``x`` of shape ``(m, ambient_dim)``
        (rows = samples), ``y_fine`` in ``0..Kf-1``, ``y_coarse`` in ``0..B0-1``.
        """
        n = int(samples_per_fine)
        b0 = len(self.groups)
        kf_total = len(self.coarse_of_fine)
        if n < 1 or b0 < 1 or kf_total < 1:
            raise ValueError("samples_per_fine, coarse count, and fine count must be positive")
        g = _local_gen(seed)
        dt = dtype
        d = self.ambient_dim
        # Fine label fl belongs to group c where groups[c] contains fl. Sample in fine label order 0..Kf-1
        # so y_fine is uniform over fine labels.
        xs: list[Tensor] = []
        yfs: list[Tensor] = []
        ycs: list[Tensor] = []
        mu = self.mean_rays.to(dtype=dt)
        for fl in range(kf_total):
            c = int(self.coarse_of_fine[fl])
            uc = self.coarse_bases[c].to(dtype=dt)
            ef = self.fine_e[fl].to(dtype=dt)
            ep = self.fine_ep[fl].to(dtype=dt)
            w_f = fine_scale * torch.randn(self.fine_e[fl].shape[1], n, generator=g, dtype=dt)
            part1 = ef @ w_f
            n_ep = ep.shape[1]
            if n_ep > 0 and parent_spread != 0.0:
                w_p = parent_spread * torch.randn(n_ep, n, generator=g, dtype=dt)
                local = part1 + ep @ w_p
            else:
                local = part1
            x = uc @ local + mean_scale * mu[:, fl].unsqueeze(-1) + noise_std * torch.randn(d, n, generator=g, dtype=dt)
            xs.append(x.T.contiguous())
            yfs.append(torch.full((n,), fl, dtype=torch.long))
            ycs.append(torch.full((n,), c, dtype=torch.long))
        x_all = torch.cat(xs, dim=0)
        yf = torch.cat(yfs, dim=0)
        yc = torch.cat(ycs, dim=0)
        perm = torch.randperm(x_all.shape[0], generator=g)
        return x_all[perm], yf[perm], yc[perm]


def make_affine_nested(
    num_coarse: int = 4,
    num_fine_per_coarse: int = 3,
    coarse_rank: int = 4,
    fine_rank: int = 2,
    ambient_dim: int = 40,
    *,
    fine_label_order: Sequence[int] | None = None,
    seed: int = 123,
    dtype: torch.dtype = torch.float32,
) -> AffineNestedGeometry:
    """Construct translated (affine) nested subspace geometry with distinct mean rays.

    - ``num_coarse`` mutually orthogonal ``coarse_rank``-dimensional subspaces
      ``U_c`` inside ``R^{ambient_dim}``.
    - Each fine class ``fl`` in coarse group ``c`` draws around a distinct mean
      ``mean_scale * mu_fl`` where ``mu_fl`` is a unit vector on a dedicated
      orthonormal ray orthogonal to ALL coarse subspaces. Its subspace component
      has variance ``fine_scale**2`` along a random ``fine_rank``-dimensional
      plane ``Ef`` inside ``U_c`` and variance ``parent_spread**2`` on the
      remaining ``coarse_rank - fine_rank`` directions ``Ep`` of ``U_c``.
    - Fine labels are ``0..num_coarse*num_fine_per_coarse - 1``; by default they
      are dealt in a non-contiguous permuted order across coarse groups (if
      ``fine_label_order`` is not supplied, labels are permuted deterministically
      by ``seed``) so group membership is non-trivial and tested explicitly.
    """
    b0, b1 = int(num_coarse), int(num_fine_per_coarse)
    rc, rf, d = int(coarse_rank), int(fine_rank), int(ambient_dim)
    kf = b0 * b1
    need_for_coarse_and_means = b0 * rc + kf
    if not (1 <= rf <= rc):
        raise ValueError(f"require 1 <= fine_rank <= coarse_rank, got fine_rank={rf}, coarse_rank={rc}")
    if b0 < 1 or b1 < 1:
        raise ValueError("num_coarse and num_fine_per_coarse must be >= 1")
    if d < need_for_coarse_and_means:
        raise ValueError(
            f"ambient_dim={d} is too small for {b0} orthogonal coarse subspaces of rank {rc} "
            f"plus {kf} orthogonal mean rays; need ambient_dim >= {need_for_coarse_and_means}"
        )

    total_q = b0 * rc + kf
    qall = orthonormal_basis(d, total_q, seed=seed, dtype=torch.float64).to(dtype=dtype)
    coarse_bases = [qall[:, c * rc : (c + 1) * rc].contiguous() for c in range(b0)]
    mean_rays = qall[:, b0 * rc : b0 * rc + kf].contiguous()

    gen = _local_gen(seed + 1009)
    # Default label assignment: fixed meaningful permutation (deterministic non-contiguous groups).
    # Labels 0..Kf-1 assigned by permuting positions so groups mix fine IDs.
    perm_labels = torch.randperm(kf, generator=gen).tolist() if fine_label_order is None else [int(v) for v in fine_label_order]
    if len(perm_labels) != kf or sorted(perm_labels) != list(range(kf)):
        raise ValueError(f"fine_label_order must be a permutation of 0..{kf - 1}, got {perm_labels}")

    groups: list[list[int]] = [[] for _ in range(b0)]
    coarse_of_fine = [0] * kf
    fine_e: dict[int, Tensor] = {}
    fine_ep: dict[int, Tensor] = {}
    pos = 0
    for c in range(b0):
        for _ in range(b1):
            fl = perm_labels[pos]
            pos += 1
            qr4, _ = torch.linalg.qr(torch.randn(rc, rc, generator=gen, dtype=torch.float64))
            qr4 = qr4.to(dtype=dtype)
            groups[c].append(fl)
            coarse_of_fine[fl] = c
            fine_e[fl] = qr4[:, :rf].contiguous()
            fine_ep[fl] = qr4[:, rf:].contiguous()

    # Sort fine labels within each group for canonical ordering.
    groups = [sorted(g) for g in groups]
    return AffineNestedGeometry(
        coarse_bases=coarse_bases,
        fine_e=fine_e,
        fine_ep=fine_ep,
        mean_rays=mean_rays,
        groups=groups,
        coarse_of_fine=coarse_of_fine,
        ambient_dim=d,
    )


def orthogonal_balanced_closed_form(
    num_subspaces: int,
    rank: int,
    ambient_dim: int,
    variance: float,
    background: float,
    eps: float,
) -> dict[str, float]:
    """Closed-form coding rates and gains for the balanced orthogonal benchmark.

    With ``Sigma_k = s * P_k + bg * I_d`` (rank-``r`` projector ``P_k = U_k U_k^T``),
    ``Sigma_root = (s/K) * P_all + bg * I_d`` where ``P_all`` has rank ``K*r``
    (requires ``K*r <= d`` and ``P_a P_b = 0``). Hence eigenvalues are:
    - leaf ``k``: ``s + bg`` with multiplicity ``r`` and ``bg`` with multiplicity ``d - r``;
    - root: ``s/K + bg`` with multiplicity ``K*r`` and ``bg`` with multiplicity ``d - K*r``.
    With balanced hard one-hot membership (``P_l = 1/K``), ``sum_l P_l R_l = R_leaf``
    and ``sum_{v in int} P_v Lambda_v = log(K)`` (for ``label_cost`` ``"hard"`` or
    ``"soft"``, which coincide on deterministic assignments).
    """
    k_count = int(num_subspaces)
    r = int(rank)
    d = int(ambient_dim)
    if k_count < 1 or r < 1 or k_count * r > d:
        raise ValueError("require K >= 1, r >= 1, and K*r <= ambient_dim")
    if variance < 0 or background < 0 or eps <= 0:
        raise ValueError("variance, background >= 0 and eps > 0 required")
    a = d / (float(eps) ** 2)
    log_leaf = math.log(1.0 + a * (variance + background))
    log_bg_leaf = math.log(1.0 + a * background)
    r_leaf = 0.5 * (r * log_leaf + (d - r) * log_bg_leaf)
    log_root_top = math.log(1.0 + a * (variance / k_count + background))
    log_bg_root = math.log(1.0 + a * background)
    r_root = 0.5 * (k_count * r * log_root_top + (d - k_count * r) * log_bg_root)
    h_leaves = math.log(float(k_count)) if k_count > 1 else 0.0
    code_hard = h_leaves + r_leaf
    code_none = r_leaf
    # Closed-form d_eff(root, eps): sum over eigenvalues lam of a*lam/(1+a*lam).
    e1 = a * (variance / k_count + background)
    e2 = a * background
    deff_root = k_count * r * e1 / (1.0 + e1) + (d - k_count * r) * e2 / (1.0 + e2)
    return {
        "r_root": r_root,
        "r_leaf": r_leaf,
        "label_entropy": h_leaves,
        "code_length_hard": code_hard,
        "gain_hard": r_root - code_hard,
        "code_length_none": code_none,
        "gain_none": r_root - code_none,
        "d_eff_root": deff_root,
    }
