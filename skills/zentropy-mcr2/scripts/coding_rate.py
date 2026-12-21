"""Resolution-dependent coding rate, second moments, entropy, and effective dimension.

Conventions (shared by every module in this skill):
- ``z`` is a feature matrix of shape ``(d, m)``: ``d`` feature dimensions in rows and
  ``m`` samples in columns, matching ``Z`` in the zentropy-MCR2 proposal and
  ``W = X.T`` in the reference ``mcr2`` repository. Samples are columns, so a
  membership vector ``pi_v`` of shape ``(m,)`` scales columns via ``z * pi_v``
  (never form an ``m x m`` diagonal matrix).
- ``eps`` is the resolution ``epsilon`` itself (always strictly positive), so the
  regularization factor is ``a = d / eps**2`` and
  ``R = 0.5 * logdet(I + (d / eps**2) * Sigma)`` measured in natural-log units (nats,
  ``k_B = 1``). Beware: the upstream ``mcr2`` CLI ``--eps`` argument is ``eps**2``
  (its ``loss.py`` divides by ``self.eps`` directly); see ``references/bridge.md``.
- The node statistic is the uncentered weighted second moment
  ``Sigma_v = (1 / t_v) * Z * diag(pi_v) * Z.T`` with ``t_v = sum_i pi_v(i)``.
  Keeping this uncentered makes ``Sigma_v = sum_c p_{c|v} Sigma_c`` exact, which is
  required for concavity-based nonnegativity of coding-rate reduction.

Only PyTorch is imported; all functions support CPU/CUDA and autograd (Cholesky of
``I + a * Sigma`` is well-defined on SPD matrices whenever ``Sigma`` is PSD and
``eps`` is finite and positive, even when ``Sigma`` is rank-deficient).
"""

from __future__ import annotations

import torch

TINY_PROB = 1e-30


def entropy(prob: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Shannon entropy ``-sum p log p`` in nats with exact zeros.

    Values are nonnegative on nonnegative inputs and equal to ``0`` for delta
    distributions. Gradients pass through the active support ``prob > 0`` without
    ``nan`` terms at ``prob == 0`` (``torch.where`` masks both value and gradient).
    """
    logp = torch.log(prob.clamp_min(TINY_PROB))
    return torch.where(prob > 0, -prob * logp, torch.zeros_like(prob)).sum(dim)


def normalize_columns(z: torch.Tensor, eps_norm: float = 1e-12) -> torch.Tensor:
    """Return ``z`` with every column scaled to unit Euclidean norm (L2 norm).

    Columns of ``z`` of shape ``(d, m)`` are samples. Near-zero columns are mapped
    to the zero vector rather than producing ``inf`` or ``nan``.
    """
    if z.ndim != 2:
        raise ValueError(f"z must be 2D of shape (d, m), got {tuple(z.shape)}")
    norm = z.norm(p=2, dim=0, keepdim=True).clamp_min(eps_norm)
    return z / norm


def weighted_second_moments(
    z: torch.Tensor,
    weights: torch.Tensor,
    t_min: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched uncentered second moments ``Sigma_b = (1/t_b) sum_i w_{b,i} z_{:,i} z_{:,i}^T``.

    Args:
        z: Feature matrix of shape ``(d, m)``.
        weights: Nonnegative sample weights of shape ``(B, m)``. A 1D tensor of
            shape ``(m,)`` is accepted and promoted to batch size ``1``.
        t_min: Positive floor for ``t_b = sum_i w_{b,i}`` in the denominator.

    Returns:
        ``(t, sigma)`` where ``t`` has shape ``(B,)`` (unclamped masses) and
        ``sigma`` has shape ``(B, d, d)`` (symmetrized, computed with ``t.clamp_min(t_min)``).
    """
    if z.ndim != 2:
        raise ValueError(f"z must have shape (d, m), got {tuple(z.shape)}")
    if weights.ndim == 1:
        weights = weights.unsqueeze(0)
    if weights.ndim != 2 or weights.shape[-1] != z.shape[1]:
        raise ValueError(
            f"weights must have shape (B, {z.shape[1]}), got {tuple(weights.shape)}"
        )
    w = weights.to(dtype=z.dtype, device=z.device)
    t = w.sum(dim=-1)
    t_safe = t.clamp_min(t_min)
    # (B, d, m) @ (m, d) -> (B, d, d); never builds an m x m matrix.
    m1 = (z.unsqueeze(0) * w.unsqueeze(1)) @ z.T
    sigma = m1 / t_safe.view(-1, 1, 1)
    sigma = 0.5 * (sigma + sigma.transpose(-1, -2))
    return t, sigma


def coding_rate_from_covariance(sigma: torch.Tensor, eps: float) -> torch.Tensor:
    """Compute ``0.5 * logdet(I + (d/eps**2) * Sigma)`` for ``sigma`` (..., d, d).

    Uses batched Cholesky factorization ``A = L L^T``, for which
    ``0.5 * logdet(A) = sum_i log(L_{ii})``. Returns values in nats with shape
    ``sigma.shape[:-2]``.
    """
    eps_f = float(eps)
    if not eps_f > 0.0:
        raise ValueError(f"eps must be strictly positive, got {eps}")
    if sigma.shape[-1] != sigma.shape[-2]:
        raise ValueError(f"sigma must be square in its last two dims, got {tuple(sigma.shape)}")
    d = sigma.shape[-1]
    eye = torch.eye(d, dtype=sigma.dtype, device=sigma.device)
    chol = torch.linalg.cholesky(eye + (d / (eps_f**2)) * sigma)
    diag = torch.diagonal(chol, dim1=-2, dim2=-1)
    return diag.log().sum(dim=-1)


def coding_rates(
    z: torch.Tensor,
    weights: torch.Tensor,
    eps: float,
    t_min: float = 1e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute coding rate ``R_b`` and mass ``t_b`` for each row of ``weights``.

    Rows whose total mass ``t_b <= t_min`` are treated as empty and assigned
    ``R_b = 0`` explicitly (so ``P_b * R_b = 0`` cleanly). Returns ``(rates, t)``
    with shapes ``(B,)`` and ``(B,)``.
    """
    t, sigma = weighted_second_moments(z, weights, t_min=t_min)
    raw_rates = coding_rate_from_covariance(sigma, eps)
    rates = torch.where(t > t_min, raw_rates, torch.zeros_like(raw_rates))
    return rates, t


def effective_dimension(sigma: torch.Tensor, eps: float) -> torch.Tensor:
    """Effective dimension ``d_eff(eps) = dR / d ln(1/eps)`` of covariance ``Sigma``.

    With ``u = ln(1/eps)`` and eigenvalues ``lambda_j >= 0`` of ``Sigma`` (with
    ``a = d / eps**2 = d * exp(2u)`` and ``da/du = 2a``):
        ``dR/du = sum_j (a * lambda_j) / (1 + a * lambda_j)``.
    Ranges from ``0`` as ``eps -> inf`` to ``rank(Sigma)`` as ``eps -> 0``. Returns
    a tensor of shape ``sigma.shape[:-2]``.
    """
    eps_f = float(eps)
    if not eps_f > 0.0:
        raise ValueError(f"eps must be strictly positive, got {eps}")
    d = sigma.shape[-1]
    lam = torch.linalg.eigvalsh(sigma).clamp_min(0.0)
    a = d / (eps_f**2)
    return (a * lam / (1.0 + a * lam)).sum(dim=-1)
