from __future__ import annotations

import torch
import torch.nn.functional as F


def index_counts(
    indices: torch.Tensor,
    codebook_size: int,
) -> torch.Tensor:
    """
    Histogram of codebook indices.

    ``indices`` is integer, any leading shape, last dim is the factor axis
    (or a scalar index if 0-d / no factor axis after flattening).

    Returns ``[num_factors, codebook_size]``. A single-factor index tensor of
    shape ``[...]`` (no trailing factor dim) is treated as one factor.
    """
    if codebook_size < 1:
        raise ValueError(f"codebook_size must be positive, got {codebook_size}")
    if indices.numel() == 0:
        raise ValueError("indices must be non-empty")

    flat = (
        indices.reshape(-1)
        if indices.dim() <= 1
        else indices.reshape(-1, indices.size(-1))
    )
    if flat.dim() == 1:
        flat = flat.unsqueeze(-1)
    num_factors = flat.size(-1)
    counts = torch.zeros(
        num_factors,
        codebook_size,
        dtype=torch.float64,
        device=indices.device,
    )
    for factor in range(num_factors):
        factor_idx = flat[:, factor].reshape(-1).to(dtype=torch.long)
        if torch.any(factor_idx < 0) or torch.any(factor_idx >= codebook_size):
            raise ValueError(
                f"index out of range for codebook_size={codebook_size}: "
                f"min={int(factor_idx.min())}, max={int(factor_idx.max())}"
            )
        counts[factor] = torch.bincount(factor_idx, minlength=codebook_size).to(
            dtype=torch.float64
        )
    return counts


def codebook_usage(counts: torch.Tensor, *, min_count: int = 1) -> torch.Tensor:
    """Fraction of codes with count >= ``min_count``. Shape ``[num_factors]``."""
    if min_count < 1:
        raise ValueError(f"min_count must be >= 1, got {min_count}")
    return (counts >= min_count).to(dtype=torch.float64).mean(dim=-1)


def dead_code_fraction(counts: torch.Tensor, *, min_count: int = 1) -> torch.Tensor:
    """Fraction of unused codes. Shape ``[num_factors]``."""
    return 1.0 - codebook_usage(counts, min_count=min_count)


def codebook_perplexity(counts: torch.Tensor) -> torch.Tensor:
    """
    ``exp(H(p))`` of the empirical index distribution per factor.

    Uniform use of all ``K`` codes yields perplexity ``K``.
    A collapsed book yields perplexity near 1.
    """
    totals = counts.sum(dim=-1, keepdim=True).clamp_min(1.0)
    probs = counts / totals
    log_probs = torch.where(probs > 0, probs.log(), torch.zeros_like(probs))
    entropy = -(probs * log_probs).sum(dim=-1)
    return torch.exp(entropy)


def reconstruction_mse(
    v: torch.Tensor,
    v_hat: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mean squared error over unmasked positions. ``v`` / ``v_hat`` share shape ``[..., d]``."""
    if v.shape != v_hat.shape:
        raise ValueError(
            f"shape mismatch: v={tuple(v.shape)} v_hat={tuple(v_hat.shape)}"
        )
    sq = (v - v_hat).pow(2).mean(dim=-1)
    return _masked_mean(sq, mask)


def cosine_similarity(
    v: torch.Tensor,
    v_hat: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mean cosine similarity over unmasked positions."""
    if v.shape != v_hat.shape:
        raise ValueError(
            f"shape mismatch: v={tuple(v.shape)} v_hat={tuple(v_hat.shape)}"
        )
    cos = F.cosine_similarity(v, v_hat, dim=-1)
    return _masked_mean(cos, mask)


def _masked_mean(values: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    if mask is None:
        return values.mean()
    if mask.shape != values.shape:
        raise ValueError(
            f"mask shape {tuple(mask.shape)} must match reduced values {tuple(values.shape)}"
        )
    weights = mask.to(dtype=values.dtype)
    denom = weights.sum().clamp_min(1.0)
    return (values * weights).sum() / denom
