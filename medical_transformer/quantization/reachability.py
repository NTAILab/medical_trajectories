from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F

from medical_transformer.quantization.base import VectorQuantizer


def enumerate_joint_condition_ids(
    cardinalities: Sequence[int],
    *,
    feature_offsets: Sequence[int] | None = None,
    device: torch.device | None = None,
    max_states: int = 100_000,
) -> torch.Tensor:
    """Enumerate valid joint states, excluding each feature's PAD class."""
    if not cardinalities or any(cardinality < 2 for cardinality in cardinalities):
        raise ValueError("cardinalities must include PAD and be >= 2 per feature")
    valid_sizes = [cardinality - 1 for cardinality in cardinalities]
    n_states = math.prod(valid_sizes)
    if n_states > max_states:
        raise ValueError(
            f"joint condition space has {n_states} states, exceeding "
            f"max_states={max_states}"
        )
    if feature_offsets is not None and len(feature_offsets) != len(cardinalities):
        raise ValueError("feature_offsets must match cardinalities")
    states = torch.tensor(
        list(itertools.product(*(range(size) for size in valid_sizes))),
        dtype=torch.long,
        device=device,
    )
    if feature_offsets is not None:
        states = states + torch.tensor(feature_offsets, device=device)
    return states


def enumerate_decode_lattice(
    quantizer: VectorQuantizer,
    *,
    codebook_size: int,
    num_factors: int,
    max_combinations: int = 100_000,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Enumerate a small quantizer lattice for diagnostic experiments."""
    n_combinations = codebook_size**num_factors
    if n_combinations > max_combinations:
        raise ValueError(
            f"decode lattice has {n_combinations} combinations, exceeding "
            f"max_combinations={max_combinations}"
        )
    if device is None:
        codebooks = getattr(quantizer, "codebooks", None)
        device = codebooks.device if torch.is_tensor(codebooks) else torch.device("cpu")
    indices = torch.tensor(
        list(itertools.product(range(codebook_size), repeat=num_factors)),
        dtype=torch.long,
        device=device,
    )
    with torch.no_grad():
        decoded = quantizer.decode(indices)
    return indices, decoded


def evaluate_discrete_state_coverage(
    quantizer: VectorQuantizer,
    target_embeddings: torch.Tensor,
    *,
    codebook_size: int,
    num_factors: int,
    cosine_thresholds: Sequence[float] = (0.90, 0.95, 0.99),
    max_combinations: int = 100_000,
) -> dict[str, Any]:
    """Measure how well any small-lattice composition can cover target states."""
    if target_embeddings.ndim != 2:
        raise ValueError(
            "target_embeddings must have shape [n_states, dim], "
            f"got {tuple(target_embeddings.shape)}"
        )
    if target_embeddings.size(0) == 0:
        raise ValueError("target_embeddings must be non-empty")
    for threshold in cosine_thresholds:
        if not -1.0 <= threshold <= 1.0:
            raise ValueError(f"cosine threshold must be in [-1, 1], got {threshold}")

    lattice_indices, decoded = enumerate_decode_lattice(
        quantizer,
        codebook_size=codebook_size,
        num_factors=num_factors,
        max_combinations=max_combinations,
        device=target_embeddings.device,
    )
    targets = target_embeddings.detach()
    decoded = decoded.to(device=targets.device, dtype=targets.dtype)
    distances = torch.cdist(targets, decoded)
    nearest_distance, nearest_position = distances.min(dim=1)
    target_norm = targets.norm(dim=-1).clamp_min(1e-8)
    nearest_relative_l2 = nearest_distance / target_norm

    normalized_targets = F.normalize(targets, dim=-1)
    normalized_decoded = F.normalize(decoded, dim=-1)
    cosine_matrix = normalized_targets @ normalized_decoded.T
    best_cosine, best_cosine_position = cosine_matrix.max(dim=1)

    unique_decoded = torch.unique(decoded.detach().cpu(), dim=0)
    report: dict[str, Any] = {
        "n_states": int(targets.size(0)),
        "n_combinations": int(lattice_indices.size(0)),
        "n_unique_decoded": int(unique_decoded.size(0)),
        "collision_fraction": float(
            1.0 - unique_decoded.size(0) / lattice_indices.size(0)
        ),
        "nearest_l2_mean": float(nearest_distance.mean()),
        "nearest_l2_max": float(nearest_distance.max()),
        "nearest_relative_l2_mean": float(nearest_relative_l2.mean()),
        "nearest_relative_l2_max": float(nearest_relative_l2.max()),
        "best_cosine_mean": float(best_cosine.mean()),
        "best_cosine_min": float(best_cosine.min()),
        "nearest_indices": lattice_indices[nearest_position].detach().cpu().tolist(),
        "best_cosine_indices": lattice_indices[best_cosine_position]
        .detach()
        .cpu()
        .tolist(),
    }
    report["cosine_coverage"] = {
        f"{threshold:.3f}": float((best_cosine >= threshold).float().mean())
        for threshold in cosine_thresholds
    }
    report["capacity_bits"] = float(num_factors * math.log2(codebook_size))
    return report
