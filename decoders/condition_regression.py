from __future__ import annotations

import torch
import torch.nn as nn

from medical_transformer.quantization.metrics_q import (
    cosine_similarity,
    reconstruction_mse,
)


class ConditionRegressionHead(nn.Module):
    """Map backbone hidden states to a condition vector in ``R^{d_model}``."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        self.d_model = d_model
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.proj(hidden)


def regression_vector_loss(
    predicted: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Masked MSE plus ``1 - cosine`` so Optuna only needs one loss weight."""
    if mask is not None and mask.to(dtype=torch.bool).sum() == 0:
        return predicted.new_zeros(())
    mse = reconstruction_mse(target, predicted, mask=mask)
    cosine = cosine_similarity(target, predicted, mask=mask)
    return mse + (1.0 - cosine)
