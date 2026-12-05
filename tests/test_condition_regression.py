from __future__ import annotations

import torch

from decoders.condition_regression import (
    ConditionRegressionHead,
    regression_vector_loss,
)


def test_regression_head_preserves_shape_and_has_grad() -> None:
    head = ConditionRegressionHead(d_model=8)
    hidden = torch.randn(2, 3, 8, requires_grad=True)
    predicted = head(hidden)
    assert predicted.shape == hidden.shape
    predicted.sum().backward()
    assert hidden.grad is not None


def test_regression_vector_loss_skips_empty_mask() -> None:
    predicted = torch.randn(2, 3, 4, requires_grad=True)
    target = torch.randn(2, 3, 4)
    mask = torch.zeros(2, 3, dtype=torch.bool)
    loss = regression_vector_loss(predicted, target, mask=mask)
    assert float(loss) == 0.0
