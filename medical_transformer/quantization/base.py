from __future__ import annotations

from typing import Protocol, runtime_checkable

import torch


@runtime_checkable
class VectorQuantizer(Protocol):
    """
    Discrete bottleneck: continuous vector <-> codebook indices.

    ``encode`` / ``decode`` are the frozen teacher maps used in phase B.
    ``forward`` is the differentiable training path (straight-through estimator).
    """

    def encode(
        self,
        v: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Map ``v`` to integer indices. Shape: ``[..., d] -> [..., num_factors]``."""
        ...

    def decode(self, indices: torch.Tensor) -> torch.Tensor:
        """Assemble ``v_hat`` from indices. Shape: ``[..., num_factors] -> [..., d]``."""
        ...

    def forward(
        self,
        v: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(v_hat`` with straight-through grad, ``indices)``."""
        ...
