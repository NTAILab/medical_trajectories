from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

IndexPredictionMode = Literal["parallel", "ar_depth"]


def depth_loss_weights(
    num_codebooks: int, device: torch.device | None = None
) -> torch.Tensor:
    """Coarse books weigh more: ``w_j = (D - j)`` normalized to mean 1."""
    if num_codebooks < 1:
        raise ValueError(f"num_codebooks must be >= 1, got {num_codebooks}")
    raw = torch.arange(num_codebooks, 0, -1, dtype=torch.float32, device=device)
    return raw * (num_codebooks / raw.sum())


class IndexPredictionHeads(nn.Module):
    """
    Predict RVQ/PQ/FSQ factor indices from backbone hidden states.

    ``parallel``: independent softmax per factor.
    ``ar_depth``: factor j sees the original hidden state fused with brick j-1
    (teacher indices on train if provided, else argmax).
    """

    def __init__(
        self,
        d_model: int,
        codebook_size: int,
        num_codebooks: int,
        *,
        mode: IndexPredictionMode = "ar_depth",
        brick_dim: int | None = None,
        hidden_dim: int | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if d_model <= 0:
            raise ValueError(f"d_model must be positive, got {d_model}")
        if codebook_size < 2:
            raise ValueError(f"codebook_size must be >= 2, got {codebook_size}")
        if num_codebooks < 1:
            raise ValueError(f"num_codebooks must be >= 1, got {num_codebooks}")
        if mode not in ("parallel", "ar_depth"):
            raise ValueError(f"unknown index prediction mode: {mode}")

        hidden_dim = hidden_dim or d_model
        brick_dim = brick_dim or d_model
        self.d_model = d_model
        self.brick_dim = brick_dim
        self.codebook_size = codebook_size
        self.num_codebooks = num_codebooks
        self.mode = mode

        self.trunk = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.heads = nn.ModuleList(
            [nn.Linear(hidden_dim, codebook_size) for _ in range(num_codebooks)]
        )
        if mode == "ar_depth" and num_codebooks > 1:
            self.fuse = nn.Linear(d_model + brick_dim, d_model)
        else:
            self.fuse = None

    def forward(
        self,
        hidden: torch.Tensor,
        *,
        teacher_indices: torch.Tensor | None = None,
        codebooks: torch.Tensor | None = None,
    ) -> list[torch.Tensor]:
        hidden, squeeze = self._ensure_time(hidden)
        if (
            teacher_indices is not None
            and squeeze
            and teacher_indices.dim() == hidden.dim() - 1
        ):
            teacher_indices = teacher_indices.unsqueeze(1)
        if self.mode == "parallel":
            h = self.trunk(hidden)
            logits = [head(h) for head in self.heads]
            return self._maybe_squeeze(logits, squeeze)

        if self.mode == "ar_depth" and self.num_codebooks > 1 and codebooks is None:
            raise ValueError("ar_depth mode requires codebooks [D, K, brick_dim]")

        logits: list[torch.Tensor] = []
        context = hidden
        for book_idx in range(self.num_codebooks):
            logits.append(self.heads[book_idx](self.trunk(context)))
            if book_idx >= self.num_codebooks - 1 or self.fuse is None:
                continue
            prev_index = self._previous_index(
                logits[book_idx],
                teacher_indices,
                book_idx,
            )
            brick = F.embedding(prev_index, codebooks[book_idx])
            context = self.fuse(torch.cat([hidden, brick], dim=-1))
        return self._maybe_squeeze(logits, squeeze)

    def compute_loss(
        self,
        logits: list[torch.Tensor],
        targets: torch.Tensor,
        *,
        mask: torch.Tensor | None = None,
        weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Weighted mean CE over factors. ``targets`` shape matches logits without K."""
        if len(logits) != self.num_codebooks:
            raise ValueError(
                f"expected {self.num_codebooks} logit tensors, got {len(logits)}"
            )
        if weights is None:
            if self.mode == "parallel":
                weights = torch.ones(
                    self.num_codebooks, dtype=torch.float32, device=targets.device
                )
            else:
                weights = depth_loss_weights(self.num_codebooks, device=targets.device)
        total = logits[0].new_zeros(())
        for book_idx, book_logits in enumerate(logits):
            target = targets[..., book_idx]
            per = F.cross_entropy(
                book_logits.reshape(-1, self.codebook_size),
                target.reshape(-1),
                reduction="none",
            ).reshape(target.shape)
            if mask is not None:
                per = per[mask]
            if per.numel() == 0:
                continue
            total = total + weights[book_idx] * per.mean()
        return total

    def _previous_index(
        self,
        book_logits: torch.Tensor,
        teacher_indices: torch.Tensor | None,
        book_idx: int,
    ) -> torch.Tensor:
        if teacher_indices is not None:
            return teacher_indices[..., book_idx]
        return book_logits.argmax(dim=-1)

    @staticmethod
    def _ensure_time(hidden: torch.Tensor) -> tuple[torch.Tensor, bool]:
        if hidden.dim() == 2:
            return hidden.unsqueeze(1), True
        if hidden.dim() == 3:
            return hidden, False
        raise ValueError(f"expected [B, D] or [B, T, D], got {tuple(hidden.shape)}")

    @staticmethod
    def _maybe_squeeze(logits: list[torch.Tensor], squeeze: bool) -> list[torch.Tensor]:
        if not squeeze:
            return logits
        return [item.squeeze(1) for item in logits]
