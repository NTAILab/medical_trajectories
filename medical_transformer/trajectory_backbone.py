from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol

import torch
import torch.nn as nn


class LearnedPositionalEncoding(nn.Module):
    def __init__(self, max_len: int, d_model: int) -> None:
        super().__init__()
        self.embedding = nn.Embedding(max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, D]
        _, seq_len, _ = x.shape
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0)  # [1, T]
        return x + self.embedding(positions)


def interleave_tokens(
    condition_tokens: torch.Tensor,  # [B, Tc, D]
    cabinet_tokens: torch.Tensor,  # [B, Tk, D]
) -> torch.Tensor:
    B, Tc, D = condition_tokens.shape
    _, Tk, D2 = cabinet_tokens.shape

    if D != D2:
        raise ValueError(f"Embedding dims differ: {D} vs {D2}")

    if Tc != Tk + 1:
        raise ValueError(
            f"Expected number of condition tokens Tc == Tk + 1, got Tc={Tc}, Tk={Tk}"
        )

    out = torch.empty(
        B,
        Tc + Tk,
        D,
        device=condition_tokens.device,
        dtype=condition_tokens.dtype,
    )
    out[:, 0::2, :] = condition_tokens
    out[:, 1::2, :] = cabinet_tokens
    return out


@dataclass
class BackboneOutput:
    """Aligned hidden states for cabinet and condition prediction heads."""

    cabinet_hidden: torch.Tensor  # [B, Tk, D] — predict a_i from step i
    next_condition_hidden: torch.Tensor  # [B, Tk, D] — predict c_{i+1} from step i
    condition_context: torch.Tensor  # [B, Tc, D] — condition-slot states (gen: latest)


class TrajectoryBackbone(Protocol):
    def forward(
        self,
        condition_tokens: torch.Tensor,
        cabinet_tokens: torch.Tensor,
        *,
        condition_mask: Optional[torch.Tensor] = None,
        cabinet_mask: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> BackboneOutput: ...


class InterleavedBackbone(nn.Module):
    """Interleaved self-attention over c0, a0, c1, a1, …"""

    def __init__(
        self,
        transformer: nn.Module,
        *,
        d_model: int,
        max_seq_len: int,
        use_causal_mask: bool = True,
    ) -> None:
        super().__init__()
        self.transformer = transformer
        self.position = LearnedPositionalEncoding(max_seq_len, d_model)
        self.use_causal_mask = use_causal_mask

    @staticmethod
    def build_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
        # True = blocked
        return torch.triu(
            torch.ones(seq_len, seq_len, device=device, dtype=torch.bool),
            diagonal=1,
        )

    def forward(
        self,
        condition_tokens: torch.Tensor,
        cabinet_tokens: torch.Tensor,
        *,
        condition_mask: Optional[torch.Tensor] = None,
        cabinet_mask: Optional[torch.Tensor] = None,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> BackboneOutput:
        del condition_mask, cabinet_mask

        x = interleave_tokens(condition_tokens, cabinet_tokens)
        x = self.position(x)
        seq_len = x.size(1)

        causal_mask = None
        if self.use_causal_mask:
            causal_mask = self.build_causal_mask(seq_len, x.device)

        hidden = self.transformer(
            x,
            mask=causal_mask,
            src_key_padding_mask=padding_mask,
        )

        return BackboneOutput(
            cabinet_hidden=hidden[:, 0:-1:2, :],
            next_condition_hidden=hidden[:, 1::2, :],
            condition_context=hidden[:, 0::2, :],
        )
