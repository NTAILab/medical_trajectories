from __future__ import annotations

import torch
import torch.nn as nn
from structures.cabinets import PaddingCabinet


class CabinetSimpleEncoder(nn.Module):
    def __init__(self, num_cabinets: int, d_model: int):
        super().__init__()
        self.embedding = nn.Embedding(
            num_cabinets, d_model, padding_idx=PaddingCabinet().token_id
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() not in (1, 2):
            raise ValueError(
                f"CabinetEncoder expects [B] or [B, T], got {tuple(x.shape)}"
            )

        original_shape_1d = False
        if x.dim() == 1:
            x = x.unsqueeze(1)
            original_shape_1d = True

        out = self.embedding(x)

        if original_shape_1d:
            out = out.squeeze(1)

        return out
