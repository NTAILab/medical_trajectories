from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from structures.token_layout import TokenIdLayout
from .cabinet_encoder import CabinetSimpleEncoder
from .condition_encoder import ConditionEncoder


class MedicalTokenEncoders(nn.Module):
    condition_feature_offsets: torch.Tensor
    cabinet_token_offset: torch.Tensor

    def __init__(
        self,
        feature_cardinalities: Sequence[int],
        num_cabinets: int,
        d_model: int,
        token_layout: TokenIdLayout,
        condition_feature_embedding_dim: int = 8,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        self.token_layout = token_layout
        self.register_buffer(
            "condition_feature_offsets",
            torch.tensor(token_layout.feature_offsets, dtype=torch.long),
        )
        self.register_buffer(
            "cabinet_token_offset",
            torch.tensor(token_layout.cabinet_offset, dtype=torch.long),
        )

        self.condition_encoder = ConditionEncoder(
            feature_cardinalities=feature_cardinalities,
            feature_embedding_dim=condition_feature_embedding_dim,
            d_model=d_model,
            dropout=dropout,
        )
        self.cabinet_encoder = CabinetSimpleEncoder(
            num_cabinets=num_cabinets,
            d_model=d_model,
        )

    def global_to_local_conditions(self, global_ids: torch.Tensor) -> torch.Tensor:
        return global_ids - self.condition_feature_offsets

    def global_to_local_cabinets(self, global_ids: torch.Tensor) -> torch.Tensor:
        return global_ids - self.cabinet_token_offset

    def local_to_global_conditions(self, local_ids: torch.Tensor) -> torch.Tensor:
        return local_ids + self.condition_feature_offsets

    def local_to_global_cabinets(self, local_ids: torch.Tensor) -> torch.Tensor:
        return local_ids + self.cabinet_token_offset

    def encode_conditions(self, global_ids: torch.Tensor) -> torch.Tensor:
        return self.condition_encoder(self.global_to_local_conditions(global_ids))

    def encode_cabinets(self, global_ids: torch.Tensor) -> torch.Tensor:
        return self.cabinet_encoder(self.global_to_local_cabinets(global_ids))
