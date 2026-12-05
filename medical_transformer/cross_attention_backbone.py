from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from medical_transformer.trajectory_backbone import (
    BackboneOutput,
    LearnedPositionalEncoding,
)


def build_causal_self_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    """Upper-triangular mask; True means blocked."""
    return torch.triu(
        torch.ones(seq_len, seq_len, device=device, dtype=torch.bool),
        diagonal=1,
    )


def build_cabinet_to_condition_mask(
    tk: int,
    tc: int,
    device: torch.device,
) -> torch.Tensor:
    """Cabinet query i may attend to condition key j iff j <= i."""
    return torch.triu(
        torch.ones(tk, tc, device=device, dtype=torch.bool),
        diagonal=1,
    )


def build_condition_to_cabinet_mask(
    tc: int,
    tk: int,
    device: torch.device,
) -> torch.Tensor:
    """Condition query i may attend to cabinet key j iff j < i."""
    return torch.triu(
        torch.ones(tc, tk, device=device, dtype=torch.bool),
        diagonal=0,
    )


def _validity_to_padding_mask(mask: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    if mask is None:
        return None
    return ~mask.bool()


class _FeedForward(nn.Module):
    def __init__(self, d_model: int, ff_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CrossAttentionLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        nhead: int,
        ff_dim: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.condition_self_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.cabinet_self_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.cabinet_cross_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.condition_cross_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )

        self.condition_ff = _FeedForward(d_model, ff_dim, dropout)
        self.cabinet_ff = _FeedForward(d_model, ff_dim, dropout)

        self.norm_cond_self = nn.LayerNorm(d_model)
        self.norm_cab_self = nn.LayerNorm(d_model)
        self.norm_cab_cross = nn.LayerNorm(d_model)
        self.norm_cond_cross = nn.LayerNorm(d_model)
        self.norm_cond_ff = nn.LayerNorm(d_model)
        self.norm_cab_ff = nn.LayerNorm(d_model)

    def forward(
        self,
        condition_tokens: torch.Tensor,
        cabinet_tokens: torch.Tensor,
        *,
        condition_padding_mask: Optional[torch.Tensor],
        cabinet_padding_mask: Optional[torch.Tensor],
        condition_self_mask: torch.Tensor,
        cabinet_self_mask: torch.Tensor,
        cabinet_to_condition_mask: torch.Tensor,
        condition_to_cabinet_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cond = condition_tokens
        cab = cabinet_tokens

        cond_attn, _ = self.condition_self_attn(
            cond,
            cond,
            cond,
            attn_mask=condition_self_mask,
            key_padding_mask=condition_padding_mask,
            need_weights=False,
        )
        cond = self.norm_cond_self(cond + cond_attn)

        if cab.size(1) > 0:
            cab_attn, _ = self.cabinet_self_attn(
                cab,
                cab,
                cab,
                attn_mask=cabinet_self_mask,
                key_padding_mask=cabinet_padding_mask,
                need_weights=False,
            )
            cab = self.norm_cab_self(cab + cab_attn)

            cab_cross, _ = self.cabinet_cross_attn(
                cab,
                cond,
                cond,
                attn_mask=cabinet_to_condition_mask,
                key_padding_mask=condition_padding_mask,
                need_weights=False,
            )
            cab = self.norm_cab_cross(cab + cab_cross)

        if cab.size(1) > 0:
            cond_cross, _ = self.condition_cross_attn(
                cond,
                cab,
                cab,
                attn_mask=condition_to_cabinet_mask,
                key_padding_mask=cabinet_padding_mask,
                need_weights=False,
            )
            cond = self.norm_cond_cross(cond + cond_cross)

        cond = self.norm_cond_ff(cond + self.condition_ff(cond))
        if cab.size(1) > 0:
            cab = self.norm_cab_ff(cab + self.cabinet_ff(cab))

        return cond, cab


class DualStreamCrossAttentionBackbone(nn.Module):
    """Dual-stream encoder with causal self- and cross-attention."""

    def __init__(
        self,
        *,
        d_model: int,
        nhead: int,
        num_layers: int,
        ff_dim: int,
        max_conditions_len: int,
        max_cabinets_len: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.condition_position = LearnedPositionalEncoding(max_conditions_len, d_model)
        self.cabinet_position = LearnedPositionalEncoding(max_cabinets_len, d_model)
        self.layers = nn.ModuleList(
            [
                CrossAttentionLayer(
                    d_model=d_model,
                    nhead=nhead,
                    ff_dim=ff_dim,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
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
        del padding_mask

        tc = condition_tokens.size(1)
        tk = cabinet_tokens.size(1)
        if tc != tk + 1:
            raise ValueError(f"Expected Tc == Tk + 1, got Tc={tc}, Tk={tk}")

        device = condition_tokens.device
        cond = self.condition_position(condition_tokens)
        if tk > 0:
            cab = self.cabinet_position(cabinet_tokens)
        else:
            cab = cabinet_tokens

        condition_padding_mask = _validity_to_padding_mask(condition_mask)
        cabinet_padding_mask = _validity_to_padding_mask(cabinet_mask)

        if tk == 0:
            empty = cond.new_zeros(cond.size(0), 0, cond.size(-1))
            return BackboneOutput(
                cabinet_hidden=empty,
                next_condition_hidden=empty,
                condition_context=cond,
            )

        condition_self_mask = build_causal_self_mask(tc, device)
        cabinet_self_mask = build_causal_self_mask(tk, device)
        cabinet_to_condition_mask = build_cabinet_to_condition_mask(tk, tc, device)
        condition_to_cabinet_mask = build_condition_to_cabinet_mask(tc, tk, device)

        for layer in self.layers:
            cond, cab = layer(
                cond,
                cab,
                condition_padding_mask=condition_padding_mask,
                cabinet_padding_mask=cabinet_padding_mask,
                condition_self_mask=condition_self_mask,
                cabinet_self_mask=cabinet_self_mask,
                cabinet_to_condition_mask=cabinet_to_condition_mask,
                condition_to_cabinet_mask=condition_to_cabinet_mask,
            )

        return BackboneOutput(
            cabinet_hidden=cond[:, :-1, :],
            next_condition_hidden=cab,
            condition_context=cond,
        )
