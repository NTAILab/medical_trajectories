from __future__ import annotations

import torch
import torch.nn as nn

from medical_transformer.quantization.config import QuantizerConfig


class FiniteScalarQuantizer(nn.Module):
    """
    Finite Scalar Quantization: project ``d -> d'``, round each axis to ``L``
    levels with a straight-through estimator, then project back to ``d``.

    ``codebooks`` is a dummy ``[d', L, 1]`` grid so index heads can fuse
    previous scalar levels. There is no learned brick table.
    """

    def __init__(
        self,
        dim: int,
        latent_dim: int,
        levels: int,
    ) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        if latent_dim < 1:
            raise ValueError(f"latent_dim must be >= 1, got {latent_dim}")
        if levels < 2:
            raise ValueError(f"levels must be >= 2, got {levels}")
        self.dim = dim
        self.latent_dim = latent_dim
        self.levels = levels
        self.num_codebooks = latent_dim
        self.codebook_size = levels
        self.in_proj = nn.Linear(dim, latent_dim)
        self.out_proj = nn.Linear(latent_dim, dim)
        grid = torch.linspace(-1.0, 1.0, levels).view(1, levels, 1)
        self.register_buffer("codebooks", grid.expand(latent_dim, levels, 1).clone())

    @classmethod
    def from_config(cls, config: QuantizerConfig, **kwargs) -> "FiniteScalarQuantizer":
        config.validate()
        if config.kind != "fsq":
            raise ValueError(
                f"FiniteScalarQuantizer expects kind='fsq', got {config.kind}"
            )
        return cls(
            dim=config.dim,
            latent_dim=config.num_factors,
            levels=config.codebook_size,
            **kwargs,
        )

    def encode(
        self,
        v: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del mask
        self._check_dim(v)
        scaled = self._scale(self.in_proj(v))
        return scaled.round().clamp(0, self.levels - 1).to(dtype=torch.long)

    def decode(self, indices: torch.Tensor) -> torch.Tensor:
        if indices.size(-1) != self.latent_dim:
            raise ValueError(
                f"expected last dim {self.latent_dim} FSQ axes, got {indices.size(-1)}"
            )
        latent = self._unscale(indices.to(dtype=self.out_proj.weight.dtype))
        return self.out_proj(latent)

    def forward(
        self,
        v: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del mask
        latent = self.in_proj(v)
        scaled = self._scale(latent)
        rounded = scaled.round().clamp(0, self.levels - 1)
        ste = scaled + (rounded - scaled).detach()
        v_hat = self.out_proj(self._unscale(ste))
        indices = rounded.to(dtype=torch.long)
        return v_hat, indices

    def compute_losses(
        self,
        v: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        v_hat, _indices = self.forward(v)
        per = (v - v_hat).pow(2).mean(dim=-1)
        rec_loss = _masked_mean(per, mask)
        return {
            "loss": rec_loss,
            "rec_loss": rec_loss,
            "codebook_loss": v.new_zeros(()),
            "commit_loss": v.new_zeros(()),
        }

    def _scale(self, latent: torch.Tensor) -> torch.Tensor:
        bounded = torch.tanh(latent)
        return (bounded + 1.0) * 0.5 * (self.levels - 1)

    def _unscale(self, scaled: torch.Tensor) -> torch.Tensor:
        return scaled / (self.levels - 1) * 2.0 - 1.0

    def _check_dim(self, v: torch.Tensor) -> None:
        if v.size(-1) != self.dim:
            raise ValueError(f"expected last dim {self.dim}, got {v.size(-1)}")


def _masked_mean(values: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    if mask is None:
        return values.mean()
    if mask.shape != values.shape:
        raise ValueError(
            f"mask shape {tuple(mask.shape)} must match {tuple(values.shape)}"
        )
    weights = mask.to(dtype=values.dtype)
    return (values * weights).sum() / weights.sum().clamp_min(1.0)
