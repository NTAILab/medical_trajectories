from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from medical_transformer.quantization.config import QuantizerConfig


class ResidualVectorQuantizer(nn.Module):
    """
    Residual vector quantizer: ``v_hat = sum_j codebook[j, i_j]``.

    ``encode`` / ``decode`` are the discrete maps. ``forward`` applies a
    straight-through estimator so gradients skip the argmin.
    """

    def __init__(
        self,
        dim: int,
        codebook_size: int,
        num_codebooks: int,
        commitment_beta: float = 0.25,
        *,
        use_ema: bool = True,
        ema_decay: float = 0.99,
        dead_code_threshold: float = 2.0,
        reseed_dead_codes: bool = True,
    ) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        if codebook_size < 2:
            raise ValueError(f"codebook_size must be >= 2, got {codebook_size}")
        if num_codebooks < 1:
            raise ValueError(f"num_codebooks must be >= 1, got {num_codebooks}")
        if not 0.0 <= ema_decay < 1.0:
            raise ValueError(f"ema_decay must be in [0, 1), got {ema_decay}")

        self.dim = dim
        self.codebook_size = codebook_size
        self.num_codebooks = num_codebooks
        self.commitment_beta = commitment_beta
        self.use_ema = use_ema
        self.ema_decay = ema_decay
        self.dead_code_threshold = dead_code_threshold
        self.reseed_dead_codes = reseed_dead_codes

        init = torch.randn(num_codebooks, codebook_size, dim)
        init = init / init.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        if use_ema:
            self.register_buffer("codebooks", init)
            self.register_buffer(
                "ema_cluster_size", torch.zeros(num_codebooks, codebook_size)
            )
            self.register_buffer("ema_embed_sum", init.clone())
        else:
            self.codebooks = nn.Parameter(init)

    @classmethod
    def from_config(
        cls, config: QuantizerConfig, **kwargs
    ) -> "ResidualVectorQuantizer":
        config.validate()
        if config.kind != "rvq":
            raise ValueError(
                f"ResidualVectorQuantizer expects kind='rvq', got {config.kind}"
            )
        return cls(
            dim=config.dim,
            codebook_size=config.codebook_size,
            num_codebooks=config.num_factors,
            commitment_beta=config.commitment_beta,
            **kwargs,
        )

    def encode(
        self,
        v: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del mask
        self._check_dim(v)
        flat, leading = self._flatten(v)
        residual = flat
        factor_indices: list[torch.Tensor] = []
        for book_idx in range(self.num_codebooks):
            codebook = self._book(book_idx)
            distances = torch.cdist(residual, codebook)
            idx = distances.argmin(dim=-1)
            residual = residual - F.embedding(idx, codebook)
            factor_indices.append(idx)
        indices = torch.stack(factor_indices, dim=-1)
        return indices.reshape(*leading, self.num_codebooks)

    def decode(self, indices: torch.Tensor) -> torch.Tensor:
        if indices.size(-1) != self.num_codebooks:
            raise ValueError(
                f"expected last dim {self.num_codebooks} index factors, "
                f"got {indices.size(-1)}"
            )
        leading = indices.shape[:-1]
        flat = indices.reshape(-1, self.num_codebooks)
        assembled = torch.zeros(
            flat.size(0), self.dim, device=indices.device, dtype=self.codebooks.dtype
        )
        for book_idx in range(self.num_codebooks):
            assembled = assembled + F.embedding(flat[:, book_idx], self._book(book_idx))
        return assembled.reshape(*leading, self.dim)

    def forward(
        self,
        v: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        residuals_before, indices = self._encode_with_residuals(v)
        quantized = self.decode(indices)
        v_hat = v + (quantized - v).detach()
        if self.training and self.use_ema:
            self._ema_update(residuals_before, indices, mask)
        return v_hat, indices

    def compute_losses(
        self,
        v: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        residuals_before, indices = self._encode_with_residuals(v)
        quantized = self.decode(indices)
        codebook_loss = v.new_zeros(())
        commit_loss = v.new_zeros(())
        for book_idx in range(self.num_codebooks):
            chosen = F.embedding(indices[..., book_idx], self._book(book_idx))
            residual = residuals_before[book_idx]
            codebook_term = (residual.detach() - chosen).pow(2).mean(dim=-1)
            commit_term = (residual - chosen.detach()).pow(2).mean(dim=-1)
            codebook_loss = codebook_loss + _masked_mean(codebook_term, mask)
            commit_loss = commit_loss + _masked_mean(commit_term, mask)
        rec_loss = _masked_mean((v - quantized.detach()).pow(2).mean(dim=-1), mask)
        total = rec_loss + commit_loss * self.commitment_beta
        if not self.use_ema:
            total = total + codebook_loss
        if self.training and self.use_ema:
            self._ema_update(residuals_before, indices, mask)
        return {
            "loss": total,
            "rec_loss": rec_loss,
            "codebook_loss": codebook_loss,
            "commit_loss": commit_loss,
        }

    def residual_energies(self, v: torch.Tensor) -> torch.Tensor:
        """Mean L2 residual after 0..D books. Shape ``[num_codebooks + 1]``."""
        residuals_before, indices = self._encode_with_residuals(v)
        energies = [
            residual.reshape(-1, self.dim).norm(dim=-1).mean()
            for residual in residuals_before
        ]
        last = residuals_before[-1].reshape(-1, self.dim)
        last_idx = indices[..., -1].reshape(-1)
        final = last - F.embedding(last_idx, self._book(self.num_codebooks - 1))
        energies.append(final.norm(dim=-1).mean())
        return torch.stack(energies)

    def _encode_with_residuals(
        self,
        v: torch.Tensor,
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        self._check_dim(v)
        flat, leading = self._flatten(v)
        residual = flat
        residuals_before: list[torch.Tensor] = []
        factor_indices: list[torch.Tensor] = []
        for book_idx in range(self.num_codebooks):
            residuals_before.append(residual.reshape(*leading, self.dim))
            codebook = self._book(book_idx)
            distances = torch.cdist(residual, codebook)
            idx = distances.argmin(dim=-1)
            residual = residual - F.embedding(idx, codebook)
            factor_indices.append(idx)
        indices = torch.stack(factor_indices, dim=-1).reshape(
            *leading, self.num_codebooks
        )
        return residuals_before, indices

    def _ema_update(
        self,
        residuals_before: list[torch.Tensor],
        indices: torch.Tensor,
        mask: torch.Tensor | None,
    ) -> None:
        decay = self.ema_decay
        for book_idx in range(self.num_codebooks):
            residual = residuals_before[book_idx]
            idx = indices[..., book_idx]
            if mask is not None:
                residual = residual[mask]
                idx = idx[mask]
            if idx.numel() == 0:
                continue
            residual = residual.reshape(-1, self.dim)
            idx = idx.reshape(-1)
            one_hot = F.one_hot(idx, self.codebook_size).to(dtype=residual.dtype)
            cluster_size = one_hot.sum(dim=0)
            embed_sum = one_hot.t() @ residual
            self.ema_cluster_size[book_idx].mul_(decay).add_(
                cluster_size, alpha=1.0 - decay
            )
            self.ema_embed_sum[book_idx].mul_(decay).add_(embed_sum, alpha=1.0 - decay)
            n = self.ema_cluster_size[book_idx].sum().clamp_min(1.0)
            normalized = (
                (self.ema_cluster_size[book_idx] + 1e-6)
                / (n + self.codebook_size * 1e-6)
                * n
            )
            updated = self.ema_embed_sum[book_idx] / normalized.unsqueeze(-1)
            self.codebooks[book_idx].copy_(updated)
            if self.reseed_dead_codes:
                self._reseed_book(book_idx, residual)

    def _reseed_book(self, book_idx: int, residual: torch.Tensor) -> None:
        dead = self.ema_cluster_size[book_idx] < self.dead_code_threshold
        n_dead = int(dead.sum().item())
        if n_dead == 0 or residual.size(0) == 0:
            return
        replace = residual[
            torch.randint(residual.size(0), (n_dead,), device=residual.device)
        ]
        self.codebooks[book_idx][dead] = replace
        self.ema_cluster_size[book_idx][dead] = self.dead_code_threshold
        self.ema_embed_sum[book_idx][dead] = replace * self.dead_code_threshold

    def _book(self, book_idx: int) -> torch.Tensor:
        return self.codebooks[book_idx]

    def _check_dim(self, v: torch.Tensor) -> None:
        if v.size(-1) != self.dim:
            raise ValueError(f"expected last dim {self.dim}, got {v.size(-1)}")

    @staticmethod
    def _flatten(v: torch.Tensor) -> tuple[torch.Tensor, tuple[int, ...]]:
        leading = tuple(v.shape[:-1])
        return v.reshape(-1, v.size(-1)), leading


def _masked_mean(values: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    if mask is None:
        return values.mean()
    if mask.shape != values.shape:
        raise ValueError(
            f"mask shape {tuple(mask.shape)} must match {tuple(values.shape)}"
        )
    weights = mask.to(dtype=values.dtype)
    return (values * weights).sum() / weights.sum().clamp_min(1.0)
