from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from medical_transformer.quantization.config import QuantizerConfig


class ProductQuantizer(nn.Module):
    """
    Product quantizer: split ``v`` into ``m`` subspaces and concatenate bricks.

    Optional frozen PCA/ZCA rotation (``use_rotation``) is fit on phase-A
    embeddings so correlated encoder axes do not silently doom PQ.
    """

    def __init__(
        self,
        dim: int,
        codebook_size: int,
        num_subspaces: int,
        commitment_beta: float = 0.25,
        *,
        use_rotation: bool = False,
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
        if num_subspaces < 1:
            raise ValueError(f"num_subspaces must be >= 1, got {num_subspaces}")
        if dim % num_subspaces != 0:
            raise ValueError(
                f"PQ requires dim divisible by num_subspaces, "
                f"got dim={dim}, num_subspaces={num_subspaces}"
            )
        if not 0.0 <= ema_decay < 1.0:
            raise ValueError(f"ema_decay must be in [0, 1), got {ema_decay}")

        self.dim = dim
        self.codebook_size = codebook_size
        self.num_subspaces = num_subspaces
        self.num_codebooks = num_subspaces
        self.sub_dim = dim // num_subspaces
        self.commitment_beta = commitment_beta
        self.use_rotation = use_rotation
        self.use_ema = use_ema
        self.ema_decay = ema_decay
        self.dead_code_threshold = dead_code_threshold
        self.reseed_dead_codes = reseed_dead_codes

        init = torch.randn(num_subspaces, codebook_size, self.sub_dim)
        init = init / init.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        if use_ema:
            self.register_buffer("codebooks", init)
            self.register_buffer(
                "ema_cluster_size", torch.zeros(num_subspaces, codebook_size)
            )
            self.register_buffer("ema_embed_sum", init.clone())
        else:
            self.codebooks = nn.Parameter(init)

        self.register_buffer("feature_mean", torch.zeros(dim))
        self.register_buffer("rotation", torch.eye(dim))
        self.register_buffer("rotation_inv", torch.eye(dim))

    @classmethod
    def from_config(cls, config: QuantizerConfig, **kwargs) -> "ProductQuantizer":
        config.validate()
        if config.kind != "pq":
            raise ValueError(f"ProductQuantizer expects kind='pq', got {config.kind}")
        return cls(
            dim=config.dim,
            codebook_size=config.codebook_size,
            num_subspaces=config.num_factors,
            commitment_beta=config.commitment_beta,
            use_rotation=config.use_rotation,
            **kwargs,
        )

    def fit_rotation(self, embeddings: torch.Tensor) -> None:
        """Fit a frozen ZCA whitening from ``[N, dim]`` embeddings."""
        if not self.use_rotation:
            return
        if embeddings.ndim != 2 or embeddings.size(-1) != self.dim:
            raise ValueError(
                f"embeddings must have shape [N, {self.dim}], got {tuple(embeddings.shape)}"
            )
        if embeddings.size(0) < 2:
            raise ValueError("need at least 2 embeddings to fit a rotation")
        data = embeddings.detach().to(dtype=torch.float32)
        mean = data.mean(dim=0)
        centered = data - mean
        cov = centered.T @ centered / max(data.size(0) - 1, 1)
        eigvals, eigvecs = torch.linalg.eigh(cov)
        eigvals = eigvals.clamp_min(1e-5)
        inv_sqrt = eigvals.rsqrt()
        sqrt = eigvals.sqrt()
        rotation = eigvecs * inv_sqrt @ eigvecs.T
        rotation_inv = eigvecs * sqrt @ eigvecs.T
        self.feature_mean.copy_(mean.to(dtype=self.feature_mean.dtype))
        self.rotation.copy_(rotation.to(dtype=self.rotation.dtype))
        self.rotation_inv.copy_(rotation_inv.to(dtype=self.rotation_inv.dtype))

    def encode(
        self,
        v: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del mask
        self._check_dim(v)
        parts, leading = self._split(self._project(v))
        indices = [
            torch.cdist(parts[:, book_idx], self._book(book_idx)).argmin(dim=-1)
            for book_idx in range(self.num_subspaces)
        ]
        return torch.stack(indices, dim=-1).reshape(*leading, self.num_subspaces)

    def decode(self, indices: torch.Tensor) -> torch.Tensor:
        if indices.size(-1) != self.num_subspaces:
            raise ValueError(
                f"expected last dim {self.num_subspaces} index factors, "
                f"got {indices.size(-1)}"
            )
        leading = indices.shape[:-1]
        flat = indices.reshape(-1, self.num_subspaces)
        chunks = [
            F.embedding(flat[:, book_idx], self._book(book_idx))
            for book_idx in range(self.num_subspaces)
        ]
        projected = torch.cat(chunks, dim=-1).reshape(*leading, self.dim)
        return self._unproject(projected)

    def forward(
        self,
        v: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        indices = self.encode(v)
        quantized = self.decode(indices)
        v_hat = v + (quantized - v).detach()
        if self.training and self.use_ema:
            self._ema_update(self._project(v), indices, mask)
        return v_hat, indices

    def compute_losses(
        self,
        v: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        projected = self._project(v)
        indices = self.encode(v)
        quantized = self.decode(indices)
        parts, _ = self._split(projected)
        codebook_loss = v.new_zeros(())
        commit_loss = v.new_zeros(())
        for book_idx in range(self.num_subspaces):
            chosen = F.embedding(indices[..., book_idx], self._book(book_idx))
            residual = parts[:, book_idx].reshape(*indices.shape[:-1], self.sub_dim)
            codebook_term = (residual.detach() - chosen).pow(2).mean(dim=-1)
            commit_term = (residual - chosen.detach()).pow(2).mean(dim=-1)
            codebook_loss = codebook_loss + _masked_mean(codebook_term, mask)
            commit_loss = commit_loss + _masked_mean(commit_term, mask)
        rec_loss = _masked_mean((v - quantized.detach()).pow(2).mean(dim=-1), mask)
        total = rec_loss + commit_loss * self.commitment_beta
        if not self.use_ema:
            total = total + codebook_loss
        if self.training and self.use_ema:
            self._ema_update(projected, indices, mask)
        return {
            "loss": total,
            "rec_loss": rec_loss,
            "codebook_loss": codebook_loss,
            "commit_loss": commit_loss,
        }

    def subspace_reconstruction_mse(self, v: torch.Tensor) -> torch.Tensor:
        """Per-subspace MSE in the (optionally rotated) coordinates. Shape ``[m]``."""
        projected = self._project(v)
        reconstructed = self._project(self.decode(self.encode(v)))
        parts, _ = self._split(projected)
        rec_parts, _ = self._split(reconstructed)
        return (parts - rec_parts).pow(2).mean(dim=(0, 2))

    def _project(self, v: torch.Tensor) -> torch.Tensor:
        if not self.use_rotation:
            return v
        flat, leading = self._flatten(v)
        rotated = (flat - self.feature_mean) @ self.rotation.T
        return rotated.reshape(*leading, self.dim)

    def _unproject(self, projected: torch.Tensor) -> torch.Tensor:
        if not self.use_rotation:
            return projected
        flat, leading = self._flatten(projected)
        restored = flat @ self.rotation_inv.T + self.feature_mean
        return restored.reshape(*leading, self.dim)

    def _ema_update(
        self,
        projected: torch.Tensor,
        indices: torch.Tensor,
        mask: torch.Tensor | None,
    ) -> None:
        parts, _ = self._split(projected)
        decay = self.ema_decay
        for book_idx in range(self.num_subspaces):
            residual = parts[:, book_idx]
            idx = indices[..., book_idx].reshape(-1)
            if mask is not None:
                residual = residual[mask.reshape(-1)]
                idx = idx[mask.reshape(-1)]
            if idx.numel() == 0:
                continue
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

    def _split(self, v: torch.Tensor) -> tuple[torch.Tensor, tuple[int, ...]]:
        flat, leading = self._flatten(v)
        return flat.reshape(flat.size(0), self.num_subspaces, self.sub_dim), leading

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
