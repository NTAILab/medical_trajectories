from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.cluster import KMeans
from torch.utils.data import DataLoader, TensorDataset

from medical_transformer.quantization.config import QuantizerConfig
from medical_transformer.quantization.fsq import FiniteScalarQuantizer
from medical_transformer.quantization.metrics_q import (
    codebook_perplexity,
    codebook_usage,
    cosine_similarity,
    dead_code_fraction,
    index_counts,
    reconstruction_mse,
)
from medical_transformer.quantization.pq import ProductQuantizer
from medical_transformer.quantization.rvq import ResidualVectorQuantizer

AnyQuantizer = ResidualVectorQuantizer | ProductQuantizer | FiniteScalarQuantizer


def _fit_distinct_kmeans(
    values: np.ndarray,
    *,
    requested_clusters: int,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Fit no more centers than exact distinct rows, avoiding sklearn warnings."""
    unique_values, inverse = np.unique(values, axis=0, return_inverse=True)
    effective_clusters = min(requested_clusters, unique_values.shape[0])
    if effective_clusters == 1:
        return unique_values[:1], np.zeros(values.shape[0], dtype=np.int64), 1
    kmeans = KMeans(
        n_clusters=effective_clusters,
        n_init=1,
        random_state=random_state,
    )
    unique_labels = kmeans.fit_predict(unique_values)
    return kmeans.cluster_centers_, unique_labels[inverse], effective_clusters


def _padded_centers(
    fitted: np.ndarray,
    *,
    requested_clusters: int,
    dim: int,
    random_state: int,
) -> np.ndarray:
    centers = np.zeros((requested_clusters, dim), dtype=np.float64)
    centers[: fitted.shape[0]] = fitted
    if fitted.shape[0] < requested_clusters:
        extra = np.random.default_rng(random_state).standard_normal(
            (requested_clusters - fitted.shape[0], dim)
        )
        extra /= np.linalg.norm(extra, axis=1, keepdims=True).clip(min=1e-6)
        centers[fitted.shape[0] :] = extra
    return centers


def collect_condition_embeddings(
    encoder: torch.nn.Module,
    batches: Iterable[Mapping[str, torch.Tensor]],
    *,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Stack valid condition vectors from ``ConditionEncoder`` / token encoders."""
    encode = _condition_encode_fn(encoder)
    if device is None:
        device = next(encoder.parameters()).device
    encoder.eval()
    rows: list[torch.Tensor] = []
    with torch.no_grad():
        for batch in batches:
            conditions = batch["conditions"].to(device)
            vectors = encode(conditions)
            mask = batch.get("condition_mask")
            if mask is None:
                rows.append(vectors.reshape(-1, vectors.size(-1)))
                continue
            mask = mask.to(device=device, dtype=torch.bool)
            rows.append(vectors[mask])
    if not rows:
        raise ValueError("no batches to collect embeddings from")
    return torch.cat(rows, dim=0)


def initialize_rvq_kmeans(
    quantizer: ResidualVectorQuantizer,
    embeddings: torch.Tensor,
    *,
    rng_seed: int = 0,
) -> None:
    """Layer-wise k-means on residuals, as in SoundStream-style RVQ init."""
    if embeddings.ndim != 2 or embeddings.size(-1) != quantizer.dim:
        raise ValueError(
            f"embeddings must have shape [N, {quantizer.dim}], got {tuple(embeddings.shape)}"
        )
    residual = embeddings.detach().cpu().numpy().astype(np.float64, copy=True)
    if residual.shape[0] < 2:
        raise ValueError("need at least 2 embeddings for k-means init")

    effective_sizes: list[int] = []
    for book_idx in range(quantizer.num_codebooks):
        fitted, labels, effective = _fit_distinct_kmeans(
            residual,
            requested_clusters=quantizer.codebook_size,
            random_state=rng_seed + book_idx,
        )
        effective_sizes.append(effective)
        centers = _padded_centers(
            fitted,
            requested_clusters=quantizer.codebook_size,
            dim=quantizer.dim,
            random_state=rng_seed + book_idx,
        )
        book = torch.as_tensor(centers, dtype=quantizer.codebooks.dtype)
        with torch.no_grad():
            quantizer.codebooks[book_idx].copy_(book)
            if quantizer.use_ema:
                quantizer.ema_embed_sum[book_idx].copy_(book)
                quantizer.ema_cluster_size[book_idx].fill_(1.0)
        assigned = fitted[labels]
        residual = residual - assigned
    quantizer._kmeans_effective_codebook_sizes = effective_sizes


def initialize_pq_kmeans(
    quantizer: ProductQuantizer,
    embeddings: torch.Tensor,
    *,
    rng_seed: int = 0,
) -> None:
    """Independent k-means in each (optionally rotated) subspace."""
    if embeddings.ndim != 2 or embeddings.size(-1) != quantizer.dim:
        raise ValueError(
            f"embeddings must have shape [N, {quantizer.dim}], got {tuple(embeddings.shape)}"
        )
    if quantizer.use_rotation:
        quantizer.fit_rotation(embeddings)
    projected = quantizer._project(embeddings.detach()).cpu().numpy().astype(np.float64)
    if projected.shape[0] < 2:
        raise ValueError("need at least 2 embeddings for k-means init")
    effective_sizes: list[int] = []
    for book_idx in range(quantizer.num_subspaces):
        chunk = projected[
            :,
            book_idx * quantizer.sub_dim : (book_idx + 1) * quantizer.sub_dim,
        ]
        fitted, _, effective = _fit_distinct_kmeans(
            chunk,
            requested_clusters=quantizer.codebook_size,
            random_state=rng_seed + book_idx,
        )
        effective_sizes.append(effective)
        centers = _padded_centers(
            fitted,
            requested_clusters=quantizer.codebook_size,
            dim=quantizer.sub_dim,
            random_state=rng_seed + book_idx,
        )
        book = torch.as_tensor(centers, dtype=quantizer.codebooks.dtype)
        with torch.no_grad():
            quantizer.codebooks[book_idx].copy_(book)
            if quantizer.use_ema:
                quantizer.ema_embed_sum[book_idx].copy_(book)
                quantizer.ema_cluster_size[book_idx].fill_(1.0)
    quantizer._kmeans_effective_codebook_sizes = effective_sizes


def initialize_quantizer_kmeans(
    quantizer: ResidualVectorQuantizer | ProductQuantizer,
    embeddings: torch.Tensor,
    *,
    rng_seed: int = 0,
) -> None:
    if isinstance(quantizer, FiniteScalarQuantizer):
        raise TypeError("FSQ has no codebook k-means init")
    if isinstance(quantizer, ProductQuantizer):
        initialize_pq_kmeans(quantizer, embeddings, rng_seed=rng_seed)
        return
    initialize_rvq_kmeans(quantizer, embeddings, rng_seed=rng_seed)


def train_phase_a(
    quantizer: AnyQuantizer,
    embeddings: torch.Tensor,
    *,
    num_epochs: int,
    batch_size: int = 64,
    lr: float = 1e-3,
    device: torch.device | None = None,
    rng_seed: int = 0,
) -> list[dict[str, float]]:
    if num_epochs < 1:
        raise ValueError(f"num_epochs must be >= 1, got {num_epochs}")
    if device is None:
        device = embeddings.device
    torch.manual_seed(rng_seed)
    quantizer.to(device)
    loader = DataLoader(
        TensorDataset(embeddings.detach()),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(rng_seed),
    )
    params = [param for param in quantizer.parameters() if param.requires_grad]
    optimizer = torch.optim.Adam(params, lr=lr) if params else None
    history: list[dict[str, float]] = []
    quantizer.train()
    for epoch in range(num_epochs):
        running = 0.0
        seen = 0
        for (batch,) in loader:
            batch = batch.to(device)
            if optimizer is not None:
                optimizer.zero_grad()
            losses = quantizer.compute_losses(batch)
            if optimizer is not None:
                losses["loss"].backward()
                optimizer.step()
            running += float(losses["loss"].detach()) * batch.size(0)
            seen += batch.size(0)
        history.append({"epoch": epoch, "loss": running / max(seen, 1)})
    return history


def evaluate_phase_a(
    quantizer: AnyQuantizer,
    embeddings: torch.Tensor,
) -> dict[str, Any]:
    quantizer.eval()
    with torch.no_grad():
        indices = quantizer.encode(embeddings)
        reconstructed = quantizer.decode(indices)
        counts = index_counts(indices, quantizer.codebook_size)
        residual_fn = getattr(quantizer, "residual_energies", None)
        residual_energies = (
            residual_fn(embeddings).cpu().tolist() if callable(residual_fn) else None
        )
        subspace_fn = getattr(quantizer, "subspace_reconstruction_mse", None)
        subspace_mse = (
            subspace_fn(embeddings).cpu().tolist() if callable(subspace_fn) else None
        )
    report = {
        "mse": float(reconstruction_mse(embeddings, reconstructed)),
        "cosine": float(cosine_similarity(embeddings, reconstructed)),
        "usage": codebook_usage(counts).cpu().tolist(),
        "dead_code_fraction": dead_code_fraction(counts).cpu().tolist(),
        "perplexity": codebook_perplexity(counts).cpu().tolist(),
        "bitrate_bits": quantizer.num_codebooks
        * float(np.log2(quantizer.codebook_size)),
        "n_vectors": int(embeddings.size(0)),
        "n_unique_vectors": int(torch.unique(embeddings.detach().cpu(), dim=0).size(0)),
        "requested_codebook_size": int(quantizer.codebook_size),
    }
    effective_sizes = getattr(quantizer, "_kmeans_effective_codebook_sizes", None)
    if effective_sizes is not None:
        report["effective_codebook_sizes"] = list(effective_sizes)
    if residual_energies is not None:
        report["residual_energies"] = residual_energies
    if subspace_mse is not None:
        report["subspace_mse"] = subspace_mse
    return report


def sweep_pq_rate_distortion(
    embeddings: torch.Tensor,
    *,
    codebook_sizes: Iterable[int],
    num_subspaces_values: Iterable[int],
    phase_a_epochs: int = 0,
    rng_seed: int = 0,
    max_combinations: int = 100_000,
) -> list[dict[str, Any]]:
    """Evaluate small PQ configurations before training trajectory heads."""
    from medical_transformer.quantization.reachability import (
        evaluate_discrete_state_coverage,
    )

    if embeddings.ndim != 2:
        raise ValueError("embeddings must have shape [N, dim]")
    unique_embeddings = torch.unique(embeddings.detach(), dim=0)
    reports: list[dict[str, Any]] = []
    for num_subspaces in num_subspaces_values:
        if embeddings.size(-1) % num_subspaces != 0:
            continue
        for codebook_size in codebook_sizes:
            config = QuantizerConfig(
                kind="pq",
                dim=embeddings.size(-1),
                codebook_size=codebook_size,
                num_factors=num_subspaces,
            )
            quantizer = ProductQuantizer.from_config(config)
            initialize_pq_kmeans(quantizer, embeddings, rng_seed=rng_seed)
            if phase_a_epochs > 0:
                train_phase_a(
                    quantizer,
                    embeddings,
                    num_epochs=phase_a_epochs,
                    device=embeddings.device,
                    rng_seed=rng_seed,
                )
            report = evaluate_phase_a(quantizer, embeddings)
            report.update(
                {
                    "codebook_size": codebook_size,
                    "num_subspaces": num_subspaces,
                }
            )
            if codebook_size**num_subspaces <= max_combinations:
                report["coverage"] = evaluate_discrete_state_coverage(
                    quantizer,
                    unique_embeddings,
                    codebook_size=codebook_size,
                    num_factors=num_subspaces,
                    max_combinations=max_combinations,
                )
            reports.append(report)
    return sorted(reports, key=lambda item: item["bitrate_bits"])


def save_quantizer(
    path: str | Path,
    quantizer: AnyQuantizer,
    config: QuantizerConfig,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": config.to_dict(),
            "state_dict": quantizer.state_dict(),
        },
        path,
    )


def load_quantizer(
    path: str | Path,
    *,
    device: torch.device | None = None,
) -> tuple[AnyQuantizer, QuantizerConfig]:
    map_location = device if device is not None else "cpu"
    payload = torch.load(path, map_location=map_location, weights_only=False)
    config = QuantizerConfig.from_dict(payload["config"])
    if config.kind == "pq":
        quantizer = ProductQuantizer.from_config(config)
    elif config.kind == "rvq":
        quantizer = ResidualVectorQuantizer.from_config(config)
    elif config.kind == "fsq":
        quantizer = FiniteScalarQuantizer.from_config(config)
    else:
        raise ValueError(f"unsupported quantizer kind: {config.kind}")
    quantizer.load_state_dict(payload["state_dict"])
    if device is not None:
        quantizer.to(device)
    return quantizer, config


def _condition_encode_fn(encoder: torch.nn.Module):
    if hasattr(encoder, "encode_conditions"):
        return encoder.encode_conditions
    token_encoders = getattr(encoder, "token_encoders", None)
    if token_encoders is not None and hasattr(token_encoders, "encode_conditions"):
        return token_encoders.encode_conditions
    raise TypeError(
        "encoder must provide encode_conditions or token_encoders.encode_conditions"
    )
