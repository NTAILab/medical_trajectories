from __future__ import annotations

import copy
from typing import Any

import torch

from medical_transformer.quantization.metrics_q import (
    cosine_similarity,
    reconstruction_mse,
)
from medical_transformer.quantization.phase_a import evaluate_phase_a
from medical_transformer.quantization.pq import ProductQuantizer
from medical_transformer.quantization.rvq import ResidualVectorQuantizer

BookQuantizer = ResidualVectorQuantizer | ProductQuantizer


def _clone_quantizer(quantizer: BookQuantizer) -> BookQuantizer:
    clone = copy.deepcopy(quantizer)
    clone.eval()
    return clone


def permute_codebook_rows(
    quantizer: BookQuantizer,
    *,
    rng_seed: int = 0,
) -> BookQuantizer:
    """Return a copy whose brick tables are row-shuffled (same vectors, new ids)."""
    shuffled = _clone_quantizer(quantizer)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(rng_seed)
    with torch.no_grad():
        for book_idx in range(shuffled.num_codebooks):
            perm = torch.randperm(shuffled.codebook_size, generator=generator)
            shuffled.codebooks[book_idx].copy_(quantizer.codebooks[book_idx][perm])
            if shuffled.use_ema:
                shuffled.ema_embed_sum[book_idx].copy_(
                    quantizer.ema_embed_sum[book_idx][perm]
                )
                shuffled.ema_cluster_size[book_idx].copy_(
                    quantizer.ema_cluster_size[book_idx][perm]
                )
    return shuffled


def decode_with_mismatched_books(
    quantizer: BookQuantizer,
    embeddings: torch.Tensor,
    *,
    rng_seed: int = 0,
) -> torch.Tensor:
    """
    Encode with the trained books, assemble with row-shuffled books.

    Same vectors sit in the tables, but the recipe indices point at the wrong
    bricks — reconstruction should collapse if the teacher indices actually matter.
    """
    shuffled = permute_codebook_rows(quantizer, rng_seed=rng_seed)
    with torch.no_grad():
        indices = quantizer.encode(embeddings)
        return shuffled.decode(indices)


def evaluate_quantization_oracle(
    quantizer: BookQuantizer,
    embeddings: torch.Tensor,
    *,
    rng_seed: int = 0,
) -> dict[str, Any]:
    """Phase-A ceiling plus negative controls from the design spec §9.1."""
    trained = evaluate_phase_a(quantizer, embeddings)
    mismatched = decode_with_mismatched_books(quantizer, embeddings, rng_seed=rng_seed)
    random_q = _clone_quantizer(quantizer)
    generator = torch.Generator(device="cpu").manual_seed(rng_seed)
    random_books = torch.randn(
        random_q.codebooks.shape,
        generator=generator,
        dtype=random_q.codebooks.dtype,
        device="cpu",
    ).to(random_q.codebooks.device)
    random_books = random_books / random_books.norm(
        dim=-1,
        keepdim=True,
    ).clamp_min(1e-6)
    with torch.no_grad():
        random_q.codebooks.copy_(random_books)
    random_report = evaluate_phase_a(random_q, embeddings)
    return {
        **{f"oracle_{key}": value for key, value in trained.items()},
        "mismatched_mse": float(reconstruction_mse(embeddings, mismatched)),
        "mismatched_cosine": float(cosine_similarity(embeddings, mismatched)),
        "random_mse": random_report["mse"],
        "random_cosine": random_report["cosine"],
    }
