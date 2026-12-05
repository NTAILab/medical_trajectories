from __future__ import annotations

import math

import pytest
import torch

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
from medical_transformer.quantization.phase_a import load_quantizer
from medical_transformer.quantization.pq import ProductQuantizer
from medical_transformer.quantization.rvq import ResidualVectorQuantizer


def test_index_counts_histogram_and_validation() -> None:
    indices = torch.tensor([[0, 1], [0, 2], [1, 1]])
    counts = index_counts(indices, codebook_size=3)
    assert counts.shape == (2, 3)
    torch.testing.assert_close(
        counts[0], torch.tensor([2.0, 1.0, 0.0], dtype=torch.float64)
    )
    torch.testing.assert_close(
        counts[1], torch.tensor([0.0, 2.0, 1.0], dtype=torch.float64)
    )

    flat = index_counts(torch.tensor([0, 2, 2]), codebook_size=3)
    assert flat.shape == (1, 3)
    torch.testing.assert_close(
        flat[0], torch.tensor([1.0, 0.0, 2.0], dtype=torch.float64)
    )

    with pytest.raises(ValueError, match="codebook_size"):
        index_counts(torch.tensor([0]), codebook_size=0)
    with pytest.raises(ValueError, match="non-empty"):
        index_counts(torch.tensor([]), codebook_size=2)
    with pytest.raises(ValueError, match="out of range"):
        index_counts(torch.tensor([0, 3]), codebook_size=3)


def test_usage_dead_codes_and_perplexity() -> None:
    counts = torch.tensor([[4.0, 0.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
    torch.testing.assert_close(
        codebook_usage(counts), torch.tensor([0.5, 1.0], dtype=torch.float64)
    )
    torch.testing.assert_close(
        codebook_usage(counts, min_count=2),
        torch.tensor([0.25, 0.0], dtype=torch.float64),
    )
    torch.testing.assert_close(dead_code_fraction(counts), 1.0 - codebook_usage(counts))
    with pytest.raises(ValueError, match="min_count"):
        codebook_usage(counts, min_count=0)

    uniform = codebook_perplexity(torch.ones(1, 4))
    collapsed = codebook_perplexity(torch.tensor([[5.0, 0.0, 0.0]]))
    empty = codebook_perplexity(torch.zeros(1, 4))
    assert uniform.item() == pytest.approx(4.0)
    assert collapsed.item() == pytest.approx(1.0)
    assert math.isfinite(empty.item()) and empty.item() == pytest.approx(1.0)


def test_reconstruction_and_cosine_masks() -> None:
    v = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    hat = torch.tensor([[1.0, 0.0], [0.0, -1.0], [0.0, 0.0]])
    mask = torch.tensor([True, False, True])
    full = reconstruction_mse(v, hat)
    masked = reconstruction_mse(v, hat, mask)
    assert full.item() == pytest.approx(((0.0 + 2.0 + 1.0) / 3))
    assert masked.item() == pytest.approx(0.5)

    cosine = cosine_similarity(v, hat, mask)
    assert cosine.item() == pytest.approx(0.5)
    zeros = cosine_similarity(torch.zeros(2, 3), torch.zeros(2, 3))
    assert zeros.item() == 0.0
    none_masked = reconstruction_mse(v, hat, torch.zeros(3, dtype=torch.bool))
    assert none_masked.item() == 0.0

    with pytest.raises(ValueError, match="shape mismatch"):
        reconstruction_mse(v, hat[:, :1])
    with pytest.raises(ValueError, match="shape mismatch"):
        cosine_similarity(v, hat[:1])
    with pytest.raises(ValueError, match="mask shape"):
        reconstruction_mse(v, hat, torch.ones(2, dtype=torch.bool))


def test_quantizer_config_validation_and_bitrate() -> None:
    config = QuantizerConfig(kind="pq", dim=8, codebook_size=4, num_factors=2)
    assert config.bitrate_bits() == pytest.approx(4.0)
    assert config.to_dict()["kind"] == "pq"
    restored = QuantizerConfig.from_dict({**config.to_dict(), "ignored": True})
    assert restored == config

    with pytest.raises(ValueError, match="dim"):
        QuantizerConfig(dim=0).validate()
    with pytest.raises(ValueError, match="codebook_size"):
        QuantizerConfig(codebook_size=1).validate()
    with pytest.raises(ValueError, match="num_factors"):
        QuantizerConfig(num_factors=0).validate()
    with pytest.raises(ValueError, match="commitment_beta"):
        QuantizerConfig(commitment_beta=-0.1).validate()
    with pytest.raises(ValueError, match="divisible"):
        QuantizerConfig(kind="pq", dim=5, num_factors=2).validate()


@pytest.mark.parametrize(
    "factory, kwargs",
    [
        (ResidualVectorQuantizer, {"dim": 0, "codebook_size": 2, "num_codebooks": 1}),
        (ResidualVectorQuantizer, {"dim": 2, "codebook_size": 1, "num_codebooks": 1}),
        (ResidualVectorQuantizer, {"dim": 2, "codebook_size": 2, "num_codebooks": 0}),
        (
            ResidualVectorQuantizer,
            {"dim": 2, "codebook_size": 2, "num_codebooks": 1, "ema_decay": 1.0},
        ),
        (ProductQuantizer, {"dim": 0, "codebook_size": 2, "num_subspaces": 1}),
        (ProductQuantizer, {"dim": 3, "codebook_size": 2, "num_subspaces": 2}),
        (FiniteScalarQuantizer, {"dim": 0, "latent_dim": 2, "levels": 2}),
        (FiniteScalarQuantizer, {"dim": 4, "latent_dim": 0, "levels": 2}),
        (FiniteScalarQuantizer, {"dim": 4, "latent_dim": 2, "levels": 1}),
    ],
)
def test_quantizer_constructors_reject_bad_sizes(factory, kwargs) -> None:
    with pytest.raises(ValueError):
        factory(**kwargs)


def test_quantizers_reject_the_wrong_config_kind() -> None:
    with pytest.raises(ValueError, match="kind"):
        ResidualVectorQuantizer.from_config(
            QuantizerConfig(kind="pq", dim=4, num_factors=2)
        )
    with pytest.raises(ValueError, match="kind"):
        ProductQuantizer.from_config(QuantizerConfig(kind="rvq", dim=4, num_factors=2))
    with pytest.raises(ValueError, match="kind"):
        FiniteScalarQuantizer.from_config(
            QuantizerConfig(kind="rvq", dim=4, num_factors=2)
        )


def test_fsq_rejects_bad_shapes_and_masks_its_loss() -> None:
    quantizer = FiniteScalarQuantizer(dim=4, latent_dim=2, levels=3)
    data = torch.randn(5, 4)
    with pytest.raises(ValueError, match="last dim"):
        quantizer.encode(torch.randn(5, 3))
    with pytest.raises(ValueError, match="FSQ axes"):
        quantizer.decode(torch.zeros(5, 1, dtype=torch.long))

    mask = torch.tensor([True, False, True, False, True])
    loss = quantizer.compute_losses(data, mask)["loss"]
    per = (data - quantizer(data)[0]).pow(2).mean(dim=-1)
    assert loss.item() == pytest.approx(per[mask].mean().item())
    assert (
        quantizer.compute_losses(data, torch.zeros(5, dtype=torch.bool))["loss"].item()
        == 0.0
    )
    with pytest.raises(ValueError, match="mask shape"):
        quantizer.compute_losses(data, torch.ones(4, dtype=torch.bool))


def test_rvq_and_pq_reject_a_wrong_vector_width() -> None:
    rvq = ResidualVectorQuantizer(dim=4, codebook_size=2, num_codebooks=1)
    pq = ProductQuantizer(dim=4, codebook_size=2, num_subspaces=2)
    with pytest.raises(ValueError, match="last dim"):
        rvq.encode(torch.randn(3, 3))
    with pytest.raises(ValueError, match="last dim"):
        pq.encode(torch.randn(3, 5))
    with pytest.raises(ValueError, match="mask shape"):
        rvq.compute_losses(torch.randn(3, 4), torch.ones(2, dtype=torch.bool))


def test_load_quantizer_rejects_an_unknown_kind(tmp_path) -> None:
    path = tmp_path / "quantizer.pt"
    torch.save(
        {"config": {"kind": "nope", "dim": 4, "codebook_size": 4, "num_factors": 1}},
        path,
    )
    with pytest.raises(ValueError, match="unsupported quantizer kind"):
        load_quantizer(path)
