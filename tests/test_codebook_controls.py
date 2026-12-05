from __future__ import annotations

import pytest
import torch

from dataset.medical_sequence_dataset import MedicalSequenceDataset
from medical_transformer.artifacts import DatasetGenerationConfig, make_generator
from medical_transformer.quantization import (
    FiniteScalarQuantizer,
    ResidualVectorQuantizer,
    evaluate_phase_a,
    evaluate_quantization_oracle,
    initialize_rvq_kmeans,
    train_phase_a,
)
from medical_transformer.train import (
    TrainConfig,
    build_model,
    make_data_bundle,
    prepare_data_split,
)


def _tiny_batch():
    config = DatasetGenerationConfig(n_sequences=16, max_steps=6)
    generator = make_generator(config)
    dataset = MedicalSequenceDataset.from_generator(
        generator, n_sequences=16, max_steps=6
    )
    split = prepare_data_split(dataset, seed=0)
    bundle = make_data_bundle(split, batch_size=8)
    return split, next(iter(bundle.train_loader))


def test_mismatched_teacher_indices_raise_index_loss() -> None:
    torch.manual_seed(0)
    split, batch = _tiny_batch()
    model = build_model(
        TrainConfig(
            architecture="dual_cross_rvq",
            d_model=32,
            nhead=4,
            num_layers=1,
            rvq_codebook_size=8,
            rvq_num_codebooks=2,
            phase_a_epochs=0,
        ),
        split,
        torch.device("cpu"),
    )
    optimizer = torch.optim.Adam(
        [param for param in model.parameters() if param.requires_grad], lr=1e-2
    )
    for _ in range(30):
        optimizer.zero_grad()
        model.compute_losses(batch)["index_loss"].backward()
        optimizer.step()

    model.eval()
    losses = model.compute_losses(batch)
    teacher = losses["teacher_indices"]
    mismatched = (teacher + 1) % model.quantizer.codebook_size
    mismatched_loss = model.index_heads.compute_loss(
        losses["index_logits"],
        mismatched,
        mask=batch["condition_mask"][:, 1:],
    )
    assert float(mismatched_loss.detach()) > float(losses["index_loss"].detach())


def test_oracle_mse_improves_with_more_rvq_books() -> None:
    torch.manual_seed(0)
    teacher = ResidualVectorQuantizer(
        dim=4, codebook_size=8, num_codebooks=4, use_ema=False, reseed_dead_codes=False
    )
    data = teacher.decode(torch.randint(0, 8, (256, 4))).detach()

    def fitted_mse(num_codebooks: int) -> float:
        student = ResidualVectorQuantizer(
            dim=4,
            codebook_size=8,
            num_codebooks=num_codebooks,
            use_ema=False,
            reseed_dead_codes=False,
        )
        initialize_rvq_kmeans(student, data, rng_seed=0)
        train_phase_a(student, data, num_epochs=6, batch_size=64, lr=0.05)
        return float(evaluate_phase_a(student, data)["mse"])

    assert fitted_mse(4) < fitted_mse(1)


def test_random_frozen_books_lose_to_trained_oracle() -> None:
    torch.manual_seed(0)
    teacher = ResidualVectorQuantizer(
        dim=8, codebook_size=16, num_codebooks=2, use_ema=False, reseed_dead_codes=False
    )
    data = teacher.decode(torch.randint(0, 16, (128, 2))).detach()
    student = ResidualVectorQuantizer(
        dim=8, codebook_size=16, num_codebooks=2, use_ema=False, reseed_dead_codes=False
    )
    initialize_rvq_kmeans(student, data, rng_seed=0)
    train_phase_a(student, data, num_epochs=6, batch_size=64, lr=0.05)
    report = evaluate_quantization_oracle(student, data, rng_seed=1)
    assert report["oracle_mse"] < report["random_mse"]
    assert report["oracle_cosine"] > report["mismatched_cosine"]


def test_dead_code_reseed_keeps_encode_decode_usable() -> None:
    quantizer = ResidualVectorQuantizer(
        dim=4,
        codebook_size=8,
        num_codebooks=2,
        use_ema=True,
        dead_code_threshold=1e6,
        reseed_dead_codes=True,
    )
    quantizer.train()
    vectors = torch.randn(32, 4)
    quantizer.compute_losses(vectors)
    quantizer.eval()
    indices = quantizer.encode(vectors)
    reconstructed = quantizer.decode(indices)
    assert reconstructed.shape == vectors.shape
    assert torch.isfinite(reconstructed).all()


def test_pq_train_config_rejects_undivisible_subspaces() -> None:
    config = TrainConfig(
        architecture="dual_cross_pq", d_model=32, nhead=4, pq_num_subspaces=3
    )
    with pytest.raises(ValueError, match="divide"):
        config.validate()


def test_fsq_unique_combinations_are_counted() -> None:
    torch.manual_seed(0)
    data = torch.randn(128, 8)
    fsq = FiniteScalarQuantizer(dim=8, latent_dim=4, levels=5)
    indices = fsq.encode(data)
    unique = torch.unique(indices, dim=0).size(0)
    possible = 5**4
    assert 1 <= unique <= min(data.size(0), possible)
