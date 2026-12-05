from __future__ import annotations

import math
import warnings

import pytest
import torch
from sklearn.exceptions import ConvergenceWarning

from medical_transformer.quantization import (
    FiniteScalarQuantizer,
    ProductQuantizer,
    QuantizerConfig,
    ResidualVectorQuantizer,
    VectorQuantizer,
    codebook_perplexity,
    codebook_usage,
    collect_condition_embeddings,
    cosine_similarity,
    dead_code_fraction,
    enumerate_joint_condition_ids,
    evaluate_discrete_state_coverage,
    evaluate_phase_a,
    evaluate_quantization_oracle,
    index_counts,
    initialize_pq_kmeans,
    initialize_rvq_kmeans,
    load_quantizer,
    reconstruction_mse,
    save_quantizer,
    sweep_pq_rate_distortion,
    train_phase_a,
)


def test_index_counts_single_factor_uniform() -> None:
    codebook_size = 4
    indices = torch.arange(codebook_size).repeat(3)
    counts = index_counts(indices, codebook_size)
    assert counts.shape == (1, codebook_size)
    assert torch.equal(
        counts[0], torch.full((codebook_size,), 3.0, dtype=torch.float64)
    )


def test_index_counts_multi_factor() -> None:
    indices = torch.tensor([[0, 1], [0, 1], [2, 1]])
    counts = index_counts(indices, codebook_size=3)
    assert counts.shape == (2, 3)
    assert torch.equal(counts[0], torch.tensor([2.0, 0.0, 1.0], dtype=torch.float64))
    assert torch.equal(counts[1], torch.tensor([0.0, 3.0, 0.0], dtype=torch.float64))


def test_usage_and_dead_codes() -> None:
    counts = torch.tensor(
        [[10.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]], dtype=torch.float64
    )
    usage = codebook_usage(counts)
    dead = dead_code_fraction(counts)
    assert usage[0].item() == pytest.approx(0.25)
    assert usage[1].item() == pytest.approx(1.0)
    assert dead[0].item() == pytest.approx(0.75)
    assert dead[1].item() == pytest.approx(0.0)


def test_perplexity_uniform_and_collapsed() -> None:
    codebook_size = 8
    uniform = torch.ones(1, codebook_size, dtype=torch.float64)
    collapsed = torch.zeros(1, codebook_size, dtype=torch.float64)
    collapsed[0, 3] = 100.0
    ppl_uniform = codebook_perplexity(uniform)
    ppl_collapsed = codebook_perplexity(collapsed)
    assert ppl_uniform[0].item() == pytest.approx(codebook_size)
    assert ppl_collapsed[0].item() == pytest.approx(1.0)


def test_reconstruction_mse_and_cosine() -> None:
    v = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    v_hat = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
    mse = reconstruction_mse(v, v_hat)
    cos = cosine_similarity(v, v_hat)
    assert mse.item() == pytest.approx(0.25)
    # first pair cosine 1, second pair cosine 0
    assert cos.item() == pytest.approx(0.5)


def test_masked_mse_ignores_padded_rows() -> None:
    v = torch.zeros(2, 3)
    v_hat = torch.tensor([[1.0, 1.0, 1.0], [0.0, 0.0, 0.0]])
    mask = torch.tensor([False, True])
    mse = reconstruction_mse(v, v_hat, mask=mask)
    assert mse.item() == pytest.approx(0.0)


def test_index_out_of_range_raises() -> None:
    with pytest.raises(ValueError, match="out of range"):
        index_counts(torch.tensor([0, 5]), codebook_size=4)


def test_quantizer_config_bitrate_and_pq_divisibility() -> None:
    config = QuantizerConfig(kind="rvq", dim=32, codebook_size=256, num_factors=8)
    config.validate()
    assert config.bitrate_bits() == pytest.approx(8 * math.log2(256))

    bad = QuantizerConfig(kind="pq", dim=32, num_factors=3)
    with pytest.raises(ValueError, match="divisible"):
        bad.validate()


def test_rvq_satisfies_protocol() -> None:
    quantizer = ResidualVectorQuantizer(
        dim=4, codebook_size=8, num_codebooks=2, use_ema=False
    )
    assert isinstance(quantizer, VectorQuantizer)


def test_rvq_single_book_codeword_roundtrip() -> None:
    torch.manual_seed(0)
    quantizer = ResidualVectorQuantizer(
        dim=4, codebook_size=8, num_codebooks=1, use_ema=False
    )
    quantizer.eval()
    indices = torch.tensor([[0], [3], [7]])
    v = quantizer.decode(indices)
    recovered = quantizer.encode(v)
    assert torch.equal(recovered, indices)
    mse = reconstruction_mse(v, quantizer.decode(recovered))
    assert mse.item() == pytest.approx(0.0, abs=1e-6)


def test_rvq_encode_is_deterministic_when_frozen() -> None:
    torch.manual_seed(1)
    quantizer = ResidualVectorQuantizer(dim=6, codebook_size=16, num_codebooks=2)
    quantizer.eval()
    v = torch.randn(5, 6)
    assert torch.equal(quantizer.encode(v), quantizer.encode(v))


def test_rvq_ste_backward_reaches_input() -> None:
    torch.manual_seed(2)
    quantizer = ResidualVectorQuantizer(dim=4, codebook_size=8, num_codebooks=2)
    quantizer.eval()
    v = torch.randn(3, 4, requires_grad=True)
    v_hat, _indices = quantizer(v)
    v_hat.sum().backward()
    assert v.grad is not None
    assert torch.isfinite(v.grad).all()
    assert v.grad.abs().sum().item() > 0


def test_rvq_more_books_lower_mse_after_training() -> None:
    torch.manual_seed(3)
    data = torch.randn(256, 4)

    def _fit(num_codebooks: int) -> float:
        quantizer = ResidualVectorQuantizer(
            dim=4,
            codebook_size=16,
            num_codebooks=num_codebooks,
            use_ema=False,
            reseed_dead_codes=False,
        )
        optimizer = torch.optim.Adam(quantizer.parameters(), lr=0.05)
        quantizer.train()
        for _ in range(40):
            optimizer.zero_grad()
            loss = quantizer.compute_losses(data)["loss"]
            loss.backward()
            optimizer.step()
        quantizer.eval()
        with torch.no_grad():
            return float(
                reconstruction_mse(data, quantizer.decode(quantizer.encode(data)))
            )

    mse_shallow = _fit(1)
    mse_deep = _fit(4)
    assert mse_deep < mse_shallow


def test_rvq_residual_energy_drops_after_training() -> None:
    torch.manual_seed(4)
    data = torch.randn(128, 3)
    quantizer = ResidualVectorQuantizer(
        dim=3,
        codebook_size=12,
        num_codebooks=3,
        use_ema=False,
        reseed_dead_codes=False,
    )
    optimizer = torch.optim.Adam(quantizer.parameters(), lr=0.05)
    quantizer.train()
    for _ in range(30):
        optimizer.zero_grad()
        quantizer.compute_losses(data)["loss"].backward()
        optimizer.step()
    quantizer.eval()
    energies = quantizer.residual_energies(data)
    assert energies[0] > energies[-1]
    assert torch.all(energies[1:] <= energies[:-1] + 1e-4)


def _tiny_condition_corpus():
    from dataset.medical_sequence_dataset import MedicalSequenceDataset
    from medical_transformer.artifacts import DatasetGenerationConfig, make_generator
    from medical_transformer.train import (
        TrainConfig,
        build_model,
        make_data_bundle,
        prepare_data_split,
    )

    config = DatasetGenerationConfig(n_sequences=16, max_steps=6)
    generator = make_generator(config)
    dataset = MedicalSequenceDataset.from_generator(
        generator, n_sequences=16, max_steps=6
    )
    split = prepare_data_split(dataset, seed=0)
    bundle = make_data_bundle(split, batch_size=4)
    model = build_model(
        TrainConfig(architecture="dual_cross", d_model=32, nhead=4, num_layers=1),
        split,
        torch.device("cpu"),
    )
    return model, bundle


def test_phase_a_collect_kmeans_train_and_roundtrip(tmp_path) -> None:
    model, bundle = _tiny_condition_corpus()
    embeddings = collect_condition_embeddings(model, bundle.train_loader)
    assert embeddings.ndim == 2
    assert embeddings.size(-1) == 32
    assert embeddings.size(0) > 0

    config = QuantizerConfig(kind="rvq", dim=32, codebook_size=8, num_factors=2)
    quantizer = ResidualVectorQuantizer.from_config(config, use_ema=True)
    initialize_rvq_kmeans(quantizer, embeddings, rng_seed=0)
    history = train_phase_a(quantizer, embeddings, num_epochs=2, batch_size=16, lr=1e-2)
    assert len(history) == 2
    report = evaluate_phase_a(quantizer, embeddings)
    assert report["mse"] >= 0.0
    assert -1.0 <= report["cosine"] <= 1.0
    assert len(report["usage"]) == 2

    ckpt = tmp_path / "rvq.pt"
    save_quantizer(ckpt, quantizer, config)
    loaded, loaded_config = load_quantizer(ckpt)
    assert loaded_config.num_factors == 2
    with torch.no_grad():
        assert torch.equal(
            loaded.encode(embeddings[:5]), quantizer.encode(embeddings[:5])
        )


def _duplicated_embeddings() -> torch.Tensor:
    base = torch.tensor(
        [
            [1.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 1.0],
        ]
    )
    return base.repeat_interleave(8, dim=0)


def _assert_distinct_report(report: dict) -> None:
    assert report["n_vectors"] == 16
    assert report["n_unique_vectors"] == 2
    assert report["requested_codebook_size"] == 8
    assert all(size <= 2 for size in report["effective_codebook_sizes"])


def test_rvq_kmeans_limits_clusters_to_distinct_rows() -> None:
    embeddings = _duplicated_embeddings()
    config = QuantizerConfig(
        kind="rvq",
        dim=4,
        codebook_size=8,
        num_factors=2,
    )
    quantizer = ResidualVectorQuantizer.from_config(config)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        initialize_rvq_kmeans(quantizer, embeddings, rng_seed=0)
    _assert_distinct_report(evaluate_phase_a(quantizer, embeddings))


def test_pq_kmeans_limits_clusters_to_distinct_rows() -> None:
    embeddings = _duplicated_embeddings()
    config = QuantizerConfig(
        kind="pq",
        dim=4,
        codebook_size=8,
        num_factors=2,
    )
    quantizer = ProductQuantizer.from_config(config)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        initialize_pq_kmeans(quantizer, embeddings, rng_seed=0)
    _assert_distinct_report(evaluate_phase_a(quantizer, embeddings))


def test_phase_a_training_is_reproducible_for_fixed_seed() -> None:
    embeddings = _duplicated_embeddings()
    quantizers = [
        ProductQuantizer(dim=4, codebook_size=4, num_subspaces=2) for _ in range(2)
    ]
    for quantizer in quantizers:
        initialize_pq_kmeans(quantizer, embeddings, rng_seed=7)
        train_phase_a(
            quantizer,
            embeddings,
            num_epochs=2,
            batch_size=3,
            rng_seed=11,
        )
    torch.testing.assert_close(
        quantizers[0].codebooks,
        quantizers[1].codebooks,
    )


def test_quantization_oracle_beats_negative_controls() -> None:
    torch.manual_seed(0)
    teacher = ResidualVectorQuantizer(
        dim=8, codebook_size=16, num_codebooks=2, use_ema=False, reseed_dead_codes=False
    )
    indices = torch.randint(0, 16, (256, 2))
    embeddings = teacher.decode(indices).detach()
    config = QuantizerConfig(kind="rvq", dim=8, codebook_size=16, num_factors=2)
    student = ResidualVectorQuantizer.from_config(
        config, use_ema=False, reseed_dead_codes=False
    )
    initialize_rvq_kmeans(student, embeddings, rng_seed=0)
    train_phase_a(student, embeddings, num_epochs=8, batch_size=64, lr=0.05)
    report = evaluate_quantization_oracle(student, embeddings, rng_seed=1)
    assert report["oracle_mse"] < report["mismatched_mse"]
    assert report["oracle_cosine"] > report["mismatched_cosine"]
    assert report["oracle_mse"] < report["random_mse"]


def test_pq_oracle_beats_mismatched_and_random_books() -> None:
    torch.manual_seed(3)
    quantizer = ProductQuantizer(
        dim=4,
        codebook_size=4,
        num_subspaces=2,
        use_ema=False,
    )
    indices = torch.cartesian_prod(torch.arange(4), torch.arange(4))
    embeddings = quantizer.decode(indices).detach()
    report = evaluate_quantization_oracle(
        quantizer,
        embeddings,
        rng_seed=5,
    )
    assert report["oracle_mse"] == pytest.approx(0.0, abs=1e-7)
    assert report["oracle_mse"] < report["mismatched_mse"]
    assert report["oracle_mse"] < report["random_mse"]


def test_pq_rejects_non_divisible_subspaces() -> None:
    with pytest.raises(ValueError, match="divisible"):
        ProductQuantizer(dim=8, codebook_size=4, num_subspaces=3)


def test_pq_encode_decode_recovers_indices() -> None:
    quantizer = ProductQuantizer(dim=8, codebook_size=8, num_subspaces=4, use_ema=False)
    quantizer.eval()
    indices = torch.tensor([[0, 1, 2, 3], [7, 6, 5, 4]])
    reconstructed = quantizer.decode(indices)
    recovered = quantizer.encode(reconstructed)
    assert torch.equal(recovered, indices)


def test_exhaustive_pq_coverage_separates_collapsed_books() -> None:
    targets = torch.tensor(
        [
            [0.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [1.0, 1.0],
        ]
    )
    quantizer = ProductQuantizer(
        dim=2,
        codebook_size=2,
        num_subspaces=2,
        use_ema=False,
    )
    with torch.no_grad():
        quantizer.codebooks.copy_(torch.tensor([[[0.0], [1.0]], [[0.0], [1.0]]]))
    report = evaluate_discrete_state_coverage(
        quantizer,
        targets,
        codebook_size=2,
        num_factors=2,
    )
    assert report["n_combinations"] == 4
    assert report["n_unique_decoded"] == 4
    assert report["nearest_l2_max"] == pytest.approx(0.0)

    with torch.no_grad():
        quantizer.codebooks.zero_()
    collapsed = evaluate_discrete_state_coverage(
        quantizer,
        targets,
        codebook_size=2,
        num_factors=2,
    )
    assert collapsed["n_unique_decoded"] == 1
    assert collapsed["collision_fraction"] == pytest.approx(0.75)
    assert collapsed["nearest_l2_mean"] > report["nearest_l2_mean"]


def test_joint_state_enumeration_excludes_pad() -> None:
    states = enumerate_joint_condition_ids(
        [4, 3, 5],
        feature_offsets=[7, 11, 20],
    )
    assert states.shape == (24, 3)
    assert torch.equal(states.min(dim=0).values, torch.tensor([7, 11, 20]))
    assert torch.equal(states.max(dim=0).values, torch.tensor([9, 12, 23]))


def test_joint_state_enumeration_rejects_oversized_space() -> None:
    with pytest.raises(ValueError, match="max_states"):
        enumerate_joint_condition_ids([101, 101, 101], max_states=100_000)


def test_exhaustive_coverage_rejects_large_lattice() -> None:
    quantizer = ProductQuantizer(dim=4, codebook_size=8, num_subspaces=4)
    with pytest.raises(ValueError, match="exceeding"):
        evaluate_discrete_state_coverage(
            quantizer,
            torch.randn(3, 4),
            codebook_size=8,
            num_factors=4,
            max_combinations=100,
        )


def test_pq_rate_distortion_sweep_reports_small_lattices() -> None:
    embeddings = _duplicated_embeddings()
    reports = sweep_pq_rate_distortion(
        embeddings,
        codebook_sizes=[2, 4],
        num_subspaces_values=[1, 2],
        max_combinations=32,
    )
    assert len(reports) == 4
    assert [report["bitrate_bits"] for report in reports] == sorted(
        report["bitrate_bits"] for report in reports
    )
    assert all("coverage" in report for report in reports)
    assert {
        (report["codebook_size"], report["num_subspaces"]) for report in reports
    } == {
        (2, 1),
        (4, 1),
        (2, 2),
        (4, 2),
    }


def test_pq_ste_passes_gradient() -> None:
    quantizer = ProductQuantizer(dim=6, codebook_size=8, num_subspaces=2)
    quantizer.eval()
    v = torch.randn(4, 6, requires_grad=True)
    v_hat, _indices = quantizer(v)
    v_hat.sum().backward()
    assert v.grad is not None
    assert torch.count_nonzero(v.grad) > 0


def test_pq_subspace_mse_and_rotation_roundtrip() -> None:
    torch.manual_seed(0)
    data = torch.randn(64, 8)
    quantizer = ProductQuantizer(
        dim=8, codebook_size=16, num_subspaces=4, use_ema=True, use_rotation=True
    )
    initialize_pq_kmeans(quantizer, data, rng_seed=0)
    torch.testing.assert_close(
        quantizer._unproject(quantizer._project(data)),
        data,
        atol=1e-4,
        rtol=1e-4,
    )
    quantizer.eval()
    per_sub = quantizer.subspace_reconstruction_mse(data)
    assert per_sub.shape == (4,)
    assert torch.all(per_sub >= 0)
    report = evaluate_phase_a(quantizer, data)
    assert "subspace_mse" in report
    assert "residual_energies" not in report


def test_fsq_round_and_ste() -> None:
    quantizer = FiniteScalarQuantizer(dim=8, latent_dim=4, levels=5)
    v = torch.randn(6, 8, requires_grad=True)
    v_hat, indices = quantizer(v)
    assert indices.shape == (6, 4)
    assert int(indices.min()) >= 0
    assert int(indices.max()) < 5
    v_hat.sum().backward()
    assert v.grad is not None
    decoded = quantizer.decode(indices)
    assert decoded.shape == (6, 8)


def test_fsq_phase_a_trains_projections() -> None:
    torch.manual_seed(0)
    data = torch.randn(64, 8)
    config = QuantizerConfig(kind="fsq", dim=8, codebook_size=5, num_factors=4)
    quantizer = FiniteScalarQuantizer.from_config(config)
    before = {
        k: v.clone()
        for k, v in quantizer.state_dict().items()
        if v.dtype.is_floating_point
    }
    train_phase_a(quantizer, data, num_epochs=2, batch_size=16, lr=1e-2)
    changed = any(
        not torch.equal(before[k], quantizer.state_dict()[k])
        for k in before
        if k in ("in_proj.weight", "out_proj.weight")
    )
    assert changed
    report = evaluate_phase_a(quantizer, data)
    assert report["mse"] >= 0.0


def test_initialize_quantizer_kmeans_is_seed_sensitive() -> None:
    from medical_transformer.quantization import initialize_quantizer_kmeans

    torch.manual_seed(0)
    embeddings = torch.randn(64, 8)
    first = ProductQuantizer(dim=8, codebook_size=4, num_subspaces=2)
    second = ProductQuantizer(dim=8, codebook_size=4, num_subspaces=2)
    same = ProductQuantizer(dim=8, codebook_size=4, num_subspaces=2)
    initialize_quantizer_kmeans(first, embeddings, rng_seed=0)
    initialize_quantizer_kmeans(second, embeddings, rng_seed=1)
    initialize_quantizer_kmeans(same, embeddings, rng_seed=0)
    assert not torch.equal(first.codebooks, second.codebooks)
    torch.testing.assert_close(first.codebooks, same.codebooks)


def test_initialize_quantizer_kmeans_rejects_fsq() -> None:
    from medical_transformer.quantization import initialize_quantizer_kmeans

    quantizer = FiniteScalarQuantizer(dim=8, latent_dim=4, levels=5)
    with pytest.raises(TypeError, match="FSQ"):
        initialize_quantizer_kmeans(quantizer, torch.randn(8, 8), rng_seed=0)


def test_permute_codebook_rows_keeps_row_set() -> None:
    from medical_transformer.quantization.oracle import permute_codebook_rows

    torch.manual_seed(0)
    quantizer = ProductQuantizer(dim=4, codebook_size=4, num_subspaces=2)
    shuffled = permute_codebook_rows(quantizer, rng_seed=3)
    original_rows = {
        book_idx: {tuple(row.tolist()) for row in quantizer.codebooks[book_idx]}
        for book_idx in range(quantizer.num_codebooks)
    }
    shuffled_rows = {
        book_idx: {tuple(row.tolist()) for row in shuffled.codebooks[book_idx]}
        for book_idx in range(shuffled.num_codebooks)
    }
    assert original_rows == shuffled_rows
    assert not torch.equal(quantizer.codebooks, shuffled.codebooks)
