from __future__ import annotations

import pytest
import torch

from medical_transformer.metrics import (
    Metrics,
    codebook_gap_decomposition,
    js_divergence,
    kl_divergence,
    levenshtein_distance,
    sequence_token_distribution,
)


def test_levenshtein_distance_basic_cases() -> None:
    assert levenshtein_distance([], []) == 0
    assert levenshtein_distance([1, 2, 3], []) == 3
    assert levenshtein_distance([1, 2, 3], [1, 2, 3]) == 0
    assert levenshtein_distance(list("kitten"), list("sitting")) == 3


def test_sequence_token_distribution_rejects_out_of_range() -> None:
    with pytest.raises(ValueError, match="out of range"):
        sequence_token_distribution([0, 3], num_classes=3)
    assert sequence_token_distribution([], num_classes=2) == [0.0, 0.0]
    assert sequence_token_distribution([0, 0, 1], num_classes=2) == [
        pytest.approx(2 / 3),
        pytest.approx(1 / 3),
    ]


def test_kl_and_js_require_equal_length() -> None:
    with pytest.raises(ValueError, match="same length"):
        kl_divergence([1.0], [0.5, 0.5])
    with pytest.raises(ValueError, match="same length"):
        js_divergence([1.0, 0.0], [1.0])
    identical = [0.5, 0.5]
    assert kl_divergence(identical, identical) == pytest.approx(0.0)
    assert js_divergence(identical, identical) == pytest.approx(0.0)


def test_codebook_gap_decomposition_splits_ceiling_and_predictor() -> None:
    gaps = codebook_gap_decomposition(pred_cosine=0.7, oracle_cosine=0.9)
    assert gaps["gap_quant"] == pytest.approx(0.1)
    assert gaps["gap_model"] == pytest.approx(0.2)


def _codebook_metrics() -> Metrics:
    return Metrics(
        num_cabinets=4,
        feature_cardinalities=[3],
        condition_feature_offsets=[0],
        track_codebook=True,
        codebook_size=4,
        num_codebooks=2,
    )


def _logits(correct: bool, books: int = 2) -> list[torch.Tensor]:
    logits = torch.zeros(2, 3, 4)
    logits[..., 0 if correct else 1] = 10.0
    return [logits.clone() for _ in range(books)]


def _update(
    metrics: Metrics,
    *,
    teacher_correct: bool,
    free_correct: bool,
    embedding_cosine: float = 0.9,
    free_embedding_cosine: float = 0.4,
    oracle_embedding_cosine: float = 0.95,
) -> None:
    metrics.update(
        cabinet_logits=torch.zeros(2, 3, 4),
        cabinet_targets=torch.ones(2, 3, dtype=torch.long),
        cabinet_mask=torch.ones(2, 3, dtype=torch.bool),
        condition_logits=[torch.zeros(2, 3, 3)],
        condition_targets=torch.zeros(2, 3, 1, dtype=torch.long),
        condition_mask=torch.ones(2, 3, dtype=torch.bool),
        loss=0.2,
        cabinet_loss=0.1,
        condition_loss=0.1,
        index_loss=0.1,
        index_logits=_logits(teacher_correct),
        free_index_logits=_logits(free_correct),
        teacher_indices=torch.zeros(2, 3, 2, dtype=torch.long),
        embedding_mse=0.05,
        embedding_cosine=embedding_cosine,
        free_embedding_cosine=free_embedding_cosine,
        oracle_embedding_cosine=oracle_embedding_cosine,
        oracle_readout_condition_acc=0.5,
    )


def test_teacher_and_free_index_acc_are_independent() -> None:
    metrics = _codebook_metrics()
    _update(metrics, teacher_correct=True, free_correct=False)
    computed = metrics.compute()
    assert computed["index_acc"] == pytest.approx(1.0)
    assert computed["free_index_acc"] == pytest.approx(0.0)
    assert computed["index_acc_per_book"][0] == pytest.approx(1.0)
    assert computed["free_index_acc_per_book"][1] == pytest.approx(0.0)


def test_index_acc_resets_between_epochs() -> None:
    metrics = _codebook_metrics()
    _update(metrics, teacher_correct=True, free_correct=True)
    assert metrics.compute()["index_acc"] == pytest.approx(1.0)
    metrics.reset()
    _update(metrics, teacher_correct=False, free_correct=True)
    computed = metrics.compute()
    assert computed["index_acc"] == pytest.approx(0.0)
    assert computed["free_index_acc"] == pytest.approx(1.0)


def test_free_embedding_cosine_resets_and_gap_uses_free_path() -> None:
    metrics = _codebook_metrics()
    _update(
        metrics,
        teacher_correct=True,
        free_correct=True,
        embedding_cosine=0.9,
        free_embedding_cosine=0.4,
        oracle_embedding_cosine=0.95,
    )
    first = metrics.compute()
    assert first["gap_quant"] == pytest.approx(0.05)
    assert first["gap_model"] == pytest.approx(0.05)
    assert first["gap_model_free"] == pytest.approx(0.55)

    metrics.reset()
    _update(
        metrics,
        teacher_correct=True,
        free_correct=True,
        embedding_cosine=0.8,
        free_embedding_cosine=0.2,
        oracle_embedding_cosine=1.0,
    )
    second = metrics.compute()
    assert second["embedding_cosine"] == pytest.approx(0.8)
    assert second["free_embedding_cosine"] == pytest.approx(0.2)
    assert second["gap_model_free"] == pytest.approx(0.8)


def test_visit_accuracy_needs_every_feature() -> None:
    metrics = Metrics(
        num_cabinets=3,
        feature_cardinalities=[2, 2],
        condition_feature_offsets=[0, 0],
        track_rollout=True,
    )
    # Step 0 matches both features. Step 1 misses feature 1.
    feature_0 = torch.zeros(1, 2, 2)
    feature_0[:, :, 0] = 10.0
    feature_1 = torch.zeros(1, 2, 2)
    feature_1[:, 0, 0] = 10.0
    feature_1[:, 1, 1] = 10.0
    targets = torch.zeros(1, 3, 2, dtype=torch.long)
    generated = targets.clone()
    generated[:, 2, 1] = 1
    metrics.update(
        cabinet_logits=torch.zeros(1, 2, 3),
        cabinet_targets=torch.zeros(1, 2, dtype=torch.long),
        cabinet_mask=torch.ones(1, 2, dtype=torch.bool),
        condition_logits=[feature_0, feature_1],
        condition_targets=targets[:, 1:, :],
        condition_mask=torch.ones(1, 2, dtype=torch.bool),
        loss=0.0,
        cabinet_loss=0.0,
        condition_loss=0.0,
        rollout_cabinets=torch.zeros(1, 2, dtype=torch.long),
        rollout_conditions=generated,
    )
    flat = metrics.flatten()
    assert flat["visit_acc"] == pytest.approx(0.5)
    assert flat["visit_rollout_acc"] == pytest.approx(0.5)
    assert flat["cond_acc_0"] == pytest.approx(1.0)


def test_condition_rollout_accuracy_uses_generated_states() -> None:
    metrics = Metrics(
        num_cabinets=3,
        feature_cardinalities=[2],
        condition_feature_offsets=[0],
        track_rollout=True,
    )
    targets = torch.tensor([[[0], [1], [0]]], dtype=torch.long)
    generated = torch.tensor([[[0], [1], [0]]], dtype=torch.long)
    metrics.update(
        cabinet_logits=torch.zeros(1, 2, 3),
        cabinet_targets=torch.zeros(1, 2, dtype=torch.long),
        cabinet_mask=torch.ones(1, 2, dtype=torch.bool),
        condition_logits=[torch.zeros(1, 2, 2)],
        condition_targets=targets[:, 1:, :],
        condition_mask=torch.ones(1, 2, dtype=torch.bool),
        loss=0.0,
        cabinet_loss=0.0,
        condition_loss=0.0,
        rollout_cabinets=torch.zeros(1, 2, dtype=torch.long),
        rollout_conditions=generated,
    )
    flat = metrics.flatten()
    assert flat["cond_rollout_acc_0"] == pytest.approx(1.0)
    assert flat["condition_rollout_acc"] == pytest.approx(1.0)


def test_flatten_emits_per_book_index_keys() -> None:
    metrics = _codebook_metrics()
    _update(metrics, teacher_correct=True, free_correct=False)
    flat = metrics.flatten(prefix="val_")
    assert flat["val_index_acc_book_0"] == pytest.approx(1.0)
    assert flat["val_free_index_acc_book_1"] == pytest.approx(0.0)
    assert "val_gap_model_free" in flat
