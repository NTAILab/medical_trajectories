"""Regression tests for failures seen in the confirmatory codebook runs."""

from __future__ import annotations

import optuna
import pytest
import torch
from optuna.trial import TrialState

from dataset.medical_sequence_dataset import MedicalSequenceDataset
from decoders.index_decoder import IndexPredictionHeads
from medical_transformer.artifacts import DatasetGenerationConfig, make_generator
from medical_transformer.hyperopt import create_objective
from medical_transformer.quantization import (
    ProductQuantizer,
    ResidualVectorQuantizer,
    evaluate_phase_a,
    initialize_pq_kmeans,
    initialize_rvq_kmeans,
)
from medical_transformer.train import prepare_data_split


def _tiny_split():
    dataset_config = DatasetGenerationConfig(n_sequences=8, max_steps=4)
    generator = make_generator(dataset_config)
    dataset = MedicalSequenceDataset.from_generator(
        generator, n_sequences=8, max_steps=4
    )
    return prepare_data_split(dataset, val_ratio=0.25, seed=0)


def _subspace_separated_embeddings() -> torch.Tensor:
    """Eight subspaces, each with eight distinct centers. K=4 cannot cover them."""
    generator = torch.Generator().manual_seed(0)
    num_subspaces = 8
    centers_per_subspace = 8
    sub_dim = 4
    centers = torch.randn(
        num_subspaces, centers_per_subspace, sub_dim, generator=generator
    )
    centers = centers / centers.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    assignments = torch.randint(
        0, centers_per_subspace, (256, num_subspaces), generator=generator
    )
    parts = [
        centers[subspace, assignments[:, subspace]] for subspace in range(num_subspaces)
    ]
    return torch.cat(parts, dim=-1)


def test_pq_codebook_smaller_than_subspace_clusters_misses_cosine_floor() -> None:
    """Sep 27 Optuna winner: K=4 reconstructed at cosine 0.91 and failed the gate."""
    embeddings = _subspace_separated_embeddings()
    coarse = ProductQuantizer(
        dim=embeddings.size(-1), codebook_size=4, num_subspaces=8, use_ema=False
    )
    matched = ProductQuantizer(
        dim=embeddings.size(-1), codebook_size=8, num_subspaces=8, use_ema=False
    )
    initialize_pq_kmeans(coarse, embeddings, rng_seed=0)
    initialize_pq_kmeans(matched, embeddings, rng_seed=0)
    coarse_cosine = evaluate_phase_a(coarse, embeddings)["cosine"]
    matched_cosine = evaluate_phase_a(matched, embeddings)["cosine"]
    assert coarse_cosine < 0.95
    assert matched_cosine >= 0.95
    assert matched_cosine > coarse_cosine


def test_rvq_extra_books_collapse_after_the_data_is_explained() -> None:
    """Sep 18 RVQ: later residual books had effective size 1 while cosine stayed ~1."""
    centers = torch.eye(4, 8)
    embeddings = centers.repeat(20, 1)
    quantizer = ResidualVectorQuantizer(
        dim=8, codebook_size=4, num_codebooks=4, use_ema=False
    )
    initialize_rvq_kmeans(quantizer, embeddings, rng_seed=0)
    report = evaluate_phase_a(quantizer, embeddings)
    assert report["cosine"] >= 0.95
    assert report["effective_codebook_sizes"][0] == 4
    assert report["effective_codebook_sizes"][1:] == [1, 1, 1]


def test_rvq_greedy_decode_is_not_inverted_by_encode() -> None:
    """A residual recipe is not a unique code: encode(decode(indices)) can differ."""
    torch.manual_seed(1)
    quantizer = ResidualVectorQuantizer(
        dim=4, codebook_size=4, num_codebooks=3, use_ema=False
    )
    indices = torch.randint(0, quantizer.codebook_size, (64, quantizer.num_codebooks))
    recovered = quantizer.encode(quantizer.decode(indices))
    assert not torch.equal(recovered, indices)


def test_ar_depth_fits_teacher_indices_and_drops_them_when_free_running() -> None:
    """Sep 2 PQ: teacher index 0.91 vs free 0.35 under ar_depth."""
    torch.manual_seed(0)
    heads = IndexPredictionHeads(
        d_model=8,
        codebook_size=4,
        num_codebooks=2,
        mode="ar_depth",
        brick_dim=4,
    )
    codebooks = torch.randn(2, 4, 4)
    hidden = torch.randn(128, 8)
    book0 = torch.randint(0, 4, (128,))
    book1 = (book0 + 1) % 4
    targets = torch.stack([book0, book1], dim=-1)
    optimizer = torch.optim.Adam(heads.parameters(), lr=1e-2)
    for _ in range(300):
        optimizer.zero_grad()
        logits = heads(hidden, teacher_indices=targets, codebooks=codebooks)
        heads.compute_loss(logits, targets).backward()
        optimizer.step()

    heads.eval()
    with torch.no_grad():
        teacher_logits = heads(hidden, teacher_indices=targets, codebooks=codebooks)
        free_logits = heads(hidden, codebooks=codebooks)
    teacher_acc = (teacher_logits[1].argmax(dim=-1) == book1).float().mean()
    free_acc = (free_logits[1].argmax(dim=-1) == book1).float().mean()
    assert float(teacher_acc) > 0.95
    assert float(free_acc) < float(teacher_acc) - 0.2


def test_weak_phase_a_prunes_before_transformer_epochs(monkeypatch) -> None:
    split = _tiny_split()
    trained = {"called": False}

    def fake_warmup(*args, **kwargs):
        del args, kwargs
        return {"train": {"cosine": 0.99}, "validation": {"cosine": 0.91}}

    def fail_if_training(*args, **kwargs):
        del args, kwargs
        trained["called"] = True
        raise AssertionError("transformer epochs ran after a failed phase A")

    monkeypatch.setattr(
        "medical_transformer.hyperopt.warmup_codebook_if_needed", fake_warmup
    )
    monkeypatch.setattr(
        "medical_transformer.hyperopt.run_training_epochs", fail_if_training
    )
    objective = create_objective(
        split,
        torch.device("cpu"),
        num_epochs=1,
        architecture="dual_cross_pq",
        min_phase_a_cosine=0.95,
        phase_a_epochs=1,
    )
    study = optuna.create_study()
    study.optimize(objective, n_trials=1, show_progress_bar=False)
    assert study.trials[0].state == TrialState.PRUNED
    assert study.trials[0].user_attrs["phase_a_val_cosine"] == pytest.approx(0.91)
    assert trained["called"] is False


def test_late_cabinet_collapse_is_pruned_even_after_an_early_spike(monkeypatch) -> None:
    split = _tiny_split()

    class _Metrics:
        def __init__(self, cabinet_acc: float) -> None:
            self._cabinet_acc = cabinet_acc

        def compute(self) -> dict[str, float]:
            return {
                "loss": 1.0,
                "cabinet_acc": self._cabinet_acc,
                "cabinet_rollout_acc": 0.34,
            }

    def fake_train(*args, **kwargs):
        del args
        after_epoch = kwargs["after_epoch"]
        after_epoch(1, None, _Metrics(0.52))
        after_epoch(2, None, _Metrics(0.34))
        return []

    monkeypatch.setattr(
        "medical_transformer.hyperopt.warmup_codebook_if_needed",
        lambda *args, **kwargs: {
            "train": {"cosine": 0.99},
            "validation": {"cosine": 0.99},
        },
    )
    monkeypatch.setattr("medical_transformer.hyperopt.run_training_epochs", fake_train)
    objective = create_objective(
        split,
        torch.device("cpu"),
        num_epochs=2,
        architecture="dual_cross_fsq",
        min_phase_a_cosine=0.95,
        min_teacher_cabinet_acc=0.45,
        phase_a_epochs=1,
    )
    study = optuna.create_study()
    study.optimize(objective, n_trials=1, show_progress_bar=False)
    assert study.trials[0].state == TrialState.PRUNED
    assert study.trials[0].user_attrs["last_cabinet_acc"] == pytest.approx(0.34)


def test_missing_phase_a_report_does_not_skip_the_codebook_floor(monkeypatch) -> None:
    split = _tiny_split()

    monkeypatch.setattr(
        "medical_transformer.hyperopt.warmup_codebook_if_needed",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        "medical_transformer.hyperopt.run_training_epochs",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("transformer epochs ran without a phase A report")
        ),
    )
    objective = create_objective(
        split,
        torch.device("cpu"),
        num_epochs=1,
        architecture="dual_cross_pq",
        min_phase_a_cosine=0.95,
        phase_a_epochs=0,
    )
    study = optuna.create_study()
    study.optimize(objective, n_trials=1, show_progress_bar=False)
    assert study.trials[0].state == TrialState.PRUNED


def test_discrete_model_is_not_pruned_for_missing_phase_a(monkeypatch) -> None:
    split = _tiny_split()
    trained = {"called": False}

    monkeypatch.setattr(
        "medical_transformer.hyperopt.warmup_codebook_if_needed",
        lambda *args, **kwargs: None,
    )

    def mark_trained(*args, **kwargs):
        del args, kwargs
        trained["called"] = True
        return []

    monkeypatch.setattr(
        "medical_transformer.hyperopt.run_training_epochs", mark_trained
    )
    objective = create_objective(
        split,
        torch.device("cpu"),
        num_epochs=1,
        architecture="dual_cross",
        min_phase_a_cosine=0.95,
    )
    study = optuna.create_study()
    study.optimize(objective, n_trials=1, show_progress_bar=False)
    assert study.trials[0].state == TrialState.COMPLETE
    assert trained["called"] is True
