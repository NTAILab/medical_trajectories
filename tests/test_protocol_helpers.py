from __future__ import annotations

from dataclasses import replace

import pandas as pd
import pytest
import torch

from dataset.medical_sequence_dataset import MedicalSequenceDataset
from medical_transformer.artifacts import (
    DataSplitConfig,
    DatasetGenerationConfig,
    make_generator,
)
from medical_transformer.benchmark import (
    BenchmarkConfig,
    CodebookGateConfig,
    _index_pool_fingerprint,
    _mean_epoch_records,
    _mean_std,
    _optuna_track_rollout,
    _source_dataset,
    _validate_benchmark_config,
    assess_codebook_candidate,
    prepare_disjoint_hpo_and_cv,
)
from medical_transformer.hyperopt import _objective_value, train_config_from_params
from medical_transformer.train import (
    _validate_quantizer_checkpoint,
    data_split_from_indices,
    move_batch_to_device,
    prepare_data_split,
)
from medical_transformer.quantization.config import QuantizerConfig


def test_mean_std_handles_empty_single_and_sample() -> None:
    assert _mean_std([]) == (None, None)
    assert _mean_std([3.0]) == (3.0, 0.0)
    mean, std = _mean_std([1.0, 3.0])
    assert mean == pytest.approx(2.0)
    assert std == pytest.approx(2.0**0.5)
    assert _mean_std([float("nan"), float("inf")]) == (None, None)
    mean, std = _mean_std([1.0, float("nan"), 3.0])
    assert mean == pytest.approx(2.0)
    assert std == pytest.approx(2.0**0.5)


def test_mean_epoch_records_averages_numeric_and_keeps_other() -> None:
    histories = [
        [
            {"epoch": 0, "val_loss": 1.0, "architecture": "a"},
            {"epoch": 1, "val_loss": 3.0},
        ],
        [
            {"epoch": 0, "val_loss": 3.0, "architecture": "a"},
            {"epoch": 1, "val_loss": 5.0},
            {"epoch": 2},
        ],
    ]
    averaged = _mean_epoch_records(histories)
    assert len(averaged) == 2
    assert averaged[0]["val_loss"] == pytest.approx(2.0)
    assert averaged[1]["val_loss"] == pytest.approx(4.0)
    assert averaged[0]["architecture"] == "a"
    assert _mean_epoch_records([]) == []


def test_index_pool_fingerprint_is_order_sensitive() -> None:
    assert _index_pool_fingerprint(None) is None
    first = _index_pool_fingerprint([1, 2, 3])
    second = _index_pool_fingerprint([3, 2, 1])
    same = _index_pool_fingerprint([1, 2, 3])
    assert first is not None and second is not None and same is not None
    assert first["size"] == 3
    assert first["sha256"] != second["sha256"]
    assert first["sha256"] == same["sha256"]


def test_prepare_disjoint_hpo_and_cv_is_deterministic_and_covers_odd_n() -> None:
    dataset_config = DatasetGenerationConfig(n_sequences=25, max_steps=6)
    generator = make_generator(dataset_config)
    dataset = MedicalSequenceDataset.from_generator(
        generator, n_sequences=25, max_steps=6
    )
    split_a, cv_a = prepare_disjoint_hpo_and_cv(dataset, val_ratio=0.2, seed=4)
    split_b, cv_b = prepare_disjoint_hpo_and_cv(dataset, val_ratio=0.2, seed=4)
    hpo_a = set(split_a.train_dataset.indices) | set(split_a.val_dataset.indices)
    assert list(split_a.train_dataset.indices) == list(split_b.train_dataset.indices)
    assert cv_a == cv_b
    assert hpo_a.isdisjoint(cv_a)
    assert len(hpo_a) + len(cv_a) == 25
    assert len(hpo_a) == 12
    assert set(split_a.train_dataset.indices).isdisjoint(split_a.val_dataset.indices)


def test_optuna_track_rollout_follows_objective() -> None:
    loss_cfg = BenchmarkConfig(objective_metric="val_loss", track_rollout=True)
    rollout_cfg = BenchmarkConfig(
        objective_metric="val_cabinet_rollout_acc",
        track_rollout=True,
    )
    assert _optuna_track_rollout(loss_cfg) is False
    assert _optuna_track_rollout(rollout_cfg) is True


def test_validate_benchmark_config_rejects_negative_phase_a() -> None:
    with pytest.raises(ValueError, match="phase_a_epochs"):
        _validate_benchmark_config(BenchmarkConfig(phase_a_epochs=-1))


def test_objective_value_requires_rollout_metric() -> None:
    assert _objective_value({"loss": 0.4}, "val_loss") == pytest.approx(0.4)
    with pytest.raises(ValueError, match="track_rollout"):
        _objective_value({"loss": 0.4}, "val_cabinet_rollout_acc")


def test_train_config_from_params_overrides_architecture_and_epochs() -> None:
    config = train_config_from_params(
        {"d_model": 64, "nhead": 8, "architecture": "interleaved", "ignored": 1},
        num_epochs=3,
        architecture="dual_cross_pq",
    )
    assert config.architecture == "dual_cross_pq"
    assert config.num_epochs == 3
    assert config.d_model == 64


def test_codebook_gate_rejects_invalid_thresholds() -> None:
    folds = pd.DataFrame(
        {
            "repeat": [0],
            "fold": [0],
            "val_cabinet_rollout_acc": [0.3],
            "val_condition_acc": [0.7],
            "val_oracle_embedding_cosine": [0.99],
            "val_oracle_readout_condition_acc": [0.7],
        }
    )
    with pytest.raises(ValueError, match="bootstrap_samples"):
        assess_codebook_candidate(
            folds, folds, config=CodebookGateConfig(bootstrap_samples=0)
        )
    with pytest.raises(ValueError, match="min_oracle_embedding_cosine"):
        assess_codebook_candidate(
            folds, folds, config=CodebookGateConfig(min_oracle_embedding_cosine=1.5)
        )
    with pytest.raises(ValueError, match="rollout_noninferiority_margin"):
        assess_codebook_candidate(
            folds,
            folds,
            config=CodebookGateConfig(rollout_noninferiority_margin=-0.01),
        )


def test_data_split_from_indices_keeps_requested_membership() -> None:
    dataset_config = DatasetGenerationConfig(n_sequences=20, max_steps=6)
    generator = make_generator(dataset_config)
    dataset = MedicalSequenceDataset.from_generator(
        generator, n_sequences=20, max_steps=6
    )
    split = data_split_from_indices(dataset, [0, 2, 4], [1, 3])
    assert list(split.train_dataset.indices) == [0, 2, 4]
    assert list(split.val_dataset.indices) == [1, 3]
    assert _source_dataset(split) is dataset


def test_quantizer_checkpoint_checks_rotation_only_for_pq() -> None:
    pq_rot = QuantizerConfig(
        kind="pq", dim=32, codebook_size=8, num_factors=4, use_rotation=True
    )
    pq_plain = replace(pq_rot, use_rotation=False)
    with pytest.raises(ValueError, match="use_rotation"):
        _validate_quantizer_checkpoint(pq_rot, pq_plain)

    rvq_rot = QuantizerConfig(
        kind="rvq", dim=32, codebook_size=8, num_factors=2, use_rotation=True
    )
    rvq_plain = replace(rvq_rot, use_rotation=False)
    _validate_quantizer_checkpoint(rvq_rot, rvq_plain)


def test_move_batch_to_device_copies_tensors_only() -> None:
    batch = {
        "cabinets": torch.zeros(2, 3),
        "meta": "keep",
        "count": 3,
    }
    moved = move_batch_to_device(batch, torch.device("cpu"))
    assert torch.equal(moved["cabinets"], batch["cabinets"])
    assert moved["cabinets"].device.type == "cpu"
    assert moved["meta"] == "keep"
    assert moved["count"] == 3


def test_prepare_data_split_sizes_follow_val_ratio() -> None:
    dataset_config = DatasetGenerationConfig(n_sequences=20, max_steps=6)
    generator = make_generator(dataset_config)
    dataset = MedicalSequenceDataset.from_generator(
        generator, n_sequences=20, max_steps=6
    )
    split = prepare_data_split(dataset, val_ratio=0.25, seed=0)
    assert len(split.train_dataset) == 15
    assert len(split.val_dataset) == 5
    assert DataSplitConfig(val_ratio=0.25, seed=0).to_dict()["seed"] == 0
