from __future__ import annotations

import math

import optuna
import pytest
import torch
from optuna.trial import TrialState

from dataset.medical_sequence_dataset import MedicalSequenceDataset
from medical_transformer.artifacts import DatasetGenerationConfig, make_generator
from medical_transformer.hyperopt import (
    _objective_value,
    pruner_for,
    reject_weak_cabinet_accuracy,
    reject_weak_phase_a,
    select_trial_value,
    run_hyperparameter_search,
    suggest_train_config,
    train_config_from_study,
)
from medical_transformer.train import prepare_data_split


def test_weak_phase_a_cosine_prunes_before_transformer_training() -> None:
    study = optuna.create_study()
    trial = study.ask()
    report = {"validation": {"cosine": 0.91}}
    with pytest.raises(optuna.TrialPruned):
        reject_weak_phase_a(trial, report, 0.95)
    assert trial.user_attrs["phase_a_val_cosine"] == pytest.approx(0.91)


def test_phase_a_floor_uses_validation_cosine_not_train() -> None:
    study = optuna.create_study()
    trial = study.ask()
    report = {"train": {"cosine": 0.99}, "validation": {"cosine": 0.91}}
    with pytest.raises(optuna.TrialPruned):
        reject_weak_phase_a(trial, report, 0.95)


def test_phase_a_cosine_at_the_floor_is_kept() -> None:
    study = optuna.create_study()
    trial = study.ask()
    reject_weak_phase_a(trial, {"validation": {"cosine": 0.95}}, 0.95)
    assert trial.user_attrs["phase_a_val_cosine"] == pytest.approx(0.95)


def test_codebook_trial_is_scored_on_the_last_epoch() -> None:
    assert select_trial_value(-0.40, -0.30, uses_codebook=True) == -0.30
    assert select_trial_value(-0.40, -0.30, uses_codebook=False) == -0.40


def test_codebook_search_does_not_prune_on_early_free_run() -> None:
    codebook = pruner_for("dual_cross_pq", 5)
    discrete = pruner_for("dual_cross", 5)
    assert codebook._n_warmup_steps == 6
    assert discrete._n_warmup_steps == 1


def test_collapsed_cabinet_accuracy_is_pruned() -> None:
    study = optuna.create_study()
    trial = study.ask()
    with pytest.raises(optuna.TrialPruned):
        reject_weak_cabinet_accuracy(trial, 0.34, 0.45)
    assert trial.user_attrs["last_cabinet_acc"] == pytest.approx(0.34)


def test_cabinet_accuracy_at_the_floor_is_kept() -> None:
    study = optuna.create_study()
    trial = study.ask()
    reject_weak_cabinet_accuracy(trial, 0.45, 0.45)
    assert trial.user_attrs["last_cabinet_acc"] == pytest.approx(0.45)


def test_rollout_objective_is_negated_for_minimization() -> None:
    assert (
        _objective_value(
            {"cabinet_rollout_acc": 0.9},
            "val_cabinet_rollout_acc",
        )
        == -0.9
    )


def test_suggest_train_config_omits_rvq_keys_for_dual_cross() -> None:
    study = optuna.create_study()
    trial = study.ask()
    config = suggest_train_config(trial, num_epochs=1, architecture="dual_cross")
    assert config.architecture == "dual_cross"
    assert "rvq_codebook_size" not in trial.params
    assert "index_prediction" not in trial.params


def test_suggest_train_config_includes_rvq_keys_for_dual_cross_rvq() -> None:
    study = optuna.create_study()
    trial = study.ask()
    config = suggest_train_config(trial, num_epochs=1, architecture="dual_cross_rvq")
    assert config.architecture == "dual_cross_rvq"
    assert "rvq_codebook_size" in trial.params
    assert "rvq_num_codebooks" in trial.params
    assert config.rvq_codebook_size == trial.params["rvq_codebook_size"]
    assert config.rvq_codebook_size in (4, 8, 16, 32)
    assert 2 <= config.rvq_num_codebooks <= 4
    assert config.index_prediction == "parallel"
    assert "index_prediction" not in trial.params
    assert trial.distributions["cabinet_loss_weight"].low == pytest.approx(1.0)


def test_discrete_search_can_downweight_cabinet_loss() -> None:
    study = optuna.create_study()
    trial = study.ask()
    suggest_train_config(trial, num_epochs=1, architecture="dual_cross")
    assert trial.distributions["cabinet_loss_weight"].low == pytest.approx(0.5)


def test_suggest_train_config_regression_has_weight_not_rvq_keys() -> None:
    study = optuna.create_study()
    trial = study.ask()
    config = suggest_train_config(
        trial, num_epochs=1, architecture="dual_cross_regression"
    )
    assert config.architecture == "dual_cross_regression"
    assert "regression_loss_weight" in trial.params
    assert "rvq_codebook_size" not in trial.params
    assert config.regression_loss_weight == trial.params["regression_loss_weight"]


def test_suggest_train_config_pq_subspaces_divide_d_model() -> None:
    study = optuna.create_study()
    trial = study.ask()
    config = suggest_train_config(trial, num_epochs=1, architecture="dual_cross_pq")
    assert config.architecture == "dual_cross_pq"
    assert "pq_num_subspaces" in trial.params
    assert "rvq_codebook_size" not in trial.params
    assert config.d_model % config.pq_num_subspaces == 0
    assert config.pq_codebook_size in (4, 8, 16, 32)
    assert config.index_prediction == "parallel"
    assert "index_prediction" not in trial.params


def test_suggest_train_config_fsq_has_levels_not_rvq() -> None:
    study = optuna.create_study()
    trial = study.ask()
    config = suggest_train_config(trial, num_epochs=1, architecture="dual_cross_fsq")
    assert config.architecture == "dual_cross_fsq"
    assert "fsq_levels" in trial.params
    assert "fsq_latent_dim" in trial.params
    assert "rvq_codebook_size" not in trial.params
    assert "pq_num_subspaces" not in trial.params
    assert config.index_prediction == "parallel"
    assert "index_prediction" not in trial.params


def test_run_hyperparameter_search_one_pq_trial_is_finite() -> None:
    dataset_config = DatasetGenerationConfig(n_sequences=16, max_steps=6)
    generator = make_generator(dataset_config)
    dataset = MedicalSequenceDataset.from_generator(
        generator, n_sequences=16, max_steps=6
    )
    split = prepare_data_split(dataset, val_ratio=0.25, seed=0)
    study = run_hyperparameter_search(
        split,
        torch.device("cpu"),
        n_trials=1,
        num_epochs=1,
        architecture="dual_cross_pq",
        phase_a_epochs=1,
        show_progress_bar=False,
        study_name="test_pq_hpo",
        seed=0,
        min_phase_a_cosine=None,
        min_teacher_cabinet_acc=None,
    )
    assert study.best_trial.state == TrialState.COMPLETE
    assert math.isfinite(study.best_value)
    config = train_config_from_study(study, num_epochs=1, architecture="dual_cross_pq")
    assert config.architecture == "dual_cross_pq"
    assert "phase_a_epochs" not in study.best_trial.params
    assert config.d_model % config.pq_num_subspaces == 0
    assert config.index_prediction == "parallel"
