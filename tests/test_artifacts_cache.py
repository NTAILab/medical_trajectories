from __future__ import annotations

from pathlib import Path

import pytest
import torch

from dataset.medical_sequence_dataset import MedicalSequenceDataset
from medical_transformer.artifacts import (
    DataSplitConfig,
    DatasetGenerationConfig,
    OptunaRunConfig,
    _configs_match,
    _maybe_save_experiment,
    _subset_index_fingerprint,
    load_or_generate_dataset,
    load_or_run_optuna,
    load_or_train_model,
    make_generator,
)
from medical_transformer.train import TrainConfig, make_data_bundle, prepare_data_split


def test_load_or_train_model_cache_roundtrip(tmp_path: Path) -> None:
    dataset_config = DatasetGenerationConfig(n_sequences=16, max_steps=6)
    split_config = DataSplitConfig(val_ratio=0.25, seed=0)
    generator = make_generator(dataset_config)
    dataset = MedicalSequenceDataset.from_generator(
        generator, n_sequences=16, max_steps=6
    )
    split = prepare_data_split(
        dataset, val_ratio=split_config.val_ratio, seed=split_config.seed
    )
    bundle = make_data_bundle(split, batch_size=8)
    config = TrainConfig(
        architecture="dual_cross",
        d_model=32,
        nhead=4,
        num_layers=1,
        batch_size=8,
        num_epochs=1,
    )
    cache_dir = tmp_path / "artifacts"
    trained, first_records = load_or_train_model(
        bundle,
        config,
        torch.device("cpu"),
        dataset_config=dataset_config,
        split_config=split_config,
        cache_dir=cache_dir,
        force_retrain=True,
        track_rollout=False,
    )
    cached, second_records = load_or_train_model(
        bundle,
        config,
        torch.device("cpu"),
        dataset_config=dataset_config,
        split_config=split_config,
        cache_dir=cache_dir,
        force_retrain=False,
        track_rollout=False,
    )
    assert len(first_records) == 1
    assert len(second_records) == 1
    assert second_records[0]["epoch"] == first_records[0]["epoch"]
    assert second_records[0]["val_loss"] == pytest.approx(first_records[0]["val_loss"])
    assert (cache_dir / "training" / "model.pt").exists()
    trained.eval()
    cached.eval()
    batch = next(iter(bundle.val_loader))
    first_loss = trained.compute_losses(batch)["loss"]
    second_loss = cached.compute_losses(batch)["loss"]
    torch.testing.assert_close(first_loss, second_loss, atol=1e-5, rtol=1e-5)


def test_dataset_cache_roundtrip_and_missing_config(tmp_path: Path) -> None:
    config = DatasetGenerationConfig(n_sequences=6, max_steps=4, rng_seed=1)
    cache_dir = tmp_path / "cache"
    assert _configs_match(config.to_dict(), cache_dir, "dataset") is False
    first = load_or_generate_dataset(config, cache_dir=cache_dir, force_regenerate=True)
    second = load_or_generate_dataset(config, cache_dir=cache_dir)
    assert len(first) == len(second) == 6
    assert torch.equal(first[0]["conditions"], second[0]["conditions"])
    assert torch.equal(first[0]["cabinets"], second[0]["cabinets"])


def test_optuna_can_be_skipped_or_loaded_from_a_saved_trial(
    tmp_path: Path, monkeypatch
) -> None:
    import optuna

    dataset_config = DatasetGenerationConfig(n_sequences=8, max_steps=4)
    split_config = DataSplitConfig(val_ratio=0.25, seed=0)
    dataset = MedicalSequenceDataset.from_generator(
        make_generator(dataset_config), n_sequences=8, max_steps=4
    )
    split = prepare_data_split(dataset, val_ratio=0.25, seed=0)
    cache_dir = tmp_path / "optuna-cache"

    skipped, study = load_or_run_optuna(
        split,
        torch.device("cpu"),
        dataset_config=dataset_config,
        split_config=split_config,
        optuna_config=OptunaRunConfig(architecture="dual_cross"),
        final_epochs=3,
        run_search=False,
        cache_dir=cache_dir,
    )
    assert study is None
    assert skipped.num_epochs == 3
    assert skipped.architecture == "dual_cross"

    def fake_search(*_args, **_kwargs):
        found = optuna.create_study(direction="minimize")
        found.add_trial(
            optuna.trial.create_trial(
                params={"d_model": 32, "nhead": 4, "num_layers": 1},
                distributions={
                    "d_model": optuna.distributions.IntDistribution(8, 64),
                    "nhead": optuna.distributions.IntDistribution(1, 8),
                    "num_layers": optuna.distributions.IntDistribution(1, 4),
                },
                values=[0.4],
            )
        )
        return found

    monkeypatch.setattr(
        "medical_transformer.artifacts.run_hyperparameter_search", fake_search
    )
    searched, found = load_or_run_optuna(
        split,
        torch.device("cpu"),
        dataset_config=dataset_config,
        split_config=split_config,
        optuna_config=OptunaRunConfig(n_trials=1, architecture="dual_cross"),
        final_epochs=2,
        cache_dir=cache_dir,
    )
    assert found is not None
    assert searched.d_model == 32 and searched.num_epochs == 2
    cached, absent = load_or_run_optuna(
        split,
        torch.device("cpu"),
        dataset_config=dataset_config,
        split_config=split_config,
        optuna_config=OptunaRunConfig(n_trials=1, architecture="dual_cross"),
        final_epochs=2,
        cache_dir=cache_dir,
    )
    assert absent is None
    assert cached.d_model == 32 and cached.num_epochs == 2

    class _Indices:
        indices = [0, 1, 1]

    fingerprint = _subset_index_fingerprint(_Indices())
    assert fingerprint is not None and fingerprint["size"] == 3
    assert _subset_index_fingerprint(object()) is None


def test_experiment_manifest_requires_a_label(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="experiment_label"):
        _maybe_save_experiment(
            save_experiment=True,
            experiment_label=None,
            cache_dir=tmp_path,
            training_config={"train": {}},
            epoch_records=[],
            optuna_params=None,
        )
    _maybe_save_experiment(
        save_experiment=False,
        experiment_label=None,
        cache_dir=tmp_path,
        training_config={},
        epoch_records=[],
        optuna_params=None,
    )
    _maybe_save_experiment(
        save_experiment=True,
        experiment_label="run-a",
        cache_dir=tmp_path,
        training_config={"train": {"epochs": 1}},
        epoch_records=[{"epoch": 0, "val_loss": 1.0}],
        optuna_params={"d_model": 32},
    )
    manifest = (tmp_path / "experiments" / "run-a" / "manifest.json").read_text()
    assert "run-a" in manifest and "val_loss" in manifest


def test_incompatible_checkpoint_is_retrained(tmp_path: Path) -> None:
    dataset_config = DatasetGenerationConfig(n_sequences=8, max_steps=4)
    split_config = DataSplitConfig(val_ratio=0.25, seed=0)
    dataset = MedicalSequenceDataset.from_generator(
        make_generator(dataset_config), n_sequences=8, max_steps=4
    )
    split = prepare_data_split(dataset, val_ratio=0.25, seed=0)
    bundle = make_data_bundle(split, batch_size=4)
    config = TrainConfig(
        architecture="dual_cross",
        d_model=32,
        nhead=4,
        num_layers=1,
        batch_size=4,
        num_epochs=1,
    )
    cache_dir = tmp_path / "retrain"
    load_or_train_model(
        bundle,
        config,
        torch.device("cpu"),
        dataset_config=dataset_config,
        split_config=split_config,
        cache_dir=cache_dir,
        force_retrain=True,
        track_rollout=False,
    )
    torch.save({"unrelated": torch.zeros(1)}, cache_dir / "training" / "model.pt")
    retrained, records = load_or_train_model(
        bundle,
        config,
        torch.device("cpu"),
        dataset_config=dataset_config,
        split_config=split_config,
        cache_dir=cache_dir,
        force_retrain=False,
        track_rollout=False,
    )
    assert len(records) == 1
    assert "unrelated" not in retrained.state_dict()
    assert any(tensor.numel() > 1 for tensor in retrained.state_dict().values())
