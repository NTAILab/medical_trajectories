from __future__ import annotations

import pandas as pd
import torch

from dataset.medical_sequence_dataset import MedicalSequenceDataset
from medical_transformer.artifacts import DatasetGenerationConfig, make_generator
from dataset.relation_diagnostics import RelationOracleReport
from medical_transformer.compare import compare_architectures
from medical_transformer.train import TrainConfig, make_data_bundle, prepare_data_split


def test_compare_architectures_returns_one_row_per_architecture() -> None:
    dataset_config = DatasetGenerationConfig(n_sequences=16, max_steps=6)
    generator = make_generator(dataset_config)
    dataset = MedicalSequenceDataset.from_generator(
        generator, n_sequences=16, max_steps=6
    )
    split = prepare_data_split(dataset, val_ratio=0.25, seed=0)
    bundle = make_data_bundle(split, batch_size=8)
    config = TrainConfig(
        d_model=32,
        nhead=4,
        num_layers=1,
        batch_size=8,
        num_epochs=1,
    )
    oracle = RelationOracleReport(
        cabinet_oracle_acc=0.8,
        cabinet_random_acc=0.2,
        cabinet_oracle_cross_entropy_nats=0.5,
        cabinet_oracle_perplexity=1.6,
    )
    summary, histories = compare_architectures(
        bundle,
        config,
        torch.device("cpu"),
        architectures=("interleaved", "dual_cross"),
        oracle=oracle,
        track_rollout=False,
        seed=0,
    )
    assert set(summary.index) == {"interleaved", "dual_cross"}
    assert summary["oracle_cabinet_acc"].tolist() == [0.8, 0.8]
    assert "val_loss" in summary.columns
    assert "val_index_acc" in summary.columns
    assert len(histories["interleaved"]) == 1
    assert len(histories["dual_cross"]) == 1


def test_compare_architectures_records_pq_codebook_metrics() -> None:
    dataset_config = DatasetGenerationConfig(n_sequences=16, max_steps=6)
    generator = make_generator(dataset_config)
    dataset = MedicalSequenceDataset.from_generator(
        generator, n_sequences=16, max_steps=6
    )
    split = prepare_data_split(dataset, val_ratio=0.25, seed=0)
    bundle = make_data_bundle(split, batch_size=8)
    config = TrainConfig(
        d_model=32,
        nhead=4,
        num_layers=1,
        batch_size=8,
        num_epochs=1,
        phase_a_epochs=1,
        pq_codebook_size=8,
        pq_num_subspaces=4,
    )
    oracle = RelationOracleReport(
        cabinet_oracle_acc=0.8,
        cabinet_random_acc=0.2,
        cabinet_oracle_cross_entropy_nats=0.5,
        cabinet_oracle_perplexity=1.6,
    )
    summary, histories = compare_architectures(
        bundle,
        config,
        torch.device("cpu"),
        architectures=("dual_cross", "dual_cross_pq"),
        oracle=oracle,
        track_rollout=True,
        seed=0,
    )
    assert set(summary.index) == {"dual_cross", "dual_cross_pq"}
    assert pd.isna(summary.loc["dual_cross", "val_index_acc"])
    pq_index = float(summary.loc["dual_cross_pq", "val_index_acc"])
    assert 0.0 <= pq_index <= 1.0
    assert 0.0 <= float(summary.loc["dual_cross_pq", "val_free_index_acc"]) <= 1.0
    assert pd.notna(summary.loc["dual_cross_pq", "val_cabinet_rollout_acc"])
    assert pd.notna(summary.loc["dual_cross_pq", "gap_closed_cabinet_rollout_acc"])
    assert len(histories["dual_cross_pq"]) == 1
