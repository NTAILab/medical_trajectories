from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import Any, Literal

import pandas as pd
import torch

from dataset.relation_diagnostics import RelationOracleReport
from medical_transformer.train import (
    DataBundle,
    TrainConfig,
    build_model,
    train_model,
)

ArchitectureName = Literal[
    "interleaved",
    "dual_cross",
    "dual_cross_rvq",
    "dual_cross_regression",
    "dual_cross_pq",
    "dual_cross_fsq",
]


def compare_architectures(
    data: DataBundle,
    config: TrainConfig,
    device: torch.device,
    *,
    architectures: Sequence[ArchitectureName] = ("interleaved", "dual_cross"),
    oracle: RelationOracleReport | None = None,
    track_rollout: bool = True,
    seed: int = 0,
) -> tuple[pd.DataFrame, dict[str, list[dict[str, Any]]]]:
    """
    Same-HP smoke compare on one split: no Optuna, no disjoint HPO/CV pools.

    Confirmatory comparison is ``python run_benchmark.py --mode confirmatory``.
    This helper keeps a shared ``TrainConfig`` and only swaps ``architecture``.

    Returns:
        summary: one row per architecture with key validation metrics and optional
                 oracle gap-closed scores.
        histories: per-architecture epoch records from training.
    """
    histories: dict[str, list[dict[str, Any]]] = {}
    rows: list[dict[str, Any]] = []

    for architecture in architectures:
        torch.manual_seed(seed)
        arch_config = replace(config, architecture=architecture)
        model = build_model(arch_config, data, device)
        epoch_records = train_model(
            model,
            data,
            arch_config,
            device,
            track_rollout=track_rollout,
            rng_seed=seed,
        )
        histories[architecture] = epoch_records

        final = epoch_records[-1]
        row: dict[str, Any] = {
            "architecture": architecture,
            "val_loss": final.get("val_loss"),
            "val_cabinet_acc": final.get("val_cabinet_acc"),
            "val_cabinet_rollout_acc": final.get("val_cabinet_rollout_acc"),
            "val_condition_acc": final.get("val_condition_acc"),
            "val_cabinet_perplexity": final.get("val_cabinet_perplexity"),
            "val_condition_perplexity": final.get("val_condition_perplexity"),
        }
        for key in (
            "val_index_acc",
            "val_free_index_acc",
            "val_embedding_cosine",
            "val_free_embedding_cosine",
            "val_oracle_embedding_cosine",
            "val_rollout_embedding_cosine",
            "val_oracle_readout_condition_acc",
            "val_cabinet_oracle_index_rollout_acc",
            "val_oracle_index_rollout_embedding_cosine",
            "val_gap_quant",
            "val_gap_model",
            "val_gap_model_free",
        ):
            row[key] = final.get(key)

        if oracle is not None and row["val_cabinet_acc"] is not None:
            row["oracle_cabinet_acc"] = oracle.cabinet_oracle_acc
            row["gap_closed_cabinet_acc"] = oracle.gap_closed_cabinet(
                float(row["val_cabinet_acc"])
            )
        if oracle is not None and row["val_cabinet_rollout_acc"] is not None:
            row["gap_closed_cabinet_rollout_acc"] = oracle.gap_closed_cabinet(
                float(row["val_cabinet_rollout_acc"])
            )

        rows.append(row)

    return pd.DataFrame(rows).set_index("architecture"), histories
