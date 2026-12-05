from __future__ import annotations

import hashlib
import json
import shutil
import statistics
import uuid
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from optuna.trial import TrialState
from torch.utils.data import Subset

from dataset.medical_sequence_dataset import MedicalSequenceDataset
from dataset.relation_diagnostics import RelationOracleReport
from medical_transformer.artifacts import (
    DataSplitConfig,
    DatasetGenerationConfig,
    data_context_fingerprint,
)
from medical_transformer.hyperopt import (
    MIN_PHASE_A_COSINE,
    MIN_TEACHER_CABINET_ACC,
    ObjectiveMetric,
    run_hyperparameter_search,
    train_config_from_study,
)
from medical_transformer.metric_plots import (
    epoch_records_to_dataframe,
    make_training_metric_figures,
)
from medical_transformer.run_log import RunContext, logger
from medical_transformer.train import (
    DataSplit,
    TrainConfig,
    build_model,
    data_split_from_indices,
    iter_repeated_kfold_splits,
    make_data_bundle,
    train_model,
)

DEFAULT_BENCHMARK_DIR = Path("results_artifacts/benchmarks")
BENCHMARK_CACHE_SCHEMA_VERSION = 4
CODEBOOK_ARCHITECTURES = frozenset(
    {"dual_cross_rvq", "dual_cross_pq", "dual_cross_fsq"}
)
VECTOR_VARIANT_ARCHITECTURES = (
    "dual_cross",
    "dual_cross_rvq",
    "dual_cross_pq",
    "dual_cross_fsq",
    "dual_cross_regression",
)

_SUMMARY_METRIC_KEYS = (
    "val_loss",
    "val_cabinet_acc",
    "val_cabinet_rollout_acc",
    "val_condition_acc",
    "val_cabinet_perplexity",
    "val_condition_perplexity",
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
)


@dataclass
class BenchmarkConfig:
    optuna_trials: int = 20
    optuna_epochs: int = 5
    final_epochs: int = 10
    objective_metric: ObjectiveMetric = "val_loss"
    track_rollout: bool = True
    seed: int = 0
    phase_a_epochs: int = 2
    min_phase_a_cosine: float = MIN_PHASE_A_COSINE
    min_teacher_cabinet_acc: float = MIN_TEACHER_CABINET_ACC
    cv_folds: int = 5
    cv_repeats: int = 1
    force_rerun: bool = False
    output_dir: Path = field(default_factory=lambda: DEFAULT_BENCHMARK_DIR)
    study_name_prefix: str = "benchmark"

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["output_dir"] = str(self.output_dir)
        return payload

    def protocol_dict(self) -> dict[str, Any]:
        """Fingerprint fields that define the shared experiment protocol."""
        return {
            "cache_schema_version": BENCHMARK_CACHE_SCHEMA_VERSION,
            "optuna_trials": self.optuna_trials,
            "optuna_epochs": self.optuna_epochs,
            "final_epochs": self.final_epochs,
            "objective_metric": self.objective_metric,
            "track_rollout": self.track_rollout,
            "seed": self.seed,
            "phase_a_epochs": self.phase_a_epochs,
            "min_phase_a_cosine": self.min_phase_a_cosine,
            "min_teacher_cabinet_acc": self.min_teacher_cabinet_acc,
            "codebook_hpo_epoch": "last",
            "cv_folds": self.cv_folds,
            "cv_repeats": self.cv_repeats,
            "study_name_prefix": self.study_name_prefix,
        }


@dataclass
class BenchmarkResult:
    summary_df: pd.DataFrame
    histories: dict[str, list[dict[str, Any]]]
    run_dir: Path
    per_model_dirs: dict[str, Path]
    best_configs: dict[str, TrainConfig]
    figures: dict[str, plt.Figure] = field(default_factory=dict)


@dataclass(frozen=True)
class CodebookGateConfig:
    rollout_noninferiority_margin: float = 0.01
    min_oracle_embedding_cosine: float = 0.95
    oracle_readout_noninferiority_margin: float = 0.01
    bootstrap_samples: int = 10_000
    seed: int = 0


def assess_codebook_candidate(
    baseline_folds: pd.DataFrame,
    candidate_folds: pd.DataFrame,
    *,
    config: CodebookGateConfig = CodebookGateConfig(),
) -> dict[str, Any]:
    """Apply predeclared paired-CV gates to a codebook candidate."""
    if config.bootstrap_samples < 1:
        raise ValueError("bootstrap_samples must be >= 1")
    if config.rollout_noninferiority_margin < 0:
        raise ValueError("rollout_noninferiority_margin must be >= 0")
    if config.oracle_readout_noninferiority_margin < 0:
        raise ValueError("oracle_readout_noninferiority_margin must be >= 0")
    if not -1.0 <= config.min_oracle_embedding_cosine <= 1.0:
        raise ValueError("min_oracle_embedding_cosine must be in [-1, 1]")
    required_baseline = {
        "repeat",
        "fold",
        "val_cabinet_rollout_acc",
        "val_condition_acc",
    }
    required_candidate = required_baseline | {
        "val_oracle_embedding_cosine",
        "val_oracle_readout_condition_acc",
    }
    missing = (required_baseline - set(baseline_folds)) | (
        required_candidate - set(candidate_folds)
    )
    if missing:
        raise ValueError(f"candidate gate missing columns: {sorted(missing)}")

    key_columns = ["repeat", "fold"]
    baseline_keys = set(baseline_folds[key_columns].itertuples(index=False, name=None))
    candidate_keys = set(
        candidate_folds[key_columns].itertuples(index=False, name=None)
    )
    if baseline_keys != candidate_keys:
        raise ValueError(
            "candidate gate requires identical (repeat, fold) pairs; "
            f"baseline_only={sorted(baseline_keys - candidate_keys)}, "
            f"candidate_only={sorted(candidate_keys - baseline_keys)}"
        )

    for label, frame, columns in (
        ("baseline", baseline_folds, required_baseline),
        ("candidate", candidate_folds, required_candidate),
    ):
        try:
            finite = np.isfinite(frame[list(columns)].to_numpy(dtype=float)).all()
        except (TypeError, ValueError) as exc:
            raise ValueError(f"candidate gate {label} columns must be numeric") from exc
        if not finite:
            raise ValueError(f"candidate gate {label} columns must be finite")

    # Benchmark CSVs share the full summary schema, so baseline-only NaN
    # oracle columns must not force suffixes onto candidate oracle metrics.
    paired = baseline_folds[list(required_baseline)].merge(
        candidate_folds[list(required_candidate)],
        on=key_columns,
        suffixes=("_baseline", "_candidate"),
        validate="one_to_one",
    )
    if paired.empty:
        raise ValueError("candidate gate requires at least one paired CV fold")

    rollout_diff = (
        paired["val_cabinet_rollout_acc_candidate"]
        - paired["val_cabinet_rollout_acc_baseline"]
    ).to_numpy(dtype=float)
    rng = np.random.default_rng(config.seed)
    samples = rng.choice(
        rollout_diff,
        size=(config.bootstrap_samples, rollout_diff.size),
        replace=True,
    ).mean(axis=1)
    ci_low, ci_high = np.quantile(samples, [0.025, 0.975])
    oracle_cosine = float(paired["val_oracle_embedding_cosine"].mean())
    readout_diff = float(
        (
            paired["val_oracle_readout_condition_acc"]
            - paired["val_condition_acc_baseline"]
        ).mean()
    )

    gates = {
        "rollout_noninferior": bool(ci_low >= -config.rollout_noninferiority_margin),
        "oracle_embedding": bool(oracle_cosine >= config.min_oracle_embedding_cosine),
        "oracle_readout_noninferior": bool(
            readout_diff >= -config.oracle_readout_noninferiority_margin
        ),
    }
    return {
        "passed": all(gates.values()),
        "gates": gates,
        "n_paired_folds": int(len(paired)),
        "rollout_difference_mean": float(rollout_diff.mean()),
        "rollout_difference_ci95": [float(ci_low), float(ci_high)],
        "oracle_embedding_cosine_mean": oracle_cosine,
        "oracle_readout_difference_mean": readout_diff,
        "config": asdict(config),
    }


def save_codebook_candidate_gate(
    result: BenchmarkResult,
    *,
    baseline: str = "dual_cross",
    candidate: str = "dual_cross_pq",
    config: CodebookGateConfig = CodebookGateConfig(),
    filename: str = "decision_gate.json",
) -> dict[str, Any]:
    baseline_path = result.per_model_dirs[baseline] / "training" / "cv_fold_metrics.csv"
    candidate_path = (
        result.per_model_dirs[candidate] / "training" / "cv_fold_metrics.csv"
    )
    report = assess_codebook_candidate(
        pd.read_csv(baseline_path),
        pd.read_csv(candidate_path),
        config=config,
    )
    report.update({"baseline": baseline, "candidate": candidate})
    _write_json(result.run_dir / filename, report)
    return report


@dataclass(frozen=True)
class FailureModeConfig:
    """Localization heuristics, not promotion gates.

    Oracle cosine and readout margin match ``CodebookGateConfig``. Index
    collapse and injection margins are declared before the variants run
    and must not be changed after seeing that run's numbers.
    """

    min_oracle_embedding_cosine: float = 0.95
    index_collapse_margin: float = 0.20
    readout_noninferiority_margin: float = 0.01
    injection_margin: float = 0.05
    vector_drop_margin: float = 0.20


def vector_variant_configs(base: TrainConfig | None = None) -> list[TrainConfig]:
    """Discrete baseline plus parked RVQ / PQ / FSQ / regression variants."""
    template = TrainConfig() if base is None else base
    return [
        replace(template, architecture=name) for name in VECTOR_VARIANT_ARCHITECTURES
    ]


def _optional_metric(row: pd.Series, key: str) -> float | None:
    if key not in row.index:
        return None
    value = row[key]
    if pd.isna(value):
        return None
    return float(value)


def _dominant_codebook_failure(
    *,
    phase_a_ok: bool | None,
    index_collapse: bool | None,
    readout_fail: bool | None,
    injection_ok: bool | None,
) -> str:
    if phase_a_ok is False:
        return "phase_a"
    if injection_ok is False:
        return "injection"
    if index_collapse and readout_fail:
        return "index_and_readout"
    if index_collapse:
        return "index_prediction"
    if readout_fail:
        return "readout"
    return "none"


def classify_vector_variant_failures(
    summary_df: pd.DataFrame,
    *,
    baseline: str = "dual_cross",
    config: FailureModeConfig = FailureModeConfig(),
) -> dict[str, Any]:
    """Say whether each vector variant shares PQ's localized failure.

    Confirmatory PQ (``20260902_063459_c7657061_ba24``) passed Phase A and
    oracle-index injection, then failed on free-running index prediction
    and assembled-vector readout. RVQ and FSQ reuse those heads; regression
    has no index heads and can only share the readout / injected-vector
    problem.
    """
    if config.index_collapse_margin < 0:
        raise ValueError("index_collapse_margin must be >= 0")
    if config.injection_margin < 0:
        raise ValueError("injection_margin must be >= 0")
    if config.vector_drop_margin < 0:
        raise ValueError("vector_drop_margin must be >= 0")
    if config.readout_noninferiority_margin < 0:
        raise ValueError("readout_noninferiority_margin must be >= 0")
    if not -1.0 <= config.min_oracle_embedding_cosine <= 1.0:
        raise ValueError("min_oracle_embedding_cosine must be in [-1, 1]")

    rows = (
        summary_df.set_index("architecture")
        if "architecture" in summary_df.columns
        else summary_df
    )
    if baseline not in rows.index:
        raise ValueError(f"failure-mode report requires baseline '{baseline}'")

    baseline_row = rows.loc[baseline]
    baseline_rollout = _optional_metric(baseline_row, "val_cabinet_rollout_acc")
    baseline_condition = _optional_metric(baseline_row, "val_condition_acc")
    variants: dict[str, Any] = {}

    for architecture in rows.index:
        if architecture == baseline:
            continue
        row = rows.loc[architecture]
        rollout = _optional_metric(row, "val_cabinet_rollout_acc")
        if architecture in CODEBOOK_ARCHITECTURES:
            teacher_index = _optional_metric(row, "val_index_acc")
            free_index = _optional_metric(row, "val_free_index_acc")
            oracle_cosine = _optional_metric(row, "val_oracle_embedding_cosine")
            oracle_readout = _optional_metric(row, "val_oracle_readout_condition_acc")
            oracle_index_rollout = _optional_metric(
                row, "val_cabinet_oracle_index_rollout_acc"
            )
            phase_a_ok = (
                None
                if oracle_cosine is None
                else oracle_cosine >= config.min_oracle_embedding_cosine
            )
            index_collapse = (
                None
                if teacher_index is None or free_index is None
                else (teacher_index - free_index) >= config.index_collapse_margin
            )
            readout_fail = (
                None
                if oracle_readout is None or baseline_condition is None
                else (
                    oracle_readout - baseline_condition
                    < -config.readout_noninferiority_margin
                )
            )
            injection_ok = (
                None
                if oracle_index_rollout is None or rollout is None
                else (oracle_index_rollout - rollout) >= config.injection_margin
            )
            matches_pq = bool(
                phase_a_ok is True
                and index_collapse is True
                and readout_fail is True
                and injection_ok is True
            )
            variants[str(architecture)] = {
                "kind": "codebook",
                "phase_a_ok": phase_a_ok,
                "index_collapse": index_collapse,
                "readout_fail": readout_fail,
                "injection_ok": injection_ok,
                "matches_pq_localized_failure": matches_pq,
                "dominant_failure": _dominant_codebook_failure(
                    phase_a_ok=phase_a_ok,
                    index_collapse=index_collapse,
                    readout_fail=readout_fail,
                    injection_ok=injection_ok,
                ),
                "metrics": {
                    "val_cabinet_rollout_acc": rollout,
                    "val_index_acc": teacher_index,
                    "val_free_index_acc": free_index,
                    "val_oracle_embedding_cosine": oracle_cosine,
                    "val_oracle_readout_condition_acc": oracle_readout,
                    "val_cabinet_oracle_index_rollout_acc": oracle_index_rollout,
                },
            }
            continue

        teacher_cosine = _optional_metric(row, "val_embedding_cosine")
        rollout_cosine = _optional_metric(row, "val_rollout_embedding_cosine")
        condition_acc = _optional_metric(row, "val_condition_acc")
        vector_drop = (
            None
            if teacher_cosine is None or rollout_cosine is None
            else (teacher_cosine - rollout_cosine) >= config.vector_drop_margin
        )
        weak_vector = (
            None
            if teacher_cosine is None
            else teacher_cosine < config.min_oracle_embedding_cosine
        )
        if weak_vector:
            dominant = "weak_vector"
        elif vector_drop:
            dominant = "vector_rollout"
        else:
            dominant = "none"
        variants[str(architecture)] = {
            "kind": "regression",
            "phase_a_ok": None,
            "index_collapse": None,
            "readout_fail": None,
            "injection_ok": None,
            "matches_pq_localized_failure": False,
            "dominant_failure": dominant,
            "vector_teacher_ok": (None if weak_vector is None else (not weak_vector)),
            "vector_rollout_drop": vector_drop,
            "metrics": {
                "val_cabinet_rollout_acc": rollout,
                "val_condition_acc": condition_acc,
                "val_embedding_cosine": teacher_cosine,
                "val_rollout_embedding_cosine": rollout_cosine,
            },
        }

    codebook_matches = [
        item["matches_pq_localized_failure"]
        for item in variants.values()
        if item["kind"] == "codebook"
    ]
    if codebook_matches and all(codebook_matches):
        verdict = "all_codebook_variants"
    elif any(codebook_matches):
        verdict = "mixed"
    else:
        verdict = "none"

    return {
        "question": (
            "Do parked vector variants share PQ's localized failure "
            "(Phase A OK, free-running index collapse, readout gap, "
            "oracle-index injection OK)?"
        ),
        "baseline": baseline,
        "baseline_metrics": {
            "val_cabinet_rollout_acc": baseline_rollout,
            "val_condition_acc": baseline_condition,
        },
        "config": asdict(config),
        "same_problem": verdict,
        "variants": variants,
    }


def save_codebook_failure_modes(
    result: BenchmarkResult,
    *,
    baseline: str = "dual_cross",
    config: FailureModeConfig = FailureModeConfig(),
    gate_config: CodebookGateConfig = CodebookGateConfig(),
) -> dict[str, Any]:
    """Write ``failure_modes.json`` next to the leaderboard."""
    report = classify_vector_variant_failures(
        result.summary_df,
        baseline=baseline,
        config=config,
    )
    baseline_path = result.per_model_dirs[baseline] / "training" / "cv_fold_metrics.csv"
    for architecture, variant in report["variants"].items():
        if variant["kind"] != "codebook":
            continue
        candidate_path = (
            result.per_model_dirs[architecture] / "training" / "cv_fold_metrics.csv"
        )
        if not baseline_path.exists() or not candidate_path.exists():
            continue
        gate = assess_codebook_candidate(
            pd.read_csv(baseline_path),
            pd.read_csv(candidate_path),
            config=gate_config,
        )
        gate.update({"baseline": baseline, "candidate": architecture})
        variant["promotion_gate"] = gate
    _write_json(result.run_dir / "failure_modes.json", report)
    return report


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _short_hash(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, default=str).encode()
    return hashlib.sha256(encoded).hexdigest()[:8]


def _validate_unique_architectures(configs: Sequence[TrainConfig]) -> None:
    seen: set[str] = set()
    for config in configs:
        if config.architecture in seen:
            raise ValueError(
                f"Duplicate architecture '{config.architecture}' in configs; "
                "each TrainConfig must have a unique architecture for v1."
            )
        seen.add(config.architecture)


def _model_fingerprint(
    *,
    architecture: str,
    dataset_config: DatasetGenerationConfig,
    split_config: DataSplitConfig,
    data_split: DataSplit,
    benchmark: BenchmarkConfig,
    cv_pool_indices: Sequence[int] | None,
) -> dict[str, Any]:
    return {
        "architecture": architecture,
        "context": data_context_fingerprint(dataset_config, split_config, data_split),
        "protocol": benchmark.protocol_dict(),
        "cv_pool": _index_pool_fingerprint(cv_pool_indices),
    }


def prepare_disjoint_hpo_and_cv(
    dataset: MedicalSequenceDataset,
    *,
    val_ratio: float,
    seed: int,
) -> tuple[DataSplit, list[int]]:
    """Split a dataset into disjoint HPO and final-CV index pools."""
    generator = torch.Generator().manual_seed(seed)
    shuffled = torch.randperm(len(dataset), generator=generator).tolist()
    midpoint = len(shuffled) // 2
    hpo_pool = shuffled[:midpoint]
    cv_pool = shuffled[midpoint:]
    n_hpo_val = max(1, int(round(len(hpo_pool) * val_ratio)))
    hpo_val = hpo_pool[:n_hpo_val]
    hpo_train = hpo_pool[n_hpo_val:]
    return data_split_from_indices(dataset, hpo_train, hpo_val), cv_pool


def _index_pool_fingerprint(
    indices: Sequence[int] | None,
) -> dict[str, Any] | None:
    if indices is None:
        return None
    pool = list(indices)
    return {
        "size": len(pool),
        "sha256": hashlib.sha256(
            json.dumps(pool, separators=(",", ":")).encode()
        ).hexdigest(),
    }


def _validate_benchmark_config(benchmark: BenchmarkConfig) -> None:
    if benchmark.optuna_trials < 1:
        raise ValueError(f"optuna_trials must be >= 1, got {benchmark.optuna_trials}")
    if benchmark.optuna_epochs < 1:
        raise ValueError(f"optuna_epochs must be >= 1, got {benchmark.optuna_epochs}")
    if benchmark.final_epochs < 1:
        raise ValueError(f"final_epochs must be >= 1, got {benchmark.final_epochs}")
    if benchmark.cv_folds < 2:
        raise ValueError(f"cv_folds must be >= 2, got {benchmark.cv_folds}")
    if benchmark.cv_repeats < 1:
        raise ValueError(f"cv_repeats must be >= 1, got {benchmark.cv_repeats}")
    if benchmark.phase_a_epochs < 0:
        raise ValueError(f"phase_a_epochs must be >= 0, got {benchmark.phase_a_epochs}")
    if not 0.0 <= benchmark.min_teacher_cabinet_acc <= 1.0:
        raise ValueError(
            "min_teacher_cabinet_acc must be in [0, 1], "
            f"got {benchmark.min_teacher_cabinet_acc}"
        )
    if not -1.0 <= benchmark.min_phase_a_cosine <= 1.0:
        raise ValueError(
            "min_phase_a_cosine must be in [-1, 1], "
            f"got {benchmark.min_phase_a_cosine}"
        )
    if (
        benchmark.objective_metric == "val_cabinet_rollout_acc"
        and not benchmark.track_rollout
    ):
        raise ValueError(
            "objective_metric='val_cabinet_rollout_acc' requires track_rollout=True"
        )


def _source_dataset(data_split: DataSplit) -> MedicalSequenceDataset:
    train = data_split.train_dataset
    dataset = train.dataset if isinstance(train, Subset) else train
    if not isinstance(dataset, MedicalSequenceDataset):
        raise TypeError(
            "CV requires DataSplit backed by MedicalSequenceDataset, "
            f"got {type(dataset).__name__}"
        )
    return dataset


def _mean_std(values: Sequence[float]) -> tuple[float | None, float | None]:
    finite = [float(value) for value in values if np.isfinite(value)]
    if not finite:
        return None, None
    if len(finite) == 1:
        return finite[0], 0.0
    return statistics.fmean(finite), statistics.stdev(finite)


def _mean_epoch_records(
    histories: Sequence[list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    if not histories:
        return []
    n_epochs = min(len(records) for records in histories)
    averaged: list[dict[str, Any]] = []
    for epoch_idx in range(n_epochs):
        template = histories[0][epoch_idx]
        row: dict[str, Any] = {}
        for key, sample in template.items():
            values = [records[epoch_idx].get(key) for records in histories]
            if all(
                isinstance(v, (int, float)) and not isinstance(v, bool) for v in values
            ):
                row[key] = statistics.fmean(float(v) for v in values)  # type: ignore[arg-type]
            else:
                row[key] = sample
        averaged.append(row)
    return averaged


class NoCompletedTrialsError(RuntimeError):
    """A search finished with every trial pruned or failed."""

    def __init__(self, architecture: str) -> None:
        self.architecture = architecture
        super().__init__(f"[{architecture}] Optuna study has no completed trials")


def _require_best_trial(study: Any, architecture: str) -> Any:
    try:
        best_trial = study.best_trial
    except ValueError as exc:
        raise NoCompletedTrialsError(architecture) from exc
    if best_trial.state != TrialState.COMPLETE:
        raise ValueError(
            f"[{architecture}] Optuna best trial is not COMPLETE "
            f"(state={best_trial.state})"
        )
    return best_trial


def _refresh_summary_with_oracle(
    summary: dict[str, Any],
    epoch_records: list[dict[str, Any]],
    oracle: RelationOracleReport | None,
) -> dict[str, Any]:
    del epoch_records  # means already in summary; keep CV stds intact
    refreshed = dict(summary)
    if oracle is not None and refreshed.get("val_cabinet_acc") is not None:
        refreshed["oracle_cabinet_acc"] = oracle.cabinet_oracle_acc
        refreshed["gap_closed_cabinet_acc"] = oracle.gap_closed_cabinet(
            float(refreshed["val_cabinet_acc"])
        )
    if oracle is not None and refreshed.get("val_cabinet_rollout_acc") is not None:
        refreshed["gap_closed_cabinet_rollout_acc"] = oracle.gap_closed_cabinet(
            float(refreshed["val_cabinet_rollout_acc"])
        )
    return refreshed


def _write_json(path: Path, payload: dict[str, Any] | list[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str))


def _configs_match_file(path: Path, expected: dict[str, Any]) -> bool:
    if not path.exists():
        return False
    saved = json.loads(path.read_text())
    return saved == expected


def _optuna_track_rollout(benchmark: BenchmarkConfig) -> bool:
    return benchmark.objective_metric == "val_cabinet_rollout_acc"


def _summary_row(
    *,
    architecture: str,
    final: dict[str, Any],
    optuna_best_value: float | None,
    optuna_best_trial: int | None,
    oracle: RelationOracleReport | None,
    cv_folds: int | None = None,
    cv_repeats: int | None = None,
    cv_n_evals: int | None = None,
    metric_stds: dict[str, float | None] | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "architecture": architecture,
        "optuna_best_value": optuna_best_value,
        "optuna_best_trial": optuna_best_trial,
    }
    if cv_folds is not None:
        row["cv_folds"] = cv_folds
    if cv_repeats is not None:
        row["cv_repeats"] = cv_repeats
    if cv_n_evals is not None:
        row["cv_n_evals"] = cv_n_evals
    for key in _SUMMARY_METRIC_KEYS:
        row[key] = final.get(key)
        if metric_stds is not None and key in metric_stds:
            row[f"{key}_std"] = metric_stds[key]

    if oracle is not None and row.get("val_cabinet_acc") is not None:
        row["oracle_cabinet_acc"] = oracle.cabinet_oracle_acc
        row["gap_closed_cabinet_acc"] = oracle.gap_closed_cabinet(
            float(row["val_cabinet_acc"])
        )
    if oracle is not None and row.get("val_cabinet_rollout_acc") is not None:
        row["gap_closed_cabinet_rollout_acc"] = oracle.gap_closed_cabinet(
            float(row["val_cabinet_rollout_acc"])
        )
    return row


def _aggregate_cv_summary(
    *,
    architecture: str,
    fold_finals: Sequence[dict[str, Any]],
    optuna_best_value: float | None,
    optuna_best_trial: int | None,
    oracle: RelationOracleReport | None,
    cv_folds: int,
    cv_repeats: int,
) -> dict[str, Any]:
    means: dict[str, Any] = {}
    stds: dict[str, float | None] = {}
    for key in _SUMMARY_METRIC_KEYS:
        values = [
            float(final[key]) for final in fold_finals if final.get(key) is not None
        ]
        mean, std = _mean_std(values)
        means[key] = mean
        stds[key] = std
    return _summary_row(
        architecture=architecture,
        final=means,
        optuna_best_value=optuna_best_value,
        optuna_best_trial=optuna_best_trial,
        oracle=oracle,
        cv_folds=cv_folds,
        cv_repeats=cv_repeats,
        cv_n_evals=len(fold_finals),
        metric_stds=stds,
    )


def _load_cached_model_run(
    model_dir: Path,
    fingerprint: dict[str, Any],
) -> tuple[TrainConfig, list[dict[str, Any]], dict[str, Any]] | None:
    fingerprint_path = model_dir / "fingerprint.json"
    summary_path = model_dir / "summary.json"
    records_path = model_dir / "training" / "epoch_records.csv"
    fold_metrics_path = model_dir / "training" / "cv_fold_metrics.csv"
    phase_a_reports_path = model_dir / "training" / "phase_a_fold_reports.json"
    final_config_path = model_dir / "training" / "config.json"
    requires_phase_a_report = (
        str(fingerprint.get("architecture", "")).startswith("dual_cross_")
        and fingerprint.get("architecture") != "dual_cross_regression"
        and fingerprint.get("protocol", {}).get("phase_a_epochs", 0) > 0
    )

    if not (
        _configs_match_file(fingerprint_path, fingerprint)
        and summary_path.exists()
        and records_path.exists()
        and fold_metrics_path.exists()
        and final_config_path.exists()
        and (not requires_phase_a_report or phase_a_reports_path.exists())
    ):
        return None

    final_config = TrainConfig.from_dict(json.loads(final_config_path.read_text()))
    epoch_records = pd.read_csv(records_path).to_dict(orient="records")
    summary = json.loads(summary_path.read_text())
    return final_config, epoch_records, summary


def _append_index_rows(
    output_dir: Path,
    *,
    benchmark_id: str,
    rows: list[dict[str, Any]],
) -> None:
    index_path = output_dir / "index.csv"
    frame = pd.DataFrame([{**row, "benchmark_id": benchmark_id} for row in rows])
    if index_path.exists():
        existing = pd.read_csv(index_path)
        frame = pd.concat([existing, frame], ignore_index=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(index_path, index=False)


def plot_benchmark_overlays(
    histories: dict[str, list[dict[str, Any]]],
) -> dict[str, plt.Figure]:
    """Overlay key validation curves across models."""
    metrics = [
        ("val_loss", "Validation loss", "loss"),
        ("val_cabinet_acc", "Validation cabinet accuracy", "accuracy"),
        ("val_cabinet_rollout_acc", "Validation cabinet rollout accuracy", "accuracy"),
        ("val_condition_acc", "Validation condition accuracy", "accuracy"),
    ]
    figures: dict[str, plt.Figure] = {}

    for column, title, ylabel in metrics:
        fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
        plotted = False
        for architecture, records in histories.items():
            df = epoch_records_to_dataframe(records)
            if column not in df.columns:
                continue
            ax.plot(df.index, df[column], marker="o", markersize=3, label=architecture)
            plotted = True
        if not plotted:
            plt.close(fig)
            continue
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="best")
        figures[column] = fig

    return figures


def show_benchmark_result(result: BenchmarkResult) -> BenchmarkResult:
    """Display summary and figures (notebook-friendly)."""
    for figure in result.figures.values():
        figure.show()
    return result


def _copy_tree(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)


def _run_one_model(
    *,
    input_config: TrainConfig,
    data_split: DataSplit,
    device: torch.device,
    benchmark: BenchmarkConfig,
    dataset_config: DatasetGenerationConfig,
    split_config: DataSplitConfig,
    cache_dir: Path,
    model_dir: Path,
    oracle: RelationOracleReport | None,
    cv_pool_indices: Sequence[int] | None,
) -> tuple[TrainConfig, list[dict[str, Any]], dict[str, Any], bool]:
    architecture = input_config.architecture
    fingerprint = _model_fingerprint(
        architecture=architecture,
        dataset_config=dataset_config,
        split_config=split_config,
        data_split=data_split,
        benchmark=benchmark,
        cv_pool_indices=cv_pool_indices,
    )
    durable_dir = cache_dir / f"{architecture}_{_short_hash(fingerprint)}"

    if not benchmark.force_rerun:
        cached = _load_cached_model_run(durable_dir, fingerprint)
        if cached is not None:
            final_config, epoch_records, summary = cached
            summary = _refresh_summary_with_oracle(summary, epoch_records, oracle)
            _copy_tree(durable_dir, model_dir)
            # Keep run-dir summary in sync with refreshed oracle gaps.
            _write_json(model_dir / "summary.json", summary)
            logger.info(
                "[%s] loaded cached benchmark run from %s",
                architecture,
                durable_dir,
            )
            return final_config, epoch_records, summary, True

    logger.info(
        "[%s] running Optuna (%s trials)...",
        architecture,
        benchmark.optuna_trials,
    )
    study = run_hyperparameter_search(
        data_split,
        device,
        n_trials=benchmark.optuna_trials,
        num_epochs=benchmark.optuna_epochs,
        objective_metric=benchmark.objective_metric,
        track_rollout=_optuna_track_rollout(benchmark),
        study_name=f"{benchmark.study_name_prefix}_{architecture}",
        seed=benchmark.seed,
        architecture=architecture,
        phase_a_epochs=benchmark.phase_a_epochs,
        min_phase_a_cosine=benchmark.min_phase_a_cosine,
        min_teacher_cabinet_acc=benchmark.min_teacher_cabinet_acc,
    )
    best_trial = _require_best_trial(study, architecture)
    final_config = replace(
        train_config_from_study(
            study,
            num_epochs=benchmark.final_epochs,
            architecture=architecture,
        ),
        phase_a_epochs=benchmark.phase_a_epochs,
    )

    logger.info(
        "[%s] final CV train (%s folds × %s repeats, %s epochs each)...",
        architecture,
        benchmark.cv_folds,
        benchmark.cv_repeats,
        benchmark.final_epochs,
    )
    source_dataset = _source_dataset(data_split)
    fold_histories: list[list[dict[str, Any]]] = []
    fold_metric_rows: list[dict[str, Any]] = []
    phase_a_fold_reports: list[dict[str, Any]] = []
    first_model_state: dict[str, Any] | None = None

    for repeat_idx, fold_idx, fold_split in iter_repeated_kfold_splits(
        source_dataset,
        n_folds=benchmark.cv_folds,
        n_repeats=benchmark.cv_repeats,
        seed=benchmark.seed,
        sample_indices=cv_pool_indices,
    ):
        # Pair architectures on both data and stochastic training conditions.
        fold_seed = benchmark.seed + repeat_idx * benchmark.cv_folds + fold_idx
        torch.manual_seed(fold_seed)
        data = make_data_bundle(fold_split, batch_size=final_config.batch_size)
        model = build_model(final_config, data, device)
        epoch_records = train_model(
            model,
            data,
            final_config,
            device,
            track_rollout=benchmark.track_rollout,
            rng_seed=fold_seed,
        )
        if not epoch_records:
            raise RuntimeError(
                f"[{architecture}] final CV train produced no epoch records "
                f"(repeat={repeat_idx}, fold={fold_idx})"
            )
        fold_histories.append(epoch_records)
        if model.phase_a_report is not None:
            phase_a_fold_reports.append(
                {
                    "repeat": repeat_idx,
                    "fold": fold_idx,
                    **model.phase_a_report,
                }
            )
        fold_metric_rows.append(
            {
                "repeat": repeat_idx,
                "fold": fold_idx,
                **{key: epoch_records[-1].get(key) for key in _SUMMARY_METRIC_KEYS},
            }
        )
        if first_model_state is None:
            first_model_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }

    epoch_records = _mean_epoch_records(fold_histories)
    if not epoch_records:
        raise RuntimeError(f"[{architecture}] CV aggregation produced no epoch records")
    if first_model_state is None:
        raise RuntimeError(f"[{architecture}] CV produced no model checkpoint")

    if durable_dir.exists():
        shutil.rmtree(durable_dir)
    durable_dir.mkdir(parents=True, exist_ok=True)
    _write_json(durable_dir / "input_config.json", input_config.to_dict())
    _write_json(durable_dir / "fingerprint.json", fingerprint)
    _write_json(
        durable_dir / "optuna" / "best_params.json",
        dict(best_trial.params),
    )
    _write_json(
        durable_dir / "optuna" / "study_summary.json",
        {
            "best_trial": best_trial.number,
            "best_value": best_trial.value,
            "n_trials": len(study.trials),
            "objective_metric": benchmark.objective_metric,
        },
    )
    _write_json(durable_dir / "training" / "config.json", final_config.to_dict())
    records_path = durable_dir / "training" / "epoch_records.csv"
    pd.DataFrame(epoch_records).to_csv(records_path, index=False)
    pd.DataFrame(fold_metric_rows).to_csv(
        durable_dir / "training" / "cv_fold_metrics.csv",
        index=False,
    )
    if phase_a_fold_reports:
        _write_json(
            durable_dir / "training" / "phase_a_fold_reports.json",
            phase_a_fold_reports,
        )
    torch.save(first_model_state, durable_dir / "training" / "model.pt")

    summary = _aggregate_cv_summary(
        architecture=architecture,
        fold_finals=[row for row in fold_metric_rows],
        optuna_best_value=best_trial.value,
        optuna_best_trial=best_trial.number,
        oracle=oracle,
        cv_folds=benchmark.cv_folds,
        cv_repeats=benchmark.cv_repeats,
    )
    _write_json(durable_dir / "summary.json", summary)

    for name, figure in make_training_metric_figures(epoch_records).items():
        figure.savefig(durable_dir / "training" / f"{name}.png", dpi=120)
        plt.close(figure)

    _copy_tree(durable_dir, model_dir)
    logger.info("[%s] saved artifacts to %s", architecture, model_dir)
    return final_config, epoch_records, summary, False


def run_benchmark(
    configs: Sequence[TrainConfig],
    data_split: DataSplit,
    device: torch.device,
    *,
    benchmark: BenchmarkConfig,
    dataset_config: DatasetGenerationConfig,
    split_config: DataSplitConfig,
    oracle: RelationOracleReport | None = None,
    cv_pool_indices: Sequence[int] | None = None,
) -> BenchmarkResult:
    """
    Optuna-per-config on the shared split, then repeated k-fold final train.

    Each input TrainConfig contributes identity fields (currently ``architecture``).
    Hyperparameters are searched by Optuna independently per config on ``data_split``;
    the final train evaluates those HPs with ``cv_folds`` × ``cv_repeats`` splits
    of the underlying dataset. Input HP values are not frozen during search.
    """
    if not configs:
        raise ValueError("configs must be non-empty")
    _validate_unique_architectures(configs)
    _validate_benchmark_config(benchmark)

    output_dir = Path(benchmark.output_dir)
    cache_dir = output_dir / "cache"
    protocol_payload = {
        "protocol": benchmark.protocol_dict(),
        "architectures": [c.architecture for c in configs],
        "dataset": dataset_config.to_dict(),
        "split": split_config.to_dict(),
        "cv_pool": _index_pool_fingerprint(cv_pool_indices),
    }
    benchmark_id = (
        f"{_utc_now().strftime('%Y%m%d_%H%M%S')}_"
        f"{_short_hash(protocol_payload)}_{uuid.uuid4().hex[:4]}"
    )
    run_dir = output_dir / benchmark_id
    run_dir.mkdir(parents=True, exist_ok=False)
    run_log = RunContext(
        run_id=benchmark_id,
        log_dir=run_dir,
        phase="benchmark",
        metadata={"architectures": [config.architecture for config in configs]},
    )
    run_log.__enter__()

    histories: dict[str, list[dict[str, Any]]] = {}
    per_model_dirs: dict[str, Path] = {}
    best_configs: dict[str, TrainConfig] = {}
    summary_rows: list[dict[str, Any]] = []
    search_failures: list[str] = []

    try:
        for input_config in configs:
            architecture = input_config.architecture
            model_dir = run_dir / "models" / architecture
            try:
                with run_log.step(
                    "benchmark.model",
                    architecture=architecture,
                    paths={"model_dir": str(model_dir)},
                ):
                    final_config, epoch_records, summary, cached = _run_one_model(
                        input_config=input_config,
                        data_split=data_split,
                        device=device,
                        benchmark=benchmark,
                        dataset_config=dataset_config,
                        split_config=split_config,
                        cache_dir=cache_dir,
                        model_dir=model_dir,
                        oracle=oracle,
                        cv_pool_indices=cv_pool_indices,
                    )
                    if cached:
                        run_log.event(
                            phase="benchmark.model",
                            status="cached",
                            message=f"{architecture} loaded from cache",
                            architecture=architecture,
                        )
            except NoCompletedTrialsError as exc:
                search_failures.append(architecture)
                model_dir.mkdir(parents=True, exist_ok=True)
                _write_json(
                    model_dir / "search_failed.json",
                    {"architecture": architecture, "error": str(exc)},
                )
                logger.error("%s; continuing with the remaining models", exc)
                continue
            histories[architecture] = epoch_records
            per_model_dirs[architecture] = model_dir
            best_configs[architecture] = final_config
            summary_rows.append(summary)
        if not summary_rows:
            failed = ", ".join(search_failures) or "benchmark"
            raise NoCompletedTrialsError(failed)
    except BaseException as exc:
        run_log.__exit__(type(exc), exc, exc.__traceback__)
        raise

    try:
        summary_df = pd.DataFrame(summary_rows).set_index("architecture")
        column_order = [
            "optuna_best_value",
            "optuna_best_trial",
            "cv_folds",
            "cv_repeats",
            "cv_n_evals",
            *_SUMMARY_METRIC_KEYS,
            *[f"{key}_std" for key in _SUMMARY_METRIC_KEYS],
            "oracle_cabinet_acc",
            "gap_closed_cabinet_acc",
            "gap_closed_cabinet_rollout_acc",
        ]
        ordered = [c for c in column_order if c in summary_df.columns]
        extra = [c for c in summary_df.columns if c not in ordered]
        summary_df = summary_df[ordered + extra]
        summary_df.to_csv(run_dir / "leaderboard.csv")

        comparison_dir = run_dir / "comparison"
        comparison_dir.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(comparison_dir / "summary.csv")

        figures = plot_benchmark_overlays(histories)
        for name, figure in figures.items():
            figure.savefig(comparison_dir / f"{name}.png", dpi=120)

        _write_json(
            run_dir / "manifest.json",
            {
                "benchmark_id": benchmark_id,
                "created_at": _utc_now().isoformat(),
                "protocol": benchmark.protocol_dict(),
                "dataset": dataset_config.to_dict(),
                "split": split_config.to_dict(),
                "cv_pool": _index_pool_fingerprint(cv_pool_indices),
                "input_configs": [c.to_dict() for c in configs],
                "best_configs": {k: v.to_dict() for k, v in best_configs.items()},
                "models": list(per_model_dirs.keys()),
                "search_failures": search_failures,
            },
        )
        _append_index_rows(output_dir, benchmark_id=benchmark_id, rows=summary_rows)
        result = BenchmarkResult(
            summary_df=summary_df,
            histories=histories,
            run_dir=run_dir,
            per_model_dirs=per_model_dirs,
            best_configs=best_configs,
            figures=figures,
        )
    except BaseException as exc:
        run_log.__exit__(type(exc), exc, exc.__traceback__)
        raise

    run_log.__exit__(None, None, None)
    logger.info("Benchmark complete: %s", run_dir)
    return result
