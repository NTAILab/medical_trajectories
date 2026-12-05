"""Codebook benchmark: dual_cross against vector variants.

One entry point for the smoke, diagnostic, and confirmatory budgets.
Smoke and diagnostic default to every parked variant (RVQ, PQ, FSQ,
regression). Confirmatory defaults to PQ and writes a decision gate.
``--candidates`` replaces that default in any mode. Confirmatory keeps
the PQ dataset, disjoint HPO/CV pools, Optuna budget, and cache prefix,
so a later run cache-hits models already trained under that prefix.

    python run_benchmark.py
    python run_benchmark.py --mode smoke
    python run_benchmark.py --mode confirmatory --candidates pq
    python run_benchmark.py --mode confirmatory --candidates pq rvq fsq regression
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from dataset.relation_diagnostics import compute_oracle_metrics
from medical_transformer.artifacts import (
    DataSplitConfig,
    DatasetGenerationConfig,
    load_or_generate_dataset,
    make_generator,
)
from medical_transformer.benchmark import (
    CODEBOOK_ARCHITECTURES,
    BenchmarkConfig,
    BenchmarkResult,
    prepare_disjoint_hpo_and_cv,
    run_benchmark,
    save_codebook_candidate_gate,
    save_codebook_failure_modes,
    vector_variant_configs,
)
from medical_transformer.train import TrainConfig
from utils.gpu_check import get_device

CANDIDATE_ALIASES = {
    "pq": "dual_cross_pq",
    "rvq": "dual_cross_rvq",
    "fsq": "dual_cross_fsq",
    "regression": "dual_cross_regression",
}
_CONFIRMATORY_PREFIX = "pq_focused_bench"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "dual_cross vs codebook/vector variants. "
            "diagnostic is the default budget; confirmatory is the PQ gate."
        )
    )
    parser.add_argument(
        "--mode",
        choices=("smoke", "diagnostic", "confirmatory"),
        default="diagnostic",
        help="smoke checks the stack; confirmatory is the full PQ budget",
    )
    parser.add_argument(
        "--candidates",
        nargs="+",
        choices=tuple(CANDIDATE_ALIASES),
        default=None,
        help=(
            "vector variants beside dual_cross "
            "(default: pq in confirmatory, all variants otherwise)"
        ),
    )
    return parser.parse_args(argv)


def configs_for_candidates(
    names: list[str],
    base: TrainConfig | None = None,
) -> list[TrainConfig]:
    template = TrainConfig() if base is None else base
    architectures: list[str] = []
    for name in names:
        architecture = CANDIDATE_ALIASES[name]
        if architecture not in architectures:
            architectures.append(architecture)
    return [replace(template, architecture="dual_cross")] + [
        replace(template, architecture=architecture) for architecture in architectures
    ]


def configs_for_run(
    mode: str,
    candidates: list[str] | None,
) -> list[TrainConfig]:
    if candidates is None:
        if mode == "confirmatory":
            return configs_for_candidates(["pq"])
        return vector_variant_configs()
    return configs_for_candidates(candidates)


def protocol(mode: str) -> tuple[DatasetGenerationConfig, BenchmarkConfig]:
    if mode == "smoke":
        return (
            DatasetGenerationConfig(rng_seed=0, n_sequences=64, max_steps=8),
            BenchmarkConfig(
                optuna_trials=1,
                optuna_epochs=1,
                final_epochs=1,
                phase_a_epochs=1,
                objective_metric="val_cabinet_rollout_acc",
                track_rollout=True,
                cv_folds=2,
                cv_repeats=1,
                force_rerun=True,
                study_name_prefix="codebook_variants_smoke",
            ),
        )
    if mode == "diagnostic":
        return (
            DatasetGenerationConfig(rng_seed=0, n_sequences=5_000, max_steps=50),
            BenchmarkConfig(
                optuna_trials=5,
                optuna_epochs=3,
                final_epochs=5,
                phase_a_epochs=2,
                objective_metric="val_cabinet_rollout_acc",
                track_rollout=True,
                cv_folds=3,
                cv_repeats=1,
                force_rerun=False,
                study_name_prefix="codebook_variants_diag",
            ),
        )
    return (
        DatasetGenerationConfig(rng_seed=0, n_sequences=20_000, max_steps=50),
        BenchmarkConfig(
            optuna_trials=20,
            optuna_epochs=5,
            final_epochs=10,
            phase_a_epochs=2,
            objective_metric="val_cabinet_rollout_acc",
            track_rollout=True,
            cv_folds=5,
            cv_repeats=1,
            force_rerun=False,
            study_name_prefix=_CONFIRMATORY_PREFIX,
        ),
    )


def _write_confirmatory_gates(
    result: BenchmarkResult,
    configs: list[TrainConfig],
) -> None:
    codebook_candidates = [
        config.architecture
        for config in configs
        if config.architecture in CODEBOOK_ARCHITECTURES
    ]
    finished: list[str] = []
    for candidate in codebook_candidates:
        metrics = (
            result.per_model_dirs.get(candidate, Path())
            / "training"
            / "cv_fold_metrics.csv"
        )
        if metrics.exists():
            finished.append(candidate)
    for candidate in codebook_candidates:
        if candidate in finished:
            continue
        failed = result.run_dir / "models" / candidate / "search_failed.json"
        print(f"SEARCH_FAILED={failed}", flush=True)
    filename_for_one = len(finished) == 1
    for candidate in finished:
        filename = (
            "decision_gate.json"
            if filename_for_one
            else f"decision_gate_{candidate}.json"
        )
        print(
            save_codebook_candidate_gate(
                result,
                candidate=candidate,
                filename=filename,
            )
        )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    device, _cuda_available = get_device()
    dataset_config, benchmark = protocol(args.mode)
    split_config = DataSplitConfig(val_ratio=0.2, seed=0)
    dataset = load_or_generate_dataset(dataset_config, force_regenerate=False)
    data_split, cv_pool_indices = prepare_disjoint_hpo_and_cv(
        dataset,
        val_ratio=split_config.val_ratio,
        seed=split_config.seed,
    )
    generator = make_generator(dataset_config)
    oracle = compute_oracle_metrics(generator._relation, generator.schema)
    configs = configs_for_run(args.mode, args.candidates)
    result = run_benchmark(
        configs,
        data_split,
        device,
        benchmark=benchmark,
        dataset_config=dataset_config,
        split_config=split_config,
        oracle=oracle,
        cv_pool_indices=cv_pool_indices,
    )
    print(result.summary_df.to_string())
    if "dual_cross" in result.per_model_dirs:
        print(save_codebook_failure_modes(result))
    if args.mode == "confirmatory":
        _write_confirmatory_gates(result, configs)
    print(f"FINAL_BENCHMARK_COMPLETE={result.run_dir}", flush=True)


if __name__ == "__main__":
    main()
