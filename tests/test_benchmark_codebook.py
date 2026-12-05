from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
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
    BENCHMARK_CACHE_SCHEMA_VERSION,
    BenchmarkConfig,
    BenchmarkResult,
    FailureModeConfig,
    VECTOR_VARIANT_ARCHITECTURES,
    classify_vector_variant_failures,
    prepare_disjoint_hpo_and_cv,
    run_benchmark,
    save_codebook_candidate_gate,
    save_codebook_failure_modes,
    vector_variant_configs,
)
from medical_transformer.train import (
    TrainConfig,
    build_model,
    make_data_bundle,
    prepare_data_split,
    train_model,
)


@pytest.fixture(autouse=True)
def _close_matplotlib_figures():
    yield
    plt.close("all")


def _tiny_benchmark(output_dir: Path, **overrides) -> BenchmarkConfig:
    kwargs: dict = dict(
        optuna_trials=1,
        optuna_epochs=1,
        final_epochs=1,
        track_rollout=False,
        force_rerun=True,
        phase_a_epochs=1,
        # Toy splits cannot reach the confirmatory reconstruction floor.
        min_phase_a_cosine=-1.0,
        min_teacher_cabinet_acc=0.0,
        output_dir=output_dir,
        study_name_prefix="test_codebook_bench",
    )
    fields = BenchmarkConfig.__dataclass_fields__
    if "cv_folds" in fields:
        kwargs["cv_folds"] = 2
    if "cv_repeats" in fields:
        kwargs["cv_repeats"] = 1
    kwargs.update(overrides)
    return BenchmarkConfig(**kwargs)


def test_protocol_dict_includes_phase_a_epochs() -> None:
    protocol = BenchmarkConfig().protocol_dict()
    assert protocol["phase_a_epochs"] == 2
    assert protocol["min_phase_a_cosine"] == 0.95
    assert protocol["min_teacher_cabinet_acc"] == 0.45
    assert protocol["codebook_hpo_epoch"] == "last"
    assert protocol["cache_schema_version"] == BENCHMARK_CACHE_SCHEMA_VERSION
    assert "architecture" not in protocol


def test_train_config_from_dict_ignores_unknown_and_fills_phase_a() -> None:
    config = TrainConfig.from_dict(
        {"architecture": "dual_cross", "d_model": 32, "nhead": 4, "legacy_key": 1}
    )
    assert config.architecture == "dual_cross"
    assert config.phase_a_epochs == 2


def test_train_model_warms_up_rvq_books() -> None:
    dataset_config = DatasetGenerationConfig(n_sequences=16, max_steps=6)
    generator = make_generator(dataset_config)
    dataset = MedicalSequenceDataset.from_generator(
        generator, n_sequences=16, max_steps=6
    )
    split = prepare_data_split(dataset, seed=0)
    bundle = make_data_bundle(split, batch_size=8)
    config = TrainConfig(
        architecture="dual_cross_rvq",
        d_model=32,
        nhead=4,
        num_layers=1,
        batch_size=8,
        num_epochs=1,
        phase_a_epochs=1,
        rvq_codebook_size=8,
        rvq_num_codebooks=2,
    )
    device = torch.device("cpu")
    model = build_model(config, split, device)
    assert model.quantizer is not None
    before = model.quantizer.codebooks.clone()
    records = train_model(model, bundle, config, device, track_rollout=False)
    assert not torch.equal(model.quantizer.codebooks, before)
    assert model.phase_a_report is not None
    assert {"train", "validation"} <= set(model.phase_a_report)
    assert -1.0 <= float(model.phase_a_report["train"]["cosine"]) <= 1.0
    assert "val_index_acc" in records[-1]
    assert 0.0 <= float(records[-1]["val_index_acc"]) <= 1.0
    model.train()
    assert not model.quantizer.training
    assert not model.token_encoders.condition_encoder.training


def test_warmup_codebook_follows_rng_seed() -> None:
    from medical_transformer.train import warmup_codebook_if_needed

    dataset_config = DatasetGenerationConfig(n_sequences=16, max_steps=6)
    generator = make_generator(dataset_config)
    dataset = MedicalSequenceDataset.from_generator(
        generator, n_sequences=16, max_steps=6
    )
    split = prepare_data_split(dataset, seed=0)
    bundle = make_data_bundle(split, batch_size=8)
    config = TrainConfig(
        architecture="dual_cross_pq",
        d_model=32,
        nhead=4,
        num_layers=1,
        batch_size=8,
        phase_a_epochs=1,
        pq_codebook_size=8,
        pq_num_subspaces=4,
    )
    device = torch.device("cpu")
    first = build_model(config, split, device)
    second = build_model(config, split, device)
    second.load_state_dict(first.state_dict())
    warmup_codebook_if_needed(first, bundle, config, device, rng_seed=0)
    warmup_codebook_if_needed(second, bundle, config, device, rng_seed=1)
    assert first.quantizer is not None and second.quantizer is not None
    assert not torch.equal(first.quantizer.codebooks, second.quantizer.codebooks)


def test_run_benchmark_dual_cross_and_rvq_smoke(tmp_path: Path) -> None:
    dataset_config = DatasetGenerationConfig(n_sequences=16, max_steps=6)
    generator = make_generator(dataset_config)
    dataset = MedicalSequenceDataset.from_generator(
        generator, n_sequences=16, max_steps=6
    )
    split_config = DataSplitConfig(val_ratio=0.25, seed=0)
    data_split = prepare_data_split(
        dataset, val_ratio=split_config.val_ratio, seed=split_config.seed
    )
    base = TrainConfig(d_model=32, nhead=4, num_layers=1, batch_size=8)
    result = run_benchmark(
        [
            replace(base, architecture="dual_cross"),
            replace(base, architecture="dual_cross_rvq"),
        ],
        data_split,
        torch.device("cpu"),
        benchmark=_tiny_benchmark(tmp_path / "benchmarks"),
        dataset_config=dataset_config,
        split_config=split_config,
    )

    assert set(result.summary_df.index) == {"dual_cross", "dual_cross_rvq"}
    assert "val_index_acc" in result.summary_df.columns
    rvq_row = result.summary_df.loc["dual_cross_rvq"]
    discrete_row = result.summary_df.loc["dual_cross"]
    assert pd.notna(rvq_row["val_index_acc"])
    assert pd.isna(discrete_row["val_index_acc"])
    assert result.best_configs["dual_cross_rvq"].architecture == "dual_cross_rvq"
    assert result.best_configs["dual_cross_rvq"].phase_a_epochs == 1
    assert (result.per_model_dirs["dual_cross_rvq"] / "summary.json").exists()


def test_run_benchmark_dual_cross_and_pq_focused_smoke(tmp_path: Path) -> None:
    dataset_config = DatasetGenerationConfig(n_sequences=16, max_steps=6)
    generator = make_generator(dataset_config)
    dataset = MedicalSequenceDataset.from_generator(
        generator, n_sequences=16, max_steps=6
    )
    split_config = DataSplitConfig(val_ratio=0.25, seed=0)
    data_split, cv_pool_indices = prepare_disjoint_hpo_and_cv(
        dataset,
        val_ratio=split_config.val_ratio,
        seed=split_config.seed,
    )
    base = TrainConfig(d_model=32, nhead=4, num_layers=1, batch_size=8)
    result = run_benchmark(
        [
            replace(base, architecture="dual_cross"),
            replace(base, architecture="dual_cross_pq"),
        ],
        data_split,
        torch.device("cpu"),
        benchmark=_tiny_benchmark(
            tmp_path / "benchmarks",
            track_rollout=True,
            objective_metric="val_cabinet_rollout_acc",
            study_name_prefix="test_pq_focused",
        ),
        dataset_config=dataset_config,
        split_config=split_config,
        cv_pool_indices=cv_pool_indices,
    )

    assert set(result.summary_df.index) == {"dual_cross", "dual_cross_pq"}
    pq_row = result.summary_df.loc["dual_cross_pq"]
    discrete_row = result.summary_df.loc["dual_cross"]
    codebook_only = (
        "val_index_acc",
        "val_free_index_acc",
        "val_oracle_embedding_cosine",
        "val_free_embedding_cosine",
        "val_rollout_embedding_cosine",
        "val_cabinet_oracle_index_rollout_acc",
    )
    for key in codebook_only:
        assert pd.notna(pq_row[key]), key
        assert pd.isna(discrete_row[key]), key
    assert pd.notna(pq_row["val_cabinet_rollout_acc"])
    assert pd.notna(discrete_row["val_cabinet_rollout_acc"])
    assert 0.0 <= float(pq_row["val_index_acc"]) <= 1.0
    assert 0.0 <= float(pq_row["val_free_index_acc"]) <= 1.0
    assert -1.0 <= float(pq_row["val_oracle_embedding_cosine"]) <= 1.0
    assert result.best_configs["dual_cross_pq"].architecture == "dual_cross_pq"
    phase_a_path = (
        result.per_model_dirs["dual_cross_pq"]
        / "training"
        / "phase_a_fold_reports.json"
    )
    phase_a_reports = json.loads(phase_a_path.read_text())
    assert len(phase_a_reports) == 2
    assert {"train", "validation"} <= phase_a_reports[0].keys()
    gate = save_codebook_candidate_gate(result)
    assert gate["n_paired_folds"] == 2
    assert gate["baseline"] == "dual_cross"
    assert gate["candidate"] == "dual_cross_pq"
    assert (result.run_dir / "decision_gate.json").exists()


def test_vector_variant_configs_are_unique() -> None:
    configs = vector_variant_configs()
    names = [item.architecture for item in configs]
    assert names == list(VECTOR_VARIANT_ARCHITECTURES)
    assert len(set(names)) == len(names)


def test_classify_vector_failures_detects_shared_pq_mode() -> None:
    summary = pd.DataFrame(
        {
            "architecture": [
                "dual_cross",
                "dual_cross_pq",
                "dual_cross_rvq",
                "dual_cross_fsq",
                "dual_cross_regression",
            ],
            "val_cabinet_rollout_acc": [0.31, 0.315, 0.30, 0.29, 0.23],
            "val_condition_acc": [0.71, 0.70, 0.70, 0.70, 0.69],
            "val_index_acc": [None, 0.91, 0.88, 0.85, None],
            "val_free_index_acc": [None, 0.35, 0.32, 0.40, None],
            "val_oracle_embedding_cosine": [None, 0.99, 0.98, 0.97, None],
            "val_oracle_readout_condition_acc": [None, 0.39, 0.41, 0.38, None],
            "val_cabinet_oracle_index_rollout_acc": [None, 0.52, 0.50, 0.48, None],
            "val_embedding_cosine": [None, None, None, None, 0.96],
            "val_rollout_embedding_cosine": [None, None, None, None, 0.62],
        }
    ).set_index("architecture")

    report = classify_vector_variant_failures(summary)
    assert report["same_problem"] == "all_codebook_variants"
    for name in ("dual_cross_pq", "dual_cross_rvq", "dual_cross_fsq"):
        variant = report["variants"][name]
        assert variant["matches_pq_localized_failure"] is True
        assert variant["dominant_failure"] == "index_and_readout"
    regression = report["variants"]["dual_cross_regression"]
    assert regression["matches_pq_localized_failure"] is False
    assert regression["dominant_failure"] == "vector_rollout"


def test_classify_vector_failures_mixed_when_phase_a_breaks() -> None:
    summary = pd.DataFrame(
        {
            "architecture": ["dual_cross", "dual_cross_pq", "dual_cross_rvq"],
            "val_cabinet_rollout_acc": [0.31, 0.315, 0.20],
            "val_condition_acc": [0.71, 0.70, 0.70],
            "val_index_acc": [None, 0.91, 0.50],
            "val_free_index_acc": [None, 0.35, 0.45],
            "val_oracle_embedding_cosine": [None, 0.99, 0.70],
            "val_oracle_readout_condition_acc": [None, 0.39, 0.40],
            "val_cabinet_oracle_index_rollout_acc": [None, 0.52, 0.21],
        }
    ).set_index("architecture")

    report = classify_vector_variant_failures(
        summary,
        config=FailureModeConfig(),
    )
    assert report["same_problem"] == "mixed"
    assert report["variants"]["dual_cross_pq"]["matches_pq_localized_failure"]
    assert report["variants"]["dual_cross_rvq"]["dominant_failure"] == "phase_a"
    assert not report["variants"]["dual_cross_rvq"]["matches_pq_localized_failure"]


def test_save_codebook_failure_modes_writes_artifact(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    summary = pd.DataFrame(
        {
            "val_cabinet_rollout_acc": [0.31, 0.315],
            "val_condition_acc": [0.71, 0.70],
            "val_index_acc": [None, 0.91],
            "val_free_index_acc": [None, 0.35],
            "val_oracle_embedding_cosine": [None, 0.99],
            "val_oracle_readout_condition_acc": [None, 0.39],
            "val_cabinet_oracle_index_rollout_acc": [None, 0.52],
        },
        index=pd.Index(["dual_cross", "dual_cross_pq"], name="architecture"),
    )
    per_model_dirs = {
        "dual_cross": run_dir / "models" / "dual_cross",
        "dual_cross_pq": run_dir / "models" / "dual_cross_pq",
    }
    for name, directory in per_model_dirs.items():
        training = directory / "training"
        training.mkdir(parents=True)
        if name == "dual_cross":
            pd.DataFrame(
                {
                    "repeat": [0, 0],
                    "fold": [0, 1],
                    "val_cabinet_rollout_acc": [0.31, 0.31],
                    "val_condition_acc": [0.71, 0.71],
                }
            ).to_csv(training / "cv_fold_metrics.csv", index=False)
        else:
            pd.DataFrame(
                {
                    "repeat": [0, 0],
                    "fold": [0, 1],
                    "val_cabinet_rollout_acc": [0.32, 0.31],
                    "val_condition_acc": [0.70, 0.70],
                    "val_oracle_embedding_cosine": [0.99, 0.99],
                    "val_oracle_readout_condition_acc": [0.39, 0.39],
                }
            ).to_csv(training / "cv_fold_metrics.csv", index=False)

    result = BenchmarkResult(
        summary_df=summary,
        histories={},
        run_dir=run_dir,
        per_model_dirs=per_model_dirs,
        best_configs={},
    )
    report = save_codebook_failure_modes(result)
    payload = json.loads((run_dir / "failure_modes.json").read_text())
    assert payload["same_problem"] == "all_codebook_variants"
    assert report["variants"]["dual_cross_pq"]["promotion_gate"]["passed"] is False
    assert payload["variants"]["dual_cross_pq"]["promotion_gate"]["candidate"] == (
        "dual_cross_pq"
    )


def test_benchmark_continues_when_one_search_has_no_winner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from medical_transformer import benchmark as benchmark_mod

    def fake_run_one_model(**kwargs):
        architecture = kwargs["input_config"].architecture
        if architecture == "dual_cross_pq":
            raise benchmark_mod.NoCompletedTrialsError(architecture)
        summary = {
            "architecture": architecture,
            "optuna_best_value": -0.3,
            "optuna_best_trial": 0,
            "val_cabinet_acc": 0.5,
        }
        config = replace(kwargs["input_config"], num_epochs=1)
        return config, [{"epoch": 1, "val_cabinet_acc": 0.5}], summary, False

    monkeypatch.setattr(benchmark_mod, "_run_one_model", fake_run_one_model)
    monkeypatch.setattr(benchmark_mod, "plot_benchmark_overlays", lambda histories: {})
    dataset_config = DatasetGenerationConfig(n_sequences=8, max_steps=4)
    generator = make_generator(dataset_config)
    dataset = MedicalSequenceDataset.from_generator(
        generator, n_sequences=8, max_steps=4
    )
    split_config = DataSplitConfig(val_ratio=0.25, seed=0)
    data_split = prepare_data_split(dataset, val_ratio=0.25, seed=0)
    base = TrainConfig(d_model=32, nhead=4, num_layers=1, batch_size=4)
    result = run_benchmark(
        [
            replace(base, architecture="dual_cross"),
            replace(base, architecture="dual_cross_pq"),
            replace(base, architecture="dual_cross_fsq"),
        ],
        data_split,
        torch.device("cpu"),
        benchmark=_tiny_benchmark(tmp_path / "benchmarks"),
        dataset_config=dataset_config,
        split_config=split_config,
    )
    assert list(result.summary_df.index) == ["dual_cross", "dual_cross_fsq"]
    failed = json.loads(
        (result.run_dir / "models" / "dual_cross_pq" / "search_failed.json").read_text()
    )
    assert failed["architecture"] == "dual_cross_pq"
    manifest = json.loads((result.run_dir / "manifest.json").read_text())
    assert manifest["search_failures"] == ["dual_cross_pq"]


def test_benchmark_runner_defaults_and_candidate_sets() -> None:
    from run_benchmark import configs_for_candidates, configs_for_run, parse_args

    assert parse_args([]).mode == "diagnostic"
    assert parse_args([]).candidates is None
    confirmatory = parse_args(["--mode", "confirmatory", "--candidates", "pq", "rvq"])
    assert confirmatory.mode == "confirmatory"
    assert confirmatory.candidates == ["pq", "rvq"]
    assert [item.architecture for item in configs_for_run("confirmatory", None)] == [
        "dual_cross",
        "dual_cross_pq",
    ]
    assert [item.architecture for item in configs_for_run("diagnostic", None)] == [
        "dual_cross",
        "dual_cross_rvq",
        "dual_cross_pq",
        "dual_cross_fsq",
        "dual_cross_regression",
    ]
    assert [item.architecture for item in configs_for_run("smoke", None)] == [
        "dual_cross",
        "dual_cross_rvq",
        "dual_cross_pq",
        "dual_cross_fsq",
        "dual_cross_regression",
    ]
    assert [
        item.architecture for item in configs_for_candidates(["pq", "rvq", "fsq"])
    ] == [
        "dual_cross",
        "dual_cross_pq",
        "dual_cross_rvq",
        "dual_cross_fsq",
    ]
    assert [item.architecture for item in configs_for_candidates(["pq"])] == [
        "dual_cross",
        "dual_cross_pq",
    ]
    assert [
        item.architecture for item in configs_for_candidates(["rvq", "fsq", "rvq"])
    ] == ["dual_cross", "dual_cross_rvq", "dual_cross_fsq"]


def test_benchmark_runner_confirmatory_reuses_pq_protocol() -> None:
    from run_benchmark import parse_args, protocol

    assert parse_args([]).mode == "diagnostic"
    dataset, bench = protocol("confirmatory")
    assert dataset.rng_seed == 0
    assert dataset.n_sequences == 20_000
    assert dataset.max_steps == 50
    assert bench.study_name_prefix == "pq_focused_bench"
    assert bench.optuna_trials == 20
    assert bench.optuna_epochs == 5
    assert bench.final_epochs == 10
    assert bench.phase_a_epochs == 2
    assert bench.cv_folds == 5
    assert bench.cv_repeats == 1
    assert bench.force_rerun is False
    assert bench.objective_metric == "val_cabinet_rollout_acc"
    assert bench.track_rollout is True
    diag_dataset, diag_bench = protocol("diagnostic")
    assert diag_dataset.n_sequences == 5_000
    assert diag_dataset.max_steps == 50
    assert diag_bench.study_name_prefix == "codebook_variants_diag"
    assert diag_bench.optuna_trials == 5
    assert diag_bench.optuna_epochs == 3
    assert diag_bench.final_epochs == 5
    assert diag_bench.phase_a_epochs == 2
    assert diag_bench.cv_folds == 3
    assert diag_bench.force_rerun is False
    smoke_dataset, smoke_bench = protocol("smoke")
    assert smoke_dataset.n_sequences == 64
    assert smoke_dataset.max_steps == 8
    assert smoke_bench.study_name_prefix == "codebook_variants_smoke"
    assert smoke_bench.optuna_trials == 1
    assert smoke_bench.optuna_epochs == 1
    assert smoke_bench.final_epochs == 1
    assert smoke_bench.cv_folds == 2
    assert smoke_bench.force_rerun is True
