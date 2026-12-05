from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import pytest
import torch

import medical_transformer.benchmark as benchmark_module
from dataset.medical_sequence_dataset import MedicalSequenceDataset
from dataset.relation_diagnostics import compute_oracle_metrics
from medical_transformer.benchmark import (
    BenchmarkConfig,
    CodebookGateConfig,
    assess_codebook_candidate,
    prepare_disjoint_hpo_and_cv,
    run_benchmark,
)
from medical_transformer.artifacts import (
    DataSplitConfig,
    DatasetGenerationConfig,
    data_context_fingerprint,
    make_generator,
)
from medical_transformer.train import (
    TrainConfig,
    data_split_from_indices,
    iter_repeated_kfold_splits,
    prepare_data_split,
)


@pytest.fixture(autouse=True)
def _close_matplotlib_figures():
    yield
    plt.close("all")


@pytest.fixture
def tiny_benchmark_setup(tmp_path: Path):
    dataset_config = DatasetGenerationConfig(n_sequences=24, max_steps=6)
    generator = make_generator(dataset_config)
    dataset = MedicalSequenceDataset.from_generator(
        generator,
        n_sequences=24,
        max_steps=6,
    )
    split_config = DataSplitConfig(val_ratio=0.25, seed=0)
    data_split = prepare_data_split(
        dataset, val_ratio=split_config.val_ratio, seed=split_config.seed
    )
    oracle = compute_oracle_metrics(generator._relation, generator.schema)
    base = TrainConfig(d_model=32, nhead=4, num_layers=2, batch_size=8)
    configs = [
        replace(base, architecture="interleaved"),
        replace(base, architecture="dual_cross"),
    ]
    benchmark = BenchmarkConfig(
        optuna_trials=1,
        optuna_epochs=1,
        final_epochs=1,
        track_rollout=False,
        force_rerun=True,
        cv_folds=2,
        cv_repeats=1,
        output_dir=tmp_path / "benchmarks",
        study_name_prefix="test_benchmark",
    )
    return {
        "configs": configs,
        "data_split": data_split,
        "dataset_config": dataset_config,
        "split_config": split_config,
        "oracle": oracle,
        "benchmark": benchmark,
        "output_dir": benchmark.output_dir,
    }


def test_run_benchmark_writes_artifacts(tiny_benchmark_setup) -> None:
    setup = tiny_benchmark_setup
    result = run_benchmark(
        setup["configs"],
        setup["data_split"],
        torch.device("cpu"),
        benchmark=setup["benchmark"],
        dataset_config=setup["dataset_config"],
        split_config=setup["split_config"],
        oracle=setup["oracle"],
    )

    assert set(result.summary_df.index) == {"interleaved", "dual_cross"}
    assert "val_loss" in result.summary_df.columns
    assert "val_loss_std" in result.summary_df.columns
    assert "gap_closed_cabinet_acc" in result.summary_df.columns
    assert int(result.summary_df.loc["interleaved", "cv_folds"]) == 2
    assert int(result.summary_df.loc["interleaved", "cv_n_evals"]) == 2
    assert result.run_dir.exists()
    assert (result.run_dir / "manifest.json").exists()
    assert (result.run_dir / "leaderboard.csv").exists()
    assert (result.run_dir / "events.jsonl").exists()
    status = json.loads((result.run_dir / "run_status.json").read_text())
    assert status["status"] == "completed"
    assert (result.run_dir / "comparison" / "summary.csv").exists()
    assert (setup["output_dir"] / "index.csv").exists()

    for architecture in ("interleaved", "dual_cross"):
        model_dir = result.per_model_dirs[architecture]
        assert (model_dir / "summary.json").exists()
        assert (model_dir / "training" / "epoch_records.csv").exists()
        assert (model_dir / "training" / "cv_fold_metrics.csv").exists()
        assert (model_dir / "training" / "model.pt").exists()
        assert (model_dir / "optuna" / "best_params.json").exists()
        assert result.best_configs[architecture].architecture == architecture
        assert len(result.histories[architecture]) == 1
        fold_metrics = pd.read_csv(model_dir / "training" / "cv_fold_metrics.csv")
        assert len(fold_metrics) == 2


def test_repeated_kfold_respects_explicit_evaluation_pool(
    tiny_benchmark_setup,
) -> None:
    dataset = tiny_benchmark_setup["data_split"].train_dataset.dataset
    pool = list(range(12, 24))
    splits = list(
        iter_repeated_kfold_splits(
            dataset,
            n_folds=3,
            n_repeats=1,
            seed=0,
            sample_indices=pool,
        )
    )
    observed_validation: set[int] = set()
    for _, _, split in splits:
        train_indices = set(split.train_dataset.indices)
        val_indices = set(split.val_dataset.indices)
        assert train_indices | val_indices == set(pool)
        assert train_indices.isdisjoint(val_indices)
        observed_validation.update(val_indices)
    assert observed_validation == set(pool)


def test_prepare_disjoint_hpo_and_cv_keeps_pools_separate(
    tiny_benchmark_setup,
) -> None:
    dataset = tiny_benchmark_setup["data_split"].train_dataset.dataset
    hpo_split, cv_pool = prepare_disjoint_hpo_and_cv(
        dataset,
        val_ratio=0.25,
        seed=0,
    )
    hpo_ids = set(hpo_split.train_dataset.indices) | set(hpo_split.val_dataset.indices)
    cv_ids = set(cv_pool)
    assert hpo_ids.isdisjoint(cv_ids)
    assert hpo_ids | cv_ids == set(range(len(dataset)))
    assert len(hpo_ids) == len(dataset) // 2


def test_data_context_fingerprint_distinguishes_hpo_splits(
    tiny_benchmark_setup,
) -> None:
    dataset = tiny_benchmark_setup["data_split"].train_dataset.dataset
    split_config = tiny_benchmark_setup["split_config"]
    dataset_config = tiny_benchmark_setup["dataset_config"]
    split_a = data_split_from_indices(dataset, list(range(0, 12)), list(range(12, 16)))
    split_b = data_split_from_indices(dataset, list(range(4, 16)), list(range(16, 20)))
    fingerprint_a = data_context_fingerprint(dataset_config, split_config, split_a)
    fingerprint_b = data_context_fingerprint(dataset_config, split_config, split_b)
    assert fingerprint_a["split"] == fingerprint_b["split"]
    assert fingerprint_a["hpo_train"] != fingerprint_b["hpo_train"]
    assert fingerprint_a["hpo_val"] != fingerprint_b["hpo_val"]


def test_rollout_objective_requires_track_rollout(tiny_benchmark_setup) -> None:
    setup = tiny_benchmark_setup
    bad = replace(
        setup["benchmark"],
        objective_metric="val_cabinet_rollout_acc",
        track_rollout=False,
    )
    with pytest.raises(ValueError, match="track_rollout"):
        run_benchmark(
            setup["configs"][:1],
            setup["data_split"],
            torch.device("cpu"),
            benchmark=bad,
            dataset_config=setup["dataset_config"],
            split_config=setup["split_config"],
        )


def test_codebook_candidate_gate_uses_paired_rollout_and_oracles() -> None:
    baseline = pd.DataFrame(
        {
            "repeat": [0, 0, 0],
            "fold": [0, 1, 2],
            "val_cabinet_rollout_acc": [0.40, 0.42, 0.41],
            "val_condition_acc": [0.70, 0.71, 0.69],
        }
    )
    candidate = pd.DataFrame(
        {
            "repeat": [0, 0, 0],
            "fold": [0, 1, 2],
            "val_cabinet_rollout_acc": [0.40, 0.415, 0.41],
            "val_condition_acc": [0.68, 0.69, 0.68],
            "val_oracle_embedding_cosine": [0.98, 0.97, 0.99],
            "val_oracle_readout_condition_acc": [0.70, 0.70, 0.70],
        }
    )
    report = assess_codebook_candidate(
        baseline,
        candidate,
        config=CodebookGateConfig(bootstrap_samples=500, seed=0),
    )
    assert report["passed"] is True
    assert report["gates"] == {
        "rollout_noninferior": True,
        "oracle_embedding": True,
        "oracle_readout_noninferior": True,
    }

    candidate["val_oracle_embedding_cosine"] = 0.5
    failed = assess_codebook_candidate(
        baseline,
        candidate,
        config=CodebookGateConfig(bootstrap_samples=500, seed=0),
    )
    assert failed["passed"] is False
    assert failed["gates"]["oracle_embedding"] is False


def test_codebook_candidate_gate_rejects_incomplete_or_nonfinite_pairs() -> None:
    baseline = pd.DataFrame(
        {
            "repeat": [0, 0],
            "fold": [0, 1],
            "val_cabinet_rollout_acc": [0.4, 0.4],
            "val_condition_acc": [0.7, 0.7],
        }
    )
    candidate = pd.DataFrame(
        {
            "repeat": [0],
            "fold": [0],
            "val_cabinet_rollout_acc": [0.4],
            "val_condition_acc": [0.7],
            "val_oracle_embedding_cosine": [0.98],
            "val_oracle_readout_condition_acc": [0.7],
        }
    )
    with pytest.raises(ValueError, match="identical"):
        assess_codebook_candidate(baseline, candidate)

    candidate = pd.concat(
        [
            candidate,
            candidate.assign(
                fold=1,
                val_oracle_embedding_cosine=float("nan"),
            ),
        ],
        ignore_index=True,
    )
    with pytest.raises(ValueError, match="finite"):
        assess_codebook_candidate(baseline, candidate)


def test_run_benchmark_cache_hit(tiny_benchmark_setup) -> None:
    setup = tiny_benchmark_setup
    first = run_benchmark(
        setup["configs"],
        setup["data_split"],
        torch.device("cpu"),
        benchmark=setup["benchmark"],
        dataset_config=setup["dataset_config"],
        split_config=setup["split_config"],
        oracle=setup["oracle"],
    )

    cached_benchmark = replace(setup["benchmark"], force_rerun=False)
    second = run_benchmark(
        setup["configs"],
        setup["data_split"],
        torch.device("cpu"),
        benchmark=cached_benchmark,
        dataset_config=setup["dataset_config"],
        split_config=setup["split_config"],
        oracle=setup["oracle"],
    )

    assert second.run_dir != first.run_dir
    pd.testing.assert_frame_equal(first.summary_df, second.summary_df)
    index = pd.read_csv(setup["output_dir"] / "index.csv")
    assert len(index) == 4  # 2 models × 2 benchmark runs


def test_run_benchmark_rejects_duplicate_architectures(tiny_benchmark_setup) -> None:
    setup = tiny_benchmark_setup
    duplicate = [
        replace(setup["configs"][0], architecture="interleaved"),
        replace(setup["configs"][0], architecture="interleaved"),
    ]
    with pytest.raises(ValueError, match="Duplicate architecture"):
        run_benchmark(
            duplicate,
            setup["data_split"],
            torch.device("cpu"),
            benchmark=setup["benchmark"],
            dataset_config=setup["dataset_config"],
            split_config=setup["split_config"],
        )


def test_run_benchmark_records_keyboard_interrupt(
    tiny_benchmark_setup, monkeypatch
) -> None:
    setup = tiny_benchmark_setup

    def interrupt(**_kwargs):
        raise KeyboardInterrupt("cancelled")

    monkeypatch.setattr(benchmark_module, "_run_one_model", interrupt)
    with pytest.raises(KeyboardInterrupt, match="cancelled"):
        run_benchmark(
            setup["configs"][:1],
            setup["data_split"],
            torch.device("cpu"),
            benchmark=setup["benchmark"],
            dataset_config=setup["dataset_config"],
            split_config=setup["split_config"],
        )

    run_dirs = [
        path
        for path in setup["output_dir"].iterdir()
        if path.is_dir() and path.name != "cache"
    ]
    assert len(run_dirs) == 1
    status = json.loads((run_dirs[0] / "run_status.json").read_text())
    assert status["status"] == "failed"
    assert status["error"]["type"] == "KeyboardInterrupt"


def test_force_rerun_clears_stale_cache_files(tiny_benchmark_setup) -> None:
    setup = tiny_benchmark_setup
    configs = [setup["configs"][0]]  # interleaved only
    first = run_benchmark(
        configs,
        setup["data_split"],
        torch.device("cpu"),
        benchmark=setup["benchmark"],
        dataset_config=setup["dataset_config"],
        split_config=setup["split_config"],
        oracle=setup["oracle"],
    )

    cache_root = setup["output_dir"] / "cache"
    durable = next(cache_root.iterdir())
    stale = durable / "training" / "stale_marker.png"
    stale.write_bytes(b"stale")

    second = run_benchmark(
        configs,
        setup["data_split"],
        torch.device("cpu"),
        benchmark=setup["benchmark"],  # force_rerun=True
        dataset_config=setup["dataset_config"],
        split_config=setup["split_config"],
        oracle=setup["oracle"],
    )

    assert not stale.exists()
    assert not (
        second.per_model_dirs["interleaved"] / "training" / "stale_marker.png"
    ).exists()
    assert second.run_dir != first.run_dir
    pd.testing.assert_frame_equal(first.summary_df, second.summary_df)


def test_cache_hit_refreshes_oracle_gaps(tiny_benchmark_setup) -> None:
    setup = tiny_benchmark_setup
    configs = [setup["configs"][0]]
    run_benchmark(
        configs,
        setup["data_split"],
        torch.device("cpu"),
        benchmark=setup["benchmark"],
        dataset_config=setup["dataset_config"],
        split_config=setup["split_config"],
        oracle=None,
    )

    cached = replace(setup["benchmark"], force_rerun=False)
    result = run_benchmark(
        configs,
        setup["data_split"],
        torch.device("cpu"),
        benchmark=cached,
        dataset_config=setup["dataset_config"],
        split_config=setup["split_config"],
        oracle=setup["oracle"],
    )

    assert "gap_closed_cabinet_acc" in result.summary_df.columns
    assert "oracle_cabinet_acc" in result.summary_df.columns
    assert pd.notna(result.summary_df.loc["interleaved", "gap_closed_cabinet_acc"])


@pytest.mark.parametrize(
    "field,value",
    [
        ("optuna_trials", 0),
        ("optuna_epochs", 0),
        ("final_epochs", 0),
        ("cv_folds", 1),
        ("cv_repeats", 0),
    ],
)
def test_invalid_benchmark_protocol_raises(
    tiny_benchmark_setup, field: str, value: int
) -> None:
    setup = tiny_benchmark_setup
    bad = replace(setup["benchmark"], **{field: value})
    with pytest.raises(ValueError, match=field):
        run_benchmark(
            setup["configs"][:1],
            setup["data_split"],
            torch.device("cpu"),
            benchmark=bad,
            dataset_config=setup["dataset_config"],
            split_config=setup["split_config"],
        )
