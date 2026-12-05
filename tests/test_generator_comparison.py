"""Unit checks for the comparison entry point and one short end-to-end run."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from dataset.medical_sequence_dataset import MedicalSequenceDataset
from medical_transformer.artifacts import (
    DatasetGenerationConfig,
    make_trajectory_generator,
)
from medical_transformer.train import (
    TrainConfig,
    build_model,
    create_training_state,
    evaluate,
    make_data_bundle,
    prepare_data_split,
    train_model,
)
from run_generator_comparison import _dataset_cache_dir, main, parse_args


def test_comparison_args_keep_the_default_schema() -> None:
    args = parse_args(["--seeds", "0", "1"])
    assert args.condition_specs is None
    assert args.seeds == [0, 1]
    assert args.kinds == ["markov", "interaction", "latent"]


def test_comparison_cache_separates_schemas() -> None:
    binary = _dataset_cache_dir("interaction", 3, [2, 2])
    default = _dataset_cache_dir("markov", 0, None)
    assert binary.name == "seed3"
    assert binary.parent.name == "spec-2-2"
    assert default == Path("artifacts") / "generators" / "markov" / "seed0"


def test_greedy_training_reports_visit_metrics() -> None:
    dataset_config = DatasetGenerationConfig(
        rng_seed=0,
        n_sequences=16,
        max_steps=5,
        generator_kind="greedy",
        generator_params={"base_kind": "markov"},
    )
    dataset = MedicalSequenceDataset.from_generator(
        make_trajectory_generator(dataset_config),
        n_sequences=dataset_config.n_sequences,
        max_steps=dataset_config.max_steps,
    )
    split = prepare_data_split(dataset, val_ratio=0.25, seed=0)
    bundle = make_data_bundle(split, batch_size=8)
    config = TrainConfig(
        architecture="interleaved",
        d_model=32,
        nhead=4,
        num_layers=1,
        num_epochs=1,
        batch_size=8,
        dropout=0.0,
    )
    device = torch.device("cpu")
    model = build_model(config, split, device)
    records = train_model(
        model, bundle, config, device, track_rollout=False, rng_seed=0
    )
    assert "val_visit_acc" in records[-1]
    assert 0.0 <= records[-1]["val_visit_acc"] <= 1.0

    state = create_training_state(model, config, bundle, device, track_rollout=True)
    evaluate(
        model,
        bundle.val_loader,
        device,
        state.val_metrics,
        condition_pad_ids=bundle.condition_pad_ids,
        **config.loss_kwargs(),
    )
    flat = state.val_metrics.flatten(prefix="val_")
    for key in (
        "val_visit_acc",
        "val_visit_rollout_acc",
        "val_condition_rollout_acc",
        "val_cabinet_rollout_acc",
    ):
        assert 0.0 <= flat[key] <= 1.0


def test_comparison_main_runs_a_tiny_deterministic_protocol(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    main(
        [
            "--kinds",
            "greedy",
            "--greedy-base",
            "markov",
            "--architectures",
            "interleaved",
            "--seeds",
            "0",
            "--n-sequences",
            "12",
            "--max-steps",
            "4",
            "--epochs",
            "1",
            "--mc-sequences",
            "4",
            "--rollout-mc-sequences",
            "4",
            "--shapley-samples",
            "0",
            "--out",
            str(tmp_path / "out"),
        ]
    )
    runs = list((tmp_path / "out").glob("*/runs.csv"))
    assert len(runs) == 1
    text = runs[0].read_text(encoding="utf-8")
    assert "val_visit_acc" in text
    assert "oracle_visit_acc" in text
