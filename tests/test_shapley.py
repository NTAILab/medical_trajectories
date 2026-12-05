from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from dataset.medical_sequence_dataset import MedicalSequenceDataset
from dataset.sequence_generator import SequenceGenerator
from medical_transformer.artifacts import DatasetGenerationConfig, make_generator
from medical_transformer.shapley import (
    explain_cabinet,
    explain_next_condition,
    plot_explanation,
)
from medical_transformer.train import TrainConfig, build_model, prepare_data_split
from structures.patient_statuses import make_patient_condition


@pytest.fixture(scope="module")
def sample():
    config = DatasetGenerationConfig(n_sequences=8, max_steps=6, rng_seed=0)
    generator = make_generator(config)
    dataset = MedicalSequenceDataset.from_generator(
        generator, n_sequences=8, max_steps=6
    )
    split = prepare_data_split(dataset, seed=0)
    model = build_model(
        TrainConfig(num_layers=1),
        split,
        torch.device("cpu"),
    )
    pad_id = dataset.token_layout.cabinet_pad_global_id()
    for index in range(len(dataset)):
        item = dataset[index]
        valid = (item["cabinets"] != pad_id).nonzero(as_tuple=False).flatten()
        if len(valid) > 0:
            return generator, dataset, model, item, int(valid[0])
    raise AssertionError("dataset has no real cabinet")


def test_generator_exposes_relation(sample) -> None:
    generator, _, _, _, _ = sample
    assert isinstance(generator, SequenceGenerator)
    assert generator.relation.schema is generator.schema


def test_cabinet_shapley_matches_generator_efficiency(sample) -> None:
    generator, dataset, model, item, step = sample
    explanation = explain_cabinet(
        model,
        generator.relation,
        item["conditions"],
        item["cabinets"],
        step,
        reference_state=0,
    )
    layout = dataset.token_layout
    raw_states = [
        layout.decode_condition_feature(i, int(item["conditions"][step, i]))
        for i in range(item["conditions"].size(-1))
    ]
    cabinet_index = layout.cabinet_local_id(int(item["cabinets"][step])) - 1
    full = make_patient_condition(generator.schema, raw_states, time=0)
    baseline_condition = make_patient_condition(
        generator.schema, [0] * len(raw_states), time=0
    )
    grand = np.log(float(generator.relation.cabinet_distribution(full)[cabinet_index]))
    baseline = np.log(
        float(
            generator.relation.cabinet_distribution(baseline_condition)[cabinet_index]
        )
    )

    assert explanation.words == [f"f{i}={state}" for i, state in enumerate(raw_states)]
    assert abs(explanation.oracle_values.baseline_value - baseline) < 1e-6
    assert abs(baseline + explanation.oracle_order1.sum() - grand) < 1e-6
    assert np.isfinite(explanation.model_order1).all()
    assert -1.0 <= explanation.alignment() <= 1.0


def test_next_condition_generator_ignores_other_features(sample) -> None:
    generator, dataset, model, item, step = sample
    feature_idx = 0
    explanation = explain_next_condition(
        model,
        generator.relation,
        item["conditions"],
        item["cabinets"],
        step,
        feature_idx,
        reference_state=0,
        reference_cabinet=0,
    )
    layout = dataset.token_layout
    n_features = item["conditions"].size(-1)
    raw_state = layout.decode_condition_feature(
        feature_idx, int(item["conditions"][step, feature_idx])
    )
    cabinet_index = layout.cabinet_local_id(int(item["cabinets"][step])) - 1
    target_state = layout.decode_condition_feature(
        feature_idx, int(item["conditions"][step + 1, feature_idx])
    )
    relation = generator.relation
    grand = np.log(
        float(
            relation.condition_transition_probs(cabinet_index, feature_idx, raw_state)[
                target_state
            ]
        )
    )
    baseline = np.log(
        float(relation.condition_transition_probs(0, feature_idx, 0)[target_state])
    )
    oracle = explanation.oracle_order1

    assert explanation.words[-1] == f"a={cabinet_index}"
    assert len(explanation.words) == n_features + 1
    for other in range(n_features):
        if other != feature_idx:
            assert abs(oracle[other]) < 1e-8
    assert abs(explanation.oracle_values.baseline_value - baseline) < 1e-6
    assert abs(baseline + oracle.sum() - grand) < 1e-6
    assert np.isfinite(explanation.model_order1).all()
    assert 0.0 <= explanation.irrelevant_share() <= 1.0


def test_default_baseline_is_the_next_code(sample) -> None:
    generator, dataset, model, item, step = sample
    explanation = explain_cabinet(
        model,
        generator.relation,
        item["conditions"],
        item["cabinets"],
        step,
    )
    layout = dataset.token_layout
    schema = generator.schema
    raw_states = [
        layout.decode_condition_feature(i, int(item["conditions"][step, i]))
        for i in range(item["conditions"].size(-1))
    ]
    baselines = [
        (state + 1) % schema.state_count(i) for i, state in enumerate(raw_states)
    ]
    cabinet_index = layout.cabinet_local_id(int(item["cabinets"][step])) - 1
    full = make_patient_condition(schema, raw_states, time=0)
    baseline_condition = make_patient_condition(schema, baselines, time=0)
    grand = np.log(float(generator.relation.cabinet_distribution(full)[cabinet_index]))
    baseline = np.log(
        float(
            generator.relation.cabinet_distribution(baseline_condition)[cabinet_index]
        )
    )
    assert abs(explanation.oracle_values.baseline_value - baseline) < 1e-6
    assert abs(baseline + explanation.oracle_order1.sum() - grand) < 1e-6


def test_reference_outside_vocabulary_is_rejected(sample) -> None:
    generator, _, model, item, step = sample
    with pytest.raises(ValueError, match="reference"):
        explain_cabinet(
            model,
            generator.relation,
            item["conditions"],
            item["cabinets"],
            step,
            reference_state=99,
        )


def test_k_sii_keeps_pairwise_terms(sample) -> None:
    generator, _, model, item, step = sample
    explanation = explain_cabinet(
        model,
        generator.relation,
        item["conditions"],
        item["cabinets"],
        step,
        index="k-SII",
        max_order=2,
    )
    orders = {len(key) for key in explanation.oracle_values.dict_values}
    assert 2 in orders
    assert explanation.model_order1.shape == explanation.oracle_order1.shape


def test_plot_explanation_returns_two_figures(sample) -> None:
    generator, _, model, item, step = sample
    explanation = explain_next_condition(
        model,
        generator.relation,
        item["conditions"],
        item["cabinets"],
        step,
        feature_idx=0,
    )
    model_fig, oracle_fig = plot_explanation(explanation)
    assert model_fig.axes[0].get_title() == "model log-probability"
    assert oracle_fig.axes[0].get_title() == "generator log-probability"
    plt.close(model_fig)
    plt.close(oracle_fig)


def test_explanation_summary_names_the_feature(sample) -> None:
    generator, _, model, item, step = sample
    explanation = explain_next_condition(
        model,
        generator.relation,
        item["conditions"],
        item["cabinets"],
        step,
        feature_idx=0,
    )
    text = explanation.summary()
    assert "feature=0" in text
    assert "alignment=" in text
    for key in list(explanation.model_values.dict_values):
        if len(key) == 1:
            explanation.model_values.dict_values[key] = 0.0
    assert explanation.irrelevant_share() == 0.0


def test_explain_rejects_bad_shapes(sample) -> None:
    generator, _, model, item, step = sample
    conditions = item["conditions"]
    cabinets = item["cabinets"]
    with pytest.raises(ValueError, match="one sequence"):
        explain_cabinet(
            model,
            generator.relation,
            conditions.unsqueeze(0).expand(2, -1, -1),
            cabinets.unsqueeze(0).expand(2, -1),
            step,
        )
    with pytest.raises(ValueError, match="step"):
        explain_cabinet(model, generator.relation, conditions, cabinets, 10_000)
    with pytest.raises(ValueError, match="max_order"):
        explain_cabinet(
            model, generator.relation, conditions, cabinets, step, max_order=2
        )
    with pytest.raises(ValueError, match="Tc == Tk"):
        explain_cabinet(model, generator.relation, conditions[:1], cabinets[:2], 0)
    with pytest.raises(ValueError, match="token_layout"):
        explain_cabinet(
            torch.nn.Linear(1, 1), generator.relation, conditions, cabinets, step
        )


def test_wide_schema_requires_an_approximate_budget() -> None:
    generator = SequenceGenerator(rng_seed=0, n_cabinets=2, condition_specs=[2] * 13)
    dataset = MedicalSequenceDataset.from_generator(
        generator, n_sequences=4, max_steps=3
    )
    item = next(
        dataset[i]
        for i in range(len(dataset))
        if int(dataset[i]["cabinet_mask"].sum()) > 0
    )
    with pytest.raises(ValueError, match="budget"):
        explain_cabinet(
            torch.nn.Linear(1, 1),
            generator.relation,
            item["conditions"],
            item["cabinets"],
            0,
            token_layout=dataset.token_layout,
        )


def test_pad_cabinet_is_rejected(sample) -> None:
    generator, dataset, model, item, step = sample
    cabinets = item["cabinets"].clone()
    cabinets[step] = dataset.token_layout.cabinet_pad_global_id()
    with pytest.raises(ValueError, match="PAD"):
        explain_cabinet(
            model,
            generator.relation,
            item["conditions"],
            cabinets,
            step,
        )
