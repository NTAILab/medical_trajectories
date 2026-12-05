from __future__ import annotations

import numpy as np
import pytest
import torch

from dataset.latent_state_generator import LatentStateGenerator
from dataset.markov_trajectory_generator import MarkovTrajectoryGenerator
from dataset.medical_sequence_dataset import MedicalSequenceDataset
from medical_transformer.artifacts import DatasetGenerationConfig, make_generator
from medical_transformer.shapley import explain_cabinet, explain_next_condition
from medical_transformer.train import TrainConfig, build_model, prepare_data_split


def _sample(generator, n_sequences: int = 8, max_steps: int = 6):
    dataset = MedicalSequenceDataset.from_generator(
        generator, n_sequences=n_sequences, max_steps=max_steps
    )
    split = prepare_data_split(dataset, seed=0)
    model = build_model(TrainConfig(num_layers=1), split, torch.device("cpu"))
    pad_id = dataset.token_layout.cabinet_pad_global_id()
    for index in range(len(dataset)):
        item = dataset[index]
        valid = (item["cabinets"] != pad_id).nonzero(as_tuple=False).flatten()
        if len(valid) >= 2:
            return dataset, model, item, int(valid[-1])
    raise AssertionError("dataset has no sequence with two cabinets")


@pytest.fixture(scope="module")
def markov_sample():
    sequence_generator = make_generator(
        DatasetGenerationConfig(n_sequences=8, max_steps=6, rng_seed=0)
    )
    return (sequence_generator, *_sample(sequence_generator))


def test_markov_adapter_gives_relation_shapley(markov_sample) -> None:
    sequence_generator, _, model, item, step = markov_sample
    adapter = MarkovTrajectoryGenerator(sequence_generator)
    for explain, extra in (
        (explain_cabinet, ()),
        (explain_next_condition, (1,)),
    ):
        via_relation = explain(
            model,
            sequence_generator.relation,
            item["conditions"],
            item["cabinets"],
            step,
            *extra,
        )
        via_generator = explain(
            model, adapter, item["conditions"], item["cabinets"], step, *extra
        )
        np.testing.assert_allclose(
            via_generator.oracle_order1, via_relation.oracle_order1
        )
        np.testing.assert_allclose(
            via_generator.model_order1, via_relation.model_order1
        )


def test_latent_shapley_uses_history() -> None:
    generator = LatentStateGenerator(rng_seed=0)
    dataset, model, item, step = _sample(generator, n_sequences=16, max_steps=8)
    layout = dataset.token_layout
    n_features = item["conditions"].size(-1)
    conditions = [
        [
            layout.decode_condition_feature(i, int(item["conditions"][t, i]))
            for i in range(n_features)
        ]
        for t in range(step + 2)
    ]
    cabinets = [
        layout.cabinet_local_id(int(item["cabinets"][t])) - 1 for t in range(step + 1)
    ]

    explanation = explain_cabinet(
        model, generator, item["conditions"], item["cabinets"], step, reference_state=0
    )
    grand = np.log(
        generator.cabinet_probs(conditions[: step + 1], cabinets[:step])[cabinets[step]]
    )
    baseline = np.log(
        generator.cabinet_probs(
            [*conditions[:step], [0] * n_features], cabinets[:step]
        )[cabinets[step]]
    )
    assert explanation.oracle_values.baseline_value == pytest.approx(baseline)
    assert baseline + explanation.oracle_order1.sum() == pytest.approx(grand)

    explanation = explain_next_condition(
        model, generator, item["conditions"], item["cabinets"], step, 0
    )
    oracle = explanation.oracle_order1
    assert np.isfinite(oracle).all()
    assert (
        np.abs(oracle[1:n_features]).sum() > 0
    ), "latent: other features carry evidence"
