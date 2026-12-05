from __future__ import annotations

import itertools
import math

import numpy as np
import pytest
import torch

from dataset.condition_cabinet_relation import PatientTerminalStatus, Relation
from dataset.medical_sequence_dataset import (
    MedicalSequenceDataset,
    MedicalSequenceRecord,
)
from dataset.relation_diagnostics import (
    analyze_relation_stationary_distribution,
    gap_closed,
)
from dataset.sequence_generator import SequenceGenerator
from structures.cabinets import Cabinet, PaddingCabinet
from structures.medical_sequence import MedicalSequence
from structures.patient_statuses import (
    get_padding_conditions,
    make_patient_condition,
)


@pytest.fixture(scope="module")
def generator() -> SequenceGenerator:
    return SequenceGenerator(rng_seed=0)


# Relation


def test_relation_rows_are_distributions(generator: SequenceGenerator) -> None:
    relation = generator.relation
    schema = generator.schema
    for state in itertools.product(*[range(spec.n_states) for spec in schema.specs]):
        condition = make_patient_condition(schema, list(state), time=0)
        probs = relation.cabinet_distribution(condition)
        assert (
            probs.shape == (6,) and np.isclose(probs.sum(), 1.0) and (probs > 0).all()
        )
        terminal = relation.terminal_status_distribution(condition)
        assert math.isclose(sum(terminal.values()), 1.0)
        for c in range(6):
            transition = relation.cabinet_transition_probs(c, condition)
            assert np.isclose(transition.sum(), 1.0)
            for i, spec in enumerate(schema.specs):
                p = relation.condition_transition_probs(c, i, state[i])
                assert p.shape == (spec.n_states,) and np.isclose(p.sum(), 1.0)


def test_cabinet_distribution_is_product_of_likelihoods(
    generator: SequenceGenerator,
) -> None:
    relation = generator.relation
    state = [2, 0, 1]
    condition = make_patient_condition(generator.schema, state, time=0)
    scores = relation._cabinet_prior.copy()
    for i, value in enumerate(state):
        scores = scores * relation._cabinet_condition_likelihood[i, value]
    np.testing.assert_allclose(
        relation.cabinet_distribution(condition), scores / scores.sum()
    )


def test_cabinet_transition_marginalises_next_condition(
    generator: SequenceGenerator,
) -> None:
    relation = generator.relation
    schema = generator.schema
    condition = make_patient_condition(schema, [1, 1, 3], time=0)
    expected = np.zeros(6)
    for next_state in itertools.product(
        *[range(spec.n_states) for spec in schema.specs]
    ):
        weight = np.prod(
            [
                relation.condition_transition_probs(4, i, condition[i].number)[v]
                for i, v in enumerate(next_state)
            ]
        )
        nxt = make_patient_condition(schema, list(next_state), time=0)
        expected += weight * relation.cabinet_distribution(nxt)
    np.testing.assert_allclose(
        relation.cabinet_transition_probs(4, condition), expected
    )


def test_padding_condition_and_padding_cabinet(generator: SequenceGenerator) -> None:
    relation = generator.relation
    pad = get_padding_conditions(generator.schema, time=3)
    np.testing.assert_allclose(relation.cabinet_distribution(pad), np.full(6, 1 / 6))
    assert (
        relation.terminal_status_distribution(pad)[PatientTerminalStatus.IN_PROGRESS]
        == 1.0
    )
    assert isinstance(relation.from_condition_to_cabinet(pad), PaddingCabinet)
    real = make_patient_condition(generator.schema, [0, 1, 2], time=3)
    assert relation.from_cabinet_to_condition(real, PaddingCabinet()).is_padding()


def test_relation_setters_validate_shapes(generator: SequenceGenerator) -> None:
    relation = Relation(schema=generator.schema, n_cabinets=6)
    with pytest.raises(ValueError):
        relation.set_cabinet_prior(np.ones(5))
    with pytest.raises(ValueError):
        relation.set_cabinet_condition_likelihood(0, 0, np.ones(5))
    with pytest.raises(ValueError):
        relation.set_condition_transition(0, 0, 0, np.ones(4))
    with pytest.raises(ValueError):
        relation.set_condition_transition(6, 0, 0, np.ones(3))
    with pytest.raises(ValueError):
        relation.set_death_likelihood(1, np.ones(3))
    with pytest.raises(ValueError):
        relation.set_cabinet_prior(np.zeros(6))
    relation.set_condition_transition(2, 0, 1, np.array([2.0, 1.0, 1.0]))
    np.testing.assert_allclose(
        relation.condition_transition_probs(2, 0, 1), [0.5, 0.25, 0.25]
    )


def test_default_relation_is_balanced(generator: SequenceGenerator) -> None:
    report = analyze_relation_stationary_distribution(
        generator.relation, generator.schema
    )
    assert np.isclose(report.state_stationary.sum(), 1.0)
    assert report.min_transition_prob > 0
    assert report.is_balanced(min_ratio=0.8)


# SequenceGenerator


def test_generated_sequences_are_well_formed(generator: SequenceGenerator) -> None:
    for _ in range(50):
        sequence, status = generator.generate_sequence(max_steps=12)
        conditions = sequence.conditions_sequence
        cabinets = sequence.cabinet_sequence
        assert len(conditions) == len(cabinets) + 1 <= 13
        if status is PatientTerminalStatus.IN_PROGRESS:
            assert len(cabinets) == 12
        for t, condition in enumerate(conditions):
            assert not condition.is_padding()
            assert condition[0].time == t
        assert all(0 <= cabinet.cabinet_index < 6 for cabinet in cabinets)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_cabinets": 0},
        {"condition_specs": [3, 1]},
        {"cabinet_floor": 1.0},
        {"condition_floor": -0.1},
    ],
)
def test_sequence_generator_rejects_bad_parameters(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        SequenceGenerator(**kwargs)


# Dataset tensorization


def _record(
    sequence_id: str, generator: SequenceGenerator, steps: int
) -> MedicalSequenceRecord:
    sequence = MedicalSequence()
    condition = make_patient_condition(generator.schema, [0, 1, 2], time=0)
    sequence.append_condition(condition)
    for t in range(steps):
        sequence.append_cabinet(Cabinet(time=t, cabinet_index=t % 6))
        condition = make_patient_condition(
            generator.schema, [(t + 1) % 3, t % 2, (t + 2) % 4], time=t + 1
        )
        sequence.append_condition(condition)
    return MedicalSequenceRecord(
        sequence_id, sequence, PatientTerminalStatus.IN_PROGRESS
    )


def test_dataset_tensors_decode_back_to_sequences(generator: SequenceGenerator) -> None:
    records = [_record("long", generator, 6), _record("short", generator, 2)]
    dataset = MedicalSequenceDataset(records, condition_schema=generator.schema)
    layout = dataset.token_layout
    assert dataset.max_conditions_len == 7 and dataset.max_cabinets_len == 6

    for record, item in zip(records, (dataset[0], dataset[1])):
        conditions = record.sequence.conditions_sequence
        cabinets = record.sequence.cabinet_sequence
        n_c, n_k = len(conditions), len(cabinets)
        assert item["condition_mask"].tolist() == [True] * n_c + [False] * (7 - n_c)
        assert item["cabinet_mask"].tolist() == [True] * n_k + [False] * (6 - n_k)
        for t in range(7):
            decoded = [
                layout.decode_condition_feature(i, int(item["conditions"][t, i]))
                for i in range(3)
            ]
            expected = conditions[t].as_numbers() if t < n_c else [-1, -1, -1]
            assert decoded == expected
        for t in range(6):
            local = layout.decode_cabinet(int(item["cabinets"][t]))
            assert local == (cabinets[t].token_id if t < n_k else 0)
        padding = item["padding_mask"]
        assert padding.shape == (13,)
        assert torch.equal(padding[0::2], ~item["condition_mask"])
        assert torch.equal(padding[1::2], ~item["cabinet_mask"])


def test_dataset_rejects_inconsistent_records(generator: SequenceGenerator) -> None:
    broken = _record("a", generator, 3)
    broken.sequence.append_cabinet(Cabinet(time=3, cabinet_index=0))
    with pytest.raises(ValueError, match="len\\(conditions_sequence\\)"):
        MedicalSequenceDataset([broken], condition_schema=generator.schema)
    with pytest.raises(ValueError, match="Duplicate"):
        MedicalSequenceDataset(
            [_record("same", generator, 2), _record("same", generator, 3)],
            condition_schema=generator.schema,
        )


def test_dataset_vocab_sizes_include_pad(generator: SequenceGenerator) -> None:
    dataset = MedicalSequenceDataset(
        [_record("a", generator, 6)], condition_schema=generator.schema
    )
    assert dataset.get_condition_feature_vocab_sizes() == [4, 3, 5]
    assert dataset.num_cabinets == 6
    assert dataset.get_condition_pad_token_ids() == [3, 6, 11]


# gap_closed


def test_gap_closed() -> None:
    assert gap_closed(0.5, 0.25, 0.75) == pytest.approx(0.5)
    assert gap_closed(0.75, 0.25, 0.75) == pytest.approx(1.0)
    assert gap_closed(0.25, 0.25, 0.75) == pytest.approx(0.0)
    assert math.isnan(gap_closed(0.5, 0.5, 0.5))
    assert gap_closed(0.4, 0.5, 0.5) == 0.0


def test_oracle_reports_summarise_and_score_the_gap(
    generator: SequenceGenerator,
) -> None:
    from dataset.relation_diagnostics import (
        RelationStationaryReport,
        compute_oracle_metrics,
        estimate_oracle_metrics,
    )
    from dataset.markov_trajectory_generator import MarkovTrajectoryGenerator

    stationary = analyze_relation_stationary_distribution(
        generator.relation, generator.schema
    )
    assert "top-5" in stationary.summary()
    assert stationary.top_states(1)[0][0] == pytest.approx(
        stationary.state_stationary.max()
    )
    flat = RelationStationaryReport(
        joint_states=[(0,)],
        state_stationary=np.ones(1),
        cabinet_stationary=np.ones(1),
        state_entropy_bits=0.0,
        cabinet_entropy_bits=0.0,
        max_state_entropy_bits=0.0,
        max_cabinet_entropy_bits=0.0,
        min_transition_prob=0.0,
    )
    assert flat.state_entropy_ratio == 1.0 and flat.cabinet_entropy_ratio == 1.0
    assert "WARNING" in flat.summary()

    oracle = compute_oracle_metrics(generator.relation, generator.schema)
    assert "Bayes-optimal" in oracle.summary()
    assert oracle.gap_closed_cabinet(oracle.cabinet_oracle_acc) == pytest.approx(1.0)
    assert oracle.gap_closed_condition(
        oracle.condition_random_acc[0], 0
    ) == pytest.approx(0.0)
    assert oracle.gap_closed_combined(oracle.combined_oracle_acc) == pytest.approx(1.0)

    monte_carlo = estimate_oracle_metrics(
        MarkovTrajectoryGenerator(generator), n_sequences=20, max_steps=4
    )
    assert "Monte Carlo oracle" in monte_carlo.summary()
    assert len(monte_carlo.condition_history_gain) == 3
    with pytest.raises(ValueError, match="no cabinet steps"):
        estimate_oracle_metrics(
            MarkovTrajectoryGenerator(generator), n_sequences=2, max_steps=0
        )


def test_relation_rejects_foreign_schema_and_bad_indices(
    generator: SequenceGenerator,
) -> None:
    from structures.patient_statuses import ConditionSpec, PatientConditionSchema

    relation = generator.relation
    other = PatientConditionSchema(
        [ConditionSpec(spec.n_states) for spec in generator.schema.specs]
    )
    foreign = make_patient_condition(other, [0, 1, 2], time=0)
    with pytest.raises(ValueError, match="schema"):
        relation.cabinet_distribution(foreign)
    with pytest.raises(ValueError, match="from_cabinet_idx"):
        relation.cabinet_transition_probs(
            9, make_patient_condition(generator.schema, [0, 1, 2], time=0)
        )
    with pytest.raises(ValueError, match="cabinet_idx"):
        relation.condition_transition_probs(6, 0, 0)
    with pytest.raises(ValueError, match="Invalid state"):
        relation.condition_transition_probs(0, 0, generator.schema.PAD)

    real = make_patient_condition(generator.schema, [0, 1, 2], time=1)
    with pytest.raises(ValueError, match="out of supported range"):
        relation.from_cabinet_to_condition(real, Cabinet(time=1, cabinet_index=9))
    mixed = make_patient_condition(
        generator.schema, [generator.schema.PAD, 1, 2], time=1
    )
    nxt = relation.from_cabinet_to_condition(
        mixed, Cabinet(time=1, cabinet_index=0), next_time=4
    )
    assert nxt.as_numbers()[0] == generator.schema.PAD
    assert nxt[0].time == 4

    matrix = relation.transition_matrix_to_dataframe(0, 0)
    assert matrix.shape == (3, 3)
    styled = relation.transition_matrix_to_dataframe(0, 0, style=True)
    assert hasattr(styled, "data")


def test_dataset_frames_short_sequences_and_raw_vocab(
    generator: SequenceGenerator,
) -> None:
    records = [_record("long", generator, 2), _record("short", generator, 0)]
    dataset = MedicalSequenceDataset(records, condition_schema=generator.schema)
    assert int(dataset[1]["cabinet_mask"].sum()) == 0
    assert int(dataset[1]["condition_mask"].sum()) == 1
    assert dataset.head(2, 1).shape[0] == 2
    assert dataset.to_df()["id"].tolist() == ["long", "short"]

    with pytest.raises(AssertionError):
        MedicalSequenceDataset(
            [_record("a", generator, 2)],
            condition_schema=generator.schema,
            encode_condition_pad_for_model=False,
        )

    only_pad = _record("pad", generator, 0)
    only_pad.sequence.append_cabinet(PaddingCabinet())
    only_pad.sequence.append_condition(get_padding_conditions(generator.schema, time=1))
    with pytest.raises(ValueError, match="infer num_cabinets"):
        MedicalSequenceDataset([only_pad], condition_schema=generator.schema)

    from structures.patient_statuses import ConditionSpec, PatientConditionSchema

    wider = PatientConditionSchema(
        [ConditionSpec(10), ConditionSpec(2), ConditionSpec(4)]
    )
    broken = _record("bad", generator, 1)
    broken.sequence.conditions_sequence[0] = make_patient_condition(
        wider, [9, 0, 0], time=0
    )
    with pytest.raises(ValueError, match="Invalid state"):
        MedicalSequenceDataset([broken], condition_schema=generator.schema)
