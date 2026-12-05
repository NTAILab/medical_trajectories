from __future__ import annotations

import math

import numpy as np
import pytest

from structures.cabinets import Cabinet, ICabinet, PaddingCabinet
from structures.medical_sequence import MedicalSequence, sequence_metrics
from structures.patient_statuses import (
    Condition,
    ConditionSpec,
    PatientCondition,
    PatientConditionSchema,
    get_padding_conditions,
    make_patient_condition,
)
from structures.token_layout import TokenIdLayout


def _schema() -> PatientConditionSchema:
    return PatientConditionSchema([ConditionSpec(3), ConditionSpec(2)])


def test_schema_validation_and_token_offset() -> None:
    schema = _schema()
    assert schema.patient_condition_len() == 2
    assert schema.state_count(1) == 2
    schema.validate_number(0, schema.PAD)
    with pytest.raises(ValueError, match="empty"):
        PatientConditionSchema([])
    with pytest.raises(ValueError, match="positive"):
        PatientConditionSchema([ConditionSpec(0)])
    with pytest.raises(ValueError, match="num_cabinets"):
        schema.get_offset_for_token(0, 1)
    with pytest.raises(ValueError, match="Invalid state"):
        schema.validate_number(0, 3)
    with pytest.raises(ValueError, match="Invalid state"):
        schema.validate_number(0, schema.PAD, allow_pad=False)

    layout = TokenIdLayout(schema=schema, num_cabinets=4)
    assert schema.get_offset_for_token(
        1, 0, num_cabinets=4
    ) == layout.encode_condition_feature(1, 0)


def test_patient_condition_roundtrip_and_padding() -> None:
    schema = _schema()
    condition = make_patient_condition(schema, [2, 1], time=4)
    assert condition.as_numbers() == [2, 1]
    assert len(condition) == 2
    assert condition[0].to_tuple() == (2, 4)
    assert condition.schema is schema
    assert not condition.is_padding()

    padding = get_padding_conditions(schema, time=5)
    assert padding.is_padding()
    assert padding[1].time == 5

    with pytest.raises(ValueError, match="values"):
        make_patient_condition(schema, [0], time=0)
    with pytest.raises(ValueError, match="must contain"):
        PatientCondition(schema, np.array([Condition(0, 0)], dtype=object))
    with pytest.raises(TypeError, match="Condition"):
        PatientCondition(schema, np.array([Condition(0, 0), 1], dtype=object))
    with pytest.raises(ValueError, match="Invalid state"):
        make_patient_condition(schema, [0, 9], time=0)


def test_one_binary_feature_is_a_valid_schema() -> None:
    schema = PatientConditionSchema([ConditionSpec(2)])
    condition = make_patient_condition(schema, [1], time=0)
    assert condition.as_numbers() == [1]
    assert TokenIdLayout(schema=schema, num_cabinets=1).total_vocab_size == 3 + 2


def test_cabinets_token_ids_and_padding() -> None:
    cabinet = Cabinet(time=3, cabinet_index=0)
    assert cabinet.token_id == 1
    assert cabinet.key == "CABINET_1"
    assert cabinet.short_key == "1"
    assert cabinet.cabinet_index == 0
    assert ICabinet.to_token_id(cabinet) == 1
    assert ICabinet.to_key(cabinet) == "CABINET_1"
    assert Cabinet(time=9, cabinet_index=0).token_id == cabinet.token_id

    padding = PaddingCabinet()
    assert padding.token_id == 0 and padding.key == "PAD" and padding.short_key == "PAD"
    with pytest.raises(ValueError, match="cabinet index"):
        _ = padding.cabinet_index
    with pytest.raises(ValueError, match="non-negative"):
        Cabinet(time=0, cabinet_index=-1)


def test_medical_sequence_keeps_append_order() -> None:
    schema = _schema()
    sequence = MedicalSequence()
    first = make_patient_condition(schema, [0, 1], time=0)
    second = make_patient_condition(schema, [1, 0], time=1)
    sequence.append_condition(first)
    sequence.append_cabinet(Cabinet(time=0, cabinet_index=2))
    sequence.append_condition(second)

    assert sequence.conditions_sequence == [first, second]
    assert sequence.cabinet_sequence[0].cabinet_index == 2
    assert len(sequence.get_condition_array()) == 2
    assert len(sequence.get_cabinet_array()) == 1
    assert repr(sequence) == "MedicalSequence(n_conditions=2, n_cabinets=1)"


def test_sequence_metrics_empty_singleton_and_runs() -> None:
    empty = sequence_metrics([])
    assert empty["len"] == 0 and empty["max_run_len"] == 0
    assert math.isnan(empty["entropy"]) and math.isnan(empty["repeat_rate"])

    single = sequence_metrics(["a"])
    assert single == {
        "len": 1,
        "repeat_count": 0,
        "repeat_rate": 0.0,
        "max_run_len": 1,
        "unique_count": 1,
        "unique_ratio": 1.0,
        "entropy": 0.0,
    }

    alternating = sequence_metrics([0, 1, 0, 1])
    assert alternating["repeat_count"] == 0
    assert alternating["unique_ratio"] == 0.5
    assert alternating["entropy"] == pytest.approx(1.0)
    assert alternating["max_run_len"] == 1

    run = sequence_metrics([1, 1, 1, 0])
    assert run["repeat_count"] == 2
    assert run["repeat_rate"] == pytest.approx(2 / 3)
    assert run["max_run_len"] == 3
    assert run["unique_count"] == 2
