"""Trajectory generators that expose their exact next-token distributions.

A history is the observed prefix in raw zero-based codes: ``conditions`` is a
list of per-visit feature states, ``cabinets`` a list of cabinet indices.
"""

from __future__ import annotations

from typing import Protocol, Sequence, runtime_checkable

import numpy as np
import numpy.typing as npt

from structures.medical_sequence import MedicalSequence
from structures.patient_statuses import PatientConditionSchema
from .condition_cabinet_relation import PatientTerminalStatus

ConditionHistory = Sequence[Sequence[int]]
CabinetHistory = Sequence[int]


@runtime_checkable
class TrajectoryGenerator(Protocol):
    @property
    def schema(self) -> PatientConditionSchema: ...

    @property
    def n_cabinets(self) -> int: ...

    def generate_sequence(
        self, max_steps: int = 50
    ) -> tuple[MedicalSequence, PatientTerminalStatus]: ...

    def cabinet_probs(
        self, conditions: ConditionHistory, cabinets: CabinetHistory
    ) -> npt.NDArray[np.float64]:
        """P(cabinet_t | conditions[0..t], cabinets[0..t-1]).

        ``len(conditions) == len(cabinets) + 1``.
        """
        ...

    def condition_probs(
        self,
        conditions: ConditionHistory,
        cabinets: CabinetHistory,
        feature_idx: int,
    ) -> npt.NDArray[np.float64]:
        """P(feature ``feature_idx`` of condition_{t+1} | conditions[0..t], cabinets[0..t]).

        ``len(conditions) == len(cabinets)``.
        """
        ...


def sequence_history(sequence: MedicalSequence) -> tuple[list[list[int]], list[int]]:
    """Raw codes of a generated sequence."""
    conditions = [condition.as_numbers() for condition in sequence.conditions_sequence]
    cabinets = [cabinet.cabinet_index for cabinet in sequence.cabinet_sequence]
    return conditions, cabinets
