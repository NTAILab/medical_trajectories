"""Deterministic trajectories: every next token is the mode of the inner generator.

The wrapped generator still supplies the initial visit. After that, cabinets
and features follow ``argmax`` of its exact predictive distributions, and
those distributions are reported as one-hot. Teacher-forcing accuracy on the
resulting data has a Bayes ceiling of 1. Terminal stopping is not applied:
every sequence runs for ``max_steps``.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from structures.cabinets import Cabinet
from structures.medical_sequence import MedicalSequence
from structures.patient_statuses import PatientConditionSchema, make_patient_condition
from .condition_cabinet_relation import PatientTerminalStatus
from .generator_protocol import (
    CabinetHistory,
    ConditionHistory,
    TrajectoryGenerator,
    sequence_history,
)
from .relation_diagnostics import greedy_rollout


class GreedyTrajectoryGenerator:
    def __init__(self, inner: TrajectoryGenerator) -> None:
        self._inner = inner

    @property
    def inner(self) -> TrajectoryGenerator:
        return self._inner

    @property
    def schema(self) -> PatientConditionSchema:
        return self._inner.schema

    @property
    def n_cabinets(self) -> int:
        return self._inner.n_cabinets

    def cabinet_probs(
        self, conditions: ConditionHistory, cabinets: CabinetHistory
    ) -> npt.NDArray[np.float64]:
        return _one_hot(self._inner.cabinet_probs(conditions, cabinets))

    def condition_probs(
        self,
        conditions: ConditionHistory,
        cabinets: CabinetHistory,
        feature_idx: int,
    ) -> npt.NDArray[np.float64]:
        return _one_hot(self._inner.condition_probs(conditions, cabinets, feature_idx))

    def generate_sequence(
        self, max_steps: int = 50
    ) -> tuple[MedicalSequence, PatientTerminalStatus]:
        if max_steps < 0:
            raise ValueError(f"max_steps must be >= 0, got {max_steps}")
        seed, _status = self._inner.generate_sequence(max_steps=0)
        initial = sequence_history(seed)[0][0]
        conditions, cabinets = greedy_rollout(self, initial, max_steps)
        sequence = MedicalSequence()
        for time, values in enumerate(conditions):
            sequence.append_condition(
                make_patient_condition(self.schema, values, time=time)
            )
            if time < len(cabinets):
                sequence.append_cabinet(
                    Cabinet(time=time, cabinet_index=cabinets[time])
                )
        return sequence, PatientTerminalStatus.IN_PROGRESS


def _one_hot(probs: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    out = np.zeros_like(probs, dtype=float)
    out[int(np.argmax(probs))] = 1.0
    return out
