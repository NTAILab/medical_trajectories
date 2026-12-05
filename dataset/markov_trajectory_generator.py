from __future__ import annotations

import numpy as np
import numpy.typing as npt

from structures.medical_sequence import MedicalSequence
from structures.patient_statuses import PatientConditionSchema, make_patient_condition
from .condition_cabinet_relation import PatientTerminalStatus, Relation
from .generator_protocol import CabinetHistory, ConditionHistory
from .sequence_generator import SequenceGenerator


class MarkovTrajectoryGenerator:
    """``TrajectoryGenerator`` view of an unchanged ``SequenceGenerator``.

    The Markov process only looks at the last visit, so the predictive
    distributions delegate to ``Relation`` with the last condition.
    """

    def __init__(self, generator: SequenceGenerator) -> None:
        self._generator = generator

    @property
    def generator(self) -> SequenceGenerator:
        return self._generator

    @property
    def relation(self) -> Relation:
        return self._generator.relation

    @property
    def schema(self) -> PatientConditionSchema:
        return self._generator.schema

    @property
    def n_cabinets(self) -> int:
        return self.relation.n_cabinets

    def generate_sequence(
        self, max_steps: int = 50
    ) -> tuple[MedicalSequence, PatientTerminalStatus]:
        return self._generator.generate_sequence(max_steps=max_steps)

    def cabinet_probs(
        self, conditions: ConditionHistory, cabinets: CabinetHistory
    ) -> npt.NDArray[np.float64]:
        if len(conditions) != len(cabinets) + 1:
            raise ValueError("cabinet_probs needs len(conditions) == len(cabinets) + 1")
        condition = make_patient_condition(self.schema, list(conditions[-1]), time=0)
        return self.relation.cabinet_distribution(condition)

    def condition_probs(
        self,
        conditions: ConditionHistory,
        cabinets: CabinetHistory,
        feature_idx: int,
    ) -> npt.NDArray[np.float64]:
        if len(conditions) != len(cabinets) or not cabinets:
            raise ValueError(
                "condition_probs needs len(conditions) == len(cabinets) > 0"
            )
        return self.relation.condition_transition_probs(
            int(cabinets[-1]), feature_idx, int(conditions[-1][feature_idx])
        )
