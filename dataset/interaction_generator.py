from __future__ import annotations

from typing import Optional

import numpy as np
import numpy.typing as npt

from structures.cabinets import Cabinet
from structures.medical_sequence import MedicalSequence
from structures.patient_statuses import PatientConditionSchema, make_patient_condition
from .condition_cabinet_relation import PatientTerminalStatus, Relation
from .generator_protocol import CabinetHistory, ConditionHistory
from .sequence_generator import SequenceGenerator


class InteractionGenerator:
    """First-order generator where the next feature value depends on the whole visit.

    Cabinet choice and terminal outcome come from an internal
    ``SequenceGenerator`` built with the same parameters, so only
    ``P(s'_i | cabinet, s)`` differs from the Markov baseline:

    - persistence: odd cabinets pull weakly (``weak_transition_bias`` <
      ``self_loop_bias``), so the previous value of the feature is the mode;
    - gating: when feature ``(i + 1) % F`` is in the upper half of its range,
      the state a cabinet pulls feature ``i`` towards is mirrored.
    """

    def __init__(
        self,
        rng_seed: Optional[int] = None,
        n_cabinets: int = 6,
        condition_specs: Optional[list[int]] = None,
        transition_bias: float = 5.0,
        weak_transition_bias: float = 1.5,
        self_loop_bias: float = 3.0,
        gating: bool = True,
        cabinet_bias_strength: float = 8.0,
        cabinet_floor: float = 0.15,
        condition_floor: float = 0.10,
    ) -> None:
        if not 0.0 <= condition_floor < 1.0:
            raise ValueError("condition_floor must be in [0, 1)")
        self._base = SequenceGenerator(
            rng_seed=rng_seed,
            n_cabinets=n_cabinets,
            condition_specs=condition_specs,
            cabinet_bias_strength=cabinet_bias_strength,
            cabinet_floor=cabinet_floor,
            condition_floor=condition_floor,
        )
        self._rng = np.random.default_rng(None if rng_seed is None else [rng_seed, 1])
        self._transition_bias = transition_bias
        self._weak_transition_bias = weak_transition_bias
        self._self_loop_bias = self_loop_bias
        self._gating = gating
        self._condition_floor = condition_floor

    def _feature_transition(
        self, cabinet_idx: int, feature_idx: int, state: tuple[int, ...]
    ) -> npt.NDArray[np.float64]:
        n_cabinets = self.n_cabinets
        n_states = self.schema.state_count(feature_idx)
        if n_cabinets == 1:
            target = n_states // 2
        else:
            target = int(round(cabinet_idx * (n_states - 1) / (n_cabinets - 1)))

        if self._gating:
            gate_idx = (feature_idx + 1) % len(state)
            if gate_idx != feature_idx and 2 * state[
                gate_idx
            ] >= self.schema.state_count(gate_idx):
                target = n_states - 1 - target

        bias = self._weak_transition_bias if cabinet_idx % 2 else self._transition_bias
        structured = np.ones(n_states, dtype=float)
        structured[target] += bias
        structured[state[feature_idx]] += self._self_loop_bias
        structured /= structured.sum()
        return (
            1.0 - self._condition_floor
        ) * structured + self._condition_floor / n_states

    @property
    def relation(self) -> Relation:
        """Relation used for cabinet choice and terminal outcome only."""
        return self._base.relation

    @property
    def schema(self) -> PatientConditionSchema:
        return self._base.schema

    @property
    def n_cabinets(self) -> int:
        return self.relation.n_cabinets

    def feature_transition_probs(
        self, cabinet_idx: int, feature_idx: int, state: tuple[int, ...]
    ) -> npt.NDArray[np.float64]:
        """``P(s'_i | cabinet, visit)``. Computed from the visit, not a joint table."""
        if len(state) != self.schema.patient_condition_len():
            raise ValueError(
                f"state width {len(state)} does not match the schema "
                f"({self.schema.patient_condition_len()} features)"
            )
        return self._feature_transition(
            cabinet_idx, feature_idx, tuple(int(v) for v in state)
        ).copy()

    def generate_sequence(
        self, max_steps: int = 50
    ) -> tuple[MedicalSequence, PatientTerminalStatus]:
        relation = self.relation
        values = [
            int(self._rng.integers(0, spec.n_states)) for spec in self.schema.specs
        ]
        current = make_patient_condition(self.schema, values, time=0)
        sequence = MedicalSequence()
        sequence.append_condition(current)

        for _ in range(max_steps):
            terminal_status = relation.determine_terminal_status(current)
            if terminal_status in (
                PatientTerminalStatus.SURVIVED,
                PatientTerminalStatus.DEAD,
            ):
                return sequence, terminal_status

            cabinet = relation.from_condition_to_cabinet(current)
            state = tuple(current.as_numbers())
            next_values = [
                int(
                    self._rng.choice(
                        self.schema.state_count(i),
                        p=self.feature_transition_probs(
                            cabinet.cabinet_index, i, state
                        ),
                    )
                )
                for i in range(len(state))
            ]
            next_condition = make_patient_condition(
                self.schema, next_values, time=current[0].time + 1
            )
            sequence.append_cabinet(cabinet)
            sequence.append_condition(next_condition)
            current = next_condition

        return sequence, PatientTerminalStatus.IN_PROGRESS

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
        return self.feature_transition_probs(
            int(cabinets[-1]), feature_idx, tuple(conditions[-1])
        )
