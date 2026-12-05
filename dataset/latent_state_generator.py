from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import numpy.typing as npt

from structures.cabinets import Cabinet
from structures.medical_sequence import MedicalSequence
from structures.patient_statuses import (
    ConditionSpec,
    PatientConditionSchema,
    make_patient_condition,
)
from .condition_cabinet_relation import PatientTerminalStatus
from .generator_protocol import CabinetHistory, ConditionHistory

_TERMINAL_ORDER = (
    PatientTerminalStatus.IN_PROGRESS,
    PatientTerminalStatus.SURVIVED,
    PatientTerminalStatus.DEAD,
)


def _mix_floor(
    weights: npt.NDArray[np.float64], floor: float
) -> npt.NDArray[np.float64]:
    weights = weights / weights.sum()
    return (1.0 - floor) * weights + floor / len(weights)


class LatentStateGenerator:
    """Hidden-severity generator: one visit is a noisy view of the patient.

    - severity ``z`` in ``0..n_latent-1`` stays with ``stay_prob``, moves one
      level with ``drift_prob`` (up after cabinets in the lower half, down
      after the upper half, which treats it) and jumps uniformly otherwise;
    - every feature is an independent noisy readout ``P(s_i | z)``;
    - the cabinet depends on the observed features and on ``z`` (the doctor
      sees more than the features): ``P(c | s, z)``;
    - the terminal outcome depends on ``z``.

    Because ``z`` is hidden, the exact next-token distribution depends on the
    whole history. ``cabinet_probs`` and ``condition_probs`` compute it with
    the forward filter.
    """

    def __init__(
        self,
        rng_seed: Optional[int] = None,
        n_cabinets: int = 6,
        condition_specs: Optional[list[int]] = None,
        n_latent: int = 4,
        emission_bias: float = 3.0,
        emission_floor: float = 0.10,
        stay_prob: float = 0.88,
        drift_prob: float = 0.08,
        cabinet_bias_strength: float = 8.0,
        latent_cabinet_strength: float = 10.0,
        cabinet_floor: float = 0.15,
        terminal_rate: float = 0.08,
    ) -> None:
        if n_cabinets < 2:
            raise ValueError("n_cabinets must be at least 2")
        if n_latent < 2:
            raise ValueError("n_latent must be at least 2")
        if condition_specs is None:
            condition_specs = [3, 2, 4]
        if any(n <= 1 for n in condition_specs):
            raise ValueError("Each condition must have at least 2 states")
        for name, floor in (
            ("emission_floor", emission_floor),
            ("cabinet_floor", cabinet_floor),
        ):
            if not 0.0 <= floor < 1.0:
                raise ValueError(f"{name} must be in [0, 1)")
        if stay_prob < 0.0 or drift_prob < 0.0 or stay_prob + drift_prob > 1.0:
            raise ValueError("stay_prob and drift_prob must be >= 0 with sum <= 1")
        if not 0.0 < terminal_rate < 1.0:
            raise ValueError("terminal_rate must be in (0, 1)")

        self._rng = np.random.default_rng(rng_seed)
        self._schema = PatientConditionSchema(
            specs=[ConditionSpec(n_states=n) for n in condition_specs]
        )
        self._n_cabinets = n_cabinets
        self._n_latent = n_latent
        K, C = n_latent, n_cabinets

        self._initial = np.ones(K, dtype=float) / K

        self._emission: list[npt.NDArray[np.float64]] = []
        for n_states in condition_specs:
            table = np.zeros((K, n_states), dtype=float)
            for z in range(K):
                weights = np.ones(n_states, dtype=float)
                weights[round(z * (n_states - 1) / (K - 1))] += emission_bias
                table[z] = _mix_floor(weights, emission_floor)
            self._emission.append(table)

        self._latent_transition = np.zeros((C, K, K), dtype=float)
        noise = (1.0 - stay_prob - drift_prob) / K
        for c in range(C):
            drift = -1 if 2 * c >= C else 1
            for z in range(K):
                row = np.full(K, noise, dtype=float)
                row[z] += stay_prob
                row[int(np.clip(z + drift, 0, K - 1))] += drift_prob
                self._latent_transition[c, z] = row

        self._feature_cabinet: list[npt.NDArray[np.float64]] = []
        n_features = len(condition_specs)
        for feature_idx, n_states in enumerate(condition_specs):
            offset = round(feature_idx * C / n_features)
            table = np.zeros((n_states, C), dtype=float)
            for state in range(n_states):
                preferred = (round(state * (C - 1) / (n_states - 1)) + offset) % C
                weights = np.ones(C, dtype=float)
                weights[preferred] += cabinet_bias_strength
                table[state] = _mix_floor(weights, cabinet_floor)
            self._feature_cabinet.append(table)

        self._latent_cabinet = np.zeros((K, C), dtype=float)
        for z in range(K):
            weights = np.ones(C, dtype=float)
            weights[round(z * (C - 1) / (K - 1))] += latent_cabinet_strength
            self._latent_cabinet[z] = weights / weights.sum()

        severity = np.linspace(0.0, 1.0, K)
        self._terminal = np.stack(
            [
                np.full(K, 1.0 - terminal_rate),
                terminal_rate * (1.0 - severity),
                terminal_rate * severity,
            ],
            axis=1,
        )

    @property
    def schema(self) -> PatientConditionSchema:
        return self._schema

    @property
    def n_cabinets(self) -> int:
        return self._n_cabinets

    @property
    def n_latent(self) -> int:
        return self._n_latent

    def _emission_likelihood(self, values: Sequence[int]) -> npt.NDArray[np.float64]:
        likelihood = np.ones(self._n_latent, dtype=float)
        for feature_idx, value in enumerate(values):
            likelihood *= self._emission[feature_idx][:, int(value)]
        return likelihood

    def cabinet_given_state(self, values: Sequence[int]) -> npt.NDArray[np.float64]:
        """``P(cabinet | observed features, z)`` with shape ``[n_latent, n_cabinets]``."""
        scores = np.ones(self._n_cabinets, dtype=float)
        for feature_idx, value in enumerate(values):
            scores = scores * self._feature_cabinet[feature_idx][int(value)]
        joint = self._latent_cabinet * scores[None, :]
        return joint / joint.sum(axis=1, keepdims=True)

    def _filter(
        self, conditions: ConditionHistory, cabinets: CabinetHistory
    ) -> npt.NDArray[np.float64]:
        """``P(z_t | conditions[0..t], cabinets[0..t-1])``, ``t = len(conditions) - 1``."""
        if len(conditions) != len(cabinets) + 1:
            raise ValueError("filter needs len(conditions) == len(cabinets) + 1")
        belief = self._initial * self._emission_likelihood(conditions[0])
        belief /= belief.sum()
        for t, cabinet_idx in enumerate(cabinets):
            c = int(cabinet_idx)
            belief = (
                belief
                * self._terminal[:, 0]
                * self.cabinet_given_state(conditions[t])[:, c]
            )
            belief = belief @ self._latent_transition[c]
            belief = belief * self._emission_likelihood(conditions[t + 1])
            belief /= belief.sum()
        return belief

    def cabinet_probs(
        self, conditions: ConditionHistory, cabinets: CabinetHistory
    ) -> npt.NDArray[np.float64]:
        belief = self._filter(conditions, cabinets) * self._terminal[:, 0]
        belief /= belief.sum()
        return belief @ self.cabinet_given_state(conditions[-1])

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
        c = int(cabinets[-1])
        belief = self._filter(conditions, cabinets[:-1])
        belief = (
            belief
            * self._terminal[:, 0]
            * self.cabinet_given_state(conditions[-1])[:, c]
        )
        belief /= belief.sum()
        return (belief @ self._latent_transition[c]) @ self._emission[feature_idx]

    def _sample(self, probs: npt.NDArray[np.float64]) -> int:
        return int(self._rng.choice(len(probs), p=probs))

    def _emit(self, z: int) -> list[int]:
        return [self._sample(table[z]) for table in self._emission]

    def generate_sequence(
        self, max_steps: int = 50
    ) -> tuple[MedicalSequence, PatientTerminalStatus]:
        z = self._sample(self._initial)
        values = self._emit(z)
        current = make_patient_condition(self._schema, values, time=0)
        sequence = MedicalSequence()
        sequence.append_condition(current)

        for _ in range(max_steps):
            terminal_status = _TERMINAL_ORDER[self._sample(self._terminal[z])]
            if terminal_status is not PatientTerminalStatus.IN_PROGRESS:
                return sequence, terminal_status

            time = current[0].time
            cabinet_idx = self._sample(self.cabinet_given_state(values)[z])
            z = self._sample(self._latent_transition[cabinet_idx, z])
            values = self._emit(z)
            current = make_patient_condition(self._schema, values, time=time + 1)
            sequence.append_cabinet(Cabinet(time=time, cabinet_index=cabinet_idx))
            sequence.append_condition(current)

        return sequence, PatientTerminalStatus.IN_PROGRESS
