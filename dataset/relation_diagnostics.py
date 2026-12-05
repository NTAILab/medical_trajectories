from __future__ import annotations

import itertools
import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from structures.patient_statuses import PatientConditionSchema
from .condition_cabinet_relation import Relation
from .generator_protocol import TrajectoryGenerator, sequence_history


def _entropy_nats(probs: npt.NDArray[np.float64]) -> float:
    positive = probs[probs > 0]
    return float(-(positive * np.log(positive)).sum())


def gap_closed(
    model_acc: float,
    random_acc: float,
    oracle_acc: float,
) -> float:
    """
    Fraction of the learnable accuracy gap captured by ``model_acc``.

    Returns NaN when oracle and random baselines coincide (no learnable gap).
    """
    denom = oracle_acc - random_acc
    if denom <= 0.0:
        return math.nan if model_acc >= oracle_acc else 0.0
    return (model_acc - random_acc) / denom


@dataclass
class RelationJointDynamics:
    joint_states: list[tuple[int, ...]]
    state_stationary: npt.NDArray[np.float64]
    cabinet_given_state: npt.NDArray[np.float64]
    transition_matrix: npt.NDArray[np.float64]
    n_states_per_feature: list[int]

    @property
    def n_joint(self) -> int:
        return len(self.joint_states)

    @property
    def n_cabinets(self) -> int:
        return int(self.cabinet_given_state.shape[1])


def _build_joint_dynamics(
    relation: Relation,
    schema: PatientConditionSchema,
    power_iterations: int = 20000,
    tol: float = 1e-14,
) -> RelationJointDynamics:
    n_conditions = schema.patient_condition_len()
    n_states_per_feature = [schema.state_count(i) for i in range(n_conditions)]
    n_cabinets = relation._n_cabinets

    joint_states = list(itertools.product(*[range(n) for n in n_states_per_feature]))
    n_joint = len(joint_states)
    state_to_idx = {state: idx for idx, state in enumerate(joint_states)}

    cabinet_given_state = np.zeros((n_joint, n_cabinets), dtype=float)
    for state_idx, state in enumerate(joint_states):
        scores = relation._cabinet_prior.copy()
        for feature_idx, value in enumerate(state):
            scores *= relation._cabinet_condition_likelihood[feature_idx, value, :]
        total = scores.sum()
        cabinet_given_state[state_idx, :] = (
            scores / total if total > 0 else np.ones(n_cabinets) / n_cabinets
        )

    transition_matrix = np.zeros((n_joint, n_joint), dtype=float)
    for state_idx, state in enumerate(joint_states):
        for cabinet_idx in range(n_cabinets):
            cabinet_prob = cabinet_given_state[state_idx, cabinet_idx]
            if cabinet_prob <= 0.0:
                continue
            per_feature_dists = [
                relation._condition_transition[
                    cabinet_idx,
                    feature_idx,
                    state[feature_idx],
                    : n_states_per_feature[feature_idx],
                ]
                for feature_idx in range(n_conditions)
            ]
            for next_state in joint_states:
                step_prob = cabinet_prob
                for feature_idx, next_value in enumerate(next_state):
                    step_prob *= per_feature_dists[feature_idx][next_value]
                transition_matrix[state_idx, state_to_idx[next_state]] += step_prob

    if not np.allclose(transition_matrix.sum(axis=1), 1.0):
        raise ValueError("joint transition matrix rows must sum to 1")

    stationary = np.ones(n_joint, dtype=float) / n_joint
    for _ in range(power_iterations):
        stationary_next = stationary @ transition_matrix
        if np.allclose(stationary_next, stationary, atol=tol):
            stationary = stationary_next
            break
        stationary = stationary_next
    stationary = stationary / stationary.sum()

    return RelationJointDynamics(
        joint_states=joint_states,
        state_stationary=stationary,
        cabinet_given_state=cabinet_given_state,
        transition_matrix=transition_matrix,
        n_states_per_feature=n_states_per_feature,
    )


@dataclass
class RelationStationaryReport:
    joint_states: list[tuple[int, ...]]
    state_stationary: npt.NDArray[np.float64]
    cabinet_stationary: npt.NDArray[np.float64]
    state_entropy_bits: float
    cabinet_entropy_bits: float
    max_state_entropy_bits: float
    max_cabinet_entropy_bits: float
    min_transition_prob: float

    @property
    def state_entropy_ratio(self) -> float:
        return (
            self.state_entropy_bits / self.max_state_entropy_bits
            if self.max_state_entropy_bits > 0
            else 1.0
        )

    @property
    def cabinet_entropy_ratio(self) -> float:
        return (
            self.cabinet_entropy_bits / self.max_cabinet_entropy_bits
            if self.max_cabinet_entropy_bits > 0
            else 1.0
        )

    def top_states(self, n: int = 5) -> list[tuple[float, tuple[int, ...]]]:
        order = np.argsort(-self.state_stationary)[:n]
        return [(float(self.state_stationary[i]), self.joint_states[i]) for i in order]

    def is_balanced(self, min_ratio: float = 0.85) -> bool:
        """
        True if both the joint-condition-state distribution and the cabinet
        distribution retain at least `min_ratio` of their maximum possible
        entropy in the long run. This is the check to assert on before
        trusting a Relation/SequenceGenerator to produce non-dominated data.
        """
        return (
            self.cabinet_entropy_ratio >= min_ratio
            and self.state_entropy_ratio >= min_ratio
        )

    def summary(self) -> str:
        lines = [
            f"joint-state stationary entropy: {self.state_entropy_bits:.3f} / "
            f"{self.max_state_entropy_bits:.3f} bits ({self.state_entropy_ratio*100:.1f}% of max)",
            f"cabinet stationary entropy:     {self.cabinet_entropy_bits:.3f} / "
            f"{self.max_cabinet_entropy_bits:.3f} bits ({self.cabinet_entropy_ratio*100:.1f}% of max)",
            f"cabinet stationary distribution: {np.round(self.cabinet_stationary, 3).tolist()}",
            f"min single-step transition probability: {self.min_transition_prob:.6f} "
            f"({'OK: irreducible, no hard absorbing state' if self.min_transition_prob > 0 else 'WARNING: exact zero found -> possible absorbing state'})",
            "top-5 joint condition states by long-run share:",
        ]
        for prob, state in self.top_states(5):
            lines.append(f"    {state}: {prob*100:.1f}%")
        return "\n".join(lines)


@dataclass
class RelationOracleReport:
    """
    Bayes-optimal (oracle) metrics for next-step prediction under the true
    ``Relation`` dynamics, weighted by the long-run joint-state distribution.

    These values are exact ceilings for teacher-forcing evaluation: the model
    sees the true history and (for condition steps) the true sampled cabinet.
    """

    cabinet_oracle_acc: float
    cabinet_random_acc: float
    cabinet_oracle_cross_entropy_nats: float
    cabinet_oracle_perplexity: float

    condition_oracle_acc: list[float] = field(default_factory=list)
    condition_random_acc: list[float] = field(default_factory=list)
    condition_oracle_cross_entropy_nats: list[float] = field(default_factory=list)
    condition_oracle_perplexity: list[float] = field(default_factory=list)

    combined_oracle_acc: float = 0.0
    combined_random_acc: float = 0.0
    combined_oracle_cross_entropy_nats: float = 0.0
    combined_oracle_perplexity: float = 0.0

    rollout_oracle_acc: dict[int, float] = field(default_factory=dict)

    def gap_closed_cabinet(self, model_acc: float) -> float:
        return gap_closed(model_acc, self.cabinet_random_acc, self.cabinet_oracle_acc)

    def gap_closed_condition(self, model_acc: float, feature_idx: int) -> float:
        return gap_closed(
            model_acc,
            self.condition_random_acc[feature_idx],
            self.condition_oracle_acc[feature_idx],
        )

    def gap_closed_combined(self, model_acc: float) -> float:
        return gap_closed(
            model_acc,
            self.combined_random_acc,
            self.combined_oracle_acc,
        )

    def summary(self) -> str:
        lines = [
            "Bayes-optimal (oracle) next-step metrics:",
            f"  cabinet accuracy:     {self.cabinet_oracle_acc:.4f}  "
            f"(random {self.cabinet_random_acc:.4f}, "
            f"perplexity {self.cabinet_oracle_perplexity:.3f})",
            f"  combined token acc:   {self.combined_oracle_acc:.4f}  "
            f"(random {self.combined_random_acc:.4f}, "
            f"perplexity {self.combined_oracle_perplexity:.3f})",
        ]
        for idx, acc in enumerate(self.condition_oracle_acc):
            lines.append(
                f"  condition[{idx}] acc:  {acc:.4f}  "
                f"(random {self.condition_random_acc[idx]:.4f}, "
                f"perplexity {self.condition_oracle_perplexity[idx]:.3f})"
            )
        if self.rollout_oracle_acc:
            rollout_parts = [
                f"T={steps}:{acc:.4f}"
                for steps, acc in sorted(self.rollout_oracle_acc.items())
            ]
            lines.append(
                "  rollout cabinet acc (i.i.d. per-step ceiling): "
                + ", ".join(rollout_parts)
            )
        return "\n".join(lines)


def compute_oracle_metrics(
    relation: Relation,
    schema: PatientConditionSchema,
    *,
    power_iterations: int = 20000,
    tol: float = 1e-14,
    rollout_steps: tuple[int, ...] = (1, 3, 5, 10),
) -> RelationOracleReport:
    """
    Compute exact Bayes-optimal accuracy and cross-entropy ceilings for the
    generative process defined by ``relation``.

    Cabinet step: predict ``argmax P(cabinet | condition)`` with weight
    ``pi(state)``.

    Condition step: predict ``argmax P(next_state | cabinet, old_state)``
    per feature with weight ``pi(state) * P(cabinet | state)``.

    ``combined_*`` averages cabinet and all condition features with equal
    token weight (1 cabinet + F features per generator step).
    """
    dynamics = _build_joint_dynamics(
        relation,
        schema,
        power_iterations=power_iterations,
        tol=tol,
    )
    n_conditions = len(dynamics.n_states_per_feature)
    n_cabinets = dynamics.n_cabinets
    pi = dynamics.state_stationary

    cabinet_oracle_acc = 0.0
    cabinet_oracle_cross_entropy_nats = 0.0
    for state_idx in range(dynamics.n_joint):
        cabinet_probs = dynamics.cabinet_given_state[state_idx]
        weight = pi[state_idx]
        cabinet_oracle_acc += weight * float(cabinet_probs.max())
        cabinet_oracle_cross_entropy_nats += weight * _entropy_nats(cabinet_probs)

    condition_oracle_acc = [0.0] * n_conditions
    condition_oracle_cross_entropy_nats = [0.0] * n_conditions
    for state_idx, state in enumerate(dynamics.joint_states):
        state_weight = pi[state_idx]
        for cabinet_idx in range(n_cabinets):
            context_weight = (
                state_weight * dynamics.cabinet_given_state[state_idx, cabinet_idx]
            )
            if context_weight <= 0.0:
                continue
            for feature_idx in range(n_conditions):
                n_states = dynamics.n_states_per_feature[feature_idx]
                feature_probs = relation._condition_transition[
                    cabinet_idx,
                    feature_idx,
                    state[feature_idx],
                    :n_states,
                ]
                condition_oracle_acc[feature_idx] += context_weight * float(
                    feature_probs.max()
                )
                condition_oracle_cross_entropy_nats[
                    feature_idx
                ] += context_weight * _entropy_nats(feature_probs)

    cabinet_random_acc = 1.0 / n_cabinets
    condition_random_acc = [
        1.0 / n_states for n_states in dynamics.n_states_per_feature
    ]

    token_count = 1 + n_conditions
    combined_oracle_acc = (cabinet_oracle_acc + sum(condition_oracle_acc)) / token_count
    combined_random_acc = (cabinet_random_acc + sum(condition_random_acc)) / token_count
    combined_oracle_cross_entropy_nats = (
        cabinet_oracle_cross_entropy_nats + sum(condition_oracle_cross_entropy_nats)
    ) / token_count

    rollout_oracle_acc = {steps: cabinet_oracle_acc**steps for steps in rollout_steps}

    return RelationOracleReport(
        cabinet_oracle_acc=cabinet_oracle_acc,
        cabinet_random_acc=cabinet_random_acc,
        cabinet_oracle_cross_entropy_nats=cabinet_oracle_cross_entropy_nats,
        cabinet_oracle_perplexity=math.exp(cabinet_oracle_cross_entropy_nats),
        condition_oracle_acc=condition_oracle_acc,
        condition_random_acc=condition_random_acc,
        condition_oracle_cross_entropy_nats=condition_oracle_cross_entropy_nats,
        condition_oracle_perplexity=[
            math.exp(value) for value in condition_oracle_cross_entropy_nats
        ],
        combined_oracle_acc=combined_oracle_acc,
        combined_random_acc=combined_random_acc,
        combined_oracle_cross_entropy_nats=combined_oracle_cross_entropy_nats,
        combined_oracle_perplexity=math.exp(combined_oracle_cross_entropy_nats),
        rollout_oracle_acc=rollout_oracle_acc,
    )


def analyze_relation_stationary_distribution(
    relation: Relation,
    schema: PatientConditionSchema,
    power_iterations: int = 20000,
    tol: float = 1e-14,
) -> RelationStationaryReport:
    """
    Builds the EXACT joint transition matrix implied by `relation` over all
    combinations of condition-feature states (marginalizing out the cabinet
    choice at each step), and computes its true long-run (stationary)
    distribution via power iteration.

    This is deterministic - no sampling noise - so it catches "domination"
    (a handful of states/cabinets soaking up most of the probability mass)
    *before* you spend time generating sequences. The condition-state space
    must be small enough to enumerate exactly (product of all per-feature
    cardinalities); for the sizes used here (a few features, a handful of
    states each) this is a few dozen states and is essentially instant.
    """
    dynamics = _build_joint_dynamics(
        relation,
        schema,
        power_iterations=power_iterations,
        tol=tol,
    )
    cabinet_marginal = dynamics.state_stationary @ dynamics.cabinet_given_state

    def entropy_bits(probs: npt.NDArray[np.float64]) -> float:
        positive = probs[probs > 0]
        return float(-(positive * np.log2(positive)).sum())

    return RelationStationaryReport(
        joint_states=dynamics.joint_states,
        state_stationary=dynamics.state_stationary,
        cabinet_stationary=cabinet_marginal,
        state_entropy_bits=entropy_bits(dynamics.state_stationary),
        cabinet_entropy_bits=entropy_bits(cabinet_marginal),
        max_state_entropy_bits=float(np.log2(dynamics.n_joint)),
        max_cabinet_entropy_bits=float(np.log2(dynamics.n_cabinets)),
        min_transition_prob=float(dynamics.transition_matrix.min()),
    )


@dataclass
class FirstOrderDynamics:
    """Exact joint dynamics of a generator that only looks at the last visit."""

    joint_states: list[tuple[int, ...]]
    state_stationary: npt.NDArray[np.float64]
    cabinet_given_state: npt.NDArray[np.float64]
    feature_probs: list[npt.NDArray[np.float64]]
    transition_matrix: npt.NDArray[np.float64]


def first_order_dynamics(
    generator: TrajectoryGenerator,
    *,
    power_iterations: int = 20000,
    tol: float = 1e-14,
) -> FirstOrderDynamics:
    """Enumerate a first-order generator through its predictive distributions.

    ``feature_probs[i][state, cabinet]`` is ``P(s'_i | cabinet, state)``. Only
    valid for generators whose next-step distributions depend on the last
    visit alone (Markov, interaction); a latent-state generator would be
    silently treated as if its history were one visit long.
    """
    schema = generator.schema
    n_states = [schema.state_count(i) for i in range(schema.patient_condition_len())]
    n_cabinets = generator.n_cabinets
    joint_states = list(itertools.product(*[range(n) for n in n_states]))
    n_joint = len(joint_states)

    cabinet_given_state = np.array(
        [generator.cabinet_probs([list(state)], []) for state in joint_states],
        dtype=float,
    )
    feature_probs = [np.zeros((n_joint, n_cabinets, n), dtype=float) for n in n_states]
    transition_matrix = np.zeros((n_joint, n_joint), dtype=float)
    for state_idx, state in enumerate(joint_states):
        for cabinet_idx in range(n_cabinets):
            per_feature = []
            for feature_idx in range(len(n_states)):
                probs = generator.condition_probs(
                    [list(state)], [cabinet_idx], feature_idx
                )
                feature_probs[feature_idx][state_idx, cabinet_idx] = probs
                per_feature.append(probs)
            joint_next = per_feature[0]
            for probs in per_feature[1:]:
                joint_next = np.multiply.outer(joint_next, probs)
            transition_matrix[state_idx] += (
                cabinet_given_state[state_idx, cabinet_idx] * joint_next.ravel()
            )

    if not np.allclose(transition_matrix.sum(axis=1), 1.0):
        raise ValueError("joint transition matrix rows must sum to 1")

    stationary = np.ones(n_joint, dtype=float) / n_joint
    for _ in range(power_iterations):
        stationary_next = stationary @ transition_matrix
        if np.allclose(stationary_next, stationary, atol=tol):
            stationary = stationary_next
            break
        stationary = stationary_next
    stationary = stationary / stationary.sum()

    return FirstOrderDynamics(
        joint_states=joint_states,
        state_stationary=stationary,
        cabinet_given_state=cabinet_given_state,
        feature_probs=feature_probs,
        transition_matrix=transition_matrix,
    )


def compute_first_order_oracle_metrics(
    generator: TrajectoryGenerator,
    *,
    rollout_steps: tuple[int, ...] = (1, 3, 5, 10),
) -> RelationOracleReport:
    """``compute_oracle_metrics`` for any first-order ``TrajectoryGenerator``."""
    dynamics = first_order_dynamics(generator)
    pi = dynamics.state_stationary
    n_features = len(dynamics.feature_probs)

    cabinet_oracle_acc = 0.0
    cabinet_ce = 0.0
    condition_oracle_acc = [0.0] * n_features
    condition_ce = [0.0] * n_features
    for state_idx in range(len(dynamics.joint_states)):
        cabinet_probs = dynamics.cabinet_given_state[state_idx]
        cabinet_oracle_acc += pi[state_idx] * float(cabinet_probs.max())
        cabinet_ce += pi[state_idx] * _entropy_nats(cabinet_probs)
        for cabinet_idx, cabinet_prob in enumerate(cabinet_probs):
            weight = pi[state_idx] * cabinet_prob
            for feature_idx in range(n_features):
                probs = dynamics.feature_probs[feature_idx][state_idx, cabinet_idx]
                condition_oracle_acc[feature_idx] += weight * float(probs.max())
                condition_ce[feature_idx] += weight * _entropy_nats(probs)

    cabinet_random_acc = 1.0 / generator.n_cabinets
    condition_random_acc = [1.0 / p.shape[-1] for p in dynamics.feature_probs]
    token_count = 1 + n_features
    combined_ce = (cabinet_ce + sum(condition_ce)) / token_count
    return RelationOracleReport(
        cabinet_oracle_acc=cabinet_oracle_acc,
        cabinet_random_acc=cabinet_random_acc,
        cabinet_oracle_cross_entropy_nats=cabinet_ce,
        cabinet_oracle_perplexity=math.exp(cabinet_ce),
        condition_oracle_acc=condition_oracle_acc,
        condition_random_acc=condition_random_acc,
        condition_oracle_cross_entropy_nats=condition_ce,
        condition_oracle_perplexity=[math.exp(value) for value in condition_ce],
        combined_oracle_acc=(cabinet_oracle_acc + sum(condition_oracle_acc))
        / token_count,
        combined_random_acc=(cabinet_random_acc + sum(condition_random_acc))
        / token_count,
        combined_oracle_cross_entropy_nats=combined_ce,
        combined_oracle_perplexity=math.exp(combined_ce),
        rollout_oracle_acc={
            steps: cabinet_oracle_acc**steps for steps in rollout_steps
        },
    )


def mode_flip_mass(
    generator: TrajectoryGenerator,
    *,
    atol: float = 1e-12,
) -> npt.NDArray[np.float64]:
    """Stationary mass on which one input changes the Bayes class of a next feature.

    Entry ``[i, p]`` is the weight of contexts ``(state, cabinet)`` where some
    other value of player ``p`` (previous feature ``p`` for ``p < F``, the
    cabinet for ``p == F``) makes the current mode of ``P(s'_i | ...)`` no
    longer a mode. Zero means the input never changes the predicted class, so
    accuracy cannot reward learning it.
    """
    dynamics = first_order_dynamics(generator)
    states = dynamics.joint_states
    index = {state: k for k, state in enumerate(states)}
    n_features = len(dynamics.feature_probs)
    n_cabinets = generator.n_cabinets
    n_states = [p.shape[-1] for p in dynamics.feature_probs]
    mass = np.zeros((n_features, n_features + 1), dtype=float)

    def flips(alternative: npt.NDArray[np.float64], mode: int) -> bool:
        return bool(alternative[mode] < alternative.max() - atol)

    for state_idx, state in enumerate(states):
        for cabinet_idx in range(n_cabinets):
            weight = (
                dynamics.state_stationary[state_idx]
                * dynamics.cabinet_given_state[state_idx, cabinet_idx]
            )
            for feature_idx, probs in enumerate(dynamics.feature_probs):
                mode = int(probs[state_idx, cabinet_idx].argmax())
                for player in range(n_features):
                    for value in range(n_states[player]):
                        if value == state[player]:
                            continue
                        other = list(state)
                        other[player] = value
                        if flips(probs[index[tuple(other)], cabinet_idx], mode):
                            mass[feature_idx, player] += weight
                            break
                if any(
                    flips(probs[state_idx, other_cabinet], mode)
                    for other_cabinet in range(n_cabinets)
                    if other_cabinet != cabinet_idx
                ):
                    mass[feature_idx, n_features] += weight
    return mass


@dataclass
class MonteCarloOracleReport:
    """Bayes ceilings estimated on sampled trajectories.

    ``*_oracle_*`` uses the full history. ``*_last_visit_*`` is the best
    predictor that sees only the last visit (and, for condition steps, the
    cabinet): within each last-visit context it averages the full-history
    predictive distribution. Their difference is what history adds.
    """

    n_sequences: int
    n_cabinet_steps: int
    cabinet_oracle_acc: float
    cabinet_oracle_cross_entropy_nats: float
    cabinet_last_visit_acc: float
    cabinet_last_visit_cross_entropy_nats: float
    cabinet_random_acc: float
    condition_oracle_acc: list[float]
    condition_oracle_cross_entropy_nats: list[float]
    condition_last_visit_acc: list[float]
    condition_last_visit_cross_entropy_nats: list[float]
    condition_random_acc: list[float]
    visit_oracle_acc: float

    @property
    def cabinet_history_gain(self) -> float:
        return self.cabinet_oracle_acc - self.cabinet_last_visit_acc

    @property
    def condition_history_gain(self) -> list[float]:
        return [
            full - last
            for full, last in zip(
                self.condition_oracle_acc, self.condition_last_visit_acc, strict=True
            )
        ]

    def summary(self) -> str:
        lines = [
            f"Monte Carlo oracle ({self.n_sequences} sequences, "
            f"{self.n_cabinet_steps} cabinet steps):",
            f"  cabinet acc: history {self.cabinet_oracle_acc:.4f}, "
            f"last visit {self.cabinet_last_visit_acc:.4f}, "
            f"random {self.cabinet_random_acc:.4f}; "
            f"CE history {self.cabinet_oracle_cross_entropy_nats:.4f}, "
            f"last visit {self.cabinet_last_visit_cross_entropy_nats:.4f}",
            f"  visit acc: history {self.visit_oracle_acc:.4f}",
        ]
        for i, acc in enumerate(self.condition_oracle_acc):
            lines.append(
                f"  condition[{i}] acc: history {acc:.4f}, "
                f"last visit {self.condition_last_visit_acc[i]:.4f}, "
                f"random {self.condition_random_acc[i]:.4f}; "
                f"CE history {self.condition_oracle_cross_entropy_nats[i]:.4f}, "
                f"last visit {self.condition_last_visit_cross_entropy_nats[i]:.4f}"
            )
        return "\n".join(lines)


def _last_visit_ceiling(
    sums: dict[tuple, npt.NDArray[np.float64]], total: int
) -> tuple[float, float]:
    acc = 0.0
    ce = 0.0
    for summed in sums.values():
        count = float(summed.sum())
        acc += float(summed.max())
        ce += count * _entropy_nats(summed / count)
    return acc / total, ce / total


def estimate_oracle_metrics(
    generator: TrajectoryGenerator,
    *,
    n_sequences: int = 2000,
    max_steps: int = 50,
) -> MonteCarloOracleReport:
    """Average the exact predictive distributions over freshly sampled trajectories.

    Works for any ``TrajectoryGenerator``. Draws from the generator's own
    RNG, so pass a separately seeded instance to keep a dataset reproducible.
    Steps are weighted as they occur in finite trajectories, not by the
    stationary distribution used in ``compute_oracle_metrics``.
    """
    schema = generator.schema
    n_features = schema.patient_condition_len()
    cabinet_acc = 0.0
    cabinet_ce = 0.0
    condition_acc = [0.0] * n_features
    condition_ce = [0.0] * n_features
    visit_acc = 0.0
    cabinet_sums: dict[tuple, npt.NDArray[np.float64]] = {}
    condition_sums: list[dict[tuple, npt.NDArray[np.float64]]] = [
        {} for _ in range(n_features)
    ]
    n_steps = 0

    for _ in range(n_sequences):
        sequence, _status = generator.generate_sequence(max_steps=max_steps)
        conditions, cabinets = sequence_history(sequence)
        for t, cabinet_idx in enumerate(cabinets):
            prefix = conditions[: t + 1]
            probs = generator.cabinet_probs(prefix, cabinets[:t])
            cabinet_acc += float(probs.max())
            cabinet_ce += _entropy_nats(probs)
            key = tuple(conditions[t])
            cabinet_sums[key] = cabinet_sums.get(key, 0.0) + probs
            visit_hit = 1.0
            for feature_idx in range(n_features):
                probs = generator.condition_probs(
                    prefix, cabinets[: t + 1], feature_idx
                )
                condition_acc[feature_idx] += float(probs.max())
                visit_hit *= float(probs.max())
                condition_ce[feature_idx] += _entropy_nats(probs)
                key = (tuple(conditions[t]), cabinet_idx)
                sums = condition_sums[feature_idx]
                sums[key] = sums.get(key, 0.0) + probs
            visit_acc += visit_hit
            n_steps += 1

    if n_steps == 0:
        raise ValueError("sampled trajectories contain no cabinet steps")

    cabinet_last_acc, cabinet_last_ce = _last_visit_ceiling(cabinet_sums, n_steps)
    condition_last = [_last_visit_ceiling(sums, n_steps) for sums in condition_sums]
    return MonteCarloOracleReport(
        n_sequences=n_sequences,
        n_cabinet_steps=n_steps,
        cabinet_oracle_acc=cabinet_acc / n_steps,
        cabinet_oracle_cross_entropy_nats=cabinet_ce / n_steps,
        cabinet_last_visit_acc=cabinet_last_acc,
        cabinet_last_visit_cross_entropy_nats=cabinet_last_ce,
        cabinet_random_acc=1.0 / generator.n_cabinets,
        condition_oracle_acc=[value / n_steps for value in condition_acc],
        condition_oracle_cross_entropy_nats=[value / n_steps for value in condition_ce],
        condition_last_visit_acc=[acc for acc, _ in condition_last],
        condition_last_visit_cross_entropy_nats=[ce for _, ce in condition_last],
        condition_random_acc=[1.0 / schema.state_count(i) for i in range(n_features)],
        visit_oracle_acc=visit_acc / n_steps,
    )


def greedy_rollout(
    generator: TrajectoryGenerator,
    initial_condition: Sequence[int],
    n_steps: int,
) -> tuple[list[list[int]], list[int]]:
    """Argmax cabinets and features starting from ``initial_condition``."""
    if n_steps < 0:
        raise ValueError(f"n_steps must be >= 0, got {n_steps}")
    n_features = generator.schema.patient_condition_len()
    if len(initial_condition) != n_features:
        raise ValueError(
            f"initial_condition width {len(initial_condition)} does not match "
            f"the schema ({n_features} features)"
        )
    conditions = [list(map(int, initial_condition))]
    cabinets: list[int] = []
    for _ in range(n_steps):
        cabinets.append(int(generator.cabinet_probs(conditions, cabinets).argmax()))
        conditions.append(
            [
                int(
                    generator.condition_probs(
                        conditions, cabinets, feature_idx
                    ).argmax()
                )
                for feature_idx in range(n_features)
            ]
        )
    return conditions, cabinets


@dataclass
class RolloutReferenceReport:
    """Greedy generator rollout and the first-visit-only cabinet ceiling."""

    greedy_acc: float
    open_loop_acc: float
    random_acc: float
    n_cabinet_steps: int

    def summary(self) -> str:
        return (
            f"rollout references ({self.n_cabinet_steps} cabinet steps): "
            f"greedy {self.greedy_acc:.4f}, "
            f"first-visit {self.open_loop_acc:.4f}, "
            f"random {self.random_acc:.4f}"
        )


def estimate_rollout_references(
    generator: TrajectoryGenerator,
    trajectories: Sequence[tuple[Sequence[Sequence[int]], Sequence[int]]],
    *,
    n_sequences: int = 2000,
    max_steps: int = 50,
) -> RolloutReferenceReport:
    """Score greedy and first-visit predictors on ``trajectories``.

    Fresh sequences from ``generator`` estimate, for each
    ``(first visit, step t)``, the most common cabinet among paths that
    reached ``t``. A missing cell falls back to the greedy cabinet.
    """
    if n_sequences < 1:
        raise ValueError(f"n_sequences must be >= 1, got {n_sequences}")
    if max_steps < 1:
        raise ValueError(f"max_steps must be >= 1, got {max_steps}")

    freq: dict[tuple[tuple[int, ...], int], Counter[int]] = defaultdict(Counter)
    for _ in range(n_sequences):
        sequence, _status = generator.generate_sequence(max_steps=max_steps)
        conditions, cabinets = sequence_history(sequence)
        first = tuple(conditions[0])
        for step, cabinet_idx in enumerate(cabinets):
            freq[(first, step)][int(cabinet_idx)] += 1

    greedy_cache: dict[tuple[int, ...], list[int]] = {}

    def greedy_cabinets(first: Sequence[int]) -> list[int]:
        key = tuple(int(value) for value in first)
        cached = greedy_cache.get(key)
        if cached is None:
            _conditions, cached = greedy_rollout(generator, key, max_steps)
            greedy_cache[key] = cached
        return cached

    greedy_hits = 0
    open_hits = 0
    n_steps = 0
    for conditions, cabinets in trajectories:
        if not cabinets:
            continue
        first = conditions[0]
        greedy = greedy_cabinets(first)
        for step, actual in enumerate(cabinets):
            greedy_pred = greedy[step] if step < len(greedy) else None
            if greedy_pred == actual:
                greedy_hits += 1
            counts = freq.get((tuple(first), step))
            if counts:
                pred = counts.most_common(1)[0][0]
            else:
                pred = greedy_pred
            if pred == actual:
                open_hits += 1
            n_steps += 1

    if n_steps == 0:
        raise ValueError("trajectories contain no cabinet steps")

    return RolloutReferenceReport(
        greedy_acc=greedy_hits / n_steps,
        open_loop_acc=open_hits / n_steps,
        random_acc=1.0 / generator.n_cabinets,
        n_cabinet_steps=n_steps,
    )
