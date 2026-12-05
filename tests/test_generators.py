from __future__ import annotations

import itertools

import numpy as np
import pytest

from dataset.generator_protocol import TrajectoryGenerator, sequence_history
from dataset.medical_sequence_dataset import MedicalSequenceDataset
from dataset.greedy_trajectory_generator import GreedyTrajectoryGenerator
from dataset.interaction_generator import InteractionGenerator
from dataset.latent_state_generator import LatentStateGenerator
from dataset.markov_trajectory_generator import MarkovTrajectoryGenerator
from dataset.condition_cabinet_relation import PatientTerminalStatus
from dataset.relation_diagnostics import (
    compute_first_order_oracle_metrics,
    compute_oracle_metrics,
    estimate_oracle_metrics,
    estimate_rollout_references,
    greedy_rollout,
    mode_flip_mass,
)
from dataset.sequence_generator import SequenceGenerator
from medical_transformer.artifacts import (
    DatasetGenerationConfig,
    make_trajectory_generator,
)
from structures.cabinets import Cabinet
from structures.medical_sequence import MedicalSequence
from structures.patient_statuses import (
    ConditionSpec,
    PatientConditionSchema,
    make_patient_condition,
)


def _markov(seed: int = 0) -> MarkovTrajectoryGenerator:
    return MarkovTrajectoryGenerator(SequenceGenerator(rng_seed=seed))


GENERATORS = {
    "markov": _markov,
    "interaction": lambda seed=0: InteractionGenerator(rng_seed=seed),
    "latent": lambda seed=0: LatentStateGenerator(rng_seed=seed),
}


@pytest.mark.parametrize("kind", sorted(GENERATORS))
def test_protocol_and_normalised_probabilities(kind: str) -> None:
    generator = GENERATORS[kind]()
    assert isinstance(generator, TrajectoryGenerator)
    for _ in range(20):
        sequence, _ = generator.generate_sequence(max_steps=6)
        conditions, cabinets = sequence_history(sequence)
        for t in range(len(cabinets)):
            probs = generator.cabinet_probs(conditions[: t + 1], cabinets[:t])
            assert probs.shape == (generator.n_cabinets,)
            assert np.isclose(probs.sum(), 1.0) and (probs > 0).all()
            for i in range(generator.schema.patient_condition_len()):
                probs = generator.condition_probs(
                    conditions[: t + 1], cabinets[: t + 1], i
                )
                assert probs.shape == (generator.schema.state_count(i),)
                assert np.isclose(probs.sum(), 1.0) and (probs > 0).all()


@pytest.mark.parametrize("kind", sorted(GENERATORS))
def test_same_seed_same_sequences(kind: str) -> None:
    left, right = GENERATORS[kind](7), GENERATORS[kind](7)
    for _ in range(10):
        a, status_a = left.generate_sequence(max_steps=20)
        b, status_b = right.generate_sequence(max_steps=20)
        assert sequence_history(a) == sequence_history(b)
        assert status_a == status_b


def test_markov_adapter_matches_sequence_generator() -> None:
    adapter = _markov(3)
    plain = SequenceGenerator(rng_seed=3)
    for _ in range(10):
        a, status_a = adapter.generate_sequence(max_steps=20)
        b, status_b = plain.generate_sequence(max_steps=20)
        assert sequence_history(a) == sequence_history(b)
        assert status_a == status_b

    relation = adapter.relation
    for state in [(0, 1, 3), (2, 0, 1)]:
        condition = make_patient_condition(adapter.schema, list(state), time=0)
        np.testing.assert_allclose(
            adapter.cabinet_probs([list(state), list(state)], [4]),
            relation.cabinet_distribution(condition),
        )
        for i in range(3):
            np.testing.assert_allclose(
                adapter.condition_probs([list(state)], [2], i),
                relation.condition_transition_probs(2, i, state[i]),
            )


def test_first_order_oracle_matches_relation_oracle() -> None:
    adapter = _markov(42)
    exact = compute_oracle_metrics(adapter.relation, adapter.schema)
    generic = compute_first_order_oracle_metrics(adapter)
    assert generic.cabinet_oracle_acc == pytest.approx(exact.cabinet_oracle_acc)
    assert generic.condition_oracle_acc == pytest.approx(exact.condition_oracle_acc)
    assert generic.combined_oracle_cross_entropy_nats == pytest.approx(
        exact.combined_oracle_cross_entropy_nats
    )


def test_mode_flips_markov_vs_interaction() -> None:
    markov = mode_flip_mass(_markov())
    n_features = markov.shape[0]
    assert np.allclose(markov[:, :n_features], 0.0)
    assert (markov[:, n_features] > 0).all()

    interaction = mode_flip_mass(InteractionGenerator(rng_seed=0))
    for i in range(n_features):
        assert interaction[i, i] > 0.05, "persistence must flip the mode"
        assert interaction[i, (i + 1) % n_features] > 0.05, "gating must flip the mode"


def test_monte_carlo_oracle_on_markov() -> None:
    adapter = _markov(42)
    exact = compute_oracle_metrics(adapter.relation, adapter.schema)
    estimate = estimate_oracle_metrics(_markov(1), n_sequences=500)
    assert estimate.cabinet_oracle_acc == pytest.approx(
        exact.cabinet_oracle_acc, abs=0.02
    )
    for got, want in zip(estimate.condition_oracle_acc, exact.condition_oracle_acc):
        assert got == pytest.approx(want, abs=0.02)
    assert estimate.cabinet_history_gain == pytest.approx(0.0, abs=1e-9)
    assert estimate.condition_history_gain == pytest.approx([0.0] * 3, abs=1e-9)
    assert 0.0 < estimate.visit_oracle_acc <= min(estimate.condition_oracle_acc) + 1e-9


def _brute_force_latent(
    generator: LatentStateGenerator,
    conditions: list[list[int]],
    cabinets: list[int],
) -> np.ndarray:
    """Unnormalised P(z_T, history) by summing over every hidden path."""
    K = generator.n_latent
    belief = np.zeros(K)
    for path in itertools.product(range(K), repeat=len(conditions)):
        prob = generator._initial[path[0]]
        for t, z in enumerate(path):
            prob *= generator._emission_likelihood(conditions[t])[z]
            if t < len(cabinets):
                c = cabinets[t]
                prob *= generator._terminal[z, 0]
                prob *= generator.cabinet_given_state(conditions[t])[z, c]
                prob *= generator._latent_transition[c, z, path[t + 1]]
        belief[path[-1]] += prob
    return belief


def test_latent_forward_filter_matches_brute_force() -> None:
    generator = LatentStateGenerator(rng_seed=0)
    rng = np.random.default_rng(0)
    specs = [spec.n_states for spec in generator.schema.specs]
    for length in (1, 2, 4):
        conditions = [[int(rng.integers(n)) for n in specs] for _ in range(length)]
        cabinets = [int(rng.integers(generator.n_cabinets)) for _ in range(length - 1)]
        joint = _brute_force_latent(generator, conditions, cabinets)

        np.testing.assert_allclose(
            generator._filter(conditions, cabinets), joint / joint.sum()
        )

        alive = joint * generator._terminal[:, 0]
        cabinet = alive @ generator.cabinet_given_state(conditions[-1])
        np.testing.assert_allclose(
            generator.cabinet_probs(conditions, cabinets), cabinet / cabinet.sum()
        )

        c = 2
        after = alive * generator.cabinet_given_state(conditions[-1])[:, c]
        next_z = (after / after.sum()) @ generator._latent_transition[c]
        for i in range(len(specs)):
            np.testing.assert_allclose(
                generator.condition_probs(conditions, [*cabinets, c], i),
                next_z @ generator._emission[i],
            )


def test_latent_history_beats_last_visit() -> None:
    estimate = estimate_oracle_metrics(
        LatentStateGenerator(rng_seed=1), n_sequences=400
    )
    assert estimate.cabinet_history_gain > 0.02
    assert all(gain > 0.01 for gain in estimate.condition_history_gain)


def test_config_dispatch_and_markov_cache_key() -> None:
    markov = DatasetGenerationConfig()
    assert "generator_kind" not in markov.to_dict()
    assert isinstance(make_trajectory_generator(markov), MarkovTrajectoryGenerator)

    interaction = DatasetGenerationConfig(
        generator_kind="interaction", generator_params={"gating": False}
    )
    assert interaction.to_dict()["generator_kind"] == "interaction"
    assert isinstance(make_trajectory_generator(interaction), InteractionGenerator)

    latent = DatasetGenerationConfig(
        generator_kind="latent", generator_params={"n_latent": 3}
    )
    generator = make_trajectory_generator(latent)
    assert isinstance(generator, LatentStateGenerator) and generator.n_latent == 3

    with pytest.raises(ValueError, match="generator_params"):
        make_trajectory_generator(DatasetGenerationConfig(generator_params={"x": 1}))
    with pytest.raises(ValueError, match="unknown generator_kind"):
        config = DatasetGenerationConfig()
        config.generator_kind = "other"
        make_trajectory_generator(config)


@pytest.mark.parametrize("kind", sorted(GENERATORS))
def test_different_seeds_change_the_sample(kind: str) -> None:
    left, right = GENERATORS[kind](1), GENERATORS[kind](2)
    assert [
        sequence_history(left.generate_sequence(max_steps=12)[0]) for _ in range(4)
    ] != [sequence_history(right.generate_sequence(max_steps=12)[0]) for _ in range(4)]


@pytest.mark.parametrize("kind", sorted(GENERATORS))
def test_one_step_sequences_stay_aligned(kind: str) -> None:
    generator = GENERATORS[kind]()
    for _ in range(10):
        sequence, status = generator.generate_sequence(max_steps=1)
        conditions, cabinets = sequence_history(sequence)
        assert len(conditions) == len(cabinets) + 1
        assert len(cabinets) <= 1
        if cabinets:
            assert status is not None
            probs = generator.cabinet_probs(conditions[:1], [])
            assert np.isclose(probs.sum(), 1.0)


def test_history_length_is_checked() -> None:
    generators = (
        _markov(),
        InteractionGenerator(rng_seed=0),
        LatentStateGenerator(rng_seed=0),
    )
    for generator in generators:
        with pytest.raises(ValueError, match="len\\(conditions\\)"):
            generator.cabinet_probs([[0, 0, 0]], [1])
        with pytest.raises(ValueError, match="len\\(conditions\\)"):
            generator.condition_probs([[0, 0, 0]], [], 0)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"condition_floor": 1.0},
        {"condition_floor": -0.1},
    ],
)
def test_interaction_rejects_a_bad_floor(kwargs: dict) -> None:
    with pytest.raises(ValueError, match="condition_floor"):
        InteractionGenerator(**kwargs)


def test_interaction_wide_schema_does_not_store_the_joint() -> None:
    generator = InteractionGenerator(rng_seed=0, condition_specs=[2] * 30)
    state = tuple(0 for _ in range(30))
    probs = generator.feature_transition_probs(0, 0, state)
    assert probs.shape == (2,)
    assert probs.sum() == pytest.approx(1.0)
    gated = generator.feature_transition_probs(0, 0, (0, 1) + state[2:])
    assert int(probs.argmax()) != int(gated.argmax())
    assert not hasattr(generator, "_transition")


def test_single_cabinet_and_single_feature_still_normalise() -> None:
    interaction = InteractionGenerator(
        rng_seed=0, n_cabinets=1, condition_specs=[2], condition_floor=0.0, gating=True
    )
    sequence, _ = interaction.generate_sequence(max_steps=4)
    conditions, cabinets = sequence_history(sequence)
    assert interaction.n_cabinets == 1
    if cabinets:
        probs = interaction.condition_probs(conditions[:1], cabinets[:1], 0)
        assert probs.shape == (2,) and np.isclose(probs.sum(), 1.0)

    markov = SequenceGenerator(
        rng_seed=0, n_cabinets=1, condition_specs=[2], cabinet_floor=0.0
    )
    sequence, _ = markov.generate_sequence(max_steps=3)
    assert all(cabinet.cabinet_index == 0 for cabinet in sequence.cabinet_sequence)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"n_cabinets": 1}, "n_cabinets"),
        ({"n_latent": 1}, "n_latent"),
        ({"condition_specs": [2, 1]}, "at least 2 states"),
        ({"emission_floor": 1.0}, "emission_floor"),
        ({"cabinet_floor": -0.1}, "cabinet_floor"),
        ({"stay_prob": 0.9, "drift_prob": 0.2}, "stay_prob"),
        ({"stay_prob": -0.1}, "stay_prob"),
        ({"terminal_rate": 0.0}, "terminal_rate"),
        ({"terminal_rate": 1.0}, "terminal_rate"),
    ],
)
def test_latent_rejects_bad_parameters(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        LatentStateGenerator(**kwargs)


class _ConstantGenerator:
    """Every next token is code 0, so greedy and first-visit predictors are exact."""

    def __init__(self) -> None:
        self._schema = PatientConditionSchema(
            specs=[ConditionSpec(n_states=2), ConditionSpec(n_states=2)]
        )
        self._n_cabinets = 2

    @property
    def schema(self) -> PatientConditionSchema:
        return self._schema

    @property
    def n_cabinets(self) -> int:
        return self._n_cabinets

    def cabinet_probs(self, conditions, cabinets):
        if len(conditions) != len(cabinets) + 1:
            raise ValueError("len(conditions) must equal len(cabinets) + 1")
        probs = np.zeros(self._n_cabinets)
        probs[0] = 1.0
        return probs

    def condition_probs(self, conditions, cabinets, feature_idx):
        if len(conditions) != len(cabinets) or not cabinets:
            raise ValueError("len(conditions) must equal len(cabinets) > 0")
        probs = np.zeros(self._schema.state_count(feature_idx))
        probs[0] = 1.0
        return probs

    def generate_sequence(self, max_steps: int = 50):
        sequence = MedicalSequence()
        current = make_patient_condition(self._schema, [0, 0], time=0)
        sequence.append_condition(current)
        for step in range(max_steps):
            sequence.append_cabinet(Cabinet(time=step, cabinet_index=0))
            current = make_patient_condition(self._schema, [0, 0], time=step + 1)
            sequence.append_condition(current)
        return sequence, PatientTerminalStatus.IN_PROGRESS


def test_constant_generator_rollout_references_are_exact() -> None:
    generator = _ConstantGenerator()
    trajectories = [
        sequence_history(generator.generate_sequence(max_steps=4)[0]) for _ in range(3)
    ]
    report = estimate_rollout_references(
        generator, trajectories, n_sequences=8, max_steps=4
    )
    assert report.greedy_acc == 1.0
    assert report.open_loop_acc == 1.0
    assert report.random_acc == 0.5
    assert report.n_cabinet_steps == 12
    assert "first-visit" in report.summary()


def test_greedy_first_cabinet_is_the_mode() -> None:
    generator = InteractionGenerator(rng_seed=0)
    initial = [0, 1, 2]
    conditions, cabinets = greedy_rollout(generator, initial, n_steps=1)
    assert cabinets[0] == int(generator.cabinet_probs([initial], []).argmax())
    empty_conditions, empty_cabinets = greedy_rollout(generator, initial, n_steps=0)
    assert empty_conditions == [initial]
    assert empty_cabinets == []


def test_greedy_rollout_rejects_bad_inputs() -> None:
    generator = _markov()
    with pytest.raises(ValueError, match="initial_condition"):
        greedy_rollout(generator, [0, 0], n_steps=1)
    with pytest.raises(ValueError, match="n_steps"):
        greedy_rollout(generator, [0, 0, 0], n_steps=-1)


@pytest.mark.parametrize("kind", ("markov", "latent"))
def test_open_loop_ceiling_is_not_below_greedy(kind: str) -> None:
    factory = GENERATORS[kind]
    n_sequences = 300
    max_steps = 10
    eval_generator = factory(0)
    trajectories = [
        sequence_history(eval_generator.generate_sequence(max_steps=max_steps)[0])
        for _ in range(n_sequences)
    ]
    trajectories = [item for item in trajectories if item[1]]
    report = estimate_rollout_references(
        factory(0), trajectories, n_sequences=n_sequences, max_steps=max_steps
    )
    assert report.open_loop_acc >= report.greedy_acc - 0.01
    assert 0.0 <= report.greedy_acc <= 1.0
    assert report.n_cabinet_steps > 0


def test_greedy_generator_is_deterministic_and_one_hot() -> None:
    left = GreedyTrajectoryGenerator(InteractionGenerator(rng_seed=4))
    right = GreedyTrajectoryGenerator(InteractionGenerator(rng_seed=4))
    for _ in range(3):
        a, status_a = left.generate_sequence(max_steps=5)
        b, status_b = right.generate_sequence(max_steps=5)
        assert status_a is PatientTerminalStatus.IN_PROGRESS
        assert status_b is PatientTerminalStatus.IN_PROGRESS
        assert sequence_history(a) == sequence_history(b)
        conditions, cabinets = sequence_history(a)
        assert len(cabinets) == 5
        for step, cabinet in enumerate(cabinets):
            cabinet_probs = left.cabinet_probs(conditions[: step + 1], cabinets[:step])
            assert cabinet == int(cabinet_probs.argmax())
            assert cabinet_probs.sum() == pytest.approx(1.0)
            assert cabinet_probs.max() == pytest.approx(1.0)
            for feature_idx, value in enumerate(conditions[step + 1]):
                feature_probs = left.condition_probs(
                    conditions[: step + 1], cabinets[: step + 1], feature_idx
                )
                assert value == int(feature_probs.argmax())
                assert feature_probs.max() == pytest.approx(1.0)


def test_dataset_keeps_unused_cabinets_from_the_generator() -> None:
    generator = GreedyTrajectoryGenerator(
        MarkovTrajectoryGenerator(SequenceGenerator(rng_seed=0, n_cabinets=6))
    )
    dataset = MedicalSequenceDataset.from_generator(
        generator, n_sequences=8, max_steps=4
    )
    assert dataset.num_cabinets == 6


def test_greedy_dispatch_wraps_the_requested_base() -> None:
    generator = make_trajectory_generator(
        DatasetGenerationConfig(
            generator_kind="greedy",
            generator_params={"base_kind": "latent"},
        )
    )
    assert isinstance(generator, GreedyTrajectoryGenerator)
    assert isinstance(generator.inner, LatentStateGenerator)
    with pytest.raises(ValueError, match="base_kind"):
        make_trajectory_generator(
            DatasetGenerationConfig(
                generator_kind="greedy",
                generator_params={"base_kind": "other"},
            )
        )


def test_greedy_rejects_negative_length() -> None:
    generator = GreedyTrajectoryGenerator(InteractionGenerator(rng_seed=0))
    with pytest.raises(ValueError, match="max_steps"):
        generator.generate_sequence(max_steps=-1)


def test_interaction_rejects_a_state_of_the_wrong_width() -> None:
    generator = InteractionGenerator(rng_seed=0, condition_specs=[2, 2])
    with pytest.raises(ValueError, match="state width"):
        generator.feature_transition_probs(0, 0, (0,))


def test_interaction_without_gating_still_normalises() -> None:
    generator = InteractionGenerator(
        rng_seed=0, condition_specs=[3, 2], gating=False, condition_floor=0.0
    )
    probs = generator.feature_transition_probs(1, 0, (0, 1))
    assert probs.shape == (3,)
    assert probs.sum() == pytest.approx(1.0)


def test_greedy_visit_ceiling_is_one() -> None:
    generator = GreedyTrajectoryGenerator(
        MarkovTrajectoryGenerator(SequenceGenerator(rng_seed=0))
    )
    report = estimate_oracle_metrics(generator, n_sequences=6, max_steps=4)
    assert report.visit_oracle_acc == pytest.approx(1.0)
    assert report.cabinet_oracle_acc == pytest.approx(1.0)


def test_greedy_rejects_extra_parameters() -> None:
    with pytest.raises(ValueError, match="base_kind"):
        make_trajectory_generator(
            DatasetGenerationConfig(
                generator_kind="greedy",
                generator_params={"base_kind": "markov", "stay_prob": 0.5},
            )
        )


def test_rollout_references_need_cabinet_steps() -> None:
    generator = _markov()
    with pytest.raises(ValueError, match="n_sequences"):
        estimate_rollout_references(generator, [], n_sequences=0, max_steps=4)
    with pytest.raises(ValueError, match="max_steps"):
        estimate_rollout_references(generator, [], n_sequences=1, max_steps=0)
    with pytest.raises(ValueError, match="cabinet"):
        estimate_rollout_references(
            generator, [([[0, 0, 0]], [])], n_sequences=1, max_steps=2
        )
