"""Shapley check of model predictions against the generative relation.

The sampler builds trajectories from two facts:

- the next cabinet depends on the current condition features;
- the next value of feature ``j`` depends on the cabinet and the previous
  value of feature ``j``.

``explain_cabinet`` and ``explain_next_condition`` score the same coalitions
twice. An absent player is replaced by a baseline value, the same idea as the
``<MASK>`` coalitions in the numeral transformer example. By default the
baseline is the next code, ``(value + 1) mod vocabulary``, so a feature whose
observed value is ``0`` still changes the coalition. Pass ``reference_state``
or ``reference_cabinet`` to use one fixed code instead. The model value is
``log p(observed token | coalition)``. The generator value is the
log-probability of that token under ``Relation``, or under a
``TrajectoryGenerator`` given the whole visible history when one is passed
instead.

``alignment`` is the cosine of the order-1 Shapley values. For a next-condition
feature under ``Relation``, generator values of the other features are zero; ``irrelevant_share``
is the fraction of the model's absolute Shapley mass that sits on those
features.

History before the explained step stays visible, like the already generated
prefix in the numeral explainer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import shapiq
import torch
import torch.nn as nn
from matplotlib.figure import Figure
from shapiq.interaction_values import InteractionValues

from dataset.condition_cabinet_relation import Relation
from dataset.generator_protocol import TrajectoryGenerator
from structures.cabinets import Cabinet
from structures.patient_statuses import make_patient_condition
from structures.token_layout import TokenIdLayout

_LOG_FLOOR = 1e-12
_EXACT_PLAYER_LIMIT = 12
_VALUE_INDICES = frozenset({"SV", "BV"})
_IRRELEVANT_ATOL = 1e-8

Game = Callable[[np.ndarray], np.ndarray]


@dataclass
class DependencyExplanation:
    """Shapley values of one prediction and of the generator that built it."""

    kind: str
    step: int
    feature_idx: int | None
    words: list[str]
    model_values: InteractionValues
    oracle_values: InteractionValues

    @property
    def model_order1(self) -> np.ndarray:
        return _order1(self.model_values)

    @property
    def oracle_order1(self) -> np.ndarray:
        return _order1(self.oracle_values)

    def alignment(self) -> float:
        """Cosine between model and generator order-1 Shapley values."""
        return _cosine(self.model_order1, self.oracle_order1)

    def irrelevant_share(self) -> float:
        """Share of model |Shapley| on players the generator does not use."""
        model = np.abs(self.model_order1)
        denom = float(model.sum())
        if denom == 0.0:
            return 0.0
        irrelevant = np.abs(self.oracle_order1) <= _IRRELEVANT_ATOL
        return float(model[irrelevant].sum() / denom)

    def summary(self) -> str:
        header = f"{self.kind} step={self.step}"
        if self.feature_idx is not None:
            header += f" feature={self.feature_idx}"
        lines = [
            header,
            (
                f"alignment={self.alignment():.3f} "
                f"irrelevant_share={self.irrelevant_share():.3f}"
            ),
        ]
        for word, model_value, generator_value in zip(
            self.words, self.model_order1, self.oracle_order1, strict=True
        ):
            lines.append(
                f"  {word}: model={model_value:+.3f} generator={generator_value:+.3f}"
            )
        return "\n".join(lines)


def explain_cabinet(
    model: nn.Module,
    relation: Relation | TrajectoryGenerator,
    conditions: torch.Tensor,
    cabinets: torch.Tensor,
    step: int,
    *,
    token_layout: TokenIdLayout | None = None,
    index: str = "SV",
    max_order: int | None = None,
    budget: int | None = None,
    random_state: int | None = 0,
    reference_state: int | None = None,
) -> DependencyExplanation:
    """Explain the cabinet predicted from ``conditions[step]``.

    Players are the condition features at ``step``. The score is the log
    probability of the observed cabinet.
    """
    return _explain(
        kind="cabinet",
        model=model,
        relation=relation,
        conditions=conditions,
        cabinets=cabinets,
        step=step,
        feature_idx=None,
        token_layout=token_layout,
        index=index,
        max_order=max_order,
        budget=budget,
        random_state=random_state,
        reference_state=reference_state,
        reference_cabinet=None,
        include_cabinet_player=False,
    )


def explain_next_condition(
    model: nn.Module,
    relation: Relation | TrajectoryGenerator,
    conditions: torch.Tensor,
    cabinets: torch.Tensor,
    step: int,
    feature_idx: int,
    *,
    token_layout: TokenIdLayout | None = None,
    index: str = "SV",
    max_order: int | None = None,
    budget: int | None = None,
    random_state: int | None = 0,
    reference_state: int | None = None,
    reference_cabinet: int | None = None,
) -> DependencyExplanation:
    """Explain feature ``feature_idx`` of the condition that follows ``cabinets[step]``.

    Players are the previous condition features plus that cabinet. A
    ``Relation`` uses only feature ``feature_idx`` and the cabinet. Categorical
    models are scored on the condition head. Codebook and regression models
    are scored on the readout of the vector they actually assemble.
    """
    return _explain(
        kind="condition",
        model=model,
        relation=relation,
        conditions=conditions,
        cabinets=cabinets,
        step=step,
        feature_idx=feature_idx,
        token_layout=token_layout,
        index=index,
        max_order=max_order,
        budget=budget,
        random_state=random_state,
        reference_state=reference_state,
        reference_cabinet=reference_cabinet,
        include_cabinet_player=True,
    )


def plot_explanation(
    explanation: DependencyExplanation,
    *,
    show: bool = False,
) -> tuple[Figure, Figure]:
    """Sentence plots of the model and generator order-1 attributions.

    ``index="k-SII"`` also fills interaction terms. Those can be drawn with
    ``shapiq.plot.network_plot``.
    """
    import matplotlib.pyplot as plt

    model_fig, model_ax = shapiq.plot.sentence_plot(
        interaction_values=explanation.model_values,
        words=explanation.words,
        show=False,
    )
    oracle_fig, oracle_ax = shapiq.plot.sentence_plot(
        interaction_values=explanation.oracle_values,
        words=explanation.words,
        show=False,
    )
    if model_fig is None or oracle_fig is None or model_ax is None or oracle_ax is None:
        raise RuntimeError("sentence_plot did not return a figure")
    model_ax.set_title("model log-probability")
    oracle_ax.set_title("generator log-probability")
    if show:
        plt.show()
    return model_fig, oracle_fig


def _explain(
    *,
    kind: str,
    model: nn.Module,
    relation: Relation | TrajectoryGenerator,
    conditions: torch.Tensor,
    cabinets: torch.Tensor,
    step: int,
    feature_idx: int | None,
    token_layout: TokenIdLayout | None,
    index: str,
    max_order: int | None,
    budget: int | None,
    random_state: int | None,
    reference_state: int | None,
    include_cabinet_player: bool,
    reference_cabinet: int | None,
) -> DependencyExplanation:
    layout = _resolve_layout(model, token_layout)
    conditions, cabinets = _as_sequence(conditions, cabinets)
    schema = relation.schema
    n_features = conditions.size(-1)
    if n_features != schema.patient_condition_len():
        raise ValueError(
            f"condition width {n_features} does not match the relation "
            f"({schema.patient_condition_len()} features)"
        )
    if conditions.size(0) != cabinets.size(0) + 1:
        raise ValueError(
            f"Expected Tc == Tk + 1, got Tc={conditions.size(0)}, Tk={cabinets.size(0)}"
        )
    if not 0 <= step < cabinets.size(0):
        raise ValueError(f"step must be in [0, {cabinets.size(0) - 1}], got {step}")
    raw_states = [
        layout.decode_condition_feature(i, int(conditions[step, i]))
        for i in range(n_features)
    ]
    if any(state == schema.PAD for state in raw_states):
        raise ValueError(f"condition at step {step} contains PAD")

    cabinet_local = layout.cabinet_local_id(int(cabinets[step]))
    if cabinet_local <= 0 or cabinet_local >= layout.cabinet_vocab_size:
        raise ValueError(
            f"cabinet at step {step} is PAD or outside the cabinet vocabulary"
        )
    cabinet_index = cabinet_local - 1

    words = [f"f{i}={state}" for i, state in enumerate(raw_states)]
    if include_cabinet_player:
        if feature_idx is None:
            raise ValueError("feature_idx is required")
        if not 0 <= feature_idx < n_features:
            raise ValueError(
                f"feature_idx must be in [0, {n_features - 1}], got {feature_idx}"
            )
        target_local = layout.condition_local_id(
            feature_idx, int(conditions[step + 1, feature_idx])
        )
        n_states = schema.state_count(feature_idx)
        if not 0 <= target_local < n_states:
            raise ValueError(
                f"condition feature {feature_idx} at step {step + 1} is PAD "
                "or outside the feature vocabulary"
            )
        words.append(f"a={cabinet_index}")
    else:
        target_local = cabinet_local

    feature_baselines = [
        _baseline_code(state, schema.state_count(i), reference_state)
        for i, state in enumerate(raw_states)
    ]
    cabinet_baseline = _baseline_code(
        cabinet_index, relation.n_cabinets, reference_cabinet
    )
    reference_feature_ids = [
        layout.encode_condition_feature(i, feature_baselines[i])
        for i in range(n_features)
    ]
    reference_cabinet_id = layout.encode_cabinet(
        Cabinet(time=0, cabinet_index=cabinet_baseline)
    )
    n_players = n_features + int(include_cabinet_player)
    resolved_order = _resolve_order(index, max_order, n_players)
    if not isinstance(relation, Relation):
        history_conditions = [
            [
                layout.decode_condition_feature(i, int(conditions[t, i]))
                for i in range(n_features)
            ]
            for t in range(step)
        ]
        history_cabinets = [
            layout.cabinet_local_id(int(cabinets[t])) - 1 for t in range(step)
        ]

    def oracle_game(coalitions: np.ndarray) -> np.ndarray:
        mask = _as_bool(coalitions, n_players)
        scores = np.empty(mask.shape[0], dtype=np.float64)
        for row in range(mask.shape[0]):
            if isinstance(relation, Relation):
                scores[row] = _oracle_score(
                    relation=relation,
                    raw_states=raw_states,
                    mask=mask[row],
                    cabinet_index=cabinet_index,
                    feature_idx=feature_idx,
                    target_local=target_local,
                    feature_baselines=feature_baselines,
                    cabinet_baseline=cabinet_baseline,
                    include_cabinet_player=include_cabinet_player,
                )
            else:
                scores[row] = _generator_oracle_score(
                    generator=relation,
                    history_conditions=history_conditions,
                    history_cabinets=history_cabinets,
                    raw_states=raw_states,
                    mask=mask[row],
                    cabinet_index=cabinet_index,
                    feature_idx=feature_idx,
                    target_local=target_local,
                    feature_baselines=feature_baselines,
                    cabinet_baseline=cabinet_baseline,
                    include_cabinet_player=include_cabinet_player,
                )
        return scores

    def model_game(coalitions: np.ndarray) -> np.ndarray:
        mask = _as_bool(coalitions, n_players)
        return _model_log_prob(
            model=model,
            conditions=conditions,
            cabinets=cabinets,
            step=step,
            mask=mask,
            target_local=target_local,
            feature_idx=feature_idx,
            reference_feature_ids=reference_feature_ids,
            reference_cabinet_id=reference_cabinet_id,
            include_cabinet_player=include_cabinet_player,
        )

    oracle_values = _interactions(
        oracle_game,
        n_players,
        index=index,
        max_order=resolved_order,
        budget=budget,
        random_state=random_state,
    )
    training = model.training
    model.eval()
    try:
        model_values = _interactions(
            model_game,
            n_players,
            index=index,
            max_order=resolved_order,
            budget=budget,
            random_state=random_state,
        )
    finally:
        model.train(training)

    return DependencyExplanation(
        kind=kind,
        step=step,
        feature_idx=feature_idx,
        words=words,
        model_values=model_values,
        oracle_values=oracle_values,
    )


def _oracle_score(
    *,
    relation: Relation,
    raw_states: list[int],
    mask: np.ndarray,
    cabinet_index: int,
    feature_idx: int | None,
    target_local: int,
    feature_baselines: list[int],
    cabinet_baseline: int,
    include_cabinet_player: bool,
) -> float:
    if include_cabinet_player:
        assert feature_idx is not None
        if mask[feature_idx]:
            old_state = raw_states[feature_idx]
        else:
            old_state = feature_baselines[feature_idx]
        used_cabinet = cabinet_index if mask[-1] else cabinet_baseline
        probs = relation.condition_transition_probs(
            used_cabinet, feature_idx, old_state
        )
        return _log_prob(float(probs[target_local]))

    values = [
        raw_states[i] if mask[i] else feature_baselines[i]
        for i in range(len(raw_states))
    ]
    condition = make_patient_condition(relation.schema, values, time=0)
    probs = relation.cabinet_distribution(condition)
    return _log_prob(float(probs[cabinet_index]))


def _generator_oracle_score(
    *,
    generator: TrajectoryGenerator,
    history_conditions: list[list[int]],
    history_cabinets: list[int],
    raw_states: list[int],
    mask: np.ndarray,
    cabinet_index: int,
    feature_idx: int | None,
    target_local: int,
    feature_baselines: list[int],
    cabinet_baseline: int,
    include_cabinet_player: bool,
) -> float:
    values = [
        raw_states[i] if mask[i] else feature_baselines[i]
        for i in range(len(raw_states))
    ]
    visible = [*history_conditions, values]
    if include_cabinet_player:
        assert feature_idx is not None
        used_cabinet = cabinet_index if mask[-1] else cabinet_baseline
        probs = generator.condition_probs(
            visible, [*history_cabinets, used_cabinet], feature_idx
        )
        return _log_prob(float(probs[target_local]))
    probs = generator.cabinet_probs(visible, history_cabinets)
    return _log_prob(float(probs[cabinet_index]))


def _model_log_prob(
    *,
    model: nn.Module,
    conditions: torch.Tensor,
    cabinets: torch.Tensor,
    step: int,
    mask: np.ndarray,
    target_local: int,
    feature_idx: int | None,
    reference_feature_ids: list[int],
    reference_cabinet_id: int,
    include_cabinet_player: bool,
) -> np.ndarray:
    device = next(model.parameters()).device
    n = mask.shape[0]
    cond = conditions.unsqueeze(0).repeat(n, 1, 1).to(device)
    cabs = cabinets.unsqueeze(0).repeat(n, 1).to(device)
    present = torch.as_tensor(mask, device=device)
    for feature_i, reference_id in enumerate(reference_feature_ids):
        absent = ~present[:, feature_i]
        cond[absent, step, feature_i] = reference_id
    if include_cabinet_player:
        absent = ~present[:, -1]
        cabs[absent, step] = reference_cabinet_id

    with torch.inference_mode():
        outputs = model(cond, cabs)
        if include_cabinet_player:
            assert feature_idx is not None
            logits = next_condition_logits(model, outputs, feature_idx)
        else:
            logits = outputs["cabinet_logits"]
        log_probs = torch.log_softmax(logits, dim=-1)
        scores = log_probs[:, step, target_local]
    return scores.detach().cpu().numpy().astype(np.float64)


def next_condition_logits(
    model: nn.Module, outputs: dict[str, object], feature_idx: int
) -> torch.Tensor:
    """Logits of the condition feature the model actually predicts."""
    if not bool(getattr(model, "uses_injected_condition_vectors", False)):
        categorical = outputs["condition_logits"]
        if not isinstance(categorical, list):
            raise TypeError("condition_logits must be a list of feature tensors")
        return categorical[feature_idx]

    hidden = outputs["next_condition_hidden"]
    if not isinstance(hidden, torch.Tensor):
        raise TypeError("next_condition_hidden must be a tensor")
    regression_head = getattr(model, "regression_head", None)
    if regression_head is not None:
        vectors = regression_head(hidden)
    else:
        quantizer = getattr(model, "quantizer", None)
        index_heads = getattr(model, "index_heads", None)
        if quantizer is None or index_heads is None:
            raise RuntimeError(
                "codebook explanation requires quantizer and index heads"
            )
        index_logits = index_heads(hidden, codebooks=quantizer.codebooks)
        indices = torch.stack(
            [logits.argmax(dim=-1) for logits in index_logits], dim=-1
        )
        vectors = quantizer.decode(indices)
    readout = getattr(model, "vector_readout", None)
    if readout is None:
        raise RuntimeError("vector readout is required to score an assembled condition")
    return readout(vectors)[feature_idx]


def _interactions(
    game: Game,
    n_players: int,
    *,
    index: str,
    max_order: int,
    budget: int | None,
    random_state: int | None,
) -> InteractionValues:
    exact_cost = 1 << n_players
    if n_players > _EXACT_PLAYER_LIMIT and (budget is None or budget >= exact_cost):
        raise ValueError(
            f"{n_players} players need an approximate budget below {exact_cost}"
        )
    if budget is None or budget >= exact_cost:
        return shapiq.ExactComputer(game, n_players=n_players)(
            index=index, order=max_order
        )
    explainer = shapiq.AgnosticExplainer(
        game,
        n_players=n_players,
        index=index,
        max_order=max_order,
        approximator="auto",
        random_state=random_state,
    )
    return explainer.explain(budget=budget)


def _resolve_order(index: str, max_order: int | None, n_players: int) -> int:
    if index in _VALUE_INDICES:
        if max_order not in (None, 1):
            raise ValueError(f"{index} only supports max_order=1")
        return 1
    if max_order is None:
        return n_players
    if not 1 <= max_order <= n_players:
        raise ValueError(f"max_order must be in [1, {n_players}], got {max_order}")
    return max_order


def _resolve_layout(
    model: nn.Module, token_layout: TokenIdLayout | None
) -> TokenIdLayout:
    if token_layout is not None:
        return token_layout
    encoders = getattr(model, "token_encoders", None)
    layout = getattr(encoders, "token_layout", None)
    if not isinstance(layout, TokenIdLayout):
        raise ValueError(
            "pass token_layout when the model does not carry "
            "token_encoders.token_layout"
        )
    return layout


def _as_sequence(
    conditions: torch.Tensor, cabinets: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    if conditions.dim() == 3:
        if conditions.size(0) != 1:
            raise ValueError("explain one sequence; index the batch first")
        conditions = conditions[0]
    if cabinets.dim() == 2:
        if cabinets.size(0) != 1:
            raise ValueError("explain one sequence; index the batch first")
        cabinets = cabinets[0]
    if conditions.dim() != 2 or cabinets.dim() != 1:
        raise ValueError("conditions must have shape [Tc, F] and cabinets shape [Tk]")
    return conditions.detach(), cabinets.detach()


def _baseline_code(value: int, n_codes: int, reference: int | None) -> int:
    if reference is None:
        return (value + 1) % n_codes
    if not 0 <= reference < n_codes:
        raise ValueError(
            f"reference {reference} is outside vocabulary 0..{n_codes - 1}"
        )
    return reference


def _as_bool(coalitions: np.ndarray, n_players: int) -> np.ndarray:
    mask = np.asarray(coalitions, dtype=bool)
    if mask.ndim != 2 or mask.shape[1] != n_players:
        raise ValueError(
            f"coalitions must have shape [n, {n_players}], got {mask.shape}"
        )
    return mask


def _order1(values: InteractionValues) -> np.ndarray:
    scores = np.zeros(values.n_players, dtype=np.float64)
    for coalition, value in values.dict_values.items():
        if len(coalition) == 1:
            scores[coalition[0]] = float(value)
    return scores


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    denom = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denom == 0.0:
        return 1.0 if np.allclose(left, right) else 0.0
    return float(np.dot(left, right) / denom)


def _log_prob(probability: float) -> float:
    return float(np.log(max(probability, _LOG_FLOOR)))
