from __future__ import annotations

from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from plotly.graph_objects import Figure as PlotlyFigure

from dataset.condition_cabinet_relation import Relation
from structures.cabinets import ICabinet, PaddingCabinet
from structures.medical_sequence import MedicalSequence
from structures.patient_statuses import PatientCondition
from structures.token_layout import TokenIdLayout


def _cabinet_zero_based(cabinet: ICabinet) -> int:
    if isinstance(cabinet, PaddingCabinet) or cabinet.token_id == 0:
        raise ValueError("Padding cabinet cannot be plotted")
    return cabinet.cabinet_index


def _validate_trajectory_lengths(
    conditions: list[PatientCondition],
    cabinets: list[ICabinet],
) -> None:
    if len(conditions) != len(cabinets) + 1:
        raise ValueError(
            "len(conditions_sequence) must equal len(cabinet_sequence) + 1, "
            f"got {len(conditions)} and {len(cabinets)}"
        )


def _format_condition(condition: PatientCondition) -> str:
    return str(condition.as_numbers())


def _edge_midpoint(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
) -> tuple[float, float]:
    return (x0 + x1) / 2.0, (y0 + y1) / 2.0


def plot_cabinet_sequence_graph(
    sequence: MedicalSequence,
    relation: Relation,
    *,
    ax: Optional[Axes] = None,
    figsize: tuple[float, float] = (14, 8),
    min_prob_to_draw: float = 0.02,
    min_prob_to_label: float = 0.04,
    show_condition_labels: bool = True,
    highlight_color: str = "#e63946",
    edge_color: str = "#457b9d",
    path_linewidth: float = 3.0,
    title: Optional[str] = None,
) -> Figure:
    """
    Draw a layered cabinet-transition graph for a medical sequence.

    Vertices are placed at (step, cabinet_index). Edges between consecutive
    layers show transition probabilities conditioned on the patient condition at
    the current step. The cabinets actually visited by `sequence` are
    highlighted.
    """
    cabinets = sequence.cabinet_sequence
    conditions = sequence.conditions_sequence

    _validate_trajectory_lengths(conditions, cabinets)

    n_cabinets = relation.n_cabinets
    n_steps = len(cabinets)
    path_indices = [_cabinet_zero_based(cabinet) for cabinet in cabinets]

    created_fig = ax is None
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)

    cabinet_ys = np.arange(n_cabinets)

    for step in range(n_steps):
        for cabinet_idx in cabinet_ys:
            is_on_path = step < len(path_indices) and path_indices[step] == cabinet_idx
            ax.scatter(
                step,
                cabinet_idx,
                s=120 if is_on_path else 45,
                color=highlight_color if is_on_path else "#f1faee",
                edgecolors="#1d3557",
                linewidths=2.0 if is_on_path else 1.0,
                zorder=4,
            )

    def draw_edge(
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        prob: float,
        *,
        on_path: bool,
    ) -> None:
        if prob < min_prob_to_draw and not on_path:
            return

        color = highlight_color if on_path else edge_color
        alpha = 1.0 if on_path else min(0.85, 0.15 + 0.85 * prob)
        linewidth = path_linewidth if on_path else max(0.4, 1.5 * prob)

        ax.annotate(
            "",
            xy=(x1, y1),
            xytext=(x0, y0),
            arrowprops={
                "arrowstyle": "->",
                "color": color,
                "alpha": alpha,
                "linewidth": linewidth,
                "shrinkA": 8,
                "shrinkB": 8,
            },
            zorder=3 if on_path else 2,
        )

        if prob >= min_prob_to_label or on_path:
            mx, my = _edge_midpoint(x0, y0, x1, y1)
            ax.text(
                mx,
                my,
                f"{prob:.2f}",
                fontsize=7,
                color=color,
                ha="center",
                va="center",
                bbox={
                    "boxstyle": "round,pad=0.15",
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.75,
                },
                zorder=5,
            )

    if n_steps == 0:
        ax.text(
            0.5,
            n_cabinets / 2,
            "No cabinet visits in sequence",
            ha="center",
            va="center",
            fontsize=12,
            color="#1d3557",
        )
    else:
        first_probs = relation.cabinet_distribution(conditions[0])
        for to_idx, prob in enumerate(first_probs):
            on_path = path_indices[0] == to_idx
            draw_edge(-0.35, -0.65, 0, to_idx, float(prob), on_path=on_path)

        for step in range(n_steps - 1):
            for from_idx in range(n_cabinets):
                probs = relation.cabinet_transition_probs(from_idx, conditions[step])
                for to_idx, prob in enumerate(probs):
                    on_path = (
                        path_indices[step] == from_idx
                        and path_indices[step + 1] == to_idx
                    )
                    draw_edge(
                        step,
                        from_idx,
                        step + 1,
                        to_idx,
                        float(prob),
                        on_path=on_path,
                    )

    if n_steps >= 2:
        for step in range(n_steps - 1):
            ax.plot(
                [step, step + 1],
                [path_indices[step], path_indices[step + 1]],
                color=highlight_color,
                linewidth=path_linewidth + 0.5,
                alpha=0.35,
                zorder=1,
            )

    if show_condition_labels:
        for step in range(n_steps):
            ax.text(
                step,
                n_cabinets - 0.15,
                _format_condition(conditions[step]),
                ha="center",
                va="bottom",
                fontsize=8,
                color="#1d3557",
            )
        ax.text(
            n_steps - 0.5,
            n_cabinets - 0.15,
            _format_condition(conditions[-1]),
            ha="center",
            va="bottom",
            fontsize=8,
            color="#1d3557",
        )

    ax.set_xlim(-0.6, max(n_steps - 0.4, 0.6))
    ax.set_ylim(-0.9, n_cabinets - 0.5)
    ax.set_xticks(range(n_steps))
    ax.set_xticklabels([f"step {i}" for i in range(n_steps)])
    ax.set_yticks(cabinet_ys)
    ax.set_yticklabels([str(i + 1) for i in cabinet_ys])
    ax.set_xlabel("Step / layer")
    ax.set_ylabel("Cabinet number")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.set_title(
        title
        if title is not None
        else "Cabinet transition graph (edge labels = P(next cabinet | current condition))"
    )

    legend_handles = [
        plt.Line2D(
            [0],
            [0],
            color=highlight_color,
            linewidth=path_linewidth,
            label="Observed sequence path",
        ),
        plt.Line2D(
            [0],
            [0],
            color=edge_color,
            linewidth=1.5,
            alpha=0.7,
            label="Model transitions",
        ),
    ]
    ax.legend(handles=legend_handles, loc="upper right")
    ax.figure.tight_layout()

    return ax.figure if not created_fig else ax.get_figure()


def _raw_joint_tuple(condition: PatientCondition, schema_pad: int) -> tuple[int, ...]:
    values = condition.as_numbers()
    if any(value == schema_pad for value in values):
        raise ValueError("Padding condition states cannot be plotted")
    return tuple(values)


def _encode_joint_tokens(
    layout: TokenIdLayout,
    raw_state: tuple[int, ...],
) -> tuple[int, ...]:
    return tuple(
        layout.encode_condition_feature(feature_idx, raw_state[feature_idx])
        for feature_idx in range(len(raw_state))
    )


def _joint_state_index(
    raw_state: tuple[int, ...],
    state_counts: tuple[int, ...],
) -> int:
    """
    Joint index of a raw state tuple; the last feature changes fastest.

    Example for schema [3, 2, 4]:
      (0, 0, 0) -> 0, (0, 0, 1) -> 1, (0, 0, 2) -> 2, (0, 1, 0) -> 4, ...
    """
    idx = 0
    stride = 1
    for feature_idx in range(len(state_counts) - 1, -1, -1):
        idx += raw_state[feature_idx] * stride
        stride *= state_counts[feature_idx]
    return idx


def _joint_transition_prob(
    relation: Relation,
    cabinet_idx: int,
    old_raw: tuple[int, ...],
    new_raw: tuple[int, ...],
) -> float:
    prob = 1.0
    for feature_idx, (old_value, new_value) in enumerate(
        zip(old_raw, new_raw, strict=True)
    ):
        prob *= float(
            relation.condition_transition_probs(
                cabinet_idx=cabinet_idx,
                condition_idx=feature_idx,
                old_state=old_value,
            )[new_value]
        )
    return prob


def _point_hover(
    *,
    step: int,
    cabinet_idx: int,
    cabinet_token: int,
    raw_state: tuple[int, ...],
    token_state: tuple[int, ...],
    joint_index: int,
    transition_prob: float | None = None,
) -> str:
    lines = [
        f"шаг: {step}",
        f"кабинет: {cabinet_idx + 1} (токен {cabinet_token})",
        f"сырое условие: {raw_state}",
        f"совместный индекс Z: {joint_index}",
        f"токены (TokenIdLayout): {token_state}",
    ]
    if transition_prob is not None:
        lines.append(f"P(след. условие | текущее, кабинет) = {transition_prob:.3f}")
    return "<br>".join(lines)


def plot_condition_index_3d_graph(
    sequence: MedicalSequence,
    relation: Relation,
    *,
    token_layout: Optional[TokenIdLayout] = None,
    path_color: str = "#e63946",
    title: Optional[str] = None,
) -> PlotlyFigure:
    """
    3D sequence graph with fixed axes:

      - X: step number
      - Y: cabinet index (0-based)
      - Z: joint raw condition index (0,0,0)->0, (0,0,1)->1, ...)

    Hover text also shows ``TokenIdLayout`` global token ids.
    """
    schema = relation.schema
    layout = token_layout or TokenIdLayout(
        schema=schema,
        num_cabinets=relation.n_cabinets,
    )

    cabinets = sequence.cabinet_sequence
    conditions = sequence.conditions_sequence

    _validate_trajectory_lengths(conditions, cabinets)

    state_counts = tuple(
        schema.state_count(i) for i in range(schema.patient_condition_len())
    )
    path_raw = [_raw_joint_tuple(condition, schema.PAD) for condition in conditions]
    path_tokens = [_encode_joint_tokens(layout, raw) for raw in path_raw]
    path_z = [float(_joint_state_index(raw, state_counts)) for raw in path_raw]
    cabinet_indices = [_cabinet_zero_based(cabinet) for cabinet in cabinets]
    cabinet_tokens = [layout.encode_cabinet(cabinet) for cabinet in cabinets]

    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    hovers: list[str] = []

    for step in range(len(cabinets)):
        xs.append(float(step))
        ys.append(float(cabinet_indices[step]))
        zs.append(path_z[step])
        hovers.append(
            _point_hover(
                step=step,
                cabinet_idx=cabinet_indices[step],
                cabinet_token=cabinet_tokens[step],
                raw_state=path_raw[step],
                token_state=path_tokens[step],
                joint_index=int(path_z[step]),
                transition_prob=_joint_transition_prob(
                    relation,
                    cabinet_indices[step],
                    path_raw[step],
                    path_raw[step + 1],
                ),
            )
        )

    terminal_step = len(cabinets)
    xs.append(float(terminal_step))
    ys.append(float(cabinet_indices[-1]) if cabinet_indices else 0.0)
    zs.append(path_z[-1])
    hovers.append(
        _point_hover(
            step=terminal_step,
            cabinet_idx=cabinet_indices[-1] if cabinet_indices else 0,
            cabinet_token=(
                cabinet_tokens[-1] if cabinet_tokens else layout.cabinet_pad_global_id()
            ),
            raw_state=path_raw[-1],
            token_state=path_tokens[-1],
            joint_index=int(path_z[-1]),
        )
    )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter3d(
            x=xs,
            y=ys,
            z=zs,
            mode="markers+lines+text",
            name="Observed sequence",
            text=[f"s{int(x)}" for x in xs],
            textposition="top center",
            line={"color": path_color, "width": 6},
            marker={
                "size": 7,
                "color": path_color,
                "line": {"color": "#1d3557", "width": 1.5},
            },
            hovertext=hovers,
            hoverinfo="text",
        )
    )

    fig.update_layout(
        title=title or "Последовательность: шаг (X) × кабинет (Y) × индекс условия (Z)",
        scene={
            "xaxis": {"title": "Шаг", "tickformat": "d"},
            "yaxis": {"title": "Кабинет (индекс с 0)", "tickformat": "d"},
            "zaxis": {
                "title": "Совместный индекс условия",
                "tickformat": "d",
            },
            "aspectmode": "manual",
            "aspectratio": {"x": 2, "y": 1, "z": 1},
        },
        margin={"l": 0, "r": 0, "b": 0, "t": 50},
    )

    return fig
