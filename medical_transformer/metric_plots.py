from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import pandas as pd


def epoch_records_to_dataframe(
    epoch_records: list[dict[str, Any]],
) -> pd.DataFrame:
    return pd.DataFrame(epoch_records).set_index("epoch")


def _plot_series(
    ax: plt.Axes,
    df: pd.DataFrame,
    columns: list[str],
    *,
    title: str,
    ylabel: str,
) -> None:
    plotted = False
    for column in columns:
        if column not in df.columns:
            continue
        ax.plot(df.index, df[column], marker="o", markersize=3, label=column)
        plotted = True

    if not plotted:
        ax.set_visible(False)
        return

    ax.set_title(title)
    ax.set_xlabel("epoch")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="best")


def plot_loss_curves(df: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), constrained_layout=True)

    _plot_series(
        axes[0],
        df,
        ["train_loss", "val_loss"],
        title="Total loss",
        ylabel="loss",
    )
    _plot_series(
        axes[1],
        df,
        ["train_cabinet_loss", "val_cabinet_loss"],
        title="Cabinet loss",
        ylabel="loss",
    )
    _plot_series(
        axes[2],
        df,
        ["train_condition_loss", "val_condition_loss"],
        title="Condition loss",
        ylabel="loss",
    )

    fig.suptitle("Training and validation loss", fontsize=12)
    return fig


def plot_accuracy_curves(df: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)

    accuracy_columns = [
        "train_cabinet_acc",
        "val_cabinet_acc",
        "train_condition_acc",
        "val_condition_acc",
    ]
    if "val_cabinet_rollout_acc" in df.columns:
        accuracy_columns.append("val_cabinet_rollout_acc")

    _plot_series(
        axes[0],
        df,
        accuracy_columns,
        title="Accuracy",
        ylabel="accuracy",
    )
    _plot_series(
        axes[1],
        df,
        ["train_cabinet_perplexity", "val_cabinet_perplexity"],
        title="Cabinet perplexity",
        ylabel="perplexity",
    )

    fig.suptitle("Accuracy and perplexity", fontsize=12)
    return fig


def plot_cabinet_per_class_accuracy(df: pd.DataFrame) -> plt.Figure | None:
    columns = sorted(col for col in df.columns if col.startswith("val_cab_acc_"))
    if not columns:
        return None

    fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
    for column in columns:
        class_id = column.removeprefix("val_cab_acc_")
        ax.plot(
            df.index,
            df[column],
            marker="o",
            markersize=3,
            label=f"cabinet {class_id}",
        )

    ax.set_title("Validation cabinet accuracy by class")
    ax.set_xlabel("epoch")
    ax.set_ylabel("accuracy")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, ncol=2, loc="best")
    return fig


def plot_sequence_distance_metrics(df: pd.DataFrame) -> plt.Figure | None:
    columns = [
        "val_cabinet_levenshtein_norm",
        "val_cabinet_kl",
        "val_cabinet_js",
        "val_cabinet_rollout_levenshtein_norm",
        "val_cabinet_rollout_kl",
        "val_cabinet_rollout_js",
    ]
    present = [column for column in columns if column in df.columns]
    if not present:
        return None

    fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
    for column in present:
        ax.plot(df.index, df[column], marker="o", markersize=3, label=column)

    ax.set_title("Sequence distance metrics")
    ax.set_xlabel("epoch")
    ax.set_ylabel("distance")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="best")
    return fig


def make_training_metric_figures(
    epoch_records: list[dict[str, Any]],
) -> dict[str, plt.Figure]:
    df = epoch_records_to_dataframe(epoch_records)
    figures: dict[str, plt.Figure] = {
        "loss_curves": plot_loss_curves(df),
        "accuracy_curves": plot_accuracy_curves(df),
    }

    cabinet_figure = plot_cabinet_per_class_accuracy(df)
    if cabinet_figure is not None:
        figures["cabinet_per_class_accuracy"] = cabinet_figure

    distance_figure = plot_sequence_distance_metrics(df)
    if distance_figure is not None:
        figures["sequence_distance_metrics"] = distance_figure

    return figures


def show_training_metric_figures(
    epoch_records: list[dict[str, Any]],
) -> dict[str, plt.Figure]:
    figures = make_training_metric_figures(epoch_records)
    for figure in figures.values():
        display_axes = figure.get_axes()
        if display_axes and display_axes[0].get_visible():
            figure.show()
    return figures
