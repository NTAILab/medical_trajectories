from collections import Counter
from typing import Literal, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from dataset.medical_sequence_dataset import MedicalSequenceDataset


def _iter_sequence_lengths(
    dataset: MedicalSequenceDataset,
    length_type: Literal["conditions", "cabinets"],
) -> list[int]:
    lengths: list[int] = []
    for record in dataset._records:
        if length_type == "conditions":
            lengths.append(len(record.sequence.conditions_sequence))
        elif length_type == "cabinets":
            lengths.append(len(record.sequence.cabinet_sequence))
        else:
            raise ValueError("length_type must be 'conditions' or 'cabinets'")
    return lengths


def compute_length_distribution(
    dataset: MedicalSequenceDataset,
    length_type: Literal["conditions", "cabinets"] = "conditions",
    bins: int = 10,
    normalize: bool = True,
) -> pd.DataFrame:
    if len(dataset) == 0:
        return pd.DataFrame(columns=["bin_start", "bin_end", "count", "frequency"])

    lengths = np.array(_iter_sequence_lengths(dataset, length_type))
    min_len = lengths.min()
    max_len = lengths.max()

    bins_edges = np.linspace(min_len, max_len, bins + 1)
    bins_edges = np.unique(np.round(bins_edges).astype(int))
    if bins_edges[-1] < max_len:
        bins_edges = np.append(bins_edges, max_len + 1)

    counts, bin_edges = np.histogram(lengths, bins=bins_edges)
    bin_starts = bin_edges[:-1]
    bin_ends = bin_edges[1:]

    df = pd.DataFrame(
        {
            "bin_start": bin_starts,
            "bin_end": bin_ends,
            "count": counts,
        }
    )

    if normalize:
        total = len(lengths)
        freq = counts / total
        df["frequency"] = freq
    else:
        df["frequency"] = counts

    return df


def terminal_status_counts(dataset: MedicalSequenceDataset) -> pd.Series:
    statuses = [rec.terminal_status.name for rec in dataset._records]
    return pd.Series(statuses).value_counts()


def plot_length_by_terminal_status(
    dataset: MedicalSequenceDataset,
    length_type: Literal["conditions", "cabinets"] = "conditions",
    plot_type: Literal["boxplot", "violinplot", "strip"] = "boxplot",
    figsize: tuple[int, int] = (10, 6),
    **kwargs,
) -> None:
    data = [
        {"length": length, "terminal_status": rec.terminal_status.name}
        for rec, length in zip(
            dataset._records,
            _iter_sequence_lengths(dataset, length_type),
            strict=True,
        )
    ]

    df = pd.DataFrame(data)

    if df.empty:
        print("Датасет пуст, график не построен.")
        return

    df["terminal_status"] = df["terminal_status"].apply(
        lambda x: "None" if x is None else str(x)
    )

    order = df["terminal_status"].value_counts().index.tolist()

    plt.figure(figsize=figsize)

    if plot_type == "boxplot":
        sns.boxplot(data=df, x="terminal_status", y="length", order=order, **kwargs)
    elif plot_type == "violinplot":
        sns.violinplot(data=df, x="terminal_status", y="length", order=order, **kwargs)
    elif plot_type == "strip":
        sns.stripplot(
            data=df, x="terminal_status", y="length", order=order, jitter=True, **kwargs
        )
    else:
        raise ValueError("plot_type must be 'boxplot', 'violinplot' or 'strip'")

    plt.title(
        f"Распределение длин ({length_type}) по терминальным статусам\n"
        f"({len(dataset)} записей)"
    )
    plt.xlabel("Терминальный статус")
    plt.ylabel(f"Длина последовательности ({length_type})")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.show()


def terminal_status_summary(
    dataset: MedicalSequenceDataset,
    length_type: Literal["conditions", "cabinets"] = "conditions",
) -> pd.DataFrame:
    data = [
        {"length": length, "terminal_status": rec.terminal_status.name}
        for rec, length in zip(
            dataset._records,
            _iter_sequence_lengths(dataset, length_type),
            strict=True,
        )
    ]

    df = pd.DataFrame(data)
    if df.empty:
        return pd.DataFrame()

    summary = df.groupby("terminal_status")["length"].describe(
        percentiles=[0.25, 0.5, 0.75]
    )
    return summary


def cabinet_frequency(
    dataset: MedicalSequenceDataset,
    normalize: bool = False,
) -> pd.Series:
    cabinet_list = []
    for record in dataset._records:
        for cabinet in record.sequence.cabinet_sequence:
            key = getattr(cabinet, "short_key", cabinet.token_id)
            cabinet_list.append(key)

    if not cabinet_list:
        return pd.Series(dtype=float)

    counts = pd.Series(cabinet_list).value_counts()
    if normalize:
        total = len(cabinet_list)
        counts = counts / total
    return counts


def cabinet_mean_frequency_per_sequence(dataset: MedicalSequenceDataset) -> pd.Series:
    freq_per_seq = []
    for record in dataset._records:
        cnt = Counter(
            getattr(cabinet, "short_key", cabinet.token_id)
            for cabinet in record.sequence.cabinet_sequence
        )
        freq_per_seq.append(cnt)

    if not freq_per_seq:
        return pd.Series(dtype=float)

    total_counts = Counter()
    n = len(freq_per_seq)
    for cnt in freq_per_seq:
        total_counts.update(cnt)

    mean_freq = {k: v / n for k, v in total_counts.items()}
    return pd.Series(mean_freq).sort_values(ascending=False)


def cabinet_frequency_summary(dataset: MedicalSequenceDataset) -> pd.DataFrame:
    abs_freq = cabinet_frequency(dataset, normalize=False)
    mean_freq = cabinet_mean_frequency_per_sequence(dataset)
    df = pd.DataFrame(
        {"absolute_count": abs_freq, "mean_per_sequence": mean_freq}
    ).fillna(0)
    return df
