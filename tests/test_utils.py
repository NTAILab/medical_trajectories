from __future__ import annotations

import matplotlib.pyplot as plt
import pytest
import torch

from dataset.condition_cabinet_relation import PatientTerminalStatus
from dataset.medical_sequence_dataset import (
    MedicalSequenceDataset,
    MedicalSequenceRecord,
)
from dataset.sequence_generator import SequenceGenerator
from medical_transformer.metric_plots import (
    epoch_records_to_dataframe,
    make_training_metric_figures,
    plot_accuracy_curves,
    plot_cabinet_per_class_accuracy,
    plot_loss_curves,
    plot_sequence_distance_metrics,
    show_training_metric_figures,
)
from structures.cabinets import Cabinet, PaddingCabinet
from structures.medical_sequence import MedicalSequence
from structures.patient_statuses import (
    get_padding_conditions,
    make_patient_condition,
)
from structures.token_layout import TokenIdLayout
from utils.gpu_check import get_device
from utils.sequence_analyze import (
    cabinet_frequency,
    cabinet_frequency_summary,
    cabinet_mean_frequency_per_sequence,
    compute_length_distribution,
    plot_length_by_terminal_status,
    terminal_status_counts,
    terminal_status_summary,
)
from utils.trajectory_plots import (
    _cabinet_zero_based,
    _edge_midpoint,
    _joint_state_index,
    _raw_joint_tuple,
    _validate_trajectory_lengths,
    plot_cabinet_sequence_graph,
    plot_condition_index_3d_graph,
)


def _dataset() -> MedicalSequenceDataset:
    generator = SequenceGenerator(rng_seed=0, n_cabinets=3, condition_specs=[3, 2])
    schema = generator.schema
    records = []
    statuses = (
        PatientTerminalStatus.IN_PROGRESS,
        PatientTerminalStatus.SURVIVED,
        PatientTerminalStatus.DEAD,
    )
    for index, steps in enumerate((1, 3, 3)):
        sequence = MedicalSequence()
        sequence.append_condition(make_patient_condition(schema, [0, 1], time=0))
        for step in range(steps):
            sequence.append_cabinet(Cabinet(time=step, cabinet_index=step % 3))
            sequence.append_condition(
                make_patient_condition(
                    schema, [(step + 1) % 3, step % 2], time=step + 1
                )
            )
        records.append(MedicalSequenceRecord(f"p{index}", sequence, statuses[index]))
    return MedicalSequenceDataset(records, condition_schema=schema)


def test_get_device_reports_cpu_when_cuda_is_unavailable(monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    device, cuda = get_device()
    assert device.type == "cpu"
    assert cuda is False


def test_get_device_skips_missing_probes(monkeypatch, capsys) -> None:
    real_import = __import__

    def hide(name, *args, **kwargs):
        if name in {"psutil", "GPUtil"}:
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", hide)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    device, _ = get_device()
    output = capsys.readouterr().out
    assert device.type == "cpu"
    assert "skipping RAM info" in output
    assert "skipping GPU stats" in output


def test_get_device_reports_a_failing_ram_probe(monkeypatch, capsys) -> None:
    import psutil

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        psutil, "virtual_memory", lambda: (_ for _ in ()).throw(RuntimeError("ram"))
    )
    get_device()
    assert "Failed to get RAM info" in capsys.readouterr().out


def test_get_device_prints_gpu_stats_or_their_absence(monkeypatch, capsys) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    class _Gpu:
        memoryFree = 100
        memoryUsed = 50
        memoryUtil = 0.33
        memoryTotal = 150

    import GPUtil

    monkeypatch.setattr(GPUtil, "getGPUs", lambda: [])
    get_device()
    assert "No GPUs found" in capsys.readouterr().out

    monkeypatch.setattr(GPUtil, "getGPUs", lambda: [_Gpu()])
    get_device()
    assert "GPU RAM Free: 100MB" in capsys.readouterr().out

    monkeypatch.setattr(
        GPUtil, "getGPUs", lambda: (_ for _ in ()).throw(RuntimeError("gpu"))
    )
    get_device()
    assert "GPUtil error" in capsys.readouterr().out


def test_length_and_cabinet_summaries() -> None:
    dataset = _dataset()
    lengths = compute_length_distribution(dataset, bins=2)
    assert lengths["count"].sum() == len(dataset)
    assert lengths["frequency"].sum() == pytest.approx(1.0)
    raw = compute_length_distribution(dataset, length_type="cabinets", normalize=False)
    assert raw["frequency"].tolist() == raw["count"].tolist()

    counts = terminal_status_counts(dataset)
    assert counts["IN_PROGRESS"] == 1
    assert counts["SURVIVED"] == 1
    assert set(terminal_status_summary(dataset).index) == set(counts.index)

    frequency = cabinet_frequency(dataset)
    assert frequency.sum() == 1 + 3 + 3
    normalized = cabinet_frequency(dataset, normalize=True)
    assert normalized.sum() == pytest.approx(1.0)
    means = cabinet_mean_frequency_per_sequence(dataset)
    assert means.sum() == pytest.approx(frequency.sum() / len(dataset))
    summary = cabinet_frequency_summary(dataset)
    assert set(summary.columns) == {"absolute_count", "mean_per_sequence"}
    assert (summary["absolute_count"] == frequency.reindex(summary.index)).all()


def test_empty_dataset_summaries_and_plot(capsys) -> None:
    dataset = _dataset()
    dataset._records = []
    assert compute_length_distribution(dataset).empty
    assert terminal_status_counts(dataset).empty
    assert terminal_status_summary(dataset).empty
    assert cabinet_frequency(dataset).empty
    assert cabinet_mean_frequency_per_sequence(dataset).empty
    plot_length_by_terminal_status(dataset)
    assert "Датасет пуст" in capsys.readouterr().out


def test_length_plots_and_rejected_options() -> None:
    dataset = _dataset()
    for plot_type in ("boxplot", "violinplot", "strip"):
        plot_length_by_terminal_status(dataset, plot_type=plot_type)
    plt.close("all")
    with pytest.raises(ValueError, match="plot_type"):
        plot_length_by_terminal_status(dataset, plot_type="hist")
    with pytest.raises(ValueError, match="length_type"):
        compute_length_distribution(dataset, length_type="visits")


def test_trajectory_plots_and_their_guards() -> None:
    generator = SequenceGenerator(rng_seed=1, n_cabinets=3, condition_specs=[3, 2, 4])
    sequence, _ = generator.generate_sequence(max_steps=4)
    assert len(sequence.cabinet_sequence) >= 1
    figure = plot_cabinet_sequence_graph(sequence, generator.relation, title="visit")
    assert figure.axes[0].get_title() == "visit"
    graph = plot_condition_index_3d_graph(sequence, generator.relation)
    assert len(graph.data) >= 1
    plt.close("all")

    bare = MedicalSequence()
    bare.append_condition(sequence.conditions_sequence[0])
    assert plot_cabinet_sequence_graph(bare, generator.relation).axes

    with pytest.raises(ValueError, match="len\\(conditions_sequence\\)"):
        _validate_trajectory_lengths([], sequence.cabinet_sequence)
    with pytest.raises(ValueError, match="Padding cabinet"):
        _cabinet_zero_based(PaddingCabinet())
    with pytest.raises(ValueError, match="Padding condition"):
        _raw_joint_tuple(get_padding_conditions(generator.schema), generator.schema.PAD)
    assert _edge_midpoint(0, 0, 2, 4) == (1.0, 2.0)
    assert _joint_state_index((0, 0, 0), (3, 2, 4)) == 0
    assert _joint_state_index((0, 0, 1), (3, 2, 4)) == 1
    assert _joint_state_index((0, 1, 0), (3, 2, 4)) == 4
    layout = TokenIdLayout(schema=generator.schema, num_cabinets=3)
    with pytest.raises(ValueError, match="Padding condition"):
        plot_condition_index_3d_graph(
            _padded_visit(generator.schema), generator.relation, token_layout=layout
        )


def _padded_visit(schema):
    sequence = MedicalSequence()
    sequence.append_condition(get_padding_conditions(schema))
    sequence.append_cabinet(Cabinet(time=0, cabinet_index=0))
    sequence.append_condition(make_patient_condition(schema, [0, 0, 0], time=1))
    return sequence


def test_metric_plots_skip_missing_columns_and_keep_present_ones() -> None:
    records = [
        {"epoch": 0, "train_loss": 1.2, "val_loss": 1.1, "val_cabinet_acc": 0.4},
        {"epoch": 1, "train_loss": 0.8, "val_loss": 0.9, "val_cabinet_acc": 0.6},
    ]
    frame = epoch_records_to_dataframe(records)
    assert frame.index.tolist() == [0, 1]

    loss = plot_loss_curves(frame)
    assert loss.axes[0].get_visible()
    assert not loss.axes[1].get_visible()
    assert plot_cabinet_per_class_accuracy(frame) is None
    assert plot_sequence_distance_metrics(frame) is None
    figures = make_training_metric_figures(records)
    assert set(figures) == {"loss_curves", "accuracy_curves"}

    richer = [
        {
            **row,
            "val_cab_acc_1": 0.2 + 0.1 * row["epoch"],
            "val_cabinet_kl": 0.3,
            "val_cabinet_rollout_acc": 0.5,
        }
        for row in records
    ]
    full = make_training_metric_figures(richer)
    assert "cabinet_per_class_accuracy" in full
    assert "sequence_distance_metrics" in full
    shown = show_training_metric_figures(richer)
    assert set(shown) == set(full)
    plot_accuracy_curves(epoch_records_to_dataframe(richer))
    plt.close("all")
