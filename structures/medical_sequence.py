import numpy as np
import numpy.typing as npt

from collections import Counter
from structures.cabinets import ICabinet
from structures.patient_statuses import PatientCondition


class MedicalSequence:
    def __init__(self) -> None:
        self._cabinet_sequence: list[ICabinet] = []
        self._conditions_sequence: list[PatientCondition] = []

    def append_cabinet(self, cabinet: ICabinet) -> None:
        self._cabinet_sequence.append(cabinet)

    def append_condition(self, condition: PatientCondition) -> None:
        self._conditions_sequence.append(condition)

    @property
    def cabinet_sequence(self) -> list[ICabinet]:
        return self._cabinet_sequence

    @property
    def conditions_sequence(self) -> list[PatientCondition]:
        return self._conditions_sequence

    def get_cabinet_array(self) -> npt.NDArray[np.object_]:
        return np.array(self._cabinet_sequence, dtype=object)

    def get_condition_array(self) -> npt.NDArray[np.object_]:
        return np.array(self._conditions_sequence, dtype=object)

    # def __len__(self) -> int:
    #     return len(self._conditions_sequence)

    def __repr__(self) -> str:
        return (
            f"MedicalSequence("
            f"n_conditions={len(self._conditions_sequence)}, "
            f"n_cabinets={len(self._cabinet_sequence)}"
            f")"
        )


def sequence_metrics(seq):
    n = len(seq)

    if n == 0:
        return {
            "len": 0,
            "repeat_count": 0,
            "repeat_rate": np.nan,
            "max_run_len": 0,
            "unique_count": 0,
            "unique_ratio": np.nan,
            "entropy": np.nan,
        }

    if n == 1:
        return {
            "len": 1,
            "repeat_count": 0,
            "repeat_rate": 0.0,
            "max_run_len": 1,
            "unique_count": 1,
            "unique_ratio": 1.0,
            "entropy": 0.0,
        }

    repeat_count = sum(seq[i] == seq[i - 1] for i in range(1, n))
    repeat_rate = repeat_count / (n - 1)

    max_run_len = 1
    current_run = 1

    for i in range(1, n):
        if seq[i] == seq[i - 1]:
            current_run += 1
            max_run_len = max(max_run_len, current_run)
        else:
            current_run = 1

    counts = Counter(seq)
    probs = np.array(list(counts.values()), dtype=float) / n
    entropy = -np.sum(probs * np.log2(probs))

    unique_count = len(counts)
    unique_ratio = unique_count / n

    return {
        "len": n,
        "repeat_count": repeat_count,
        "repeat_rate": repeat_rate,
        "max_run_len": max_run_len,
        "unique_count": unique_count,
        "unique_ratio": unique_ratio,
        "entropy": entropy,
    }
