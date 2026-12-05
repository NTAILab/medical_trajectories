from __future__ import annotations
from abc import ABC, abstractmethod
import numpy as np


class ICabinet(ABC):
    @property
    @abstractmethod
    def key(self) -> str:
        """Unique identifier for transition logic."""
        pass

    @property
    @abstractmethod
    def token_id(self) -> int:
        """Integer token for ML model."""
        pass

    @property
    def cabinet_index(self) -> int:
        """Zero-based cabinet index (0..N-1). Raises for padding."""
        raise ValueError(f"{type(self).__name__} has no cabinet index")

    @property
    def short_key(self) -> str:
        return self.key

    @staticmethod
    def to_token_id(event: ICabinet):
        return event.token_id

    @staticmethod
    def to_key(event: ICabinet):
        return event.key


class Cabinet(ICabinet):
    def __init__(self, time: int, cabinet_index: int):
        self._time = time  # TODO: for future
        if cabinet_index < 0:
            raise ValueError(f"cabinet_index must be non-negative, got {cabinet_index}")
        self._cabinet_index = cabinet_index

    @property
    def cabinet_index(self) -> int:
        return self._cabinet_index

    @property
    def key(self):
        return f"CABINET_{self.token_id}"

    @property
    def short_key(self) -> str:
        return str(self.token_id)

    @property
    def token_id(self):
        return self._cabinet_index + 1


class PaddingCabinet(ICabinet):
    @property
    def key(self):
        return "PAD"

    @property
    def token_id(self):
        return 0
