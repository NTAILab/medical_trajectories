from __future__ import annotations

from dataclasses import dataclass

from structures.cabinets import ICabinet, PaddingCabinet
from structures.patient_statuses import PatientConditionSchema


def _feature_vocab_size(schema: PatientConditionSchema, feature_idx: int) -> int:
    return schema.state_count(feature_idx) + 1


@dataclass(frozen=True)
class TokenIdLayout:
    """
    Assigns disjoint global integer token ids to condition features and cabinets.

    Condition tokens occupy ``[0, condition_vocab_size)``.
    Cabinet tokens occupy ``[cabinet_offset, cabinet_offset + cabinet_vocab_size)``.
    """

    schema: PatientConditionSchema
    num_cabinets: int

    def __post_init__(self) -> None:
        if self.num_cabinets <= 0:
            raise ValueError("num_cabinets must be positive")

        feature_offsets: list[int] = []
        offset = 0
        for feature_idx in range(self.schema.patient_condition_len()):
            feature_offsets.append(offset)
            offset += _feature_vocab_size(self.schema, feature_idx)

        condition_vocab_size = offset
        cabinet_offset = condition_vocab_size
        cabinet_vocab_size = self.num_cabinets + 1
        total_vocab_size = cabinet_offset + cabinet_vocab_size

        condition_ids = frozenset(range(condition_vocab_size))
        cabinet_ids = frozenset(range(cabinet_offset, total_vocab_size))
        if condition_ids & cabinet_ids:
            raise ValueError("condition and cabinet token sets must be disjoint")

        object.__setattr__(self, "_feature_offsets", tuple(feature_offsets))
        object.__setattr__(self, "_condition_vocab_size", condition_vocab_size)
        object.__setattr__(self, "_cabinet_offset", cabinet_offset)
        object.__setattr__(self, "_cabinet_vocab_size", cabinet_vocab_size)
        object.__setattr__(self, "_total_vocab_size", total_vocab_size)
        object.__setattr__(self, "_condition_token_ids", condition_ids)
        object.__setattr__(self, "_cabinet_token_ids", cabinet_ids)

    @property
    def feature_offsets(self) -> tuple[int, ...]:
        return self._feature_offsets

    @property
    def condition_vocab_size(self) -> int:
        return self._condition_vocab_size

    @property
    def cabinet_offset(self) -> int:
        return self._cabinet_offset

    @property
    def cabinet_vocab_size(self) -> int:
        return self._cabinet_vocab_size

    @property
    def total_vocab_size(self) -> int:
        return self._total_vocab_size

    @property
    def condition_token_ids(self) -> frozenset[int]:
        return self._condition_token_ids

    @property
    def cabinet_token_ids(self) -> frozenset[int]:
        return self._cabinet_token_ids

    def feature_local_vocab_size(self, feature_idx: int) -> int:
        return _feature_vocab_size(self.schema, feature_idx)

    def encode_condition_feature(self, feature_idx: int, raw_state: int) -> int:
        self.schema.validate_number(feature_idx, raw_state, allow_pad=True)
        base = self._feature_offsets[feature_idx]
        if raw_state == self.schema.PAD:
            return base + self.schema.state_count(feature_idx)
        return base + raw_state

    def decode_condition_feature(self, feature_idx: int, global_token_id: int) -> int:
        base = self._feature_offsets[feature_idx]
        local_id = global_token_id - base
        vocab_size = self.feature_local_vocab_size(feature_idx)
        if not 0 <= local_id < vocab_size:
            raise ValueError(
                f"token {global_token_id} is outside feature {feature_idx} range "
                f"[{base}, {base + vocab_size})"
            )
        if local_id == self.schema.state_count(feature_idx):
            return self.schema.PAD
        return local_id

    def condition_pad_global_id(self, feature_idx: int) -> int:
        return self.encode_condition_feature(feature_idx, self.schema.PAD)

    def encode_cabinet(self, cabinet: ICabinet) -> int:
        if isinstance(cabinet, PaddingCabinet):
            return self._cabinet_offset
        return self._cabinet_offset + cabinet.cabinet_index + 1

    def decode_cabinet(self, global_token_id: int) -> int:
        local_id = global_token_id - self._cabinet_offset
        if not 0 <= local_id < self._cabinet_vocab_size:
            raise ValueError(
                f"token {global_token_id} is outside cabinet range "
                f"[{self._cabinet_offset}, {self._cabinet_offset + self._cabinet_vocab_size})"
            )
        return local_id

    def cabinet_pad_global_id(self) -> int:
        return self._cabinet_offset

    def condition_local_id(self, feature_idx: int, global_token_id: int) -> int:
        return global_token_id - self._feature_offsets[feature_idx]

    def cabinet_local_id(self, global_token_id: int) -> int:
        return global_token_id - self._cabinet_offset
