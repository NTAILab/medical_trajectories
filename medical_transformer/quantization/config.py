from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from typing import Any, Literal

QuantizerKind = Literal["rvq", "pq", "fsq"]


@dataclass
class QuantizerConfig:
    """Shared knobs for vector quantizers. Scheme-specific modules interpret them."""

    kind: QuantizerKind = "rvq"
    dim: int = 32
    codebook_size: int = 512
    num_factors: int = 8
    commitment_beta: float = 0.25
    use_rotation: bool = False

    def validate(self) -> None:
        if self.dim <= 0:
            raise ValueError(f"dim must be positive, got {self.dim}")
        if self.codebook_size < 2:
            raise ValueError(f"codebook_size must be >= 2, got {self.codebook_size}")
        if self.num_factors < 1:
            raise ValueError(f"num_factors must be >= 1, got {self.num_factors}")
        if self.commitment_beta < 0:
            raise ValueError(
                f"commitment_beta must be >= 0, got {self.commitment_beta}"
            )
        if self.kind == "pq" and self.dim % self.num_factors != 0:
            raise ValueError(
                f"PQ requires dim divisible by num_factors, "
                f"got dim={self.dim}, num_factors={self.num_factors}"
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "QuantizerConfig":
        valid = {item.name for item in fields(cls)}
        config = cls(**{key: value for key, value in data.items() if key in valid})
        config.validate()
        return config

    def bitrate_bits(self) -> float:
        """Bits to store one vector's indices: ``num_factors * log2(codebook_size)``."""
        return self.num_factors * math.log2(self.codebook_size)
