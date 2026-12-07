from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np


@dataclass(frozen=True)
class ResultMetadata:
    path: Path
    kind: str
    label: str
    times: tuple[float, ...]
    shape: tuple[int, ...] | None = None
    precision: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class ArrayResult(Protocol):
    metadata: ResultMetadata

    def get_array(self, time: float | None = None) -> np.ndarray: ...

    def close(self) -> None: ...


@dataclass
class GridDefinition:
    nlay: int
    nrow: int
    ncol: int
    delr: np.ndarray
    delc: np.ndarray
    top: np.ndarray
    botm: np.ndarray
    idomain: np.ndarray | None = None
    xorigin: float = 0.0
    yorigin: float = 0.0
    angrot: float = 0.0

    @property
    def extent(self) -> tuple[float, float, float, float]:
        return (
            self.xorigin,
            self.xorigin + float(np.sum(self.delr)),
            self.yorigin,
            self.yorigin + float(np.sum(self.delc)),
        )
