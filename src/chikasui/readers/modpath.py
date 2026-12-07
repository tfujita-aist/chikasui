from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

ParticleArray = np.ndarray


@dataclass
class PathlineResult:
    path: Path
    particles: list[ParticleArray]

    @property
    def kind(self) -> str:
        return "MODPATH pathline"


@dataclass
class EndpointResult:
    path: Path
    endpoints: ParticleArray

    @property
    def kind(self) -> str:
        return "MODPATH endpoint"


def open_pathline(
    path: str | Path,
) -> PathlineResult:
    from flopy.utils import PathlineFile

    file_path = Path(path)
    obj = PathlineFile(str(file_path))

    particles = list(obj.get_alldata())

    return PathlineResult(
        path=file_path,
        particles=particles,
    )


def open_endpoint(
    path: str | Path,
) -> EndpointResult:
    from flopy.utils import EndpointFile

    file_path = Path(path)
    obj = EndpointFile(str(file_path))

    return EndpointResult(
        path=file_path,
        endpoints=obj.get_alldata(),
    )
