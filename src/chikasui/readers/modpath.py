from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class ParticleResult:
    path: Path
    kind: str
    data: np.ndarray


def open_pathline(path: str | Path) -> ParticleResult:
    from flopy.utils import PathlineFile

    file_path = Path(path)
    obj = PathlineFile(str(file_path))
    return ParticleResult(file_path, "MODPATH pathline", obj.get_alldata())


def open_endpoint(path: str | Path) -> ParticleResult:
    from flopy.utils import EndpointFile

    file_path = Path(path)
    obj = EndpointFile(str(file_path))
    return ParticleResult(file_path, "MODPATH endpoint", obj.get_alldata())
