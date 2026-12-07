from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from chikasui.core.models import ResultMetadata


class FlopyArrayResult:
    def __init__(self, path: Path, obj: Any, kind: str, precision: str | None):
        self.path = path
        self._obj = obj
        times = tuple(float(v) for v in obj.get_times())
        shape = None
        if times:
            shape = tuple(int(v) for v in np.asarray(obj.get_data(totim=times[0])).shape)
        self.metadata = ResultMetadata(
            path=path,
            kind=kind,
            label=path.name,
            times=times,
            shape=shape,
            precision=precision,
        )

    def get_array(self, time: float | None = None) -> np.ndarray:
        if time is None:
            if not self.metadata.times:
                raise ValueError(f"No times contained in {self.path}")
            time = self.metadata.times[-1]
        return np.asarray(self._obj.get_data(totim=time), dtype=float)

    def close(self) -> None:
        close = getattr(self._obj, "close", None)
        if callable(close):
            close()


def _try_precisions(factory, path: Path, **kwargs):
    errors: list[str] = []
    for precision in ("auto", "single", "double"):
        try:
            obj = factory(str(path), precision=precision, **kwargs)
            return obj, precision
        # FloPy readers can raise different exception types for an
        # incompatible format or precision. Continue probing all candidates.
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{precision}: {exc}")
    raise ValueError("; ".join(errors))


def open_ucn(path: str | Path) -> FlopyArrayResult:
    from flopy.utils.binaryfile import UcnFile

    file_path = Path(path)
    obj, precision = _try_precisions(UcnFile, file_path)
    return FlopyArrayResult(file_path, obj, "MT3D-USGS concentration", precision)


def open_head(path: str | Path) -> FlopyArrayResult:
    from flopy.utils.binaryfile import HeadFile
    from flopy.utils.formattedfile import FormattedHeadFile

    file_path = Path(path)
    try:
        obj, precision = _try_precisions(HeadFile, file_path)
        return FlopyArrayResult(file_path, obj, "MODFLOW head", precision)
    # Failure of binary probing is expected when the file is a
    # labelled formatted head file, so continue with formatted readers.
    except ValueError as binary_error:
        errors = [f"binary: {binary_error}"]
        for precision in ("single", "double"):
            try:
                obj = FormattedHeadFile(str(file_path), precision=precision)
                return FlopyArrayResult(file_path, obj, "MODFLOW formatted head", precision)
            # Continue probing the remaining formatted-file precision.
            except Exception as exc:  # noqa: BLE001
                errors.append(f"formatted {precision}: {exc}")
        raise ValueError(
            "Could not identify MODFLOW head format. " + "; ".join(errors)
        ) from binary_error
