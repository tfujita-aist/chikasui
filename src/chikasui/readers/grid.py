from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from chikasui.core.models import GridDefinition


class GridLoadError(ValueError):
    """Raised when a model grid cannot be loaded."""


class UnsupportedGridTypeError(GridLoadError):
    """Raised when the model uses DISV, DISU, or another grid type."""


class ModelSelectionError(GridLoadError):
    """Raised when an MF6 model cannot be selected unambiguously."""


def load_model_grid(
    path: str | Path,
    *,
    model_name: str | None = None,
    crs: str | None = None,
    xorigin: float | None = None,
    yorigin: float | None = None,
    angrot: float | None = None,
) -> GridDefinition:
    """
    Load a structured grid from a MODFLOW model.

    Supported inputs:
    - Classic MODFLOW name files.
    - MODFLOW 6 mfsim.nam files.

    Explicit spatial arguments override values loaded by FloPy.
    """
    file_path = Path(path).expanduser()

    if not file_path.is_file():
        raise GridLoadError(f"Model file does not exist: {file_path}")

    if file_path.name.casefold() == "mfsim.nam":
        model_grid = _load_mf6_model_grid(
            file_path,
            model_name=model_name,
        )
    else:
        if model_name is not None:
            raise ModelSelectionError("model_name can only be used with a MODFLOW 6 simulation.")

        model_grid = _load_classic_model_grid(
            file_path,
            version=_classic_model_version(file_path),
        )

    return grid_definition_from_flopy(
        model_grid,
        crs=crs,
        xorigin=xorigin,
        yorigin=yorigin,
        angrot=angrot,
    )


def _classic_model_version(
    name_file: Path,
) -> str:
    """Infer the classic MODFLOW version from the name-file suffix."""
    if name_file.suffix.casefold() == ".mfn":
        return "mfnwt"

    return "mf2005"


def _load_classic_model_grid(
    name_file: Path,
    *,
    version: str,
):
    """Load a classic MODFLOW structured model grid."""
    try:
        from flopy.modflow import Modflow

        model = Modflow.load(
            name_file.name,
            model_ws=str(name_file.parent),
            version=version,
            load_only=["DIS", "BAS6"],
            check=False,
            forgive=False,
            verbose=False,
        )
    except Exception as exc:
        raise GridLoadError(f"Could not load {version} model from {name_file}: {exc}") from exc

    if model is None:
        raise GridLoadError(f"FloPy did not return a MODFLOW model for {name_file}.")

    if model.get_package("DIS") is None:
        raise UnsupportedGridTypeError(
            "The MODFLOW model does not contain a supported DIS package."
        )

    return model.modelgrid


def _load_mf6_model_grid(
    simulation_name_file: Path,
    *,
    model_name: str | None,
):
    """Load one structured model grid from a MODFLOW 6 simulation."""
    try:
        from flopy.mf6 import MFSimulation

        simulation = MFSimulation.load(
            sim_ws=str(simulation_name_file.parent),
            verbosity_level=0,
        )
    except Exception as exc:
        raise GridLoadError(
            f"Could not load MODFLOW 6 simulation from {simulation_name_file}: {exc}"
        ) from exc

    available_names = tuple(str(name) for name in simulation.model_names)

    if model_name is None:
        if len(available_names) == 0:
            raise ModelSelectionError("The MODFLOW 6 simulation contains no models.")

        if len(available_names) > 1:
            names = ", ".join(available_names)
            raise ModelSelectionError(
                "The MODFLOW 6 simulation contains "
                "multiple models. Specify model_name. "
                f"Available models: {names}"
            )

        selected_name = available_names[0]
    else:
        matching_name = next(
            (name for name in available_names if name.casefold() == model_name.casefold()),
            None,
        )

        if matching_name is None:
            names = ", ".join(available_names)
            raise ModelSelectionError(
                f'MODFLOW 6 model "{model_name}" '
                "was not found. Available models: "
                f"{names or '(none)'}"
            )

        selected_name = matching_name

    model = simulation.get_model(selected_name)

    if model is None:
        raise ModelSelectionError(f'FloPy could not retrieve MODFLOW 6 model "{selected_name}".')

    return model.modelgrid


def grid_definition_from_flopy(
    model_grid: Any,
    *,
    crs: str | None = None,
    xorigin: float | None = None,
    yorigin: float | None = None,
    angrot: float | None = None,
) -> GridDefinition:
    """
    Convert a FloPy StructuredGrid to GridDefinition.

    Explicit spatial arguments take precedence over values
    stored in the FloPy grid.
    """
    grid_type = _grid_type_name(model_grid)

    if grid_type != "structured":
        raise UnsupportedGridTypeError(
            f"Only structured DIS grids are currently supported; received {grid_type!r}."
        )

    required_attributes = (
        "nlay",
        "nrow",
        "ncol",
        "delr",
        "delc",
        "top",
        "botm",
    )

    missing = [
        attribute
        for attribute in required_attributes
        if not hasattr(
            model_grid,
            attribute,
        )
    ]

    if missing:
        raise GridLoadError(
            f"FloPy model grid is missing required attributes: {', '.join(missing)}"
        )

    loaded_crs = _crs_to_string(
        getattr(
            model_grid,
            "crs",
            None,
        )
    )

    loaded_idomain = getattr(
        model_grid,
        "idomain",
        None,
    )

    return GridDefinition(
        nlay=int(model_grid.nlay),
        nrow=int(model_grid.nrow),
        ncol=int(model_grid.ncol),
        delr=np.asarray(
            model_grid.delr,
            dtype=float,
        ),
        delc=np.asarray(
            model_grid.delc,
            dtype=float,
        ),
        top=np.asarray(
            model_grid.top,
            dtype=float,
        ),
        botm=np.asarray(
            model_grid.botm,
            dtype=float,
        ),
        idomain=(None if loaded_idomain is None else np.asarray(loaded_idomain)),
        xorigin=(
            float(xorigin)
            if xorigin is not None
            else _read_float_attribute(
                model_grid,
                names=(
                    "xoffset",
                    "xoff",
                ),
                default=0.0,
            )
        ),
        yorigin=(
            float(yorigin)
            if yorigin is not None
            else _read_float_attribute(
                model_grid,
                names=(
                    "yoffset",
                    "yoff",
                ),
                default=0.0,
            )
        ),
        angrot=(
            float(angrot)
            if angrot is not None
            else _read_float_attribute(
                model_grid,
                names=("angrot",),
                default=0.0,
            )
        ),
        crs=(crs.strip() if crs is not None else loaded_crs),
    )


def _grid_type_name(
    model_grid: Any,
) -> str:
    """Return a normalized FloPy grid-type name."""
    grid_type = getattr(
        model_grid,
        "grid_type",
        None,
    )

    if grid_type is not None:
        text = str(grid_type).strip().casefold()

        if "unstructured" in text:
            return "unstructured"

        if "vertex" in text:
            return "vertex"

        if "structured" in text:
            return "structured"

        return text

    class_name = type(model_grid).__name__.casefold()

    if "unstructuredgrid" in class_name:
        return "unstructured"

    if "vertexgrid" in class_name:
        return "vertex"

    if "structuredgrid" in class_name:
        return "structured"

    return class_name


def _read_float_attribute(
    obj: Any,
    *,
    names: tuple[str, ...],
    default: float,
) -> float:
    """Read the first available finite float attribute."""
    for name in names:
        if not hasattr(obj, name):
            continue

        value = getattr(obj, name)

        if value is None:
            continue

        try:
            converted = float(value)
        except (TypeError, ValueError):
            continue

        if np.isfinite(converted):
            return converted

    return default


def _crs_to_string(
    crs: Any,
) -> str | None:
    """Return a portable textual CRS representation."""
    if crs is None:
        return None

    to_string = getattr(
        crs,
        "to_string",
        None,
    )

    if callable(to_string):
        text = str(to_string()).strip()
    else:
        text = str(crs).strip()

    return text or None


def load_flopy_model_grid(
    path: str | Path,
    *,
    model_name: str | None = None,
):
    """Load and return the underlying FloPy model grid."""
    file_path = Path(path).expanduser()

    if not file_path.is_file():
        raise GridLoadError(f"Model file does not exist: {file_path}")

    if file_path.name.casefold() == "mfsim.nam":
        return _load_mf6_model_grid(
            file_path,
            model_name=model_name,
        )

    return _load_classic_model_grid(
        file_path,
        version=_classic_model_version(file_path),
    )
