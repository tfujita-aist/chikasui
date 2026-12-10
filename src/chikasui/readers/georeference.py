from __future__ import annotations

import math
import shlex
from dataclasses import dataclass
from pathlib import Path

from pyproj import CRS
from pyproj.exceptions import CRSError

from chikasui.core.models import GridDefinition


class GeoreferenceLoadError(ValueError):
    """Raised when a georeference file cannot be loaded."""


@dataclass(frozen=True)
class VisualModflowGeoreference:
    """Spatial-reference values read from Visual MODFLOW files."""

    mfw_path: Path
    xorigin: float
    yorigin: float
    zorigin: float
    rotation: float
    prj_path: Path | None
    crs_wkt: str | None

    @property
    def crs(self) -> str | None:
        """Return the horizontal CRS definition used for transformation."""
        if self.crs_wkt is None:
            return None

        parsed = CRS.from_wkt(self.crs_wkt)
        horizontal = parsed.to_2d()
        authority = horizontal.to_authority()

        if authority is not None:
            name, code = authority
            return f"{name}:{code}"

        return horizontal.to_wkt()

    @property
    def crs_display_name(self) -> str:
        """Return a concise human-readable horizontal CRS name."""
        if self.crs_wkt is None:
            return "Not defined"

        parsed = CRS.from_wkt(self.crs_wkt)
        horizontal = parsed.to_2d()
        authority = horizontal.to_authority()

        if authority is not None:
            name, code = authority
            return f"{name}:{code}"

        return horizontal.name

    def apply_to_grid(
        self,
        grid: GridDefinition,
    ) -> GridDefinition:
        """Convert MFW values to Chikasui grid-frame coordinates."""
        rotation = 90.0 - self.rotation
        angle = math.radians(rotation)

        xorigin = self.xorigin + grid.height * math.sin(angle)
        yorigin = self.yorigin - grid.height * math.cos(angle)

        return grid.with_spatial_reference(
            xorigin=xorigin,
            yorigin=yorigin,
            angrot=rotation,
            crs=self.crs,
        )


def load_visual_modflow_georeference(
    path: str | Path,
) -> VisualModflowGeoreference:
    """Read ORIG, ROTZ, and PRJ_FILE from a Visual MODFLOW MFW file."""
    mfw_path = Path(path).expanduser()

    if not mfw_path.is_file():
        raise GeoreferenceLoadError(f"MFW file does not exist: {mfw_path}")

    try:
        lines = mfw_path.read_text(encoding="utf-8-sig").splitlines()
    except UnicodeDecodeError:
        try:
            lines = mfw_path.read_text(encoding="cp932").splitlines()
        except (OSError, UnicodeDecodeError) as exc:
            raise GeoreferenceLoadError(f"Could not read MFW file: {mfw_path}") from exc
    except OSError as exc:
        raise GeoreferenceLoadError(f"Could not read MFW file: {mfw_path}") from exc

    origin: (
        tuple[
            float,
            float,
            float,
        ]
        | None
    ) = None
    rotation: float | None = None
    prj_name: str | None = None

    for line_number, raw_line in enumerate(
        lines,
        start=1,
    ):
        line = raw_line.strip()

        if not line:
            continue

        try:
            parts = shlex.split(
                line,
                posix=True,
            )
        except ValueError as exc:
            raise GeoreferenceLoadError(f"Invalid MFW syntax on line {line_number}.") from exc

        if not parts:
            continue

        keyword = parts[0].casefold()

        if keyword == "orig":
            if len(parts) != 4:
                raise GeoreferenceLoadError("ORIG must contain X, Y, and Z values.")

            origin = (
                _parse_finite_float(
                    parts[1],
                    field_name="ORIG X",
                ),
                _parse_finite_float(
                    parts[2],
                    field_name="ORIG Y",
                ),
                _parse_finite_float(
                    parts[3],
                    field_name="ORIG Z",
                ),
            )

        elif keyword == "rotz":
            if len(parts) != 2:
                raise GeoreferenceLoadError("ROTZ must contain one angle.")

            rotation = _parse_finite_float(
                parts[1],
                field_name="ROTZ",
            )

        elif keyword == "prj_file":
            if len(parts) != 2:
                raise GeoreferenceLoadError("PRJ_FILE must contain one file name.")

            prj_name = parts[1]

    if origin is None:
        raise GeoreferenceLoadError("MFW file does not contain ORIG.")

    if rotation is None:
        raise GeoreferenceLoadError("MFW file does not contain ROTZ.")

    prj_path: Path | None = None
    crs_wkt: str | None = None

    if prj_name:
        prj_path = (mfw_path.parent / prj_name).resolve()

        if not prj_path.is_file():
            raise GeoreferenceLoadError(f"PRJ file does not exist: {prj_path}")

        try:
            crs_wkt = prj_path.read_text(encoding="utf-8-sig").strip()
        except UnicodeDecodeError:
            try:
                crs_wkt = prj_path.read_text(encoding="cp932").strip()
            except (
                OSError,
                UnicodeDecodeError,
            ) as exc:
                raise GeoreferenceLoadError(f"Could not read PRJ file: {prj_path}") from exc
        except OSError as exc:
            raise GeoreferenceLoadError(f"Could not read PRJ file: {prj_path}") from exc

        if not crs_wkt:
            raise GeoreferenceLoadError(f"PRJ file is empty: {prj_path}")

        try:
            CRS.from_wkt(crs_wkt)
        except CRSError as exc:
            raise GeoreferenceLoadError(
                f"PRJ file does not contain a valid CRS: {prj_path}"
            ) from exc

    return VisualModflowGeoreference(
        mfw_path=mfw_path.resolve(),
        xorigin=origin[0],
        yorigin=origin[1],
        zorigin=origin[2],
        rotation=rotation,
        prj_path=prj_path,
        crs_wkt=crs_wkt,
    )


def _parse_finite_float(
    text: str,
    *,
    field_name: str,
) -> float:
    try:
        value = float(text)
    except ValueError as exc:
        raise GeoreferenceLoadError(f"{field_name} must be a number.") from exc

    if not math.isfinite(value):
        raise GeoreferenceLoadError(f"{field_name} must be finite.")

    return value
