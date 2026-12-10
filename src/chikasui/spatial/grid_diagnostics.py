from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from chikasui.core.models import GridDefinition
from chikasui.spatial.transform import (
    GEOGRAPHIC_CRS,
    CoordinateTransformError,
    crs_display_name,
    transform_coordinates,
)

LOGGER = logging.getLogger("chikasui.spatial.grid")


@dataclass(frozen=True)
class GridDiagnosticReport:
    """Diagnostic values for one georeferenced model grid."""

    text: str
    maximum_vertex_difference: float | None


def build_grid_diagnostic_report(
    grid: GridDefinition,
    *,
    source_path: str | Path | None = None,
    flopy_grid: Any | None = None,
) -> GridDiagnosticReport:
    """Build a human-readable grid-coordinate report."""
    edge_x, edge_y = grid.edge_coordinates
    center_x, center_y = grid.center_coordinates

    lines = [
        "Model grid diagnostics",
        "----------------------",
        f"Source: {source_path or 'unknown'}",
        (f"Shape: {grid.nlay} layer(s), {grid.nrow} row(s), {grid.ncol} column(s)"),
        f"Width: {grid.width:.15g}",
        f"Height: {grid.height:.15g}",
        (f"Origin: X={grid.xorigin:.15g}, Y={grid.yorigin:.15g}"),
        f"Rotation: {grid.angrot:.15g} degrees",
        f"CRS: {crs_display_name(grid.crs)}",
        "",
        "World corners:",
    ]

    corner_names = (
        "lower-left",
        "lower-right",
        "upper-right",
        "upper-left",
    )

    for name, (x, y) in zip(
        corner_names,
        grid.corners,
        strict=True,
    ):
        lines.append(f"  {name}: X={x:.15g}, Y={y:.15g}")

    lines.extend(
        [
            "",
            (
                "Extent: "
                f"X=[{edge_x.min():.15g}, "
                f"{edge_x.max():.15g}], "
                f"Y=[{edge_y.min():.15g}, "
                f"{edge_y.max():.15g}]"
            ),
            "",
            "Selected cell centers:",
        ]
    )

    cells = (
        (0, 0),
        (0, grid.ncol - 1),
        (grid.nrow - 1, 0),
        (
            grid.nrow - 1,
            grid.ncol - 1,
        ),
        (
            grid.nrow // 2,
            grid.ncol // 2,
        ),
    )

    for row, column in cells:
        lines.append(
            f"  row={row}, column={column}: "
            f"X={center_x[row, column]:.15g}, "
            f"Y={center_y[row, column]:.15g}"
        )

    maximum_difference = None

    if flopy_grid is not None:
        maximum_difference = _append_flopy_comparison(
            lines,
            grid=grid,
            flopy_grid=flopy_grid,
        )

    _append_geographic_corners(
        lines,
        grid,
    )

    _append_origin_rotation_candidates(
        lines,
        grid,
    )

    text = "\n".join(lines)

    LOGGER.info("%s", text)

    return GridDiagnosticReport(
        text=text,
        maximum_vertex_difference=(maximum_difference),
    )


def _append_flopy_comparison(
    lines: list[str],
    *,
    grid: GridDefinition,
    flopy_grid: Any,
) -> float | None:
    """Compare Chikasui edge coordinates with FloPy vertices."""
    flopy_x = np.asarray(
        flopy_grid.xvertices,
        dtype=float,
    )
    flopy_y = np.asarray(
        flopy_grid.yvertices,
        dtype=float,
    )

    chikasui_x, chikasui_y = grid.edge_coordinates

    lines.extend(
        [
            "",
            "FloPy comparison:",
            (f"  FloPy edge shape: X={flopy_x.shape}, Y={flopy_y.shape}"),
            (f"  Chikasui edge shape: X={chikasui_x.shape}, Y={chikasui_y.shape}"),
        ]
    )

    if flopy_x.shape != chikasui_x.shape or flopy_y.shape != chikasui_y.shape:
        lines.append("  Result: shape mismatch")
        return None

    x_difference = np.abs(flopy_x - chikasui_x)
    y_difference = np.abs(flopy_y - chikasui_y)

    maximum = float(
        max(
            x_difference.max(),
            y_difference.max(),
        )
    )

    lines.extend(
        [
            (f"  Maximum X difference: {x_difference.max():.15g}"),
            (f"  Maximum Y difference: {y_difference.max():.15g}"),
            ("  Result: " + ("coordinates agree" if maximum <= 1.0e-6 else "coordinates differ")),
        ]
    )

    return maximum


def _append_geographic_corners(
    lines: list[str],
    grid: GridDefinition,
) -> None:
    if grid.crs is None:
        return

    corner_array = np.asarray(
        grid.corners,
        dtype=float,
    )

    try:
        longitude, latitude = transform_coordinates(
            corner_array[:, 0],
            corner_array[:, 1],
            source_crs=grid.crs,
            target_crs=GEOGRAPHIC_CRS,
        )
    except CoordinateTransformError as exc:
        lines.extend(
            [
                "",
                (f"Geographic corner conversion failed: {exc}"),
            ]
        )
        return

    lines.extend(
        [
            "",
            "Geographic corners (longitude, latitude):",
        ]
    )

    for name, lon, lat in zip(
        (
            "lower-left",
            "lower-right",
            "upper-right",
            "upper-left",
        ),
        longitude,
        latitude,
        strict=True,
    ):
        lines.append(f"  {name}: {float(lon):.9f}, {float(lat):.9f}")


def _append_origin_rotation_candidates(
    lines: list[str],
    grid: GridDefinition,
) -> None:
    """Report geographic centers for common origin/rotation interpretations."""
    if grid.crs is None:
        return

    local_x = grid.x_centers_local[grid.ncol // 2]
    local_y = grid.y_centers_local[grid.nrow // 2]

    candidates = (
        (
            "current",
            grid.xorigin,
            grid.yorigin,
            grid.angrot,
        ),
        (
            "opposite rotation",
            grid.xorigin,
            grid.yorigin,
            -grid.angrot,
        ),
        (
            "swapped origin",
            grid.yorigin,
            grid.xorigin,
            grid.angrot,
        ),
        (
            "swapped origin and opposite rotation",
            grid.yorigin,
            grid.xorigin,
            -grid.angrot,
        ),
    )

    lines.extend(
        [
            "",
            "Georeference interpretation candidates:",
        ]
    )

    for (
        name,
        xorigin,
        yorigin,
        rotation,
    ) in candidates:
        angle = np.deg2rad(rotation)
        cosine = np.cos(angle)
        sine = np.sin(angle)

        world_x = xorigin + local_x * cosine - local_y * sine
        world_y = yorigin + local_x * sine + local_y * cosine

        try:
            longitude, latitude = transform_coordinates(
                world_x,
                world_y,
                source_crs=grid.crs,
                target_crs=GEOGRAPHIC_CRS,
            )
        except CoordinateTransformError as exc:
            lines.append(f"  {name}: failed: {exc}")
            continue

        lines.append(
            f"  {name}: "
            f"origin=({xorigin:.15g}, "
            f"{yorigin:.15g}), "
            f"rotation={rotation:.15g}, "
            f"center longitude="
            f"{float(longitude):.9f}, "
            f"latitude="
            f"{float(latitude):.9f}"
        )
