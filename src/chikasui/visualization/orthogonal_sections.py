"""Orthogonal MODFLOW sections in local horizontal-distance/elevation coordinates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from chikasui.core.models import GridDefinition


@dataclass(frozen=True)
class SectionGeometry:
    polygons: np.ndarray
    values: np.ndarray
    extent: tuple[float, float, float, float]
    plane: str
    index: int


def extract_section(
    grid: GridDefinition, values: np.ndarray, plane: str, index: int
) -> SectionGeometry:
    """Build 4-vertex cells for a row (XZ) or column (YZ) section.

    The horizontal coordinate is distance along the section, not world X/Y.
    Inactive cells and nonfinite result values are masked.
    """
    data = np.asarray(values, dtype=float)
    if data.shape != (grid.nlay, grid.nrow, grid.ncol):
        raise ValueError("Section result shape must match (nlay, nrow, ncol).")
    if plane == "front":
        if not 0 <= index < grid.nrow:
            raise IndexError("Section row out of range.")
        edges = grid.x_edges_local
        cells = ((lay, index, col, col) for lay in range(grid.nlay) for col in range(grid.ncol))
    elif plane == "side":
        if not 0 <= index < grid.ncol:
            raise IndexError("Section column out of range.")
        edges = np.concatenate(([0.0], np.cumsum(grid.delc)))
        cells = ((lay, row, index, row) for lay in range(grid.nlay) for row in range(grid.nrow))
    else:
        raise ValueError("Section plane must be front or side.")
    polygons = []
    scalar_values = []
    for layer, row, column, horizontal_index in cells:
        top = float(grid.top[row, column] if layer == 0 else grid.botm[layer - 1, row, column])
        bottom = float(grid.botm[layer, row, column])
        if not np.isfinite([top, bottom]).all() or top < bottom:
            raise ValueError("Invalid section cell top/bottom elevation.")
        left, right = float(edges[horizontal_index]), float(edges[horizontal_index + 1])
        polygons.append(((left, bottom), (right, bottom), (right, top), (left, top)))
        value = data[layer, row, column]
        if grid.idomain is not None and grid.idomain[layer, row, column] <= 0:
            value = np.nan
        scalar_values.append(value)
    poly_array = np.asarray(polygons, dtype=float).reshape(-1, 4, 2)
    value_array = np.asarray(scalar_values, dtype=float)
    return SectionGeometry(
        polygons=poly_array,
        values=value_array,
        extent=(
            float(edges[0]),
            float(edges[-1]),
            float(poly_array[:, :, 1].min()),
            float(poly_array[:, :, 1].max()),
        ),
        plane=plane,
        index=index,
    )
