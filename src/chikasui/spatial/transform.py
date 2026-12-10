from __future__ import annotations

from typing import TypeAlias

import numpy as np
from pyproj import CRS, Transformer
from pyproj.exceptions import CRSError, ProjError

from chikasui.core.models import GridDefinition

CoordinateValue: TypeAlias = float | np.ndarray

WEB_MERCATOR_CRS = "EPSG:3857"
GEOGRAPHIC_CRS = "EPSG:4326"


class CoordinateTransformError(ValueError):
    """Raised when a CRS or coordinate transformation is invalid."""


def normalize_crs(
    crs: str,
) -> str:
    """Validate a CRS and return a portable textual representation."""
    text = crs.strip()

    if not text:
        raise CoordinateTransformError("CRS must not be empty.")

    try:
        parsed = CRS.from_user_input(text)
    except CRSError as exc:
        raise CoordinateTransformError(f"Invalid CRS: {crs}") from exc

    authority = parsed.to_authority()

    if authority is not None:
        authority_name, authority_code = authority
        return f"{authority_name}:{authority_code}"

    normalized = parsed.to_string().strip()

    if not normalized:
        raise CoordinateTransformError(f"Could not normalize CRS: {crs}")

    return normalized


def create_transformer(
    source_crs: str,
    target_crs: str,
) -> Transformer:
    """Create an X/Y-order coordinate transformer."""
    normalized_source = normalize_crs(source_crs)
    normalized_target = normalize_crs(target_crs)

    try:
        return Transformer.from_crs(
            normalized_source,
            normalized_target,
            always_xy=True,
        )
    except (CRSError, ProjError) as exc:
        raise CoordinateTransformError(
            "Could not create coordinate "
            f"transformation from "
            f"{normalized_source} to "
            f"{normalized_target}."
        ) from exc


def transform_coordinates(
    x: CoordinateValue,
    y: CoordinateValue,
    *,
    source_crs: str,
    target_crs: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Transform scalar or array coordinates using X/Y axis order."""
    x_values = np.asarray(
        x,
        dtype=float,
    )
    y_values = np.asarray(
        y,
        dtype=float,
    )

    try:
        broadcast_x, broadcast_y = np.broadcast_arrays(
            x_values,
            y_values,
        )
    except ValueError as exc:
        raise CoordinateTransformError(
            "X and Y coordinates cannot be broadcast to a common shape."
        ) from exc

    if np.any(~np.isfinite(broadcast_x)):
        raise CoordinateTransformError("X coordinates must be finite.")

    if np.any(~np.isfinite(broadcast_y)):
        raise CoordinateTransformError("Y coordinates must be finite.")

    transformer = create_transformer(
        source_crs,
        target_crs,
    )

    try:
        transformed_x, transformed_y = transformer.transform(
            broadcast_x,
            broadcast_y,
            errcheck=True,
        )
    except ProjError as exc:
        raise CoordinateTransformError("Coordinate transformation failed.") from exc

    result_x = np.asarray(
        transformed_x,
        dtype=float,
    )
    result_y = np.asarray(
        transformed_y,
        dtype=float,
    )

    if np.any(~np.isfinite(result_x)) or np.any(~np.isfinite(result_y)):
        raise CoordinateTransformError("Coordinate transformation produced non-finite values.")

    return result_x, result_y


def transform_grid_edges(
    grid: GridDefinition,
    *,
    target_crs: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Transform model-grid cell edges to another CRS."""
    source_crs = _require_grid_crs(grid)
    edge_x, edge_y = grid.edge_coordinates

    return transform_coordinates(
        edge_x,
        edge_y,
        source_crs=source_crs,
        target_crs=target_crs,
    )


def transform_grid_centers(
    grid: GridDefinition,
    *,
    target_crs: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Transform model-grid cell centers to another CRS."""
    source_crs = _require_grid_crs(grid)
    center_x, center_y = grid.center_coordinates

    return transform_coordinates(
        center_x,
        center_y,
        source_crs=source_crs,
        target_crs=target_crs,
    )


def transform_grid_extent(
    grid: GridDefinition,
    *,
    target_crs: str,
    densify_points: int = 21,
) -> tuple[
    float,
    float,
    float,
    float,
]:
    """
    Transform the grid's axis-aligned world bounds.

    The result order is xmin, xmax, ymin, ymax.
    Bounds are densified before transformation so curved
    projected edges are represented more safely.
    """
    if densify_points < 0:
        raise ValueError("densify_points must not be negative.")

    source_crs = _require_grid_crs(grid)
    transformer = create_transformer(
        source_crs,
        target_crs,
    )

    xmin, xmax, ymin, ymax = grid.extent

    try:
        (
            transformed_xmin,
            transformed_ymin,
            transformed_xmax,
            transformed_ymax,
        ) = transformer.transform_bounds(
            xmin,
            ymin,
            xmax,
            ymax,
            densify_pts=densify_points,
            errcheck=True,
        )
    except ProjError as exc:
        raise CoordinateTransformError("Grid-extent transformation failed.") from exc

    result = (
        float(transformed_xmin),
        float(transformed_xmax),
        float(transformed_ymin),
        float(transformed_ymax),
    )

    if not all(np.isfinite(value) for value in result):
        raise CoordinateTransformError("Grid-extent transformation produced non-finite values.")

    return result


def _require_grid_crs(
    grid: GridDefinition,
) -> str:
    """Return a validated grid CRS or raise a clear error."""
    if grid.crs is None:
        raise CoordinateTransformError("The model grid does not have a CRS.")

    return normalize_crs(grid.crs)


def crs_display_name(
    crs: str | None,
) -> str:
    """Return a concise display name for a CRS definition."""
    if crs is None:
        return "Not defined"

    try:
        parsed = CRS.from_user_input(crs)
    except CRSError:
        return crs

    horizontal = parsed.to_2d()
    authority = horizontal.to_authority()

    if authority is not None:
        name, code = authority
        return f"{name}:{code}"

    return horizontal.name
