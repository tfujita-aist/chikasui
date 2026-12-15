"""Pure coordinate operations for rotating a two-dimensional map view.

Positive angles rotate clockwise on a conventional X-right, Y-up map.
These operations never modify model coordinates or CRS metadata.
"""

from __future__ import annotations

import math

import numpy as np


def normalize_rotation_degrees(angle: float) -> float:
    """Normalize a finite clockwise angle into [0, 360)."""
    angle = float(angle)
    if not math.isfinite(angle):
        raise ValueError("Map rotation angle must be finite.")
    return angle % 360.0


def rotate_points(
    x: np.ndarray | float,
    y: np.ndarray | float,
    *,
    center_x: float,
    center_y: float,
    clockwise_degrees: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Rotate map coordinates clockwise about a fixed center.

    Accept scalars or broadcast-compatible arrays. Does not mutate inputs.
    """
    angle = normalize_rotation_degrees(clockwise_degrees)
    if not math.isfinite(center_x) or not math.isfinite(center_y):
        raise ValueError("Map rotation center must be finite.")
    theta = math.radians(angle)
    cos_theta = math.cos(theta)
    sin_theta = math.sin(theta)
    dx, dy = np.broadcast_arrays(
        np.asarray(x, dtype=float) - center_x,
        np.asarray(y, dtype=float) - center_y,
    )
    return (
        center_x + cos_theta * dx + sin_theta * dy,
        center_y - sin_theta * dx + cos_theta * dy,
    )


def unrotate_points(
    x: np.ndarray | float,
    y: np.ndarray | float,
    *,
    center_x: float,
    center_y: float,
    clockwise_degrees: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Map displayed coordinates back to original map coordinates."""
    return rotate_points(
        x,
        y,
        center_x=center_x,
        center_y=center_y,
        clockwise_degrees=-clockwise_degrees,
    )


def visible_unrotated_extent(
    extent: tuple[float, float, float, float],
    *,
    center_x: float,
    center_y: float,
    clockwise_degrees: float,
) -> tuple[float, float, float, float]:
    """Bounding box in source coordinates covering a rotated viewport.

    Extent order: xmin, xmax, ymin, ymax. Useful for XYZ tile selection.
    """
    xmin, xmax, ymin, ymax = extent
    if not all(math.isfinite(v) for v in extent):
        raise ValueError("Viewport extent must be finite.")
    if xmin == xmax or ymin == ymax:
        raise ValueError("Viewport extent must have nonzero width and height.")
    x, y = unrotate_points(
        np.array([xmin, xmin, xmax, xmax]),
        np.array([ymin, ymax, ymin, ymax]),
        center_x=center_x,
        center_y=center_y,
        clockwise_degrees=clockwise_degrees,
    )
    return float(x.min()), float(x.max()), float(y.min()), float(y.max())
