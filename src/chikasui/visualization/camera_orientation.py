"""Camera azimuth, elevation and roll for the 3D model view.

Azimuth is measured counterclockwise from +X toward +Y, describing the
position of the camera relative to its target. Elevation is above XY.
Roll is measured about the target-to-camera axis. Angles are in degrees.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CameraAngles:
    azimuth: float
    elevation: float
    roll: float

    def validate(self) -> None:
        if not all(math.isfinite(v) for v in (self.azimuth, self.elevation, self.roll)):
            raise ValueError("Camera angles must be finite.")
        if not -90.0 <= self.elevation <= 90.0:
            raise ValueError("Camera elevation must be between -90 and 90 degrees.")


def _basis(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    world_up = np.array((0.0, 0.0, 1.0))
    if abs(float(np.dot(normal, world_up))) > 0.999999:
        world_up = np.array((0.0, 1.0, 0.0))
    right = np.cross(world_up, normal)
    right /= np.linalg.norm(right)
    up = np.cross(normal, right)
    return right, up


def camera_vectors(
    angles: CameraAngles,
    target: tuple[float, float, float],
    distance: float,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Return camera position and view-up vector for a given target."""
    angles.validate()
    if not math.isfinite(distance) or distance <= 0:
        raise ValueError("Camera distance must be positive and finite.")
    target_array = np.asarray(target, dtype=float)
    if target_array.shape != (3,) or not np.isfinite(target_array).all():
        raise ValueError("Camera target must contain three finite coordinates.")
    az = math.radians(angles.azimuth)
    el = math.radians(angles.elevation)
    normal = np.array((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
    right, up0 = _basis(normal)
    roll = math.radians(angles.roll)
    up = math.cos(roll) * up0 + math.sin(roll) * right
    position = target_array + distance * normal
    return tuple(float(v) for v in position), tuple(float(v) for v in up)


def angles_from_camera(
    position: tuple[float, float, float],
    target: tuple[float, float, float],
    view_up: tuple[float, float, float],
) -> CameraAngles:
    """Derive display angles from the live VTK camera vectors."""
    position_array = np.asarray(position, dtype=float)
    target_array = np.asarray(target, dtype=float)
    up_array = np.asarray(view_up, dtype=float)
    if any(
        a.shape != (3,) or not np.isfinite(a).all()
        for a in (position_array, target_array, up_array)
    ):
        raise ValueError("Camera vectors must contain three finite coordinates.")
    normal = position_array - target_array
    distance = float(np.linalg.norm(normal))
    if distance <= 0:
        raise ValueError("Camera position and target must differ.")
    normal /= distance
    az = math.degrees(math.atan2(float(normal[1]), float(normal[0]))) % 360.0
    el = math.degrees(math.asin(float(np.clip(normal[2], -1.0, 1.0))))
    right, up0 = _basis(normal)
    up_projected = up_array - np.dot(up_array, normal) * normal
    magnitude = np.linalg.norm(up_projected)
    if magnitude <= 1e-12:
        raise ValueError("Camera up vector cannot be parallel to the viewing axis.")
    up_projected /= magnitude
    roll = math.degrees(
        math.atan2(float(np.dot(up_projected, right)), float(np.dot(up_projected, up0)))
    )
    return CameraAngles(az, el, roll)
