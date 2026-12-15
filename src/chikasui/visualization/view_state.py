"""Shared state definitions for 2D and 3D views."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum


class ViewMode(StrEnum):
    TWO_D = "2d"
    THREE_D = "3d"


class ViewPlane(StrEnum):
    TOP = "top"
    FRONT = "front"
    SIDE = "side"
    SECTION = "section"


@dataclass(frozen=True)
class MapViewState:
    """Axis limits in the current 2D display coordinates."""

    xmin: float
    xmax: float
    ymin: float
    ymax: float

    def validate(self) -> None:
        values = (self.xmin, self.xmax, self.ymin, self.ymax)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Map viewport limits must be finite.")
        if self.xmin == self.xmax:
            raise ValueError("Map viewport X limits must differ.")
        if self.ymin == self.ymax:
            raise ValueError("Map viewport Y limits must differ.")


@dataclass(frozen=True)
class Quaternion:
    """Unit quaternion representing camera orientation."""

    w: float = 1.0
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0

    def normalized(self) -> Quaternion:
        values = (self.w, self.x, self.y, self.z)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("Quaternion components must be finite.")
        magnitude = math.hypot(*values)
        if magnitude == 0.0:
            raise ValueError("Quaternion magnitude must be nonzero.")
        return Quaternion(
            w=self.w / magnitude,
            x=self.x / magnitude,
            y=self.y / magnitude,
            z=self.z / magnitude,
        )

    def validate(self) -> None:
        self.normalized()
        magnitude = math.hypot(self.w, self.x, self.y, self.z)
        if not math.isclose(magnitude, 1.0, rel_tol=1.0e-9, abs_tol=1.0e-9):
            raise ValueError("Camera orientation must be a unit quaternion.")


@dataclass(frozen=True)
class View2DState:
    """Orientation and viewport of a 2D view."""

    plane: ViewPlane = ViewPlane.TOP
    rotation_degrees: float = 0.0
    viewport: MapViewState | None = None

    def validate(self) -> None:
        if not isinstance(self.plane, ViewPlane):
            raise TypeError("Invalid 2D view plane.")
        if not math.isfinite(self.rotation_degrees):
            raise ValueError("2D rotation angle must be finite.")
        if self.viewport is not None:
            self.viewport.validate()


@dataclass(frozen=True)
class View3DState:
    """Camera state for a future 3D renderer."""

    camera_position: tuple[float, float, float] = (1.0, 1.0, 1.0)
    camera_target: tuple[float, float, float] = (0.0, 0.0, 0.0)
    orientation: Quaternion = field(default_factory=Quaternion)
    parallel_projection: bool = True

    def validate(self) -> None:
        coordinates = (*self.camera_position, *self.camera_target)
        if not all(math.isfinite(value) for value in coordinates):
            raise ValueError("3D camera coordinates must be finite.")
        if self.camera_position == self.camera_target:
            raise ValueError("Camera position and target must differ.")
        self.orientation.validate()


@dataclass(frozen=True)
class ViewState:
    """Independent 2D and 3D view states."""

    mode: ViewMode = ViewMode.TWO_D
    view_2d: View2DState = field(default_factory=View2DState)
    view_3d: View3DState = field(default_factory=View3DState)

    def validate(self) -> None:
        if not isinstance(self.mode, ViewMode):
            raise TypeError("Invalid view mode.")
        self.view_2d.validate()
        self.view_3d.validate()
