from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np


@dataclass(frozen=True)
class ResultMetadata:
    path: Path
    kind: str
    label: str
    times: tuple[float, ...]
    shape: tuple[int, ...] | None = None
    precision: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


class ArrayResult(Protocol):
    metadata: ResultMetadata

    def get_array(self, time: float | None = None) -> np.ndarray: ...

    def close(self) -> None: ...


@dataclass
class GridDefinition:
    """Georeferenced structured MODFLOW grid."""

    nlay: int
    nrow: int
    ncol: int
    delr: np.ndarray
    delc: np.ndarray
    top: np.ndarray
    botm: np.ndarray
    idomain: np.ndarray | None = None
    xorigin: float = 0.0
    yorigin: float = 0.0
    angrot: float = 0.0
    crs: str | None = None

    def __post_init__(self) -> None:
        self.delr = np.asarray(
            self.delr,
            dtype=float,
        )
        self.delc = np.asarray(
            self.delc,
            dtype=float,
        )
        self.top = np.asarray(
            self.top,
            dtype=float,
        )
        self.botm = np.asarray(
            self.botm,
            dtype=float,
        )

        if self.idomain is not None:
            self.idomain = np.asarray(
                self.idomain,
            )

        self.validate()

    def validate(self) -> None:
        """Validate structured-grid dimensions and geometry."""
        if self.nlay <= 0:
            raise ValueError("nlay must be greater than zero.")

        if self.nrow <= 0:
            raise ValueError("nrow must be greater than zero.")

        if self.ncol <= 0:
            raise ValueError("ncol must be greater than zero.")

        if self.delr.shape != (self.ncol,):
            raise ValueError("delr shape must equal (ncol,).")

        if self.delc.shape != (self.nrow,):
            raise ValueError("delc shape must equal (nrow,).")

        if np.any(~np.isfinite(self.delr)):
            raise ValueError("delr must contain finite values.")

        if np.any(~np.isfinite(self.delc)):
            raise ValueError("delc must contain finite values.")

        if np.any(self.delr <= 0.0):
            raise ValueError("delr values must be greater than zero.")

        if np.any(self.delc <= 0.0):
            raise ValueError("delc values must be greater than zero.")

        if self.top.shape != (
            self.nrow,
            self.ncol,
        ):
            raise ValueError("top shape must equal (nrow, ncol).")

        if self.botm.shape != (
            self.nlay,
            self.nrow,
            self.ncol,
        ):
            raise ValueError("botm shape must equal (nlay, nrow, ncol).")

        if self.idomain is not None and self.idomain.shape != (
            self.nlay,
            self.nrow,
            self.ncol,
        ):
            raise ValueError("idomain shape must equal (nlay, nrow, ncol).")

        spatial_values = (
            self.xorigin,
            self.yorigin,
            self.angrot,
        )

        if not all(math.isfinite(value) for value in spatial_values):
            raise ValueError("Grid origin and rotation must be finite.")

        if self.crs is not None and not self.crs.strip():
            raise ValueError("crs must be None or a non-empty string.")

    @property
    def width(self) -> float:
        """Return total unrotated grid width."""
        return float(np.sum(self.delr))

    @property
    def height(self) -> float:
        """Return total unrotated grid height."""
        return float(np.sum(self.delc))

    @property
    def x_edges_local(self) -> np.ndarray:
        """Return unrotated X cell-edge coordinates."""
        return np.concatenate(
            (
                np.array([0.0]),
                np.cumsum(self.delr),
            )
        )

    @property
    def y_edges_local(self) -> np.ndarray:
        """
        Return unrotated Y edges in array-row order.

        The first value is the upper grid edge because
        MODFLOW row zero is the uppermost row.
        """
        return self.height - np.concatenate(
            (
                np.array([0.0]),
                np.cumsum(self.delc),
            )
        )

    @property
    def x_centers_local(self) -> np.ndarray:
        """Return unrotated X cell-center coordinates."""
        edges = self.x_edges_local

        return (edges[:-1] + edges[1:]) / 2.0

    @property
    def y_centers_local(self) -> np.ndarray:
        """Return unrotated Y centers in array-row order."""
        edges = self.y_edges_local

        return (edges[:-1] + edges[1:]) / 2.0

    @property
    def edge_coordinates(
        self,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Return world-coordinate cell-edge arrays.

        Both arrays have shape
        (nrow + 1, ncol + 1).
        """
        local_x, local_y = np.meshgrid(
            self.x_edges_local,
            self.y_edges_local,
        )

        world_x, world_y = self.local_to_world(
            local_x,
            local_y,
        )

        return (
            np.asarray(
                world_x,
                dtype=float,
            ),
            np.asarray(
                world_y,
                dtype=float,
            ),
        )

    @property
    def center_coordinates(
        self,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Return world-coordinate cell-center arrays.

        Both arrays have shape (nrow, ncol).
        """
        local_x, local_y = np.meshgrid(
            self.x_centers_local,
            self.y_centers_local,
        )

        world_x, world_y = self.local_to_world(
            local_x,
            local_y,
        )

        return (
            np.asarray(
                world_x,
                dtype=float,
            ),
            np.asarray(
                world_y,
                dtype=float,
            ),
        )

    def validate_array_shape(
        self,
        values: np.ndarray,
    ) -> None:
        """Validate a two-dimensional array against the grid."""
        array = np.asarray(values)

        expected_shape = (
            self.nrow,
            self.ncol,
        )

        if array.shape != expected_shape:
            raise ValueError(
                "Array shape does not match model grid: "
                f"expected {expected_shape}, "
                f"received {array.shape}."
            )

    def with_spatial_reference(
        self,
        *,
        xorigin: float,
        yorigin: float,
        angrot: float,
        crs: str | None,
    ) -> GridDefinition:
        """Return a copy with updated spatial-reference values."""
        normalized_crs = crs.strip() if crs is not None else None

        if normalized_crs == "":
            normalized_crs = None

        return GridDefinition(
            nlay=self.nlay,
            nrow=self.nrow,
            ncol=self.ncol,
            delr=self.delr.copy(),
            delc=self.delc.copy(),
            top=self.top.copy(),
            botm=self.botm.copy(),
            idomain=(None if self.idomain is None else self.idomain.copy()),
            xorigin=xorigin,
            yorigin=yorigin,
            angrot=angrot,
            crs=normalized_crs,
        )

    def local_to_world(
        self,
        x: float | np.ndarray,
        y: float | np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Rotate local coordinates and add the grid origin."""
        local_x = np.asarray(
            x,
            dtype=float,
        )
        local_y = np.asarray(
            y,
            dtype=float,
        )

        angle = math.radians(self.angrot)
        cosine = math.cos(angle)
        sine = math.sin(angle)

        world_x = self.xorigin + local_x * cosine - local_y * sine
        world_y = self.yorigin + local_x * sine + local_y * cosine

        return world_x, world_y

    def world_to_local(
        self,
        x: float | np.ndarray,
        y: float | np.ndarray,
    ) -> tuple[
        float | np.ndarray,
        float | np.ndarray,
    ]:
        """Convert world coordinates to unrotated model coordinates."""
        world_x = np.asarray(
            x,
            dtype=float,
        )
        world_y = np.asarray(
            y,
            dtype=float,
        )

        angle = np.deg2rad(self.angrot)
        cosine = np.cos(angle)
        sine = np.sin(angle)

        delta_x = world_x - self.xorigin
        delta_y = world_y - self.yorigin

        local_x = delta_x * cosine + delta_y * sine
        local_y = -delta_x * sine + delta_y * cosine

        if local_x.ndim == 0:
            return (
                float(local_x),
                float(local_y),
            )

        return local_x, local_y

    def cell_at_world_coordinate(
        self,
        x: float,
        y: float,
    ) -> tuple[int, int] | None:
        """Return zero-based row and column containing a world point."""
        local_x, local_y = self.world_to_local(
            x,
            y,
        )

        width = self.width
        height = self.height

        if local_x < 0.0 or local_x >= width or local_y < 0.0 or local_y >= height:
            return None

        column = int(
            np.searchsorted(
                self.x_edges_local,
                local_x,
                side="right",
            )
            - 1
        )

        distance_from_top = height - local_y

        row = int(
            np.searchsorted(
                np.concatenate(
                    (
                        np.array([0.0]),
                        np.cumsum(self.delc),
                    )
                ),
                distance_from_top,
                side="right",
            )
            - 1
        )

        if row < 0 or row >= self.nrow or column < 0 or column >= self.ncol:
            return None

        return row, column

    def cell_edge_coordinates(
        self,
        row: int,
        column: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return one cell's closed world-coordinate polygon."""
        if row < 0 or row >= self.nrow:
            raise IndexError(f"Row index is out of range: {row}")

        if column < 0 or column >= self.ncol:
            raise IndexError(f"Column index is out of range: {column}")

        edge_x, edge_y = self.edge_coordinates

        polygon_x = np.array(
            [
                edge_x[row, column],
                edge_x[row, column + 1],
                edge_x[row + 1, column + 1],
                edge_x[row + 1, column],
                edge_x[row, column],
            ],
            dtype=float,
        )
        polygon_y = np.array(
            [
                edge_y[row, column],
                edge_y[row, column + 1],
                edge_y[row + 1, column + 1],
                edge_y[row + 1, column],
                edge_y[row, column],
            ],
            dtype=float,
        )

        return polygon_x, polygon_y

    def cell_center(
        self,
        row: int,
        column: int,
    ) -> tuple[float, float]:
        """Return the world coordinate of one cell center."""
        self._validate_cell_index(
            row,
            column,
        )

        local_x = self.x_centers_local[column]
        local_y = self.y_centers_local[row]

        world_x, world_y = self.local_to_world(
            local_x,
            local_y,
        )

        return (
            float(world_x),
            float(world_y),
        )

    def cell_vertices(
        self,
        row: int,
        column: int,
    ) -> tuple[
        tuple[float, float],
        ...,
    ]:
        """Return four world-coordinate cell vertices."""
        self._validate_cell_index(
            row,
            column,
        )

        x_edges = self.x_edges_local
        y_edges = self.y_edges_local

        left = x_edges[column]
        right = x_edges[column + 1]
        top = y_edges[row]
        bottom = y_edges[row + 1]

        local_vertices = (
            (left, bottom),
            (right, bottom),
            (right, top),
            (left, top),
        )

        return tuple(
            (
                float(world_x),
                float(world_y),
            )
            for world_x, world_y in (
                self.local_to_world(
                    local_x,
                    local_y,
                )
                for local_x, local_y in local_vertices
            )
        )

    def row_column_from_world(
        self,
        x: float,
        y: float,
    ) -> tuple[int, int] | None:
        """
        Return the row and column containing a world coordinate.

        Coordinates outside the grid return None.
        """
        local_x_array, local_y_array = self.world_to_local(
            x,
            y,
        )

        local_x = float(local_x_array)
        local_y = float(local_y_array)

        tolerance = 1.0e-12

        if (
            local_x < -tolerance
            or local_x > self.width + tolerance
            or local_y < -tolerance
            or local_y > self.height + tolerance
        ):
            return None

        local_x = min(
            max(local_x, 0.0),
            self.width,
        )
        local_y = min(
            max(local_y, 0.0),
            self.height,
        )

        column = int(
            np.searchsorted(
                self.x_edges_local,
                local_x,
                side="right",
            )
            - 1
        )

        cumulative_from_top = self.height - local_y
        row_edges_from_top = np.concatenate(
            (
                np.array([0.0]),
                np.cumsum(self.delc),
            )
        )

        row = int(
            np.searchsorted(
                row_edges_from_top,
                cumulative_from_top,
                side="right",
            )
            - 1
        )

        column = min(
            max(column, 0),
            self.ncol - 1,
        )
        row = min(
            max(row, 0),
            self.nrow - 1,
        )

        return row, column

    @property
    def corners(
        self,
    ) -> tuple[
        tuple[float, float],
        ...,
    ]:
        """
        Return grid corners clockwise from the lower-left.

        Corners are returned after rotation and translation.
        """
        local_corners = (
            (0.0, 0.0),
            (self.width, 0.0),
            (self.width, self.height),
            (0.0, self.height),
        )

        return tuple(
            (
                float(world_x),
                float(world_y),
            )
            for world_x, world_y in (
                self.local_to_world(
                    local_x,
                    local_y,
                )
                for local_x, local_y in local_corners
            )
        )

    @property
    def extent(
        self,
    ) -> tuple[
        float,
        float,
        float,
        float,
    ]:
        """
        Return the axis-aligned world extent.

        Result order is xmin, xmax, ymin, ymax.
        """
        corner_array = np.asarray(
            self.corners,
            dtype=float,
        )

        return (
            float(corner_array[:, 0].min()),
            float(corner_array[:, 0].max()),
            float(corner_array[:, 1].min()),
            float(corner_array[:, 1].max()),
        )

    def _validate_cell_index(
        self,
        row: int,
        column: int,
    ) -> None:
        if row < 0 or row >= self.nrow:
            raise IndexError(f"Row index out of range: {row}")

        if column < 0 or column >= self.ncol:
            raise IndexError(f"Column index out of range: {column}")
