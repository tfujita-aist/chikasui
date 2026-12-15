"""Embedded 3D MODFLOW grid viewer using PyVistaQt.

This first renderer shows the model's cell geometry, not simulation scalars.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from chikasui.core.models import GridDefinition
from chikasui.visualization.camera_orientation import (
    CameraAngles,
    angles_from_camera,
    camera_vectors,
)


def grid_hexahedra(grid: GridDefinition) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return VTK hexahedron connectivity, cell types, and XYZ vertices.

    Cells are emitted in layer-row-column order. No vertical exaggeration.
    """
    points: list[tuple[float, float, float]] = []
    cells: list[int] = []
    for layer in range(grid.nlay):
        for row in range(grid.nrow):
            for col in range(grid.ncol):
                xy = grid.cell_vertices(row, col)
                upper = grid.top[row, col] if layer == 0 else grid.botm[layer - 1, row, col]
                lower = grid.botm[layer, row, col]
                z = np.array([lower, upper], dtype=float)
                if not np.all(np.isfinite(z)) or upper < lower:
                    raise ValueError("Invalid cell top/bottom elevation for 3D display.")
                offset = len(points)
                points.extend((float(x), float(y), float(lower)) for x, y in xy)
                points.extend((float(x), float(y), float(upper)) for x, y in xy)
                cells.extend((8, *(offset + i for i in range(8))))
    return (
        np.asarray(cells, dtype=np.int64),
        np.full(grid.nlay * grid.nrow * grid.ncol, 12, dtype=np.uint8),
        np.asarray(points, dtype=float).reshape(-1, 3),
    )


class Model3DView(QWidget):
    """Qt 3D viewer; create the OpenGL interactor only when requested."""

    camera_changed = Signal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._layout = QVBoxLayout(self)
        self._plotter = None
        self._displayed_grid = None
        self._notice = QLabel("Select 3D to initialize the model viewer.", self)
        self._layout.addWidget(self._notice)

    def initialize(self) -> None:
        if self._plotter is not None:
            return
        try:
            from pyvistaqt import QtInteractor
        except ImportError as exc:
            raise RuntimeError(
                "3D display requires pyvista, pyvistaqt and vtk. "
                "Install them in the Chikasui virtual environment."
            ) from exc
        plotter = QtInteractor(self)
        self._layout.addWidget(plotter.interactor)
        self._notice.hide()
        self._plotter = plotter
        plotter.set_background("white")
        plotter.show_axes()
        plotter.interactor.AddObserver("EndInteractionEvent", self._emit_camera_angles)

    def current_camera_angles(self) -> CameraAngles:
        if self._plotter is None:
            raise RuntimeError("3D camera has not been initialized.")
        camera = self._plotter.camera
        return angles_from_camera(camera.position, camera.focal_point, camera.up)

    def set_camera_angles(self, angles: CameraAngles) -> None:
        if self._plotter is None:
            raise RuntimeError("3D camera has not been initialized.")
        camera = self._plotter.camera
        target = tuple(camera.focal_point)
        import numpy as np

        distance = float(np.linalg.norm(np.asarray(camera.position) - np.asarray(target)))
        position, up = camera_vectors(angles, target, distance)
        camera.position = position
        camera.up = up
        self._plotter.render()
        self._emit_camera_angles()

    def _emit_camera_angles(self, *_args) -> None:
        if self._plotter is not None:
            self.camera_changed.emit(self.current_camera_angles())

    def show_grid(self, grid: GridDefinition | None) -> None:
        if grid is None:
            self._notice.setText("Open a model grid to display its 3D geometry.")
            self._notice.show()
            if self._plotter is not None:
                self._plotter.clear()
            return
        self.initialize()
        if grid is self._displayed_grid:
            self._emit_camera_angles()
            return
        plotter = self._plotter
        assert plotter is not None
        plotter.clear()
        plotter.show_axes()
        import pyvista as pv

        connectivity, cell_types, points = grid_hexahedra(grid)
        mesh = pv.UnstructuredGrid(connectivity, cell_types, points)
        plotter.add_mesh(
            mesh,
            color="lightsteelblue",
            opacity=0.25,
            show_edges=True,
            edge_color="dimgray",
        )
        plotter.reset_camera()
        self._displayed_grid = grid
        plotter.render()
        self._emit_camera_angles()

    def set_standard_view(self, direction: str) -> None:
        """View the model along +Z, +Y or +X without changing geometry."""
        presets = {
            "top": CameraAngles(0.0, 90.0, 0.0),
            "front": CameraAngles(90.0, 0.0, 0.0),
            "side": CameraAngles(0.0, 0.0, 0.0),
        }
        if direction not in presets:
            raise ValueError("Unknown standard 3D view.")
        if self._plotter is None or self._displayed_grid is None:
            return
        self.set_camera_angles(presets[direction])
        self.fit_to_model()

    def reset_camera_orientation(self) -> None:
        """Restore the default isometric orientation and fit model bounds."""
        if self._plotter is None or self._displayed_grid is None:
            return
        self._plotter.view_isometric()
        self._plotter.reset_camera()
        self._plotter.render()
        self._emit_camera_angles()

    def fit_to_model(self) -> None:
        """Fit the model in 3D without changing the viewing direction."""
        if self._plotter is None or self._displayed_grid is None:
            return
        self._plotter.reset_camera()
        self._plotter.render()
        self._emit_camera_angles()

    def close_view(self) -> None:
        if self._plotter is not None:
            self._plotter.close()
            self._plotter = None
