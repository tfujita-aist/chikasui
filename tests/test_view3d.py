"""Tests for 3D model geometry without requiring an OpenGL context."""

import numpy as np
import pytest

from chikasui.core.models import GridDefinition
from chikasui.gui.view3d import grid_hexahedra


def sample_grid():
    return GridDefinition(
        nlay=2,
        nrow=1,
        ncol=1,
        delr=np.array([10.0]),
        delc=np.array([20.0]),
        top=np.array([[12.0]]),
        botm=np.array([[[5.0]], [[-3.0]]]),
        xorigin=100.0,
        yorigin=200.0,
        angrot=0.0,
        crs=None,
    )


def test_hexahedra_count_and_top_bottom():
    cells, types, points = grid_hexahedra(sample_grid())
    assert cells.shape == (18,)
    assert types.tolist() == [12, 12]
    assert points.shape == (16, 3)
    np.testing.assert_allclose(points[:4, 2], 5.0)
    np.testing.assert_allclose(points[4:8, 2], 12.0)
    np.testing.assert_allclose(points[8:12, 2], -3.0)
    np.testing.assert_allclose(points[12:16, 2], 5.0)


def test_grid_geometry_preserves_model_reference():
    grid = sample_grid()
    original_origin = (grid.xorigin, grid.yorigin, grid.angrot)
    _, _, points = grid_hexahedra(grid)
    assert np.isfinite(points).all()
    assert (grid.xorigin, grid.yorigin, grid.angrot) == original_origin


def test_invalid_cell_heights_rejected():
    grid = sample_grid()
    grid.botm[0, 0, 0] = 20.0
    with pytest.raises(ValueError, match="top/bottom"):
        grid_hexahedra(grid)


def test_3d_reset_and_fit_have_distinct_camera_operations(qtbot):
    from types import SimpleNamespace

    from chikasui.gui.view3d import Model3DView

    widget = Model3DView()
    qtbot.addWidget(widget)
    operations = []
    widget._displayed_grid = object()
    widget._plotter = SimpleNamespace(
        view_isometric=lambda: operations.append("isometric"),
        reset_camera=lambda: operations.append("fit"),
        render=lambda: operations.append("render"),
    )
    widget._emit_camera_angles = lambda: None
    widget.fit_to_model()
    assert operations == ["fit", "render"]
    operations.clear()
    widget.reset_camera_orientation()
    assert operations == ["isometric", "fit", "render"]
    widget._plotter = None


def test_standard_3d_camera_directions(qtbot):
    from chikasui.gui.view3d import Model3DView
    from chikasui.visualization.camera_orientation import camera_vectors

    widget = Model3DView()
    qtbot.addWidget(widget)
    widget._displayed_grid = object()
    widget._plotter = object()
    applied = []
    widget.set_camera_angles = applied.append
    widget.fit_to_model = lambda: None
    widget.set_standard_view("top")
    widget.set_standard_view("front")
    widget.set_standard_view("side")
    assert len(applied) == 3
    for angles, expected_axis in zip(applied, ((0, 0, 1), (0, 1, 0), (1, 0, 0)), strict=True):
        position, _ = camera_vectors(angles, (0, 0, 0), 1)
        np.testing.assert_allclose(position, expected_axis, atol=1e-12)
    widget._plotter = None
