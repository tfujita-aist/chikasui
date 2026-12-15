"""Geometry-focused regression tests for rotated 2D interaction."""

from types import SimpleNamespace

import numpy as np
import pytest

from chikasui.core.models import GridDefinition
from chikasui.gui.map_canvas import MapCanvas
from chikasui.visualization.view_rotation import rotate_points


def _grid() -> GridDefinition:
    return GridDefinition(
        nlay=1,
        nrow=2,
        ncol=3,
        delr=np.array([10.0, 20.0, 30.0]),
        delc=np.array([5.0, 15.0]),
        top=np.zeros((2, 3)),
        botm=np.zeros((1, 2, 3)),
        xorigin=100.0,
        yorigin=200.0,
        angrot=0.0,
        crs="EPSG:6677",
    )


def _canvas(qtbot) -> tuple[MapCanvas, GridDefinition]:
    canvas = MapCanvas()
    qtbot.addWidget(canvas)
    grid = _grid()
    canvas.show_array(
        np.arange(6.0).reshape(2, 3),
        title="Rotation picking",
        grid=grid,
        contours=False,
    )
    return canvas, grid


@pytest.mark.parametrize("angle", [0.0, 30.0, 90.0, 225.0])
def test_rotated_cell_center_picks_original_cell(qtbot, angle):
    canvas, grid = _canvas(qtbot)
    canvas.set_view_rotation(angle)
    viewport = canvas.current_viewport()
    center_x = (viewport.xmin + viewport.xmax) / 2.0
    center_y = (viewport.ymin + viewport.ymax) / 2.0
    for row, column in [(0, 0), (0, 2), (1, 1)]:
        world_x, world_y = grid.cell_center(row, column)
        displayed_x, displayed_y = rotate_points(
            world_x,
            world_y,
            center_x=center_x,
            center_y=center_y,
            clockwise_degrees=angle,
        )
        assert canvas._cell_at_display_coordinate(float(displayed_x), float(displayed_y)) == (
            row,
            column,
        )


def test_zoom_preserves_cursor_anchor_and_rotation(qtbot):
    canvas, _ = _canvas(qtbot)
    canvas.set_view_rotation(35.0)
    before = canvas.current_viewport()
    cursor_x = before.xmin + 0.3 * (before.xmax - before.xmin)
    cursor_y = before.ymin + 0.6 * (before.ymax - before.ymin)
    px_before = canvas.axes.transData.transform((cursor_x, cursor_y))

    canvas._on_mouse_scroll(
        SimpleNamespace(
            inaxes=canvas.axes,
            xdata=cursor_x,
            ydata=cursor_y,
            button="up",
        )
    )

    px_after = canvas.axes.transData.transform((cursor_x, cursor_y))
    np.testing.assert_allclose(px_after, px_before, atol=1.0)
    assert canvas.current_view_2d().rotation_degrees == pytest.approx(35.0)
