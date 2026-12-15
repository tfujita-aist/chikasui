"""Regression checks for interactions while a 2D view is rotated."""

from types import SimpleNamespace

import numpy as np
import pytest

from chikasui.gui.map_canvas import MapCanvas


def make_canvas(qtbot):
    canvas = MapCanvas()
    qtbot.addWidget(canvas)
    canvas.show_array(
        np.arange(12, dtype=float).reshape(3, 4),
        title="Rotated interaction tests",
        contours=False,
    )
    canvas.set_view_rotation(35.0)
    return canvas


def test_wheel_zoom_preserves_rotation(qtbot):
    canvas = make_canvas(qtbot)
    before = canvas.current_viewport()
    cx = (before.xmin + before.xmax) / 2
    cy = (before.ymin + before.ymax) / 2
    canvas._on_mouse_scroll(SimpleNamespace(inaxes=canvas.axes, xdata=cx, ydata=cy, button="up"))
    after = canvas.current_viewport()
    assert abs(after.xmax - after.xmin) < abs(before.xmax - before.xmin)
    assert canvas.current_view_2d().rotation_degrees == pytest.approx(35.0)


def test_pan_preserves_rotation(qtbot):
    canvas = make_canvas(qtbot)
    before = canvas.current_viewport()
    cx = (before.xmin + before.xmax) / 2
    cy = (before.ymin + before.ymax) / 2
    px, py = canvas.axes.transData.transform((cx, cy))
    canvas._on_mouse_press(
        SimpleNamespace(
            button=1,
            inaxes=canvas.axes,
            x=float(px),
            y=float(py),
            xdata=cx,
            ydata=cy,
            key=None,
        )
    )
    canvas._on_mouse_move(
        SimpleNamespace(inaxes=canvas.axes, x=float(px + 30), y=float(py), xdata=None, ydata=None)
    )
    after = canvas.current_viewport()
    assert after != before
    assert canvas.current_view_2d().rotation_degrees == pytest.approx(35.0)
    canvas._on_mouse_release(SimpleNamespace(button=1, inaxes=canvas.axes))


def test_rectangle_selection_keeps_orientation(qtbot):
    canvas = make_canvas(qtbot)
    canvas.start_window_selection()
    p0 = canvas.axes.transData.transform((0.5, 0.5))
    p1 = canvas.axes.transData.transform((1.5, 1.5))
    canvas._on_mouse_press(
        SimpleNamespace(
            button=1,
            inaxes=canvas.axes,
            xdata=0.5,
            ydata=0.5,
            x=float(p0[0]),
            y=float(p0[1]),
        )
    )
    canvas._on_mouse_move(
        SimpleNamespace(inaxes=canvas.axes, x=float(p1[0]), y=float(p1[1]), xdata=1.5, ydata=1.5)
    )
    canvas._on_mouse_release(
        SimpleNamespace(button=1, inaxes=canvas.axes, x=float(p1[0]), y=float(p1[1]))
    )
    assert canvas.current_view_2d().rotation_degrees == pytest.approx(35.0)
    assert not canvas._window_selection_active


def test_rotation_reset_preserves_viewport(qtbot):
    canvas = make_canvas(qtbot)
    before = canvas.current_viewport()
    canvas.set_view_rotation(0.0)
    assert canvas.current_viewport() == before
    assert canvas.current_view_2d().rotation_degrees == pytest.approx(0.0)
