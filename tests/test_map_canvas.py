import numpy as np

from chikasui.gui.map_canvas import MapCanvas


def test_linear_contour_levels_cover_valid_range():
    values = np.array([0.0, 5.0, 10.0])

    levels = MapCanvas._make_contour_levels(
        values,
        log_scale=False,
    )

    assert levels.size >= 2
    assert levels.min() >= 0.0
    assert levels.max() <= 10.0


def test_log_contour_levels_are_positive():
    values = np.array(
        [0.0, 0.1, 1.0, 10.0, 100.0]
    )

    levels = MapCanvas._make_contour_levels(
        values,
        log_scale=True,
    )

    assert levels.size == 10
    assert np.all(levels > 0.0)


def test_constant_values_have_no_contours():
    values = np.array([5.0, 5.0, 5.0])

    levels = MapCanvas._make_contour_levels(
        values,
        log_scale=False,
    )

    assert levels.size == 0


def test_map_axes_are_left_anchored(qtbot):
    canvas = MapCanvas()
    qtbot.addWidget(canvas)

    assert canvas.axes.get_anchor() == "W"
