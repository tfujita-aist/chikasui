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
    values = np.array([0.0, 0.1, 1.0, 10.0, 100.0])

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


def test_repeated_render_replaces_colorbar(qtbot):
    canvas = MapCanvas()
    qtbot.addWidget(canvas)

    first = np.arange(
        100,
        dtype=float,
    ).reshape(10, 10)

    second = np.arange(
        100,
        200,
        dtype=float,
    ).reshape(10, 10)

    canvas.show_array(
        first,
        title="First render",
        contours=True,
    )

    first_colorbar = canvas._colorbar

    canvas.show_array(
        second,
        title="Second render",
        contours=True,
    )

    assert canvas._colorbar is not None
    assert canvas._colorbar is not first_colorbar
    assert canvas._colorbar_axes in canvas.figure.axes


def test_multiple_renders_do_not_accumulate_axes(qtbot):
    canvas = MapCanvas()
    qtbot.addWidget(canvas)

    for index in range(5):
        values = (
            np.arange(
                100,
                dtype=float,
            ).reshape(10, 10)
            + index
        )

        canvas.show_array(
            values,
            title=f"Render {index}",
            contours=True,
        )

        # One map axes and one colorbar axes.
        assert len(canvas.figure.axes) == 2
