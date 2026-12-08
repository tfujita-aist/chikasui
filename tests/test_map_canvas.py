import numpy as np
import pytest
from matplotlib.collections import QuadMesh

from chikasui.core.models import GridDefinition
from chikasui.gui.map_canvas import MapCanvas
from chikasui.visualization.colormaps import (
    AxisScale,
    ColorInterval,
    CustomColorScale,
)


def make_test_grid(
    *,
    angrot: float = 0.0,
) -> GridDefinition:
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
        angrot=angrot,
        crs="EPSG:6677",
    )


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


def test_linear_contour_levels_respect_manual_range():
    values = np.linspace(
        0.0,
        10.0,
        num=101,
    )

    levels = MapCanvas._make_contour_levels(
        values,
        log_scale=False,
        minimum=2.0,
        maximum=5.0,
    )

    assert levels.size >= 2
    assert levels.min() >= 2.0
    assert levels.max() <= 5.0


def test_log_contour_levels_respect_manual_range():
    values = np.geomspace(
        1.0e-12,
        1.0,
        num=100,
    )

    levels = MapCanvas._make_contour_levels(
        values,
        log_scale=True,
        minimum=1.0e-8,
        maximum=1.0e-2,
    )

    assert levels.size == 10
    assert levels[0] == pytest.approx(1.0e-8)
    assert levels[-1] == pytest.approx(1.0e-2)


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


def test_manual_linear_color_range():
    values = np.array([0.0, 0.5, 1.0])

    norm = MapCanvas._make_norm(
        values,
        log_scale=False,
        minimum=0.2,
        maximum=0.8,
    )

    assert norm.vmin == pytest.approx(0.2)
    assert norm.vmax == pytest.approx(0.8)


def test_constant_linear_array_can_be_normalized():
    values = np.array(
        [5.0, 5.0, 5.0],
        dtype=float,
    )

    norm = MapCanvas._make_norm(
        values,
        log_scale=False,
    )

    assert norm.vmin < 5.0
    assert norm.vmax > 5.0


def test_zero_array_can_be_normalized_linearly():
    values = np.zeros(
        10,
        dtype=float,
    )

    norm = MapCanvas._make_norm(
        values,
        log_scale=False,
    )

    assert norm.vmin < 0.0
    assert norm.vmax > 0.0


def test_constant_positive_array_can_be_normalized_logarithmically():
    values = np.full(
        10,
        1.0e-20,
        dtype=float,
    )

    norm = MapCanvas._make_norm(
        values,
        log_scale=True,
    )

    assert norm.vmin == pytest.approx(1.0e-21)
    assert norm.vmax == pytest.approx(1.0e-19)


def test_zero_array_cannot_use_logarithmic_scale():
    values = np.zeros(
        10,
        dtype=float,
    )

    with pytest.raises(
        ValueError,
        match="requires positive values",
    ):
        MapCanvas._make_norm(
            values,
            log_scale=True,
        )


def test_equal_manual_limits_are_rejected():
    values = np.array(
        [5.0, 5.0, 5.0],
        dtype=float,
    )

    with pytest.raises(
        ValueError,
        match="maximum must be greater",
    ):
        MapCanvas._make_norm(
            values,
            log_scale=False,
            minimum=5.0,
            maximum=5.0,
        )


def test_invalid_manual_color_range():
    values = np.array([0.0, 0.5, 1.0])

    with pytest.raises(
        ValueError,
        match="maximum must be greater",
    ):
        MapCanvas._make_norm(
            values,
            log_scale=False,
            minimum=1.0,
            maximum=0.0,
        )


def test_log_scale_rejects_nonpositive_minimum():
    values = np.array([0.1, 1.0, 10.0])

    with pytest.raises(
        ValueError,
        match="greater than zero",
    ):
        MapCanvas._make_norm(
            values,
            log_scale=True,
            minimum=0.0,
            maximum=10.0,
        )


def test_fill_opacity_outside_range_is_rejected(qtbot):
    canvas = MapCanvas()
    qtbot.addWidget(canvas)

    values = np.arange(
        100,
        dtype=float,
    ).reshape(10, 10)

    with pytest.raises(
        ValueError,
        match="Fill opacity",
    ):
        canvas.show_array(
            values,
            title="Invalid fill opacity",
            fill_opacity=1.1,
        )


def test_contour_opacity_outside_range_is_rejected(qtbot):
    canvas = MapCanvas()
    qtbot.addWidget(canvas)

    values = np.arange(
        100,
        dtype=float,
    ).reshape(10, 10)

    with pytest.raises(
        ValueError,
        match="Contour opacity",
    ):
        canvas.show_array(
            values,
            title="Invalid contour opacity",
            contour_opacity=-0.1,
        )


def test_show_array_accepts_custom_colormap(
    qtbot,
):
    canvas = MapCanvas()
    qtbot.addWidget(canvas)

    scale = CustomColorScale.create(
        name="Custom",
        axis_scale=AxisScale.LINEAR,
        intervals=[
            ColorInterval(
                minimum=0.0,
                minimum_color="blue",
                maximum=0.5,
                maximum_color="cyan",
            ),
            ColorInterval(
                minimum=0.5,
                minimum_color="yellow",
                maximum=1.0,
                maximum_color="red",
            ),
        ],
    )

    colormap = scale.to_colormap(samples=2048)
    values = np.linspace(
        0.0,
        1.0,
        num=100,
    ).reshape(10, 10)

    canvas.show_array(
        values,
        title="Custom scale",
        colormap=colormap,
        minimum=scale.minimum,
        maximum=scale.maximum,
    )

    image = canvas.axes.images[0]

    assert image.get_cmap().name == (colormap.name)
    assert image.norm.vmin == pytest.approx(0.0)
    assert image.norm.vmax == pytest.approx(1.0)


def test_show_array_accepts_log_custom_colormap(
    qtbot,
):
    canvas = MapCanvas()
    qtbot.addWidget(canvas)

    scale = CustomColorScale.create(
        name="Log custom",
        axis_scale=AxisScale.LOGARITHMIC,
        intervals=[
            ColorInterval(
                minimum=1.0e-6,
                minimum_color="blue",
                maximum=1.0e-3,
                maximum_color="cyan",
            ),
            ColorInterval(
                minimum=1.0e-3,
                minimum_color="yellow",
                maximum=1.0,
                maximum_color="red",
            ),
        ],
    )

    values = np.geomspace(
        scale.minimum,
        scale.maximum,
        num=100,
    ).reshape(10, 10)

    canvas.show_array(
        values,
        title="Log custom scale",
        log_scale=True,
        colormap=scale.to_colormap(samples=2048),
        minimum=scale.minimum,
        maximum=scale.maximum,
    )

    image = canvas.axes.images[0]

    assert image.norm.vmin == pytest.approx(1.0e-6)
    assert image.norm.vmax == pytest.approx(1.0)


def test_show_array_uses_model_coordinates(
    qtbot,
):
    canvas = MapCanvas()
    qtbot.addWidget(canvas)

    grid = make_test_grid()
    values = np.arange(
        6,
        dtype=float,
    ).reshape(2, 3)

    canvas.show_array(
        values,
        title="Model coordinates",
        contours=False,
        grid=grid,
    )

    quad_meshes = [
        collection
        for collection in canvas.axes.collections
        if isinstance(
            collection,
            QuadMesh,
        )
    ]

    assert len(quad_meshes) == 1
    assert len(canvas.axes.images) == 0

    assert canvas.axes.get_xlabel() == "X"
    assert canvas.axes.get_ylabel() == "Y"

    xmin, xmax = canvas.axes.get_xlim()
    ymin, ymax = canvas.axes.get_ylim()

    expected = grid.extent

    assert xmin == pytest.approx(expected[0])
    assert xmax == pytest.approx(expected[1])
    assert ymin == pytest.approx(expected[2])
    assert ymax == pytest.approx(expected[3])


def test_show_array_uses_rotated_grid_extent(
    qtbot,
):
    canvas = MapCanvas()
    qtbot.addWidget(canvas)

    grid = make_test_grid(angrot=30.0)
    values = np.arange(
        6,
        dtype=float,
    ).reshape(2, 3)

    canvas.show_array(
        values,
        title="Rotated grid",
        contours=False,
        grid=grid,
    )

    xmin, xmax = canvas.axes.get_xlim()
    ymin, ymax = canvas.axes.get_ylim()

    expected = grid.extent

    assert xmin == pytest.approx(expected[0])
    assert xmax == pytest.approx(expected[1])
    assert ymin == pytest.approx(expected[2])
    assert ymax == pytest.approx(expected[3])


def test_show_array_rejects_grid_shape_mismatch(
    qtbot,
):
    canvas = MapCanvas()
    qtbot.addWidget(canvas)

    grid = make_test_grid()
    values = np.zeros(
        (3, 2),
        dtype=float,
    )

    with pytest.raises(
        ValueError,
        match="does not match model grid",
    ):
        canvas.show_array(
            values,
            title="Shape mismatch",
            grid=grid,
        )


def test_show_array_without_grid_keeps_row_column_axes(
    qtbot,
):
    canvas = MapCanvas()
    qtbot.addWidget(canvas)

    values = np.arange(
        6,
        dtype=float,
    ).reshape(2, 3)

    canvas.show_array(
        values,
        title="Array coordinates",
        contours=False,
    )

    assert len(canvas.axes.images) == 1
    assert canvas.axes.get_xlabel() == "Column"
    assert canvas.axes.get_ylabel() == "Row"


def test_show_array_draws_contours_in_model_coordinates(
    qtbot,
):
    canvas = MapCanvas()
    qtbot.addWidget(canvas)

    grid = make_test_grid()
    values = np.array(
        [
            [0.0, 1.0, 2.0],
            [1.0, 2.0, 3.0],
        ]
    )

    canvas.show_array(
        values,
        title="Model contours",
        contours=True,
        grid=grid,
    )

    # The first collection is the QuadMesh. Additional
    # collections are generated by the contour plot.
    assert len(canvas.axes.collections) >= 2
