from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.collections import QuadMesh
from matplotlib.colors import (
    LinearSegmentedColormap,
)
from matplotlib.font_manager import (
    FontProperties,
)
from pyproj import CRS

from chikasui.core.models import GridDefinition
from chikasui.gui.map_canvas import (
    FALLBACK_ATTRIBUTION,
    MapCanvas,
    MapViewState,
    MouseInteractionMode,
    _colormap_with_opacity,
)
from chikasui.spatial.tile_mosaic import (
    TileFailure,
    TileMosaic,
)
from chikasui.spatial.tile_provider import (
    TileProvider,
)
from chikasui.spatial.tiles import (
    TileCoordinate,
    TileRange,
    tile_range_extent,
)
from chikasui.visualization.colormaps import (
    AxisScale,
    ColorInterval,
    CustomColorScale,
)
from chikasui.visualization.view_state import MapViewState as SharedMapViewState
from chikasui.visualization.view_state import ViewPlane


def make_test_grid(
    *,
    angrot: float = 0.0,
    crs: str | None = "EPSG:6677",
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
        crs=crs,
    )


TEST_BACKGROUND_PROVIDER = TileProvider(
    id="test-background",
    name="Test Background",
    url_template=("https://example.com/{z}/{x}/{y}.png"),
    minimum_zoom=0,
    maximum_zoom=22,
    attribution="Test map attribution",
    terms_url="https://example.com/terms",
)


def make_test_background() -> TileMosaic:
    tile_range = TileRange(
        zoom=0,
        minimum_x=0,
        maximum_x=0,
        minimum_y=0,
        maximum_y=0,
    )

    image = np.zeros(
        (256, 256, 4),
        dtype=np.uint8,
    )
    image[:, :, 0] = 220
    image[:, :, 1] = 220
    image[:, :, 2] = 220
    image[:, :, 3] = 255

    return TileMosaic(
        image=image,
        extent=tile_range_extent(tile_range),
        tile_range=tile_range,
        provider=(TEST_BACKGROUND_PROVIDER),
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

    assert canvas.axes.get_xlabel() == "X (EPSG:6677)"
    assert canvas.axes.get_ylabel() == "Y (EPSG:6677)"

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


def test_show_array_draws_background_map(
    qtbot,
):
    canvas = MapCanvas()
    qtbot.addWidget(canvas)

    grid = GridDefinition(
        nlay=1,
        nrow=2,
        ncol=2,
        delr=np.array([0.5, 0.5]),
        delc=np.array([0.5, 0.5]),
        top=np.zeros((2, 2)),
        botm=np.zeros((1, 2, 2)),
        xorigin=139.0,
        yorigin=35.0,
        angrot=0.0,
        crs="EPSG:4326",
    )

    values = np.array(
        [
            [0.0, 1.0],
            [2.0, 3.0],
        ]
    )

    background = make_test_background()

    canvas.show_array(
        values,
        title="Background map",
        contours=False,
        grid=grid,
        background=background,
        background_opacity=0.8,
    )

    assert len(canvas.axes.images) == 1

    background_image = canvas.axes.images[0]

    assert background_image.get_zorder() == 0
    assert background_image.get_alpha() == pytest.approx(0.8)

    quad_meshes = [
        collection
        for collection in canvas.axes.collections
        if isinstance(
            collection,
            QuadMesh,
        )
    ]

    assert len(quad_meshes) == 1
    assert quad_meshes[0].get_zorder() == 2

    assert canvas.axes.get_xlabel() == "X (EPSG:3857)"
    assert canvas.axes.get_ylabel() == "Y (EPSG:3857)"


def test_show_array_draws_background_attribution(
    qtbot,
):
    canvas = MapCanvas()
    qtbot.addWidget(canvas)

    grid = GridDefinition(
        nlay=1,
        nrow=1,
        ncol=1,
        delr=np.array([0.1]),
        delc=np.array([0.1]),
        top=np.zeros((1, 1)),
        botm=np.zeros((1, 1, 1)),
        xorigin=139.0,
        yorigin=35.0,
        crs="EPSG:4326",
    )

    canvas.show_array(
        np.array([[1.0]]),
        title="Attribution",
        contours=False,
        grid=grid,
        background=(make_test_background()),
    )

    text_values = [text.get_text() for text in canvas.axes.texts]

    assert "Test map attribution" in (text_values)


def test_background_requires_grid_crs(
    qtbot,
):
    canvas = MapCanvas()
    qtbot.addWidget(canvas)

    grid = make_test_grid(crs=None)

    with pytest.raises(
        ValueError,
        match="CRS is required",
    ):
        canvas.show_array(
            np.zeros((2, 3)),
            title="Missing CRS",
            grid=grid,
            background=(make_test_background()),
        )


def test_background_requires_grid(
    qtbot,
):
    canvas = MapCanvas()
    qtbot.addWidget(canvas)

    with pytest.raises(
        ValueError,
        match="model grid is required",
    ):
        canvas.show_array(
            np.zeros((2, 3)),
            title="Missing grid",
            background=(make_test_background()),
        )


@pytest.mark.parametrize(
    "opacity",
    [
        -0.1,
        1.1,
    ],
)
def test_background_opacity_is_validated(
    qtbot,
    opacity,
):
    canvas = MapCanvas()
    qtbot.addWidget(canvas)

    with pytest.raises(
        ValueError,
        match="Background opacity",
    ):
        canvas.show_array(
            np.zeros((2, 3)),
            title="Invalid background opacity",
            background_opacity=opacity,
        )


def test_background_attribution_reports_failures(
    qtbot,
):
    canvas = MapCanvas()
    qtbot.addWidget(canvas)

    grid = GridDefinition(
        nlay=1,
        nrow=1,
        ncol=1,
        delr=np.array([0.1]),
        delc=np.array([0.1]),
        top=np.zeros((1, 1)),
        botm=np.zeros((1, 1, 1)),
        xorigin=139.0,
        yorigin=35.0,
        crs="EPSG:4326",
    )

    background = make_test_background()

    background = TileMosaic(
        image=background.image,
        extent=background.extent,
        tile_range=background.tile_range,
        provider=background.provider,
        failures=(
            TileFailure(
                coordinate=(
                    TileCoordinate(
                        zoom=0,
                        x=0,
                        y=0,
                    )
                ),
                message="Unavailable",
            ),
        ),
    )

    canvas.show_array(
        np.array([[1.0]]),
        title="Partial background",
        contours=False,
        grid=grid,
        background=background,
    )

    text_values = [text.get_text() for text in canvas.axes.texts]

    assert any("1 tile(s) unavailable" in text for text in text_values)


def test_background_attribution_uses_provider_text(
    qtbot,
):
    canvas = MapCanvas()
    qtbot.addWidget(canvas)

    grid = GridDefinition(
        nlay=1,
        nrow=1,
        ncol=1,
        delr=np.array([0.1]),
        delc=np.array([0.1]),
        top=np.zeros((1, 1)),
        botm=np.zeros((1, 1, 1)),
        xorigin=139.0,
        yorigin=35.0,
        crs="EPSG:4326",
    )

    background = make_test_background()

    canvas._attribution_font = FontProperties(family=["sans-serif"])

    canvas.show_array(
        np.array([[1.0]]),
        title="Japanese attribution",
        contours=False,
        grid=grid,
        background=background,
    )

    text_values = [text.get_text() for text in canvas.axes.texts]

    assert background.provider.attribution in text_values


def test_background_attribution_falls_back_to_english(
    qtbot,
):
    canvas = MapCanvas()
    qtbot.addWidget(canvas)

    grid = GridDefinition(
        nlay=1,
        nrow=1,
        ncol=1,
        delr=np.array([0.1]),
        delc=np.array([0.1]),
        top=np.zeros((1, 1)),
        botm=np.zeros((1, 1, 1)),
        xorigin=139.0,
        yorigin=35.0,
        crs="EPSG:4326",
    )

    canvas._attribution_font = None

    canvas.show_array(
        np.array([[1.0]]),
        title="Fallback attribution",
        contours=False,
        grid=grid,
        background=(make_test_background()),
    )

    text_values = [text.get_text() for text in canvas.axes.texts]

    assert FALLBACK_ATTRIBUTION in (text_values)


def test_model_coordinate_labels_use_short_crs_name(
    qtbot,
):
    canvas = MapCanvas()
    qtbot.addWidget(canvas)

    crs_wkt = CRS.from_epsg(6683).to_wkt()

    grid = GridDefinition(
        nlay=1,
        nrow=2,
        ncol=2,
        delr=np.array([10.0, 10.0]),
        delc=np.array([10.0, 10.0]),
        top=np.zeros((2, 2)),
        botm=np.zeros((1, 2, 2)),
        crs=crs_wkt,
    )

    canvas.show_array(
        np.arange(
            4,
            dtype=float,
        ).reshape(2, 2),
        title="Short CRS labels",
        contours=False,
        grid=grid,
    )

    assert canvas.axes.get_xlabel() == "X (EPSG:6683)"
    assert canvas.axes.get_ylabel() == "Y (EPSG:6683)"

    assert "PROJCRS[" not in (canvas.axes.get_xlabel())
    assert "PROJCRS[" not in (canvas.axes.get_ylabel())


def test_canvas_finds_model_cell_from_display_coordinate(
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
        title="Cell inspection",
        contours=False,
        grid=grid,
    )

    x, y = grid.cell_center(
        1,
        2,
    )

    assert canvas._cell_at_display_coordinate(
        x,
        y,
    ) == (1, 2)


def test_cell_inspection_contains_value(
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
        title="Cell inspection",
        contours=False,
        grid=grid,
    )

    inspection = canvas._cell_inspection(
        1,
        2,
        selected=True,
    )

    assert inspection is not None
    assert inspection.row == 1
    assert inspection.column == 2
    assert inspection.value == pytest.approx(5.0)
    assert inspection.selected


def test_colormap_opacity_preserves_transparent_extremes():
    source = LinearSegmentedColormap.from_list(
        "transparent-extremes",
        [
            "#0000ff",
            "#ff0000",
        ],
    ).with_extremes(
        under=(
            0.0,
            0.0,
            0.0,
            0.0,
        ),
        over=(
            0.0,
            0.0,
            0.0,
            0.0,
        ),
    )

    result = _colormap_with_opacity(
        source,
        0.65,
    )

    under = result(-np.inf)
    over = result(np.inf)

    assert under[3] == pytest.approx(0.0)
    assert over[3] == pytest.approx(0.0)


def test_colormap_opacity_applies_to_regular_colors():
    source = LinearSegmentedColormap.from_list(
        "regular-opacity",
        [
            "#0000ff",
            "#ff0000",
        ],
    )

    result = _colormap_with_opacity(
        source,
        0.65,
    )

    middle = result(0.5)

    assert middle[3] == pytest.approx(0.65)


def test_colormap_opacity_applies_to_colored_extremes():
    source = LinearSegmentedColormap.from_list(
        "colored-extremes",
        [
            "#0000ff",
            "#ff0000",
        ],
    ).with_extremes(
        under="#ffff00",
        over="#00ff00",
    )

    result = _colormap_with_opacity(
        source,
        0.4,
    )

    under = result(-np.inf)
    over = result(np.inf)

    assert under[:3] == pytest.approx(
        (
            1.0,
            1.0,
            0.0,
        )
    )
    assert under[3] == pytest.approx(0.4)

    assert over[:3] == pytest.approx(
        (
            0.0,
            1.0,
            0.0,
        )
    )
    assert over[3] == pytest.approx(0.4)


def test_colormap_opacity_preserves_transparent_bad_color():
    source = LinearSegmentedColormap.from_list(
        "transparent-bad",
        [
            "#0000ff",
            "#ff0000",
        ],
    ).with_extremes(
        bad=(
            0.0,
            0.0,
            0.0,
            0.0,
        )
    )

    result = _colormap_with_opacity(
        source,
        0.4,
    )

    bad = result(np.nan)

    assert bad[3] == pytest.approx(0.0)


def test_show_array_uses_colorbar_extend(
    qtbot,
):
    canvas = MapCanvas()
    qtbot.addWidget(canvas)

    canvas.show_array(
        np.array(
            [
                [
                    -1.0,
                    0.5,
                    2.0,
                ]
            ]
        ),
        title="Extended colorbar",
        contours=False,
        minimum=0.0,
        maximum=1.0,
        colorbar_extend="both",
    )

    assert canvas._colorbar is not None
    assert canvas._colorbar.extend == "both"


def test_show_array_rejects_invalid_colorbar_extend(
    qtbot,
):
    canvas = MapCanvas()
    qtbot.addWidget(canvas)

    with pytest.raises(
        ValueError,
        match="Colorbar extend",
    ):
        canvas.show_array(
            np.array(
                [
                    [
                        0.0,
                        1.0,
                    ]
                ]
            ),
            title="Invalid extend",
            contours=False,
            colorbar_extend="invalid",
        )


def test_viewport_is_preserved_across_redraws(
    qtbot,
):
    canvas = MapCanvas()
    qtbot.addWidget(canvas)

    grid = make_test_grid()

    first = np.arange(
        6,
        dtype=float,
    ).reshape(2, 3)

    second = first + 100.0

    canvas.show_array(
        first,
        title="First",
        contours=False,
        grid=grid,
    )

    viewport = MapViewState(
        xmin=110.0,
        xmax=140.0,
        ymin=205.0,
        ymax=215.0,
    )

    canvas.set_viewport(viewport)

    canvas.show_array(
        second,
        title="Second",
        contours=False,
        grid=grid,
    )

    actual = canvas.current_viewport()

    assert actual.xmin == pytest.approx(viewport.xmin)
    assert actual.xmax == pytest.approx(viewport.xmax)
    assert actual.ymin == pytest.approx(viewport.ymin)
    assert actual.ymax == pytest.approx(viewport.ymax)


def test_viewport_resets_for_new_grid(
    qtbot,
):
    canvas = MapCanvas()
    qtbot.addWidget(canvas)

    first_grid = make_test_grid()

    values = np.arange(
        6,
        dtype=float,
    ).reshape(2, 3)

    canvas.show_array(
        values,
        title="First grid",
        contours=False,
        grid=first_grid,
    )

    canvas.set_viewport(
        MapViewState(
            xmin=110.0,
            xmax=140.0,
            ymin=205.0,
            ymax=215.0,
        )
    )

    second_grid = first_grid.with_spatial_reference(
        xorigin=500.0,
        yorigin=600.0,
        angrot=30.0,
        crs="EPSG:6677",
    )

    canvas.show_array(
        values,
        title="Second grid",
        contours=False,
        grid=second_grid,
    )

    expected = second_grid.extent
    actual = canvas.current_viewport()

    assert actual.xmin == pytest.approx(expected[0])
    assert actual.xmax == pytest.approx(expected[1])
    assert actual.ymin == pytest.approx(expected[2])
    assert actual.ymax == pytest.approx(expected[3])


def test_viewport_is_preserved_when_colormap_changes(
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
        title="Viridis",
        contours=False,
        grid=grid,
        colormap="viridis",
    )

    viewport = MapViewState(
        xmin=115.0,
        xmax=135.0,
        ymin=205.0,
        ymax=215.0,
    )

    canvas.set_viewport(viewport)

    canvas.show_array(
        values,
        title="Plasma",
        contours=False,
        grid=grid,
        colormap="plasma",
    )

    actual = canvas.current_viewport()

    assert actual == viewport


def test_viewport_is_preserved_when_all_values_are_masked(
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
        title="Valid values",
        contours=False,
        grid=grid,
    )

    viewport = MapViewState(
        xmin=110.0,
        xmax=140.0,
        ymin=205.0,
        ymax=215.0,
    )

    canvas.set_viewport(viewport)

    canvas.show_array(
        np.full(
            (2, 3),
            np.nan,
        ),
        title="All masked",
        contours=False,
        grid=grid,
    )

    assert canvas.current_viewport() == viewport


@pytest.mark.parametrize(
    "viewport",
    [
        MapViewState(
            xmin=5.0,
            xmax=5.0,
            ymin=0.0,
            ymax=10.0,
        ),
        MapViewState(
            xmin=0.0,
            xmax=10.0,
            ymin=5.0,
            ymax=5.0,
        ),
        MapViewState(
            xmin=np.nan,
            xmax=10.0,
            ymin=0.0,
            ymax=10.0,
        ),
    ],
)
def test_invalid_viewport_is_rejected(
    qtbot,
    viewport,
):
    canvas = MapCanvas()
    qtbot.addWidget(canvas)

    with pytest.raises(
        ValueError,
        match="viewport",
    ):
        canvas.set_viewport(viewport)


def test_mouse_scroll_zooms_in(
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
        title="Zoom test",
        contours=False,
        grid=grid,
    )

    before = canvas.current_viewport()

    event = SimpleNamespace(
        inaxes=canvas.axes,
        xdata=130.0,
        ydata=210.0,
        button="up",
    )

    canvas._on_mouse_scroll(event)

    after = canvas.current_viewport()

    assert after.xmax - after.xmin < before.xmax - before.xmin

    assert after.ymax - after.ymin < before.ymax - before.ymin


def test_mouse_scroll_zooms_out(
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
        title="Zoom out",
        contours=False,
        grid=grid,
    )

    before = canvas.current_viewport()

    event = SimpleNamespace(
        inaxes=canvas.axes,
        xdata=130.0,
        ydata=210.0,
        button="down",
    )

    canvas._on_mouse_scroll(event)

    after = canvas.current_viewport()

    assert after.xmax - after.xmin > before.xmax - before.xmin


def test_mouse_scroll_preserves_cursor_position(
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
        title="Cursor zoom",
        contours=False,
        grid=grid,
    )

    before = canvas.current_viewport()

    cursor_x = 120.0
    cursor_y = 210.0

    canvas._on_mouse_scroll(
        SimpleNamespace(
            inaxes=canvas.axes,
            xdata=cursor_x,
            ydata=cursor_y,
            button="up",
        )
    )

    after = canvas.current_viewport()

    scale = 1.0 / canvas._zoom_factor

    assert after.xmin == pytest.approx(cursor_x + (before.xmin - cursor_x) * scale)

    assert after.ymin == pytest.approx(cursor_y + (before.ymin - cursor_y) * scale)


def test_mouse_drag_pans_map(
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
        title="Pan test",
        contours=False,
        grid=grid,
    )

    before = canvas.current_viewport()

    start_x, start_y = canvas.axes.transData.transform(
        (
            130.0,
            210.0,
        )
    )

    canvas._on_mouse_press(
        SimpleNamespace(
            button=1,
            inaxes=canvas.axes,
            x=float(start_x),
            y=float(start_y),
            xdata=130.0,
            ydata=210.0,
        )
    )

    canvas._on_mouse_move(
        SimpleNamespace(
            inaxes=canvas.axes,
            x=float(start_x + 30.0),
            y=float(start_y),
            xdata=None,
            ydata=None,
        )
    )

    after = canvas.current_viewport()

    assert after.xmin < before.xmin
    assert after.xmax < before.xmax


def test_small_mouse_movement_is_not_drag(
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
        title="Click threshold",
        contours=False,
        grid=grid,
    )

    x, y = grid.cell_center(
        0,
        0,
    )

    screen_x, screen_y = canvas.axes.transData.transform(
        (
            x,
            y,
        )
    )

    canvas._on_mouse_press(
        SimpleNamespace(
            button=1,
            inaxes=canvas.axes,
            x=float(screen_x),
            y=float(screen_y),
            xdata=x,
            ydata=y,
        )
    )

    canvas._on_mouse_move(
        SimpleNamespace(
            inaxes=canvas.axes,
            x=float(screen_x + 2.0),
            y=float(screen_y + 2.0),
            xdata=x,
            ydata=y,
        )
    )

    assert not canvas._mouse_dragging


def test_zoom_is_preserved_after_redraw(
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
        title="Before zoom",
        contours=False,
        grid=grid,
    )

    canvas._on_mouse_scroll(
        SimpleNamespace(
            inaxes=canvas.axes,
            xdata=130.0,
            ydata=210.0,
            button="up",
        )
    )

    zoomed = canvas.current_viewport()

    canvas.show_array(
        values + 10.0,
        title="After zoom",
        contours=False,
        grid=grid,
    )

    assert canvas.current_viewport() == zoomed


def test_click_selects_cell_without_drag(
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
        title="Cell selection",
        contours=False,
        grid=grid,
    )

    x, y = grid.cell_center(
        0,
        0,
    )

    screen_x, screen_y = canvas.axes.transData.transform(
        (
            x,
            y,
        )
    )

    event = SimpleNamespace(
        button=1,
        inaxes=canvas.axes,
        x=float(screen_x),
        y=float(screen_y),
        xdata=x,
        ydata=y,
    )

    canvas._on_mouse_press(event)
    canvas._on_mouse_release(event)

    assert canvas._selected_cell == (
        0,
        0,
    )


def test_zoom_emits_viewport_changed(
    qtbot,
):
    canvas = MapCanvas()
    qtbot.addWidget(canvas)

    canvas.show_array(
        np.arange(6).reshape(2, 3),
        title="Zoom signal",
        contours=False,
    )

    with qtbot.waitSignal(
        canvas.viewport_changed,
        timeout=1000,
    ):
        canvas._on_mouse_scroll(
            SimpleNamespace(
                inaxes=canvas.axes,
                xdata=1.0,
                ydata=1.0,
                button="up",
            )
        )


def test_viewport_accepts_inverted_x_axis():
    viewport = MapViewState(
        xmin=10.0,
        xmax=5.0,
        ymin=0.0,
        ymax=10.0,
    )

    viewport.validate()

    assert viewport.xmin == pytest.approx(10.0)
    assert viewport.xmax == pytest.approx(5.0)


def test_replace_background_updates_attribution_and_viewport(
    qtbot,
):
    canvas = MapCanvas()
    qtbot.addWidget(canvas)

    grid = make_test_grid()
    mosaic = make_test_background()

    values = np.arange(
        6,
        dtype=float,
    ).reshape(2, 3)

    canvas.show_array(
        values,
        title="Background",
        contours=False,
        grid=grid,
        background=mosaic,
    )

    viewport_before = canvas.current_viewport()

    canvas.replace_background_mosaic(mosaic)

    assert canvas.current_viewport() == viewport_before

    assert canvas._background_attribution_artist is not None


def test_background_mode_uses_web_mercator_before_tiles_load(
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
        title="Background pending",
        contours=False,
        grid=grid,
        background=None,
        background_enabled=True,
    )

    assert canvas._inspection_background_enabled is True

    assert canvas._background_image_artist is None


def test_first_background_mosaic_preserves_viewport(
    qtbot,
):
    canvas = MapCanvas()
    qtbot.addWidget(canvas)

    grid = make_test_grid()
    mosaic = make_test_background()

    values = np.arange(
        6,
        dtype=float,
    ).reshape(2, 3)

    canvas.show_array(
        values,
        title="Pending background",
        contours=False,
        grid=grid,
        background_enabled=True,
    )

    before = canvas.current_viewport()

    canvas.replace_background_mosaic(mosaic)

    assert canvas.current_viewport() == before
    assert canvas._background_image_artist is not None
    assert canvas._background_attribution_artist is not None


def test_fit_to_extent_updates_viewport(
    qtbot,
):
    canvas = MapCanvas()
    qtbot.addWidget(canvas)

    canvas.show_array(
        np.arange(6).reshape(2, 3),
        title="Fit test",
        contours=False,
    )

    extent = (
        100.0,
        200.0,
        300.0,
        400.0,
    )

    canvas.fit_to_extent(extent)

    viewport = canvas.current_viewport()

    assert viewport.xmin == pytest.approx(100.0)
    assert viewport.xmax == pytest.approx(200.0)
    assert viewport.ymin == pytest.approx(300.0)
    assert viewport.ymax == pytest.approx(400.0)


def test_fit_to_extent_emits_viewport_changed(
    qtbot,
):
    canvas = MapCanvas()
    qtbot.addWidget(canvas)

    canvas.show_array(
        np.arange(6).reshape(2, 3),
        title="Fit signal",
        contours=False,
    )

    with qtbot.waitSignal(
        canvas.viewport_changed,
        timeout=1000,
    ):
        canvas.fit_to_extent(
            (
                0.0,
                100.0,
                0.0,
                100.0,
            )
        )


def test_fit_to_boundaries_uses_exact_extent(
    qtbot,
):
    canvas = MapCanvas()
    qtbot.addWidget(canvas)

    canvas.show_array(
        np.arange(6).reshape(2, 3),
        title="Boundary fit",
        contours=False,
    )

    requested = MapViewState(
        xmin=100.0,
        xmax=300.0,
        ymin=200.0,
        ymax=250.0,
    )

    canvas.fit_to_boundaries(requested)

    assert canvas.current_viewport() == requested
    assert canvas.axes.get_aspect() == 1.0


def test_window_boundaries_survive_redraw(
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
        title="Before",
        contours=False,
        grid=grid,
    )

    requested = MapViewState(
        xmin=110.0,
        xmax=140.0,
        ymin=205.0,
        ymax=215.0,
    )

    canvas.fit_to_boundaries(requested)

    canvas.show_array(
        values + 10.0,
        title="After",
        contours=False,
        grid=grid,
    )

    assert canvas.current_viewport() == requested
    assert canvas.axes.get_aspect() == 1.0


def test_window_selection_mode_starts(
    qtbot,
):
    canvas = MapCanvas()
    qtbot.addWidget(canvas)

    canvas.start_window_selection()

    assert canvas._window_selection_active


def test_rectangle_selection_applies_boundaries(
    qtbot,
):
    canvas = MapCanvas()
    qtbot.addWidget(canvas)

    canvas.show_array(
        np.arange(6).reshape(2, 3),
        title="Rectangle selection",
        contours=False,
    )

    canvas.start_window_selection()

    start_x, start_y = canvas.axes.transData.transform(
        (
            0.0,
            0.0,
        )
    )

    end_x, end_y = canvas.axes.transData.transform(
        (
            1.0,
            1.0,
        )
    )

    canvas._on_mouse_press(
        SimpleNamespace(
            button=1,
            inaxes=canvas.axes,
            xdata=0.0,
            ydata=0.0,
            x=float(start_x),
            y=float(start_y),
        )
    )

    canvas._on_mouse_move(
        SimpleNamespace(
            inaxes=canvas.axes,
            x=float(end_x),
            y=float(end_y),
            xdata=1.0,
            ydata=1.0,
        )
    )

    canvas._on_mouse_release(
        SimpleNamespace(
            button=1,
            inaxes=canvas.axes,
            x=float(end_x),
            y=float(end_y),
        )
    )

    viewport = canvas.current_viewport()

    assert viewport.xmin == pytest.approx(0.0)
    assert viewport.xmax == pytest.approx(1.0)
    assert viewport.ymin == pytest.approx(0.0)
    assert viewport.ymax == pytest.approx(1.0)

    assert not canvas._window_selection_active


def test_escape_cancels_window_selection(
    qtbot,
):
    canvas = MapCanvas()
    qtbot.addWidget(canvas)

    canvas.start_window_selection()

    canvas._on_key_press(SimpleNamespace(key="escape"))

    assert not canvas._window_selection_active
    assert canvas._window_selection_rectangle is None


def test_rectangle_completion_does_not_emit_cancelled(
    qtbot,
):
    canvas = MapCanvas()
    qtbot.addWidget(canvas)

    canvas.show_array(
        np.arange(6).reshape(2, 3),
        title="Rectangle signals",
        contours=False,
    )

    cancelled = []
    finished = []

    canvas.window_selection_cancelled.connect(lambda: cancelled.append(True))
    canvas.window_selection_finished.connect(lambda viewport: finished.append(viewport))

    canvas.start_window_selection()

    canvas._start_window_rectangle(
        SimpleNamespace(
            button=1,
            inaxes=canvas.axes,
            xdata=0.0,
            ydata=0.0,
        )
    )

    end_x, end_y = canvas.axes.transData.transform((1.0, 1.0))

    canvas._finish_window_rectangle(
        SimpleNamespace(
            button=1,
            x=float(end_x),
            y=float(end_y),
        )
    )

    assert len(finished) == 1
    assert cancelled == []


def test_map_canvas_exposes_shared_2d_view_state(qtbot):
    canvas = MapCanvas()
    qtbot.addWidget(canvas)
    canvas.show_array(
        np.arange(6).reshape(2, 3),
        title="Shared view state",
        contours=False,
    )

    state = canvas.current_view_2d()
    assert state.plane is ViewPlane.TOP
    assert state.rotation_degrees == 0.0
    assert state.viewport == canvas.current_viewport()


def test_map_canvas_uses_shared_viewport_class():
    assert MapViewState is SharedMapViewState


def test_interaction_mode_defaults_to_navigation(qtbot):
    canvas = MapCanvas()
    qtbot.addWidget(canvas)
    assert canvas.interaction_mode is MouseInteractionMode.NAVIGATE
    assert not canvas._window_selection_active


def test_interaction_mode_selection_cancel_restores_navigation(qtbot):
    canvas = MapCanvas()
    qtbot.addWidget(canvas)
    canvas.start_window_selection()
    assert canvas.interaction_mode is MouseInteractionMode.SELECT_WINDOW
    assert canvas._window_selection_active
    canvas.cancel_window_selection()
    assert canvas.interaction_mode is MouseInteractionMode.NAVIGATE
    assert not canvas._window_selection_active


def test_start_selection_discards_pending_pan(qtbot):
    canvas = MapCanvas()
    qtbot.addWidget(canvas)
    canvas._mouse_press_position = (10.0, 20.0)
    canvas._pan_start_data = (1.0, 2.0)
    canvas._pan_start_viewport = MapViewState(0.0, 1.0, 0.0, 1.0)
    canvas._mouse_dragging = True
    canvas.start_window_selection()
    assert canvas._mouse_press_position is None
    assert canvas._pan_start_data is None
    assert canvas._pan_start_viewport is None
    assert not canvas._mouse_dragging


def test_2d_rotation_changes_artist_transform_and_status(qtbot):
    canvas = MapCanvas()
    qtbot.addWidget(canvas)
    canvas.show_array(np.arange(6).reshape(2, 3), title="Rotation", contours=False)
    image = canvas.axes.images[0]
    original = image.get_transform().transform((1.0, 0.0))
    received = []
    canvas.view_orientation_changed.connect(received.append)
    canvas.set_view_rotation(90.0)
    rotated = image.get_transform().transform((1.0, 0.0))
    assert not np.allclose(rotated, original)
    assert canvas.current_view_2d().rotation_degrees == pytest.approx(90.0)
    assert len(received) == 1


def test_2d_rotation_does_not_accumulate_transforms(qtbot):
    canvas = MapCanvas()
    qtbot.addWidget(canvas)
    canvas.show_array(np.arange(6).reshape(2, 3), title="Rotation", contours=False)
    image = canvas.axes.images[0]
    original = image.get_transform().transform((1.0, 0.0))
    canvas.set_view_rotation(90.0)
    canvas.set_view_rotation(0.0)
    np.testing.assert_allclose(image.get_transform().transform((1.0, 0.0)), original)


def test_2d_rotation_survives_redraw(qtbot):
    canvas = MapCanvas()
    qtbot.addWidget(canvas)
    values = np.arange(6).reshape(2, 3)
    canvas.show_array(values, title="Before", contours=False)
    canvas.set_view_rotation(45.0)
    canvas.show_array(values + 1, title="After", contours=False)
    assert canvas.current_view_2d().rotation_degrees == pytest.approx(45.0)


def test_view_orientation_notification_uses_current_state(qtbot):
    canvas = MapCanvas()
    qtbot.addWidget(canvas)
    received = []
    canvas.view_orientation_changed.connect(received.append)
    canvas.notify_view_orientation_changed()
    assert received == [canvas.current_view_2d()]


def test_shift_left_drag_rotates_without_panning(qtbot):
    canvas = MapCanvas()
    qtbot.addWidget(canvas)
    canvas.show_array(np.arange(6).reshape(2, 3), title="Shift rotation", contours=False)
    before = canvas.current_viewport()
    start = SimpleNamespace(
        button=1,
        inaxes=canvas.axes,
        x=100.0,
        y=100.0,
        xdata=1.0,
        ydata=1.0,
        key="shift",
    )
    canvas._on_mouse_press(start)
    assert canvas._rotation_drag_active
    canvas._on_mouse_move(SimpleNamespace(x=160.0, y=100.0, inaxes=canvas.axes))
    assert canvas.current_view_2d().rotation_degrees == pytest.approx(30.0)
    assert canvas.current_viewport() == before
    canvas._on_mouse_release(SimpleNamespace(button=1))
    assert not canvas._rotation_drag_active


def test_rectangle_mode_takes_priority_over_shift_drag(qtbot):
    canvas = MapCanvas()
    qtbot.addWidget(canvas)
    canvas.show_array(np.arange(6).reshape(2, 3), title="Rectangle priority", contours=False)
    canvas.start_window_selection()
    canvas._on_mouse_press(
        SimpleNamespace(
            button=1,
            inaxes=canvas.axes,
            x=100.0,
            y=100.0,
            xdata=1.0,
            ydata=1.0,
            key="shift",
        )
    )
    assert not canvas._rotation_drag_active
    assert canvas._window_selection_start == (1.0, 1.0)
    canvas.cancel_window_selection()
