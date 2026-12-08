from chikasui.gui.widgets.color_scale_preview import (
    ColorScalePreview,
)
from chikasui.visualization.colormaps import (
    AxisScale,
    ColorInterval,
    CustomColorScale,
)


def make_linear_scale() -> CustomColorScale:
    return CustomColorScale.create(
        name="Linear preview",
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


def make_logarithmic_scale() -> CustomColorScale:
    return CustomColorScale.create(
        name="Log preview",
        axis_scale=AxisScale.LOGARITHMIC,
        intervals=[
            ColorInterval(
                minimum=1.0e-6,
                minimum_color="navy",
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


def test_preview_shows_linear_scale(
    qtbot,
):
    preview = ColorScalePreview()
    qtbot.addWidget(preview)

    scale = make_linear_scale()
    preview.show_scale(scale)

    assert preview._last_scale == scale
    assert preview.axes.get_xscale() == "linear"


def test_preview_shows_logarithmic_scale(
    qtbot,
):
    preview = ColorScalePreview()
    qtbot.addWidget(preview)

    scale = make_logarithmic_scale()
    preview.show_scale(scale)

    assert preview._last_scale == scale
    assert preview.axes.get_xscale() == "log"


def test_preview_can_be_cleared(
    qtbot,
):
    preview = ColorScalePreview()
    qtbot.addWidget(preview)

    preview.show_scale(make_linear_scale())
    preview.clear_preview("Invalid scale")

    assert preview._last_scale is None
