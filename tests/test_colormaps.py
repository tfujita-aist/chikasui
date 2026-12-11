from uuid import UUID

import numpy as np
import pytest

from chikasui.visualization.colormaps import (
    AxisScale,
    ColorInterval,
    ColorScaleValidationError,
    CustomColorScale,
    RangeStyle,
    RangeStyleMode,
    normalize_color,
    parse_color,
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "red",
            (1.0, 0.0, 0.0, 1.0),
        ),
        (
            "#ff0000",
            (1.0, 0.0, 0.0, 1.0),
        ),
        (
            "#F00",
            (1.0, 0.0, 0.0, 1.0),
        ),
        (
            "255, 0, 0",
            (1.0, 0.0, 0.0, 1.0),
        ),
        (
            "rgb(255, 0, 0)",
            (1.0, 0.0, 0.0, 1.0),
        ),
    ],
)
def test_parse_color_formats(
    text,
    expected,
):
    assert parse_color(text) == pytest.approx(expected)


def test_parse_color_rejects_empty_value():
    with pytest.raises(
        ColorScaleValidationError,
        match="must not be empty",
    ):
        parse_color("")


def test_parse_color_rejects_invalid_rgb():
    with pytest.raises(
        ColorScaleValidationError,
        match="between 0 and 255",
    ):
        parse_color("256, 0, 0")


def test_parse_color_rejects_unknown_name():
    with pytest.raises(
        ColorScaleValidationError,
        match="Unsupported color",
    ):
        parse_color("not-a-real-color")


def test_normalize_color_returns_hex():
    assert normalize_color("rgb(0, 128, 255)") == "#0080ff"


def test_create_scale_assigns_valid_uuid():
    scale = CustomColorScale.create(
        name="Example",
        axis_scale=AxisScale.LINEAR,
        intervals=[
            ColorInterval(
                minimum=0.0,
                minimum_color="blue",
                maximum=1.0,
                maximum_color="red",
            ),
        ],
    )

    assert UUID(scale.id)
    assert scale.name == "Example"


def test_create_normalizes_interval_colors():
    scale = CustomColorScale.create(
        name="Normalized colors",
        axis_scale=AxisScale.LINEAR,
        intervals=[
            ColorInterval(
                minimum=0.0,
                minimum_color="blue",
                maximum=0.5,
                maximum_color="#F00",
            ),
            ColorInterval(
                minimum=0.5,
                minimum_color="rgb(0, 255, 0)",
                maximum=1.0,
                maximum_color="255, 255, 255",
            ),
        ],
    )

    assert scale.intervals[0].minimum_color == ("#0000ff")
    assert scale.intervals[0].maximum_color == ("#ff0000")
    assert scale.intervals[1].minimum_color == ("#00ff00")
    assert scale.intervals[1].maximum_color == ("#ffffff")


def test_create_strips_scale_name():
    scale = CustomColorScale.create(
        name="  PFOS scale  ",
        axis_scale=AxisScale.LINEAR,
        intervals=[
            ColorInterval(
                minimum=0.0,
                minimum_color="blue",
                maximum=1.0,
                maximum_color="red",
            ),
        ],
    )

    assert scale.name == "PFOS scale"


def test_scale_requires_name():
    with pytest.raises(
        ColorScaleValidationError,
        match="name must not be empty",
    ):
        CustomColorScale.create(
            name="",
            axis_scale=AxisScale.LINEAR,
            intervals=[
                ColorInterval(
                    minimum=0.0,
                    minimum_color="blue",
                    maximum=1.0,
                    maximum_color="red",
                ),
            ],
        )


def test_scale_requires_an_interval():
    with pytest.raises(
        ColorScaleValidationError,
        match="at least one interval",
    ):
        CustomColorScale.create(
            name="Invalid",
            axis_scale=AxisScale.LINEAR,
            intervals=[],
        )


def test_interval_maximum_must_exceed_minimum():
    with pytest.raises(
        ColorScaleValidationError,
        match="maximum must be greater",
    ):
        CustomColorScale.create(
            name="Invalid",
            axis_scale=AxisScale.LINEAR,
            intervals=[
                ColorInterval(
                    minimum=1.0,
                    minimum_color="blue",
                    maximum=1.0,
                    maximum_color="red",
                ),
            ],
        )


def test_intervals_must_not_have_gap():
    with pytest.raises(
        ColorScaleValidationError,
        match="must be contiguous",
    ):
        CustomColorScale.create(
            name="Gap",
            axis_scale=AxisScale.LINEAR,
            intervals=[
                ColorInterval(
                    minimum=0.0,
                    minimum_color="blue",
                    maximum=1.0,
                    maximum_color="cyan",
                ),
                ColorInterval(
                    minimum=2.0,
                    minimum_color="yellow",
                    maximum=3.0,
                    maximum_color="red",
                ),
            ],
        )


def test_intervals_must_not_overlap():
    with pytest.raises(
        ColorScaleValidationError,
        match="must not overlap",
    ):
        CustomColorScale.create(
            name="Overlap",
            axis_scale=AxisScale.LINEAR,
            intervals=[
                ColorInterval(
                    minimum=0.0,
                    minimum_color="blue",
                    maximum=2.0,
                    maximum_color="cyan",
                ),
                ColorInterval(
                    minimum=1.0,
                    minimum_color="yellow",
                    maximum=3.0,
                    maximum_color="red",
                ),
            ],
        )


def test_logarithmic_scale_rejects_zero():
    with pytest.raises(
        ColorScaleValidationError,
        match="greater than zero",
    ):
        CustomColorScale.create(
            name="Invalid log",
            axis_scale=AxisScale.LOGARITHMIC,
            intervals=[
                ColorInterval(
                    minimum=0.0,
                    minimum_color="blue",
                    maximum=1.0,
                    maximum_color="red",
                ),
            ],
        )


def test_linear_positions_are_normalized():
    scale = CustomColorScale.create(
        name="Linear",
        axis_scale=AxisScale.LINEAR,
        intervals=[
            ColorInterval(
                minimum=0.0,
                minimum_color="blue",
                maximum=1.0,
                maximum_color="cyan",
            ),
            ColorInterval(
                minimum=1.0,
                minimum_color="yellow",
                maximum=4.0,
                maximum_color="red",
            ),
        ],
    )

    intervals = scale.normalized_intervals()

    assert intervals[0][0] == pytest.approx(0.0)
    assert intervals[0][2] == pytest.approx(0.25)
    assert intervals[1][0] == pytest.approx(0.25)
    assert intervals[1][2] == pytest.approx(1.0)


def test_logarithmic_positions_are_normalized():
    scale = CustomColorScale.create(
        name="Logarithmic",
        axis_scale=AxisScale.LOGARITHMIC,
        intervals=[
            ColorInterval(
                minimum=1.0e-6,
                minimum_color="blue",
                maximum=1.0e-4,
                maximum_color="cyan",
            ),
            ColorInterval(
                minimum=1.0e-4,
                minimum_color="yellow",
                maximum=1.0,
                maximum_color="red",
            ),
        ],
    )

    intervals = scale.normalized_intervals()

    assert intervals[0][0] == pytest.approx(0.0)
    assert intervals[0][2] == pytest.approx(2.0 / 6.0)
    assert intervals[1][0] == pytest.approx(2.0 / 6.0)
    assert intervals[1][2] == pytest.approx(1.0)


def test_solid_interval_uses_one_color():
    interval = ColorInterval(
        minimum=0.0,
        minimum_color="blue",
        maximum=1.0,
        maximum_color="#0000ff",
    )

    assert interval.is_solid


def test_gradient_interval_interpolates_colors():
    scale = CustomColorScale.create(
        name="Black to white",
        axis_scale=AxisScale.LINEAR,
        intervals=[
            ColorInterval(
                minimum=0.0,
                minimum_color="black",
                maximum=1.0,
                maximum_color="white",
            ),
        ],
    )

    actual = scale.colors_at(np.array([0.5]))[0]

    assert actual[:3] == pytest.approx(
        (0.5, 0.5, 0.5),
        abs=0.01,
    )


def test_logarithmic_gradient_interpolates_in_log_space():
    scale = CustomColorScale.create(
        name="Log gradient",
        axis_scale=AxisScale.LOGARITHMIC,
        intervals=[
            ColorInterval(
                minimum=1.0e-6,
                minimum_color="black",
                maximum=1.0,
                maximum_color="white",
            ),
        ],
    )

    actual = scale.colors_at(np.array([1.0e-3]))[0]

    assert actual[:3] == pytest.approx(
        (0.5, 0.5, 0.5),
        abs=0.01,
    )


def test_color_can_change_abruptly_at_boundary():
    scale = CustomColorScale.create(
        name="Discontinuous",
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

    colors = scale.colors_at(
        np.array(
            [
                0.5 - 1.0e-6,
                0.5,
                0.5 + 1.0e-6,
            ]
        )
    )

    cyan = np.array(parse_color("cyan"))
    yellow = np.array(parse_color("yellow"))

    assert colors[0] == pytest.approx(
        cyan,
        abs=0.01,
    )
    assert colors[1] == pytest.approx(
        yellow,
        abs=0.01,
    )
    assert colors[2] == pytest.approx(
        yellow,
        abs=0.01,
    )


def test_internal_boundaries_exclude_scale_ends():
    scale = CustomColorScale.create(
        name="Boundaries",
        axis_scale=AxisScale.LINEAR,
        intervals=[
            ColorInterval(
                minimum=0.0,
                minimum_color="blue",
                maximum=0.1,
                maximum_color="blue",
            ),
            ColorInterval(
                minimum=0.1,
                minimum_color="yellow",
                maximum=1.0,
                maximum_color="red",
            ),
        ],
    )

    assert scale.internal_boundaries() == (0.1,)


def test_duplicate_uses_new_id():
    original = CustomColorScale.create(
        name="Original",
        axis_scale=AxisScale.LINEAR,
        intervals=[
            ColorInterval(
                minimum=0.0,
                minimum_color="blue",
                maximum=1.0,
                maximum_color="red",
            ),
        ],
    )

    duplicate = original.duplicate(name="Original copy")

    assert duplicate.id != original.id
    assert duplicate.name == "Original copy"
    assert duplicate.axis_scale == original.axis_scale
    assert duplicate.intervals == original.intervals
    assert duplicate.under_style == original.under_style
    assert duplicate.over_style == original.over_style


def test_reverse_changes_color_direction():
    scale = CustomColorScale.create(
        name="Reverse",
        axis_scale=AxisScale.LINEAR,
        intervals=[
            ColorInterval(
                minimum=0.0,
                minimum_color="blue",
                maximum=1.0,
                maximum_color="red",
            ),
        ],
    )

    colors = scale.colors_at(
        np.array([0.0, 1.0]),
        reverse=True,
    )

    assert colors[0] == pytest.approx(
        parse_color("red"),
        abs=0.01,
    )
    assert colors[1] == pytest.approx(
        parse_color("blue"),
        abs=0.01,
    )


def test_range_style_normalizes_specified_color():
    style = RangeStyle.specified_color("rgb(255, 0, 0)")

    assert style.mode == RangeStyleMode.COLOR
    assert style.color == "#ff0000"


def test_range_style_rejects_missing_specified_color():
    with pytest.raises(
        ColorScaleValidationError,
        match="requires a color",
    ):
        RangeStyle(
            mode=RangeStyleMode.COLOR,
            color=None,
        ).validate()


def test_colormap_applies_under_and_over_colors():
    scale = CustomColorScale.create(
        name="Range colors",
        axis_scale=AxisScale.LINEAR,
        intervals=[
            ColorInterval(
                minimum=0.0,
                minimum_color="blue",
                maximum=1.0,
                maximum_color="red",
            ),
        ],
        under_style=(RangeStyle.specified_color("yellow")),
        over_style=(RangeStyle.specified_color("green")),
    )

    colors = scale.colors_at(
        np.array(
            [
                -1.0,
                0.5,
                2.0,
            ]
        )
    )

    assert colors[0] == pytest.approx(parse_color("yellow"))
    assert colors[2] == pytest.approx(parse_color("green"))


def test_colormap_applies_transparent_range_styles():
    scale = CustomColorScale.create(
        name="Transparent ranges",
        axis_scale=AxisScale.LINEAR,
        intervals=[
            ColorInterval(
                minimum=0.0,
                minimum_color="blue",
                maximum=1.0,
                maximum_color="red",
            ),
        ],
        under_style=RangeStyle.transparent(),
        over_style=RangeStyle.transparent(),
    )

    colors = scale.colors_at(
        np.array(
            [
                -1.0,
                2.0,
            ]
        )
    )

    assert colors[0, 3] == pytest.approx(0.0)
    assert colors[1, 3] == pytest.approx(0.0)


def test_duplicate_preserves_range_styles():
    original = CustomColorScale.create(
        name="Original",
        axis_scale=AxisScale.LINEAR,
        intervals=[
            ColorInterval(
                minimum=0.0,
                minimum_color="blue",
                maximum=1.0,
                maximum_color="red",
            ),
        ],
        under_style=(RangeStyle.specified_color("yellow")),
        over_style=RangeStyle.transparent(),
    )

    duplicate = original.duplicate(name="Copy")

    assert duplicate.under_style == original.under_style
    assert duplicate.over_style == original.over_style


@pytest.mark.parametrize(
    (
        "under_mode",
        "over_mode",
        "expected",
    ),
    [
        (
            RangeStyleMode.TRANSPARENT,
            RangeStyleMode.TRANSPARENT,
            "neither",
        ),
        (
            RangeStyleMode.COLOR,
            RangeStyleMode.TRANSPARENT,
            "min",
        ),
        (
            RangeStyleMode.TRANSPARENT,
            RangeStyleMode.ENDPOINT,
            "max",
        ),
        (
            RangeStyleMode.ENDPOINT,
            RangeStyleMode.COLOR,
            "both",
        ),
    ],
)
def test_colorbar_extend(
    under_mode,
    over_mode,
    expected,
):
    under_style = (
        RangeStyle.specified_color("blue")
        if under_mode == RangeStyleMode.COLOR
        else RangeStyle(mode=under_mode)
    )
    over_style = (
        RangeStyle.specified_color("red")
        if over_mode == RangeStyleMode.COLOR
        else RangeStyle(mode=over_mode)
    )

    scale = CustomColorScale.create(
        name="Colorbar extend",
        axis_scale=AxisScale.LINEAR,
        intervals=[
            ColorInterval(
                minimum=0.0,
                minimum_color="blue",
                maximum=1.0,
                maximum_color="red",
            ),
        ],
        under_style=under_style,
        over_style=over_style,
    )

    assert scale.colorbar_extend == expected
