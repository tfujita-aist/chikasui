from chikasui.gui.dialogs.color_scale_manager import (
    ColorScaleManagerDialog,
)
from chikasui.visualization.color_scale_library import (
    ColorScaleLibrary,
)
from chikasui.visualization.colormaps import (
    AxisScale,
    ColorInterval,
    CustomColorScale,
    RangeStyle,
    RangeStyleMode,
)


def make_scale() -> CustomColorScale:
    return CustomColorScale.create(
        name="Test scale",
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


def test_manager_loads_range_styles(
    qtbot,
):
    scale = make_scale()
    dialog = ColorScaleManagerDialog(library=ColorScaleLibrary(scales=[scale]))
    qtbot.addWidget(dialog)

    assert dialog.under_style_combo.currentData() == RangeStyleMode.COLOR.value
    assert dialog.under_color_edit.text() == "#ffff00"
    assert dialog.over_style_combo.currentData() == RangeStyleMode.TRANSPARENT.value
    assert dialog.under_color_edit.isEnabled()
    assert not (dialog.over_color_edit.isEnabled())


def test_manager_enables_color_only_for_color_mode(
    qtbot,
):
    dialog = ColorScaleManagerDialog(library=ColorScaleLibrary(scales=[make_scale()]))
    qtbot.addWidget(dialog)

    transparent_index = dialog.under_style_combo.findData(RangeStyleMode.TRANSPARENT.value)
    dialog.under_style_combo.setCurrentIndex(transparent_index)

    assert not (dialog.under_color_edit.isEnabled())
    assert not (dialog.under_color_button.isEnabled())

    color_index = dialog.under_style_combo.findData(RangeStyleMode.COLOR.value)
    dialog.under_style_combo.setCurrentIndex(color_index)

    assert dialog.under_color_edit.isEnabled()
    assert dialog.under_color_button.isEnabled()


def test_apply_properties_saves_range_styles(
    qtbot,
):
    scale = make_scale()
    library = ColorScaleLibrary(scales=[scale])
    dialog = ColorScaleManagerDialog(library=library)
    qtbot.addWidget(dialog)

    under_index = dialog.under_style_combo.findData(RangeStyleMode.TRANSPARENT.value)
    dialog.under_style_combo.setCurrentIndex(under_index)

    over_index = dialog.over_style_combo.findData(RangeStyleMode.COLOR.value)
    dialog.over_style_combo.setCurrentIndex(over_index)
    dialog.over_color_edit.setText("#00ff00")

    dialog.apply_scale_properties()

    updated = library.get(scale.id)

    assert updated.under_style == (RangeStyle.transparent())
    assert updated.over_style == (RangeStyle.specified_color("#00ff00"))


def test_copy_preserves_range_styles(
    qtbot,
):
    scale = make_scale()
    library = ColorScaleLibrary(scales=[scale])
    dialog = ColorScaleManagerDialog(library=library)
    qtbot.addWidget(dialog)

    dialog.copy_selected_scale()

    assert len(library.scales) == 2

    copied = library.scales[1]

    assert copied.under_style == scale.under_style
    assert copied.over_style == scale.over_style


def test_manager_has_usable_default_size(
    qtbot,
):
    dialog = ColorScaleManagerDialog(library=ColorScaleLibrary(scales=[make_scale()]))
    qtbot.addWidget(dialog)

    assert dialog.width() >= 1100
    assert dialog.height() >= 780
    assert dialog.minimumWidth() >= 960
    assert dialog.minimumHeight() >= 700


def test_range_style_controls_have_usable_sizes(
    qtbot,
):
    dialog = ColorScaleManagerDialog(library=ColorScaleLibrary(scales=[make_scale()]))
    qtbot.addWidget(dialog)

    assert dialog.under_style_combo.minimumWidth() >= 180
    assert dialog.over_style_combo.minimumWidth() >= 180
    assert dialog.under_color_edit.minimumWidth() >= 140
    assert dialog.over_color_edit.minimumWidth() >= 140
    assert dialog.under_color_button.minimumWidth() >= 90
    assert dialog.over_color_button.minimumWidth() >= 90


def test_interval_table_does_not_overlap_buttons(
    qtbot,
):
    dialog = ColorScaleManagerDialog(library=ColorScaleLibrary(scales=[make_scale()]))

    qtbot.addWidget(dialog)

    dialog.show()
    qtbot.waitUntil(lambda: dialog.isVisible())

    table = dialog.interval_table
    button = dialog.add_interval_button

    table_bottom = table.mapTo(
        dialog,
        table.rect().bottomLeft(),
    ).y()

    button_top = button.mapTo(
        dialog,
        button.rect().topLeft(),
    ).y()

    gap = button_top - table_bottom

    assert gap > 0
    assert gap >= 6
