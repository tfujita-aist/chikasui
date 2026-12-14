import pytest

from chikasui.gui.dialogs.window_boundaries import (
    WindowBoundariesDialog,
)
from chikasui.gui.map_canvas import MapViewState


def test_dialog_initializes_from_viewport(
    qtbot,
):
    viewport = MapViewState(
        xmin=100.0,
        xmax=200.0,
        ymin=300.0,
        ymax=400.0,
    )

    dialog = WindowBoundariesDialog(
        viewport=viewport,
        crs_name="EPSG:3857",
    )
    qtbot.addWidget(dialog)

    assert dialog.minimum_x_spin.value() == pytest.approx(100.0)
    assert dialog.maximum_x_spin.value() == pytest.approx(200.0)
    assert dialog.minimum_y_spin.value() == pytest.approx(300.0)
    assert dialog.maximum_y_spin.value() == pytest.approx(400.0)


def test_dialog_accepts_valid_boundaries(
    qtbot,
):
    dialog = WindowBoundariesDialog(
        viewport=MapViewState(
            xmin=0.0,
            xmax=100.0,
            ymin=0.0,
            ymax=100.0,
        ),
        crs_name="EPSG:3857",
    )
    qtbot.addWidget(dialog)

    dialog.minimum_x_spin.setValue(10.0)
    dialog.maximum_x_spin.setValue(50.0)
    dialog.minimum_y_spin.setValue(20.0)
    dialog.maximum_y_spin.setValue(80.0)

    dialog._apply()

    assert dialog.selected_viewport == MapViewState(
        xmin=10.0,
        xmax=50.0,
        ymin=20.0,
        ymax=80.0,
    )
