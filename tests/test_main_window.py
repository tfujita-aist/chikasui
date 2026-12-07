from pathlib import Path

import numpy as np
import pytest

from chikasui.gui.main_window import MainWindow
from chikasui.readers.modpath import (
    EndpointResult,
    PathlineResult,
)


def test_invalid_manual_range_is_restored(qtbot):
    window = MainWindow()
    qtbot.addWidget(window)

    window.auto_range_check.setChecked(False)

    window._color_scale.minimum = 0.0
    window._color_scale.maximum = 1.0

    window.minimum_spin.setValue(0.8)
    window.maximum_spin.setValue(0.5)

    window._commit_color_range()

    assert window.minimum_spin.value() == pytest.approx(0.0)
    assert window.maximum_spin.value() == pytest.approx(1.0)


def test_invalid_log_scale_toggle_is_restored(qtbot):
    window = MainWindow()
    qtbot.addWidget(window)

    window.auto_range_check.setChecked(False)

    window._color_scale.minimum = 0.0
    window._color_scale.maximum = 1.0
    window._color_scale.logarithmic = False

    window.minimum_spin.setValue(0.0)
    window.maximum_spin.setValue(1.0)

    window.log_check.setChecked(True)

    assert not window.log_check.isChecked()
    assert window.minimum_spin.value() == pytest.approx(0.0)
    assert window.maximum_spin.value() == pytest.approx(1.0)


def test_refresh_view_ignores_pathline_result(qtbot):
    window = MainWindow()
    qtbot.addWidget(window)

    window.result = PathlineResult(
        path=Path("model.pth"),
        particles=[
            np.array(
                [(1,)],
                dtype=[("particleid", int)],
            ),
        ],
    )

    window.refresh_view()


def test_refresh_view_ignores_endpoint_result(qtbot):
    window = MainWindow()
    qtbot.addWidget(window)

    window.result = EndpointResult(
        path=Path("model.ept"),
        endpoints=np.array(
            [(1,)],
            dtype=[("particleid", int)],
        ),
    )

    window.refresh_view()
