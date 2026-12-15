"""Integration checks for the orthogonal 2D section interface."""

from types import SimpleNamespace

import numpy as np
import pytest

from chikasui.core.models import GridDefinition
from chikasui.gui.main_window import MainWindow


def _grid():
    return GridDefinition(
        nlay=2,
        nrow=2,
        ncol=2,
        delr=np.array([10.0, 20.0]),
        delc=np.array([5.0, 15.0]),
        top=np.full((2, 2), 10.0),
        botm=np.array([np.full((2, 2), 3.0), np.full((2, 2), -4.0)]),
    )


def test_front_and_side_render(qtbot, monkeypatch):
    window = MainWindow()
    qtbot.addWidget(window)
    window.model_grid = _grid()
    window.result = SimpleNamespace(
        metadata=SimpleNamespace(label="Concentration"),
        get_array=lambda _time: np.arange(8.0).reshape(2, 2, 2),
    )
    window.time_combo.addItem("0", 0.0)
    monkeypatch.setattr(
        "chikasui.gui.main_window.QInputDialog.getInt", lambda *args, **kwargs: (1, True)
    )
    window.set_2d_section("front")
    assert window._section_plane == "front"
    assert window.canvas.axes.get_ylabel() == "Elevation"
    assert len(window.canvas.axes.collections) == 1
    window.set_2d_section("side")
    assert window._section_plane == "side"
    assert len(window.canvas.axes.collections) == 1
    window.fit_map_to_model()
    assert window.canvas.current_viewport().xmin == pytest.approx(0.0)
    window.set_2d_section("top")
    assert window._section_plane == "top"


def test_cancel_preserves_section(qtbot, monkeypatch):
    window = MainWindow()
    qtbot.addWidget(window)
    window.model_grid = _grid()
    window.result = SimpleNamespace(
        metadata=SimpleNamespace(label="Test"), get_array=lambda _time: np.zeros((2, 2, 2))
    )
    window.time_combo.addItem("0", 0.0)
    monkeypatch.setattr(
        "chikasui.gui.main_window.QInputDialog.getInt", lambda *args, **kwargs: (1, False)
    )
    window.set_2d_section("front")
    assert window._section_plane == "top"
