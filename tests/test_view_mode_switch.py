"""Tests for 2D/3D view switching without an OpenGL context."""

from chikasui.gui.main_window import MainWindow


def test_2d_view_is_initial_mode(qtbot):
    window = MainWindow()
    qtbot.addWidget(window)
    assert window.tabs.currentWidget() is window.canvas
    assert window.view_2d_action.isChecked()
    assert not window.view_3d_action.isChecked()


def test_switch_to_3d_and_back(qtbot, monkeypatch):
    window = MainWindow()
    qtbot.addWidget(window)
    requested = []
    monkeypatch.setattr(window.view3d, "show_grid", requested.append)
    window.set_display_mode("3d")
    assert window.tabs.currentWidget() is window.view3d
    assert requested == [window.model_grid]
    assert window.view_3d_action.isChecked()
    window.set_display_mode("2d")
    assert window.tabs.currentWidget() is window.canvas
    assert window.view_2d_action.isChecked()


def test_missing_3d_dependency_falls_back_to_2d(qtbot, monkeypatch):
    window = MainWindow()
    qtbot.addWidget(window)

    def unavailable(_grid):
        raise RuntimeError("3D display unavailable")

    monkeypatch.setattr(window.view3d, "show_grid", unavailable)
    window.set_display_mode("3d")
    assert window.tabs.currentWidget() is window.canvas
    assert window.view_2d_action.isChecked()
