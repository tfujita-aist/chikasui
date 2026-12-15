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


def test_3d_mode_disables_2d_only_actions(qtbot, monkeypatch):
    window = MainWindow()
    qtbot.addWidget(window)
    monkeypatch.setattr(window.view3d, "show_grid", lambda _grid: None)
    window.set_display_mode("3d")
    assert not window.rotate_view_action.isEnabled()
    assert not window.reset_view_rotation_action.isEnabled()
    assert not window.set_window_boundaries_action.isEnabled()
    assert not window.select_window_action.isEnabled()
    window.set_display_mode("2d")
    assert window.rotate_view_action.isEnabled()
    assert window.reset_view_rotation_action.isEnabled()
    assert window.set_window_boundaries_action.isEnabled()
    assert window.select_window_action.isEnabled()


def test_3d_fit_uses_3d_camera_not_2d_canvas(qtbot, monkeypatch):
    window = MainWindow()
    qtbot.addWidget(window)
    monkeypatch.setattr(window.view3d, "show_grid", lambda _grid: None)
    window.set_display_mode("3d")
    fitted = []
    monkeypatch.setattr(window.view3d, "fit_to_model", lambda: fitted.append(True))
    window.fit_map_to_model()
    assert fitted == [True]


def test_reset_3d_orientation_routes_to_3d_view(qtbot, monkeypatch):
    window = MainWindow()
    qtbot.addWidget(window)
    monkeypatch.setattr(window.view3d, "show_grid", lambda _grid: None)
    window.set_display_mode("3d")
    calls = []
    monkeypatch.setattr(window.view3d, "reset_camera_orientation", lambda: calls.append(True))
    window.reset_3d_view_orientation()
    assert calls == [True]


def test_standard_3d_view_actions_are_mode_specific(qtbot, monkeypatch):
    window = MainWindow()
    qtbot.addWidget(window)
    assert set(window.standard_view_actions) == {"top", "front", "side"}
    assert all(not action.isEnabled() for action in window.standard_view_actions.values())
    monkeypatch.setattr(window.view3d, "show_grid", lambda _grid: None)
    window.set_display_mode("3d")
    # Without an initialized VTK plotter, camera actions stay disabled.
    assert all(not action.isEnabled() for action in window.standard_view_actions.values())
    window.set_display_mode("2d")
    assert all(not action.isEnabled() for action in window.standard_view_actions.values())


def test_standard_3d_view_routes_to_renderer(qtbot, monkeypatch):
    window = MainWindow()
    qtbot.addWidget(window)
    monkeypatch.setattr(window.view3d, "show_grid", lambda _grid: None)
    window.set_display_mode("3d")
    called = []
    monkeypatch.setattr(window.view3d, "set_standard_view", called.append)
    window.set_standard_3d_view("front")
    assert called == ["front"]
