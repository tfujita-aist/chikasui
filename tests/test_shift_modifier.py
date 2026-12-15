"""Regression tests for Qt mouse modifier detection."""

from types import SimpleNamespace

from PySide6.QtCore import Qt

from chikasui.gui import map_canvas


def test_shift_detected_from_qt_state(monkeypatch):
    monkeypatch.setattr(
        map_canvas,
        "QApplication",
        SimpleNamespace(keyboardModifiers=lambda: Qt.ShiftModifier),
    )
    assert map_canvas._shift_pressed(SimpleNamespace(key=None))


def test_shift_detected_from_matplotlib_fallback(monkeypatch):
    monkeypatch.setattr(
        map_canvas,
        "QApplication",
        SimpleNamespace(keyboardModifiers=lambda: Qt.NoModifier),
    )
    assert map_canvas._shift_pressed(SimpleNamespace(key="ctrl+shift"))


def test_shift_absent_without_modifiers(monkeypatch):
    monkeypatch.setattr(
        map_canvas,
        "QApplication",
        SimpleNamespace(keyboardModifiers=lambda: Qt.NoModifier),
    )
    assert not map_canvas._shift_pressed(SimpleNamespace(key=None))
