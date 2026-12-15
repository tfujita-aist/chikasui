"""Tests for shared 2D and 3D view-state definitions."""

import math
from dataclasses import replace

import pytest

from chikasui.visualization.view_state import (
    MapViewState,
    Quaternion,
    View2DState,
    View3DState,
    ViewMode,
    ViewPlane,
    ViewState,
)


def test_default_view_state_is_valid():
    state = ViewState()
    state.validate()
    assert state.mode is ViewMode.TWO_D
    assert state.view_2d.plane is ViewPlane.TOP
    assert state.view_2d.rotation_degrees == 0.0
    assert state.view_2d.viewport is None
    assert state.view_3d.parallel_projection is True
    assert state.view_3d.orientation == Quaternion()


def test_viewport_accepts_inverted_axes():
    MapViewState(10.0, 0.0, 20.0, 0.0).validate()


@pytest.mark.parametrize(
    "viewport",
    [
        MapViewState(1.0, 1.0, 0.0, 10.0),
        MapViewState(0.0, 10.0, 5.0, 5.0),
        MapViewState(math.nan, 10.0, 0.0, 10.0),
        MapViewState(0.0, math.inf, 0.0, 10.0),
    ],
)
def test_viewport_rejects_invalid_limits(viewport):
    with pytest.raises(ValueError, match="viewport"):
        viewport.validate()


def test_quaternion_normalization():
    assert Quaternion(w=2.0).normalized() == Quaternion()


def test_quaternion_normalization_does_not_modify_original():
    source = Quaternion(w=2.0)
    source.normalized()
    assert source.w == 2.0


@pytest.mark.parametrize(
    "quaternion, message",
    [
        (Quaternion(0.0, 0.0, 0.0, 0.0), "nonzero"),
        (Quaternion(math.nan, 0.0, 0.0, 0.0), "finite"),
    ],
)
def test_quaternion_rejects_invalid_components(quaternion, message):
    with pytest.raises(ValueError, match=message):
        quaternion.normalized()


def test_quaternion_requires_unit_magnitude():
    with pytest.raises(ValueError, match="unit quaternion"):
        Quaternion(w=2.0).validate()


def test_2d_state_accepts_rotation_and_viewport():
    state = View2DState(
        plane=ViewPlane.FRONT,
        rotation_degrees=30.0,
        viewport=MapViewState(100.0, 200.0, 300.0, 400.0),
    )
    state.validate()
    assert state.rotation_degrees == pytest.approx(30.0)


def test_2d_state_rejects_invalid_plane_type():
    with pytest.raises(TypeError, match="Invalid 2D view plane"):
        View2DState(plane="top").validate()


def test_2d_state_rejects_nonfinite_rotation():
    with pytest.raises(ValueError, match="finite"):
        View2DState(rotation_degrees=math.inf).validate()


def test_3d_state_rejects_coincident_camera_and_target():
    with pytest.raises(ValueError, match="must differ"):
        View3DState(camera_position=(0.0, 0.0, 0.0)).validate()


def test_3d_state_rejects_nonfinite_camera_coordinates():
    with pytest.raises(ValueError, match="finite"):
        View3DState(camera_position=(math.inf, 1.0, 1.0)).validate()


def test_3d_state_rejects_nonunit_orientation():
    with pytest.raises(ValueError, match="unit quaternion"):
        View3DState(orientation=Quaternion(w=2.0)).validate()


def test_view_state_rejects_invalid_mode_type():
    with pytest.raises(TypeError, match="Invalid view mode"):
        ViewState(mode="2d").validate()


def test_2d_and_3d_states_remain_independent():
    original = ViewState()
    changed = replace(
        original,
        mode=ViewMode.THREE_D,
        view_3d=View3DState(camera_position=(10.0, 20.0, 30.0)),
    )
    changed.validate()
    assert changed.view_2d == original.view_2d
    assert original.mode is ViewMode.TWO_D
    assert changed.mode is ViewMode.THREE_D
    assert changed.view_3d.camera_position == (10.0, 20.0, 30.0)
