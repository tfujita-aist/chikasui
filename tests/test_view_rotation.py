"""Tests for the pure 2D map-view rotation geometry."""

import math

import numpy as np
import pytest

from chikasui.visualization.view_rotation import (
    normalize_rotation_degrees,
    rotate_points,
    unrotate_points,
    visible_unrotated_extent,
)


def test_clockwise_rotation_90_degrees():
    x, y = rotate_points(1.0, 0.0, center_x=0.0, center_y=0.0, clockwise_degrees=90.0)
    assert float(x) == pytest.approx(0.0, abs=1e-12)
    assert float(y) == pytest.approx(-1.0)


def test_rotation_around_nonzero_center():
    x, y = rotate_points(11.0, 20.0, center_x=10.0, center_y=20.0, clockwise_degrees=180.0)
    assert float(x) == pytest.approx(9.0)
    assert float(y) == pytest.approx(20.0)


def test_inverse_rotation_recovers_points():
    original_x = np.array([1.0, 2.0, 3.0])
    original_y = np.array([4.0, 5.0, 6.0])
    x, y = rotate_points(original_x, original_y, center_x=2.0, center_y=5.0, clockwise_degrees=37.0)
    recovered_x, recovered_y = unrotate_points(
        x, y, center_x=2.0, center_y=5.0, clockwise_degrees=37.0
    )
    np.testing.assert_allclose(recovered_x, original_x, atol=1e-12)
    np.testing.assert_allclose(recovered_y, original_y, atol=1e-12)
    np.testing.assert_array_equal(original_x, [1.0, 2.0, 3.0])


def test_rotation_preserves_distance():
    x, y = rotate_points(3.0, 4.0, center_x=0.0, center_y=0.0, clockwise_degrees=25.0)
    assert math.hypot(float(x), float(y)) == pytest.approx(5.0)


def test_rotated_viewport_requires_wider_tile_coverage():
    xmin, xmax, ymin, ymax = visible_unrotated_extent(
        (-1.0, 1.0, -1.0, 1.0), center_x=0.0, center_y=0.0, clockwise_degrees=45.0
    )
    assert xmin == pytest.approx(-math.sqrt(2.0))
    assert xmax == pytest.approx(math.sqrt(2.0))
    assert ymin == pytest.approx(-math.sqrt(2.0))
    assert ymax == pytest.approx(math.sqrt(2.0))


def test_normalize_rotation():
    assert normalize_rotation_degrees(-30.0) == pytest.approx(330.0)
    assert normalize_rotation_degrees(390.0) == pytest.approx(30.0)


@pytest.mark.parametrize("angle", [math.nan, math.inf, -math.inf])
def test_nonfinite_rotation_rejected(angle):
    with pytest.raises(ValueError, match="finite"):
        normalize_rotation_degrees(angle)
