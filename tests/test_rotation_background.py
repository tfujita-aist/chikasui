"""Regression tests for rotated map background tile coverage."""

import math

import numpy as np
import pytest

from chikasui.gui.map_canvas import MapCanvas, MapViewState


def test_rotated_viewport_expands_source_coverage(qtbot):
    canvas = MapCanvas()
    qtbot.addWidget(canvas)
    canvas.show_array(np.arange(4).reshape(2, 2), title="Coverage", contours=False)
    canvas.set_viewport(MapViewState(-1.0, 1.0, -1.0, 1.0))
    canvas.set_view_rotation(45.0)
    extent = canvas.current_unrotated_extent()
    assert extent == pytest.approx((-math.sqrt(2), math.sqrt(2), -math.sqrt(2), math.sqrt(2)))
