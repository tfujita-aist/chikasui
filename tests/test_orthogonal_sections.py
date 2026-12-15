import numpy as np
import pytest

from chikasui.core.models import GridDefinition
from chikasui.visualization.orthogonal_sections import extract_section


def grid():
    return GridDefinition(
        nlay=2,
        nrow=2,
        ncol=2,
        delr=np.array([10.0, 20.0]),
        delc=np.array([5.0, 15.0]),
        top=np.array([[10.0, 12.0], [9.0, 11.0]]),
        botm=np.array([[[4.0, 5.0], [3.0, 4.0]], [[-2.0, -3.0], [-4.0, -5.0]]]),
        xorigin=100.0,
        yorigin=200.0,
        angrot=30.0,
    )


def test_front_geometry_and_values():
    g = grid()
    data = np.arange(8.0).reshape(2, 2, 2)
    section = extract_section(g, data, "front", 0)
    assert section.polygons.shape == (4, 4, 2)
    np.testing.assert_allclose(section.values, [0, 1, 4, 5])
    np.testing.assert_allclose(section.polygons[0], [[0, 4], [10, 4], [10, 10], [0, 10]])
    assert section.extent == (0, 30, -3, 12)


def test_side_geometry_and_values():
    section = extract_section(grid(), np.arange(8.0).reshape(2, 2, 2), "side", 1)
    np.testing.assert_allclose(section.values, [1, 3, 5, 7])
    np.testing.assert_allclose(section.polygons[1, :, 0], [5, 20, 20, 5])


def test_invalid_selection_and_shape():
    with pytest.raises(IndexError):
        extract_section(grid(), np.zeros((2, 2, 2)), "front", 2)
    with pytest.raises(ValueError, match="shape"):
        extract_section(grid(), np.zeros((2, 2)), "front", 0)


def test_model_reference_not_changed():
    g = grid()
    extract_section(g, np.zeros((2, 2, 2)), "side", 0)
    assert (g.xorigin, g.yorigin, g.angrot) == (100.0, 200.0, 30.0)
