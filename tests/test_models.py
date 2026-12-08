import numpy as np
import pytest

from chikasui.core.models import (
    GridDefinition,
)


def make_grid(
    *,
    xorigin: float = 100.0,
    yorigin: float = 200.0,
    angrot: float = 0.0,
    crs: str | None = "EPSG:6677",
) -> GridDefinition:
    return GridDefinition(
        nlay=1,
        nrow=2,
        ncol=3,
        delr=np.array([10.0, 20.0, 30.0]),
        delc=np.array([5.0, 15.0]),
        top=np.zeros((2, 3)),
        botm=np.zeros((1, 2, 3)),
        xorigin=xorigin,
        yorigin=yorigin,
        angrot=angrot,
        crs=crs,
    )


def test_grid_extent():
    grid = make_grid()

    assert grid.extent == (100.0, 160.0, 200.0, 220.0)


def test_local_cell_edges():
    grid = make_grid()

    assert np.allclose(
        grid.x_edges_local,
        [0.0, 10.0, 30.0, 60.0],
    )
    assert np.allclose(
        grid.y_edges_local,
        [20.0, 15.0, 0.0],
    )


def test_local_cell_centers():
    grid = make_grid()

    assert np.allclose(
        grid.x_centers_local,
        [5.0, 20.0, 45.0],
    )
    assert np.allclose(
        grid.y_centers_local,
        [17.5, 7.5],
    )


def test_cell_center_without_rotation():
    grid = make_grid()

    assert grid.cell_center(
        0,
        0,
    ) == (
        105.0,
        217.5,
    )

    assert grid.cell_center(
        1,
        2,
    ) == (
        145.0,
        207.5,
    )


def test_cell_center_with_rotation():
    grid = make_grid(
        xorigin=100.0,
        yorigin=200.0,
        angrot=90.0,
    )

    x, y = grid.cell_center(
        0,
        0,
    )

    assert x == pytest.approx(82.5)
    assert y == pytest.approx(205.0)


def test_world_local_round_trip():
    grid = make_grid(
        angrot=27.5,
    )

    world_x, world_y = grid.local_to_world(
        20.0,
        7.5,
    )
    local_x, local_y = grid.world_to_local(
        world_x,
        world_y,
    )

    assert float(local_x) == pytest.approx(20.0)
    assert float(local_y) == pytest.approx(7.5)


def test_row_column_from_world():
    grid = make_grid(
        angrot=32.0,
    )

    x, y = grid.cell_center(
        1,
        2,
    )

    assert grid.row_column_from_world(
        x,
        y,
    ) == (
        1,
        2,
    )


def test_world_coordinate_outside_grid():
    grid = make_grid()

    assert (
        grid.row_column_from_world(
            99.0,
            200.0,
        )
        is None
    )

    assert (
        grid.row_column_from_world(
            100.0,
            221.0,
        )
        is None
    )


def test_rotated_grid_extent():
    grid = make_grid(
        xorigin=0.0,
        yorigin=0.0,
        angrot=90.0,
    )

    xmin, xmax, ymin, ymax = grid.extent

    assert xmin == pytest.approx(-20.0)
    assert xmax == pytest.approx(0.0)
    assert ymin == pytest.approx(0.0)
    assert ymax == pytest.approx(60.0)


def test_cell_vertices_without_rotation():
    grid = make_grid(
        xorigin=0.0,
        yorigin=0.0,
    )

    assert grid.cell_vertices(
        0,
        0,
    ) == (
        (0.0, 15.0),
        (10.0, 15.0),
        (10.0, 20.0),
        (0.0, 20.0),
    )


def test_grid_rejects_invalid_delr_shape():
    with pytest.raises(
        ValueError,
        match="delr shape",
    ):
        GridDefinition(
            nlay=1,
            nrow=2,
            ncol=3,
            delr=np.array([10.0, 20.0]),
            delc=np.array([5.0, 15.0]),
            top=np.zeros((2, 3)),
            botm=np.zeros((1, 2, 3)),
        )


def test_grid_rejects_nonpositive_cell_width():
    with pytest.raises(
        ValueError,
        match="greater than zero",
    ):
        GridDefinition(
            nlay=1,
            nrow=1,
            ncol=2,
            delr=np.array([10.0, 0.0]),
            delc=np.array([5.0]),
            top=np.zeros((1, 2)),
            botm=np.zeros((1, 1, 2)),
        )


def test_grid_rejects_empty_crs():
    with pytest.raises(
        ValueError,
        match="non-empty string",
    ):
        make_grid(
            crs="",
        )


def test_edge_coordinate_arrays_without_rotation():
    grid = make_grid(
        xorigin=100.0,
        yorigin=200.0,
        angrot=0.0,
    )

    world_x, world_y = grid.edge_coordinates

    assert world_x.shape == (3, 4)
    assert world_y.shape == (3, 4)

    assert np.allclose(
        world_x,
        [
            [100.0, 110.0, 130.0, 160.0],
            [100.0, 110.0, 130.0, 160.0],
            [100.0, 110.0, 130.0, 160.0],
        ],
    )

    assert np.allclose(
        world_y,
        [
            [220.0, 220.0, 220.0, 220.0],
            [215.0, 215.0, 215.0, 215.0],
            [200.0, 200.0, 200.0, 200.0],
        ],
    )


def test_center_coordinate_arrays_without_rotation():
    grid = make_grid(
        xorigin=100.0,
        yorigin=200.0,
        angrot=0.0,
    )

    world_x, world_y = grid.center_coordinates

    assert world_x.shape == (2, 3)
    assert world_y.shape == (2, 3)

    assert np.allclose(
        world_x,
        [
            [105.0, 120.0, 145.0],
            [105.0, 120.0, 145.0],
        ],
    )

    assert np.allclose(
        world_y,
        [
            [217.5, 217.5, 217.5],
            [207.5, 207.5, 207.5],
        ],
    )


def test_rotated_coordinate_arrays():
    grid = make_grid(
        xorigin=100.0,
        yorigin=200.0,
        angrot=90.0,
    )

    edge_x, edge_y = grid.edge_coordinates
    center_x, center_y = grid.center_coordinates

    assert edge_x.shape == (3, 4)
    assert edge_y.shape == (3, 4)
    assert center_x.shape == (2, 3)
    assert center_y.shape == (2, 3)

    assert edge_x[0, 0] == pytest.approx(80.0)
    assert edge_y[0, 0] == pytest.approx(200.0)


def test_grid_accepts_matching_array_shape():
    grid = make_grid()

    grid.validate_array_shape(np.zeros((2, 3)))


def test_grid_rejects_mismatched_array_shape():
    grid = make_grid()

    with pytest.raises(
        ValueError,
        match="does not match model grid",
    ):
        grid.validate_array_shape(np.zeros((3, 2)))
