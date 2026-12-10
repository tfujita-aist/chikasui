import numpy as np
import pytest
from pyproj import CRS

from chikasui.core.models import (
    GridDefinition,
)
from chikasui.spatial.transform import (
    WEB_MERCATOR_CRS,
    CoordinateTransformError,
    create_transformer,
    crs_display_name,
    normalize_crs,
    transform_coordinates,
    transform_grid_centers,
    transform_grid_edges,
    transform_grid_extent,
)


def make_geographic_grid(
    *,
    crs: str | None = "EPSG:4326",
) -> GridDefinition:
    return GridDefinition(
        nlay=1,
        nrow=2,
        ncol=2,
        delr=np.array(
            [0.5, 0.5],
            dtype=float,
        ),
        delc=np.array(
            [0.5, 0.5],
            dtype=float,
        ),
        top=np.zeros(
            (2, 2),
            dtype=float,
        ),
        botm=np.zeros(
            (1, 2, 2),
            dtype=float,
        ),
        xorigin=139.0,
        yorigin=35.0,
        angrot=0.0,
        crs=crs,
    )


def test_normalize_epsg_crs():
    assert normalize_crs(" epsg:3857 ") == "EPSG:3857"


def test_normalize_rejects_empty_crs():
    with pytest.raises(
        CoordinateTransformError,
        match="must not be empty",
    ):
        normalize_crs("")


def test_normalize_rejects_invalid_crs():
    with pytest.raises(
        CoordinateTransformError,
        match="Invalid CRS",
    ):
        normalize_crs("not-a-real-crs")


def test_create_transformer_uses_xy_order():
    transformer = create_transformer(
        "EPSG:4326",
        WEB_MERCATOR_CRS,
    )

    x, y = transformer.transform(
        1.0,
        0.0,
        errcheck=True,
    )

    assert x == pytest.approx(
        111319.490793,
        rel=1.0e-8,
    )
    assert y == pytest.approx(
        0.0,
        abs=1.0e-9,
    )


def test_transform_scalar_coordinates():
    x, y = transform_coordinates(
        1.0,
        0.0,
        source_crs="EPSG:4326",
        target_crs=WEB_MERCATOR_CRS,
    )

    assert x.shape == ()
    assert y.shape == ()

    assert float(x) == pytest.approx(
        111319.490793,
        rel=1.0e-8,
    )
    assert float(y) == pytest.approx(
        0.0,
        abs=1.0e-9,
    )


def test_transform_array_coordinates():
    longitude = np.array([0.0, 1.0])
    latitude = np.array([0.0, 0.0])

    x, y = transform_coordinates(
        longitude,
        latitude,
        source_crs="EPSG:4326",
        target_crs=WEB_MERCATOR_CRS,
    )

    assert x.shape == (2,)
    assert y.shape == (2,)

    assert x[0] == pytest.approx(
        0.0,
        abs=1.0e-9,
    )
    assert x[1] == pytest.approx(
        111319.490793,
        rel=1.0e-8,
    )
    assert np.allclose(
        y,
        0.0,
        atol=1.0e-9,
    )


def test_transform_broadcasts_coordinates():
    x, y = transform_coordinates(
        np.array(
            [
                [0.0],
                [1.0],
            ]
        ),
        np.array([0.0, 1.0, 2.0]),
        source_crs="EPSG:4326",
        target_crs=WEB_MERCATOR_CRS,
    )

    assert x.shape == (2, 3)
    assert y.shape == (2, 3)


def test_transform_rejects_nonfinite_input():
    with pytest.raises(
        CoordinateTransformError,
        match="X coordinates must be finite",
    ):
        transform_coordinates(
            np.nan,
            0.0,
            source_crs="EPSG:4326",
            target_crs=WEB_MERCATOR_CRS,
        )


def test_transform_grid_edges():
    grid = make_geographic_grid()

    edge_x, edge_y = transform_grid_edges(
        grid,
        target_crs=WEB_MERCATOR_CRS,
    )

    assert edge_x.shape == (3, 3)
    assert edge_y.shape == (3, 3)

    assert np.all(np.isfinite(edge_x))
    assert np.all(np.isfinite(edge_y))


def test_transform_grid_centers():
    grid = make_geographic_grid()

    center_x, center_y = transform_grid_centers(
        grid,
        target_crs=WEB_MERCATOR_CRS,
    )

    assert center_x.shape == (2, 2)
    assert center_y.shape == (2, 2)

    assert np.all(np.isfinite(center_x))
    assert np.all(np.isfinite(center_y))


def test_transform_grid_extent():
    grid = make_geographic_grid()

    xmin, xmax, ymin, ymax = transform_grid_extent(
        grid,
        target_crs=WEB_MERCATOR_CRS,
    )

    assert xmin < xmax
    assert ymin < ymax
    assert xmin > 1.0e7
    assert ymin > 1.0e6


@pytest.mark.parametrize(
    "function",
    [
        transform_grid_edges,
        transform_grid_centers,
        transform_grid_extent,
    ],
)
def test_grid_transform_requires_crs(
    function,
):
    grid = make_geographic_grid(crs=None)

    with pytest.raises(
        CoordinateTransformError,
        match="does not have a CRS",
    ):
        function(
            grid,
            target_crs=WEB_MERCATOR_CRS,
        )


def test_transform_extent_rejects_negative_densification():
    grid = make_geographic_grid()

    with pytest.raises(
        ValueError,
        match="must not be negative",
    ):
        transform_grid_extent(
            grid,
            target_crs=WEB_MERCATOR_CRS,
            densify_points=-1,
        )


def test_crs_display_name_uses_authority():
    assert crs_display_name("EPSG:6683") == "EPSG:6683"


def test_crs_display_name_uses_name_without_authority():
    crs = CRS.from_epsg(6683).to_wkt()

    assert crs_display_name(crs) in {
        "EPSG:6683",
        ("JGD2011 / Japan Plane Rectangular CS XV"),
    }


def test_crs_display_name_handles_none():
    assert crs_display_name(None) == "Not defined"
