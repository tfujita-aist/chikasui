import math

import pytest

from chikasui.spatial.tiles import (
    DEFAULT_TILE_SIZE,
    WEB_MERCATOR_HALF_WORLD,
    WEB_MERCATOR_WORLD_SIZE,
    TileCalculationError,
    TileCoordinate,
    TooManyTilesError,
    choose_zoom_for_extent,
    meters_per_pixel,
    tile_bounds,
    tile_range_extent,
    tile_range_for_extent,
    tile_span,
    web_mercator_to_tile,
)


def test_zoom_zero_tile():
    tile = TileCoordinate(
        zoom=0,
        x=0,
        y=0,
    )

    assert tile.path == "0/0/0"


def test_zoom_zero_tile_bounds_cover_world():
    extent = tile_bounds(
        TileCoordinate(
            zoom=0,
            x=0,
            y=0,
        )
    )

    assert extent == pytest.approx(
        (
            -WEB_MERCATOR_HALF_WORLD,
            WEB_MERCATOR_HALF_WORLD,
            -WEB_MERCATOR_HALF_WORLD,
            WEB_MERCATOR_HALF_WORLD,
        )
    )


def test_zoom_one_tile_span_is_half_world():
    assert tile_span(1) == pytest.approx(WEB_MERCATOR_WORLD_SIZE / 2.0)


def test_zoom_zero_metres_per_pixel():
    assert meters_per_pixel(0) == pytest.approx(WEB_MERCATOR_WORLD_SIZE / DEFAULT_TILE_SIZE)


def test_metres_per_pixel_halves_each_zoom():
    assert meters_per_pixel(10) == pytest.approx(meters_per_pixel(9) / 2.0)


def test_world_origin_at_zoom_one():
    tile = web_mercator_to_tile(
        0.0,
        0.0,
        zoom=1,
    )

    assert tile == TileCoordinate(
        zoom=1,
        x=1,
        y=1,
    )


def test_northwest_world_corner():
    tile = web_mercator_to_tile(
        -WEB_MERCATOR_HALF_WORLD,
        WEB_MERCATOR_HALF_WORLD,
        zoom=3,
    )

    assert tile == TileCoordinate(
        zoom=3,
        x=0,
        y=0,
    )


def test_southeast_world_corner_is_clamped():
    tile = web_mercator_to_tile(
        WEB_MERCATOR_HALF_WORLD,
        -WEB_MERCATOR_HALF_WORLD,
        zoom=3,
    )

    assert tile == TileCoordinate(
        zoom=3,
        x=7,
        y=7,
    )


def test_coordinate_outside_world_is_clamped():
    tile = web_mercator_to_tile(
        1.0e30,
        -1.0e30,
        zoom=2,
    )

    assert tile == TileCoordinate(
        zoom=2,
        x=3,
        y=3,
    )


def test_tile_range_for_whole_world_at_zoom_one():
    result = tile_range_for_extent(
        (
            -WEB_MERCATOR_HALF_WORLD,
            WEB_MERCATOR_HALF_WORLD,
            -WEB_MERCATOR_HALF_WORLD,
            WEB_MERCATOR_HALF_WORLD,
        ),
        zoom=1,
        maximum_tile_count=None,
    )

    assert result.minimum_x == 0
    assert result.maximum_x == 1
    assert result.minimum_y == 0
    assert result.maximum_y == 1
    assert result.tile_count == 4


def test_exact_half_world_does_not_add_adjacent_tile():
    result = tile_range_for_extent(
        (
            -WEB_MERCATOR_HALF_WORLD,
            0.0,
            0.0,
            WEB_MERCATOR_HALF_WORLD,
        ),
        zoom=1,
    )

    assert result.minimum_x == 0
    assert result.maximum_x == 0
    assert result.minimum_y == 0
    assert result.maximum_y == 0
    assert result.tile_count == 1


def test_tile_range_tiles_are_in_display_order():
    result = tile_range_for_extent(
        (
            -WEB_MERCATOR_HALF_WORLD,
            WEB_MERCATOR_HALF_WORLD,
            -WEB_MERCATOR_HALF_WORLD,
            WEB_MERCATOR_HALF_WORLD,
        ),
        zoom=1,
        maximum_tile_count=None,
    )

    assert result.tiles() == (
        TileCoordinate(1, 0, 0),
        TileCoordinate(1, 1, 0),
        TileCoordinate(1, 0, 1),
        TileCoordinate(1, 1, 1),
    )


def test_tile_range_extent_covers_range():
    tile_range = tile_range_for_extent(
        (
            -1000.0,
            1000.0,
            -1000.0,
            1000.0,
        ),
        zoom=10,
    )

    extent = tile_range_extent(tile_range)

    assert extent[0] <= -1000.0
    assert extent[1] >= 1000.0
    assert extent[2] <= -1000.0
    assert extent[3] >= 1000.0


def test_tile_count_limit():
    with pytest.raises(
        TooManyTilesError,
        match="maximum is 1",
    ):
        tile_range_for_extent(
            (
                -WEB_MERCATOR_HALF_WORLD,
                WEB_MERCATOR_HALF_WORLD,
                -WEB_MERCATOR_HALF_WORLD,
                WEB_MERCATOR_HALF_WORLD,
            ),
            zoom=1,
            maximum_tile_count=1,
        )


def test_choose_zoom_for_world_in_one_tile():
    zoom = choose_zoom_for_extent(
        (
            -WEB_MERCATOR_HALF_WORLD,
            WEB_MERCATOR_HALF_WORLD,
            -WEB_MERCATOR_HALF_WORLD,
            WEB_MERCATOR_HALF_WORLD,
        ),
        viewport_width=256,
        viewport_height=256,
    )

    assert zoom == 0


def test_choose_zoom_for_quarter_world():
    zoom = choose_zoom_for_extent(
        (
            -WEB_MERCATOR_HALF_WORLD,
            0.0,
            0.0,
            WEB_MERCATOR_HALF_WORLD,
        ),
        viewport_width=256,
        viewport_height=256,
    )

    assert zoom == 1


def test_choose_zoom_is_clamped():
    zoom = choose_zoom_for_extent(
        (
            -1.0,
            1.0,
            -1.0,
            1.0,
        ),
        viewport_width=1000,
        viewport_height=1000,
        maximum_zoom=12,
    )

    assert zoom == 12


def test_invalid_tile_coordinate_is_rejected():
    with pytest.raises(
        TileCalculationError,
        match="Tile X",
    ):
        TileCoordinate(
            zoom=2,
            x=4,
            y=0,
        )


def test_invalid_extent_is_rejected():
    with pytest.raises(
        TileCalculationError,
        match="xmax",
    ):
        tile_range_for_extent(
            (
                10.0,
                0.0,
                0.0,
                10.0,
            ),
            zoom=1,
        )


def test_nonfinite_coordinate_is_rejected():
    with pytest.raises(
        TileCalculationError,
        match="must be finite",
    ):
        web_mercator_to_tile(
            math.nan,
            0.0,
            zoom=1,
        )


def test_invalid_viewport_is_rejected():
    with pytest.raises(
        TileCalculationError,
        match="viewport_width",
    ):
        choose_zoom_for_extent(
            (
                -100.0,
                100.0,
                -100.0,
                100.0,
            ),
            viewport_width=0,
            viewport_height=500,
        )


def test_minimum_zoom_cannot_exceed_maximum():
    with pytest.raises(
        TileCalculationError,
        match="minimum_zoom",
    ):
        choose_zoom_for_extent(
            (
                -100.0,
                100.0,
                -100.0,
                100.0,
            ),
            viewport_width=500,
            viewport_height=500,
            minimum_zoom=12,
            maximum_zoom=10,
        )
