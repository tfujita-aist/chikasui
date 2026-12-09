from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtGui import (
    QColor,
    QImage,
)

from chikasui.spatial.tile_mosaic import (
    TileImageDecodeError,
    TileMosaicError,
    TileMosaicSizeError,
    build_tile_mosaic,
    load_tile_image,
)
from chikasui.spatial.tile_provider import (
    CachedTile,
    TileDownloadError,
    TileProvider,
)
from chikasui.spatial.tiles import (
    TileRange,
    tile_range_extent,
)

TEST_PROVIDER = TileProvider(
    id="test",
    name="Test Provider",
    url_template=("https://example.com/{z}/{x}/{y}.png"),
    minimum_zoom=0,
    maximum_zoom=22,
    attribution="Test attribution",
    terms_url="https://example.com/terms",
)


def write_solid_png(
    path,
    *,
    color: str,
    size: int = 256,
) -> None:
    image = QImage(
        size,
        size,
        QImage.Format_RGBA8888,
    )
    image.fill(QColor(color))

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    assert image.save(
        str(path),
        "PNG",
    )


@dataclass
class FakeTileCache:
    root: Path
    colors: dict[
        tuple[int, int, int],
        str,
    ]
    failed_tiles: set[tuple[int, int, int]] | None = None

    def get(
        self,
        provider,
        tile,
    ) -> CachedTile:
        key = (
            tile.zoom,
            tile.x,
            tile.y,
        )

        if self.failed_tiles is not None and key in self.failed_tiles:
            raise TileDownloadError(f"Unavailable tile {tile.path}")

        path = self.root / f"{tile.zoom}-{tile.x}-{tile.y}.png"

        write_solid_png(
            path,
            color=self.colors[key],
            size=provider.tile_size,
        )

        return CachedTile(
            provider=provider,
            coordinate=tile,
            path=path,
            from_cache=False,
        )


def test_load_tile_image_returns_rgba(
    tmp_path,
):
    path = tmp_path / "tile.png"

    write_solid_png(
        path,
        color="#ff0000",
    )

    image = load_tile_image(
        path,
        expected_size=256,
    )

    assert image.shape == (
        256,
        256,
        4,
    )
    assert image.dtype == np.uint8

    assert np.array_equal(
        image[0, 0],
        [255, 0, 0, 255],
    )


def test_load_tile_image_rejects_invalid_png(
    tmp_path,
):
    path = tmp_path / "broken.png"
    path.write_bytes(b"not an image")

    with pytest.raises(
        TileImageDecodeError,
        match="Could not decode",
    ):
        load_tile_image(
            path,
            expected_size=256,
        )


def test_load_tile_image_rejects_wrong_size(
    tmp_path,
):
    path = tmp_path / "small.png"

    write_solid_png(
        path,
        color="#ff0000",
        size=128,
    )

    with pytest.raises(
        TileImageDecodeError,
        match="256 x 256",
    ):
        load_tile_image(
            path,
            expected_size=256,
        )


def test_builds_two_by_two_mosaic(
    tmp_path,
):
    tile_range = TileRange(
        zoom=1,
        minimum_x=0,
        maximum_x=1,
        minimum_y=0,
        maximum_y=1,
    )

    cache = FakeTileCache(
        root=tmp_path,
        colors={
            (1, 0, 0): "#ff0000",
            (1, 1, 0): "#00ff00",
            (1, 0, 1): "#0000ff",
            (1, 1, 1): "#ffffff",
        },
    )

    mosaic = build_tile_mosaic(
        tile_range,
        provider=TEST_PROVIDER,
        cache=cache,
    )

    assert mosaic.image.shape == (
        512,
        512,
        4,
    )
    assert mosaic.is_complete
    assert mosaic.failures == ()

    assert np.array_equal(
        mosaic.image[0, 0],
        [255, 0, 0, 255],
    )
    assert np.array_equal(
        mosaic.image[0, 511],
        [0, 255, 0, 255],
    )
    assert np.array_equal(
        mosaic.image[511, 0],
        [0, 0, 255, 255],
    )
    assert np.array_equal(
        mosaic.image[511, 511],
        [255, 255, 255, 255],
    )

    assert mosaic.extent == pytest.approx(tile_range_extent(tile_range))


def test_partial_mosaic_keeps_failed_tile_transparent(
    tmp_path,
):
    tile_range = TileRange(
        zoom=1,
        minimum_x=0,
        maximum_x=1,
        minimum_y=0,
        maximum_y=0,
    )

    cache = FakeTileCache(
        root=tmp_path,
        colors={
            (1, 0, 0): "#ff0000",
            (1, 1, 0): "#00ff00",
        },
        failed_tiles={
            (1, 1, 0),
        },
    )

    mosaic = build_tile_mosaic(
        tile_range,
        provider=TEST_PROVIDER,
        cache=cache,
        allow_partial=True,
    )

    assert not mosaic.is_complete
    assert len(mosaic.failures) == 1

    assert np.array_equal(
        mosaic.image[0, 0],
        [255, 0, 0, 255],
    )
    assert np.array_equal(
        mosaic.image[0, 511],
        [0, 0, 0, 0],
    )


def test_partial_failure_can_be_rejected(
    tmp_path,
):
    tile_range = TileRange(
        zoom=1,
        minimum_x=0,
        maximum_x=1,
        minimum_y=0,
        maximum_y=0,
    )

    cache = FakeTileCache(
        root=tmp_path,
        colors={
            (1, 0, 0): "#ff0000",
            (1, 1, 0): "#00ff00",
        },
        failed_tiles={
            (1, 1, 0),
        },
    )

    with pytest.raises(
        TileMosaicError,
        match="Could not load tile",
    ):
        build_tile_mosaic(
            tile_range,
            provider=TEST_PROVIDER,
            cache=cache,
            allow_partial=False,
        )


def test_all_failed_tiles_raise_error(
    tmp_path,
):
    tile_range = TileRange(
        zoom=1,
        minimum_x=0,
        maximum_x=0,
        minimum_y=0,
        maximum_y=0,
    )

    cache = FakeTileCache(
        root=tmp_path,
        colors={
            (1, 0, 0): "#ff0000",
        },
        failed_tiles={
            (1, 0, 0),
        },
    )

    with pytest.raises(
        TileMosaicError,
        match="Could not create",
    ):
        build_tile_mosaic(
            tile_range,
            provider=TEST_PROVIDER,
            cache=cache,
        )


def test_mosaic_pixel_limit(
    tmp_path,
):
    tile_range = TileRange(
        zoom=1,
        minimum_x=0,
        maximum_x=1,
        minimum_y=0,
        maximum_y=1,
    )

    cache = FakeTileCache(
        root=tmp_path,
        colors={},
    )

    with pytest.raises(
        TileMosaicSizeError,
        match="maximum",
    ):
        build_tile_mosaic(
            tile_range,
            provider=TEST_PROVIDER,
            cache=cache,
            maximum_pixels=100,
        )


def test_mosaic_rejects_nonpositive_limit(
    tmp_path,
):
    tile_range = TileRange(
        zoom=0,
        minimum_x=0,
        maximum_x=0,
        minimum_y=0,
        maximum_y=0,
    )

    cache = FakeTileCache(
        root=tmp_path,
        colors={},
    )

    with pytest.raises(
        ValueError,
        match="greater than zero",
    ):
        build_tile_mosaic(
            tile_range,
            provider=TEST_PROVIDER,
            cache=cache,
            maximum_pixels=0,
        )
