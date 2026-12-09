from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from PySide6.QtGui import QImage

from chikasui.spatial.tile_provider import (
    CachedTile,
    TileCache,
    TileProvider,
    TileProviderError,
)
from chikasui.spatial.tiles import (
    Extent,
    TileCoordinate,
    TileRange,
    tile_range_extent,
)

DEFAULT_MAX_MOSAIC_PIXELS = 4096 * 4096


class TileMosaicError(ValueError):
    """Raised when an XYZ tile mosaic cannot be created."""


class TileImageDecodeError(TileMosaicError):
    """Raised when a cached tile cannot be decoded."""


class TileMosaicSizeError(TileMosaicError):
    """Raised when a tile mosaic exceeds the configured limit."""


class TileGetter(Protocol):
    """Minimum tile-cache interface used by mosaic composition."""

    def get(
        self,
        provider: TileProvider,
        tile: TileCoordinate,
    ) -> CachedTile: ...


@dataclass(frozen=True)
class TileFailure:
    """One unavailable tile in a partially completed mosaic."""

    coordinate: TileCoordinate
    message: str


@dataclass(frozen=True)
class TileMosaic:
    """One RGBA tile mosaic and its EPSG:3857 map extent."""

    image: np.ndarray
    extent: Extent
    tile_range: TileRange
    provider: TileProvider
    failures: tuple[TileFailure, ...] = ()

    def __post_init__(self) -> None:
        image = np.asarray(self.image)

        expected_height = self.tile_range.row_count * self.provider.tile_size
        expected_width = self.tile_range.column_count * self.provider.tile_size

        if image.shape != (
            expected_height,
            expected_width,
            4,
        ):
            raise TileMosaicError(
                "Tile mosaic image shape must be "
                f"({expected_height}, "
                f"{expected_width}, 4); "
                f"received {image.shape}."
            )

        if image.dtype != np.uint8:
            raise TileMosaicError("Tile mosaic image must use uint8 RGBA values.")

        if len(self.extent) != 4:
            raise TileMosaicError("Tile mosaic extent must contain xmin, xmax, ymin, and ymax.")

    @property
    def width(self) -> int:
        return int(self.image.shape[1])

    @property
    def height(self) -> int:
        return int(self.image.shape[0])

    @property
    def is_complete(self) -> bool:
        return not self.failures


def build_tile_mosaic(
    tile_range: TileRange,
    *,
    provider: TileProvider,
    cache: TileGetter,
    maximum_pixels: int = (DEFAULT_MAX_MOSAIC_PIXELS),
    allow_partial: bool = True,
) -> TileMosaic:
    """
    Download or read all tiles and compose one RGBA mosaic.

    Missing tiles remain transparent when allow_partial is True.
    At least one tile must be available.
    """
    if maximum_pixels <= 0:
        raise ValueError("maximum_pixels must be greater than zero.")

    width = tile_range.column_count * provider.tile_size
    height = tile_range.row_count * provider.tile_size
    pixel_count = width * height

    if pixel_count > maximum_pixels:
        raise TileMosaicSizeError(
            f"Tile mosaic requires {pixel_count} pixels; maximum is {maximum_pixels}."
        )

    image = np.zeros(
        (
            height,
            width,
            4,
        ),
        dtype=np.uint8,
    )

    failures: list[TileFailure] = []
    successful_tiles = 0

    for tile in tile_range.tiles():
        try:
            cached_tile = cache.get(
                provider,
                tile,
            )
            tile_image = load_tile_image(
                cached_tile.path,
                expected_size=(provider.tile_size),
            )
        except (
            OSError,
            TileProviderError,
            TileMosaicError,
        ) as exc:
            if not allow_partial:
                raise TileMosaicError(f"Could not load tile {tile.path}: {exc}") from exc

            failures.append(
                TileFailure(
                    coordinate=tile,
                    message=str(exc),
                )
            )
            continue

        column = tile.x - tile_range.minimum_x
        row = tile.y - tile_range.minimum_y

        x_start = column * provider.tile_size
        x_end = x_start + provider.tile_size
        y_start = row * provider.tile_size
        y_end = y_start + provider.tile_size

        image[
            y_start:y_end,
            x_start:x_end,
            :,
        ] = tile_image

        successful_tiles += 1

    if successful_tiles == 0:
        messages = "; ".join(failure.message for failure in failures)

        if not messages:
            messages = "No tiles were available."

        raise TileMosaicError(f"Could not create tile mosaic: {messages}")

    return TileMosaic(
        image=image,
        extent=tile_range_extent(tile_range),
        tile_range=tile_range,
        provider=provider,
        failures=tuple(failures),
    )


def fetch_tile_mosaic(
    tile_range: TileRange,
    *,
    provider: TileProvider,
    cache: TileCache,
    maximum_pixels: int = (DEFAULT_MAX_MOSAIC_PIXELS),
    allow_partial: bool = True,
) -> TileMosaic:
    """Fetch and compose one tile range."""
    return build_tile_mosaic(
        tile_range,
        provider=provider,
        cache=cache,
        maximum_pixels=maximum_pixels,
        allow_partial=allow_partial,
    )


def load_tile_image(
    path: str | Path,
    *,
    expected_size: int,
) -> np.ndarray:
    """Decode one PNG tile as a uint8 RGBA array."""
    file_path = Path(path)

    image = QImage(str(file_path))

    if image.isNull():
        raise TileImageDecodeError(f"Could not decode tile image: {file_path}")

    if image.width() != expected_size or image.height() != expected_size:
        raise TileImageDecodeError(
            "Decoded tile dimensions must be "
            f"{expected_size} x {expected_size}; "
            f"received {image.width()} x "
            f"{image.height()}."
        )

    rgba_image = image.convertToFormat(QImage.Format_RGBA8888)

    bytes_per_line = rgba_image.bytesPerLine()
    byte_count = bytes_per_line * rgba_image.height()

    buffer = rgba_image.constBits()

    with_padding = np.frombuffer(
        buffer,
        dtype=np.uint8,
        count=byte_count,
    ).reshape(
        rgba_image.height(),
        bytes_per_line,
    )

    packed_width = rgba_image.width() * 4

    return (
        with_padding[
            :,
            :packed_width,
        ]
        .reshape(
            rgba_image.height(),
            rgba_image.width(),
            4,
        )
        .copy()
    )
