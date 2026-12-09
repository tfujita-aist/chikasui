from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TypeAlias

WEB_MERCATOR_RADIUS = 6378137.0
WEB_MERCATOR_HALF_WORLD = math.pi * WEB_MERCATOR_RADIUS
WEB_MERCATOR_WORLD_SIZE = 2.0 * WEB_MERCATOR_HALF_WORLD

DEFAULT_TILE_SIZE = 256
DEFAULT_MIN_ZOOM = 0
DEFAULT_MAX_ZOOM = 22
DEFAULT_MAX_TILE_COUNT = 256


Extent: TypeAlias = tuple[
    float,
    float,
    float,
    float,
]


class TileCalculationError(ValueError):
    """Raised when an XYZ tile calculation is invalid."""


class TooManyTilesError(TileCalculationError):
    """Raised when an extent requires too many tiles."""


@dataclass(frozen=True, order=True)
class TileCoordinate:
    """One XYZ tile coordinate."""

    zoom: int
    x: int
    y: int

    def __post_init__(self) -> None:
        _validate_zoom(self.zoom)

        tile_count = 1 << self.zoom

        if self.x < 0 or self.x >= tile_count:
            raise TileCalculationError(
                f"Tile X must be between 0 and {tile_count - 1} at zoom {self.zoom}."
            )

        if self.y < 0 or self.y >= tile_count:
            raise TileCalculationError(
                f"Tile Y must be between 0 and {tile_count - 1} at zoom {self.zoom}."
            )

    @property
    def path(self) -> str:
        """Return the standard XYZ path fragment."""
        return f"{self.zoom}/{self.x}/{self.y}"


@dataclass(frozen=True)
class TileRange:
    """Rectangular inclusive range of XYZ tiles."""

    zoom: int
    minimum_x: int
    maximum_x: int
    minimum_y: int
    maximum_y: int

    def __post_init__(self) -> None:
        _validate_zoom(self.zoom)

        tile_count = 1 << self.zoom
        maximum_index = tile_count - 1

        values = (
            self.minimum_x,
            self.maximum_x,
            self.minimum_y,
            self.maximum_y,
        )

        if any(value < 0 or value > maximum_index for value in values):
            raise TileCalculationError(f"Tile range values are outside zoom {self.zoom} bounds.")

        if self.maximum_x < self.minimum_x:
            raise TileCalculationError("maximum_x must not be less than minimum_x.")

        if self.maximum_y < self.minimum_y:
            raise TileCalculationError("maximum_y must not be less than minimum_y.")

    @property
    def column_count(self) -> int:
        return self.maximum_x - self.minimum_x + 1

    @property
    def row_count(self) -> int:
        return self.maximum_y - self.minimum_y + 1

    @property
    def tile_count(self) -> int:
        return self.column_count * self.row_count

    def tiles(
        self,
    ) -> tuple[TileCoordinate, ...]:
        """Return tiles in display order, north to south."""
        return tuple(
            TileCoordinate(
                zoom=self.zoom,
                x=x,
                y=y,
            )
            for y in range(
                self.minimum_y,
                self.maximum_y + 1,
            )
            for x in range(
                self.minimum_x,
                self.maximum_x + 1,
            )
        )


def meters_per_pixel(
    zoom: int,
    *,
    tile_size: int = DEFAULT_TILE_SIZE,
) -> float:
    """Return equatorial Web Mercator metres per pixel."""
    _validate_zoom(zoom)
    _validate_tile_size(tile_size)

    return WEB_MERCATOR_WORLD_SIZE / (tile_size * (1 << zoom))


def tile_span(
    zoom: int,
) -> float:
    """Return one tile's width and height in EPSG:3857 metres."""
    _validate_zoom(zoom)

    return WEB_MERCATOR_WORLD_SIZE / (1 << zoom)


def web_mercator_to_tile(
    x: float,
    y: float,
    *,
    zoom: int,
) -> TileCoordinate:
    """Return the XYZ tile containing an EPSG:3857 coordinate."""
    _validate_zoom(zoom)

    if not math.isfinite(x):
        raise TileCalculationError("Web Mercator X must be finite.")

    if not math.isfinite(y):
        raise TileCalculationError("Web Mercator Y must be finite.")

    bounded_x = _clip_mercator(x)
    bounded_y = _clip_mercator(y)

    count = 1 << zoom

    normalized_x = (bounded_x + WEB_MERCATOR_HALF_WORLD) / WEB_MERCATOR_WORLD_SIZE

    normalized_y = (WEB_MERCATOR_HALF_WORLD - bounded_y) / WEB_MERCATOR_WORLD_SIZE

    tile_x = min(
        math.floor(normalized_x * count),
        count - 1,
    )
    tile_y = min(
        math.floor(normalized_y * count),
        count - 1,
    )

    return TileCoordinate(
        zoom=zoom,
        x=max(tile_x, 0),
        y=max(tile_y, 0),
    )


def tile_bounds(
    tile: TileCoordinate,
) -> Extent:
    """
    Return a tile boundary in EPSG:3857.

    Result order is xmin, xmax, ymin, ymax.
    """
    span = tile_span(tile.zoom)

    xmin = -WEB_MERCATOR_HALF_WORLD + tile.x * span
    xmax = xmin + span

    ymax = WEB_MERCATOR_HALF_WORLD - tile.y * span
    ymin = ymax - span

    return (
        xmin,
        xmax,
        ymin,
        ymax,
    )


def tile_range_for_extent(
    extent: Extent,
    *,
    zoom: int,
    maximum_tile_count: int | None = DEFAULT_MAX_TILE_COUNT,
) -> TileRange:
    """
    Return the inclusive XYZ tile range covering an extent.

    The input order is xmin, xmax, ymin, ymax in EPSG:3857.
    """
    _validate_zoom(zoom)
    xmin, xmax, ymin, ymax = _validate_extent(extent)

    xmin = _clip_mercator(xmin)
    xmax = _clip_mercator(xmax)
    ymin = _clip_mercator(ymin)
    ymax = _clip_mercator(ymax)

    count = 1 << zoom
    span = tile_span(zoom)

    minimum_x = _lower_tile_index(
        xmin,
        origin=(-WEB_MERCATOR_HALF_WORLD),
        span=span,
        tile_count=count,
    )
    maximum_x = _upper_tile_index(
        xmax,
        origin=(-WEB_MERCATOR_HALF_WORLD),
        span=span,
        tile_count=count,
    )

    # XYZ Y indices grow southward from the north edge.
    minimum_y = _lower_tile_index(
        WEB_MERCATOR_HALF_WORLD - ymax,
        origin=0.0,
        span=span,
        tile_count=count,
    )
    maximum_y = _upper_tile_index(
        WEB_MERCATOR_HALF_WORLD - ymin,
        origin=0.0,
        span=span,
        tile_count=count,
    )

    result = TileRange(
        zoom=zoom,
        minimum_x=minimum_x,
        maximum_x=maximum_x,
        minimum_y=minimum_y,
        maximum_y=maximum_y,
    )

    if maximum_tile_count is not None and result.tile_count > maximum_tile_count:
        raise TooManyTilesError(
            f"Extent requires {result.tile_count} "
            f"tiles at zoom {zoom}; maximum "
            f"is {maximum_tile_count}."
        )

    return result


def choose_zoom_for_extent(
    extent: Extent,
    *,
    viewport_width: int,
    viewport_height: int,
    minimum_zoom: int = DEFAULT_MIN_ZOOM,
    maximum_zoom: int = DEFAULT_MAX_ZOOM,
    tile_size: int = DEFAULT_TILE_SIZE,
) -> int:
    """
    Choose the most detailed zoom whose extent fits the viewport.

    The returned zoom is clamped between minimum_zoom
    and maximum_zoom.
    """
    xmin, xmax, ymin, ymax = _validate_extent(extent)

    _validate_viewport_dimension(
        viewport_width,
        name="viewport_width",
    )
    _validate_viewport_dimension(
        viewport_height,
        name="viewport_height",
    )
    _validate_tile_size(tile_size)

    _validate_zoom(minimum_zoom)
    _validate_zoom(maximum_zoom)

    if minimum_zoom > maximum_zoom:
        raise TileCalculationError("minimum_zoom must not exceed maximum_zoom.")

    width = xmax - xmin
    height = ymax - ymin

    width_zoom = math.log2(viewport_width * WEB_MERCATOR_WORLD_SIZE / (width * tile_size))
    height_zoom = math.log2(viewport_height * WEB_MERCATOR_WORLD_SIZE / (height * tile_size))

    calculated = math.floor(
        min(
            width_zoom,
            height_zoom,
        )
    )

    return max(
        minimum_zoom,
        min(
            maximum_zoom,
            calculated,
        ),
    )


def tile_range_extent(
    tile_range: TileRange,
) -> Extent:
    """Return the total EPSG:3857 extent of a tile range."""
    northwest = tile_bounds(
        TileCoordinate(
            zoom=tile_range.zoom,
            x=tile_range.minimum_x,
            y=tile_range.minimum_y,
        )
    )
    southeast = tile_bounds(
        TileCoordinate(
            zoom=tile_range.zoom,
            x=tile_range.maximum_x,
            y=tile_range.maximum_y,
        )
    )

    return (
        northwest[0],
        southeast[1],
        southeast[2],
        northwest[3],
    )


def _lower_tile_index(
    value: float,
    *,
    origin: float,
    span: float,
    tile_count: int,
) -> int:
    index = math.floor((value - origin) / span)

    return min(
        max(index, 0),
        tile_count - 1,
    )


def _upper_tile_index(
    value: float,
    *,
    origin: float,
    span: float,
    tile_count: int,
) -> int:
    """
    Return the last intersecting tile index.

    A maximum boundary exactly on a tile edge belongs to the
    preceding tile rather than adding the next tile.
    """
    position = (value - origin) / span

    index = math.ceil(position) - 1

    return min(
        max(index, 0),
        tile_count - 1,
    )


def _clip_mercator(
    value: float,
) -> float:
    return min(
        max(
            value,
            -WEB_MERCATOR_HALF_WORLD,
        ),
        WEB_MERCATOR_HALF_WORLD,
    )


def _validate_extent(
    extent: Extent,
) -> Extent:
    if len(extent) != 4:
        raise TileCalculationError("Extent must contain xmin, xmax, ymin, and ymax.")

    values = tuple(float(value) for value in extent)

    if not all(math.isfinite(value) for value in values):
        raise TileCalculationError("Extent values must be finite.")

    xmin, xmax, ymin, ymax = values

    if xmax <= xmin:
        raise TileCalculationError("Extent xmax must be greater than xmin.")

    if ymax <= ymin:
        raise TileCalculationError("Extent ymax must be greater than ymin.")

    return (
        xmin,
        xmax,
        ymin,
        ymax,
    )


def _validate_zoom(
    zoom: int,
) -> None:
    if isinstance(zoom, bool) or not isinstance(
        zoom,
        int,
    ):
        raise TileCalculationError("Zoom must be an integer.")

    if zoom < 0 or zoom > 30:
        raise TileCalculationError("Zoom must be between 0 and 30.")


def _validate_tile_size(
    tile_size: int,
) -> None:
    if (
        isinstance(tile_size, bool)
        or not isinstance(
            tile_size,
            int,
        )
        or tile_size <= 0
    ):
        raise TileCalculationError("Tile size must be a positive integer.")


def _validate_viewport_dimension(
    value: int,
    *,
    name: str,
) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise TileCalculationError(f"{name} must be a positive integer.")
