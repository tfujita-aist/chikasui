from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Self
from urllib.error import HTTPError, URLError
from urllib.request import (
    Request,
    urlopen,
)

from PySide6.QtGui import QImage

from chikasui.spatial.tiles import (
    DEFAULT_TILE_SIZE,
    TileCoordinate,
)

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
PNG_IHDR_CHUNK_TYPE = b"IHDR"

DEFAULT_REQUEST_TIMEOUT = 15.0
DEFAULT_MAX_RESPONSE_BYTES = 10 * 1024 * 1024
DEFAULT_USER_AGENT = "Chikasui/0.1 (model-result visualization)"

TILE_PROVIDER_CONFIG_ENV = "CHIKASUI_TILE_PROVIDERS"

SUPPORTED_IMAGE_FORMATS = frozenset(
    {
        "png",
        "jpeg",
        "jpg",
    }
)


class TileProviderError(ValueError):
    """Base error for background-tile operations."""


class TileDownloadError(TileProviderError):
    """Raised when a tile cannot be downloaded."""


class InvalidTileImageError(TileProviderError):
    """Raised when downloaded or cached tile data is invalid."""


class TileResponseTooLargeError(TileDownloadError):
    """Raised when a tile response exceeds the configured limit."""


class UrlResponse(Protocol):
    """Minimum response interface used by the tile downloader."""

    def read(
        self,
        size: int = -1,
    ) -> bytes: ...

    def __enter__(
        self,
    ) -> Self: ...

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ) -> None: ...


class UrlOpener(Protocol):
    """Callable interface compatible with urllib.request.urlopen."""

    def __call__(
        self,
        request: Request,
        *,
        timeout: float,
    ) -> UrlResponse: ...


@dataclass(frozen=True)
class TileProvider:
    """Definition of one XYZ raster-tile provider."""

    id: str
    name: str
    url_template: str
    minimum_zoom: int
    maximum_zoom: int
    attribution: str
    terms_url: str
    image_format: str = "png"
    tile_size: int = DEFAULT_TILE_SIZE

    def __post_init__(self) -> None:
        if not self.id.strip():
            raise TileProviderError("Tile-provider ID must not be empty.")

        if not self.name.strip():
            raise TileProviderError("Tile-provider name must not be empty.")

        required_tokens = (
            "{z}",
            "{x}",
            "{y}",
        )

        missing_tokens = [token for token in required_tokens if token not in self.url_template]

        if missing_tokens:
            raise TileProviderError(
                f"Tile-provider URL template is missing: {', '.join(missing_tokens)}"
            )

        if self.minimum_zoom < 0:
            raise TileProviderError("Minimum zoom must not be negative.")

        if self.maximum_zoom < self.minimum_zoom:
            raise TileProviderError("Maximum zoom must not be less than minimum zoom.")

        if self.tile_size <= 0:
            raise TileProviderError("Tile size must be greater than zero.")

        normalized_format = self.image_format.strip().casefold()

        if normalized_format == "jpg":
            normalized_format = "jpeg"

        if normalized_format not in SUPPORTED_IMAGE_FORMATS:
            raise TileProviderError("Tile image format must be png, jpeg, or jpg.")

        object.__setattr__(
            self,
            "image_format",
            normalized_format,
        )

    @property
    def image_suffix(self) -> str:
        """Return the cache-file suffix for this provider."""
        if self.image_format == "jpeg":
            return ".jpg"

        return ".png"

    @property
    def accept_header(self) -> str:
        """Return the HTTP Accept value for this provider."""
        if self.image_format == "jpeg":
            return "image/jpeg"

        return "image/png"

    def url_for(
        self,
        tile: TileCoordinate,
    ) -> str:
        """Return the provider URL for one tile."""
        if tile.zoom < self.minimum_zoom or tile.zoom > self.maximum_zoom:
            raise TileProviderError(
                f"Zoom {tile.zoom} is outside "
                f"{self.name} limits "
                f"({self.minimum_zoom} to "
                f"{self.maximum_zoom})."
            )

        return self.url_template.format(
            z=tile.zoom,
            x=tile.x,
            y=tile.y,
        )


def tile_provider_config_path(
    path: str | Path | None = None,
) -> Path | None:
    """
    Resolve an optional tile-provider JSON path.

    An explicit path takes priority over
    CHIKASUI_TILE_PROVIDERS.
    """
    if path is not None:
        return Path(path).expanduser().resolve()

    environment_path = os.environ.get(TILE_PROVIDER_CONFIG_ENV)

    if not environment_path:
        return None

    return Path(environment_path).expanduser().resolve()


def load_tile_providers(
    path: str | Path | None = None,
) -> tuple[TileProvider, ...]:
    """Load tile-provider definitions from an optional JSON file."""
    config_path = tile_provider_config_path(path)

    if config_path is None:
        return ()

    if not config_path.is_file():
        raise TileProviderError(f"Tile-provider configuration does not exist: {config_path}")

    try:
        payload = json.loads(config_path.read_text(encoding="utf-8-sig"))
    except OSError as exc:
        raise TileProviderError(
            f"Could not read tile-provider configuration: {config_path}"
        ) from exc
    except json.JSONDecodeError as exc:
        raise TileProviderError(
            f"Invalid tile-provider JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}"
        ) from exc

    if not isinstance(payload, dict):
        raise TileProviderError("Tile-provider configuration must be a JSON object.")

    definitions = payload.get("providers")

    if not isinstance(
        definitions,
        list,
    ):
        raise TileProviderError('Tile-provider configuration must contain a "providers" array.')

    providers: list[TileProvider] = []
    provider_ids: set[str] = set()

    for index, definition in enumerate(
        definitions,
        start=1,
    ):
        provider = _tile_provider_from_json(
            definition,
            index=index,
        )

        if provider.id in provider_ids:
            raise TileProviderError(
                f'Tile-provider configuration contains duplicate ID "{provider.id}".'
            )

        provider_ids.add(provider.id)
        providers.append(provider)

    return tuple(providers)


def _tile_provider_from_json(
    definition: object,
    *,
    index: int,
) -> TileProvider:
    if not isinstance(
        definition,
        dict,
    ):
        raise TileProviderError(f"Tile-provider entry {index} must be an object.")

    required_text_fields = (
        "id",
        "name",
        "url_template",
        "attribution",
        "terms_url",
        "image_format",
    )

    values: dict[str, str] = {}

    for field_name in required_text_fields:
        value = definition.get(field_name)

        if not isinstance(value, str) or not value.strip():
            raise TileProviderError(
                f'Tile-provider entry {index} requires a non-empty "{field_name}" string.'
            )

        values[field_name] = os.path.expandvars(value.strip())

    minimum_zoom = definition.get("minimum_zoom")
    maximum_zoom = definition.get("maximum_zoom")
    tile_size = definition.get(
        "tile_size",
        DEFAULT_TILE_SIZE,
    )

    for field_name, value in (
        ("minimum_zoom", minimum_zoom),
        ("maximum_zoom", maximum_zoom),
        ("tile_size", tile_size),
    ):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TileProviderError(f'Tile-provider entry {index} requires integer "{field_name}".')

    return TileProvider(
        id=values["id"],
        name=values["name"],
        url_template=(values["url_template"]),
        minimum_zoom=minimum_zoom,
        maximum_zoom=maximum_zoom,
        attribution=(values["attribution"]),
        terms_url=values["terms_url"],
        image_format=(values["image_format"]),
        tile_size=tile_size,
    )


@dataclass(frozen=True)
class CachedTile:
    """One validated tile stored in or read from the cache."""

    provider: TileProvider
    coordinate: TileCoordinate
    path: Path
    from_cache: bool


class TileCache:
    """Disk cache and downloader for XYZ raster tiles."""

    def __init__(
        self,
        root: str | Path,
        *,
        timeout: float = DEFAULT_REQUEST_TIMEOUT,
        maximum_response_bytes: int = (DEFAULT_MAX_RESPONSE_BYTES),
        user_agent: str = DEFAULT_USER_AGENT,
        opener: UrlOpener = urlopen,
    ) -> None:
        self.root = Path(root).expanduser()

        if timeout <= 0.0:
            raise ValueError("Tile request timeout must be greater than zero.")

        if maximum_response_bytes <= 0:
            raise ValueError("Maximum tile response size must be greater than zero.")

        if not user_agent.strip():
            raise ValueError("Tile request User-Agent must not be empty.")

        self.timeout = float(timeout)
        self.maximum_response_bytes = int(maximum_response_bytes)
        self.user_agent = user_agent.strip()
        self.opener = opener

    def path_for(
        self,
        provider: TileProvider,
        tile: TileCoordinate,
    ) -> Path:
        """Return the cache path for one provider tile."""
        return (
            self.root
            / provider.id
            / str(tile.zoom)
            / str(tile.x)
            / (f"{tile.y}{provider.image_suffix}")
        )

    def get(
        self,
        provider: TileProvider,
        tile: TileCoordinate,
    ) -> CachedTile:
        """Return one valid cached tile, downloading if necessary."""
        path = self.path_for(
            provider,
            tile,
        )

        if path.is_file():
            try:
                self._validate_tile_file(
                    path,
                    provider=provider,
                )
            except (
                OSError,
                InvalidTileImageError,
            ):
                try:
                    path.unlink()
                except OSError:
                    pass
            else:
                return CachedTile(
                    provider=provider,
                    coordinate=tile,
                    path=path,
                    from_cache=True,
                )

        data = self._download(
            provider,
            tile,
        )
        self._validate_tile_bytes(
            data,
            provider=provider,
        )
        self._write_atomically(
            path,
            data,
        )

        return CachedTile(
            provider=provider,
            coordinate=tile,
            path=path,
            from_cache=False,
        )

    def _download(
        self,
        provider: TileProvider,
        tile: TileCoordinate,
    ) -> bytes:
        url = provider.url_for(tile)

        request = Request(
            url,
            headers={
                "User-Agent": self.user_agent,
                "Accept": provider.accept_header,
            },
            method="GET",
        )

        try:
            with self.opener(
                request,
                timeout=self.timeout,
            ) as response:
                data = response.read(self.maximum_response_bytes + 1)
        except HTTPError as exc:
            raise TileDownloadError(
                f"Tile server returned HTTP {exc.code} for {tile.path}."
            ) from exc
        except URLError as exc:
            raise TileDownloadError(
                f"Could not connect to tile server for {tile.path}: {exc.reason}"
            ) from exc
        except TimeoutError as exc:
            raise TileDownloadError(f"Tile request timed out for {tile.path}.") from exc
        except OSError as exc:
            raise TileDownloadError(f"Tile request failed for {tile.path}: {exc}") from exc

        if len(data) > self.maximum_response_bytes:
            raise TileResponseTooLargeError(
                f"Tile response exceeds {self.maximum_response_bytes} bytes for {tile.path}."
            )

        return data

    @staticmethod
    def _validate_tile_file(
        path: Path,
        *,
        provider: TileProvider,
    ) -> None:
        data = path.read_bytes()

        _validate_image_data(
            data,
            provider=provider,
        )

    @staticmethod
    def _validate_tile_bytes(
        data: bytes,
        *,
        provider: TileProvider,
    ) -> None:
        _validate_image_data(
            data,
            provider=provider,
        )

    @staticmethod
    def _write_atomically(
        path: Path,
        data: bytes,
    ) -> None:
        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        temporary_path: Path | None = None

        try:
            file_descriptor, temporary_name = tempfile.mkstemp(
                prefix=f".{path.name}.",
                suffix=".tmp",
                dir=path.parent,
            )
            temporary_path = Path(temporary_name)

            with os.fdopen(
                file_descriptor,
                mode="wb",
            ) as file_object:
                file_object.write(data)
                file_object.flush()
                os.fsync(file_object.fileno())

            os.replace(
                temporary_path,
                path,
            )
        except OSError as exc:
            raise TileProviderError(f"Could not cache tile at {path}.") from exc
        finally:
            if temporary_path is not None and temporary_path.exists():
                try:
                    temporary_path.unlink()
                except OSError:
                    pass


def default_tile_cache_root() -> Path:
    """Return the platform-appropriate Chikasui tile-cache root."""
    try:
        from PySide6.QtCore import (
            QStandardPaths,
        )

        cache_location = QStandardPaths.writableLocation(QStandardPaths.CacheLocation)
    except ImportError:
        cache_location = ""

    if cache_location:
        return Path(cache_location) / "tiles"

    return Path.home() / ".cache" / "chikasui" / "tiles"


def _validate_image_data(
    data: bytes,
    *,
    provider: TileProvider,
) -> None:
    """Decode and validate one raster tile."""
    if not data:
        raise InvalidTileImageError("Tile response is empty.")

    image = QImage.fromData(data)

    if image.isNull():
        raise InvalidTileImageError(f"Tile data could not be decoded as {provider.image_format}.")

    if image.width() != provider.tile_size or image.height() != provider.tile_size:
        raise InvalidTileImageError(
            "Tile image dimensions must be "
            f"{provider.tile_size} x "
            f"{provider.tile_size}; received "
            f"{image.width()} x "
            f"{image.height()}."
        )
