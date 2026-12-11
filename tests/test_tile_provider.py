from __future__ import annotations

import io
from pathlib import Path
from typing import Self
from urllib.error import HTTPError, URLError

import pytest
from PySide6.QtCore import (
    QBuffer,
    QByteArray,
    QIODevice,
)
from PySide6.QtGui import QImage

from chikasui.spatial.tile_provider import (
    TILE_PROVIDER_CONFIG_ENV,
    InvalidTileImageError,
    TileCache,
    TileDownloadError,
    TileProvider,
    TileProviderError,
    TileResponseTooLargeError,
    load_tile_providers,
    tile_provider_config_path,
)
from chikasui.spatial.tiles import (
    TileCoordinate,
)

TEST_PNG_PROVIDER = TileProvider(
    id="test-png",
    name="Test PNG Tiles",
    url_template=("https://example.com/{z}/{x}/{y}.png"),
    minimum_zoom=0,
    maximum_zoom=22,
    attribution="Test attribution",
    terms_url="https://example.com/terms",
    image_format="png",
)

TEST_JPEG_PROVIDER = TileProvider(
    id="test-jpeg",
    name="Test JPEG Tiles",
    url_template=("https://example.com/{z}/{x}/{y}.jpg"),
    minimum_zoom=0,
    maximum_zoom=22,
    attribution="Test attribution",
    terms_url="https://example.com/terms",
    image_format="jpeg",
)


def make_image_data(
    *,
    image_format: str = "PNG",
    size: int = 256,
) -> bytes:
    image = QImage(
        size,
        size,
        QImage.Format_RGBA8888,
    )
    image.fill(0xFFFFFFFF)

    byte_array = QByteArray()
    buffer = QBuffer(byte_array)

    assert buffer.open(QIODevice.WriteOnly)
    assert image.save(
        buffer,
        image_format,
    )

    buffer.close()

    return bytes(byte_array)


class FakeResponse:
    def __init__(
        self,
        data: bytes,
    ) -> None:
        self.data = data

    def read(
        self,
        size: int = -1,
    ) -> bytes:
        return self.data[:size]

    def __enter__(
        self,
    ) -> Self:
        return self

    def __exit__(
        self,
        _exc_type,
        _exc_value,
        _traceback,
    ) -> None:
        return None


def test_provider_builds_xyz_url():
    tile = TileCoordinate(
        zoom=15,
        x=29134,
        y=12892,
    )

    assert TEST_PNG_PROVIDER.url_for(tile) == ("https://example.com/15/29134/12892.png")


def test_provider_rejects_missing_template_token():
    with pytest.raises(
        TileProviderError,
        match="missing",
    ):
        TileProvider(
            id="invalid",
            name="Invalid",
            url_template=("https://example.com/{z}/{x}.png"),
            minimum_zoom=0,
            maximum_zoom=10,
            attribution="Example",
            terms_url="https://example.com/terms",
        )


def test_provider_rejects_out_of_range_zoom():
    with pytest.raises(
        TileProviderError,
        match="outside",
    ):
        TEST_PNG_PROVIDER.url_for(
            TileCoordinate(
                zoom=23,
                x=0,
                y=0,
            )
        )


def test_cache_path(
    tmp_path,
):
    cache = TileCache(tmp_path)
    tile = TileCoordinate(
        zoom=15,
        x=29134,
        y=12892,
    )

    assert cache.path_for(
        TEST_PNG_PROVIDER,
        tile,
    ) == (tmp_path / "test-png" / "15" / "29134" / "12892.png")


def test_downloads_and_caches_tile(
    tmp_path,
):
    data = make_image_data()
    requests = []

    def opener(
        request,
        *,
        timeout,
    ):
        requests.append((request, timeout))
        return FakeResponse(data)

    cache = TileCache(
        tmp_path,
        opener=opener,
    )
    tile = TileCoordinate(
        zoom=15,
        x=29134,
        y=12892,
    )

    result = cache.get(
        TEST_PNG_PROVIDER,
        tile,
    )

    assert not result.from_cache
    assert result.path.read_bytes() == data
    assert len(requests) == 1
    assert requests[0][1] == pytest.approx(15.0)
    assert requests[0][0].get_header("User-agent") is not None


def test_reads_valid_cached_tile_without_network(
    tmp_path,
):
    requests = []

    def opener(
        request,
        *,
        timeout,
    ):
        requests.append((request, timeout))
        return FakeResponse(make_image_data())

    cache = TileCache(
        tmp_path,
        opener=opener,
    )
    tile = TileCoordinate(
        zoom=15,
        x=29134,
        y=12892,
    )

    path = cache.path_for(
        TEST_PNG_PROVIDER,
        tile,
    )
    path.parent.mkdir(parents=True)
    path.write_bytes(make_image_data())

    result = cache.get(
        TEST_PNG_PROVIDER,
        tile,
    )

    assert result.from_cache
    assert requests == []


def test_invalid_cache_is_replaced(
    tmp_path,
):
    data = make_image_data()
    download_count = 0

    def opener(
        _request,
        *,
        timeout,
    ):
        del timeout

        nonlocal download_count
        download_count += 1

        return FakeResponse(data)

    cache = TileCache(
        tmp_path,
        opener=opener,
    )
    tile = TileCoordinate(
        zoom=15,
        x=29134,
        y=12892,
    )

    path = cache.path_for(
        TEST_PNG_PROVIDER,
        tile,
    )
    path.parent.mkdir(parents=True)
    path.write_bytes(b"broken")

    result = cache.get(
        TEST_PNG_PROVIDER,
        tile,
    )

    assert not result.from_cache
    assert download_count == 1
    assert path.read_bytes() == data


def test_rejects_invalid_image_response(
    tmp_path,
):
    def opener(
        _request,
        *,
        timeout,
    ):
        del timeout

        return FakeResponse(b"<html>error</html>")

    cache = TileCache(
        tmp_path,
        opener=opener,
    )
    tile = TileCoordinate(
        zoom=15,
        x=29134,
        y=12892,
    )

    with pytest.raises(
        InvalidTileImageError,
        match="could not be decoded as png",
    ):
        cache.get(
            TEST_PNG_PROVIDER,
            tile,
        )


def test_rejects_wrong_image_dimensions(
    tmp_path,
):
    data = make_image_data(size=512)

    def opener(
        _request,
        *,
        timeout,
    ):
        del timeout

        return FakeResponse(data)

    cache = TileCache(
        tmp_path,
        opener=opener,
    )
    tile = TileCoordinate(
        zoom=15,
        x=29134,
        y=128 * 2,
    )

    with pytest.raises(
        InvalidTileImageError,
        match="256 x 256",
    ):
        cache.get(
            TEST_PNG_PROVIDER,
            tile,
        )


def test_rejects_oversized_response(
    tmp_path,
):
    data = make_image_data() + b"extra"

    def opener(
        _request,
        *,
        timeout,
    ):
        del timeout

        return FakeResponse(data)

    cache = TileCache(
        tmp_path,
        maximum_response_bytes=24,
        opener=opener,
    )
    tile = TileCoordinate(
        zoom=15,
        x=29134,
        y=12892,
    )

    with pytest.raises(
        TileResponseTooLargeError,
        match="exceeds",
    ):
        cache.get(
            TEST_PNG_PROVIDER,
            tile,
        )


def test_converts_http_error(
    tmp_path,
):
    def opener(
        request,
        *,
        timeout,
    ):
        del timeout

        raise HTTPError(
            request.full_url,
            404,
            "Not Found",
            {},
            io.BytesIO(),
        )

    cache = TileCache(
        tmp_path,
        opener=opener,
    )

    with pytest.raises(
        TileDownloadError,
        match="HTTP 404",
    ):
        cache.get(
            TEST_PNG_PROVIDER,
            TileCoordinate(
                zoom=15,
                x=29134,
                y=12892,
            ),
        )


def test_converts_url_error(
    tmp_path,
):
    def opener(
        request,
        *,
        timeout,
    ):
        del timeout

        raise URLError("offline")

    cache = TileCache(
        tmp_path,
        opener=opener,
    )

    with pytest.raises(
        TileDownloadError,
        match="offline",
    ):
        cache.get(
            TEST_PNG_PROVIDER,
            TileCoordinate(
                zoom=15,
                x=29134,
                y=12892,
            ),
        )


def test_atomic_save_leaves_no_temporary_file(
    tmp_path,
):
    data = make_image_data()

    def opener(
        _request,
        *,
        timeout,
    ):
        del timeout

        return FakeResponse(data)

    cache = TileCache(
        tmp_path,
        opener=opener,
    )
    tile = TileCoordinate(
        zoom=15,
        x=29134,
        y=12892,
    )

    result = cache.get(
        TEST_PNG_PROVIDER,
        tile,
    )

    temporary_files = list(result.path.parent.glob(f".{result.path.name}**.tmp"))

    assert temporary_files == []


def test_downloads_jpeg_tile(
    tmp_path,
):
    data = make_image_data(image_format="JPG")

    def opener(
        _request,
        *,
        timeout,
    ):
        del timeout
        return FakeResponse(data)

    cache = TileCache(
        tmp_path,
        opener=opener,
    )
    tile = TileCoordinate(
        zoom=5,
        x=28,
        y=12,
    )

    result = cache.get(
        TEST_JPEG_PROVIDER,
        tile,
    )

    assert not result.from_cache
    assert result.path.suffix == ".jpg"
    assert result.path.read_bytes() == data


def test_loads_user_tile_provider_json(
    tmp_path,
):
    path = tmp_path / "tile_providers.json"

    path.write_text(
        """
        {
          "providers": [
            {
              "id": "example",
              "name": "Example Tiles",
              "url_template": "https://example.com/{z}/{x}/{y}.png",
              "minimum_zoom": 0,
              "maximum_zoom": 20,
              "tile_size": 256,
              "image_format": "png",
              "attribution": "Example",
              "terms_url": "https://example.com/terms"
            }
          ]
        }
        """,
        encoding="utf-8",
    )

    providers = load_tile_providers(path)
    provider_by_id = {provider.id: provider for provider in providers}

    assert set(provider_by_id) == {
        "example",
    }
    assert provider_by_id["example"].name == "Example Tiles"


def test_rejects_duplicate_provider_ids(
    tmp_path,
):
    path = tmp_path / "tile_providers.json"

    path.write_text(
        """
        {
          "providers": [
            {
              "id": "duplicate",
              "name": "First",
              "url_template": "https://example.com/a/{z}/{x}/{y}.png",
              "minimum_zoom": 0,
              "maximum_zoom": 20,
              "tile_size": 256,
              "image_format": "png",
              "attribution": "First",
              "terms_url": "https://example.com/terms"
            },
            {
              "id": "duplicate",
              "name": "Second",
              "url_template": "https://example.com/b/{z}/{x}/{y}.png",
              "minimum_zoom": 0,
              "maximum_zoom": 20,
              "tile_size": 256,
              "image_format": "png",
              "attribution": "Second",
              "terms_url": "https://example.com/terms"
            }
          ]
        }
        """,
        encoding="utf-8",
    )

    with pytest.raises(
        TileProviderError,
        match='duplicate ID "duplicate"',
    ):
        load_tile_providers(path)


def test_rejects_invalid_provider_json(
    tmp_path,
):
    path = tmp_path / "tile_providers.json"

    path.write_text(
        "{ invalid",
        encoding="utf-8",
    )

    with pytest.raises(
        TileProviderError,
        match="Invalid tile-provider JSON",
    ):
        load_tile_providers(path)


def test_explicit_tile_provider_path_takes_priority(
    tmp_path,
    monkeypatch,
):
    environment_path = tmp_path / "environment.json"
    explicit_path = tmp_path / "explicit.json"

    monkeypatch.setenv(
        TILE_PROVIDER_CONFIG_ENV,
        str(environment_path),
    )

    assert tile_provider_config_path(explicit_path) == explicit_path.resolve()


def test_tile_provider_path_uses_environment(
    tmp_path,
    monkeypatch,
):
    path = tmp_path / "providers.json"

    monkeypatch.setenv(
        TILE_PROVIDER_CONFIG_ENV,
        str(path),
    )

    assert tile_provider_config_path() == path.resolve()


def test_tile_provider_path_is_none_without_configuration(
    monkeypatch,
):
    monkeypatch.delenv(
        TILE_PROVIDER_CONFIG_ENV,
        raising=False,
    )

    assert tile_provider_config_path() is None


def test_missing_configured_provider_file_is_rejected(
    tmp_path,
):
    path = tmp_path / "missing.json"

    with pytest.raises(
        TileProviderError,
        match="does not exist",
    ):
        load_tile_providers(path)


def test_loads_tile_providers_from_environment(
    tmp_path,
    monkeypatch,
):
    path = tmp_path / "providers.json"

    path.write_text(
        """
        {
          "providers": [
            {
              "id": "environment-provider",
              "name": "Environment Provider",
              "url_template": "https://example.com/{z}/{x}/{y}.png",
              "minimum_zoom": 0,
              "maximum_zoom": 20,
              "tile_size": 256,
              "image_format": "png",
              "attribution": "Example",
              "terms_url": "https://example.com/terms"
            }
          ]
        }
        """,
        encoding="utf-8",
    )

    monkeypatch.setenv(
        TILE_PROVIDER_CONFIG_ENV,
        str(path),
    )

    providers = load_tile_providers()
    provider_ids = {provider.id for provider in providers}

    assert "environment-provider" in provider_ids


def test_no_tile_providers_without_configuration(
    monkeypatch,
):
    monkeypatch.delenv(
        TILE_PROVIDER_CONFIG_ENV,
        raising=False,
    )

    assert load_tile_providers() == ()


def test_repository_tile_provider_configuration():
    path = Path(__file__).resolve().parents[1] / "conf" / "tile_providers.json"

    providers = load_tile_providers(path)
    provider_by_id = {provider.id: provider for provider in providers}

    assert set(provider_by_id) == {
        "gsi-standard",
        "gsi-seamless-photo",
        "gsi-pale",
    }

    assert provider_by_id["gsi-standard"].image_format == "png"
    assert provider_by_id["gsi-seamless-photo"].image_format == "jpeg"
    assert provider_by_id["gsi-pale"].image_format == "png"
