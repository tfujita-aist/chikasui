from __future__ import annotations

import io
import struct
from typing import Self
from urllib.error import HTTPError, URLError

import pytest

from chikasui.spatial.tile_provider import (
    GSI_STANDARD_PROVIDER,
    InvalidTileImageError,
    TileCache,
    TileDownloadError,
    TileProvider,
    TileProviderError,
    TileResponseTooLargeError,
)
from chikasui.spatial.tiles import (
    TileCoordinate,
)


def make_png_header(
    *,
    width: int = 256,
    height: int = 256,
) -> bytes:
    return (
        b"\x89PNG\r\n\x1a\n"
        + struct.pack(
            ">I",
            13,
        )
        + b"IHDR"
        + struct.pack(
            ">II",
            width,
            height,
        )
        + b"\x08\x06\x00\x00\x00"
    )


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
        exc_type,
        exc_value,
        traceback,
    ) -> None:
        return None


def test_gsi_standard_url():
    tile = TileCoordinate(
        zoom=15,
        x=29134,
        y=12892,
    )

    assert GSI_STANDARD_PROVIDER.url_for(tile) == (
        "https://cyberjapandata.gsi.go.jp/xyz/std/15/29134/12892.png"
    )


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
        GSI_STANDARD_PROVIDER.url_for(
            TileCoordinate(
                zoom=4,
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
        GSI_STANDARD_PROVIDER,
        tile,
    ) == (tmp_path / "gsi-standard" / "15" / "29134" / "12892.png")


def test_downloads_and_caches_tile(
    tmp_path,
):
    data = make_png_header()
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
        GSI_STANDARD_PROVIDER,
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
        return FakeResponse(make_png_header())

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
        GSI_STANDARD_PROVIDER,
        tile,
    )
    path.parent.mkdir(parents=True)
    path.write_bytes(make_png_header())

    result = cache.get(
        GSI_STANDARD_PROVIDER,
        tile,
    )

    assert result.from_cache
    assert requests == []


def test_invalid_cache_is_replaced(
    tmp_path,
):
    data = make_png_header()
    download_count = 0

    def opener(
        request,
        *,
        timeout,
    ):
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
        GSI_STANDARD_PROVIDER,
        tile,
    )
    path.parent.mkdir(parents=True)
    path.write_bytes(b"broken")

    result = cache.get(
        GSI_STANDARD_PROVIDER,
        tile,
    )

    assert not result.from_cache
    assert download_count == 1
    assert path.read_bytes() == data


def test_rejects_non_png_response(
    tmp_path,
):
    cache = TileCache(
        tmp_path,
        opener=lambda request, timeout: FakeResponse(b"<html>error</html>"),
    )
    tile = TileCoordinate(
        zoom=15,
        x=29134,
        y=12892,
    )

    with pytest.raises(
        InvalidTileImageError,
        match="PNG",
    ):
        cache.get(
            GSI_STANDARD_PROVIDER,
            tile,
        )


def test_rejects_wrong_image_dimensions(
    tmp_path,
):
    cache = TileCache(
        tmp_path,
        opener=lambda request, timeout: FakeResponse(
            make_png_header(
                width=512,
                height=512,
            )
        ),
    )
    tile = TileCoordinate(
        zoom=15,
        x=29134,
        y=12892,
    )

    with pytest.raises(
        InvalidTileImageError,
        match="256 x 256",
    ):
        cache.get(
            GSI_STANDARD_PROVIDER,
            tile,
        )


def test_rejects_oversized_response(
    tmp_path,
):
    cache = TileCache(
        tmp_path,
        maximum_response_bytes=24,
        opener=lambda request, timeout: FakeResponse(make_png_header() + b"extra"),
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
            GSI_STANDARD_PROVIDER,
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
            GSI_STANDARD_PROVIDER,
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
            GSI_STANDARD_PROVIDER,
            TileCoordinate(
                zoom=15,
                x=29134,
                y=12892,
            ),
        )


def test_atomic_save_leaves_no_temporary_file(
    tmp_path,
):
    cache = TileCache(
        tmp_path,
        opener=lambda request, timeout: FakeResponse(make_png_header()),
    )
    tile = TileCoordinate(
        zoom=15,
        x=29134,
        y=12892,
    )

    result = cache.get(
        GSI_STANDARD_PROVIDER,
        tile,
    )

    temporary_files = list(result.path.parent.glob(f".{result.path.name}.*.tmp"))

    assert temporary_files == []
