from __future__ import annotations

from PySide6.QtCore import (
    QObject,
    QRunnable,
    Signal,
)

from chikasui.spatial.tile_mosaic import (
    fetch_tile_mosaic,
)
from chikasui.spatial.tile_provider import (
    TileCache,
    TileProvider,
)
from chikasui.spatial.tiles import TileRange


class BackgroundTileSignals(QObject):
    finished = Signal(int, object)
    failed = Signal(int, str)


class BackgroundTileWorker(QRunnable):
    """Fetch a tile mosaic outside the GUI thread."""

    def __init__(
        self,
        *,
        request_id: int,
        tile_range: TileRange,
        provider: TileProvider,
        cache: TileCache,
    ) -> None:
        super().__init__()

        self.request_id = request_id
        self.tile_range = tile_range
        self.provider = provider
        self.cache = cache
        self.signals = BackgroundTileSignals()

    def run(self) -> None:
        try:
            mosaic = fetch_tile_mosaic(
                self.tile_range,
                provider=self.provider,
                cache=self.cache,
                allow_partial=True,
            )
        except Exception as exc:  # noqa: BLE001
            self.signals.failed.emit(
                self.request_id,
                str(exc),
            )
            return

        self.signals.finished.emit(
            self.request_id,
            mosaic,
        )
