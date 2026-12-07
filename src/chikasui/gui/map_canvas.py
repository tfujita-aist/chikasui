from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.colors import LogNorm, Normalize
from matplotlib.ticker import MaxNLocator


class MapCanvas(FigureCanvasQTAgg):
    def __init__(self):
        self.figure = Figure(layout="constrained")
        super().__init__(self.figure)
        self.axes = self.figure.add_subplot(111)
        self._colorbar = None

    def show_array(
        self,
        values: np.ndarray,
        title: str,
        log_scale: bool = False,
        contours: bool = True,
    ) -> None:
        if self._colorbar is not None:
            self._colorbar.remove()
            self._colorbar = None

        self.axes.clear()

        arr = np.ma.masked_invalid(
            np.asarray(values, dtype=float)
        )

        valid = arr.compressed()

        if valid.size == 0:
            self.axes.set_title(f"{title} — no valid data")
            self.axes.set_xlabel("Column")
            self.axes.set_ylabel("Row")
            self.draw_idle()
            return

        norm = self._make_norm(valid, log_scale)

        image = self.axes.imshow(
            arr,
            origin="upper",
            cmap="viridis",
            norm=norm,
            aspect="equal",
            interpolation="nearest",
        )

        if contours and valid.size > 2:
            levels = self._make_contour_levels(
                valid,
                log_scale,
            )

            if levels.size >= 2:
                try:
                    self.axes.contour(
                        arr,
                        levels=levels,
                        colors="white",
                        linewidths=0.6,
                        alpha=0.75,
                    )
                except ValueError:
                    # A constant or nearly constant field cannot
                    # always produce usable contour levels.
                    pass

        self.axes.set_title(title)
        self.axes.set_xlabel("Column")
        self.axes.set_ylabel("Row")

        self._colorbar = self.figure.colorbar(
            image,
            ax=self.axes,
            label="Value",
            fraction=0.046,
            pad=0.04,
        )

        self.draw_idle()

    @staticmethod
    def _make_norm(
        valid: np.ndarray,
        log_scale: bool,
    ):
        if log_scale:
            positive = valid[valid > 0.0]

            if positive.size:
                return LogNorm(
                    vmin=float(positive.min()),
                    vmax=float(positive.max()),
                )

        return Normalize(
            vmin=float(valid.min()),
            vmax=float(valid.max()),
        )


    @staticmethod
    def _make_contour_levels(
        valid: np.ndarray,
        log_scale: bool,
    ) -> np.ndarray:
        if log_scale:
            positive = valid[valid > 0.0]

            if positive.size < 2:
                return np.array([])

            vmin = float(positive.min())
            vmax = float(positive.max())

            if np.isclose(vmin, vmax):
                return np.array([])

            return np.geomspace(
                vmin,
                vmax,
                num=10,
            )

        vmin = float(valid.min())
        vmax = float(valid.max())

        if np.isclose(vmin, vmax):
            return np.array([])

        locator = MaxNLocator(nbins=10)
        levels = locator.tick_values(vmin, vmax)

        return levels[
            (levels >= vmin) & (levels <= vmax)
        ]
