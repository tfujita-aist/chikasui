from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.colors import (
    Colormap,
    LogNorm,
    Normalize,
)
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, MultipleLocator
from mpl_toolkits.axes_grid1 import make_axes_locatable


class MapCanvas(FigureCanvasQTAgg):
    def __init__(self):
        self.figure = Figure()
        super().__init__(self.figure)

        self.axes = self.figure.add_subplot(111)

        # When equal aspect reduces the axes width, keep the map on
        # the left side of the available drawing area.
        self.axes.set_anchor("W")

        self._colorbar = None
        self._colorbar_axes = None

        # Reserve ordinary outer margins. The colorbar is attached
        # directly to the map axes later.
        self.figure.subplots_adjust(
            left=0.06,
            right=0.96,
            bottom=0.08,
            top=0.94,
        )

    def _remove_colorbar(self) -> None:
        """Remove the current colorbar and its associated axes."""
        if self._colorbar is not None:
            # Matplotlib removes the colorbar axes as part of this call.
            self._colorbar.remove()

        self._colorbar = None
        self._colorbar_axes = None

    def show_array(
        self,
        values: np.ndarray,
        title: str,
        log_scale: bool = False,
        contours: bool = True,
        colormap: str | Colormap = "viridis",
        minimum: float | None = None,
        maximum: float | None = None,
        tick_interval: float | None = None,
        fill_opacity: float = 1.0,
        contour_opacity: float = 0.75,
    ) -> None:
        self._remove_colorbar()

        if not 0.0 <= fill_opacity <= 1.0:
            raise ValueError("Fill opacity must be between 0 and 1.")

        if not 0.0 <= contour_opacity <= 1.0:
            raise ValueError("Contour opacity must be between 0 and 1.")

        self.axes.clear()
        self.axes.set_anchor("W")

        arr = np.ma.masked_invalid(np.asarray(values, dtype=float))

        valid = arr.compressed()

        if valid.size == 0:
            self.axes.set_title(f"{title} — no valid data")
            self.axes.set_xlabel("Column")
            self.axes.set_ylabel("Row")
            self.draw_idle()
            return

        norm = self._make_norm(
            valid,
            log_scale,
            minimum=minimum,
            maximum=maximum,
        )

        image = self.axes.imshow(
            arr,
            origin="upper",
            cmap=colormap,
            norm=norm,
            alpha=fill_opacity,
            aspect="equal",
            interpolation="nearest",
            zorder=2,
        )

        self.axes.set_anchor("W")

        if contours and valid.size > 2:
            levels = self._make_contour_levels(
                valid,
                log_scale,
                minimum=minimum,
                maximum=maximum,
            )

            if levels.size >= 2:
                try:
                    self.axes.contour(
                        arr,
                        levels=levels,
                        colors="white",
                        linewidths=0.6,
                        alpha=contour_opacity,
                        zorder=3,
                    )
                except ValueError:
                    # A constant or nearly constant field cannot
                    # always produce usable contour levels.
                    pass

        self.axes.set_title(title)
        self.axes.set_xlabel("Column")
        self.axes.set_ylabel("Row")

        divider = make_axes_locatable(self.axes)

        self._colorbar_axes = divider.append_axes(
            "right",
            size="4%",
            pad=0.12,
        )

        self._colorbar = self.figure.colorbar(
            image,
            cax=self._colorbar_axes,
        )

        self._colorbar.set_label("Value")

        if tick_interval is not None and tick_interval > 0.0 and not log_scale:
            self._colorbar.locator = MultipleLocator(tick_interval)
            self._colorbar.update_ticks()

        self.draw_idle()

    @staticmethod
    def _make_norm(
        valid: np.ndarray,
        log_scale: bool,
        minimum: float | None = None,
        maximum: float | None = None,
    ):
        if valid.size == 0:
            raise ValueError("Color scale requires at least one valid value.")

        data_minimum = float(valid.min())
        data_maximum = float(valid.max())

        manual_range = minimum is not None or maximum is not None

        vmin = data_minimum if minimum is None else float(minimum)
        vmax = data_maximum if maximum is None else float(maximum)

        if log_scale:
            positive = valid[valid > 0.0]

            if positive.size == 0:
                raise ValueError("Logarithmic scale requires positive values.")

            if minimum is None:
                vmin = float(positive.min())

            if maximum is None:
                vmax = float(positive.max())

            if vmin <= 0.0:
                raise ValueError("Logarithmic scale minimum must be greater than zero.")

            if vmax < vmin:
                raise ValueError("Color scale maximum must be greater than minimum.")

            if vmax == vmin:
                if manual_range:
                    raise ValueError("Color scale maximum must be greater than minimum.")

                vmin /= 10.0
                vmax *= 10.0

            return LogNorm(
                vmin=vmin,
                vmax=vmax,
                clip=False,
            )

        if vmax < vmin:
            raise ValueError("Color scale maximum must be greater than minimum.")

        if vmax == vmin:
            if manual_range:
                raise ValueError("Color scale maximum must be greater than minimum.")

            padding = max(
                abs(vmin) * 0.01,
                1.0e-12,
            )
            vmin -= padding
            vmax += padding

        return Normalize(
            vmin=vmin,
            vmax=vmax,
            clip=False,
        )

    @staticmethod
    def _make_contour_levels(
        valid: np.ndarray,
        log_scale: bool,
        minimum: float | None = None,
        maximum: float | None = None,
    ) -> np.ndarray:
        if valid.size == 0:
            return np.array([], dtype=float)

        data_minimum = float(valid.min())
        data_maximum = float(valid.max())

        vmin = data_minimum if minimum is None else float(minimum)
        vmax = data_maximum if maximum is None else float(maximum)

        if log_scale:
            positive = valid[valid > 0.0]

            if positive.size == 0:
                return np.array([], dtype=float)

            if minimum is None:
                vmin = float(positive.min())

            if maximum is None:
                vmax = float(positive.max())

            if vmin <= 0.0 or vmax <= vmin:
                return np.array([], dtype=float)

            if np.isclose(
                np.log10(vmin),
                np.log10(vmax),
            ):
                return np.array([], dtype=float)

            return np.geomspace(
                vmin,
                vmax,
                num=10,
            )

        if vmax <= vmin or np.isclose(vmin, vmax):
            return np.array([], dtype=float)

        locator = MaxNLocator(nbins=10)
        levels = locator.tick_values(vmin, vmax)

        return levels[(levels >= vmin) & (levels <= vmax)]
