from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure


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
        from matplotlib.colors import LogNorm

        if self._colorbar is not None:
            self._colorbar.remove()
            self._colorbar = None
        self.axes.clear()

        arr = np.ma.masked_invalid(np.asarray(values, dtype=float))
        norm = None
        if log_scale:
            arr = np.ma.masked_less_equal(arr, 0.0)
            positive = arr.compressed()
            if positive.size:
                norm = LogNorm(vmin=float(positive.min()), vmax=float(positive.max()))

        image = self.axes.imshow(arr, origin="upper", cmap="viridis", norm=norm)
        if contours and arr.count() > 2:
            try:
                self.axes.contour(arr, colors="white", linewidths=0.5, alpha=0.65)
            except ValueError:
                pass
        self.axes.set_title(title)
        self.axes.set_xlabel("Column")
        self.axes.set_ylabel("Row")
        self._colorbar = self.figure.colorbar(image, ax=self.axes, label="Value")
        self.draw_idle()
