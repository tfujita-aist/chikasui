from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_qtagg import (
    FigureCanvasQTAgg,
)
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import (
    LogFormatterMathtext,
    LogLocator,
    MaxNLocator,
    NullLocator,
    ScalarFormatter,
)
from PySide6.QtWidgets import QSizePolicy

from chikasui.visualization.colormaps import (
    AxisScale,
    CustomColorScale,
    RangeStyleMode,
)


class ColorScalePreview(FigureCanvasQTAgg):
    """Compact horizontal preview of one custom color scale."""

    def __init__(
        self,
        parent=None,
    ) -> None:
        self.figure = Figure(
            figsize=(6.0, 0.5),
        )
        super().__init__(self.figure)

        self.setParent(parent)
        self.setMinimumHeight(88)
        self.setMaximumHeight(110)
        self.setSizePolicy(
            QSizePolicy.Expanding,
            QSizePolicy.Fixed,
        )
        self.figure.subplots_adjust(
            left=0.065,
            right=0.935,
            bottom=0.32,
            top=0.82,
        )

        self.axes = self.figure.add_subplot(111)
        self._last_scale: CustomColorScale | None = None

        self.clear_preview()

    def clear_preview(
        self,
        message: str = ("No valid color scale"),
    ) -> None:
        """Clear the preview and display a status message."""
        self.axes.clear()
        self.axes.set_axis_off()
        self.axes.text(
            0.5,
            0.5,
            message,
            horizontalalignment="center",
            verticalalignment="center",
            transform=self.axes.transAxes,
            color="gray",
        )
        self._last_scale = None
        self.draw_idle()

    def _draw_range_extensions(
        self,
        scale: CustomColorScale,
        colormap,
    ) -> None:
        """Draw visible under and over colors beside the preview strip."""
        extension_width = 0.035

        if scale.under_style.mode != RangeStyleMode.TRANSPARENT:
            self.axes.add_patch(
                Rectangle(
                    (
                        -extension_width,
                        0.0,
                    ),
                    extension_width,
                    1.0,
                    transform=self.axes.transAxes,
                    facecolor=colormap(-np.inf),
                    edgecolor="black",
                    linewidth=0.6,
                    clip_on=False,
                    zorder=4,
                )
            )

        if scale.over_style.mode != RangeStyleMode.TRANSPARENT:
            self.axes.add_patch(
                Rectangle(
                    (
                        1.0,
                        0.0,
                    ),
                    extension_width,
                    1.0,
                    transform=self.axes.transAxes,
                    facecolor=colormap(np.inf),
                    edgecolor="black",
                    linewidth=0.6,
                    clip_on=False,
                    zorder=4,
                )
            )

    def show_scale(
        self,
        scale: CustomColorScale,
    ) -> None:
        """Render a custom scale as a horizontal color strip."""
        scale.validate()

        self.axes.clear()
        self.axes.set_axis_on()

        colormap = scale.to_colormap(samples=2048)

        if scale.axis_scale == AxisScale.LOGARITHMIC:
            positions = np.geomspace(
                scale.minimum,
                scale.maximum,
                num=2048,
            )
            self.axes.set_xscale("log")
        else:
            positions = np.linspace(
                scale.minimum,
                scale.maximum,
                num=2048,
            )
            self.axes.set_xscale("linear")

        color_values = np.linspace(
            0.0,
            1.0,
            num=positions.size,
        )

        strip = np.vstack(
            [
                color_values,
                color_values,
            ]
        )

        self.axes.pcolormesh(
            positions,
            np.array([0.0, 1.0]),
            strip,
            cmap=colormap,
            shading="auto",
        )

        self.axes.add_patch(
            Rectangle(
                (
                    0.0,
                    0.0,
                ),
                1.0,
                1.0,
                transform=self.axes.transAxes,
                facecolor="none",
                edgecolor="black",
                linewidth=0.6,
                clip_on=False,
                zorder=4,
            )
        )

        self._draw_range_extensions(
            scale,
            colormap,
        )

        for boundary in scale.internal_boundaries():
            self.axes.axvline(
                boundary,
                color="black",
                linewidth=0.6,
                alpha=0.8,
            )

        self.axes.set_xlim(
            scale.minimum,
            scale.maximum,
        )
        self.axes.set_ylim(0.0, 1.0)
        self.axes.set_yticks([])
        self.axes.set_ylabel("")

        if scale.axis_scale == AxisScale.LOGARITHMIC:
            self.axes.xaxis.set_major_locator(
                LogLocator(
                    base=10.0,
                    subs=(1.0,),
                )
            )
            self.axes.xaxis.set_major_formatter(
                LogFormatterMathtext(
                    base=10.0,
                    labelOnlyBase=True,
                )
            )

            # Keep the compact preview readable. Intermediate values
            # such as 2 x 10^-1 are represented by position rather
            # than additional tick marks and labels.
            self.axes.xaxis.set_minor_locator(NullLocator())
        else:
            self.axes.xaxis.set_major_locator(MaxNLocator(nbins=6))
            self.axes.xaxis.set_major_formatter(ScalarFormatter())
            self.axes.xaxis.set_minor_locator(NullLocator())

        self.axes.tick_params(
            axis="x",
            labelsize=6,
            pad=1,
            length=1.5,
            width=0.6,
        )

        for spine in self.axes.spines.values():
            spine.set_linewidth(0.6)

        self.axes.margins(
            x=0.0,
            y=0.0,
        )

        self._last_scale = scale
        self.draw_idle()
