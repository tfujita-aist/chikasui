from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum

import numpy as np
from matplotlib import (
    colormaps,
    font_manager,
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.collections import PolyCollection
from matplotlib.colors import (
    Colormap,
    ListedColormap,
    LogNorm,
    Normalize,
)
from matplotlib.figure import Figure
from matplotlib.font_manager import (
    FontProperties,
)
from matplotlib.patches import (
    Polygon,
    Rectangle,
)
from matplotlib.ticker import MaxNLocator, MultipleLocator
from matplotlib.transforms import Affine2D
from mpl_toolkits.axes_grid1 import make_axes_locatable
from PySide6.QtCore import (
    Qt,
    Signal,
)
from PySide6.QtWidgets import QApplication

from chikasui.core.models import GridDefinition
from chikasui.spatial.tile_mosaic import (
    TileMosaic,
)
from chikasui.spatial.transform import (
    WEB_MERCATOR_CRS,
    CoordinateTransformError,
    crs_display_name,
    transform_coordinates,
    transform_grid_centers,
    transform_grid_edges,
)
from chikasui.visualization.orthogonal_sections import SectionGeometry
from chikasui.visualization.view_rotation import (
    normalize_rotation_degrees,
    unrotate_points,
    visible_unrotated_extent,
)
from chikasui.visualization.view_state import MapViewState, View2DState

JAPANESE_FONT_FAMILIES = (
    "Hiragino Sans",
    "Hiragino Kaku Gothic ProN",
    "Yu Gothic",
    "Meiryo",
    "Noto Sans CJK JP",
    "Noto Sans JP",
    "IPAexGothic",
    "IPAGothic",
)

FALLBACK_ATTRIBUTION = "Source: Geospatial Information Authority of Japan"


@dataclass(frozen=True)
class CellInspection:
    """Information about one inspected model cell."""

    row: int
    column: int
    value: float
    world_x: float
    world_y: float
    display_x: float
    display_y: float
    selected: bool


def _shift_pressed(event) -> bool:
    """Read the current Qt modifier state, with a Matplotlib fallback."""
    if QApplication.keyboardModifiers() & Qt.ShiftModifier:
        return True
    key = getattr(event, "key", None)
    return bool(key) and "shift" in str(key).lower().split("+")


class MouseInteractionMode(StrEnum):
    """Exclusive interaction mode for the 2D map canvas."""

    NAVIGATE = "navigate"
    SELECT_WINDOW = "select_window"


class MapCanvas(FigureCanvasQTAgg):
    cell_inspected = Signal(object)
    viewport_changed = Signal(object)
    view_orientation_changed = Signal(object)
    window_selection_finished = Signal(object)
    window_selection_cancelled = Signal()

    def __init__(self):
        self.figure = Figure()
        super().__init__(self.figure)

        self.axes = self.figure.add_subplot(111)

        # When equal aspect reduces the axes width, keep the map on
        # the left side of the available drawing area.
        self.axes.set_anchor("W")

        self._colorbar = None
        self._colorbar_axes = None
        self._viewport_key: tuple | None = None
        self._view_2d = View2DState()
        self._attribution_font = _japanese_font_properties()

        # Reserve ordinary outer margins. The colorbar is attached
        # directly to the map axes later.
        self.figure.subplots_adjust(
            left=0.06,
            right=0.96,
            bottom=0.08,
            top=0.94,
        )

        self._inspection_grid: GridDefinition | None = None
        self._inspection_values: np.ndarray | None = None
        self._inspection_background: TileMosaic | None = None
        self._inspection_background_enabled = False
        self._selected_cell: tuple[int, int] | None = None
        self._highlight_patch: Polygon | None = None
        self._last_hover_cell: tuple[int, int] | None = None

        self._mouse_press_position: tuple[float, float] | None = None

        self._pan_start_viewport: MapViewState | None = None

        self._pan_start_data: tuple[float, float] | None = None

        self._mouse_dragging = False
        self._rotation_drag_active = False
        self._rotation_drag_start_x = 0.0
        self._rotation_drag_start_angle = 0.0
        self._rotation_degrees_per_pixel = 0.5

        self._interaction_mode = MouseInteractionMode.NAVIGATE

        self._window_selection_start: tuple[float, float] | None = None

        self._window_selection_rectangle: Rectangle | None = None

        self._drag_threshold_pixels = 5.0
        self._zoom_factor = 1.2

        self.mpl_connect(
            "motion_notify_event",
            self._on_mouse_move,
        )

        self.mpl_connect(
            "button_press_event",
            self._on_mouse_press,
        )

        self.mpl_connect(
            "button_release_event",
            self._on_mouse_release,
        )

        self.mpl_connect(
            "scroll_event",
            self._on_mouse_scroll,
        )

        self.mpl_connect(
            "key_press_event",
            self._on_key_press,
        )

        self._background_image_artist = None
        self._background_attribution_artist = None
        self._background_opacity = 1.0

    def current_view_2d(self) -> View2DState:
        """Expose the current 2D view state without changing rendering."""
        return View2DState(
            plane=self._view_2d.plane,
            rotation_degrees=self._view_2d.rotation_degrees,
            viewport=self.current_viewport(),
        )

    def notify_view_orientation_changed(self) -> None:
        """Notify observers of the current 2D orientation state."""
        self.view_orientation_changed.emit(self.current_view_2d())

    def set_view_rotation(self, clockwise_degrees: float) -> None:
        """Rotate map artists without modifying their source coordinates."""
        angle = normalize_rotation_degrees(clockwise_degrees)
        self._view_2d = replace(self._view_2d, rotation_degrees=angle)
        self._apply_map_artist_rotation()
        self.notify_view_orientation_changed()
        self.draw_idle()
        if self._inspection_background_enabled:
            self.viewport_changed.emit(self.current_viewport())

    def _apply_map_artist_rotation(self) -> None:
        """Apply one shared rotation to map data artists, not the colorbar."""
        viewport = self.current_viewport()
        center_x = (viewport.xmin + viewport.xmax) / 2.0
        center_y = (viewport.ymin + viewport.ymax) / 2.0
        rotation = Affine2D().rotate_deg_around(center_x, center_y, -self._view_2d.rotation_degrees)
        artists = [*self.axes.images, *self.axes.collections]
        if self._highlight_patch is not None:
            artists.append(self._highlight_patch)
        for artist in artists:
            base = getattr(artist, "_chikasui_unrotated_transform", None)
            if base is None:
                base = artist.get_transform()
                artist._chikasui_unrotated_transform = base
            artist.set_transform(rotation + base)

    def current_unrotated_extent(self) -> tuple[float, float, float, float]:
        """Bounding box of source map coordinates visible after view rotation."""
        viewport = self.current_viewport()
        return visible_unrotated_extent(
            (viewport.xmin, viewport.xmax, viewport.ymin, viewport.ymax),
            center_x=(viewport.xmin + viewport.xmax) / 2.0,
            center_y=(viewport.ymin + viewport.ymax) / 2.0,
            clockwise_degrees=self._view_2d.rotation_degrees,
        )

    def current_viewport(
        self,
    ) -> MapViewState:
        """Return the current map-axis limits."""
        xmin, xmax = self.axes.get_xlim()
        ymin, ymax = self.axes.get_ylim()

        viewport = MapViewState(
            xmin=float(xmin),
            xmax=float(xmax),
            ymin=float(ymin),
            ymax=float(ymax),
        )
        viewport.validate()

        return viewport

    def set_viewport(
        self,
        viewport: MapViewState,
        *,
        notify: bool = False,
    ) -> None:
        """Apply map limits and optionally notify viewport listeners."""
        viewport.validate()

        self.axes.set_xlim(
            viewport.xmin,
            viewport.xmax,
        )
        self.axes.set_ylim(
            viewport.ymin,
            viewport.ymax,
        )

        self._apply_map_artist_rotation()
        self.draw_idle()

        if notify:
            self.viewport_changed.emit(viewport)

    def reset_viewport(
        self,
    ) -> None:
        """Forget the previous viewport identity."""
        self._viewport_key = None

    def fit_to_extent(
        self,
        extent: tuple[float, float, float, float],
    ) -> None:
        """Fit the map to the supplied extent."""
        xmin, xmax, ymin, ymax = extent

        viewport = MapViewState(
            xmin=float(xmin),
            xmax=float(xmax),
            ymin=float(ymin),
            ymax=float(ymax),
        )

        viewport.validate()

        self.axes.set_aspect(
            "equal",
            adjustable="box",
        )

        self.set_viewport(
            viewport,
            notify=True,
        )

    def fit_to_boundaries(
        self,
        viewport: MapViewState,
    ) -> None:
        """Display exact boundaries without distorting map geometry."""
        viewport.validate()

        self.axes.set_aspect(
            "equal",
            adjustable="box",
        )

        self.set_viewport(
            viewport,
            notify=True,
        )

    @property
    def interaction_mode(self) -> MouseInteractionMode:
        """Return the current exclusive pointer interaction mode."""
        return self._interaction_mode

    @property
    def _window_selection_active(self) -> bool:
        """Compatibility accessor for existing selection behavior."""
        return self._interaction_mode is MouseInteractionMode.SELECT_WINDOW

    def start_window_selection(
        self,
    ) -> None:
        """Enter rectangle-based window selection mode."""
        if self._window_selection_rectangle is not None:
            self._window_selection_rectangle.remove()
            self._window_selection_rectangle = None

        self._window_selection_start = None
        self._mouse_press_position = None
        self._pan_start_data = None
        self._pan_start_viewport = None
        self._mouse_dragging = False
        self._rotation_drag_active = False
        self._interaction_mode = MouseInteractionMode.SELECT_WINDOW

        self.setCursor(Qt.CrossCursor)
        self.draw_idle()

    def _end_window_selection(
        self,
    ) -> None:
        """Clear rectangle-selection state without emitting signals."""
        self._interaction_mode = MouseInteractionMode.NAVIGATE
        self._window_selection_start = None

        if self._window_selection_rectangle is not None:
            self._window_selection_rectangle.remove()
            self._window_selection_rectangle = None

        self.unsetCursor()
        self.draw_idle()

    def cancel_window_selection(
        self,
    ) -> None:
        """Cancel rectangle selection and notify listeners."""
        if not self._window_selection_active:
            return

        self._end_window_selection()
        self.window_selection_cancelled.emit()

    def replace_background_mosaic(
        self,
        mosaic: TileMosaic,
    ) -> None:
        """Replace background tiles while preserving the viewport."""
        if not self._inspection_background_enabled:
            raise RuntimeError("Background display mode is not active.")

        viewport = self.current_viewport()

        artist = self._background_image_artist

        if artist is None:
            artist = self.axes.imshow(
                mosaic.image,
                origin="upper",
                extent=mosaic.extent,
                alpha=self._background_opacity,
                aspect="equal",
                interpolation="nearest",
                zorder=0,
            )
            self._background_image_artist = artist
        else:
            artist.set_data(mosaic.image)
            artist.set_extent(mosaic.extent)

        self._inspection_background = mosaic

        if self._attribution_font is None:
            attribution = FALLBACK_ATTRIBUTION
        else:
            attribution = mosaic.provider.attribution

        if mosaic.failures:
            attribution += f" ({len(mosaic.failures)} tile(s) unavailable)"

        attribution_artist = self._background_attribution_artist

        if attribution_artist is None:
            self._background_attribution_artist = self.axes.text(
                0.995,
                0.005,
                attribution,
                transform=self.axes.transAxes,
                horizontalalignment="right",
                verticalalignment="bottom",
                fontsize=7,
                fontproperties=self._attribution_font,
                color="black",
                bbox={
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.75,
                    "pad": 2.0,
                },
                zorder=10,
            )
        else:
            attribution_artist.set_text(attribution)

        self.axes.set_xlim(
            viewport.xmin,
            viewport.xmax,
        )
        self.axes.set_ylim(
            viewport.ymin,
            viewport.ymax,
        )
        self._apply_map_artist_rotation()
        self.draw_idle()

    def _remove_colorbar(self) -> None:
        """Remove the current colorbar and its associated axes."""
        if self._colorbar is not None:
            # Matplotlib removes the colorbar axes as part of this call.
            self._colorbar.remove()

        self._colorbar = None
        self._colorbar_axes = None

    @staticmethod
    def _make_viewport_key(
        values: np.ndarray,
        grid: GridDefinition | None,
        background_enabled: bool,
    ) -> tuple:
        """Identify the model geometry and display coordinates."""
        if grid is None:
            return (
                "array",
                tuple(values.shape),
            )

        display_crs = WEB_MERCATOR_CRS if background_enabled else grid.crs

        return (
            "model-grid",
            id(grid),
            grid.nrow,
            grid.ncol,
            grid.xorigin,
            grid.yorigin,
            grid.angrot,
            grid.crs,
            display_crs,
            background_enabled,
        )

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
        grid: GridDefinition | None = None,
        background: TileMosaic | None = None,
        background_opacity: float = 1.0,
        colorbar_extend: str = "neither",
        background_enabled: bool | None = None,
    ) -> None:

        if not 0.0 <= fill_opacity <= 1.0:
            raise ValueError("Fill opacity must be between 0 and 1.")

        if not 0.0 <= contour_opacity <= 1.0:
            raise ValueError("Contour opacity must be between 0 and 1.")

        if not 0.0 <= background_opacity <= 1.0:
            raise ValueError("Background opacity must be between 0 and 1.")

        if colorbar_extend not in {
            "neither",
            "min",
            "max",
            "both",
        }:
            raise ValueError("Colorbar extend must be neither, min, max, or both.")

        raw_values = np.asarray(
            values,
            dtype=float,
        )

        if raw_values.ndim != 2:
            raise ValueError("MapCanvas requires a two-dimensional array.")

        if grid is not None:
            grid.validate_array_shape(raw_values)

        if background_enabled is None:
            background_enabled = background is not None

        if background_enabled:
            if grid is None:
                raise ValueError("A model grid is required for background maps.")
            if grid.crs is None:
                raise ValueError("A model CRS is required for background maps.")

        viewport_key = self._make_viewport_key(
            raw_values,
            grid,
            background_enabled,
        )

        previous_viewport = None

        if self._viewport_key == viewport_key:
            try:
                previous_viewport = self.current_viewport()
            except ValueError:
                previous_viewport = None

        self._remove_colorbar()
        self.axes.clear()
        self._background_image_artist = None
        self._background_attribution_artist = None
        self.axes.set_anchor("W")

        self._viewport_key = viewport_key

        self._inspection_grid = grid
        self._inspection_values = raw_values
        self._inspection_background = background
        self._background_opacity = background_opacity
        self._inspection_background_enabled = background_enabled
        self._last_hover_cell = None
        self._selected_cell = None
        self._highlight_patch = None

        arr = np.ma.masked_invalid(raw_values)

        valid = arr.compressed()

        if valid.size == 0:
            self.axes.set_title(f"{title} — no valid data")

            if grid is None:
                self.axes.set_xlabel("Column")
                self.axes.set_ylabel("Row")
            else:
                self.axes.set_xlabel("X")
                self.axes.set_ylabel("Y")

                xmin, xmax, ymin, ymax = grid.extent
                self.axes.set_xlim(
                    xmin,
                    xmax,
                )
                self.axes.set_ylim(
                    ymin,
                    ymax,
                )
                self.axes.set_aspect(
                    "equal",
                    adjustable="box",
                )

            if previous_viewport is not None:
                self.set_viewport(previous_viewport)

            self._apply_map_artist_rotation()
            self.draw_idle()
            return

        norm = self._make_norm(
            valid,
            log_scale,
            minimum=minimum,
            maximum=maximum,
        )

        display_colormap = _colormap_with_opacity(
            colormap,
            fill_opacity,
        )

        edge_coordinates = None
        center_coordinates = None
        display_extent = None
        axis_crs = None

        if grid is not None:
            if not background_enabled:
                edge_coordinates = grid.edge_coordinates
                center_coordinates = grid.center_coordinates
                display_extent = grid.extent
                axis_crs = crs_display_name(grid.crs) if grid.crs is not None else None
            else:
                try:
                    edge_coordinates = transform_grid_edges(
                        grid,
                        target_crs=(WEB_MERCATOR_CRS),
                    )
                    center_coordinates = transform_grid_centers(
                        grid,
                        target_crs=(WEB_MERCATOR_CRS),
                    )
                except CoordinateTransformError as exc:
                    raise ValueError(
                        f"Could not transform the model grid for the background map: {exc}"
                    ) from exc

                display_extent = _coordinate_extent(edge_coordinates)
                axis_crs = WEB_MERCATOR_CRS

        if background is not None:
            (
                background_xmin,
                background_xmax,
                background_ymin,
                background_ymax,
            ) = background.extent

            self._background_image_artist = self.axes.imshow(
                background.image,
                origin="upper",
                extent=(
                    background_xmin,
                    background_xmax,
                    background_ymin,
                    background_ymax,
                ),
                alpha=background_opacity,
                aspect="equal",
                interpolation="nearest",
                zorder=0,
            )

        if grid is None:
            image = self.axes.imshow(
                arr,
                origin="upper",
                cmap=display_colormap,
                norm=norm,
                alpha=None,
                aspect="equal",
                interpolation="nearest",
                zorder=2,
            )
        else:
            if edge_coordinates is None or display_extent is None:
                raise RuntimeError("Model-grid display coordinates were not prepared.")

            edge_x, edge_y = edge_coordinates

            image = self.axes.pcolormesh(
                edge_x,
                edge_y,
                arr,
                cmap=display_colormap,
                norm=norm,
                alpha=None,
                shading="flat",
                zorder=2,
            )

            xmin, xmax, ymin, ymax = display_extent

            self.axes.set_xlim(
                xmin,
                xmax,
            )
            self.axes.set_ylim(
                ymin,
                ymax,
            )
            self.axes.set_aspect(
                "equal",
                adjustable="box",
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
                    if grid is None:
                        self.axes.contour(
                            arr,
                            levels=levels,
                            colors="white",
                            linewidths=0.6,
                            alpha=contour_opacity,
                            zorder=3,
                        )
                    else:
                        if center_coordinates is None:
                            raise RuntimeError("Model-grid center coordinates were not prepared.")

                        center_x, center_y = center_coordinates

                        self.axes.contour(
                            center_x,
                            center_y,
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

        if grid is None:
            self.axes.set_xlabel("Column")
            self.axes.set_ylabel("Row")
        elif axis_crs is None:
            self.axes.set_xlabel("X")
            self.axes.set_ylabel("Y")
        else:
            self.axes.set_xlabel(f"X ({axis_crs})")
            self.axes.set_ylabel(f"Y ({axis_crs})")

        if background is not None:
            if self._attribution_font is None:
                attribution = FALLBACK_ATTRIBUTION
            else:
                attribution = background.provider.attribution

            if background.failures:
                attribution = f"{attribution} ({len(background.failures)} tile(s) unavailable)"

            self._background_attribution_artist = self.axes.text(
                0.995,
                0.005,
                attribution,
                transform=self.axes.transAxes,
                horizontalalignment="right",
                verticalalignment="bottom",
                fontsize=7,
                fontproperties=self._attribution_font,
                color="black",
                bbox={
                    "facecolor": "white",
                    "edgecolor": "none",
                    "alpha": 0.75,
                    "pad": 2.0,
                },
                zorder=10,
            )

        divider = make_axes_locatable(self.axes)

        self._colorbar_axes = divider.append_axes(
            "right",
            size="4%",
            pad=0.12,
        )

        self._colorbar = self.figure.colorbar(
            image,
            cax=self._colorbar_axes,
            extend=colorbar_extend,
            extendrect=True,
        )

        self._colorbar.set_label("Value")

        if tick_interval is not None and tick_interval > 0.0 and not log_scale:
            self._colorbar.locator = MultipleLocator(tick_interval)
            self._colorbar.update_ticks()

        if previous_viewport is not None:
            self.set_viewport(previous_viewport)

        self._apply_map_artist_rotation()
        self.draw_idle()

    def show_section(
        self,
        section: SectionGeometry,
        *,
        title: str,
        colormap="viridis",
        minimum=None,
        maximum=None,
        log_scale=False,
        fill_opacity=1.0,
        colorbar_extend="neither",
    ) -> None:
        """Render an orthogonal vertical section with equal horizontal/vertical scale."""
        previous = (
            self.current_viewport()
            if self._viewport_key == ("section", section.plane, section.index)
            else None
        )
        self._remove_colorbar()
        self.axes.clear()
        self._background_image_artist = None
        self._inspection_background_enabled = False
        self._inspection_grid = None
        self._inspection_values = None
        self._selected_cell = None
        self._highlight_patch = None
        self._viewport_key = ("section", section.plane, section.index)
        self._section_extent = section.extent
        valid = section.values[np.isfinite(section.values)]
        cmap = _colormap_with_opacity(colormap, fill_opacity)
        collection = PolyCollection(
            section.polygons, edgecolors="0.3", linewidths=0.4, cmap=cmap, zorder=2
        )
        if valid.size:
            collection.set_norm(self._make_norm(valid, log_scale, minimum, maximum))
        collection.set_array(np.ma.masked_invalid(section.values))
        self.axes.add_collection(collection)
        self.axes.set_xlim(section.extent[0], section.extent[1])
        self.axes.set_ylim(section.extent[2], section.extent[3])
        self.axes.set_aspect("equal", adjustable="box")
        self.axes.set_anchor("W")
        self.axes.set_xlabel("Distance along section")
        self.axes.set_ylabel("Elevation")
        self.axes.set_title(title)
        if valid.size:
            divider = make_axes_locatable(self.axes)
            self._colorbar_axes = divider.append_axes("right", size="4%", pad=0.12)
            self._colorbar = self.figure.colorbar(
                collection, cax=self._colorbar_axes, extend=colorbar_extend
            )
            self._colorbar.set_label("Value")
        if previous is not None:
            self.set_viewport(previous)
        self._apply_map_artist_rotation()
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

    def _cell_at_display_coordinate(
        self,
        display_x: float,
        display_y: float,
    ) -> tuple[int, int] | None:
        """Return the model cell under one displayed coordinate."""
        grid = self._inspection_grid

        if grid is None:
            return None

        viewport = self.current_viewport()
        unrotated_x, unrotated_y = unrotate_points(
            display_x,
            display_y,
            center_x=(viewport.xmin + viewport.xmax) / 2.0,
            center_y=(viewport.ymin + viewport.ymax) / 2.0,
            clockwise_degrees=self._view_2d.rotation_degrees,
        )
        display_x = float(unrotated_x)
        display_y = float(unrotated_y)
        world_x = display_x
        world_y = display_y

        if self._inspection_background_enabled:
            if grid.crs is None:
                return None

            try:
                converted_x, converted_y = transform_coordinates(
                    display_x,
                    display_y,
                    source_crs=(WEB_MERCATOR_CRS),
                    target_crs=grid.crs,
                )
            except CoordinateTransformError:
                return None

            world_x = float(converted_x)
            world_y = float(converted_y)

        return grid.cell_at_world_coordinate(
            world_x,
            world_y,
        )

    def _cell_inspection(
        self,
        row: int,
        column: int,
        *,
        selected: bool,
    ) -> CellInspection | None:
        grid = self._inspection_grid
        values = self._inspection_values

        if grid is None or values is None:
            return None

        world_x, world_y = grid.cell_center(
            row,
            column,
        )

        display_x = world_x
        display_y = world_y

        if self._inspection_background_enabled:
            if grid.crs is None:
                return None

            transformed_x, transformed_y = transform_coordinates(
                world_x,
                world_y,
                source_crs=grid.crs,
                target_crs=(WEB_MERCATOR_CRS),
            )
            display_x = float(transformed_x)
            display_y = float(transformed_y)

        return CellInspection(
            row=row,
            column=column,
            value=float(values[row, column]),
            world_x=float(world_x),
            world_y=float(world_y),
            display_x=float(display_x),
            display_y=float(display_y),
            selected=selected,
        )

    def _on_mouse_move(
        self,
        event,
    ) -> None:
        """Handle map panning or ordinary cell hovering."""
        if self._window_selection_active:
            self._update_window_rectangle(event)
            return

        if self._rotation_drag_active:
            if event.x is not None:
                delta_x = float(event.x) - self._rotation_drag_start_x
                self.set_view_rotation(
                    self._rotation_drag_start_angle + delta_x * self._rotation_degrees_per_pixel
                )
            return

        if self._mouse_press_position is not None:
            self._update_mouse_drag(event)
            return

        if (
            self._selected_cell is not None
            or event.inaxes is not self.axes
            or event.xdata is None
            or event.ydata is None
        ):
            return

        cell = self._cell_at_display_coordinate(
            float(event.xdata),
            float(event.ydata),
        )

        if cell == self._last_hover_cell:
            return

        self._last_hover_cell = cell

        if cell is None:
            self.cell_inspected.emit(None)
            return

        inspection = self._cell_inspection(
            cell[0],
            cell[1],
            selected=False,
        )

        self.cell_inspected.emit(inspection)

    def _update_mouse_drag(
        self,
        event,
    ) -> None:
        """Pan the map after the pointer exceeds the drag threshold."""
        if (
            self._mouse_press_position is None
            or self._pan_start_viewport is None
            or self._pan_start_data is None
        ):
            return

        delta_pixels = np.hypot(
            float(event.x) - self._mouse_press_position[0],
            float(event.y) - self._mouse_press_position[1],
        )

        if not self._mouse_dragging and delta_pixels < self._drag_threshold_pixels:
            return

        self._mouse_dragging = True

        # Convert the current screen position into data coordinates
        # using the current axes transform.
        current_data_x, current_data_y = self.axes.transData.inverted().transform(
            (
                float(event.x),
                float(event.y),
            )
        )

        start_x, start_y = self._pan_start_data

        delta_x = start_x - float(current_data_x)
        delta_y = start_y - float(current_data_y)

        viewport = self.current_viewport()

        self.set_viewport(
            MapViewState(
                xmin=viewport.xmin + delta_x,
                xmax=viewport.xmax + delta_x,
                ymin=viewport.ymin + delta_y,
                ymax=viewport.ymax + delta_y,
            )
        )

    def _on_mouse_release(
        self,
        event,
    ) -> None:
        """Complete a click or end a map-pan operation."""
        if self._window_selection_active:
            self._finish_window_rectangle(event)
            return

        if self._rotation_drag_active:
            self._rotation_drag_active = False
            self._mouse_press_position = None
            self._pan_start_viewport = None
            self._pan_start_data = None
            self._mouse_dragging = False
            self._last_hover_cell = None
            self.viewport_changed.emit(self.current_viewport())
            return

        if self._mouse_press_position is None:
            return

        was_dragging = self._mouse_dragging

        self._mouse_press_position = None
        self._pan_start_viewport = None
        self._pan_start_data = None
        self._mouse_dragging = False

        if was_dragging:
            self._last_hover_cell = None
            self.viewport_changed.emit(self.current_viewport())
            return

        if (
            event.button != 1
            or event.inaxes is not self.axes
            or event.xdata is None
            or event.ydata is None
        ):
            return

        self._on_mouse_click(event)

    def _on_mouse_scroll(
        self,
        event,
    ) -> None:
        """Zoom the map around the mouse cursor."""
        if event.inaxes is not self.axes or event.xdata is None or event.ydata is None:
            return

        if event.button == "up":
            scale = 1.0 / self._zoom_factor
        elif event.button == "down":
            scale = self._zoom_factor
        else:
            return

        viewport = self.current_viewport()

        cursor_x = float(event.xdata)
        cursor_y = float(event.ydata)

        new_xmin = cursor_x + (viewport.xmin - cursor_x) * scale

        new_xmax = cursor_x + (viewport.xmax - cursor_x) * scale

        new_ymin = cursor_y + (viewport.ymin - cursor_y) * scale

        new_ymax = cursor_y + (viewport.ymax - cursor_y) * scale

        self.set_viewport(
            MapViewState(
                xmin=new_xmin,
                xmax=new_xmax,
                ymin=new_ymin,
                ymax=new_ymax,
            ),
            notify=True,
        )

    def _on_mouse_press(
        self,
        event,
    ) -> None:
        """Record the starting point of a possible click or pan."""
        if self._window_selection_active:
            self._start_window_rectangle(event)
            return

        if (
            event.button != 1
            or event.inaxes is not self.axes
            or event.xdata is None
            or event.ydata is None
        ):
            return

        # Matplotlib uses event.key for modifiers held during mouse press.
        # Only a left press with Shift starts rotation; ordinary press pans.
        if _shift_pressed(event):
            self._rotation_drag_active = True
            self._rotation_drag_start_x = float(event.x)
            self._rotation_drag_start_angle = self._view_2d.rotation_degrees
            return

        self._mouse_press_position = (
            float(event.x),
            float(event.y),
        )

        self._pan_start_data = (
            float(event.xdata),
            float(event.ydata),
        )

        self._pan_start_viewport = self.current_viewport()

        self._mouse_dragging = False

    def _on_key_press(
        self,
        event,
    ) -> None:
        """Cancel rectangle selection when Escape is pressed."""
        if self._window_selection_active and event.key == "escape":
            self.cancel_window_selection()

    def _start_window_rectangle(
        self,
        event,
    ) -> None:
        """Start drawing a map-window selection rectangle."""
        if (
            event.button != 1
            or event.inaxes is not self.axes
            or event.xdata is None
            or event.ydata is None
        ):
            return

        start_x = float(event.xdata)
        start_y = float(event.ydata)

        self._window_selection_start = (
            start_x,
            start_y,
        )

        if self._window_selection_rectangle is not None:
            self._window_selection_rectangle.remove()

        self._window_selection_rectangle = Rectangle(
            (start_x, start_y),
            0.0,
            0.0,
            facecolor="#3399ff",
            edgecolor="#0066cc",
            linewidth=1.5,
            linestyle="--",
            alpha=0.25,
            zorder=30,
        )

        self.axes.add_patch(self._window_selection_rectangle)

        self.draw_idle()

    def _update_window_rectangle(
        self,
        event,
    ) -> None:
        """Update the rectangle while the mouse is dragged."""
        if self._window_selection_start is None:
            return

        rectangle = self._window_selection_rectangle

        if rectangle is None:
            return

        if event.x is None or event.y is None:
            return

        current_x, current_y = self.axes.transData.inverted().transform(
            (
                float(event.x),
                float(event.y),
            )
        )

        start_x, start_y = self._window_selection_start

        minimum_x = min(
            start_x,
            float(current_x),
        )
        minimum_y = min(
            start_y,
            float(current_y),
        )

        width = abs(float(current_x) - start_x)
        height = abs(float(current_y) - start_y)

        rectangle.set_xy(
            (
                minimum_x,
                minimum_y,
            )
        )
        rectangle.set_width(width)
        rectangle.set_height(height)

        self.draw_idle()

    def _finish_window_rectangle(
        self,
        event,
    ) -> None:
        """Finish selecting a rectangular map window."""
        if event.button != 1:
            return

        if self._window_selection_start is None:
            return

        if event.x is None or event.y is None:
            return

        start_x, start_y = self._window_selection_start

        end_x, end_y = self.axes.transData.inverted().transform(
            (
                float(event.x),
                float(event.y),
            )
        )

        minimum_x = min(
            start_x,
            float(end_x),
        )
        maximum_x = max(
            start_x,
            float(end_x),
        )

        minimum_y = min(
            start_y,
            float(end_y),
        )
        maximum_y = max(
            start_y,
            float(end_y),
        )

        self._end_window_selection()

        if maximum_x - minimum_x <= 0.0 or maximum_y - minimum_y <= 0.0:
            self.window_selection_cancelled.emit()
            return

        viewport = MapViewState(
            xmin=minimum_x,
            xmax=maximum_x,
            ymin=minimum_y,
            ymax=maximum_y,
        )

        self.fit_to_boundaries(viewport)

        self.window_selection_finished.emit(viewport)

    def _on_mouse_click(
        self,
        event,
    ) -> None:
        if (
            event.button != 1
            or event.inaxes is not self.axes
            or event.xdata is None
            or event.ydata is None
        ):
            return

        cell = self._cell_at_display_coordinate(
            float(event.xdata),
            float(event.ydata),
        )

        if cell is None:
            return

        if cell == self._selected_cell:
            self._clear_cell_selection()
            self._last_hover_cell = None

            inspection = self._cell_inspection(
                cell[0],
                cell[1],
                selected=False,
            )
            self.cell_inspected.emit(inspection)
            return

        self._selected_cell = cell
        self._draw_cell_highlight(
            cell[0],
            cell[1],
        )

        inspection = self._cell_inspection(
            cell[0],
            cell[1],
            selected=True,
        )
        self.cell_inspected.emit(inspection)

    def _draw_cell_highlight(
        self,
        row: int,
        column: int,
    ) -> None:
        self._remove_highlight_patch()

        grid = self._inspection_grid

        if grid is None:
            return

        polygon_x, polygon_y = grid.cell_edge_coordinates(
            row,
            column,
        )

        if self._inspection_background_enabled:
            if grid.crs is None:
                return

            polygon_x, polygon_y = transform_coordinates(
                polygon_x,
                polygon_y,
                source_crs=grid.crs,
                target_crs=(WEB_MERCATOR_CRS),
            )

        vertices = np.column_stack(
            (
                polygon_x,
                polygon_y,
            )
        )

        self._highlight_patch = Polygon(
            vertices,
            closed=True,
            facecolor="#ffff00",
            edgecolor="#ff6600",
            linewidth=1.5,
            alpha=0.65,
            zorder=20,
        )
        self.axes.add_patch(self._highlight_patch)
        self._apply_map_artist_rotation()
        self.draw_idle()

    def _remove_highlight_patch(self) -> None:
        if self._highlight_patch is None:
            return

        try:
            self._highlight_patch.remove()
        except ValueError:
            pass

        self._highlight_patch = None

    def _clear_cell_selection(self) -> None:
        self._selected_cell = None
        self._remove_highlight_patch()
        self.draw_idle()


def _colormap_with_opacity(
    colormap: str | Colormap,
    opacity: float,
    samples: int = 2048,
) -> Colormap:
    """
    Return a colormap with opacity multiplied into every RGBA color.

    Transparent under, over, and bad colors remain transparent.
    """
    if not 0.0 <= opacity <= 1.0:
        raise ValueError("Colormap opacity must be between 0 and 1.")

    source = colormaps.get_cmap(colormap)

    positions = np.linspace(
        0.0,
        1.0,
        samples,
    )

    colors = np.asarray(
        source(positions),
        dtype=float,
    ).copy()

    colors[:, 3] *= opacity

    result = ListedColormap(
        colors,
        name=source.name,
    )

    under = np.asarray(
        source(-np.inf),
        dtype=float,
    ).copy()
    over = np.asarray(
        source(np.inf),
        dtype=float,
    ).copy()
    bad = np.asarray(
        source(np.nan),
        dtype=float,
    ).copy()

    under[3] *= opacity
    over[3] *= opacity
    bad[3] *= opacity

    return result.with_extremes(
        under=tuple(under),
        over=tuple(over),
        bad=tuple(bad),
    )


def _coordinate_extent(
    coordinates: tuple[
        np.ndarray,
        np.ndarray,
    ],
) -> tuple[
    float,
    float,
    float,
    float,
]:
    """Return xmin, xmax, ymin, ymax from coordinate arrays."""
    x_values, y_values = coordinates

    if x_values.shape != y_values.shape:
        raise ValueError("Coordinate arrays must have matching shapes.")

    if x_values.size == 0 or y_values.size == 0:
        raise ValueError("Coordinate arrays must not be empty.")

    if np.any(~np.isfinite(x_values)) or np.any(~np.isfinite(y_values)):
        raise ValueError("Coordinate arrays must contain finite values.")

    return (
        float(x_values.min()),
        float(x_values.max()),
        float(y_values.min()),
        float(y_values.max()),
    )


def _japanese_font_properties() -> FontProperties | None:
    """Return an installed Japanese font for Matplotlib text."""
    for family in JAPANESE_FONT_FAMILIES:
        properties = FontProperties(family=family)

        try:
            font_path = font_manager.findfont(
                properties,
                fallback_to_default=False,
            )
        except ValueError:
            continue

        return FontProperties(fname=font_path)

    return None
