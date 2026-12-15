from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
from PySide6.QtCore import (
    QProcess,
    QSettings,
    Qt,
    QThreadPool,
    QTimer,
)
from PySide6.QtGui import QAction, QActionGroup
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QStatusBar,
    QTabWidget,
    QToolBar,
    QWidget,
)

from chikasui.core.models import GridDefinition
from chikasui.gui.background_tile_worker import (
    BackgroundTileWorker,
)
from chikasui.gui.dialogs.camera_orientation_dialog import CameraOrientationDialog
from chikasui.gui.dialogs.color_scale_manager import (
    ColorScaleManagerDialog,
)
from chikasui.gui.dialogs.grid_georeference import (
    GridGeoreferenceDialog,
)
from chikasui.gui.dialogs.result_summary import (
    ResultSummaryDialog,
)
from chikasui.gui.dialogs.window_boundaries import (
    WindowBoundariesDialog,
)
from chikasui.gui.map_canvas import (
    CellInspection,
    MapCanvas,
    MapViewState,
)
from chikasui.gui.scientific_spinbox import ScientificDoubleSpinBox
from chikasui.gui.view3d import Model3DView
from chikasui.readers.detect import open_result
from chikasui.readers.grid import (
    GridLoadError,
    ModelSelectionError,
    load_model_grid,
)
from chikasui.readers.modpath import (
    EndpointResult,
    PathlineResult,
)
from chikasui.results.summary import (
    calculate_array_statistics,
    calculate_result_file_summary,
)
from chikasui.spatial.grid_diagnostics import (
    build_grid_diagnostic_report,
)
from chikasui.spatial.tile_mosaic import (
    TileMosaic,
    fetch_tile_mosaic,
)
from chikasui.spatial.tile_provider import (
    TileCache,
    TileProvider,
    TileProviderError,
    default_tile_cache_root,
    load_tile_providers,
)
from chikasui.spatial.tiles import (
    TileCalculationError,
    TooManyTilesError,
    choose_zoom_for_extent,
    tile_range_for_extent,
)
from chikasui.spatial.transform import (
    WEB_MERCATOR_CRS,
    CoordinateTransformError,
    crs_display_name,
    transform_coordinates,
    transform_grid_extent,
)
from chikasui.visualization.camera_orientation import CameraAngles
from chikasui.visualization.color_scale_library import (
    ColorScaleLibrary,
    ColorScaleLibraryError,
)
from chikasui.visualization.colormaps import (
    AxisScale,
    CustomColorScale,
)
from chikasui.visualization.orthogonal_sections import extract_section
from chikasui.visualization.settings import (
    ColorScaleSettings,
)
from chikasui.visualization.value_filter import (
    ValueFilterMode,
    ValueVisibilityFilter,
    apply_value_visibility_filter,
)
from chikasui.visualization.view_state import View2DState, ViewPlane

WINDOW_STATE_VERSION = 1

COLORMAP_NAMES = (
    "viridis",
    "plasma",
    "inferno",
    "magma",
    "cividis",
    "turbo",
    "terrain",
    "rainbow",
    "jet",
    "Blues",
    "YlGnBu",
    "Spectral",
    "coolwarm",
)

BUILTIN_COLORMAP_PREFIX = "builtin:"
CUSTOM_COLORMAP_PREFIX = "custom:"
DEFAULT_COLORMAP_NAME = "viridis"

DEFAULT_REVERSE_COLORMAP = False
DEFAULT_LOGARITHMIC = False
DEFAULT_AUTO_RANGE = True
DEFAULT_MINIMUM = 0.0
DEFAULT_MAXIMUM = 1.0
DEFAULT_TICK_INTERVAL = 0.1
DEFAULT_FILL_OPACITY = 100
DEFAULT_SHOW_CONTOURS = True
DEFAULT_CONTOUR_OPACITY = 75
DEFAULT_MASK_NO_DATA = True
DEFAULT_NO_DATA_VALUE = -999.0
BACKGROUND_NONE_KEY = "none"
DEFAULT_BACKGROUND_KEY = BACKGROUND_NONE_KEY
DEFAULT_BACKGROUND_OPACITY = 100
DEFAULT_VALUE_FILTER_ENABLED = False
DEFAULT_VALUE_FILTER_MODE = ValueFilterMode.KEEP_INSIDE
DEFAULT_VALUE_FILTER_MINIMUM = ""
DEFAULT_VALUE_FILTER_MAXIMUM = ""

SETTINGS_LIBRARY_PATH = "display/colorScaleLibraryPath"
SETTINGS_COLORMAP_KEY = "display/colormapKey"
SETTINGS_REVERSE_COLORMAP = "display/reverseColormap"
SETTINGS_LOGARITHMIC = "display/logarithmic"
SETTINGS_AUTO_RANGE = "display/autoRange"
SETTINGS_MINIMUM = "display/minimum"
SETTINGS_MAXIMUM = "display/maximum"
SETTINGS_TICK_INTERVAL = "display/tickInterval"
SETTINGS_FILL_OPACITY = "display/fillOpacity"
SETTINGS_SHOW_CONTOURS = "display/showContours"
SETTINGS_CONTOUR_OPACITY = "display/contourOpacity"
SETTINGS_MASK_NO_DATA = "display/maskNoData"
SETTINGS_NO_DATA_VALUE = "display/noDataValue"
SETTINGS_BACKGROUND_KEY = "display/backgroundMap"
SETTINGS_BACKGROUND_OPACITY = "display/backgroundOpacity"
SETTINGS_VALUE_FILTER_ENABLED = "display/valueFilterEnabled"
SETTINGS_VALUE_FILTER_MODE = "display/valueFilterMode"
SETTINGS_VALUE_FILTER_MINIMUM = "display/valueFilterMinimum"
SETTINGS_VALUE_FILTER_MAXIMUM = "display/valueFilterMaximum"


def format_view_orientation(state: View2DState) -> str:
    """Format the 2D camera orientation for the status bar."""
    state.validate()
    return f"2D {state.plane.value.title()} | Rotation: {state.rotation_degrees:.1f}°"


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Chikasui 0.1.0")
        self.resize(1250, 800)
        self.settings = QSettings("Chikasui", "Chikasui")
        self.result = None
        self.current_array: np.ndarray | None = None
        self.result_summary_cache = None
        self._section_plane = "top"
        self._section_index = 0
        self.model_grid: GridDefinition | None = None
        self.original_model_grid: GridDefinition | None = None
        self.model_grid_path: Path | None = None
        self.model_grid_model_name: str | None = None
        self.background_mosaic: TileMosaic | None = None
        self.tile_provider_error: str | None = None
        try:
            loaded_providers = load_tile_providers()
        except TileProviderError as exc:
            loaded_providers = ()
            self.tile_provider_error = str(exc)
        self.tile_providers: dict[
            str,
            TileProvider,
        ] = {provider.id: provider for provider in loaded_providers}
        self.tile_cache = TileCache(default_tile_cache_root())
        self._background_request_id = 0
        self._background_workers: dict[
            int,
            BackgroundTileWorker,
        ] = {}
        self._background_active_request_id = None
        self._background_pending_request = None
        self._background_thread_pool = QThreadPool(self)
        self._background_thread_pool.setMaxThreadCount(2)
        self._background_update_timer = QTimer(self)
        self._background_update_timer.setSingleShot(True)
        self._background_update_timer.setInterval(250)
        self._background_update_timer.timeout.connect(self._update_background_for_viewport)
        self._background_force_refresh = True
        self.color_scale_library = ColorScaleLibrary()
        self._active_custom_scale_id: str | None = None
        self._builtin_auto_range = DEFAULT_AUTO_RANGE
        self._color_scale = ColorScaleSettings()
        self._updating_color_controls = False
        self.process = QProcess(self)
        self.process.readyReadStandardOutput.connect(self._read_stdout)
        self.process.readyReadStandardError.connect(self._read_stderr)
        self.process.started.connect(self._run_started)
        self.process.errorOccurred.connect(self._run_error)
        self.process.finished.connect(self._run_finished)
        self._build_ui()
        self.canvas.viewport_changed.connect(self._schedule_background_update)
        self.canvas.view_orientation_changed.connect(self._update_view_orientation_status)
        self._build_actions()
        self.view3d.camera_changed.connect(self._update_3d_camera_status)
        self._restore_window_state()
        self._restore_display_state()
        if self.tile_provider_error:
            self.statusBar().showMessage(
                self.tile_provider_error,
                10000,
            )

    @staticmethod
    def _create_value_spinbox() -> QDoubleSpinBox:
        spinbox = ScientificDoubleSpinBox()
        spinbox.setDecimals(8)
        spinbox.setRange(-1.0e30, 1.0e30)
        spinbox.setSingleStep(0.1)
        spinbox.setKeyboardTracking(False)
        return spinbox

    def _set_spinbox_value(
        self,
        spinbox: QDoubleSpinBox,
        value: float,
    ) -> None:
        """Set a spin-box value without triggering its signals."""
        blocked = spinbox.blockSignals(True)
        spinbox.setValue(value)
        spinbox.blockSignals(blocked)

    def _set_checkbox_value(
        self,
        checkbox: QCheckBox,
        checked: bool,
    ) -> None:
        """Set a check-box value without triggering its signals."""
        blocked = checkbox.blockSignals(True)
        checkbox.setChecked(checked)
        checkbox.blockSignals(blocked)

    @staticmethod
    def _setting_as_bool(
        value,
        *,
        default: bool,
    ) -> bool:
        """Convert a QSettings value to bool safely."""
        if value is None:
            return default

        if isinstance(value, bool):
            return value

        if isinstance(value, int):
            return bool(value)

        if isinstance(value, str):
            normalized = value.strip().casefold()

            if normalized in {
                "1",
                "true",
                "yes",
                "on",
            }:
                return True

            if normalized in {
                "0",
                "false",
                "no",
                "off",
                "",
            }:
                return False

        return default

    @staticmethod
    def _setting_as_float(
        value,
        *,
        default: float,
    ) -> float:
        """Convert a QSettings value to a finite float."""
        try:
            converted = float(value)
        except (TypeError, ValueError):
            return default

        if not np.isfinite(converted):
            return default

        return converted

    @staticmethod
    def _setting_as_int(
        value,
        *,
        default: int,
        minimum: int,
        maximum: int,
    ) -> int:
        """Convert and clamp a QSettings value to int."""
        try:
            converted = int(value)
        except (TypeError, ValueError):
            return default

        return max(
            minimum,
            min(maximum, converted),
        )

    @staticmethod
    def _optional_float_from_text(
        text: str,
        *,
        field_name: str,
    ) -> float | None:
        """Read an optional finite floating-point value."""
        stripped = text.strip()

        if not stripped:
            return None

        try:
            value = float(stripped)
        except ValueError as exc:
            raise ValueError(f"{field_name} must be a number or left blank.") from exc

        if not np.isfinite(value):
            raise ValueError(f"{field_name} must be finite.")

        return value

    def _current_value_filter(
        self,
    ) -> ValueVisibilityFilter:
        """Build and validate the current visibility filter."""
        minimum = self._optional_float_from_text(
            self.value_filter_minimum_edit.text(),
            field_name="Visible minimum",
        )
        maximum = self._optional_float_from_text(
            self.value_filter_maximum_edit.text(),
            field_name="Visible maximum",
        )

        mode_value = self.value_filter_mode_combo.currentData()

        try:
            mode = ValueFilterMode(mode_value)
        except (
            TypeError,
            ValueError,
        ) as exc:
            raise ValueError("Invalid value-filter mode.") from exc

        visibility_filter = ValueVisibilityFilter(
            enabled=(self.value_filter_check.isChecked()),
            mode=mode,
            minimum=minimum,
            maximum=maximum,
        )
        visibility_filter.validate()

        return visibility_filter

    def _on_value_filter_changed(
        self,
        _value,
    ) -> None:
        """Update controls and redraw after a filter-mode change."""
        self._update_value_filter_controls()
        self._commit_value_filter()

    def _commit_value_filter(
        self,
    ) -> None:
        """Validate and apply value-filter settings."""
        try:
            self._current_value_filter()
        except ValueError as exc:
            self.statusBar().showMessage(
                str(exc),
                5000,
            )
            return

        self.refresh_view()

    def _update_color_range_controls(self) -> None:
        if self._active_custom_scale_id is not None:
            self.log_check.setEnabled(False)
            self.auto_range_check.setEnabled(False)
            self.minimum_spin.setEnabled(False)
            self.maximum_spin.setEnabled(False)
            self.tick_interval_spin.setEnabled(False)
            return

        manual_range = not self.auto_range_check.isChecked()
        logarithmic = self.log_check.isChecked()

        self.minimum_spin.setEnabled(manual_range)
        self.maximum_spin.setEnabled(manual_range)

        # Linear tick intervals are not used in logarithmic mode.
        self.tick_interval_spin.setEnabled(manual_range and not logarithmic)

    def _update_value_filter_controls(
        self,
    ) -> None:
        """Enable range controls only when filtering is active."""
        enabled = self.value_filter_check.isChecked()

        self.value_filter_mode_combo.setEnabled(enabled)
        self.value_filter_minimum_edit.setEnabled(enabled)
        self.value_filter_maximum_edit.setEnabled(enabled)

    def _commit_color_range(self) -> None:
        """Validate and commit manually entered color limits."""
        if self._updating_color_controls:
            return

        if self.auto_range_check.isChecked():
            return

        minimum = self.minimum_spin.value()
        maximum = self.maximum_spin.value()

        error_message: str | None = None

        if maximum <= minimum:
            error_message = "Maximum must be greater than Minimum."
        elif self.log_check.isChecked() and minimum <= 0.0:
            error_message = "Logarithmic scale requires Minimum to be greater than zero."

        if error_message is not None:
            self._restore_committed_color_range()
            self.statusBar().showMessage(
                error_message,
                5000,
            )
            return

        self._color_scale.minimum = minimum
        self._color_scale.maximum = maximum

        self.refresh_view()

    def _restore_committed_color_range(self) -> None:
        """Restore the last color limits applied successfully."""
        self._updating_color_controls = True

        try:
            self._set_spinbox_value(
                self.minimum_spin,
                self._color_scale.minimum,
            )
            self._set_spinbox_value(
                self.maximum_spin,
                self._color_scale.maximum,
            )
        finally:
            self._updating_color_controls = False

    def _commit_tick_interval(self) -> None:
        """Validate and commit the colorbar tick interval."""
        if self._updating_color_controls:
            return

        if self.auto_range_check.isChecked():
            return

        if self.log_check.isChecked():
            return

        interval = self.tick_interval_spin.value()

        if interval <= 0.0:
            self._set_spinbox_value(
                self.tick_interval_spin,
                self._color_scale.tick_interval,
            )
            self.statusBar().showMessage(
                "Tick interval must be greater than zero.",
                5000,
            )
            return

        self._color_scale.tick_interval = interval
        self.refresh_view()

    def _commit_log_scale(
        self,
        checked: bool,
    ) -> None:
        """Validate and commit a scale-mode change."""
        if self._updating_color_controls:
            return

        if checked and not self.auto_range_check.isChecked() and self.minimum_spin.value() <= 0.0:
            self._set_checkbox_value(
                self.log_check,
                self._color_scale.logarithmic,
            )
            self._update_color_range_controls()

            self.statusBar().showMessage(
                "Logarithmic scale requires Minimum to be greater than zero.",
                5000,
            )
            return

        self._color_scale.logarithmic = checked
        self._update_color_range_controls()
        self.refresh_view()

    def _commit_auto_range(
        self,
        automatic: bool,
    ) -> None:
        """Apply automatic or manual color-range mode."""
        if self._updating_color_controls:
            return

        self._update_color_range_controls()

        if automatic:
            self.refresh_view()
            return

        # Switching from automatic to manual starts from the
        # exact limits currently displayed by the colorbar.
        self._color_scale.minimum = self.minimum_spin.value()
        self._color_scale.maximum = self.maximum_spin.value()
        self._color_scale.tick_interval = self.tick_interval_spin.value()
        self._color_scale.logarithmic = self.log_check.isChecked()

        self.refresh_view()

    def _populate_colormap_combo(
        self,
        *,
        selected_key: str | None = None,
    ) -> None:
        """Populate built-in and custom color-scale choices."""
        if selected_key is None:
            selected_key = (
                self.colormap_combo.currentData()
                if hasattr(
                    self,
                    "colormap_combo",
                )
                else None
            )

        self.colormap_combo.blockSignals(True)

        try:
            self.colormap_combo.clear()

            for name in COLORMAP_NAMES:
                self.colormap_combo.addItem(
                    name,
                    (f"{BUILTIN_COLORMAP_PREFIX}{name}"),
                )

            for scale in self.color_scale_library.scales:
                self.colormap_combo.addItem(
                    f"Custom: {scale.name}",
                    (f"{CUSTOM_COLORMAP_PREFIX}{scale.id}"),
                )

            selected_index = (
                self.colormap_combo.findData(selected_key) if selected_key is not None else -1
            )

            if selected_index < 0:
                selected_index = self.colormap_combo.findData(
                    f"{BUILTIN_COLORMAP_PREFIX}{DEFAULT_COLORMAP_NAME}"
                )

            if selected_index >= 0:
                self.colormap_combo.setCurrentIndex(selected_index)
        finally:
            self.colormap_combo.blockSignals(False)

    def _selected_custom_scale(
        self,
    ) -> CustomColorScale | None:
        """Return the custom scale selected in the combo box."""
        key = self.colormap_combo.currentData()

        if not isinstance(key, str):
            return None

        if not key.startswith(CUSTOM_COLORMAP_PREFIX):
            return None

        scale_id = key.removeprefix(CUSTOM_COLORMAP_PREFIX)

        try:
            return self.color_scale_library.get(scale_id)
        except ValueError:
            return None

    def _on_colormap_changed(
        self,
        _index: int,
    ) -> None:
        """Apply control-state changes for the selected color map."""
        custom_scale = self._selected_custom_scale()

        if custom_scale is None:
            was_custom = self._active_custom_scale_id is not None
            self._active_custom_scale_id = None

            if was_custom:
                self._restore_builtin_color_controls()
            else:
                self._update_color_range_controls()

            self.refresh_view()
            return

        if self._active_custom_scale_id is None:
            self._capture_builtin_color_controls()

        self._active_custom_scale_id = custom_scale.id
        self._apply_custom_scale_controls(custom_scale)
        self.refresh_view()

    def _capture_builtin_color_controls(
        self,
    ) -> None:
        """Remember built-in color controls before custom selection."""
        self._builtin_auto_range = self.auto_range_check.isChecked()

        self._color_scale.minimum = self.minimum_spin.value()
        self._color_scale.maximum = self.maximum_spin.value()
        self._color_scale.tick_interval = self.tick_interval_spin.value()
        self._color_scale.logarithmic = self.log_check.isChecked()

    def _apply_custom_scale_controls(
        self,
        scale: CustomColorScale,
    ) -> None:
        """Display and lock controls owned by a custom scale."""
        self._updating_color_controls = True

        try:
            self._set_checkbox_value(
                self.log_check,
                (scale.axis_scale == AxisScale.LOGARITHMIC),
            )
            self._set_checkbox_value(
                self.auto_range_check,
                False,
            )
            self._set_spinbox_value(
                self.minimum_spin,
                scale.minimum,
            )
            self._set_spinbox_value(
                self.maximum_spin,
                scale.maximum,
            )

            self.log_check.setEnabled(False)
            self.auto_range_check.setEnabled(False)
            self.minimum_spin.setEnabled(False)
            self.maximum_spin.setEnabled(False)
            self.tick_interval_spin.setEnabled(False)
        finally:
            self._updating_color_controls = False

    def _restore_builtin_color_controls(
        self,
    ) -> None:
        """Restore controls used before a custom scale was selected."""
        self._updating_color_controls = True

        try:
            self.log_check.setEnabled(True)
            self.auto_range_check.setEnabled(True)

            self._set_checkbox_value(
                self.log_check,
                self._color_scale.logarithmic,
            )
            self._set_checkbox_value(
                self.auto_range_check,
                self._builtin_auto_range,
            )
            self._set_spinbox_value(
                self.minimum_spin,
                self._color_scale.minimum,
            )
            self._set_spinbox_value(
                self.maximum_spin,
                self._color_scale.maximum,
            )
            self._set_spinbox_value(
                self.tick_interval_spin,
                self._color_scale.tick_interval,
            )
        finally:
            self._updating_color_controls = False

        self._update_color_range_controls()

    def _build_ui(self):
        self.canvas = MapCanvas()

        self.canvas.window_selection_finished.connect(self._on_window_selection_finished)
        self.canvas.window_selection_cancelled.connect(self._on_window_selection_cancelled)

        self.canvas.cell_inspected.connect(self._show_cell_status)

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)

        self.tabs = QTabWidget()
        self.tabs.addTab(self.canvas, "Map")
        self.view3d = Model3DView(self)
        self._map_3d_tab_index = self.tabs.addTab(self.view3d, "3D")
        self.tabs.addTab(self.log, "Run log")

        # The map/log tabs occupy the central workspace.
        self.setCentralWidget(self.tabs)
        self.tabs.currentChanged.connect(self._on_view_tab_changed)

        # Right-side properties panel.
        properties_panel = QWidget()
        form = QFormLayout(properties_panel)
        form.setContentsMargins(8, 8, 8, 8)

        self.file_label = QLabel("No file open")
        self.file_label.setWordWrap(True)

        self.grid_file_label = QLabel("None")
        self.grid_file_label.setWordWrap(True)
        self.grid_file_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.grid_shape_label = QLabel("—")
        self.grid_crs_label = QLabel("—")
        self.grid_origin_label = QLabel("—")
        self.grid_rotation_label = QLabel("—")

        self.background_combo = QComboBox()
        self.background_combo.addItem(
            "None",
            BACKGROUND_NONE_KEY,
        )
        for provider in self.tile_providers.values():
            self.background_combo.addItem(
                provider.name,
                provider.id,
            )
        self.background_combo.currentIndexChanged.connect(self._on_background_changed)
        self.background_opacity_spin = QSpinBox()
        self.background_opacity_spin.setRange(
            0,
            100,
        )
        self.background_opacity_spin.setSuffix("%")
        self.background_opacity_spin.setValue(DEFAULT_BACKGROUND_OPACITY)
        self.background_opacity_spin.valueChanged.connect(self._on_background_opacity_changed)
        self.refresh_background_button = QPushButton("Refresh Background")
        self.refresh_background_button.setEnabled(False)
        self.refresh_background_button.clicked.connect(self.refresh_background_map)

        self.time_combo = QComboBox()
        self.time_combo.currentIndexChanged.connect(self.refresh_view)

        self.layer_spin = QSpinBox()
        self.layer_spin.setMinimum(1)
        self.layer_spin.valueChanged.connect(self.refresh_view)

        self.colormap_combo = QComboBox()
        self._populate_colormap_combo()
        self.colormap_combo.currentIndexChanged.connect(self._on_colormap_changed)

        self.manage_colormaps_button = QPushButton("Manage...")
        self.manage_colormaps_button.clicked.connect(self.open_color_scale_manager)

        colormap_row = QWidget()
        colormap_layout = QHBoxLayout(colormap_row)
        colormap_layout.setContentsMargins(
            0,
            0,
            0,
            0,
        )
        colormap_layout.addWidget(
            self.colormap_combo,
            stretch=1,
        )
        colormap_layout.addWidget(self.manage_colormaps_button)

        self.reverse_colormap_check = QCheckBox("Reverse")
        self.reverse_colormap_check.toggled.connect(self.refresh_view)

        self.log_check = QCheckBox("Logarithmic")
        self.log_check.toggled.connect(self._commit_log_scale)

        self.auto_range_check = QCheckBox("Automatic")
        self.auto_range_check.setChecked(DEFAULT_AUTO_RANGE)
        self.auto_range_check.toggled.connect(self._commit_auto_range)

        self.minimum_spin = self._create_value_spinbox()
        self.minimum_spin.setValue(DEFAULT_MINIMUM)
        self.minimum_spin.editingFinished.connect(self._commit_color_range)

        self.maximum_spin = self._create_value_spinbox()
        self.maximum_spin.setValue(DEFAULT_MAXIMUM)
        self.maximum_spin.editingFinished.connect(self._commit_color_range)

        self.tick_interval_spin = self._create_value_spinbox()
        self.tick_interval_spin.setMinimum(0.0)
        self.tick_interval_spin.setValue(DEFAULT_TICK_INTERVAL)
        self.tick_interval_spin.editingFinished.connect(self._commit_tick_interval)

        self.contour_check = QCheckBox("Show contours")
        self.contour_check.setChecked(DEFAULT_SHOW_CONTOURS)
        self.contour_check.toggled.connect(self.refresh_view)

        self.fill_opacity_spin = QSpinBox()
        self.fill_opacity_spin.setRange(0, 100)
        self.fill_opacity_spin.setSuffix(" %")
        self.fill_opacity_spin.setValue(DEFAULT_FILL_OPACITY)
        self.fill_opacity_spin.valueChanged.connect(self.refresh_view)

        self.contour_opacity_spin = QSpinBox()
        self.contour_opacity_spin.setRange(0, 100)
        self.contour_opacity_spin.setSuffix(" %")
        self.contour_opacity_spin.setValue(DEFAULT_CONTOUR_OPACITY)
        self.contour_opacity_spin.valueChanged.connect(self.refresh_view)

        self.mask_value_check = QCheckBox("Mask specified value")
        self.mask_value_check.setChecked(DEFAULT_MASK_NO_DATA)
        self.mask_value_check.toggled.connect(self._on_no_data_setting_changed)

        self.mask_value_spin = ScientificDoubleSpinBox()
        self.mask_value_spin.setDecimals(6)
        self.mask_value_spin.setRange(-1.0e30, 1.0e30)
        self.mask_value_spin.setValue(DEFAULT_NO_DATA_VALUE)
        self.mask_value_spin.valueChanged.connect(self._on_no_data_setting_changed)

        self.mask_value_spin = ScientificDoubleSpinBox()
        self.value_filter_check = QCheckBox("Enable")
        self.value_filter_check.setChecked(DEFAULT_VALUE_FILTER_ENABLED)
        self.value_filter_check.toggled.connect(self._on_value_filter_changed)

        self.value_filter_mode_combo = QComboBox()
        self.value_filter_mode_combo.addItem(
            "Keep inside range",
            ValueFilterMode.KEEP_INSIDE.value,
        )
        self.value_filter_mode_combo.addItem(
            "Keep outside range",
            ValueFilterMode.KEEP_OUTSIDE.value,
        )
        self.value_filter_mode_combo.currentIndexChanged.connect(self._on_value_filter_changed)

        self.value_filter_minimum_edit = QLineEdit()
        self.value_filter_minimum_edit.setPlaceholderText("No minimum")
        self.value_filter_minimum_edit.editingFinished.connect(self._commit_value_filter)

        self.value_filter_maximum_edit = QLineEdit()
        self.value_filter_maximum_edit.setPlaceholderText("No maximum")
        self.value_filter_maximum_edit.editingFinished.connect(self._commit_value_filter)

        self.export_button = QPushButton("Export current layer to CSV")
        self.export_button.clicked.connect(self.export_csv)

        form.addRow("File", self.file_label)
        form.addRow(
            "Grid file",
            self.grid_file_label,
        )
        form.addRow(
            "Grid shape",
            self.grid_shape_label,
        )
        form.addRow(
            "CRS",
            self.grid_crs_label,
        )
        form.addRow(
            "Origin",
            self.grid_origin_label,
        )
        form.addRow(
            "Rotation",
            self.grid_rotation_label,
        )
        form.addRow(
            "Background map",
            self.background_combo,
        )
        form.addRow(
            "Background opacity",
            self.background_opacity_spin,
        )
        form.addRow(
            "",
            self.refresh_background_button,
        )
        form.addRow("Time", self.time_combo)
        form.addRow("Layer", self.layer_spin)
        form.addRow("Colormap", colormap_row)
        form.addRow("Reverse", self.reverse_colormap_check)
        form.addRow("Scale", self.log_check)
        form.addRow("Auto range", self.auto_range_check)
        form.addRow("Minimum", self.minimum_spin)
        form.addRow("Maximum", self.maximum_spin)
        form.addRow("Tick interval", self.tick_interval_spin)
        form.addRow("Fill opacity", self.fill_opacity_spin)
        form.addRow("Contours", self.contour_check)
        form.addRow("Contour opacity", self.contour_opacity_spin)
        form.addRow("No-data", self.mask_value_check)
        form.addRow("No-data value", self.mask_value_spin)
        form.addRow(
            "Value filter",
            self.value_filter_check,
        )
        form.addRow(
            "Filter mode",
            self.value_filter_mode_combo,
        )
        form.addRow(
            "Visible minimum",
            self.value_filter_minimum_edit,
        )
        form.addRow(
            "Visible maximum",
            self.value_filter_maximum_edit,
        )
        form.addRow(self.export_button)

        self._update_color_range_controls()
        self._update_value_filter_controls()

        self.properties_dock = QDockWidget("Properties", self)
        self.properties_dock.setObjectName("propertiesDock")
        self.properties_dock.setAllowedAreas(Qt.LeftDockWidgetArea | Qt.RightDockWidgetArea)
        self.properties_dock.setWidget(properties_panel)
        self.properties_dock.setMinimumWidth(220)

        self.addDockWidget(
            Qt.RightDockWidgetArea,
            self.properties_dock,
        )

        self.setStatusBar(QStatusBar())
        self.view_orientation_label = QLabel(self)
        self.view_orientation_label.setObjectName("viewOrientationStatus")
        self.statusBar().addPermanentWidget(self.view_orientation_label)
        self._update_view_orientation_status(self.canvas.current_view_2d())

    def _build_actions(self) -> None:
        self.main_toolbar = QToolBar("Main", self)
        self.main_toolbar.setObjectName("mainToolBar")
        self.addToolBar(self.main_toolbar)
        open_action = QAction("Open result", self)
        open_action.triggered.connect(self.open_file)
        self.main_toolbar.addAction(open_action)
        self.result_summary_action = QAction(
            "Result Summary...",
            self,
        )
        self.result_summary_action.setEnabled(False)
        self.result_summary_action.triggered.connect(self.show_result_summary)
        self.main_toolbar.addAction(self.result_summary_action)
        self.open_grid_action = QAction(
            "Open Model Grid...",
            self,
        )
        self.open_grid_action.triggered.connect(self.open_model_grid)
        self.main_toolbar.addAction(self.open_grid_action)
        self.georeference_grid_action = QAction(
            "Georeference Grid...",
            self,
        )
        self.georeference_grid_action.setEnabled(False)
        self.georeference_grid_action.triggered.connect(self.open_grid_georeference)
        self.main_toolbar.addAction(self.georeference_grid_action)
        self.grid_diagnostics_action = QAction(
            "Grid Diagnostics",
            self,
        )
        self.grid_diagnostics_action.setEnabled(False)
        self.grid_diagnostics_action.triggered.connect(self.show_grid_diagnostics)
        self.main_toolbar.addAction(self.grid_diagnostics_action)
        self.clear_grid_action = QAction(
            "Clear Model Grid",
            self,
        )
        self.clear_grid_action.setEnabled(False)
        self.clear_grid_action.triggered.connect(self.clear_model_grid)
        self.main_toolbar.addAction(self.clear_grid_action)
        self.main_toolbar.addSeparator()
        self.run_action = QAction(
            "Run external model",
            self,
        )
        self.run_action.triggered.connect(self.run_external)
        self.main_toolbar.addAction(self.run_action)

        self.stop_action = QAction(
            "Stop",
            self,
        )
        self.stop_action.setEnabled(False)
        self.stop_action.triggered.connect(self.stop_external)
        self.main_toolbar.addAction(self.stop_action)

        self.view_menu = self.menuBar().addMenu("&View")
        self.view_mode_group = QActionGroup(self)
        self.view_mode_group.setExclusive(True)
        self.view_2d_action = QAction("2D View", self, checkable=True)
        self.view_3d_action = QAction("3D View", self, checkable=True)
        self.view_mode_group.addAction(self.view_2d_action)
        self.view_mode_group.addAction(self.view_3d_action)
        self.view_2d_action.setChecked(True)
        self.view_2d_action.triggered.connect(lambda: self.set_display_mode("2d"))
        self.view_3d_action.triggered.connect(lambda: self.set_display_mode("3d"))
        self.view_menu.addAction(self.view_2d_action)
        self.view_menu.addAction(self.view_3d_action)
        self.camera_orientation_action = QAction("3D Camera Orientation...", self)
        self.camera_orientation_action.setEnabled(False)
        self.camera_orientation_action.triggered.connect(self.edit_3d_camera_orientation)
        self.main_toolbar.addAction(self.view_2d_action)
        self.main_toolbar.addAction(self.view_3d_action)
        self.view_menu.addSeparator()

        self.fit_map_action = QAction(
            "Fit to Model",
            self,
        )
        self.fit_map_action.setShortcut("Ctrl+Home")
        self.fit_map_action.triggered.connect(self.fit_map_to_model)

        self.view_menu.addAction(self.fit_map_action)

        self.set_window_boundaries_action = QAction(
            "Set Window Boundaries...",
            self,
        )
        self.set_window_boundaries_action.triggered.connect(self.set_window_boundaries)

        self.view_menu.addAction(self.set_window_boundaries_action)

        self.select_window_action = QAction(
            "Select Window by Rectangle",
            self,
        )
        self.select_window_action.setCheckable(True)
        self.select_window_action.triggered.connect(self.toggle_window_selection)

        self.view_menu.addAction(self.select_window_action)

        self.rotate_view_action = QAction("Rotate View...", self)
        self.rotate_view_action.triggered.connect(self.rotate_map_view)
        self.view_menu.addAction(self.rotate_view_action)

        self.reset_view_rotation_action = QAction("Reset View Orientation", self)
        self.reset_view_rotation_action.triggered.connect(self.reset_map_view_rotation)
        self.view_menu.addAction(self.reset_view_rotation_action)
        self.view_menu.addSeparator()
        self.section_view_actions = {}
        for plane, label in (
            ("top", "2D Top (+Z)"),
            ("front", "2D Front (+Y)..."),
            ("side", "2D Side (+X)..."),
        ):
            action = QAction(label, self)
            action.triggered.connect(
                lambda _checked=False, direction=plane: self.set_2d_section(direction)
            )
            self.section_view_actions[plane] = action
            self.view_menu.addAction(action)

        self.view_menu.addSeparator()
        self.view_menu.addAction(self.camera_orientation_action)
        self.reset_3d_orientation_action = QAction("Reset 3D View Orientation", self)
        self.reset_3d_orientation_action.setEnabled(False)
        self.reset_3d_orientation_action.triggered.connect(self.reset_3d_view_orientation)
        self.view_menu.addAction(self.reset_3d_orientation_action)

        self.view_menu.addSeparator()
        self.standard_view_actions = {}
        for key, label in (
            ("top", "3D Top (+Z)"),
            ("front", "3D Front (+Y)"),
            ("side", "3D Side (+X)"),
        ):
            action = QAction(label, self)
            action.setEnabled(False)
            action.triggered.connect(
                lambda _checked=False, direction=key: self.set_standard_3d_view(direction)
            )
            self.standard_view_actions[key] = action
            self.view_menu.addAction(action)

        self.cancel_window_selection_action = QAction(
            "Cancel Window Selection",
            self,
        )
        self.cancel_window_selection_action.setShortcut(Qt.Key_Escape)
        self.cancel_window_selection_action.setShortcutContext(Qt.ApplicationShortcut)
        self.cancel_window_selection_action.setEnabled(False)
        self.cancel_window_selection_action.triggered.connect(self.cancel_window_selection)
        self.addAction(self.cancel_window_selection_action)

        self.view_menu.addSeparator()

        self.properties_view_action = self.properties_dock.toggleViewAction()
        self.properties_view_action.setText("Properties")
        self.view_menu.addAction(self.properties_view_action)

        self.view_menu.addSeparator()
        reset_layout_action = QAction(
            "Reset Window Layout",
            self,
        )
        reset_layout_action.triggered.connect(self.reset_window_layout)
        self.view_menu.addAction(reset_layout_action)

        self.reset_display_action = QAction(
            "Reset Display Settings",
            self,
        )
        self.reset_display_action.triggered.connect(self.reset_display_settings)
        self.view_menu.addAction(self.reset_display_action)

    def _restore_window_state(self):
        geometry = self.settings.value("windowGeometry")
        state = self.settings.value("windowState")

        if geometry is not None:
            self.restoreGeometry(geometry)

        if state is not None:
            self.restoreState(
                state,
                WINDOW_STATE_VERSION,
            )

    def _restore_display_state(self) -> None:
        """Restore the previous color library and display controls."""
        self._updating_color_controls = True

        try:
            self._restore_color_scale_library()

            logarithmic = self._setting_as_bool(
                self.settings.value(SETTINGS_LOGARITHMIC),
                default=DEFAULT_LOGARITHMIC,
            )
            auto_range = self._setting_as_bool(
                self.settings.value(SETTINGS_AUTO_RANGE),
                default=DEFAULT_AUTO_RANGE,
            )
            reverse = self._setting_as_bool(
                self.settings.value(SETTINGS_REVERSE_COLORMAP),
                default=DEFAULT_REVERSE_COLORMAP,
            )
            show_contours = self._setting_as_bool(
                self.settings.value(SETTINGS_SHOW_CONTOURS),
                default=DEFAULT_SHOW_CONTOURS,
            )
            mask_no_data = self._setting_as_bool(
                self.settings.value(SETTINGS_MASK_NO_DATA),
                default=DEFAULT_MASK_NO_DATA,
            )

            minimum = self._setting_as_float(
                self.settings.value(SETTINGS_MINIMUM),
                default=DEFAULT_MINIMUM,
            )
            maximum = self._setting_as_float(
                self.settings.value(SETTINGS_MAXIMUM),
                default=DEFAULT_MAXIMUM,
            )
            tick_interval = self._setting_as_float(
                self.settings.value(SETTINGS_TICK_INTERVAL),
                default=DEFAULT_TICK_INTERVAL,
            )
            no_data_value = self._setting_as_float(
                self.settings.value(SETTINGS_NO_DATA_VALUE),
                default=DEFAULT_NO_DATA_VALUE,
            )

            fill_opacity = self._setting_as_int(
                self.settings.value(SETTINGS_FILL_OPACITY),
                default=DEFAULT_FILL_OPACITY,
                minimum=0,
                maximum=100,
            )
            contour_opacity = self._setting_as_int(
                self.settings.value(SETTINGS_CONTOUR_OPACITY),
                default=DEFAULT_CONTOUR_OPACITY,
                minimum=0,
                maximum=100,
            )
            background_key = self.settings.value(
                SETTINGS_BACKGROUND_KEY,
                DEFAULT_BACKGROUND_KEY,
            )

            if not isinstance(
                background_key,
                str,
            ):
                background_key = DEFAULT_BACKGROUND_KEY

            background_opacity = self._setting_as_int(
                self.settings.value(SETTINGS_BACKGROUND_OPACITY),
                default=DEFAULT_BACKGROUND_OPACITY,
                minimum=0,
                maximum=100,
            )

            # Invalid stored manual limits must not prevent startup.
            if maximum <= minimum:
                minimum = DEFAULT_MINIMUM
                maximum = DEFAULT_MAXIMUM
                auto_range = DEFAULT_AUTO_RANGE

            if logarithmic and minimum <= 0.0:
                logarithmic = False

            if tick_interval <= 0.0:
                tick_interval = DEFAULT_TICK_INTERVAL

            self._set_checkbox_value(
                self.reverse_colormap_check,
                reverse,
            )
            self._set_checkbox_value(
                self.log_check,
                logarithmic,
            )
            self._set_checkbox_value(
                self.auto_range_check,
                auto_range,
            )
            self._set_checkbox_value(
                self.contour_check,
                show_contours,
            )
            self._set_checkbox_value(
                self.mask_value_check,
                mask_no_data,
            )

            self._set_spinbox_value(
                self.minimum_spin,
                minimum,
            )
            self._set_spinbox_value(
                self.maximum_spin,
                maximum,
            )
            self._set_spinbox_value(
                self.tick_interval_spin,
                tick_interval,
            )
            self._set_spinbox_value(
                self.mask_value_spin,
                no_data_value,
            )

            self.fill_opacity_spin.setValue(fill_opacity)
            self.contour_opacity_spin.setValue(contour_opacity)

            background_index = self.background_combo.findData(background_key)

            if background_index < 0:
                background_index = self.background_combo.findData(DEFAULT_BACKGROUND_KEY)

            if background_index >= 0:
                signals_were_blocked = self.background_combo.blockSignals(True)
                self.background_combo.setCurrentIndex(background_index)
                self.background_combo.blockSignals(signals_were_blocked)

            self.background_opacity_spin.setValue(background_opacity)

            self._color_scale.minimum = minimum
            self._color_scale.maximum = maximum
            self._color_scale.tick_interval = tick_interval
            self._color_scale.logarithmic = logarithmic
            self._builtin_auto_range = auto_range

            selected_key = self.settings.value(
                SETTINGS_COLORMAP_KEY,
                (f"{BUILTIN_COLORMAP_PREFIX}{DEFAULT_COLORMAP_NAME}"),
            )

            if not isinstance(
                selected_key,
                str,
            ):
                selected_key = f"{BUILTIN_COLORMAP_PREFIX}{DEFAULT_COLORMAP_NAME}"

            self._populate_colormap_combo(selected_key=selected_key)

            value_filter_enabled = self._setting_as_bool(
                self.settings.value(SETTINGS_VALUE_FILTER_ENABLED),
                default=DEFAULT_VALUE_FILTER_ENABLED,
            )

            value_filter_mode = self.settings.value(
                SETTINGS_VALUE_FILTER_MODE,
                DEFAULT_VALUE_FILTER_MODE.value,
            )

            if value_filter_mode not in {mode.value for mode in ValueFilterMode}:
                value_filter_mode = DEFAULT_VALUE_FILTER_MODE.value

            value_filter_minimum = self.settings.value(
                SETTINGS_VALUE_FILTER_MINIMUM,
                DEFAULT_VALUE_FILTER_MINIMUM,
            )
            value_filter_maximum = self.settings.value(
                SETTINGS_VALUE_FILTER_MAXIMUM,
                DEFAULT_VALUE_FILTER_MAXIMUM,
            )

            if not isinstance(
                value_filter_minimum,
                str,
            ):
                value_filter_minimum = DEFAULT_VALUE_FILTER_MINIMUM

            if not isinstance(
                value_filter_maximum,
                str,
            ):
                value_filter_maximum = DEFAULT_VALUE_FILTER_MAXIMUM

            signals_were_blocked = self.value_filter_check.blockSignals(True)
            self.value_filter_check.setChecked(value_filter_enabled)
            self.value_filter_check.blockSignals(signals_were_blocked)

            mode_index = self.value_filter_mode_combo.findData(value_filter_mode)

            if mode_index < 0:
                mode_index = self.value_filter_mode_combo.findData(DEFAULT_VALUE_FILTER_MODE.value)

            if mode_index >= 0:
                signals_were_blocked = self.value_filter_mode_combo.blockSignals(True)
                self.value_filter_mode_combo.setCurrentIndex(mode_index)
                self.value_filter_mode_combo.blockSignals(signals_were_blocked)

            self.value_filter_minimum_edit.setText(value_filter_minimum)
            self.value_filter_maximum_edit.setText(value_filter_maximum)

        finally:
            self._updating_color_controls = False

        self._on_colormap_changed(self.colormap_combo.currentIndex())
        self._update_color_range_controls()
        self._on_background_changed(self.background_combo.currentIndex())
        self._update_value_filter_controls()

    def _restore_color_scale_library(
        self,
    ) -> None:
        """Load the last color-scale library if it still exists."""
        saved_path = self.settings.value(
            SETTINGS_LIBRARY_PATH,
            "",
        )

        if not isinstance(saved_path, str):
            return

        saved_path = saved_path.strip()

        if not saved_path:
            return

        path = Path(saved_path).expanduser()

        if not path.is_file():
            self.statusBar().showMessage(
                ("The previous color-scale library could not be found."),
                5000,
            )
            return

        try:
            self.color_scale_library = ColorScaleLibrary.load(path)
        except ColorScaleLibraryError as exc:
            self.statusBar().showMessage(
                (f"Could not restore the previous color-scale library: {exc}"),
                8000,
            )

    def _save_display_state(self) -> None:
        """Save the current library path and display controls."""
        library_path = (
            str(self.color_scale_library.path) if self.color_scale_library.path is not None else ""
        )

        self.settings.setValue(
            SETTINGS_LIBRARY_PATH,
            library_path,
        )

        colormap_key = self.colormap_combo.currentData()

        if not isinstance(colormap_key, str):
            colormap_key = f"{BUILTIN_COLORMAP_PREFIX}{DEFAULT_COLORMAP_NAME}"

        self.settings.setValue(
            SETTINGS_COLORMAP_KEY,
            colormap_key,
        )
        self.settings.setValue(
            SETTINGS_REVERSE_COLORMAP,
            self.reverse_colormap_check.isChecked(),
        )
        self.settings.setValue(
            SETTINGS_LOGARITHMIC,
            self.log_check.isChecked(),
        )
        self.settings.setValue(
            SETTINGS_AUTO_RANGE,
            self.auto_range_check.isChecked(),
        )
        self.settings.setValue(
            SETTINGS_MINIMUM,
            self.minimum_spin.value(),
        )
        self.settings.setValue(
            SETTINGS_MAXIMUM,
            self.maximum_spin.value(),
        )
        self.settings.setValue(
            SETTINGS_TICK_INTERVAL,
            self.tick_interval_spin.value(),
        )
        self.settings.setValue(
            SETTINGS_FILL_OPACITY,
            self.fill_opacity_spin.value(),
        )
        self.settings.setValue(
            SETTINGS_SHOW_CONTOURS,
            self.contour_check.isChecked(),
        )
        self.settings.setValue(
            SETTINGS_CONTOUR_OPACITY,
            self.contour_opacity_spin.value(),
        )
        self.settings.setValue(
            SETTINGS_MASK_NO_DATA,
            self.mask_value_check.isChecked(),
        )
        self.settings.setValue(
            SETTINGS_NO_DATA_VALUE,
            self.mask_value_spin.value(),
        )
        self.settings.setValue(
            SETTINGS_BACKGROUND_KEY,
            self._selected_background_key(),
        )
        self.settings.setValue(
            SETTINGS_BACKGROUND_OPACITY,
            self.background_opacity_spin.value(),
        )
        self.settings.setValue(
            SETTINGS_VALUE_FILTER_ENABLED,
            self.value_filter_check.isChecked(),
        )
        self.settings.setValue(
            SETTINGS_VALUE_FILTER_MODE,
            self.value_filter_mode_combo.currentData(),
        )
        self.settings.setValue(
            SETTINGS_VALUE_FILTER_MINIMUM,
            self.value_filter_minimum_edit.text().strip(),
        )
        self.settings.setValue(
            SETTINGS_VALUE_FILTER_MAXIMUM,
            self.value_filter_maximum_edit.text().strip(),
        )

        self.settings.sync()

    def edit_3d_camera_orientation(self) -> None:
        if self.tabs.currentWidget() is not self.view3d:
            return
        dialog = CameraOrientationDialog(self.view3d.current_camera_angles(), self)
        if dialog.exec() == QDialog.Accepted:
            self.view3d.set_camera_angles(dialog.angles())

    def _update_3d_camera_status(self, angles: CameraAngles) -> None:
        if self.tabs.currentWidget() is self.view3d:
            self.view_orientation_label.setText(
                f"3D | Azimuth: {angles.azimuth:.1f}° | "
                f"Elevation: {angles.elevation:.1f}° | Roll: {angles.roll:.1f}°"
            )

    def set_2d_section(self, plane: str) -> None:
        """Select top view or a numbered orthogonal vertical section."""
        if plane not in {"top", "front", "side"}:
            raise ValueError("Unknown 2D section plane.")
        if plane != "top":
            if self.model_grid is None:
                QMessageBox.information(self, "Model grid required", "Open a model grid first.")
                return
            if self.result is None:
                QMessageBox.information(self, "Result required", "Open a 3D result first.")
                return
            maximum = self.model_grid.nrow if plane == "front" else self.model_grid.ncol
            selected, accepted = QInputDialog.getInt(
                self,
                "Select section",
                "Row (1-based):" if plane == "front" else "Column (1-based):",
                min(self._section_index + 1, maximum),
                1,
                maximum,
            )
            if not accepted:
                return
            self._section_index = selected - 1
        self._section_plane = plane
        self.canvas.reset_viewport()
        self.canvas._view_2d = replace(self.canvas._view_2d, plane=ViewPlane(plane))
        self.canvas.notify_view_orientation_changed()
        self.tabs.setCurrentWidget(self.canvas)
        self.refresh_view()

    def set_standard_3d_view(self, direction: str) -> None:
        """Apply a 3D orthogonal camera preset."""
        if self.tabs.currentWidget() is self.view3d:
            self.view3d.set_standard_view(direction)

    def reset_3d_view_orientation(self) -> None:
        """Reset 3D camera orientation to the default isometric view."""
        if self.tabs.currentWidget() is self.view3d:
            self.view3d.reset_camera_orientation()

    def set_display_mode(self, mode: str) -> None:
        """Switch between the existing 2D canvas and the 3D model grid."""
        if mode == "2d":
            self.tabs.setCurrentWidget(self.canvas)
        elif mode == "3d":
            self.tabs.setCurrentWidget(self.view3d)
        else:
            raise ValueError("Unknown display mode.")

    def _on_view_tab_changed(self, index: int) -> None:
        """Initialize 3D only when its tab is first selected."""
        if index == self._map_3d_tab_index:
            try:
                self.view3d.show_grid(self.model_grid)
            except (RuntimeError, ImportError) as exc:
                self.statusBar().showMessage(str(exc), 8000)
                self.tabs.setCurrentWidget(self.canvas)
                return
            self.view_3d_action.setChecked(True)
            self.set_window_boundaries_action.setEnabled(False)
            self.select_window_action.setEnabled(False)
            self.rotate_view_action.setEnabled(False)
            self.reset_view_rotation_action.setEnabled(False)
            for action in self.section_view_actions.values():
                action.setEnabled(False)
            self.camera_orientation_action.setEnabled(self.view3d._plotter is not None)
            self.reset_3d_orientation_action.setEnabled(self.view3d._plotter is not None)
            for action in self.standard_view_actions.values():
                action.setEnabled(self.view3d._plotter is not None)
            if self.view3d._plotter is not None:
                self._update_3d_camera_status(self.view3d.current_camera_angles())
        elif self.tabs.widget(index) is self.canvas:
            self.view_2d_action.setChecked(True)
            self.set_window_boundaries_action.setEnabled(True)
            self.select_window_action.setEnabled(True)
            self.rotate_view_action.setEnabled(True)
            self.reset_view_rotation_action.setEnabled(True)
            for action in self.section_view_actions.values():
                action.setEnabled(True)
            self.camera_orientation_action.setEnabled(False)
            self.reset_3d_orientation_action.setEnabled(False)
            for action in self.standard_view_actions.values():
                action.setEnabled(False)
            self._update_view_orientation_status(self.canvas.current_view_2d())

    def fit_map_to_model(
        self,
    ) -> None:
        """Fit the map to the full model or result extent."""
        if self.tabs.currentWidget() is self.view3d:
            self.view3d.fit_to_model()
            return

        if self._section_plane != "top" and hasattr(self.canvas, "_section_extent"):
            self.canvas.fit_to_extent(self.canvas._section_extent)
            return
        if self.model_grid is not None:
            if self._selected_tile_provider() is not None:
                if self.model_grid.crs is None:
                    self.statusBar().showMessage(
                        "A model CRS is required for background map display.",
                        5000,
                    )
                    return

                try:
                    extent = transform_grid_extent(
                        self.model_grid,
                        target_crs=WEB_MERCATOR_CRS,
                    )
                except CoordinateTransformError as exc:
                    self.statusBar().showMessage(
                        str(exc),
                        5000,
                    )
                    return
            else:
                extent = self.model_grid.extent

        elif self.current_array is not None:
            rows, columns = self.current_array.shape

            extent = (
                -0.5,
                float(columns) - 0.5,
                float(rows) - 0.5,
                -0.5,
            )

        else:
            return

        self.canvas.fit_to_extent(extent)

        self.statusBar().showMessage(
            "Map fitted to full extent.",
            3000,
        )

    def set_window_boundaries(
        self,
    ) -> None:
        """Open the map-window boundary editor."""
        if self.model_grid is None and self.current_array is None:
            return

        viewport = self.canvas.current_viewport()

        if self.model_grid is None:
            crs_name = "Row / Column"
        elif self._selected_tile_provider() is not None:
            crs_name = WEB_MERCATOR_CRS
        elif self.model_grid.crs is not None:
            crs_name = crs_display_name(self.model_grid.crs)
        else:
            crs_name = "Model coordinates"

        dialog = WindowBoundariesDialog(
            parent=self,
            viewport=viewport,
            crs_name=crs_name,
        )

        if dialog.exec() != QDialog.Accepted:
            return

        selected = dialog.selected_viewport

        if selected is None:
            return

        self.canvas.fit_to_boundaries(selected)

        self.statusBar().showMessage(
            "Map window boundaries updated.",
            3000,
        )

    def rotate_map_view(self) -> None:
        """Set the 2D clockwise view rotation using a numeric input."""
        current = self.canvas.current_view_2d().rotation_degrees
        angle, accepted = QInputDialog.getDouble(
            self,
            "Rotate View",
            "Clockwise rotation (degrees):",
            current,
            -360.0,
            360.0,
            2,
        )
        if accepted:
            self.canvas.set_view_rotation(angle)

    def reset_map_view_rotation(self) -> None:
        """Restore the north-up 2D orientation."""
        self.canvas.set_view_rotation(0.0)

    def toggle_window_selection(
        self,
        checked: bool,
    ) -> None:
        """Enable or disable rectangle-based window selection."""
        if checked:
            self.canvas.start_window_selection()
            self.cancel_window_selection_action.setEnabled(True)
            self.statusBar().showMessage("Drag a rectangle on the map. Press Esc to cancel.")
        else:
            self.canvas.cancel_window_selection()
            self.cancel_window_selection_action.setEnabled(False)
            self.statusBar().clearMessage()

    def cancel_window_selection(
        self,
    ) -> None:
        """Cancel rectangle selection and restore normal interaction."""
        if not self.canvas._window_selection_active:
            return

        self.canvas.cancel_window_selection()

    def _on_window_selection_finished(
        self,
        viewport: MapViewState,
    ) -> None:
        """Restore normal interaction after rectangle selection."""
        self.select_window_action.setChecked(False)
        self.cancel_window_selection_action.setEnabled(False)

        self.statusBar().showMessage(
            (
                "Window boundaries selected: "
                f"X={viewport.xmin:.3f}..{viewport.xmax:.3f}, "
                f"Y={viewport.ymin:.3f}..{viewport.ymax:.3f}"
            ),
            5000,
        )

    def _on_window_selection_cancelled(
        self,
    ) -> None:
        """Restore actions after rectangle selection is cancelled."""
        self.select_window_action.setChecked(False)
        self.cancel_window_selection_action.setEnabled(False)
        self.statusBar().clearMessage()

    def reset_window_layout(self) -> None:
        """Restore the default dock and toolbar layout."""
        self.addDockWidget(
            Qt.RightDockWidgetArea,
            self.properties_dock,
        )
        self.properties_dock.setFloating(False)
        self.properties_dock.show()

        self.addToolBar(
            Qt.TopToolBarArea,
            self.main_toolbar,
        )
        self.main_toolbar.show()

        self.statusBar().showMessage(
            "Window layout reset.",
            3000,
        )

    def reset_display_settings(
        self,
    ) -> None:
        """Reset display controls while preserving files and layout."""
        answer = QMessageBox.question(
            self,
            "Reset display settings",
            (
                "Reset all display settings to their "
                "default values?\n\n"
                "The current result file, color-scale "
                "library, and window layout will be preserved."
            ),
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )

        if answer != QMessageBox.Yes:
            return

        self._apply_default_display_settings()
        self._save_display_state()

        self.statusBar().showMessage(
            "Display settings reset.",
            5000,
        )

        self.refresh_view()

    def _apply_default_display_settings(
        self,
    ) -> None:
        """Apply the default display controls without changing layout."""
        self._updating_color_controls = True

        try:
            # Keep the loaded library, but return the active selection
            # to the default built-in colormap.
            default_key = f"{BUILTIN_COLORMAP_PREFIX}{DEFAULT_COLORMAP_NAME}"
            default_index = self.colormap_combo.findData(default_key)

            if default_index >= 0:
                signals_were_blocked = self.colormap_combo.blockSignals(True)
                self.colormap_combo.setCurrentIndex(default_index)
                self.colormap_combo.blockSignals(signals_were_blocked)

            self._active_custom_scale_id = None

            self.log_check.setEnabled(True)
            self.auto_range_check.setEnabled(True)

            self._set_checkbox_value(
                self.reverse_colormap_check,
                False,
            )
            self._set_checkbox_value(
                self.log_check,
                DEFAULT_LOGARITHMIC,
            )
            self._set_checkbox_value(
                self.auto_range_check,
                DEFAULT_AUTO_RANGE,
            )
            self._set_checkbox_value(
                self.contour_check,
                DEFAULT_SHOW_CONTOURS,
            )
            self._set_checkbox_value(
                self.mask_value_check,
                DEFAULT_MASK_NO_DATA,
            )

            self._set_spinbox_value(
                self.minimum_spin,
                DEFAULT_MINIMUM,
            )
            self._set_spinbox_value(
                self.maximum_spin,
                DEFAULT_MAXIMUM,
            )
            self._set_spinbox_value(
                self.tick_interval_spin,
                DEFAULT_TICK_INTERVAL,
            )
            self._set_spinbox_value(
                self.mask_value_spin,
                DEFAULT_NO_DATA_VALUE,
            )

            signals_were_blocked = self.fill_opacity_spin.blockSignals(True)
            self.fill_opacity_spin.setValue(DEFAULT_FILL_OPACITY)
            self.fill_opacity_spin.blockSignals(signals_were_blocked)

            signals_were_blocked = self.contour_opacity_spin.blockSignals(True)
            self.contour_opacity_spin.setValue(DEFAULT_CONTOUR_OPACITY)
            self.contour_opacity_spin.blockSignals(signals_were_blocked)

            self._color_scale.minimum = DEFAULT_MINIMUM
            self._color_scale.maximum = DEFAULT_MAXIMUM
            self._color_scale.tick_interval = DEFAULT_TICK_INTERVAL
            self._color_scale.logarithmic = DEFAULT_LOGARITHMIC
            self._builtin_auto_range = DEFAULT_AUTO_RANGE

            background_index = self.background_combo.findData(DEFAULT_BACKGROUND_KEY)

            if background_index >= 0:
                signals_were_blocked = self.background_combo.blockSignals(True)
                self.background_combo.setCurrentIndex(background_index)
                self.background_combo.blockSignals(signals_were_blocked)
            signals_were_blocked = self.background_opacity_spin.blockSignals(True)
            self.background_opacity_spin.setValue(DEFAULT_BACKGROUND_OPACITY)
            self.background_opacity_spin.blockSignals(signals_were_blocked)
            self.background_mosaic = None

            signals_were_blocked = self.value_filter_check.blockSignals(True)
            self.value_filter_check.setChecked(DEFAULT_VALUE_FILTER_ENABLED)
            self.value_filter_check.blockSignals(signals_were_blocked)

            default_mode_index = self.value_filter_mode_combo.findData(
                DEFAULT_VALUE_FILTER_MODE.value
            )

            if default_mode_index >= 0:
                signals_were_blocked = self.value_filter_mode_combo.blockSignals(True)
                self.value_filter_mode_combo.setCurrentIndex(default_mode_index)
                self.value_filter_mode_combo.blockSignals(signals_were_blocked)

            self.value_filter_minimum_edit.setText(DEFAULT_VALUE_FILTER_MINIMUM)
            self.value_filter_maximum_edit.setText(DEFAULT_VALUE_FILTER_MAXIMUM)

        finally:
            self._updating_color_controls = False

        self._update_color_range_controls()
        self._on_background_changed(self.background_combo.currentIndex())
        self._update_value_filter_controls()

    def closeEvent(self, event) -> None:
        self.view3d.close_view()
        self._cancel_pending_background_update()

        self._save_display_state()

        self.settings.setValue(
            "windowGeometry",
            self.saveGeometry(),
        )
        self.settings.setValue(
            "windowState",
            self.saveState(WINDOW_STATE_VERSION),
        )
        self.settings.sync()

        super().closeEvent(event)

    def open_color_scale_manager(
        self,
    ) -> None:
        selected_key = self.colormap_combo.currentData()

        dialog = ColorScaleManagerDialog(
            parent=self,
            library=self.color_scale_library,
        )
        dialog.exec()

        self.color_scale_library = dialog.library

        if self.color_scale_library.path is not None:
            self.settings.setValue(
                SETTINGS_LIBRARY_PATH,
                str(self.color_scale_library.path),
            )
            self.settings.sync()

        self._populate_colormap_combo(
            selected_key=(
                selected_key
                if isinstance(
                    selected_key,
                    str,
                )
                else None
            )
        )
        self._on_colormap_changed(self.colormap_combo.currentIndex())
        self._on_color_scale_library_changed()

    def _on_color_scale_library_changed(
        self,
    ) -> None:
        if self.color_scale_library.path is None:
            self.statusBar().showMessage(
                "Unsaved color-scale library.",
                5000,
            )
            return

        self.statusBar().showMessage(
            (f"Color-scale library: {self.color_scale_library.path}"),
            5000,
        )

    def _selected_background_key(
        self,
    ) -> str:
        """Return the selected background-provider key."""
        value = self.background_combo.currentData()

        if isinstance(value, str):
            return value

        return BACKGROUND_NONE_KEY

    def _selected_tile_provider(
        self,
    ) -> TileProvider | None:
        """Return the selected tile provider."""
        return self.tile_providers.get(self._selected_background_key())

    def _on_background_changed(
        self,
        _index: int,
    ) -> None:
        """Change background providers without resetting the viewport."""
        self._cancel_pending_background_update()

        provider = self._selected_tile_provider()
        enabled = provider is not None

        self.background_opacity_spin.setEnabled(enabled)
        self.refresh_background_button.setEnabled(enabled and self.model_grid is not None)

        if not enabled:
            self.background_mosaic = None
            self.refresh_view()
            return

        if self.model_grid is None:
            return

        if self.model_grid.crs is None:
            return

        if self.background_mosaic is None:
            # Establish EPSG:3857 display coordinates before loading tiles.
            self.refresh_view()

        self._schedule_background_update(self.canvas.current_viewport())

    def _on_background_opacity_changed(
        self,
        _value: int,
    ) -> None:
        """Redraw the existing background with new opacity."""
        self.refresh_view()

    def _active_background(
        self,
    ) -> TileMosaic | None:
        """Return the current mosaic while another provider loads."""
        if self._selected_background_key() == BACKGROUND_NONE_KEY:
            return None

        return self.background_mosaic

    def refresh_background_map(
        self,
    ) -> None:
        """Request an asynchronous refresh of background tiles."""
        if self._selected_tile_provider() is None:
            self.statusBar().showMessage(
                "Select a background map first.",
                5000,
            )
            return

        if self.model_grid is None:
            QMessageBox.warning(
                self,
                "No model grid",
                "Open a model grid before loading a background map.",
            )
            return

        if self.model_grid.crs is None:
            QMessageBox.warning(
                self,
                "Grid CRS required",
                "Set the model grid CRS before loading a background map.",
            )
            return

        self._cancel_pending_background_update()

        if self.background_mosaic is None:
            self.refresh_view()

        self._schedule_background_update(self.canvas.current_viewport())

        self._background_update_timer.stop()
        self._update_background_for_viewport()

    def _build_background_mosaic(
        self,
    ) -> TileMosaic:
        """Build the selected provider mosaic for the model extent."""
        if self.model_grid is None:
            raise ValueError("A model grid is required.")

        provider = self._selected_tile_provider()
        if provider is None:
            raise ValueError("No valid background-map provider is selected.")

        extent = transform_grid_extent(
            self.model_grid,
            target_crs=WEB_MERCATOR_CRS,
        )

        viewport_width = max(
            self.canvas.width(),
            256,
        )
        viewport_height = max(
            self.canvas.height(),
            256,
        )

        zoom = choose_zoom_for_extent(
            extent,
            viewport_width=viewport_width,
            viewport_height=viewport_height,
            minimum_zoom=provider.minimum_zoom,
            maximum_zoom=provider.maximum_zoom,
            tile_size=provider.tile_size,
        )

        try:
            tile_range = tile_range_for_extent(
                extent,
                zoom=zoom,
                maximum_tile_count=64,
            )
        except TooManyTilesError:
            # The calculated zoom should normally fit the viewport.
            # If a highly distorted CRS still exceeds the limit,
            # reduce detail until the tile count is acceptable.
            while zoom > provider.minimum_zoom:
                zoom -= 1

                try:
                    tile_range = tile_range_for_extent(
                        extent,
                        zoom=zoom,
                        maximum_tile_count=64,
                    )
                except TooManyTilesError:
                    continue

                break
            else:
                raise

        return fetch_tile_mosaic(
            tile_range,
            provider=provider,
            cache=self.tile_cache,
            allow_partial=True,
        )

    def _schedule_background_update(
        self,
        _viewport,
    ) -> None:
        """Schedule a background update after viewport changes."""
        if self._section_plane != "top":
            return
        if self._selected_tile_provider() is None:
            return

        if self.model_grid is None:
            return

        if self.model_grid.crs is None:
            return

        self._background_request_id += 1
        self._background_update_timer.start()

    def _tile_range_for_current_viewport(
        self,
    ):
        """Calculate tiles required by the current EPSG:3857 viewport."""
        provider = self._selected_tile_provider()

        if provider is None:
            raise ValueError("No tile provider is selected.")

        extent = self.canvas.current_unrotated_extent()

        zoom = choose_zoom_for_extent(
            extent,
            viewport_width=max(
                int(self.canvas.axes.bbox.width),
                256,
            ),
            viewport_height=max(
                int(self.canvas.axes.bbox.height),
                256,
            ),
            minimum_zoom=provider.minimum_zoom,
            maximum_zoom=provider.maximum_zoom,
            tile_size=provider.tile_size,
        )

        while True:
            try:
                return tile_range_for_extent(
                    extent,
                    zoom=zoom,
                    maximum_tile_count=64,
                )
            except TooManyTilesError:
                if zoom <= provider.minimum_zoom:
                    raise

                zoom -= 1

    def _update_background_for_viewport(
        self,
    ) -> None:
        """Start asynchronous tile loading for the visible map."""
        force_refresh = self._background_force_refresh
        self._background_force_refresh = False

        provider = self._selected_tile_provider()

        if provider is None:
            return

        if self.model_grid is None:
            return

        if self.model_grid.crs is None:
            return

        try:
            tile_range = self._tile_range_for_current_viewport()
        except (
            TileCalculationError,
            ValueError,
        ) as exc:
            self.statusBar().showMessage(
                str(exc),
                5000,
            )
            return

        current = self.background_mosaic

        if (
            not force_refresh
            and current is not None
            and current.provider.id == provider.id
            and current.tile_range == tile_range
            and current.is_complete
        ):
            return

        request_id = self._background_request_id

        worker = BackgroundTileWorker(
            request_id=request_id,
            tile_range=tile_range,
            provider=provider,
            cache=self.tile_cache,
        )

        worker.signals.finished.connect(self._on_background_tiles_ready)
        worker.signals.failed.connect(self._on_background_tiles_failed)

        # Keep a reference until the worker finishes.
        self._background_workers[request_id] = worker

        self._background_thread_pool.start(worker)

    def _on_background_tiles_ready(
        self,
        request_id: int,
        mosaic: TileMosaic,
    ) -> None:
        """Apply the latest completed tile mosaic."""
        self._background_workers.pop(
            request_id,
            None,
        )

        if request_id != self._background_request_id:
            return

        provider = self._selected_tile_provider()

        if provider is None or mosaic.provider.id != provider.id:
            return

        if self.model_grid is None:
            return

        try:
            self.canvas.replace_background_mosaic(mosaic)
        except RuntimeError as exc:
            self.statusBar().showMessage(
                str(exc),
                5000,
            )
            return

        self.background_mosaic = mosaic

        if mosaic.failures:
            message = f"Background map loaded with {len(mosaic.failures)} unavailable tile(s)."
        else:
            message = "Background map updated."

        self.statusBar().showMessage(
            message,
            3000,
        )

    def _on_background_tiles_failed(
        self,
        request_id: int,
        message: str,
    ) -> None:
        """Report failures without removing the existing background."""
        self._background_workers.pop(
            request_id,
            None,
        )

        if request_id != self._background_request_id:
            return

        self.statusBar().showMessage(
            f"Background update failed: {message}",
            5000,
        )

    def _cancel_pending_background_update(
        self,
    ) -> None:
        """Invalidate pending background requests."""
        self._background_update_timer.stop()
        self._background_request_id += 1

    def open_model_grid(self) -> None:
        """Select and load a structured MODFLOW model grid."""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open MODFLOW model grid",
            "",
            (
                "MODFLOW model definition files "
                "(*.nam *.NAM *.mfn *.MFN);;"
                "MODFLOW-2005 name files "
                "(*.nam *.NAM);;"
                "MODFLOW-NWT name files "
                "(*.mfn *.MFN);;"
                "All files (*)"
            ),
        )

        if not path:
            return

        file_path = Path(path)

        try:
            grid = load_model_grid(file_path)
            model_name = None
        except ModelSelectionError as exc:
            if file_path.name.casefold() != "mfsim.nam":
                self._show_grid_load_error(str(exc))
                return

            model_name = self._request_mf6_model_name(
                str(exc),
            )

            if model_name is None:
                return

            try:
                grid = load_model_grid(
                    file_path,
                    model_name=model_name,
                )
            except (
                GridLoadError,
                ValueError,
            ) as retry_exc:
                self._show_grid_load_error(str(retry_exc))
                return
        except (
            GridLoadError,
            ValueError,
        ) as exc:
            self._show_grid_load_error(str(exc))
            return

        if not self._grid_matches_current_result(grid):
            return

        self._cancel_pending_background_update()

        self.model_grid = grid
        self.original_model_grid = grid
        self.model_grid_path = file_path.resolve()
        self.model_grid_model_name = model_name

        self.georeference_grid_action.setEnabled(True)
        self.grid_diagnostics_action.setEnabled(True)
        self.clear_grid_action.setEnabled(True)
        self.refresh_background_button.setEnabled(
            self._selected_background_key() != BACKGROUND_NONE_KEY
        )
        self._update_grid_labels()
        self.refresh_view()

        self.statusBar().showMessage(
            (f"Loaded model grid: {self.model_grid_path.name}"),
            5000,
        )

    def open_grid_georeference(
        self,
    ) -> None:
        """Open the georeference editor for the active grid."""
        if self.model_grid is None or self.original_model_grid is None:
            QMessageBox.information(
                self,
                "No model grid",
                ("Open a model grid before editing its georeference."),
            )
            return

        dialog = GridGeoreferenceDialog(
            parent=self,
            grid=self.model_grid,
            original_grid=(self.original_model_grid),
        )
        dialog.grid_applied.connect(self._apply_georeferenced_grid)
        dialog.exec()

    def _apply_georeferenced_grid(
        self,
        grid: GridDefinition,
    ) -> None:
        """Apply an edited grid and refresh Properties and the map."""
        self._cancel_pending_background_update()

        if not self._grid_matches_current_result(grid):
            return

        self.model_grid = grid
        self.background_mosaic = None
        self._update_grid_labels()
        self.refresh_view()

        self.statusBar().showMessage(
            ("Model grid georeference updated. Refresh the background map."),
            5000,
        )

    def _request_mf6_model_name(
        self,
        message: str,
    ) -> str | None:
        """Request a model name for a multi-model MF6 simulation."""
        entered_name, accepted = QInputDialog.getText(
            self,
            "Select MODFLOW 6 model",
            (f"{message}\n\nEnter the model name:"),
        )

        if not accepted:
            return None

        model_name = entered_name.strip()

        if not model_name:
            QMessageBox.warning(
                self,
                "Model name required",
                ("A MODFLOW 6 model name is required."),
            )
            return None

        return model_name

    def _show_grid_load_error(
        self,
        message: str,
    ) -> None:
        """Display a model-grid loading error."""
        QMessageBox.critical(
            self,
            "Could not load model grid",
            message,
        )
        self.statusBar().showMessage(
            "Could not load model grid.",
            5000,
        )

    def _grid_matches_current_result(
        self,
        grid: GridDefinition,
    ) -> bool:
        """Check whether a grid matches the current result array."""
        if self.result is None:
            return True

        if isinstance(
            self.result,
            (PathlineResult, EndpointResult),
        ):
            return True

        if self.time_combo.count() == 0:
            return True

        try:
            time = float(self.time_combo.currentData())
            array = np.asarray(self.result.get_array(time))
        except (
            TypeError,
            ValueError,
        ) as exc:
            self._show_grid_load_error(f"Could not inspect the current result array: {exc}")
            return False

        if array.ndim == 3:
            result_shape = array.shape[-2:]
        elif array.ndim == 2:
            result_shape = array.shape
        else:
            self._show_grid_load_error(
                f"The current result has an unsupported shape: {array.shape}"
            )
            return False

        expected_shape = (
            grid.nrow,
            grid.ncol,
        )

        if result_shape != expected_shape:
            QMessageBox.warning(
                self,
                "Grid shape mismatch",
                (
                    "The selected model grid does not match "
                    "the current result array.\n\n"
                    "Grid rows and columns: "
                    f"{expected_shape}\n"
                    "Result rows and columns: "
                    f"{result_shape}"
                ),
            )
            self.statusBar().showMessage(
                ("Model grid does not match current result."),
                5000,
            )
            return False

        return True

    def _update_grid_labels(self) -> None:
        """Update Properties labels for the current model grid."""
        if self.model_grid is None:
            self.grid_file_label.setText("None")
            self.grid_shape_label.setText("—")
            self.grid_crs_label.setText("—")
            self.grid_origin_label.setText("—")
            self.grid_rotation_label.setText("—")
            return

        grid = self.model_grid

        if self.model_grid_path is None:
            file_text = "Unknown"
        else:
            file_text = str(self.model_grid_path)

        if self.model_grid_model_name:
            file_text = f"{file_text}\nModel: {self.model_grid_model_name}"

        self.grid_file_label.setText(file_text)
        self.grid_shape_label.setText(
            f"{grid.nlay} layer(s), {grid.nrow} row(s), {grid.ncol} column(s)"
        )
        self.grid_crs_label.setText(crs_display_name(grid.crs))
        self.grid_origin_label.setText(f"X={grid.xorigin:g}, Y={grid.yorigin:g}")
        self.grid_rotation_label.setText(f"{grid.angrot:g}°")

    def show_grid_diagnostics(self) -> None:
        """Write model-grid and current-array diagnostics to the Run log."""
        if self.model_grid is None:
            self.statusBar().showMessage(
                "No model grid is loaded.",
                5000,
            )
            return

        report = build_grid_diagnostic_report(
            self.model_grid,
            source_path=self.model_grid_path,
        )

        lines = [report.text]

        if self.current_array is not None:
            values = np.asarray(
                self.current_array,
                dtype=float,
            )
            valid_mask = np.isfinite(values)

            if valid_mask.any():
                masked_values = np.where(
                    valid_mask,
                    values,
                    -np.inf,
                )
                row, column = np.unravel_index(
                    np.argmax(masked_values),
                    values.shape,
                )
                maximum = float(values[row, column])
                world_x, world_y = self.model_grid.cell_center(
                    int(row),
                    int(column),
                )

                lines.extend(
                    [
                        "",
                        "Current array diagnostics",
                        "-------------------------",
                        (f"Array shape: {values.shape}"),
                        (f"Maximum value: {maximum:.15g}"),
                        (f"Maximum cell: row={row}, column={column}"),
                        (f"Maximum cell center: X={world_x:.15g}, Y={world_y:.15g}"),
                    ]
                )

                if self.model_grid.crs is not None:
                    longitude, latitude = transform_coordinates(
                        world_x,
                        world_y,
                        source_crs=(self.model_grid.crs),
                        target_crs="EPSG:4326",
                    )

                    lines.append(
                        "Maximum cell geographic: "
                        f"longitude={float(longitude):.9f}, "
                        f"latitude={float(latitude):.9f}"
                    )

        self.log.setPlainText("\n".join(lines))
        self.tabs.setCurrentWidget(self.log)

        self.statusBar().showMessage(
            "Model grid diagnostics written to Run log.",
            5000,
        )

    def clear_model_grid(self) -> None:
        """Remove the active model grid and use row/column axes."""
        self._cancel_pending_background_update()
        self.model_grid = None
        self.original_model_grid = None
        self.model_grid_path = None
        self.model_grid_model_name = None
        self.background_mosaic = None

        self.georeference_grid_action.setEnabled(False)
        self.grid_diagnostics_action.setEnabled(False)
        self.clear_grid_action.setEnabled(False)
        self.refresh_background_button.setEnabled(False)
        self._update_grid_labels()
        self.refresh_view()

        self.statusBar().showMessage(
            "Model grid cleared.",
            3000,
        )

    def open_file(self):
        start = self.settings.value("lastDirectory", str(Path.home()))
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open groundwater result",
            start,
            "Groundwater results (*.UCN *.ucn *.hds *.hed *.bhd *.fhd *.hff *.pth *.ept);;All files (*)",
        )
        if not path:
            return
        self.settings.setValue("lastDirectory", str(Path(path).parent))
        try:
            if self.result and hasattr(self.result, "close"):
                self.result.close()
            self.result = open_result(path)
            self.file_label.setText(Path(path).name)
            self.result_summary_cache = None
            if isinstance(
                self.result,
                (PathlineResult, EndpointResult),
            ):
                self.result_summary_action.setEnabled(False)
                self._show_particle_summary()
                return
            self.result_summary_action.setEnabled(True)
            self.time_combo.clear()
            for value in self.result.metadata.times:
                self.time_combo.addItem(f"{value:g}", value)
            shape = self.result.metadata.shape or (1, 1, 1)
            nlay = shape[0] if len(shape) == 3 else 1
            self.layer_spin.setRange(1, max(1, nlay))
            self.statusBar().showMessage(
                f"{self.result.metadata.kind}; shape={shape}; precision={self.result.metadata.precision}"
            )
            self.refresh_view()
        # The GUI boundary must convert unexpected reader failures into
        # a user-visible error instead of terminating the application.
        except Exception as exc:  # noqa: BLE001
            self.result_summary_action.setEnabled(False)
            self.result_summary_cache = None
            QMessageBox.critical(self, "Cannot open result", str(exc))

    def _update_view_orientation_status(self, state: View2DState) -> None:
        """Update the permanent orientation label independently of messages."""
        self.view_orientation_label.setText(format_view_orientation(state))

    def _show_cell_status(
        self,
        inspection: CellInspection | None,
    ) -> None:
        """Show hovered or selected model-cell information."""
        if inspection is None:
            self.statusBar().clearMessage()
            return

        value_text = "No data" if not np.isfinite(inspection.value) else f"{inspection.value:.8g}"

        prefix = "Selected" if inspection.selected else "Cell"

        parts = [
            (f"{prefix}: Layer={self.layer_spin.value()}"),
            f"Row={inspection.row + 1}",
            f"Column={inspection.column + 1}",
            f"Value={value_text}",
            f"X={inspection.world_x:.6f}",
            f"Y={inspection.world_y:.6f}",
        ]

        geographic_text = self._cell_geographic_text(
            inspection.world_x,
            inspection.world_y,
        )

        if geographic_text is not None:
            parts.append(geographic_text)

        self.statusBar().showMessage(", ".join(parts))

    def _cell_geographic_text(
        self,
        world_x: float,
        world_y: float,
    ) -> str | None:
        """Return longitude and latitude text for one model coordinate."""
        if self.model_grid is None or self.model_grid.crs is None:
            return None

        try:
            longitude, latitude = transform_coordinates(
                world_x,
                world_y,
                source_crs=(self.model_grid.crs),
                target_crs="EPSG:4326",
            )
        except CoordinateTransformError:
            return "Lon/Lat unavailable"

        return f"Lon={float(longitude):.8f}, Lat={float(latitude):.8f}"

    def show_result_summary(
        self,
    ) -> None:
        """Calculate and display summary statistics for the result."""
        if self.result is None:
            return

        if isinstance(
            self.result,
            (
                PathlineResult,
                EndpointResult,
            ),
        ):
            return

        if self.current_array is None:
            QMessageBox.information(
                self,
                "Result Summary",
                ("No result layer is currently available for summarization."),
            )
            return

        metadata = self.result.metadata
        times = tuple(float(value) for value in metadata.times)

        mask_value = self.mask_value_spin.value() if self.mask_value_check.isChecked() else None

        QApplication.setOverrideCursor(Qt.WaitCursor)

        try:
            if self.result_summary_cache is None:
                self.result_summary_cache = calculate_result_file_summary(
                    self.result,
                    times=times,
                    mask_value=mask_value,
                )

            current_statistics = calculate_array_statistics(
                self.current_array,
                mask_value=mask_value,
            )
        except (
            OSError,
            TypeError,
            ValueError,
        ) as exc:
            QMessageBox.warning(
                self,
                "Could not summarize result",
                str(exc),
            )
            return
        finally:
            QApplication.restoreOverrideCursor()

        current_time = float(self.time_combo.currentData()) if self.time_combo.count() else None

        dialog = ResultSummaryDialog(
            parent=self,
            file_path=str(metadata.path),
            kind=str(metadata.kind),
            label=str(metadata.label),
            precision=(metadata.precision),
            shape=(metadata.shape),
            file_summary=(self.result_summary_cache),
            current_statistics=(current_statistics),
            current_time=current_time,
            current_layer=(self.layer_spin.value()),
        )
        dialog.exec()

    def _on_no_data_setting_changed(
        self,
        _value,
    ) -> None:
        """Invalidate cached statistics after no-data changes."""
        self.result_summary_cache = None
        self.refresh_view()

    def refresh_view(self) -> None:
        if self.result is None or isinstance(
            self.result,
            (PathlineResult, EndpointResult),
        ):
            return
        if self.time_combo.count() == 0:
            return
        time = float(self.time_combo.currentData())
        array = np.asarray(self.result.get_array(time))
        if self._section_plane != "top":
            if self.model_grid is None or array.ndim != 3:
                self.statusBar().showMessage(
                    "Vertical sections require a model grid and 3D results.", 5000
                )
                return
            values = np.asarray(array, dtype=float).copy()
            values[~np.isfinite(values) | (np.abs(values) > 1.0e29)] = np.nan
            if self.mask_value_check.isChecked():
                values[np.isclose(values, self.mask_value_spin.value(), rtol=0.0, atol=1e-6)] = (
                    np.nan
                )
            try:
                visibility_filter = self._current_value_filter()
            except ValueError as exc:
                self.statusBar().showMessage(str(exc), 5000)
                return
            values = apply_value_visibility_filter(values, visibility_filter)
            section = extract_section(
                self.model_grid, values, self._section_plane, self._section_index
            )
            self.canvas.show_section(
                section,
                title=f"{self.result.metadata.label} | time={time:g} | "
                f"{self._section_plane.title()} {self._section_index + 1}",
                colormap=(
                    self._selected_custom_scale().to_colormap(samples=2048)
                    if self._selected_custom_scale() is not None
                    else str(self.colormap_combo.currentData()).removeprefix(
                        BUILTIN_COLORMAP_PREFIX
                    )
                ),
                fill_opacity=self.fill_opacity_spin.value() / 100.0,
            )
            self.view_orientation_label.setText(
                f"2D {self._section_plane.title()} {self._section_index + 1} | "
                f"Rotation: {self.canvas.current_view_2d().rotation_degrees:.1f}°"
            )
            return
        if array.ndim == 3:
            layer = min(self.layer_spin.value() - 1, array.shape[0] - 1)
            view = array[layer]
        elif array.ndim == 2:
            view = array
        else:
            QMessageBox.warning(
                self, "Unsupported shape", f"Array shape {array.shape} is not supported"
            )
            return
        # Work on a floating-point copy so that masking does not modify
        # the array held by the result reader.
        view = np.asarray(view, dtype=float).copy()

        # Mask conventional very-large sentinel values.
        view[~np.isfinite(view)] = np.nan
        view[np.abs(view) > 1.0e29] = np.nan

        # Pilot fallback for result files opened without BTN/ICBUND.
        if self.mask_value_check.isChecked():
            no_data_value = self.mask_value_spin.value()
            view[np.isclose(view, no_data_value, rtol=0.0, atol=1.0e-6)] = np.nan

        try:
            visibility_filter = self._current_value_filter()
        except ValueError as exc:
            self.statusBar().showMessage(
                str(exc),
                5000,
            )
            return

        view = apply_value_visibility_filter(
            view,
            visibility_filter,
        )

        valid = view[np.isfinite(view)]

        if valid.size == 0:
            self.current_array = view

            self.canvas.show_array(
                view,
                title=(
                    f"{self.result.metadata.label} "
                    f"| time={time:g} "
                    f"| layer={self.layer_spin.value()}"
                ),
                contours=False,
                grid=self.model_grid,
                background=(self._active_background()),
                background_opacity=(self.background_opacity_spin.value() / 100.0),
                background_enabled=(self._selected_tile_provider() is not None),
            )

            self.statusBar().showMessage(
                "No values match the current visibility filter.",
                5000,
            )
            return

        if (
            valid.size
            and self.auto_range_check.isChecked()
            and self._active_custom_scale_id is None
        ):
            if self.log_check.isChecked():
                scale_values = valid[valid > 0.0]
            else:
                scale_values = valid

            if scale_values.size == 0:
                self.statusBar().showMessage(
                    "No valid values are available for the selected scale.",
                    5000,
                )
                return

            automatic_minimum = float(scale_values.min())
            automatic_maximum = float(scale_values.max())

            if automatic_minimum == automatic_maximum:
                if self.log_check.isChecked():
                    automatic_minimum /= 10.0
                    automatic_maximum *= 10.0
                else:
                    padding = max(
                        abs(automatic_minimum) * 0.01,
                        1.0e-12,
                    )
                    automatic_minimum -= padding
                    automatic_maximum += padding

            self._updating_color_controls = True

            try:
                self._set_spinbox_value(
                    self.minimum_spin,
                    automatic_minimum,
                )
                self._set_spinbox_value(
                    self.maximum_spin,
                    automatic_maximum,
                )
            finally:
                self._updating_color_controls = False

            self._color_scale.minimum = automatic_minimum
            self._color_scale.maximum = automatic_maximum

        self.current_array = view

        title = f"{self.result.metadata.label} | time={time:g} | layer={self.layer_spin.value()}"

        custom_scale = self._selected_custom_scale()

        if custom_scale is not None:
            # Custom scales own their colormap, scale type, and limits.
            colormap = custom_scale.to_colormap(
                samples=2048,
                reverse=(self.reverse_colormap_check.isChecked()),
            )
            log_scale = custom_scale.axis_scale == AxisScale.LOGARITHMIC
            minimum = custom_scale.minimum
            maximum = custom_scale.maximum
            tick_interval = None
            colorbar_extend = custom_scale.colorbar_extend
        else:
            # Built-in colormaps use the ordinary Properties controls.
            colorbar_extend = "neither"

            colormap_key = self.colormap_combo.currentData()

            if isinstance(colormap_key, str) and colormap_key.startswith(BUILTIN_COLORMAP_PREFIX):
                colormap = colormap_key.removeprefix(BUILTIN_COLORMAP_PREFIX)
            else:
                colormap = DEFAULT_COLORMAP_NAME

            if self.reverse_colormap_check.isChecked():
                colormap = f"{colormap}_r"

            log_scale = self.log_check.isChecked()
            automatic_range = self.auto_range_check.isChecked()

            minimum = None
            maximum = None
            tick_interval = None

            if not automatic_range:
                minimum = self._color_scale.minimum
                maximum = self._color_scale.maximum

                if not log_scale:
                    tick_interval = self._color_scale.tick_interval

        try:
            self.canvas.show_array(
                view,
                title=title,
                log_scale=log_scale,
                contours=(self.contour_check.isChecked()),
                colormap=colormap,
                minimum=minimum,
                maximum=maximum,
                tick_interval=tick_interval,
                fill_opacity=(self.fill_opacity_spin.value() / 100.0),
                contour_opacity=(self.contour_opacity_spin.value() / 100.0),
                grid=self.model_grid,
                background=self._active_background(),
                background_opacity=(self.background_opacity_spin.value() / 100.0),
                colorbar_extend=colorbar_extend,
                background_enabled=(self._selected_tile_provider() is not None),
            )
        except ValueError as exc:
            if custom_scale is None:
                self._restore_committed_color_range()
                self._set_checkbox_value(
                    self.log_check,
                    self._color_scale.logarithmic,
                )
                self._update_color_range_controls()

            self.statusBar().showMessage(
                str(exc),
                5000,
            )
            return

        # A custom scale must not overwrite the remembered built-in
        # logarithmic setting.
        if custom_scale is None:
            self._color_scale.logarithmic = log_scale

    def _show_particle_summary(self) -> None:
        result = self.result

        if isinstance(result, PathlineResult):
            count_label = "Particle groups"
            count = len(result.particles)
        elif isinstance(result, EndpointResult):
            count_label = "Endpoints"
            count = len(result.endpoints)
        else:
            return

        self.tabs.setCurrentWidget(self.log)
        self.log.setPlainText(
            f"{result.kind}\n"
            f"File: {result.path}\n"
            f"{count_label}: {count}\n"
            "Pilot release: particle map overlay is "
            "scheduled for the next milestone."
        )
        self.statusBar().showMessage(result.kind)

    def export_csv(self):
        if self.current_array is None:
            QMessageBox.information(self, "Nothing to export", "Open an array result first.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export CSV", "layer.csv", "CSV (*.csv)")
        if not path:
            return
        np.savetxt(path, self.current_array, delimiter=",", fmt="%.10g")
        self.statusBar().showMessage(f"Exported {path}", 5000)

    def _start_external_process(
        self,
        executable: str,
        workspace: str,
        arguments: list[str] | None = None,
    ) -> None:
        """Start an external model process asynchronously."""
        if self.process.state() != QProcess.NotRunning:
            self.statusBar().showMessage(
                "Another simulation process is already running.",
                5000,
            )
            return

        if arguments is None:
            arguments = []

        self.log.clear()
        self.log.appendPlainText(
            f"Executable: {executable}\nWorkspace: {workspace}\nArguments: {arguments}\n"
        )
        self.tabs.setCurrentWidget(self.log)

        self.run_action.setEnabled(False)
        self.stop_action.setEnabled(True)

        self.process.setWorkingDirectory(workspace)
        self.process.start(
            executable,
            arguments,
        )

    def run_external(self) -> None:
        executable, _ = QFileDialog.getOpenFileName(
            self,
            "Select USGS executable",
        )

        if not executable:
            return

        workspace = QFileDialog.getExistingDirectory(
            self,
            "Select model workspace",
        )

        if not workspace:
            return

        self._start_external_process(
            executable=executable,
            workspace=workspace,
        )

    def stop_external(self) -> None:
        """Request termination of the running external process."""
        if self.process.state() == QProcess.NotRunning:
            return

        self.log.appendPlainText("\nTermination requested.")
        self.statusBar().showMessage("Stopping simulation process...")

        self.process.terminate()

    def _run_started(self) -> None:
        """Handle successful process startup."""
        self.log.appendPlainText("Process started.\n")
        self.statusBar().showMessage("Simulation process started.")

    def _run_error(
        self,
        error: QProcess.ProcessError,
    ) -> None:
        """Handle a process startup or runtime error."""
        message = self.process.errorString()

        self.log.appendPlainText(f"\nProcess error:\nType: {error}\nMessage: {message}\n")

        self.run_action.setEnabled(True)
        self.stop_action.setEnabled(False)

        self.statusBar().showMessage(
            "Simulation process failed.",
            5000,
        )

    def _read_stdout(self) -> None:
        output = bytes(self.process.readAllStandardOutput()).decode(errors="replace")

        if output:
            self.log.appendPlainText(output.rstrip("\n"))

    def _read_stderr(self) -> None:
        output = bytes(self.process.readAllStandardError()).decode(errors="replace")

        if output:
            self.log.appendPlainText(output.rstrip("\n"))

    def _run_finished(
        self,
        exit_code: int,
        exit_status: QProcess.ExitStatus,
    ) -> None:
        """Handle normal or abnormal process completion."""
        self.run_action.setEnabled(True)
        self.stop_action.setEnabled(False)

        self.log.appendPlainText(
            f"\nProcess finished:\nExit code: {exit_code}\nExit status: {exit_status}"
        )

        if exit_status == QProcess.NormalExit and exit_code == 0:
            self.statusBar().showMessage(
                "Simulation process completed successfully.",
                5000,
            )
        else:
            self.statusBar().showMessage(
                "Simulation process ended with an error.",
                5000,
            )
