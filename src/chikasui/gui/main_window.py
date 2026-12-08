from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import QProcess, QSettings, Qt
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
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

from chikasui.gui.dialogs.color_scale_manager import (
    ColorScaleManagerDialog,
)
from chikasui.gui.map_canvas import MapCanvas
from chikasui.gui.scientific_spinbox import ScientificDoubleSpinBox
from chikasui.readers.detect import open_result
from chikasui.readers.modpath import (
    EndpointResult,
    PathlineResult,
)
from chikasui.visualization.color_scale_library import (
    ColorScaleLibrary,
)
from chikasui.visualization.settings import (
    ColorScaleSettings,
)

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


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Chikasui 0.1.0")
        self.resize(1250, 800)
        self.settings = QSettings("Chikasui", "Chikasui")
        self.result = None
        self.current_array: np.ndarray | None = None
        self.color_scale_library = ColorScaleLibrary()
        self._color_scale = ColorScaleSettings()
        self._updating_color_controls = False
        self.process = QProcess(self)
        self.process.readyReadStandardOutput.connect(self._read_stdout)
        self.process.readyReadStandardError.connect(self._read_stderr)
        self.process.started.connect(self._run_started)
        self.process.errorOccurred.connect(self._run_error)
        self.process.finished.connect(self._run_finished)
        self._build_ui()
        self._build_actions()
        self._restore_window_state()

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

    def _update_color_range_controls(self) -> None:
        manual_range = not self.auto_range_check.isChecked()
        logarithmic = self.log_check.isChecked()

        self.minimum_spin.setEnabled(manual_range)
        self.maximum_spin.setEnabled(manual_range)

        # Linear tick intervals are not used in logarithmic mode.
        self.tick_interval_spin.setEnabled(manual_range and not logarithmic)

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

    def _build_ui(self):
        self.canvas = MapCanvas()

        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)

        self.tabs = QTabWidget()
        self.tabs.addTab(self.canvas, "Map")
        self.tabs.addTab(self.log, "Run log")

        # The map/log tabs occupy the central workspace.
        self.setCentralWidget(self.tabs)

        # Right-side properties panel.
        properties_panel = QWidget()
        form = QFormLayout(properties_panel)
        form.setContentsMargins(8, 8, 8, 8)

        self.file_label = QLabel("No file open")
        self.file_label.setWordWrap(True)

        self.time_combo = QComboBox()
        self.time_combo.currentIndexChanged.connect(self.refresh_view)

        self.layer_spin = QSpinBox()
        self.layer_spin.setMinimum(1)
        self.layer_spin.valueChanged.connect(self.refresh_view)

        self.colormap_combo = QComboBox()
        self.colormap_combo.addItems(COLORMAP_NAMES)
        self.colormap_combo.setCurrentText("viridis")
        self.colormap_combo.currentTextChanged.connect(self.refresh_view)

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
        self.auto_range_check.setChecked(True)
        self.auto_range_check.toggled.connect(self._commit_auto_range)

        self.minimum_spin = self._create_value_spinbox()
        self.minimum_spin.setValue(0.0)
        self.minimum_spin.editingFinished.connect(self._commit_color_range)

        self.maximum_spin = self._create_value_spinbox()
        self.maximum_spin.setValue(1.0)
        self.maximum_spin.editingFinished.connect(self._commit_color_range)

        self.tick_interval_spin = self._create_value_spinbox()
        self.tick_interval_spin.setMinimum(0.0)
        self.tick_interval_spin.setValue(0.1)
        self.tick_interval_spin.editingFinished.connect(self._commit_tick_interval)

        self.contour_check = QCheckBox("Show contours")
        self.contour_check.setChecked(True)
        self.contour_check.toggled.connect(self.refresh_view)

        self.fill_opacity_spin = QSpinBox()
        self.fill_opacity_spin.setRange(0, 100)
        self.fill_opacity_spin.setSuffix(" %")
        self.fill_opacity_spin.setValue(100)
        self.fill_opacity_spin.valueChanged.connect(self.refresh_view)

        self.contour_opacity_spin = QSpinBox()
        self.contour_opacity_spin.setRange(0, 100)
        self.contour_opacity_spin.setSuffix(" %")
        self.contour_opacity_spin.setValue(75)
        self.contour_opacity_spin.valueChanged.connect(self.refresh_view)

        self.mask_value_check = QCheckBox("Mask specified value")
        self.mask_value_check.setChecked(True)
        self.mask_value_check.toggled.connect(self.refresh_view)

        self.mask_value_spin = ScientificDoubleSpinBox()
        self.mask_value_spin.setDecimals(6)
        self.mask_value_spin.setRange(-1.0e30, 1.0e30)
        self.mask_value_spin.setValue(-999.0)
        self.mask_value_spin.valueChanged.connect(self.refresh_view)

        self.export_button = QPushButton("Export current layer to CSV")
        self.export_button.clicked.connect(self.export_csv)

        form.addRow("File", self.file_label)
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
        form.addRow(self.export_button)

        self._update_color_range_controls()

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

    def _build_actions(self) -> None:
        self.main_toolbar = QToolBar("Main", self)
        self.main_toolbar.setObjectName("mainToolBar")
        self.addToolBar(self.main_toolbar)
        open_action = QAction("Open result", self)
        open_action.triggered.connect(self.open_file)
        self.main_toolbar.addAction(open_action)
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

    def closeEvent(self, event):
        self.settings.setValue(
            "windowGeometry",
            self.saveGeometry(),
        )
        self.settings.setValue(
            "windowState",
            self.saveState(WINDOW_STATE_VERSION),
        )
        super().closeEvent(event)

    def open_color_scale_manager(
        self,
    ) -> None:
        dialog = ColorScaleManagerDialog(
            parent=self,
            library=self.color_scale_library,
        )
        dialog.library_changed.connect(self._on_color_scale_library_changed)
        dialog.exec()

        self.color_scale_library = dialog.library
        self._on_color_scale_library_changed()

    def _on_color_scale_library_changed(
        self,
    ) -> None:
        if self.color_scale_library.path is None:
            return

        self.statusBar().showMessage(
            (f"Color-scale library: {self.color_scale_library.path}"),
            5000,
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
            if isinstance(
                self.result,
                (PathlineResult, EndpointResult),
            ):
                self._show_particle_summary()
                return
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
            QMessageBox.critical(self, "Cannot open result", str(exc))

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

        valid = view[np.isfinite(view)]

        if valid.size and self.auto_range_check.isChecked():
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

        colormap = self.colormap_combo.currentText()

        if self.reverse_colormap_check.isChecked():
            colormap = f"{colormap}_r"

        automatic_range = self.auto_range_check.isChecked()

        minimum = None
        maximum = None
        tick_interval = None

        if not automatic_range:
            minimum = self._color_scale.minimum
            maximum = self._color_scale.maximum

            if not self.log_check.isChecked():
                tick_interval = self._color_scale.tick_interval

        try:
            self.canvas.show_array(
                view,
                title=title,
                log_scale=self.log_check.isChecked(),
                contours=self.contour_check.isChecked(),
                colormap=colormap,
                minimum=minimum,
                maximum=maximum,
                tick_interval=tick_interval,
                fill_opacity=(self.fill_opacity_spin.value() / 100.0),
                contour_opacity=(self.contour_opacity_spin.value() / 100.0),
            )
        except ValueError as exc:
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

        self._color_scale.logarithmic = self.log_check.isChecked()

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
