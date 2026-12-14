from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSettings, Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QColorDialog,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from chikasui.gui.widgets.color_interval_table import (
    ColorIntervalTable,
    ColorIntervalTableError,
)
from chikasui.gui.widgets.color_scale_preview import (
    ColorScalePreview,
)
from chikasui.visualization.color_scale_library import (
    COLOR_SCALE_FILE_SUFFIX,
    ColorScaleLibrary,
    ColorScaleLibraryError,
    ColorScaleNotFoundError,
    DuplicateColorScaleNameError,
)
from chikasui.visualization.colormaps import (
    AxisScale,
    ColorInterval,
    ColorScaleValidationError,
    CustomColorScale,
    RangeStyle,
    RangeStyleMode,
    normalize_color,
)


class ColorScaleManagerDialog(QDialog):
    """Manage a portable custom color-scale library."""

    library_changed = Signal()

    def __init__(
        self,
        *,
        parent: QWidget | None = None,
        library: ColorScaleLibrary | None = None,
    ) -> None:
        super().__init__(parent)

        self.setWindowTitle("Custom Color Scale Library")
        self.resize(1100, 780)
        self.setMinimumSize(960, 700)

        self.settings = QSettings(
            "Chikasui",
            "Chikasui",
        )
        self.library = library if library is not None else ColorScaleLibrary()

        self._selected_scale_id: str | None = None
        self._updating_editor = False
        self._close_confirmed = False

        self._build_ui()
        self._connect_signals()
        self._refresh_library_label()
        self._refresh_scale_list()

    @staticmethod
    def _populate_range_style_combo(
        combo: QComboBox,
    ) -> None:
        """Populate one under or over style selector."""
        combo.addItem(
            "Use endpoint color",
            RangeStyleMode.ENDPOINT.value,
        )
        combo.addItem(
            "Specified color",
            RangeStyleMode.COLOR.value,
        )
        combo.addItem(
            "Transparent",
            RangeStyleMode.TRANSPARENT.value,
        )

    def _build_ui(self) -> None:
        root_layout = QVBoxLayout(self)

        file_row = QHBoxLayout()

        self.library_label = QLabel("Unsaved library")
        self.library_label.setTextInteractionFlags(Qt.TextSelectableByMouse)

        self.new_library_button = QPushButton("New Library...")
        self.open_library_button = QPushButton("Open Library...")
        self.save_button = QPushButton("Save")
        self.save_as_button = QPushButton("Save As...")

        file_row.addWidget(
            self.library_label,
            stretch=1,
        )
        file_row.addWidget(self.new_library_button)
        file_row.addWidget(self.open_library_button)
        file_row.addWidget(self.save_button)
        file_row.addWidget(self.save_as_button)

        root_layout.addLayout(file_row)

        splitter = QSplitter(
            Qt.Horizontal,
        )

        list_panel = QWidget()
        list_layout = QVBoxLayout(list_panel)
        list_layout.setContentsMargins(
            0,
            0,
            0,
            0,
        )

        list_layout.addWidget(QLabel("Saved scales"))

        self.scale_list = QListWidget()
        self.scale_list.setSelectionMode(QListWidget.SingleSelection)
        list_layout.addWidget(
            self.scale_list,
            stretch=1,
        )

        list_button_row = QHBoxLayout()

        self.new_scale_button = QPushButton("New")
        self.copy_scale_button = QPushButton("Copy")
        self.delete_scale_button = QPushButton("Delete")

        list_button_row.addWidget(self.new_scale_button)
        list_button_row.addWidget(self.copy_scale_button)
        list_button_row.addWidget(self.delete_scale_button)

        list_layout.addLayout(list_button_row)

        editor_panel = QWidget()
        editor_layout = QVBoxLayout(editor_panel)
        editor_layout.setContentsMargins(
            8,
            0,
            0,
            0,
        )
        editor_layout.setSpacing(8)

        editor_layout.addWidget(QLabel("Scale properties"))

        form = QFormLayout()
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(8)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)

        self.name_edit = QLineEdit()

        self.axis_scale_combo = QComboBox()
        self.axis_scale_combo.addItem(
            "Linear",
            AxisScale.LINEAR.value,
        )
        self.axis_scale_combo.addItem(
            "Logarithmic",
            AxisScale.LOGARITHMIC.value,
        )

        self.under_style_combo = QComboBox()
        self.under_style_combo.setMinimumWidth(180)
        self._populate_range_style_combo(self.under_style_combo)

        self.under_color_edit = QLineEdit()
        self.under_color_edit.setText("#000000")
        self.under_color_edit.setMinimumWidth(140)
        self.under_color_edit.setMinimumHeight(24)
        self.under_color_button = QPushButton("Choose...")
        self.under_color_button.setMinimumWidth(90)
        self.under_color_button.setMinimumHeight(24)

        under_color_row = QWidget()
        under_color_row.setMinimumHeight(28)
        under_color_layout = QHBoxLayout(under_color_row)
        under_color_layout.setContentsMargins(
            0,
            0,
            0,
            0,
        )
        under_color_layout.setSpacing(8)

        under_color_layout.addWidget(
            self.under_color_edit,
            stretch=1,
        )
        under_color_layout.addWidget(self.under_color_button)

        self.over_style_combo = QComboBox()
        self.over_style_combo.setMinimumWidth(180)
        self._populate_range_style_combo(self.over_style_combo)

        self.over_color_edit = QLineEdit()
        self.over_color_edit.setText("#000000")
        self.over_color_edit.setMinimumWidth(140)
        self.over_color_edit.setMinimumHeight(24)
        self.over_color_button = QPushButton("Choose...")
        self.over_color_button.setMinimumWidth(90)
        self.over_color_button.setMinimumHeight(24)

        over_color_row = QWidget()
        over_color_row.setMinimumHeight(28)
        over_color_layout = QHBoxLayout(over_color_row)
        over_color_layout.setContentsMargins(
            0,
            0,
            0,
            0,
        )
        over_color_layout.setSpacing(8)

        over_color_layout.addWidget(
            self.over_color_edit,
            stretch=1,
        )
        over_color_layout.addWidget(self.over_color_button)

        form.addRow(
            "Name",
            self.name_edit,
        )
        form.addRow(
            "Value axis",
            self.axis_scale_combo,
        )

        form.addRow(
            "Below minimum",
            self.under_style_combo,
        )
        form.addRow(
            "Below color",
            under_color_row,
        )
        form.addRow(
            "Above maximum",
            self.over_style_combo,
        )
        form.addRow(
            "Above color",
            over_color_row,
        )

        editor_layout.addLayout(form)

        editor_layout.addWidget(QLabel("Color intervals"))

        self.interval_table = ColorIntervalTable()
        self.interval_table.setMinimumHeight(150)

        editor_layout.addWidget(
            self.interval_table,
            stretch=1,
        )

        interval_button_row = QHBoxLayout()
        interval_button_row.setContentsMargins(
            0,
            0,
            0,
            0,
        )
        interval_button_row.setSpacing(8)

        self.add_interval_button = QPushButton("Add Interval")
        self.delete_interval_button = QPushButton("Delete Interval")
        self.paste_intervals_button = QPushButton("Paste")

        self.add_interval_button.setMinimumHeight(28)
        self.delete_interval_button.setMinimumHeight(28)
        self.paste_intervals_button.setMinimumHeight(28)

        interval_button_row.addWidget(self.add_interval_button)
        interval_button_row.addWidget(self.delete_interval_button)
        interval_button_row.addWidget(self.paste_intervals_button)
        interval_button_row.addStretch(1)

        editor_layout.addLayout(interval_button_row)

        editor_layout.addWidget(QLabel("Preview"))
        self.color_scale_preview = ColorScalePreview()
        editor_layout.addWidget(
            self.color_scale_preview,
            stretch=0,
        )

        self.apply_properties_button = QPushButton("Apply Properties")
        editor_layout.addWidget(self.apply_properties_button)

        splitter.addWidget(list_panel)
        splitter.addWidget(editor_panel)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes(
            [
                280,
                780,
            ]
        )

        root_layout.addWidget(
            splitter,
            stretch=1,
        )

        self.button_box = QDialogButtonBox(QDialogButtonBox.Close)
        root_layout.addWidget(self.button_box)

        self._set_editor_enabled(False)

    def _connect_signals(self) -> None:
        self.new_library_button.clicked.connect(self.new_library)
        self.open_library_button.clicked.connect(self.open_library)
        self.save_button.clicked.connect(self.save_library)
        self.save_as_button.clicked.connect(self.save_library_as)

        self.new_scale_button.clicked.connect(self.new_scale)
        self.copy_scale_button.clicked.connect(self.copy_selected_scale)
        self.delete_scale_button.clicked.connect(self.delete_selected_scale)

        self.scale_list.currentItemChanged.connect(self._on_current_item_changed)
        self.apply_properties_button.clicked.connect(self.apply_scale_properties)

        self.add_interval_button.clicked.connect(self.add_interval)
        self.delete_interval_button.clicked.connect(self.delete_selected_intervals)
        self.paste_intervals_button.clicked.connect(self.paste_intervals)

        self.interval_table.color_cell_activated.connect(self.choose_table_color)
        self.interval_table.intervals_changed.connect(self.update_scale_preview)
        self.axis_scale_combo.currentIndexChanged.connect(self.update_scale_preview)

        self.under_style_combo.currentIndexChanged.connect(self._on_range_style_changed)
        self.over_style_combo.currentIndexChanged.connect(self._on_range_style_changed)
        self.under_color_edit.editingFinished.connect(self.update_scale_preview)
        self.over_color_edit.editingFinished.connect(self.update_scale_preview)
        self.under_color_button.clicked.connect(self.choose_under_color)
        self.over_color_button.clicked.connect(self.choose_over_color)

        self.button_box.rejected.connect(self.close)

    def _set_editor_enabled(
        self,
        enabled: bool,
    ) -> None:
        self.name_edit.setEnabled(enabled)
        self.axis_scale_combo.setEnabled(enabled)
        self.under_style_combo.setEnabled(enabled)
        self.over_style_combo.setEnabled(enabled)
        self.interval_table.setEnabled(enabled)
        self.add_interval_button.setEnabled(enabled)
        self.delete_interval_button.setEnabled(enabled)
        self.paste_intervals_button.setEnabled(enabled)
        self.apply_properties_button.setEnabled(enabled)
        self.copy_scale_button.setEnabled(enabled)
        self.delete_scale_button.setEnabled(enabled)
        if not enabled:
            self._update_range_style_controls(editor_enabled=enabled)
            self.color_scale_preview.clear_preview()

    def _update_range_style_controls(
        self,
        *,
        editor_enabled: bool | None = None,
    ) -> None:
        """Enable color controls for specified-color mode."""
        if editor_enabled is None:
            editor_enabled = self.name_edit.isEnabled()

        under_uses_color = self.under_style_combo.currentData() == RangeStyleMode.COLOR.value
        over_uses_color = self.over_style_combo.currentData() == RangeStyleMode.COLOR.value

        self.under_color_edit.setEnabled(editor_enabled and under_uses_color)
        self.under_color_button.setEnabled(editor_enabled and under_uses_color)
        self.over_color_edit.setEnabled(editor_enabled and over_uses_color)
        self.over_color_button.setEnabled(editor_enabled and over_uses_color)

    def _on_range_style_changed(
        self,
        _index: int,
    ) -> None:
        """Update color controls and preview after mode changes."""
        self._update_range_style_controls()
        self.update_scale_preview()

    @staticmethod
    def _range_style_from_controls(
        combo: QComboBox,
        color_edit: QLineEdit,
    ) -> RangeStyle:
        """Build one validated range style from editor controls."""
        mode_data = combo.currentData()

        try:
            mode = RangeStyleMode(mode_data)
        except (
            TypeError,
            ValueError,
        ) as exc:
            raise ColorScaleValidationError("Invalid range style mode.") from exc

        if mode == RangeStyleMode.COLOR:
            return RangeStyle.specified_color(color_edit.text())

        if mode == RangeStyleMode.TRANSPARENT:
            return RangeStyle.transparent()

        return RangeStyle.endpoint()

    def _choose_range_color(
        self,
        color_edit: QLineEdit,
        *,
        title: str,
    ) -> None:
        """Open a QColorDialog for one range style."""
        try:
            initial = QColor(normalize_color(color_edit.text()))
        except ColorScaleValidationError:
            initial = QColor("#ffffff")

        selected = QColorDialog.getColor(
            initial,
            self,
            title,
        )

        if not selected.isValid():
            return

        color_edit.setText(selected.name(QColor.HexRgb))
        self.update_scale_preview()

    def choose_under_color(
        self,
    ) -> None:
        """Choose the below-minimum color."""
        self._choose_range_color(
            self.under_color_edit,
            title="Select below-minimum color",
        )

    def choose_over_color(
        self,
    ) -> None:
        """Choose the above-maximum color."""
        self._choose_range_color(
            self.over_color_edit,
            title="Select above-maximum color",
        )

    def _refresh_library_label(self) -> None:
        if self.library.path is None:
            label = "Unsaved library"
        else:
            label = str(self.library.path)

        if self.library.modified:
            label = f"{label} *"

        self.library_label.setText(label)

    def _refresh_scale_list(
        self,
        *,
        selected_id: str | None = None,
    ) -> None:
        if selected_id is None:
            selected_id = self._selected_scale_id

        self.scale_list.blockSignals(True)
        self.scale_list.clear()

        selected_item: QListWidgetItem | None = None

        for scale in self.library.scales:
            item = QListWidgetItem(scale.name)
            item.setData(
                Qt.UserRole,
                scale.id,
            )
            self.scale_list.addItem(item)

            if scale.id == selected_id:
                selected_item = item

        self.scale_list.blockSignals(False)

        if selected_item is not None:
            self.scale_list.setCurrentItem(selected_item)
        elif self.scale_list.count() > 0:
            self.scale_list.setCurrentRow(0)
        else:
            self._selected_scale_id = None
            self._set_editor_enabled(False)
            self.name_edit.clear()
            self.interval_table.setRowCount(0)

    def _on_current_item_changed(
        self,
        current: QListWidgetItem | None,
        _previous: QListWidgetItem | None,
    ) -> None:
        if current is None:
            self._selected_scale_id = None
            self._set_editor_enabled(False)
            self.name_edit.clear()
            self.interval_table.setRowCount(0)
            return

        scale_id = current.data(Qt.UserRole)

        if not isinstance(scale_id, str):
            return

        try:
            scale = self.library.get(scale_id)
        except ColorScaleNotFoundError:
            return

        self._selected_scale_id = scale.id
        self._load_scale_into_editor(scale)

    def _load_scale_into_editor(
        self,
        scale: CustomColorScale,
    ) -> None:
        self._updating_editor = True

        try:
            self._set_editor_enabled(True)
            self.name_edit.setText(scale.name)

            index = self.axis_scale_combo.findData(scale.axis_scale.value)

            if index >= 0:
                self.axis_scale_combo.setCurrentIndex(index)

            under_index = self.under_style_combo.findData(scale.under_style.mode.value)
            if under_index >= 0:
                self.under_style_combo.setCurrentIndex(under_index)

            if scale.under_style.color is not None:
                self.under_color_edit.setText(scale.under_style.color)

            over_index = self.over_style_combo.findData(scale.over_style.mode.value)
            if over_index >= 0:
                self.over_style_combo.setCurrentIndex(over_index)

            if scale.over_style.color is not None:
                self.over_color_edit.setText(scale.over_style.color)

            self.interval_table.set_intervals(scale.intervals)
        finally:
            self._updating_editor = False

        self._update_range_style_controls()
        self.update_scale_preview()

    def _current_axis_scale(
        self,
    ) -> AxisScale | None:
        axis_scale_data = self.axis_scale_combo.currentData()

        try:
            return AxisScale(axis_scale_data)
        except (TypeError, ValueError):
            return None

    def add_interval(self) -> None:
        axis_scale = self._current_axis_scale()

        if axis_scale is None:
            QMessageBox.warning(
                self,
                "Invalid value axis",
                "The selected value axis is invalid.",
            )
            return

        try:
            self.interval_table.add_default_interval(axis_scale)
        except (
            ColorIntervalTableError,
            ColorScaleValidationError,
        ) as exc:
            QMessageBox.warning(
                self,
                "Could not add interval",
                str(exc),
            )

    def delete_selected_intervals(
        self,
    ) -> None:
        self.interval_table.remove_selected_rows()

    def paste_intervals(self) -> None:
        try:
            self.interval_table.paste_from_clipboard()
        except ColorIntervalTableError as exc:
            QMessageBox.warning(
                self,
                "Could not paste intervals",
                str(exc),
            )

    def choose_table_color(
        self,
        row: int,
        column: int,
    ) -> None:
        """Open a color chooser for one interval-table cell."""
        item = self.interval_table.item(
            row,
            column,
        )

        if item is None:
            initial = QColor("#ffffff")
        else:
            try:
                initial = QColor(normalize_color(item.text()))
            except ColorScaleValidationError:
                initial = QColor("#ffffff")

        selected = QColorDialog.getColor(
            initial,
            self,
            "Select interval color",
        )

        if not selected.isValid():
            return

        self.interval_table.set_color_cell(
            row,
            column,
            selected.name(QColor.HexRgb),
        )

    def update_scale_preview(
        self,
        *_signal_arguments,
    ) -> None:
        """Update the preview from the current interval table."""
        if self._updating_editor:
            return

        axis_scale = self._current_axis_scale()

        if axis_scale is None:
            self.color_scale_preview.clear_preview("Invalid value axis")
            return

        try:
            intervals = self.interval_table.intervals(axis_scale=axis_scale)
            under_style = self._range_style_from_controls(
                self.under_style_combo,
                self.under_color_edit,
            )
            over_style = self._range_style_from_controls(
                self.over_style_combo,
                self.over_color_edit,
            )

            preview_scale = CustomColorScale.create(
                name="Preview",
                axis_scale=axis_scale,
                intervals=intervals,
                under_style=under_style,
                over_style=over_style,
            )
        except (
            ColorIntervalTableError,
            ColorScaleValidationError,
            ValueError,
        ) as exc:
            self.color_scale_preview.clear_preview(str(exc))
            return

        self.color_scale_preview.show_scale(preview_scale)

    def _default_scale(
        self,
        *,
        name: str,
    ) -> CustomColorScale:
        return CustomColorScale.create(
            name=name,
            axis_scale=AxisScale.LINEAR,
            intervals=[
                ColorInterval(
                    minimum=0.0,
                    minimum_color="blue",
                    maximum=1.0,
                    maximum_color="red",
                ),
            ],
        )

    def new_scale(self) -> None:
        name = self._next_new_scale_name()

        scale = self._default_scale(name=name)
        self.library.add(scale)

        self._selected_scale_id = scale.id
        self._refresh_scale_list(selected_id=scale.id)
        self._refresh_library_label()
        self.library_changed.emit()

    def _next_new_scale_name(self) -> str:
        base = "New color scale"

        if self.library.find_by_name(base) is None:
            return base

        number = 2

        while True:
            candidate = f"{base} {number}"

            if self.library.find_by_name(candidate) is None:
                return candidate

            number += 1

    def copy_selected_scale(self) -> None:
        if self._selected_scale_id is None:
            return

        duplicate = self.library.duplicate(self._selected_scale_id)

        self._selected_scale_id = duplicate.id
        self._refresh_scale_list(selected_id=duplicate.id)
        self._refresh_library_label()
        self.library_changed.emit()

    def delete_selected_scale(self) -> None:
        if self._selected_scale_id is None:
            return

        try:
            scale = self.library.get(self._selected_scale_id)
        except ColorScaleNotFoundError:
            return

        answer = QMessageBox.question(
            self,
            "Delete color scale",
            (f'Delete "{scale.name}"?'),
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )

        if answer != QMessageBox.Yes:
            return

        self.library.remove(scale.id)
        self._selected_scale_id = None
        self._refresh_scale_list()
        self._refresh_library_label()
        self.library_changed.emit()

    def apply_scale_properties(
        self,
    ) -> None:
        if self._selected_scale_id is None:
            return

        try:
            existing = self.library.get(self._selected_scale_id)
        except ColorScaleNotFoundError:
            return

        name = self.name_edit.text().strip()
        axis_scale = self._current_axis_scale()

        if axis_scale is None:
            QMessageBox.warning(
                self,
                "Invalid color scale",
                "The selected value axis is invalid.",
            )
            self._load_scale_into_editor(existing)
            return

        try:
            intervals = self.interval_table.intervals(axis_scale=axis_scale)
            under_style = self._range_style_from_controls(
                self.under_style_combo,
                self.under_color_edit,
            )
            over_style = self._range_style_from_controls(
                self.over_style_combo,
                self.over_color_edit,
            )

            updated = CustomColorScale(
                id=existing.id,
                name=name,
                axis_scale=axis_scale,
                intervals=intervals,
                under_style=under_style,
                over_style=over_style,
            )
            updated.validate()
            self.library.update(updated)
        except (
            ColorIntervalTableError,
            DuplicateColorScaleNameError,
            ColorScaleValidationError,
            ValueError,
        ) as exc:
            QMessageBox.warning(
                self,
                "Invalid color scale",
                str(exc),
            )
            return

        self._refresh_scale_list(selected_id=updated.id)
        self._refresh_library_label()
        self.library_changed.emit()

    def _confirm_discard_changes(
        self,
    ) -> bool:
        if not self.library.modified:
            return True

        answer = QMessageBox.warning(
            self,
            "Unsaved changes",
            ("The color-scale library contains unsaved changes."),
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
            QMessageBox.Save,
        )

        if answer == QMessageBox.Cancel:
            return False

        if answer == QMessageBox.Discard:
            return True

        return self.save_library()

    def new_library(self) -> None:
        if not self._confirm_discard_changes():
            return

        path, _ = QFileDialog.getSaveFileName(
            self,
            "Create color-scale library",
            self._initial_directory(),
            (
                "Chikasui color-scale libraries "
                f"(*{COLOR_SCALE_FILE_SUFFIX});;"
                "JSON files (*.json);;"
                "All files (*)"
            ),
        )

        if not path:
            return

        target = self._ensure_file_suffix(Path(path))

        library = ColorScaleLibrary(
            path=target,
            modified=True,
        )

        try:
            library.save()
        except ColorScaleLibraryError as exc:
            QMessageBox.critical(
                self,
                "Could not create library",
                str(exc),
            )
            return

        self.library = library
        self._selected_scale_id = None
        self._remember_directory(target)
        self._refresh_scale_list()
        self._refresh_library_label()
        self.library_changed.emit()

    def open_library(self) -> None:
        if not self._confirm_discard_changes():
            return

        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open color-scale library",
            self._initial_directory(),
            (
                "Chikasui color-scale libraries "
                f"(*{COLOR_SCALE_FILE_SUFFIX});;"
                "JSON files (*.json);;"
                "All files (*)"
            ),
        )

        if not path:
            return

        file_path = Path(path)

        try:
            library = ColorScaleLibrary.load(file_path)
        except ColorScaleLibraryError as exc:
            QMessageBox.critical(
                self,
                "Could not open library",
                str(exc),
            )
            return

        self.library = library
        self._selected_scale_id = None
        self._remember_directory(file_path)
        self._refresh_scale_list()
        self._refresh_library_label()
        self.library_changed.emit()

    def save_library(self) -> bool:
        if self.library.path is None:
            return self.save_library_as()

        try:
            self.library.save()
        except ColorScaleLibraryError as exc:
            QMessageBox.critical(
                self,
                "Could not save library",
                str(exc),
            )
            return False

        self._remember_directory(self.library.path)
        self._refresh_library_label()
        self.library_changed.emit()

        return True

    def save_library_as(self) -> bool:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save color-scale library",
            self._initial_directory(),
            (
                "Chikasui color-scale libraries "
                f"(*{COLOR_SCALE_FILE_SUFFIX});;"
                "JSON files (*.json);;"
                "All files (*)"
            ),
        )

        if not path:
            return False

        target = self._ensure_file_suffix(Path(path))

        try:
            self.library.save(target)
        except ColorScaleLibraryError as exc:
            QMessageBox.critical(
                self,
                "Could not save library",
                str(exc),
            )
            return False

        self._remember_directory(target)
        self._refresh_library_label()
        self.library_changed.emit()

        return True

    def _initial_directory(self) -> str:
        saved = self.settings.value(
            "colorScaleLibraryDirectory",
            "",
        )

        if isinstance(saved, str) and saved:
            return saved

        return str(Path.home())

    def _remember_directory(
        self,
        path: Path,
    ) -> None:
        self.settings.setValue(
            "colorScaleLibraryDirectory",
            str(path.parent),
        )

    @staticmethod
    def _ensure_file_suffix(
        path: Path,
    ) -> Path:
        text = str(path)

        if text.lower().endswith(COLOR_SCALE_FILE_SUFFIX):
            return path

        return Path(f"{text}{COLOR_SCALE_FILE_SUFFIX}")

    def reject(self) -> None:
        if not self._confirm_discard_changes():
            return

        self._close_confirmed = True
        super().reject()

    def closeEvent(self, event) -> None:
        if self._close_confirmed:
            event.accept()
            return

        if self._confirm_discard_changes():
            event.accept()
        else:
            event.ignore()
